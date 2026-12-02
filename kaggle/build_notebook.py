"""Builds kaggle/error_cascade_stage1.ipynb.
Project files are embedded as exact Python string literals (written with newline='' so the bytes on Kaggle equal the repo
bytes; this also handles empty files and files without a trailing newline, which %%writefile cannot). A verify cell then
checks every file's SHA-256 and stops with a clear message if anything is missing or different.
tests/test_notebook.py checks the generated notebook against the repo."""
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["ec/__init__.py", "ec/task.py", "ec/histories.py", "ec/gpu.py", "ec/combine.py", "ec/selection.py", "ec/merge.py",
         "analyze.py", "data/dictionary.json", "data/foreign_pools_a11.json"]
RAW = {k: (ROOT / k).read_bytes() for k in FILES}
SHA = {k: hashlib.sha256(v).hexdigest() for k, v in RAW.items()}
TEXT = {k: v.decode("utf-8") for k, v in RAW.items()}
assert all(t.encode("utf-8") == RAW[k] for k, t in TEXT.items())
assert SHA["data/dictionary.json"] == "33d783c31d664d791a6ff08671b86775cac681768d2853987d528c30457c017e"
OUT = ROOT / "kaggle" / "error_cascade_stage1.ipynb"
# README A11.4: notebook version = SHA-256 over this builder's source and every embedded file's SHA-256
BUILD_ID = hashlib.sha256((Path(__file__).read_bytes().replace(b"\r\n", b"\n") + json.dumps(SHA, sort_keys=True).encode())).hexdigest()


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)}


def file_cell(name):
    return code(f"# ---- project file {name} (exact bytes, SHA-256 {SHA[name][:16]}...; verified two cells below) ----\n"
                f"(WORK / {name!r}).parent.mkdir(parents=True, exist_ok=True)\n"
                f"(WORK / {name!r}).write_text({TEXT[name]!r}, encoding='utf-8', newline='')\n"
                f"print('wrote', {name!r}, (WORK / {name!r}).stat().st_size, 'bytes')")


cells = [
    md("""
# error-cascade Stage 1 pilot: controlled error injection (README.md D1-D9, amendments A1-A10)

**Full run, team split (README A11; plain-language guide: RUNNING_FOR_TEAM.md):** Accelerator = **GPU T4 x2**,
Internet = **On**. Attach the A10 headroom output as input (`RESUME_FROM = 'auto'` finds it under `/kaggle/input`). Set
`MODELS_ONLY` to your model, e.g. `['q7']`, then **Save Version -> Save & Run All (Commit)**. Download `error-cascade-out`
and send it back. The analysis runs locally on the merged outputs of all members (`tools/merge_team.py`), never here.

**Headroom check (done, README A8/A10):** `RUN_HEADROOM = True`, `RUN_FULL = False`, `RESUME_FROM = None`.

Uses Kaggle's preinstalled torch and transformers (never replaced). vLLM is optional: the install cell looks for a vLLM
release built for the preinstalled torch, checks with a pip dry run that nothing protected would be replaced, and otherwise
skips it. Without vLLM the run uses the transformers backend with paired per-sample seeds (README A6).

**4th model (`SLOT4`, README A4):** `'auto'` = Llama-3.2-3B-Instruct if an `HF_TOKEN` secret is present and its run starts,
otherwise microsoft/Phi-3.5-mini-instruct. Logged to `slot4.json`.
"""),
    code(f"""
RUN_SMOKE = False      # SMOKE TEST section (README A6): Qwen2.5-1.5B, a and c_self_k8, 20 samples each -> OUT/smoke (not analysed)
RUN_HEADROOM = False   # HEADROOM CHECK (README A8, A10): done; True only to redo it (with RESUME_FROM = None)
RUN_PARITY = False     # README A10 backend parity (inside the headroom check)
RUN_FULL = True        # full run (commit); needs headroom_decision.json from the attached headroom output
MODELS_ONLY = None     # README A11.2: list of main models to run in THIS account, e.g. ['q7']; None = all main models
SESSION = 'all'        # README A9 (only used when MODELS_ONLY is None): 1 = 1-GPU main models, 2 = 2-GPU main models, 'all'
SLOT4 = 'auto'         # 'auto' | 'llama' | 'phi'  (README A4)
RESUME_FROM = 'auto'   # 'auto' = every folder under /kaggle/input that holds headroom_decision.json; or a path; or None
RUN_THINKING = False   # optional Qwen3-1.7B thinking model (README D6, A3); never in a MODELS_ONLY (team) run
TRY_VLLM = True        # False = do not try to install vLLM at all (the full run then refuses to start, README A11.1)
BUILD_ID = {BUILD_ID!r}   # README A11.4: notebook version (written into run_manifest.json)
import os, sys, json, hashlib, shutil, subprocess, time, re
from pathlib import Path
WORK = Path('/tmp/ec'); OUT = Path('/kaggle/working/error-cascade-out')
for p in (WORK / 'ec', WORK / 'data', WORK / 'hf', OUT):
    p.mkdir(parents=True, exist_ok=True)
os.environ['HF_HOME'] = str(WORK / 'hf'); os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
try:
    from kaggle_secrets import UserSecretsClient
    os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN'); print('HF_TOKEN found')
except Exception as e:
    print('No HF_TOKEN secret (the 4th model will be Phi-3.5 unless SLOT4 forces Llama):', type(e).__name__)
def resume_sources(spec):
    if not spec:
        return []
    if spec == 'auto':
        return sorted({{p.parent for p in Path('/kaggle/input').rglob('headroom_decision.json')}}, key=str)
    return [Path(x) for x in (spec if isinstance(spec, (list, tuple)) else [spec])]
for src in resume_sources(RESUME_FROM):
    try:
        n = 0
        for p in src.iterdir():
            if p.is_file() and p.suffix in ('.jsonl', '.json', '.sha256') and not (OUT / p.name).exists():
                shutil.copy(p, OUT / p.name); n += 1
        if (src / 'headroom').is_dir():               # README A11.3: the fixed foreign pools are checked against these files
            (OUT / 'headroom').mkdir(exist_ok=True)
            for p in (src / 'headroom').glob('*pool_*'):
                if not (OUT / 'headroom' / p.name).exists():
                    shutil.copy(p, OUT / 'headroom' / p.name); n += 1
        print('resume: copied', n, 'files from', src)
    except Exception as e:
        print('RESUME_FROM could not be read (continuing without it):', src, type(e).__name__, e)
if RESUME_FROM == 'auto' and not resume_sources('auto'):
    print('RESUME_FROM = auto: no folder with headroom_decision.json under /kaggle/input (attach the headroom output for the full run)')
"""),
    code("""
# ---- optional vLLM install: never fatal, never replaces torch / torchvision / torchaudio / triton / transformers ----
import importlib.metadata as imd, urllib.request
PROTECT = {'torch', 'torchvision', 'torchaudio', 'triton', 'transformers'}
VLLM_OK, VLLM_REASON = False, 'not tried (TRY_VLLM = False)'

def pkg_version(p):
    try:
        return imd.version(p)
    except Exception:
        return None

before = {p: pkg_version(p) for p in sorted(PROTECT)}
print('preinstalled:', before, '| python', sys.version.split()[0])
try:
    r = subprocess.run([sys.executable, '-c', 'import torch; print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], torch.version.cuda)'],
                       capture_output=True, text=True, timeout=300)
    print('GPUs / CUDA:', r.stdout.strip() or r.stderr.strip()[-300:])
except Exception as e:
    print('GPU check failed (continuing):', type(e).__name__, e)

if TRY_VLLM:
    VLLM_REASON = ''
    try:
        tbase = (before['torch'] or '').split('+')[0]
        rel = json.load(urllib.request.urlopen('https://pypi.org/pypi/vllm/json', timeout=60))['releases']
        versions = sorted([v for v in rel if rel[v] and re.fullmatch(r'\\d+\\.\\d+\\.\\d+', v)], key=lambda v: tuple(map(int, v.split('.'))), reverse=True)
        cands = []
        for v in versions[:40]:
            info = json.load(urllib.request.urlopen(f'https://pypi.org/pypi/vllm/{v}/json', timeout=60))['info']
            pins = [x.split(';')[0].replace(' ', '') for x in (info.get('requires_dist') or []) if re.match(r'torch\\s*==', x)]
            if pins and pins[0] == f'torch=={tbase}':
                cands.append(v)
            if len(cands) == 3:
                break
        print(f'vLLM releases built for torch {tbase}:', cands or 'none')
        if not cands:
            VLLM_REASON = f'no vLLM release pins torch=={tbase}'
        for v in cands:
            rep_path = WORK / 'pip_dry_run.json'
            dry = subprocess.run([sys.executable, '-m', 'pip', 'install', '--dry-run', '--quiet', '--report', str(rep_path), f'vllm=={v}'],
                                 capture_output=True, text=True, timeout=900)
            if dry.returncode != 0:
                VLLM_REASON = f'pip dry run failed for vllm=={v}: ' + dry.stderr.strip()[-400:]; print('skip:', VLLM_REASON); continue
            changes = {i['metadata']['name'].lower().replace('_', '-'): i['metadata']['version'] for i in json.loads(rep_path.read_text()).get('install', [])}
            hit = {k: changes[k] for k in changes if k in PROTECT}
            if hit:
                VLLM_REASON = f'vllm=={v} would replace {hit}'; print('skip:', VLLM_REASON); continue
            print(f'installing vllm=={v}: dry run installs {len(changes)} packages, none of {sorted(PROTECT)}')
            inst = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', f'vllm=={v}'], capture_output=True, text=True, timeout=1800)
            if inst.returncode != 0:
                VLLM_REASON = f'pip install vllm=={v} failed: ' + inst.stderr.strip()[-400:]; print('skip:', VLLM_REASON); continue
            probe = subprocess.run([sys.executable, '-c', 'import vllm, torch, transformers; print(vllm.__version__, torch.__version__, transformers.__version__)'],
                                   capture_output=True, text=True, timeout=900)
            if probe.returncode == 0:
                VLLM_OK = True; print('vllm import ok:', probe.stdout.strip())
            else:
                VLLM_REASON = f'import vllm=={v} failed: ' + (probe.stderr.strip().splitlines() or ['?'])[-1][:400]
            break
    except Exception as e:
        VLLM_REASON = f'vLLM probe error: {type(e).__name__}: {e}'
after = {p: pkg_version(p) for p in sorted(PROTECT)}
if after != before:
    print('WARNING: protected packages changed:', before, '->', after)
BACKEND = 'auto' if VLLM_OK else 'hf'
print('BACKEND:', 'vllm (falls back to transformers if its engine cannot start on the T4)' if VLLM_OK
      else f'transformers (reason: {VLLM_REASON})')
"""),
]
cells += [file_cell(name) for name in FILES]
cells += [
    code(f"""
# ---- verify the project files (FATAL if missing or different: nothing below can run without them) ----
EXPECTED = {json.dumps(SHA, indent=1)}
problems = []
for name, want in EXPECTED.items():
    f = WORK / name
    if not f.exists():
        problems.append(f'{{name}}: MISSING'); continue
    got = hashlib.sha256(f.read_bytes()).hexdigest()
    print(name, got, 'ok' if got == want else 'DIFFERENT')
    if got != want:
        problems.append(f'{{name}}: SHA-256 {{got}} != expected {{want}}')
if problems:
    raise RuntimeError('ec/ package files missing or not identical to the tested repo files - re-run the cells above. ' + '; '.join(problems))
(OUT / 'code').mkdir(exist_ok=True)
for name in EXPECTED:
    shutil.copy(WORK / name, OUT / 'code' / Path(name).name)
print('all', len(EXPECTED), 'project files verified')
"""),
    code("""
env = dict(os.environ, PYTHONPATH=str(WORK), PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', VLLM_WORKER_MULTIPROC_METHOD='spawn')
cmd_extra = []

def step(model, phase, delete=False, backend=None):
    be = backend or BACKEND
    cmd = [sys.executable, '-m', 'ec.gpu', '--model', model, '--phase', phase, '--out', str(OUT), '--backend', be,
           '--backend-reason', '' if be != 'hf' else (VLLM_REASON[:400] if not backend else 'A10 parity check')] + cmd_extra
    if delete:
        cmd.append('--delete-weights')
    print('=' * 20, model, phase, time.strftime('%H:%M:%S'), flush=True)
    with open(OUT / 'run.log', 'a') as log:
        log.write(f'===== {model} {phase} {time.strftime("%Y-%m-%d %H:%M:%S")}\\n')
        p = subprocess.Popen(cmd, cwd=str(WORK), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end=''); log.write(line); log.flush()
        rc = p.wait()
        log.write(f'===== exit code {rc}\\n')
    print('exit code', rc)
    return rc

def step_dec(model, phase, delete, decoding):
    cmd_extra[:] = ['--decoding', decoding]
    try:
        return step(model, phase, delete)
    finally:
        cmd_extra[:] = []
"""),
    md("""
## SMOKE TEST

Qwen2.5-1.5B-Instruct, conditions a_clean and c_self_k8, 20 samples each (self errors from a 20-rollout mini free run;
noise deltas if that run makes no errors - smoke only). Prints the backend, whether paired seeds work, tokens/s and an
estimated full-run time. Written to `OUT/smoke/`, which the analysis never reads.
"""),
    code("""
if RUN_SMOKE:
    rc = step('q15', 'smoke')
    rp = OUT / 'smoke' / 'smoke_report.json'
    if rc == 0 and rp.exists():
        rep = json.loads(rp.read_text()); e = rep['estimate']
        print('\\n==== SMOKE TEST SUMMARY ====')
        b = rep['backend']
        print('BACKEND:', 'vllm ' + b.get('version', '') if b['name'] == 'vllm' else f"transformers {b.get('version', '')} (reason: {b.get('reason', '')[:300]})")
        print('paired seeds:', rep['paired_seeds'], '(1.0 / 1.0 / ~0.0 = working)')
        print('free run  : %.0f prompt tok/s, %.1f generated tok/s' % (rep['freerun_throughput']['prompt_tok_per_s'], rep['freerun_throughput']['gen_tok_per_s']))
        print('injection : %.0f prompt tok/s, %.1f generated tok/s' % (rep['inject_throughput']['prompt_tok_per_s'], rep['inject_throughput']['gen_tok_per_s']))
        print('rates     :', rep['rates'])
        print('k=8 vs clean length:', rep['length_k8_vs_clean'])
        print('estimated hours per model:', {k: round(v, 2) for k, v in e['hours_per_model'].items()})
        print('estimated total: %.1f h -> about %d session(s) of 12 h; %.0f%% of a 30 h weekly GPU quota' % (
            e['total_hours'], e['sessions_of_12h_needed'], 100 * e['share_of_30h_weekly_quota']))
        print('assumptions:', e['assumptions'])
    else:
        print('SMOKE TEST FAILED (exit code', rc, ') - see the log above')
"""),
    md("""
## HEADROOM CHECK (only if `RUN_HEADROOM = True`; README A8, A10)

Clean histories only, never injected conditions. For each candidate (Qwen2.5-1.5B, 3B, 7B, the 4th model, Qwen2.5-14B-AWQ,
Qwen3-8B and Qwen3-14B-AWQ, both non-thinking) at greedy and at T 0.7: clean new-error rate at the injection measurement point
(40 samples, 95% CI), turn-0 lookup accuracy (40), free-run step accuracy (20 rollouts) and an estimated full-run time. Raw
outputs are saved. The pre-registered rule (README A10) then picks each model's decoding and the main models (all eligible,
at most 4, at least 3) and writes `headroom_decision.json`.

**Backend parity (README A10, `RUN_PARITY`):** for q15 and q3, the 40 turn-0 and 40 clean-probe prompts greedy with vLLM and
with transformers, same token ids. More than 10% differing turn-0 outputs is flagged loudly in the table (clean-probe agreement is reported). Exact prompts are saved
in `OUT/parity/prompts_<model>.jsonl` for offline comparison.
"""),
    code("""
s4 = 'p35' if SLOT4 == 'phi' or (SLOT4 == 'auto' and 'HF_TOKEN' not in os.environ) else 'l3'
dec_path = OUT / 'headroom_decision.json'
if RUN_HEADROOM and dec_path.exists():
    print('headroom_decision.json already exists (from this run or RESUME_FROM) - not recomputed')
elif RUN_HEADROOM:
    sys.path.insert(0, str(WORK))
    from ec.selection import choose, parity_compare, table
    reports, par = {}, {}
    for m in ('q15', 'q3', 'q7', s4, 'q14a', 'qw3_8b', 'qw3_14a'):
        if m in ('q15', 'q3') and RUN_PARITY:
            if BACKEND == 'hf':
                print(f'parity check for {m} not run: vLLM is not available (BACKEND = hf)')
            else:
                rc_v, rc_h = step(m, 'parity', backend='vllm'), step(m, 'parity', backend='hf')
                pv, ph = OUT / 'parity' / f'parity_vllm_{m}.jsonl', OUT / 'parity' / f'parity_hf_{m}.jsonl'
                if rc_v == 0 and rc_h == 0 and pv.exists() and ph.exists():
                    par[m] = parity_compare([json.loads(l) for l in open(pv)], [json.loads(l) for l in open(ph)])
                    print('PARITY', m, json.dumps(par[m]))
                else:
                    par[m] = {'by_kind': {}, 'flag': True, 'note': f'parity run failed (vllm rc {rc_v}, hf rc {rc_h})'}
                    print('PARITY', m, 'FAILED TO RUN - flagged')
        rc = step(m, 'headroom', delete=True)
        if rc != 0 and m == 'l3' and SLOT4 == 'auto':
            print('Llama headroom failed (access?) - using Phi-3.5 as the 4th model'); s4 = 'p35'
            rc = step('p35', 'headroom', delete=True); m = 'p35'
        rp = OUT / 'headroom' / f'headroom_{m}.json'
        reports[m] = json.loads(rp.read_text()) if rc == 0 and rp.exists() else None
    decision = choose(reports, slot4=s4, parity=par)
    decision['slot4_reason'] = {'flag': SLOT4, 'hf_token': 'HF_TOKEN' in os.environ}
    dec_path.write_text(json.dumps(decision, indent=1))
    Path(str(dec_path) + '.sha256').write_text(hashlib.sha256(dec_path.read_bytes()).hexdigest() + '\\n')
    print('\\n==== HEADROOM CHECK ====')
    print(table(decision))
if dec_path.exists():
    print('decision:', json.loads(dec_path.read_text())['main_models'], json.loads(dec_path.read_text())['decoding'])
"""),
    md("""
## FULL RUN (only if `RUN_FULL = True`; README A8-A11)

Runs the main models in `MODELS_ONLY` (team split, README A11.2) or, if it is None, the `SESSION` group. Per model: its own
free run (self-error pool), then all injection conditions. Foreign errors come from the fixed headroom pools (A11.3). Each
2-GPU model runs with custom all-reduce off and eager mode only (A11.1). If a phase fails, the model is stopped and marked
(`failed_<model>_<phase>.json`); a later resume must use the identical engine settings. `run_manifest.json` records the
notebook build, `MODELS_ONLY`, engine settings, vLLM version, GPU type and the decision checksum (A11.4). No analysis here.
"""),
    code("""
if RUN_FULL:
    sys.path.insert(0, str(WORK))
    from ec.gpu import MODELS as GM
    if not VLLM_OK:
        raise RuntimeError(f'the full run needs vLLM (README A11.1); it is not available here: {VLLM_REASON}')
    side = Path(str(dec_path) + '.sha256')
    if not (dec_path.exists() and side.exists() and side.read_text().split()[0] == hashlib.sha256(dec_path.read_bytes()).hexdigest()):
        raise RuntimeError('headroom_decision.json missing or checksum mismatch: attach the headroom output (RESUME_FROM = "auto")')
    dec_sha = hashlib.sha256(dec_path.read_bytes()).hexdigest()
    fixed = json.loads((WORK / 'data' / 'foreign_pools_a11.json').read_text())
    if dec_sha != fixed['headroom_decision_sha256']:
        raise RuntimeError(f'headroom_decision.json {dec_sha[:16]} is not the A10 decision the foreign pools were fixed for '
                           f"({fixed['headroom_decision_sha256'][:16]}) - wrong input attached?")
    D = json.loads(dec_path.read_text())
    if not D['full_run_allowed']:
        raise RuntimeError(f"fewer than 3 main models pass the headroom rule ({D['main_models']}) - full run not started; stop and discuss (README A10)")
    main, dec = D['main_models'], D['decoding']
    if MODELS_ONLY is not None:
        bad = [m for m in MODELS_ONLY if m not in main]
        if bad or not MODELS_ONLY or len(set(MODELS_ONLY)) != len(MODELS_ONLY):
            raise RuntimeError(f'MODELS_ONLY {MODELS_ONLY} must be a non-empty list of distinct main models from headroom_decision.json: {main} (README A11.2)')
        todo = list(MODELS_ONLY)
    else:
        one = [m for m in main if GM[m][2] == 1]; two = [m for m in main if GM[m][2] == 2]
        todo = one if SESSION == 1 else two if SESSION == 2 else one + two
    s4m = next((m for m in main if m in ('l3', 'p35')), None)
    (OUT / 'slot4.json').write_text(json.dumps({'slot4': s4m, 'main_models': main, 'decoding': dec}))
    print('main models:', main, '| this run:', todo, '| decoding:', {m: dec[m] for m in todo}, '| build', BUILD_ID[:16])
    vllm_version = pkg_version('vllm')
    gpu = subprocess.run([sys.executable, '-c', 'import torch; print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])'],
                         capture_output=True, text=True).stdout.strip()
    status, failures = {}, []
    def write_manifest():
        engines = {m: (json.loads((OUT / f'engine_{m}.json').read_text()) if (OUT / f'engine_{m}.json').exists() else None) for m in todo}
        man = {'build_id': BUILD_ID, 'models_only': MODELS_ONLY, 'models_run': todo, 'session': SESSION, 'main_models': main,
               'decision_sha256': dec_sha, 'decoding': {m: dec[m] for m in todo}, 'engines': engines,
               'vllm_version': vllm_version, 'gpu': gpu, 'status': status, 'failures': failures,
               'foreign_pools_sha256': hashlib.sha256((WORK / 'data' / 'foreign_pools_a11.json').read_bytes()).hexdigest(),
               'written': time.strftime('%Y-%m-%d %H:%M:%S')}
        mp = OUT / 'run_manifest.json'
        mp.write_text(json.dumps(man, indent=1, sort_keys=True))
        Path(str(mp) + '.sha256').write_text(hashlib.sha256(mp.read_bytes()).hexdigest() + '\\n')
    if RUN_THINKING:
        print('thinking model not run (README A11.3: not part of the team split)')
    with open(OUT / 'run.log', 'a') as log:
        log.write(f'===== full run: build {BUILD_ID}, MODELS_ONLY {MODELS_ONLY}, run {todo}, decoding {dec}, decision {dec_sha}\\n')
    for m in todo:
        status[m] = 'running'; write_manifest()
        for ph in ('freerun', 'inject'):
            rc = step_dec(m, ph, ph == 'inject', dec[m])
            if rc != 0:                     # README A11.1: stop this model, mark it; no retry with other settings
                why = 'engine signature differs from the existing data of this model (engine lock)' if rc == 3 else f'exit code {rc}'
                fail = {'model': m, 'phase': ph, 'rc': rc, 'reason': why, 'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                        'engine': json.loads((OUT / f'engine_{m}.json').read_text()) if (OUT / f'engine_{m}.json').exists() else None}
                fp = OUT / f'failed_{m}_{ph}_{time.strftime("%Y%m%d-%H%M%S")}.json'
                fp.write_text(json.dumps(fail, indent=1))
                failures.append(fail); status[m] = f'failed in {ph}'
                print('!' * 80, f'\\n!!! {m} STOPPED: {ph} failed ({why}). Marked in {fp.name}. A resume must use identical engine settings.\\n' + '!' * 80)
                with open(OUT / 'run.log', 'a') as log:
                    log.write(f'===== !!! {m} STOPPED in {ph}: {why}\\n')
                break
        else:
            status[m] = 'complete'
        write_manifest()
    print('status:', status)
    print('Download error-cascade-out and send it back. The analysis runs locally on the merged outputs (tools/merge_team.py).')
"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
if __name__ == "__main__":
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", OUT, {k: v[:16] for k, v in SHA.items()})
