"""Builds the ONE Stage 5 notebook (the model FIXED in the notebook so nobody edits anything on Kaggle):
    notebooks/stage5_qwen25_14b_awq.ipynb      Qwen/Qwen2.5-14B-Instruct-AWQ (4-bit AWQ), arms W0 W1 FU0 FU1
Same machinery as the Stage 3 / Stage 4 notebooks (project files embedded as exact string literals and SHA-256-verified on Kaggle; the vLLM install cell is the Stage 1c cell, verbatim; the
Hugging Face token check is Stage 3's cell, imported from notebooks/build_stage3_notebook.py and inactive here: the model is ungated). Their code (Sinha et al.) is NOT embedded: ec.sinha clones
it at the pinned commit. Extra cells: the context-overflow guard and the render gate run inside the run (ec/stage5.py), the resume cell, the think-tag protocol check, and a cell that records which
quantization kernel vLLM used (from the run log; recorded, never a stop).
IDs: COMMON_ID = SHA-256 of this builder, every embedded file and the install cell; BUILD_ID = SHA-256 of COMMON_ID + the model (repo, revision). Both are in the FIRST cell and in the run manifest;
analysis/analyze_stage5.py checks them. tests/test_stage5.py executes every cell of the notebook with a mock model."""
import hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "notebooks"))
import build_stage3_notebook as B3  # noqa: E402  (install cell, HF check, cell helpers; importing it only reads files)
from ec import stage5 as T  # noqa: E402

FILES = ["ec/__init__.py", "ec/task.py", "ec/histories.py", "ec/selection.py", "ec/gpu.py", "ec/sinha.py", "ec/pilot_seeds.py", "ec/contagion.py", "ec/stage3.py", "ec/stage4.py", "ec/stage5.py",
         "data/dictionary.json", "data/stage2_pilot_seeds.json", "data/contagion_seeds.json", "data/stage3_seeds.json", "data/stage4_seeds.json", "data/stage4_grid_template.txt", "data/stage5_seeds.json"]
RAW = {k: (ROOT / k).read_bytes() for k in FILES}
SHA = {k: hashlib.sha256(v).hexdigest() for k, v in RAW.items()}
TEXT = {k: v.decode("utf-8") for k, v in RAW.items()}
INSTALL_CELL, HF_CHECK = B3.INSTALL_CELL, B3.HF_CHECK
COMMON_ID = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n") + json.dumps(SHA, sort_keys=True).encode()
                           + "".join(INSTALL_CELL["source"]).encode() + HF_CHECK.encode() + b"stage5-v1").hexdigest()
MODEL = T.MODEL_KEY
NOTEBOOK = ROOT / "notebooks" / "stage5_qwen25_14b_awq.ipynb"


def build_id(model=MODEL):
    repo, rev, family, _ = T.MODELS[model]
    return hashlib.sha256(COMMON_ID.encode() + f"|{model}|{repo}|{rev}|{family}".encode() + b"|stage5-model").hexdigest()


md, code = B3.md, B3.code


def file_cell(name):
    return code(f"# ---- project file {name} (exact bytes, SHA-256 {SHA[name][:16]}...; verified below) ----\n"
                f"(WORK / {name!r}).parent.mkdir(parents=True, exist_ok=True)\n"
                f"(WORK / {name!r}).write_text({TEXT[name]!r}, encoding='utf-8', newline='')\n"
                f"print('wrote', {name!r}, (WORK / {name!r}).stat().st_size, 'bytes')")


def notebook(model=MODEL):
    repo, rev, family, role = T.MODELS[model]
    cells = [
        code(f"""
BUILD_ID = {build_id(model)!r}   # notebook version (this model); written into the run manifest
COMMON_ID = {COMMON_ID!r}   # the frozen code of this notebook; written into the run manifest
MODEL_KEY = {model!r}
MODEL_NAME = {repo!r}   # model FIXED in this notebook: nothing to edit on Kaggle
REVISION = {rev!r}
GATED_KEYS = {list(T.GATED)!r}   # ungated: no Hugging Face token needed
MAX_MODEL_LEN = 8192   # vLLM max_model_len; every prompt + 1024 output tokens must fit (context-overflow guard, real tokenizer, before any generation)
N_SAMPLES = None       # None = pre-registered n (W arms 400, F arms 600; pilot 100); set only for a test run
TP = 2                 # tensor parallel size (Kaggle T4 x2)
RUN = True             # False only to test the cells
TRY_VLLM = True        # the run needs vLLM; False only to test the cells (read by the Stage 1c install cell)
RESUME_FROM = None     # e.g. '/kaggle/input/<earlier-output>/results/stage5/{model}': finished arm files (checksum-verified) are copied in and skipped
import os, sys, json, hashlib, shutil, subprocess, time, re   # re: used by the (Stage 1c, verbatim) vLLM install cell
from pathlib import Path
WORK = Path('/tmp/ec'); OUT = Path('/kaggle/working/results/stage5') / MODEL_KEY
for p in (WORK / 'ec', WORK / 'data', WORK / 'hf', OUT):
    p.mkdir(parents=True, exist_ok=True)
os.environ['HF_HOME'] = str(WORK / 'hf'); os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
print('Stage 5 notebook for', MODEL_NAME, '@', REVISION[:8], '| BUILD_ID', BUILD_ID[:16], '| COMMON_ID', COMMON_ID[:16])
""" + HF_CHECK),
        md(f"""
# Stage 5: {repo} (4-bit AWQ; model fixed; nothing to edit)

Scale check, spec `results/stage5_prereg.md`. Role of this model: {role}. Greedy decoding, vLLM (the 4-bit AWQ weights are detected from the model config; on a T4 vLLM 0.26.0 uses its Marlin kernel), `disable_custom_all_reduce=True`, `enforce_eager=True`, `tensor_parallel_size=2`, `max_model_len=8192` (the Stage 3 / 4 settings). The 4-bit weights are a different setting from the fp16 7-8B runs (stated in advance in the pre-registration).

* **Within-task arms (K moves per turn, L history turns, target turn L+1):** W0 clean, W1 transient corruption on every turn (a fresh non-zero offset in +-1..5 on one random coordinate). n = 400 each.
* **Far-contagion arms (80 word-reversal source turns, then R clean grid turns, target at grid turn R+1), NO task marker:** FU0 / FU1; 0 = correct, 1 = near-miss wrong source answers. n = 600 each. The system prompt describes both tasks.
* **Automatic headroom pilot first (same process, same model load; n = 100 per setting):** W0 at (K, L) = (2,100), (2,50), (1,100), (3,50), (1,50), (3,100) (first setting with W0 accuracy in 30-85%), then FU0 at R = 40, 20, 10, 80 at the chosen K (first R in the band). **If either pilot finds no qualifying setting the run stops with "NOT TESTABLE"** (pilot outputs and selections are saved; there is no replacement model and no main run).
* **Sanity gate (after the pilot, before any main-run generation):** the run stops with "SANITY GATE FAILED" (pilot saved, manifest says so) if the parse-failure rate of any pilot arm is above 20%.
* **Context-overflow guard (amendment A12):** every prompt is tokenized with the real tokenizer (the model's own chat template); a pilot setting whose prompts + 1024 output tokens would exceed `max_model_len` is skipped (not qualifying) and the pilot moves on; the main run can never overflow. Paired arms must agree within 1% in mean prompt length. Render gate on every arm. Zero think tags is a protocol check.
* Every arm is a resumable file `stage5_<model>_<main|pilot..>_<arm>.jsonl` with a `.sha256`; `run_manifest_stage5_<model>_main.json` lists all checksums, the chosen K, L, R, the pilot selections, the gate result, BUILD_ID and COMMON_ID. After the run, `quantization_check.json` records which quantization kernel and which KV-cache size the vLLM log reports.

**Run:** Accelerator = **GPU T4 x2**, Internet = **On**, no secret needed. **Save Version -> Save & Run All (Commit)**, then download `results/stage5/{model}` and analyse with `analysis/analyze_stage5.py`; commit the outputs zip as evidence. Stage 5 is NOT merged into Stage 4's claim counting.
"""),
    ]
    cells += [file_cell(name) for name in FILES]
    cells += [
        code(f"""
# ---- verify the project files (FATAL if missing or different) ----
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
    raise RuntimeError('project files missing or not identical to the tested repo files - re-run the cells above. ' + '; '.join(problems))
(OUT / 'code').mkdir(exist_ok=True)
for name in EXPECTED:
    shutil.copy(WORK / name, OUT / 'code' / Path(name).name)
print('all', len(EXPECTED), 'project files verified')
"""),
        INSTALL_CELL,
        code("""
# ---- seeds must not overlap Stage 1 / 1c / the Stage 2 pilot block / the contagion blocks / the Stage 3 and Stage 4 blocks / data/stage2_seeds.json (refuses otherwise) ----
sys.path.insert(0, str(WORK))
from ec import stage5 as T
assert T.MODELS[MODEL_KEY][:2] == (MODEL_NAME, REVISION), 'the notebook model differs from the registry'
SEEDS = T.check_seeds()
print('stage 5 seeds ok: blocks', SEEDS['ranges'], '| model', MODEL_KEY, '| n per unit', T.N_UNIT if not N_SAMPLES else N_SAMPLES, '| pilot n', min(T.N_PILOT, N_SAMPLES) if N_SAMPLES else T.N_PILOT,
      '| (K, L) candidates', T.SETTINGS_W, 'R candidates', T.R_ORDER)
"""),
        code("""
# ---- resume: copy checksum-verified finished files from an earlier output ----
if RESUME_FROM:
    from ec import gpu as G
    for sub in ('', 'headroom_pilot'):
        (OUT / sub).mkdir(exist_ok=True)
        for f in sorted((Path(RESUME_FROM) / sub).glob('stage5_*.jsonl')) + sorted((Path(RESUME_FROM) / sub).glob('pilot_selection_*.json')):
            if G.done(f) and not (OUT / sub / f.name).exists():
                shutil.copy(f, OUT / sub / f.name); shutil.copy(str(f) + '.sha256', OUT / sub / (f.name + '.sha256')); print('resumed', sub, f.name)
    for f in sorted(Path(RESUME_FROM).glob('engine_stage5_*.json*')):
        if not (OUT / f.name).exists():
            shutil.copy(f, OUT / f.name)
"""),
        code("""
# ---- the run: one process (their code is cloned at the pinned commit by ec.sinha and hash-checked) ----
RUN_RC = None
if RUN:
    if not VLLM_OK:
        raise RuntimeError(f'the run needs vLLM; it is not available here: {VLLM_REASON}')
    env = dict(os.environ, PYTHONPATH=str(WORK), PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', VLLM_WORKER_MULTIPROC_METHOD='spawn')
    cmd = [sys.executable, '-m', 'ec.stage5', 'run', '--model', MODEL_KEY, '--out', str(OUT), '--paper-dir', str(WORK / 'paper_code'), '--build-id', BUILD_ID, '--common-id', COMMON_ID,
           '--tp', str(TP), '--max-model-len', str(MAX_MODEL_LEN)] + (['--n', str(N_SAMPLES)] if N_SAMPLES else [])
    t0 = time.time()
    with open(OUT / 'run.log', 'a') as log:
        log.write(f'===== stage5 {MODEL_KEY} {time.strftime("%Y-%m-%d %H:%M:%S")} build {BUILD_ID} common {COMMON_ID}\\n')
        p = subprocess.Popen(cmd, cwd=str(WORK), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        TAIL = []
        for line in p.stdout:
            print(line, end=''); log.write(line); log.flush(); TAIL = (TAIL + [line.rstrip()])[-12:]
        RUN_RC = p.wait()
        log.write(f'===== exit code {RUN_RC}\\n')
    print(f'run finished in {(time.time() - t0) / 60:.0f} min, exit code {RUN_RC}')
    if RUN_RC == 5:
        raise RuntimeError('NOT TESTABLE: no pilot setting reached 30-85% accuracy (or none fits the context window), so by the pre-registration Stage 5 is reported as not testable and stops (there is no replacement model). '
                           'No main-run generation was done; the pilot outputs and selections are saved (headroom_pilot/, run manifest status NOT_TESTABLE). Last output: ' + ' | '.join(TAIL))
    if RUN_RC == 4:
        raise RuntimeError('SANITY GATE FAILED: the parse-failure rate of a pilot arm is above 20%. No main-run generation was done; the pilot outputs and the gate result are saved (run manifest status SANITY_GATE_FAILED). '
                           'A written amendment is needed before continuing. Last output: ' + ' | '.join(TAIL))
    if RUN_RC != 0:
        raise RuntimeError(f'the run failed (exit code {RUN_RC}); details above and in run.log. Re-run this notebook to resume. Last output: ' + ' | '.join(TAIL))
"""),
        code("""
# ---- which quantization kernel did vLLM use? (recorded from the run log; never a stop: the data are already saved) ----
from ec import gpu as G
LOGTXT = (OUT / 'run.log').read_text(errors='replace') if (OUT / 'run.log').exists() else ''
QLINES = [l.strip()[:300] for l in LOGTXT.splitlines() if re.search(r'LinearKernel|AutoAWQ|AWQ|[Mm]arlin|quantization', l) and 'flash' not in l.lower()]
KVLINES = [l.strip()[:300] for l in LOGTXT.splitlines() if re.search(r'KV cache|Maximum concurrency|[Mm]odel loading took', l)]
QCHECK = {'kv_cache_lines': KVLINES[:10], 'kernel_lines': QLINES[:20], 'marlin_kernel_reported': any('MarlinLinearKernel' in l for l in QLINES),
          'fallback_warning': any(('Falling back' in l or 'unoptimized AWQ' in l) for l in QLINES), 'expected': 'MarlinLinearKernel for AutoAWQMarlinLinearMethod (vLLM 0.26.0, compute capability 7.5)'}
G.write_json(OUT / 'quantization_check.json', QCHECK)
print('quantization lines in the log:', QLINES[:6] or 'none found')
print('KV cache / memory lines in the log:', KVLINES[:6] or 'none found')
print('Marlin kernel reported:', QCHECK['marlin_kernel_reported'], '| fallback warning:', QCHECK['fallback_warning'])
if QCHECK['fallback_warning'] or (RUN and not QCHECK['marlin_kernel_reported']):
    print('WARNING: the log does not show the expected Marlin AWQ kernel (see quantization_check.json); the results are saved and the analysis report will state this.')
"""),
        code("""
# ---- verification: per-arm mean / max prompt tokens (paired arms within 1%), think tags (protocol check), manifest, checksums ----
CHECK = T.summary_checks(OUT, MODEL_KEY)
MAN = json.loads(T.manifest_path(OUT, MODEL_KEY).read_text())
assert MAN['status'] == 'complete' and MAN['build_id'] == BUILD_ID and MAN['common_id'] == COMMON_ID and MAN['sanity_gate']['passed']
print('manifest:', {k: MAN[k] for k in ('build_id', 'common_id', 'model_key', 'revision', 'n', 'K', 'L', 'R', 'engine', 'max_model_len')})
print('headroom pilot W0 by (K, L):', json.dumps(MAN['pilot_selection_W']['accuracy']), '-> (K, L) =', (MAN['K'], MAN['L']))
print('headroom pilot FU0 by R (K = %s):' % MAN['K'], json.dumps(MAN['pilot_selection_F']['accuracy']), '-> R =', MAN['R'])
print('sanity gate:', json.dumps(MAN['sanity_gate']))
for name, h in MAN['files'].items():
    assert hashlib.sha256((OUT / name).read_bytes()).hexdigest() == h, name
    print('checksum ok', name, h[:16])
print(f"outputs checked: {CHECK['outputs']}; with <think> or </think>: {CHECK['think_tag_outputs']}")
if CHECK['think_tag_outputs']:
    raise RuntimeError(f"PROTOCOL FAILURE: {CHECK['think_tag_outputs']} of {CHECK['outputs']} outputs contain think tags (results were saved)")
print('OK: sanity gate passed; prompt lengths matched; 0 think tags. Download ' + str(OUT.name) + ' and run analysis/analyze_stage5.py.')
"""),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


NB = notebook()
NOTEBOOKS = {MODEL: NOTEBOOK}
NBS = {MODEL: NB}

if __name__ == "__main__":
    NOTEBOOK.write_text(json.dumps(NB, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", NOTEBOOK.name, "BUILD_ID", build_id())
    print("COMMON_ID", COMMON_ID)
