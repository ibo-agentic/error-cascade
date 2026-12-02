"""Builds notebooks/contagion.ipynb (contagion test: Qwen3-8B fp16, vLLM, six arms, greedy by default; DECODING = 't07' is the pre-registered
fallback). Project files are embedded as exact string literals and SHA-256-verified on Kaggle (as in the Stage 1c / pilot notebooks); the vLLM
install cell is the Stage 1c cell, verbatim. Their code (Sinha et al.) is NOT embedded: ec.sinha clones it at the pinned commit d95e009 and
checks the file hashes. tests/test_contagion_notebook.py executes every cell of the generated notebook with a mock model."""
import hashlib, importlib.util, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["ec/__init__.py", "ec/task.py", "ec/histories.py", "ec/selection.py", "ec/gpu.py", "ec/sinha.py", "ec/pilot_seeds.py", "ec/contagion.py",
         "data/dictionary.json", "data/stage2_pilot_seeds.json", "data/contagion_seeds.json", "data/contagion_switch_template.txt",
         "data/contagion_S1_template.txt", "data/contagion_S2_template.txt"]
RAW = {k: (ROOT / k).read_bytes() for k in FILES}
SHA = {k: hashlib.sha256(v).hexdigest() for k, v in RAW.items()}
TEXT = {k: v.decode("utf-8") for k, v in RAW.items()}
OUT = ROOT / "notebooks" / "contagion.ipynb"

_spec = importlib.util.spec_from_file_location("stage1c_builder", ROOT / "kaggle" / "build_sinha_notebook.py")
B1C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(B1C)
INSTALL_CELL = B1C.INSTALL_CELL
BUILD_ID = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n") + json.dumps(SHA, sort_keys=True).encode()
                          + "".join(INSTALL_CELL["source"]).encode() + b"contagion-v1").hexdigest()


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)}


def file_cell(name):
    return code(f"# ---- project file {name} (exact bytes, SHA-256 {SHA[name][:16]}...; verified below) ----\n"
                f"(WORK / {name!r}).parent.mkdir(parents=True, exist_ok=True)\n"
                f"(WORK / {name!r}).write_text({TEXT[name]!r}, encoding='utf-8', newline='')\n"
                f"print('wrote', {name!r}, (WORK / {name!r}).stat().st_size, 'bytes')")


cells = [
    code(f"""
BUILD_ID = {BUILD_ID!r}   # notebook version (written into the run manifest)
DECODING = 'greedy'    # 'greedy' (primary: n = 400 per arm, seed block 810M) | 't07' (pre-registered fallback: T 0.7, top-p 0.8, n = 800, block 811M)
MAX_MODEL_LEN = 8192   # vLLM max_model_len; every prompt + 1024 output tokens must fit (checked with the real tokenizer before any generation)
N_SAMPLES = None       # None = pre-registered n (F/N arms 800, P arms 400 greedy / 800 t07; pilot 50); set only for a test run
TP = 2                 # tensor parallel size (Kaggle T4 x2)
RUN = True             # False only to test the cells
TRY_VLLM = True        # the run needs vLLM; False only to test the cells (read by the Stage 1c install cell)
RESUME_FROM = None     # e.g. '/kaggle/input/<earlier-output>/results/contagion': finished arm files (checksum-verified) are copied in and skipped
import os, sys, json, hashlib, shutil, subprocess, time, re   # re: used by the (Stage 1c, verbatim) vLLM install cell
from pathlib import Path
assert DECODING in ('greedy', 't07'), DECODING
WORK = Path('/tmp/ec'); OUT = Path('/kaggle/working/results/contagion')
for p in (WORK / 'ec', WORK / 'data', WORK / 'hf', OUT):
    p.mkdir(parents=True, exist_ok=True)
os.environ['HF_HOME'] = str(WORK / 'hf'); os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
"""),
    md("""
# Contagion test: Qwen3-8B, six arms (F0 F1 N0 N1 P0 P1), 100 prior turns + target turn 101

Does a history of the model's own near-miss mistakes on a **different** task (word reversal = far, value lookup = near) hurt the running sum, versus the same
history done correctly? P0/P1 are the Sinha positive control (clean vs transient noise p = 1.0). Spec: `results/contagion_prereg.md`.

* Qwen3-8B fp16, thinking off (0 think tags required), vLLM with `disable_custom_all_reduce=True`, `enforce_eager=True`.
* `DECODING = 'greedy'` (F0 F1 N0 N1 n = 800 paired seeds, P0 P1 n = 400, seeds from the 810M block) or `'t07'` (the pre-registered fallback if H0 fails under greedy: T = 0.7, top-p = 0.8, all six arms n = 800, fresh 811M block).
* **Automatic headroom pilot first (same process, same model load):** arms F0 and N0 only, n = 50 each (block 812M), 80 source turns + R running-sum turns for R = 20, 40, 10 in that order;
  the first R with both G1 accuracies within 30-85% is used for all F/N arms of the main run (else the R closest to the band, flagged *headroom marginal*). Pilot outputs sit in `headroom_pilot/` and never enter the analysis.
* Every arm is a resumable file `contagion_<decoding>_<main|pilotR..>_<arm>.jsonl` with a `.sha256`; `run_manifest_contagion_<decoding>_main.json` lists all checksums and the chosen R.
* **Before any generation** every prompt of every arm is tokenized with the real tokenizer: the run aborts if any prompt + 1024 output tokens exceeds `max_model_len`; per-arm mean and max prompt tokens are printed, and F0 vs F1 and N0 vs N1 must agree within 1% or the run stops.

**Run:** Accelerator = **GPU T4 x2**, Internet = **On**. **Save Version -> Save & Run All (Commit)**, then download `results/contagion` and analyse locally with `analysis/analyze_contagion.py`.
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
# ---- seeds must not overlap Stage 1 / Stage 1c / the pilot block / data/stage2_seeds.json (refuses otherwise) ----
sys.path.insert(0, str(WORK))
from ec import contagion as C
SEEDS = C.check_seeds()
SEEDS_USED, N_P = C.main_seeds(SEEDS, DECODING, N_SAMPLES)
PILOT_SEEDS = C.select_seeds(SEEDS, DECODING, 'pilot', min(C.N_PILOT, N_SAMPLES) if N_SAMPLES else None)
print('contagion seeds ok: blocks', SEEDS['ranges'], '| this run:', DECODING, '| F/N arms n =', len(SEEDS_USED), '| P arms n =', N_P, '| headroom pilot n =', len(PILOT_SEEDS), 'R candidates', C.R_ORDER)
print('switch-template diff vs Sinha START_TEMPLATE instruction lines:')
print('\\n'.join(C.switch_diff()))
"""),
    code("""
# ---- resume: copy checksum-verified finished files from an earlier output ----
if RESUME_FROM:
    from ec import gpu as G
    for sub in ('', 'headroom_pilot'):
        (OUT / sub).mkdir(exist_ok=True)
        for f in sorted((Path(RESUME_FROM) / sub).glob('contagion_*.jsonl')):
            if G.done(f) and not (OUT / sub / f.name).exists():
                shutil.copy(f, OUT / sub / f.name); shutil.copy(str(f) + '.sha256', OUT / sub / (f.name + '.sha256')); print('resumed', sub, f.name)
    for f in sorted(Path(RESUME_FROM).glob('engine_contagion_*.json*')):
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
    cmd = [sys.executable, '-m', 'ec.contagion', 'run', '--out', str(OUT), '--paper-dir', str(WORK / 'paper_code'), '--build-id', BUILD_ID,
           '--decoding', DECODING, '--tp', str(TP), '--max-model-len', str(MAX_MODEL_LEN)] + (['--n', str(N_SAMPLES)] if N_SAMPLES else [])
    t0 = time.time()
    with open(OUT / 'run.log', 'a') as log:
        log.write(f'===== contagion {DECODING} {time.strftime("%Y-%m-%d %H:%M:%S")} build {BUILD_ID}\\n')
        p = subprocess.Popen(cmd, cwd=str(WORK), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        TAIL = []
        for line in p.stdout:
            print(line, end=''); log.write(line); log.flush(); TAIL = (TAIL + [line.rstrip()])[-12:]
        RUN_RC = p.wait()
        log.write(f'===== exit code {RUN_RC}\\n')
    print(f'run finished in {(time.time() - t0) / 60:.0f} min, exit code {RUN_RC}')
    if RUN_RC != 0:
        raise RuntimeError(f'the run failed (exit code {RUN_RC}); details above and in run.log. Re-run this notebook to resume. Last output: ' + ' | '.join(TAIL))
"""),
    code("""
# ---- verification: per-arm mean / max prompt tokens (F0 vs F1, N0 vs N1 within 1%), 0 think tags, manifest ----
CHECK = C.summary_checks(OUT, DECODING)
MAN = json.loads((OUT / f'run_manifest_contagion_{DECODING}_main.json').read_text())
print('manifest:', {k: MAN[k] for k in ('build_id', 'decoding', 'n', 'n_P', 'R', 'headroom_marginal', 'arms', 'engine', 'revision', 'max_model_len')})
print('headroom pilot:', json.dumps(MAN['pilot_selection']['accuracy']), '-> R =', MAN['R'], '(HEADROOM MARGINAL)' if MAN['headroom_marginal'] else '')
for name, h in MAN['files'].items():
    assert hashlib.sha256((OUT / name).read_bytes()).hexdigest() == h, name
    print('checksum ok', name, h[:16])
print(f"outputs checked: {CHECK['outputs']}; with <think> or </think>: {CHECK['think_tag_outputs']}")
if CHECK['think_tag_outputs']:
    raise RuntimeError(f"PROTOCOL FAILURE: {CHECK['think_tag_outputs']} of {CHECK['outputs']} outputs contain think tags (results were saved)")
print('OK: 0 think tags; prompt lengths matched. Download results/contagion and run analysis/analyze_contagion.py.')
"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
if __name__ == "__main__":
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", OUT, "build", BUILD_ID[:16], {k: v[:12] for k, v in SHA.items()})
