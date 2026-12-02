"""Builds kaggle/sinha_replication_stage1c.ipynb (results/stage1c_prereg.md). Project files are embedded as exact string
literals and SHA-256-verified on Kaggle (as in the Stage 1 notebook); the vLLM install cell is the Stage 1 cell, verbatim.
Their code is NOT embedded (their repo has no license): ec.sinha clones it at the pinned commit and checks the file hashes.
tests/test_stage1c.py checks the generated notebook against the repo."""
import hashlib, importlib.util, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["ec/__init__.py", "ec/task.py", "ec/histories.py", "ec/selection.py", "ec/gpu.py", "ec/sinha.py", "data/dictionary.json"]
RAW = {k: (ROOT / k).read_bytes() for k in FILES}
SHA = {k: hashlib.sha256(v).hexdigest() for k, v in RAW.items()}
TEXT = {k: v.decode("utf-8") for k, v in RAW.items()}
OUT = ROOT / "kaggle" / "sinha_replication_stage1c.ipynb"
BUILD_ID = hashlib.sha256((Path(__file__).read_bytes().replace(b"\r\n", b"\n") + json.dumps(SHA, sort_keys=True).encode())).hexdigest()

_spec = importlib.util.spec_from_file_location("stage1_builder", ROOT / "kaggle" / "build_notebook.py")
B1 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(B1)
_S1_INSTALL = next(c for c in B1.nb["cells"] if c["cell_type"] == "code" and "".join(c["source"]).startswith("# ---- optional vLLM install"))
# The Stage 1 install cell relies on imports made in Stage 1's first cell (re, json, sys, subprocess). Stage 1c makes the cell
# self-contained: its own imports first, then the Stage 1 cell verbatim (two Kaggle runs failed with "NameError: name 're'").
INSTALL_CELL = {**_S1_INSTALL, "source": ["import re, json, sys, subprocess   # this cell's own imports (self-contained)\n"]
                + list(_S1_INSTALL["source"])}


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
    md("""
# Stage 1c "sinha-replication": Sinha et al. filled-history injection, dual grading (results/stage1c_prereg.md)

Qwen3-8B (thinking off), their `add_noise_to_ground_truth` with p in {0, 0.1, 0.25, 0.5, 0.75, 1.0}, fill_history, target
step 99 (turn 100), 400 samples per p, T 0.7 / top-p 0.8. Every answer is graded against the shown AND the true previous total.

**Run:** Accelerator = **GPU T4 x2**, Internet = **On** (vLLM install, model download, and their code from GitHub). Keep
`RUN_STAGE1C = True`, then **Save Version -> Save & Run All (Commit)**. Download `stage1c-out` and send it back; the analysis
runs locally (`python analyze_stage1c.py <folder>`). If a run stopped, attach its output and set `RESUME_FROM` to it (or
`'auto'`): finished p values are skipped, and the engine settings must be identical.
"""),
    code(f"""
RUN_STAGE1C = True     # results/stage1c_prereg.md: the whole run (6 p values x 400 samples)
N_SAMPLES = 400        # pre-registered; change only for a test run (a test run's output is not analysed)
RESUME_FROM = None     # None | 'auto' (every folder under /kaggle/input holding run_manifest_stage1c.json or stage1c_p*.jsonl) | a path
TRY_VLLM = True        # the run needs vLLM; False only to test the cells
BUILD_ID = {BUILD_ID!r}   # notebook version (written into run_manifest_stage1c.json)
import os, sys, json, hashlib, shutil, subprocess, time, re   # re: used by the (Stage 1, verbatim) vLLM install cell
from pathlib import Path
WORK = Path('/tmp/ec'); OUT = Path('/kaggle/working/stage1c-out')
for p in (WORK / 'ec', WORK / 'data', WORK / 'hf', OUT):
    p.mkdir(parents=True, exist_ok=True)
os.environ['HF_HOME'] = str(WORK / 'hf'); os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
def resume_sources(spec):
    if not spec:
        return []
    if spec == 'auto':
        hits = list(Path('/kaggle/input').rglob('stage1c_p*.jsonl')) + list(Path('/kaggle/input').rglob('engine_stage1c_*.json'))
        return sorted({{p.parent for p in hits}}, key=str)
    return [Path(spec)]
for src in resume_sources(RESUME_FROM):
    n = 0
    for p in src.iterdir():
        if p.is_file() and p.suffix in ('.jsonl', '.json', '.sha256') and not (OUT / p.name).exists():
            shutil.copy(p, OUT / p.name); n += 1
    print('resume: copied', n, 'files from', src)
"""),
    INSTALL_CELL,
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
    code("""
# ---- the run (their code is cloned at the pinned commit by ec.sinha and hash-checked) ----
if RUN_STAGE1C:
    if not VLLM_OK:
        raise RuntimeError(f'Stage 1c needs vLLM (results/stage1c_prereg.md); it is not available here: {VLLM_REASON}')
    env = dict(os.environ, PYTHONPATH=str(WORK), PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', VLLM_WORKER_MULTIPROC_METHOD='spawn')
    cmd = [sys.executable, '-m', 'ec.sinha', '--out', str(OUT), '--paper-dir', str(WORK / 'paper_code'), '--build-id', BUILD_ID,
           '--n', str(N_SAMPLES)]
    t0 = time.time()
    with open(OUT / 'run.log', 'a') as log:
        log.write(f'===== stage 1c {time.strftime("%Y-%m-%d %H:%M:%S")} build {BUILD_ID} n {N_SAMPLES}\\n')
        p = subprocess.Popen(cmd, cwd=str(WORK), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end=''); log.write(line); log.flush()
        rc = p.wait()
        log.write(f'===== exit code {rc} after {time.time() - t0:.0f} s\\n')
    if rc != 0:
        print('!' * 80, f'\\n!!! STAGE 1C STOPPED (exit code {rc}). Download stage1c-out anyway and send it with the log. Do not change settings.\\n' + '!' * 80)
    else:
        print(f'DONE in {(time.time() - t0) / 60:.0f} min. Download stage1c-out (Output tab) and send it back; the analysis runs locally.')
"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
if __name__ == "__main__":
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", OUT, "build", BUILD_ID[:16], {k: v[:12] for k, v in SHA.items()})
