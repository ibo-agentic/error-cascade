"""Builds notebooks/stage2_pilot_headroom.ipynb (Stage 2 PILOT: headroom of Task A, calibration of Task B, throughput).
Project files are embedded as exact string literals and SHA-256-verified on Kaggle (as in the Stage 1c notebook); the vLLM install
cell is the Stage 1c cell, verbatim. Their code (Sinha et al.) is NOT embedded: ec.sinha clones it at the pinned commit d95e009 and
checks the file hashes. tests/test_stage2_pilot_notebook.py executes every cell of the generated notebook with a mock model."""
import hashlib, importlib.util, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["ec/__init__.py", "ec/task.py", "ec/histories.py", "ec/selection.py", "ec/gpu.py", "ec/sinha.py", "ec/pilot_seeds.py",
         "ec/pilot_models.py", "ec/pilot.py", "data/dictionary.json", "data/stage2_pilot_seeds.json", "data/stage2_taskB_template.txt"]
RAW = {k: (ROOT / k).read_bytes() for k in FILES}
SHA = {k: hashlib.sha256(v).hexdigest() for k, v in RAW.items()}
TEXT = {k: v.decode("utf-8") for k, v in RAW.items()}
OUT = ROOT / "notebooks" / "stage2_pilot_headroom.ipynb"

_spec = importlib.util.spec_from_file_location("stage1c_builder", ROOT / "kaggle" / "build_sinha_notebook.py")
B1C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(B1C)
INSTALL_CELL = B1C.INSTALL_CELL                       # self-contained vLLM install + import probe (sets VLLM_OK, BACKEND, VLLM_REASON)
BUILD_ID = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n") + json.dumps(SHA, sort_keys=True).encode()
                          + "".join(INSTALL_CELL["source"]).encode()).hexdigest()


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
BUILD_ID = {BUILD_ID!r}   # notebook version (written into every pilot meta file)
RUN_PILOT = True       # False only to test the cells
N_SAMPLES = 100        # pilot: n per target turn / T_B (change only for a test run)
TP = 2                 # tensor parallel size (Kaggle T4 x2)
TRY_VLLM = True        # the pilot needs vLLM; False only to test the cells
MODELS_ONLY = None     # None | list of tags, e.g. ['qw3_8b'] (tags: qw3_8b, q7, llama31_8b, olmo, granite)
OVERRIDE_REPOS = {{'olmo': None, 'granite': None}}   # replace the automatic OLMo / Granite choice by a repo id, e.g. if vLLM cannot load it
import os, sys, json, hashlib, shutil, subprocess, time, re   # re: used by the (Stage 1c, verbatim) vLLM install cell
from pathlib import Path
WORK = Path('/tmp/ec'); OUT = Path('/kaggle/working/results/pilot')   # pilot outputs: results/pilot/ ONLY (download this folder as is)
assert OUT.name == 'pilot' and OUT.parent.name == 'results', OUT
for p in (WORK / 'ec', WORK / 'data', WORK / 'hf', OUT):
    p.mkdir(parents=True, exist_ok=True)
os.environ['HF_HOME'] = str(WORK / 'hf'); os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
(OUT / 'PILOT_THROWAWAY.json').write_text(json.dumps({{'pilot': True, 'throwaway': True, 'build_id': BUILD_ID,
                                                       'rule': 'never merge into confirmatory results'}}, indent=1))
"""),
    md("""
# Stage 2 PILOT: headroom (Task A), calibration (Task B), throughput

**Throw-away.** Pilot seeds come from their own range (`data/stage2_pilot_seeds.json`), checked for overlap with Stage 1, Stage 1c and
the reserved confirmatory range before anything runs. Outputs go to `results/pilot/` only and are never merged into confirmatory results.

1. **Model availability (CPU, first):** gated or not, does the HF token (Kaggle Secrets, label `HF_TOKEN`) have access. Models it
   cannot open are skipped and listed.
2. **Task A headroom:** Sinha's task (their code, pinned commit d95e009, imported), p = 0, T 0.7, top-p 0.8, n = 100 per target
   turn in {50, 75, 100}: G1 accuracy with 95% CI, parse failures, headroom band 25-90%.
3. **Task B calibration:** two-register task (prereg section 4), p = 0, greedy, n = 100, T_B in {30, 50, 75, 100}: per-register G1,
   parse failures, the largest T_B with clean per-register accuracy >= 50%.
4. **Throughput** per model and turn; 5. vLLM with `disable_custom_all_reduce=True`, `enforce_eager=True`; 0 think tags in Qwen3 outputs.

**Run:** Accelerator = **GPU T4 x2**, Internet = **On**; optional Kaggle Secret `HF_TOKEN` (needed only for Llama-3.1-8B-Instruct,
whose license must be accepted on that account). **Save Version -> Save & Run All (Commit)**, then download `results/pilot` from the Output tab.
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
    code("""
# ---- 1. MODEL AVAILABILITY (CPU only, runs before anything is installed or downloaded) ----
sys.path.insert(0, str(WORK))
from huggingface_hub import HfApi
from ec import pilot_models as PM
HF_TOKEN = PM.hf_token()                     # Kaggle Secrets (HF_TOKEN) or the environment; never printed or saved
if HF_TOKEN:
    os.environ['HF_TOKEN'] = HF_TOKEN        # the model subprocesses read it from the environment
AV = PM.availability(HfApi(), HF_TOKEN, overrides=OVERRIDE_REPOS, only=MODELS_ONLY, tp=TP)
PM.print_availability(AV)
(OUT / 'pilot_availability.json').write_text(json.dumps({k: v for k, v in AV.items() if k != 'run'}, indent=1, default=str))
RUN_MODELS = AV['run']
if not RUN_MODELS:
    raise RuntimeError('no accessible model: nothing to run')
"""),
    INSTALL_CELL,
    code("""
# ---- the pilot seeds must not overlap Stage 1 / Stage 1c / confirmatory seeds (refuses otherwise) ----
from ec import pilot_seeds as PS
SEEDS = PS.check_pilot_seeds()
print('pilot seeds ok: range', SEEDS['range'], '| Task A', len(SEEDS['seeds']['task_a_sample_seeds']), '| Task B',
      len(SEEDS['seeds']['task_b_sample_seeds']), '| disjoint from Stage 1, Stage 1c and the reserved confirmatory range',
      SEEDS['confirmatory_reserved_range'])
"""),
    code("""
# ---- 2-4. the runs: one process per model (their code is cloned at the pinned commit by ec.sinha and hash-checked) ----
RUN_STATUS = {}
if RUN_PILOT:
    if not VLLM_OK:
        raise RuntimeError(f'the pilot needs vLLM; it is not available here: {VLLM_REASON}')
    env = dict(os.environ, PYTHONPATH=str(WORK), PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', VLLM_WORKER_MULTIPROC_METHOD='spawn')
    t0 = time.time()
    with open(OUT / 'run.log', 'a') as log:
        for m in RUN_MODELS:
            cmd = [sys.executable, '-m', 'ec.pilot', 'run', '--tag', m['tag'], '--repo', m['repo'], '--revision', m['revision'],
                   '--family', m['family'], '--out', str(OUT), '--paper-dir', str(WORK / 'paper_code'), '--build-id', BUILD_ID,
                   '--tp', str(TP), '--n', str(N_SAMPLES), '--delete-weights']
            log.write(f'===== {m["tag"]} {m["repo"]} {time.strftime("%Y-%m-%d %H:%M:%S")} build {BUILD_ID}\\n')
            print('=' * 30, m['tag'], m['repo'], '=' * 30)
            p = subprocess.Popen(cmd, cwd=str(WORK), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                print(line, end=''); log.write(line); log.flush()
            rc = p.wait()
            RUN_STATUS[m['tag']] = rc
            log.write(f'===== exit code {rc}\\n')
            if rc == 4:
                print('!' * 80, f'\\n!!! {m["tag"]} SKIPPED: its chat template failed the render gate (details above)\\n' + '!' * 80)
            elif rc != 0:
                print('!' * 80, f'\\n!!! {m["tag"]} FAILED (exit code {rc}); the other models still run. Details above and in run.log\\n' + '!' * 80)
    (OUT / 'pilot_run_status.json').write_text(json.dumps(RUN_STATUS, indent=1))
    print(f'DONE in {(time.time() - t0) / 60:.0f} min; exit codes: {RUN_STATUS}')
"""),
    code("""
# ---- results: Task A headroom, Task B calibration, throughput, think tags ----
from ec import pilot as P
SUMMARY = P.write_summary(OUT)
"""),
    code("""
# ---- verification: 0 think tags in all Qwen3 outputs (a protocol failure otherwise) ----
n_bad, n_chk = SUMMARY['qwen3_think_tag_outputs'], SUMMARY['qwen3_outputs_checked']
print(f'Qwen3 outputs checked: {n_chk}; with <think> or </think>: {n_bad}')
if n_chk == 0:
    raise RuntimeError('no Qwen3 output was produced, so the think-tag check could not be made')
if n_bad:
    raise RuntimeError(f'PROTOCOL FAILURE: {n_bad} of {n_chk} Qwen3 outputs contain think tags (results were saved)')
print('OK: 0 think tags in all Qwen3 outputs. Download results/pilot (Output tab); it is throw-away and never merged.')
"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
if __name__ == "__main__":
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", OUT, "build", BUILD_ID[:16], {k: v[:12] for k, v in SHA.items()})
