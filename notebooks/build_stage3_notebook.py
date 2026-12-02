"""Builds the four Stage 3 notebooks (one per model, the model FIXED in the notebook so nobody edits anything on Kaggle):
    notebooks/stage3_qwen3_8b.ipynb  stage3_llama31_8b.ipynb  stage3_qwen25_7b.ipynb  and, for OLMo, TWO notebooks (amendment v1): stage3_olmo3_7b_partA.ipynb
    (pilot over L on A0, then the task A arms) and stage3_olmo3_7b_partB.ipynb (pilot over R on F0 / Nout0, then the contagion arms). There is no single OLMo notebook.
Project files are embedded as exact string literals and SHA-256-verified on Kaggle (as in the Stage 1c / contagion notebooks); the vLLM install cell is the
Stage 1c cell, verbatim. Their code (Sinha et al.) is NOT embedded: ec.sinha clones it at the pinned commit d95e009 and checks the file hashes.
IDs: COMMON_ID = SHA-256 of this builder, every embedded file and the install cell (identical in all four notebooks: the same frozen code);
BUILD_ID = SHA-256 of COMMON_ID + the model (repo, revision) (one per notebook). Both are in the FIRST cell and in every run manifest; combine_stage3.py checks them.
tests/test_stage3_notebooks.py executes every cell of every generated notebook with a mock model."""
import hashlib, importlib.util, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["ec/__init__.py", "ec/task.py", "ec/histories.py", "ec/selection.py", "ec/gpu.py", "ec/sinha.py", "ec/pilot_seeds.py", "ec/contagion.py", "ec/stage3.py",
         "data/dictionary.json", "data/stage2_pilot_seeds.json", "data/contagion_seeds.json", "data/stage3_seeds.json", "data/contagion_switch_template.txt",
         "data/contagion_S1_template.txt", "data/contagion_S2_template.txt"]
RAW = {k: (ROOT / k).read_bytes() for k in FILES}
SHA = {k: hashlib.sha256(v).hexdigest() for k, v in RAW.items()}
TEXT = {k: v.decode("utf-8") for k, v in RAW.items()}

_spec = importlib.util.spec_from_file_location("stage1c_builder", ROOT / "kaggle" / "build_sinha_notebook.py")
B1C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(B1C)
INSTALL_CELL = B1C.INSTALL_CELL
COMMON_ID = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n") + json.dumps(SHA, sort_keys=True).encode()
                           + "".join(INSTALL_CELL["source"]).encode() + b"stage3-v1").hexdigest()

import sys  # noqa: E402
sys.path.insert(0, str(ROOT))
from ec import stage3 as T  # noqa: E402  (model registry only; the notebook embeds the same file and the verify cell checks its hash)

RUNS = {(f"{m}_part{x}" if m in T.SPLIT_MODELS else m): (m, x if m in T.SPLIT_MODELS else "all") for m in T.MODELS for x in (("A", "B") if m in T.SPLIT_MODELS else ("all",))}
NOTEBOOKS = {k: ROOT / "notebooks" / f"stage3_{k}.ipynb" for k in RUNS}
FORBIDDEN = [ROOT / "notebooks" / f"stage3_{m}.ipynb" for m in T.SPLIT_MODELS]      # the single OLMo notebook must not exist (nobody should run it by mistake)


def build_id(model, part="all"):
    repo, rev, family, _ = T.MODELS[model]
    return hashlib.sha256(COMMON_ID.encode() + f"|{model}|{part}|{repo}|{rev}|{family}".encode() + b"|stage3-model").hexdigest()


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)}


def file_cell(name):
    return code(f"# ---- project file {name} (exact bytes, SHA-256 {SHA[name][:16]}...; verified below) ----\n"
                f"(WORK / {name!r}).parent.mkdir(parents=True, exist_ok=True)\n"
                f"(WORK / {name!r}).write_text({TEXT[name]!r}, encoding='utf-8', newline='')\n"
                f"print('wrote', {name!r}, (WORK / {name!r}).stat().st_size, 'bytes')")


HF_CHECK = """
# ---- gated model: check the Hugging Face token BEFORE any GPU work (stop with a clear message if access is missing) ----
if MODEL_KEY in GATED_KEYS:
    HF_TOKEN = None
    try:
        from kaggle_secrets import UserSecretsClient
        _client = UserSecretsClient()
        for _label in ('HF_TOKEN', 'HUGGINGFACE_TOKEN', 'HUGGING_FACE_TOKEN', 'hf_token'):
            try:
                HF_TOKEN = _client.get_secret(_label)
                if HF_TOKEN:
                    break
            except Exception:
                continue
    except Exception:
        pass
    HF_TOKEN = HF_TOKEN or os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
    if not HF_TOKEN:
        raise RuntimeError(f'STOP: {MODEL_NAME} is a gated model and no Hugging Face token was found. Add a Kaggle Secret named HF_TOKEN (a token of an account that has accepted the license at '
                           f'https://huggingface.co/{MODEL_NAME}), attach it to this notebook and run again. Nothing was run and no GPU time was used. If nobody on the team has access, run the '
                           f'Olmo notebook (the pre-registered fallback) instead.')
    from huggingface_hub import HfApi
    try:
        HfApi().auth_check(MODEL_NAME, token=HF_TOKEN)
    except Exception as e:
        raise RuntimeError(f'STOP: the Hugging Face token has NO access to {MODEL_NAME} ({type(e).__name__}). Accept the license on https://huggingface.co/{MODEL_NAME} with the account of '
                           f'this token, or use another token. Nothing was run and no GPU time was used. If nobody on the team has access, run the Olmo notebook (the pre-registered fallback).') from None
    os.environ['HF_TOKEN'] = HF_TOKEN
    print('Hugging Face access to', MODEL_NAME, 'ok')
"""


def notebook(model, part="all"):
    repo, rev, family, role = T.MODELS[model]
    bid = build_id(model, part)
    run_key = model if part == "all" else f"{model}_part{part}"
    cells = [
        code(f"""
BUILD_ID = {bid!r}   # notebook version (this model); written into the run manifest
COMMON_ID = {COMMON_ID!r}   # identical in all four Stage 3 notebooks (same frozen code); written into the run manifest
MODEL_KEY = {model!r}
PART = {part!r}   # 'all' = every arm; 'A' / 'B' = the two OLMo notebooks (A: task A, B: contagion arms)
MODEL_NAME = {repo!r}   # model FIXED in this notebook: nothing to edit on Kaggle
REVISION = {rev!r}
GATED_KEYS = {list(T.GATED)!r}
MAX_MODEL_LEN = 8192   # vLLM max_model_len; every prompt + 1024 output tokens must fit (checked with the real tokenizer before any generation)
N_SAMPLES = None       # None = pre-registered n (A arms 400, Au 400, F 600, Nin / Nout 400; pilot 50); set only for a test run
TP = 2                 # tensor parallel size (Kaggle T4 x2)
RUN = True             # False only to test the cells
TRY_VLLM = True        # the run needs vLLM; False only to test the cells (read by the Stage 1c install cell)
RESUME_FROM = None     # e.g. '/kaggle/input/<earlier-output>/results/stage3/{run_key}': finished arm files (checksum-verified) are copied in and skipped
import os, sys, json, hashlib, shutil, subprocess, time, re   # re: used by the (Stage 1c, verbatim) vLLM install cell
from pathlib import Path
WORK = Path('/tmp/ec'); OUT = Path('/kaggle/working/results/stage3') / (MODEL_KEY if PART == 'all' else f'{{MODEL_KEY}}_part{{PART}}')
for p in (WORK / 'ec', WORK / 'data', WORK / 'hf', OUT):
    p.mkdir(parents=True, exist_ok=True)
os.environ['HF_HOME'] = str(WORK / 'hf'); os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
print('Stage 3 notebook for', MODEL_NAME, 'part', PART, '@', REVISION[:8], '| BUILD_ID', BUILD_ID[:16], '| COMMON_ID', COMMON_ID[:16])
""" + HF_CHECK),
        md(f"""
# Stage 3: {repo}{"" if part == "all" else f", part {part} of 2"} (model fixed; nothing to edit)

Confirmatory multi-model run (spec: `results/stage3_prereg.md`). Role of this model: {role}. Greedy decoding, fp16, vLLM with `disable_custom_all_reduce=True`, `enforce_eager=True`, `tensor_parallel_size=2`, `max_model_len=8192`.

{"" if part == "all" else ("**This is part " + part + " of two notebooks for this model (the other part must be run too, same COMMON_ID). Part A: pilot over L on A0, then arms A0 A1 A2 A3 A0u A1u. Part B: pilot over R on F0 and Nout0, then arms F0 F1 Nin0 Nin1 Nout0 Nout1.**" + chr(10))}
* **Task A (Sinha running sum, history L, target turn L+1):** A0 clean, A1 transient noise p = 1.0, A2 p = 0.5, A3 p = 1.0 on turns 1..L-5 with the last five totals clean, A0u / A1u clean / p = 1.0 with the target key forced absent from turns 1..L. n = 400 each.
* **Contagion arms (80 source turns, R running-sum turns, target at running-sum step R+1):** F0/F1 (word reversal, n = 600), Nin0/Nin1 (value lookup, target word among the source words), Nout0/Nout1 (target word not among the source words), n = 400 each.
* **Automatic headroom pilot first (same process, same model load):** A0 with L = 100, 75, 50 (first L with A0 accuracy in 30-85%), then F0 and Nout0 with R = 20, 40, 10 (first R with both in the band); otherwise the closest, flagged *headroom marginal*. Pilot outputs sit in `headroom_pilot/` and never enter the analysis.
* **Sanity gate (after the pilot, before any main-run generation):** the run stops with "SANITY GATE FAILED" (pilot outputs and the gate result are saved, the manifest says so) if the parse-failure rate of any pilot arm is above 20% or, in a run with the L pilot, A0 G1 accuracy is below 5% at every L tried.
* **Before any generation** every prompt of every arm is tokenized with the real tokenizer (the model's own chat template): the run aborts if any prompt + 1024 output tokens exceeds `max_model_len`; per-arm mean and max prompt tokens are printed; paired arms must agree within 1%.
* Every arm is a resumable file `stage3_<model>_<main|pilot..>_<arm>.jsonl` with a `.sha256`; `run_manifest_stage3_<model>_main.json` lists all checksums, the chosen L and R, BUILD_ID and COMMON_ID.

**Run:** Accelerator = **GPU T4 x2**, Internet = **On**{'; Kaggle Secret `HF_TOKEN` with a token that has accepted the Llama license (the first cell checks it and stops with a clear message otherwise)' if model in T.GATED else ''}. **Save Version -> Save & Run All (Commit)**, then download `results/stage3/{run_key}` and analyse with `analysis/analyze_stage3.py`; commit the outputs zip as evidence.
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
# ---- seeds must not overlap Stage 1 / Stage 1c / the Stage 2 pilot block / the contagion blocks / data/stage2_seeds.json (refuses otherwise) ----
sys.path.insert(0, str(WORK))
from ec import stage3 as T
assert T.MODELS[MODEL_KEY][:2] == (MODEL_NAME, REVISION), 'the notebook model differs from the registry'
SEEDS = T.check_seeds()
print('stage 3 seeds ok: blocks', SEEDS['ranges'], '| model', MODEL_KEY, '| n per unit', T.N_UNIT if not N_SAMPLES else N_SAMPLES, '| pilot n', min(T.N_PILOT, N_SAMPLES) if N_SAMPLES else T.N_PILOT,
      '| L candidates', T.L_ORDER, 'R candidates', T.R_ORDER)
"""),
        code("""
# ---- resume: copy checksum-verified finished files from an earlier output ----
if RESUME_FROM:
    from ec import gpu as G
    for sub in ('', 'headroom_pilot'):
        (OUT / sub).mkdir(exist_ok=True)
        for f in sorted((Path(RESUME_FROM) / sub).glob('stage3_*.jsonl')) + sorted((Path(RESUME_FROM) / sub).glob('pilot_selection_*.json')):
            if G.done(f) and not (OUT / sub / f.name).exists():
                shutil.copy(f, OUT / sub / f.name); shutil.copy(str(f) + '.sha256', OUT / sub / (f.name + '.sha256')); print('resumed', sub, f.name)
    for f in sorted(Path(RESUME_FROM).glob('engine_stage3_*.json*')):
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
    cmd = [sys.executable, '-m', 'ec.stage3', 'run', '--model', MODEL_KEY, '--part', PART, '--out', str(OUT), '--paper-dir', str(WORK / 'paper_code'), '--build-id', BUILD_ID, '--common-id', COMMON_ID,
           '--tp', str(TP), '--max-model-len', str(MAX_MODEL_LEN)] + (['--n', str(N_SAMPLES)] if N_SAMPLES else [])
    t0 = time.time()
    with open(OUT / 'run.log', 'a') as log:
        log.write(f'===== stage3 {MODEL_KEY} {time.strftime("%Y-%m-%d %H:%M:%S")} build {BUILD_ID} common {COMMON_ID}\\n')
        p = subprocess.Popen(cmd, cwd=str(WORK), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        TAIL = []
        for line in p.stdout:
            print(line, end=''); log.write(line); log.flush(); TAIL = (TAIL + [line.rstrip()])[-12:]
        RUN_RC = p.wait()
        log.write(f'===== exit code {RUN_RC}\\n')
    print(f'run finished in {(time.time() - t0) / 60:.0f} min, exit code {RUN_RC}')
    if RUN_RC == 4:
        raise RuntimeError('SANITY GATE FAILED: no main-run generation was done; the pilot outputs and the gate result are saved (headroom_pilot/sanity_gate.json, run manifest). Last output: ' + ' | '.join(TAIL))
    if RUN_RC != 0:
        raise RuntimeError(f'the run failed (exit code {RUN_RC}); details above and in run.log. Re-run this notebook to resume. Last output: ' + ' | '.join(TAIL))
"""),
        code("""
# ---- verification: per-arm mean / max prompt tokens (paired arms within 1%), think tags, manifest, checksums ----
CHECK = T.summary_checks(OUT, MODEL_KEY, PART)
MAN = json.loads(T.manifest_path(OUT, MODEL_KEY, PART).read_text())
assert MAN['status'] == 'complete' and MAN['part'] == PART and MAN['sanity_gate']['passed']
assert MAN['build_id'] == BUILD_ID and MAN['common_id'] == COMMON_ID
print('manifest:', {k: MAN[k] for k in ('build_id', 'common_id', 'model_key', 'part', 'revision', 'n', 'L', 'R', 'headroom_marginal_L', 'headroom_marginal_R', 'engine', 'max_model_len')})
if MAN['pilot_selection_A']:
    print('headroom pilot A0 by L:', json.dumps(MAN['pilot_selection_A']['accuracy']), '-> L =', MAN['L'], '(HEADROOM MARGINAL)' if MAN['headroom_marginal_L'] else '')
if MAN['pilot_selection_C']:
    print('headroom pilot F0 / Nout0 by R:', json.dumps(MAN['pilot_selection_C']['accuracy']), '-> R =', MAN['R'], '(HEADROOM MARGINAL)' if MAN['headroom_marginal_R'] else '')
print('sanity gate:', json.dumps(MAN['sanity_gate']['checks']))
for name, h in MAN['files'].items():
    assert hashlib.sha256((OUT / name).read_bytes()).hexdigest() == h, name
    print('checksum ok', name, h[:16])
print(f"outputs checked: {CHECK['outputs']}; with <think> or </think>: {CHECK['think_tag_outputs']}")
if MODEL_KEY == 'qwen3_8b' and CHECK['think_tag_outputs']:
    raise RuntimeError(f"PROTOCOL FAILURE: {CHECK['think_tag_outputs']} of {CHECK['outputs']} outputs contain think tags (results were saved)")
print('OK: sanity gate passed; prompt lengths matched' + ('; 0 think tags' if MODEL_KEY == 'qwen3_8b' else '') + '. Download ' + str(OUT.name) + ' and run analysis/analyze_stage3.py' + (' (together with the other part of this model)' if PART != 'all' else '') + '.')
"""),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


NBS = {k: notebook(*RUNS[k]) for k in RUNS}

if __name__ == "__main__":
    for f in FORBIDDEN:
        if f.exists():
            f.unlink()
            print("deleted", f.name, "(OLMo runs as part A + part B)")
    for k, nb in NBS.items():
        NOTEBOOKS[k].write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        print("wrote", NOTEBOOKS[k].name, "BUILD_ID", build_id(*RUNS[k]))
    print("COMMON_ID", COMMON_ID)
    print({k: v[:12] for k, v in SHA.items()})
