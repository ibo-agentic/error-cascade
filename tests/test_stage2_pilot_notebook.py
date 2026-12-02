"""Executes EVERY code cell of notebooks/stage2_pilot_headroom.ipynb, in order, in ONE fresh namespace (tests/nb_exec.py), with a tiny
MOCK model stack (tests/mock_stack.py: fake vllm / transformers / huggingface_hub / kaggle_secrets). The per-model subprocess of the
run cell is emulated by running `python -m ec.pilot ...` in-process from the notebook's own embedded copy of the project files, so
the cells, the embedded files and the pilot code are all exercised. Needs their code at the pinned commit (runs/paper_code_d95e009;
network once).  Run: python tests/test_stage2_pilot_notebook.py"""
import ast, builtins, contextlib, io, json, shutil, sys, tempfile, traceback, types
import numpy  # noqa: F401  (their code imports it; nb_exec drops modules a run imported, and a C extension cannot be re-imported)
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests")); sys.path.insert(0, str(ROOT / "notebooks"))
import nb_exec as X  # noqa: E402
import mock_stack as M  # noqa: E402
from ec import sinha as S  # noqa: E402

NB = ROOT / "notebooks" / "stage2_pilot_headroom.ipynb"
PAPER = S.fetch_paper(ROOT / "runs" / "paper_code_d95e009")          # real clone, verified (before any module juggling)
nb = json.loads(NB.read_text(encoding="utf-8"))
CODE = [c for c in nb["cells"] if c["cell_type"] == "code"]
SRC = ["".join(c["source"]) for c in CODE]


def popen_emulator(calls):
    """subprocess.Popen replacement: `python -m ec.pilot ...` runs in-process from the cwd's (embedded) copy of ec/."""
    def popen(cmd, *a, cwd=None, env=None, **k):
        calls.append(("popen", list(map(str, cmd)), cwd))
        assert list(cmd[1:3]) == ["-m", "ec.pilot"], cmd
        buf, rc = io.StringIO(), 0
        for m in [m for m in sys.modules if m == "ec" or m.startswith("ec.")]:
            del sys.modules[m]
        sys.path.insert(0, str(cwd))
        with contextlib.redirect_stdout(buf):
            try:
                import ec.pilot as P
                assert Path(P.__file__).resolve().parents[1] == Path(cwd).resolve(), P.__file__       # the embedded copy, not the repo's
                rc = P.main(list(map(str, cmd[3:])))
            except SystemExit as e:
                rc = e.code if isinstance(e.code, int) else 1
                print(e)
            except Exception:                                                                   # noqa: BLE001  (a crashed process)
                traceback.print_exc(file=buf); rc = 1
        return types.SimpleNamespace(stdout=iter(buf.getvalue().splitlines(True)), wait=lambda: rc)
    return popen


def run_nb(t, models=None, token=None, access=(), secret=True, settings=None, confirm_seeds=None, crash=(), bad_template=(), **kw):
    """Fresh namespace; returns (ns, calls, stdout, work_dir). Raises RuntimeError naming the failing cell."""
    M.reset(models=models or {}, token=token, token_access=set(access), crash=set(crash), bad_template=set(bad_template))
    tmp = Path(t)
    shutil.copytree(PAPER, tmp / "tmp_ec" / "paper_code")
    if confirm_seeds is not None:
        (tmp / "tmp_ec" / "data").mkdir(parents=True, exist_ok=True)
        (tmp / "tmp_ec" / "data" / "stage2_seeds.json").write_text(json.dumps({"seeds": confirm_seeds}))
    repo_ec = {m: sys.modules.pop(m) for m in list(sys.modules) if m == "ec" or m.startswith("ec.")}
    try:
        ns, calls, out = X.execute(NB, t, settings=settings, fake_modules=M.all_modules(secret), popen_factory=popen_emulator,
                                   run_passthrough=("git",), **kw)
    finally:
        sys.modules.update(repo_ec)
    return ns, calls, out, tmp / "working" / "results" / "pilot"


def expect_fail(fn, *needles):
    try:
        fn()
    except RuntimeError as e:
        assert all(n in str(e) for n in needles), (needles, str(e)[-1200:])
        return str(e)
    raise AssertionError(f"expected a failure containing {needles}")


QW3, Q7, OLMO, GRAN, LLAMA = "Qwen/Qwen3-8B", "Qwen/Qwen2.5-7B-Instruct", "allenai/Olmo-3-7B-Instruct", "ibm-granite/granite-4.2-8b", \
    "meta-llama/Llama-3.1-8B-Instruct"
MODELS = {QW3: {"acc": lambda t: 60},                                                # in the band at every turn
          Q7: {"acc": lambda t: 99 if t <= 50 else 60 if t <= 75 else 10},           # A: only turn 75 in band; B: largest clean T_B = 75 (60%), 10% at 100
          OLMO: {"acc": lambda t: 100},                                              # above the band everywhere
          GRAN: {"acc": lambda t: 0},                                                # below the band everywhere
          LLAMA: {"acc": lambda t: 70, "fail": 20}}                                  # parse failures planted

# ---------------- structure ----------------
assert CODE and nb["cells"][0]["cell_type"] == "code" and SRC[0].lstrip().startswith("BUILD_ID = "), "BUILD_ID is in the FIRST cell"
bid = next(l for l in SRC[0].split("\n") if l.startswith("BUILD_ID")).split("'")[1]
for old in (ROOT / "kaggle" / "sinha_replication_stage1c.ipynb", ROOT / "kaggle" / "error_cascade_stage1.ipynb"):
    assert bid not in old.read_text(encoding="utf-8"), "BUILD_ID must be new"
import build_stage2_pilot_notebook as B  # noqa: E402
assert B.BUILD_ID == bid and json.loads(NB.read_text(encoding="utf-8")) == B.nb, "notebook is not what the builder makes: rebuild it"
for name, text in B.TEXT.items():                                                    # the embedded files ARE the repo files
    assert (ROOT / name).read_bytes().decode("utf-8") == text, name
k_av = next(i for i, s in enumerate(SRC) if "MODEL AVAILABILITY" in s)
k_inst = next(i for i, s in enumerate(SRC) if "# ---- optional vLLM install" in s)
k_run = next(i for i, s in enumerate(SRC) if "ec.pilot', 'run'" in s)
assert k_av < k_inst < k_run, "the availability check runs before the vLLM install and the runs"
assert all(f"({n}" not in SRC[k_av] and "import vllm" not in SRC[k_av] for n in ("torch",)), "availability cell is CPU only"
# static check: no cell loads a name that neither it nor an earlier cell defines
defined = set(dir(builtins))
for k, src in enumerate(SRC):
    tree = ast.parse(src)
    stores = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))}
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            stores |= {(a.asname or a.name).split(".")[0] for a in n.names}
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            stores.add(n.name)
        if isinstance(n, (ast.FunctionDef, ast.Lambda)):
            stores |= {a.arg for a in n.args.args + n.args.kwonlyargs}
        if isinstance(n, ast.ExceptHandler) and n.name:
            stores.add(n.name)
    undefined = sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)} - defined - stores)
    assert not undefined, f"code cell {k} uses undefined names {undefined}"
    defined |= stores
print("ok  notebook structure: BUILD_ID in the first cell and new; notebook = builder output; embedded files = repo files; "
      "availability cell before install and runs; no undefined names")

# ---------------- full run, no HF token: Llama skipped ----------------
with tempfile.TemporaryDirectory() as t:
    ns, calls, out, R = run_nb(t, MODELS)
    assert "SKIPPED llama31_8b (meta-llama/Llama-3.1-8B-Instruct)" in out and "gated (manual) and there is no HF token" in out, out[-3000:]
    assert [m["tag"] for m in ns["RUN_MODELS"]] == ["qw3_8b", "q7", "olmo", "granite"] and ns["RUN_STATUS"] == {k: 0 for k in ("qw3_8b", "q7", "olmo", "granite")}
    assert "chosen: allenai/Olmo-3-7B-Instruct" in out and "chosen: ibm-granite/granite-4.2-8b" in out
    assert "OK: 0 think tags in all Qwen3 outputs" in out and "pilot seeds ok" in out
    pops = [c for c in calls if c[0] == "popen"]
    assert len(pops) == 4 and all(c[1][c[1].index("--build-id") + 1] == bid and c[1][c[1].index("--n") + 1] == "100" for c in pops)
    assert ns["PM"].__file__.startswith(str(Path(t))) and ns["P"].__file__.startswith(str(Path(t))), "cells ran the embedded copies"
    # files: only under results/pilot, 7 units + meta per model, marker present
    assert R.parts[-2:] == ("results", "pilot") and (R / "PILOT_THROWAWAY.json").exists()
    for tag in ("qw3_8b", "q7", "olmo", "granite"):
        for task, turns in (("A", (50, 75, 100)), ("B", (30, 50, 75, 100))):
            for tu in turns:
                assert (R / f"pilot_{tag}_{task}_t{tu}.jsonl").exists() and (R / f"pilot_{tag}_{task}_t{tu}.jsonl.sha256").exists()
    assert not any(p.name.startswith("pilot_llama") for p in R.iterdir())
    outside = [p for p in (Path(t) / "working").rglob("*.jsonl")]
    assert all(R in p.parents for p in outside), "every data file is under results/pilot"
    # engine settings: custom all-reduce off + eager for EVERY model, fp16, TP 2, pinned revisions for the Qwen references
    L = M.CONFIG["llm_calls"]
    assert len(L) == 4 and all(k["disable_custom_all_reduce"] is True and k["enforce_eager"] is True and k["tensor_parallel_size"] == 2
                               and k["dtype"] == "half" for k in L), L
    rev = {k["model"]: k["revision"] for k in L}
    assert rev[QW3] == "b968826d9c46dd6066d109eabc6255188de91218" and rev[Q7] == "a09a35458c702b33eeacc393d103063234e8bc28"
    assert rev[OLMO] == "sha_" + OLMO.replace("/", "_") and rev[GRAN] == "sha_" + GRAN.replace("/", "_")
    # sampling: Task A T 0.7 / top-p 0.8, Task B greedy; prefix cache reset before every timed unit (7 per model)
    G_ = M.CONFIG["gen_calls"]
    assert {(g["temperature"], g["top_p"]) for g in G_ if g["max_tokens"] == 1024 and g["model"] == QW3} == {(0.7, 0.8), (0.0, 1.0)}
    assert M.CONFIG["cache_resets"] == 4 * 7
    # results
    Sm = ns["SUMMARY"]
    assert Sm["qwen3_think_tag_outputs"] == 0 and Sm["qwen3_outputs_checked"] == 700
    assert Sm["task_a_pass"]["qw3_8b"]["turns_pass"] == [50, 75, 100], Sm["task_a_pass"]
    assert Sm["task_a_pass"]["q7"]["turns_pass"] == [75] and Sm["task_a_pass"]["olmo"]["turns_pass"] == [] and Sm["task_a_pass"]["granite"]["turns_pass"] == []
    assert 0.45 < Sm["task_a"]["qw3_8b"]["100"]["g1"]["rate"] < 0.75 if "100" in Sm["task_a"]["qw3_8b"] else 0.45 < Sm["task_a"]["qw3_8b"][100]["g1"]["rate"] < 0.75
    assert Sm["task_b_target"]["q7"]["largest_T_B"] == 75 and Sm["task_b_target"]["olmo"]["largest_T_B"] == 100
    assert Sm["task_b_target"]["granite"]["largest_T_B"] is None and Sm["task_b_target"]["qw3_8b"]["largest_T_B"] == 100
    assert all(len(v) == 7 for v in Sm["throughput"].values()) and all(r["wall_s"] >= 0 and r["gpu_hours_per_10k_samples"] >= 0 for v in Sm["throughput"].values() for r in v)
    for needle in ("TASK A headroom", "TASK B calibration", "THROUGHPUT", "largest T_B with clean per-register accuracy", "turns passing the band"):
        assert needle in out, needle
    assert (R / "pilot_summary.json").exists() and (R / "pilot_summary.txt").exists() and (R / "pilot_availability.json").exists()
    av = json.loads((R / "pilot_availability.json").read_text())
    assert [m["tag"] for m in av["skipped"]] == ["llama31_8b"] and av["token_present"] is False
print("ok  full run with the mock model stack (no HF token): Llama skipped and said so; OLMo / Granite chosen and explained; 7 units per model "
      "under results/pilot only; vLLM kwargs, sampling, cold-cache timing; headroom / T_B decisions as planted; 0 think tags")

# ---------------- token with access: Llama runs; the token never reaches a file ----------------
with tempfile.TemporaryDirectory() as t:
    ns, calls, out, R = run_nb(t, MODELS, token="hf_SECRET_TOKEN_VALUE", access={LLAMA}, settings={"MODELS_ONLY": "['qw3_8b', 'llama31_8b']"})
    assert [m["tag"] for m in ns["RUN_MODELS"]] == ["qw3_8b", "llama31_8b"] and "the token has access" in out
    assert "hf_SECRET_TOKEN_VALUE" not in out and not any("hf_SECRET_TOKEN_VALUE" in p.read_text(errors="ignore") for p in R.rglob("*") if p.is_file())
    L = [json.loads(l) for l in (R / "pilot_llama31_8b_A_t100.jsonl").read_text().splitlines()]
    fails = sum(r["status"] != "int" for r in L)
    assert 8 <= fails <= 32, fails                                                    # ~20% planted parse failures
    assert abs(ns["SUMMARY"]["task_a"]["llama31_8b"][100]["parse_fail"]["rate"] - fails / 100) < 1e-9
    assert all(r["pilot"] is True for r in L)
with tempfile.TemporaryDirectory() as t:                                              # token without the license
    ns, calls, out, R = run_nb(t, MODELS, token="hf_x", access=(), settings={"MODELS_ONLY": "['qw3_8b', 'llama31_8b']"})
    assert "SKIPPED llama31_8b" in out and "has NOT accepted the license" in out and [m["tag"] for m in ns["RUN_MODELS"]] == ["qw3_8b"]
with tempfile.TemporaryDirectory() as t:                                              # no secret attached at all
    ns, calls, out, R = run_nb(t, MODELS, secret=False, settings={"MODELS_ONLY": "['qw3_8b', 'llama31_8b']"})
    assert "HF token present: NO" in out and "SKIPPED llama31_8b" in out
print("ok  HF token: access -> Llama runs and parse failures are reported; no license -> skipped; no secret -> skipped; the token is never printed or saved")

# ---------------- think tags in Qwen3 output: protocol failure, results still saved ----------------
with tempfile.TemporaryDirectory() as t:
    bad = {**MODELS, QW3: {"acc": lambda t_: 60, "think": True}}
    msg = expect_fail(lambda: run_nb(t, bad, settings={"MODELS_ONLY": "['qw3_8b']"}), "PROTOCOL FAILURE", "700 of 700")
with tempfile.TemporaryDirectory() as t:                                              # Qwen3 not run at all: nothing verified -> refuse
    expect_fail(lambda: run_nb(t, MODELS, settings={"MODELS_ONLY": "['q7']"}), "no Qwen3 output was produced")
print("ok  think tags in Qwen3 outputs -> PROTOCOL FAILURE (after the results are saved); no Qwen3 output -> the check refuses")

# ---------------- seed overlap refused ----------------
pilot_a = json.loads((ROOT / "data" / "stage2_pilot_seeds.json").read_text())["seeds"]["task_a_sample_seeds"]
with tempfile.TemporaryDirectory() as t:                  # a confirmatory seed list that reuses a pilot seed
    expect_fail(lambda: run_nb(t, MODELS, confirm_seeds=[1, 2, pilot_a[7]]), "pilot seed check FAILED", "pilot and confirmatory share 1 seed")
with tempfile.TemporaryDirectory() as t:                  # ... or a Stage 1c seed
    expect_fail(lambda: run_nb(t, MODELS, confirm_seeds=[S.KEY_SEED]), "pilot seed check FAILED", "stage1c and confirmatory share")
with tempfile.TemporaryDirectory() as t:                  # a disjoint confirmatory list is fine
    ns, calls, out, R = run_nb(t, MODELS, confirm_seeds=[900_000_001, 900_000_002], settings={"MODELS_ONLY": "['qw3_8b']"})
    assert "pilot seeds ok" in out
print("ok  overlapping confirmatory seeds (with the pilot or with Stage 1c) -> the seed cell refuses before any model runs; disjoint -> fine")

# ---------------- one model failing does not stop the others ----------------
with tempfile.TemporaryDirectory() as t:
    ns, calls, out, R = run_nb(t, MODELS, settings={"MODELS_ONLY": "['qw3_8b', 'olmo', 'granite']"}, crash={GRAN}, bad_template={OLMO})
    assert ns["RUN_STATUS"] == {"qw3_8b": 0, "olmo": 4, "granite": 1}, ns["RUN_STATUS"]
    assert "olmo SKIPPED: its chat template failed the render gate" in out and "granite FAILED (exit code 1)" in out and "CUDA out of memory (mock)" in out
    assert "OK: 0 think tags" in out and list(ns["SUMMARY"]["task_a"]) == ["qw3_8b"]
print("ok  a vLLM crash (exit 1) and a chat template that fails the render gate (exit 4) are reported; the other models still run and are summarised")
print("all Stage 2 pilot notebook execution tests passed")
