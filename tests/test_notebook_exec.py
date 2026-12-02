"""Executes every cell of both Kaggle notebooks, in order, in a fresh namespace (tests/nb_exec.py: network, pip, GPU processes
mocked), so a missing import or undefined name fails here and not on Kaggle (it did: Stage 1c, 'NameError: re').
Run: python tests/test_notebook_exec.py"""
import json, shutil, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import nb_exec as X  # noqa: E402

S1C = ROOT / "kaggle" / "sinha_replication_stage1c.ipynb"
S1 = ROOT / "kaggle" / "error_cascade_stage1.ipynb"


def expect_fail(fn, *needles):
    try:
        fn()
    except RuntimeError as e:
        assert all(n in str(e) for n in needles), (needles, str(e)[:600])
        return str(e)
    raise AssertionError(f"expected a failure containing {needles}")


# ---------------- Stage 1c ----------------
bid = next(l for l in "".join(json.loads(S1C.read_text(encoding="utf-8"))["cells"][1]["source"]).split("\n") if l.startswith("BUILD_ID"))
bid = bid.split("'")[1]
with tempfile.TemporaryDirectory() as t:
    ns, calls, out = X.execute(S1C, t)
    assert ns["VLLM_OK"] and ns["BACKEND"] == "auto" and "vllm import ok: 0.26.0" in out, out[-1500:]
    assert "all 7 project files verified" in out and "DONE in" in out
    pop = [c for c in calls if c[0] == "popen"]
    assert len(pop) == 1 and pop[0][1][1:3] == ["-m", "ec.sinha"] and pop[0][1][pop[0][1].index("--build-id") + 1] == bid
    assert pop[0][1][pop[0][1].index("--n") + 1] == "400" and Path(pop[0][2]).name == "tmp_ec"
    assert any("--dry-run" in c[1] for c in calls if c[0] == "run") and any("vllm==0.26.0" in c[1] for c in calls if c[0] == "run")
with tempfile.TemporaryDirectory() as t:
    expect_fail(lambda: X.execute(S1C, t, network_ok=False), "Stage 1c needs vLLM", "network disabled in test")
with tempfile.TemporaryDirectory() as t:
    expect_fail(lambda: X.execute(S1C, t, probe_ok=False), "Stage 1c needs vLLM", "import vllm==0.26.0 failed")
with tempfile.TemporaryDirectory() as t:
    ns, calls, out = X.execute(S1C, t, popen_rc=1)
    assert "STAGE 1C STOPPED (exit code 1)" in out
with tempfile.TemporaryDirectory() as t:                             # resume: an attached earlier output is copied in
    prev = Path(t) / "input" / "my-run" / "stage1c-out"; prev.mkdir(parents=True)
    (prev / "stage1c_p0.0.jsonl").write_text("{}\n"); (prev / "engine_stage1c_qw3_8b.json").write_text("{}")
    ns, calls, out = X.execute(S1C, t, settings={"RESUME_FROM": "'auto'"})
    assert "resume: copied 2 files" in out and (Path(t) / "working" / "stage1c-out" / "stage1c_p0.0.jsonl").exists()
# regression: the exact Kaggle failure is caught by this test when the import is missing
with tempfile.TemporaryDirectory() as t:
    nb = json.loads(S1C.read_text(encoding="utf-8"))
    src = "".join(nb["cells"][1]["source"])
    assert "subprocess, time, re " in src
    nb["cells"][1]["source"] = [src.replace("subprocess, time, re ", "subprocess, time ")]
    k_inst = next(i for i, c in enumerate(nb["cells"]) if "# ---- optional vLLM install" in "".join(c["source"]))
    inst = "".join(nb["cells"][k_inst]["source"])
    assert inst.startswith("import re, json, sys, subprocess")            # the install cell imports what it uses
    nb["cells"][k_inst]["source"] = [inst.replace("import re, json, sys, subprocess", "import json, sys, subprocess", 1)]
    bad = Path(t) / "bad.ipynb"; bad.write_text(json.dumps(nb), encoding="utf-8")
    expect_fail(lambda: X.execute(bad, t), "Stage 1c needs vLLM", "NameError: name 're' is not defined")

# the install cell is self-contained: run ALONE in a fresh namespace it may only receive TRY_VLLM and WORK (its two settings)
import ast, builtins, importlib.metadata, io, contextlib, subprocess as _sp, urllib.request  # noqa: E402,E401
nb = json.loads(S1C.read_text(encoding="utf-8"))
inst = next("".join(c["source"]) for c in nb["cells"] if "# ---- optional vLLM install" in "".join(c["source"]))
with tempfile.TemporaryDirectory() as t:
    saved = (urllib.request.urlopen, importlib.metadata.version, _sp.run)
    urllib.request.urlopen, importlib.metadata.version, _sp.run = X._fake_urlopen(True), X._fake_version(None), X._fake_run(X.Calls(), True)
    X.PREINSTALLED.pop("_vllm_installed", None)
    ns = {"__builtins__": builtins, "TRY_VLLM": True, "WORK": Path(t)}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(inst, "<install cell alone>", "exec"), ns)
    finally:
        urllib.request.urlopen, importlib.metadata.version, _sp.run = saved
    assert ns["VLLM_OK"] and ns["BACKEND"] == "auto", ns.get("VLLM_REASON")
# static check: no cell loads a name that neither it nor an earlier cell defines (catches the class of bug without running)
defined = set(dir(builtins))
for k, c in enumerate(c for c in nb["cells"] if c["cell_type"] == "code"):
    tree = ast.parse("".join(c["source"]))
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
    loads = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    undefined = sorted(loads - defined - stores)
    assert not undefined, f"Stage 1c code cell {k} uses undefined names {undefined}"
    defined |= stores
print("ok  Stage 1c notebook: every cell runs in a fresh namespace (install + probe, file + verify cells, run cell with the right "
      "command, build ID and n); network failure / failed probe -> refused; failed run -> STOPPED; resume; the 're' bug is caught")

# ---------------- Stage 1 (error-cascade) ----------------
HZ = ROOT / "runs" / "headroom_a10" / "error-cascade-out"
if HZ.exists():
    for models_only, expect in ((None, ["q7", "q7", "q14a", "q14a", "qw3_14a", "qw3_14a"]), ("['q7']", ["q7", "q7"])):
        with tempfile.TemporaryDirectory() as t:
            shutil.copytree(HZ, Path(t) / "input" / "error-cascade-headroom-a10" / "error-cascade-out")
            ns, calls, out = X.execute(S1, t, settings={} if models_only is None else {"MODELS_ONLY": models_only})
            assert ns["VLLM_OK"] and ns["BACKEND"] == "auto", out[-1500:]
            steps = [c[1] for c in calls if c[0] == "popen"]
            assert [s[s.index("--model") + 1] for s in steps] == expect and [s[s.index("--phase") + 1] for s in steps][:2] == ["freerun", "inject"]
            man = json.loads((Path(t) / "working" / "error-cascade-out" / "run_manifest.json").read_text())
            assert man["build_id"] == ns["BUILD_ID"] and all(v == "complete" for v in man["status"].values()), man["status"]
            assert "resume: copied" in out and "headroom_decision.json" in [p.name for p in (Path(t) / "working" / "error-cascade-out").iterdir()]
    with tempfile.TemporaryDirectory() as t:                          # no headroom output attached -> clear refusal
        expect_fail(lambda: X.execute(S1, t), "headroom_decision.json missing or checksum mismatch")
    with tempfile.TemporaryDirectory() as t:
        shutil.copytree(HZ, Path(t) / "input" / "h" / "error-cascade-out")
        expect_fail(lambda: X.execute(S1, t, network_ok=False), "the full run needs vLLM", "network disabled in test")
    print("ok  Stage 1 notebook: every cell runs in a fresh namespace (team defaults and MODELS_ONLY=['q7']); missing input and "
          "missing vLLM refused clearly")
else:
    print("skip Stage 1 notebook execution (runs/headroom_a10 not present)")
print("all notebook execution tests passed")
