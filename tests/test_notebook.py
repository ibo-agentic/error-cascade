"""Integrity test of kaggle/error_cascade_stage1.ipynb (no GPU, no network). Fails if:
  - any %%writefile cell has an empty body, or any code cell does not parse;
  - an embedded project file is missing, truncated or not byte-identical to the repo file (SHA-256);
  - the verify cell's EXPECTED hashes differ from the repo;
  - the notebook on disk is stale (differs from what kaggle/build_notebook.py builds now).
Also executes, in a temp folder: the file-writing cells + verify cell (must pass, and must stop with a clear message when a
file is missing), and the vLLM install cell with the network made to fail (must not raise; must choose transformers).
Run: python tests/test_notebook.py"""
import ast, hashlib, importlib.util, json, sys, tempfile, types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "kaggle" / "error_cascade_stage1.ipynb"
spec = importlib.util.spec_from_file_location("build_notebook", ROOT / "kaggle" / "build_notebook.py")
B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)

nb = json.loads(NB.read_text(encoding="utf-8"))
assert nb == B.nb, "notebook on disk is stale: run kaggle/build_notebook.py"
print("ok  notebook on disk equals the builder output")

code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
for src in code_cells:
    if src.lstrip().startswith("%%writefile"):
        head, _, body = src.partition("\n")
        assert body.strip(), f"empty %%writefile body: {head}"
    ast.parse("\n".join(l for l in src.split("\n") if not l.lstrip().startswith(("!", "%"))))
print(f"ok  {len(code_cells)} code cells parse; no empty %%writefile cell")


def embedded(name):
    """The literal written to WORK / name, extracted with ast (not executed)."""
    for src in code_cells:
        for node in ast.walk(ast.parse(src)):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "write_text"
                    and isinstance(node.func.value, ast.BinOp) and isinstance(node.func.value.right, ast.Constant)
                    and node.func.value.right.value == name):
                assert isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)
                kw = {k.arg: k.value.value for k in node.keywords}
                assert kw == {"encoding": "utf-8", "newline": ""}, kw
                return node.args[0].value
    return None


for name in B.FILES:
    raw = (ROOT / name).read_bytes()
    lit = embedded(name)
    assert lit is not None, f"{name} is not embedded"
    got = lit.encode("utf-8")
    assert len(got) == len(raw), f"{name}: {len(got)} bytes embedded vs {len(raw)} in repo (truncated?)"
    assert hashlib.sha256(got).hexdigest() == hashlib.sha256(raw).hexdigest(), f"{name} differs from the repo"
verify = next(s for s in code_cells if s.startswith("# ---- verify the project files"))
expected = ast.literal_eval(verify.split("EXPECTED = ", 1)[1].split("\nproblems", 1)[0])
assert expected == {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in B.FILES}
assert "ec/__init__.py" in expected and (ROOT / "ec/__init__.py").read_bytes() == b""
# README A11.4: the build ID in the config cell = SHA-256 over the builder source + all embedded files' SHA-256
cfg = next(src for src in code_cells if "MODELS_ONLY = None" in src)
bid = ast.literal_eval(next(l for l in cfg.splitlines() if l.startswith("BUILD_ID = ")).split("=", 1)[1].split("#")[0].strip())
src_bytes = (ROOT / "kaggle" / "build_notebook.py").read_bytes().replace(b"\r\n", b"\n")
assert bid == B.BUILD_ID == hashlib.sha256(src_bytes + json.dumps({n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in B.FILES},
                                                                  sort_keys=True).encode()).hexdigest()
assert "ec/merge.py" in B.FILES and "data/foreign_pools_a11.json" in B.FILES
for flag in ("RUN_FULL = True", "MODELS_ONLY = None", "RESUME_FROM = 'auto'", "RUN_HEADROOM = False"):
    assert flag in cfg, flag
full = next(src for src in code_cells if "def write_manifest" in src)
assert "--vllm-eager" not in "".join(code_cells) and "analyze.py" not in full and "MODELS_ONLY {MODELS_ONLY} must be" in full
print("ok  build ID embedded and reproducible; team defaults; no eager retry; no analysis in the notebook")
print(f"ok  all {len(B.FILES)} project files embedded byte-identical (incl. the empty ec/__init__.py); EXPECTED hashes match")

# ---- execute the file-writing cells and the verify cell in a temp folder ----
with tempfile.TemporaryDirectory() as tmp:
    import hashlib as _h, shutil as _sh
    ns = {"WORK": Path(tmp) / "work", "OUT": Path(tmp) / "out", "Path": Path, "hashlib": _h, "shutil": _sh, "json": json}
    ns["OUT"].mkdir()
    for src in code_cells:
        if src.startswith("# ---- project file "):
            exec(compile(src, "<cell>", "exec"), ns)
    exec(compile(verify, "<verify>", "exec"), ns)
    for name in B.FILES:
        assert (ns["WORK"] / name).read_bytes() == (ROOT / name).read_bytes()
    (ns["WORK"] / "ec" / "gpu.py").unlink()
    try:
        exec(compile(verify, "<verify>", "exec"), ns)
        raise AssertionError("verify cell must stop when a file is missing")
    except RuntimeError as e:
        assert "ec/gpu.py: MISSING" in str(e) and "ec/ package files missing" in str(e)
print("ok  executed: files written byte-identical and verified; a missing file stops with a clear RuntimeError")

# ---- the install cell never raises: network failure -> transformers backend with a reason ----
install = next(s for s in code_cells if s.startswith("# ---- optional vLLM install"))
import urllib.request as ur  # noqa: E402

real = ur.urlopen
ur.urlopen = lambda *a, **k: (_ for _ in ()).throw(OSError("network disabled in test"))
try:
    import subprocess as sp, os as _os, re as _re
    ns = {"TRY_VLLM": True, "WORK": Path(tempfile.mkdtemp()), "sys": sys, "json": json, "subprocess": sp, "re": _re, "os": _os}
    exec(compile(install, "<install>", "exec"), ns)
    assert ns["BACKEND"] == "hf" and not ns["VLLM_OK"] and "network disabled" in ns["VLLM_REASON"], ns["VLLM_REASON"]
    ns2 = {"TRY_VLLM": False, "WORK": Path(tempfile.mkdtemp()), "sys": sys, "json": json, "subprocess": sp, "re": _re, "os": _os}
    exec(compile(install, "<install>", "exec"), ns2)
    assert ns2["BACKEND"] == "hf" and "not tried" in ns2["VLLM_REASON"]
finally:
    ur.urlopen = real
print("ok  install cell: network failure and TRY_VLLM=False both continue with BACKEND = transformers (reason recorded)")
src_all = "\n".join(code_cells)
assert "transformers==" not in src_all and "vllm==0.34.0" not in src_all, "transformers must not be pinned"

# ---- README A11: execute the FULL RUN cell in a sandbox (ec.gpu calls replaced by a stub) ----
HZ = ROOT / "runs" / "headroom_a10" / "error-cascade-out"
if HZ.exists():
    import shutil as _sh, subprocess as _sp, time as _time, os as _os
    full_cell = next(src for src in code_cells if "def write_manifest" in src)

    def run_full(tmp, models_only, fail=None, vllm_ok=True, decision=None, session="all"):
        out, work = Path(tmp) / "out", Path(tmp) / "work"
        (work / "data").mkdir(parents=True); out.mkdir()
        _sh.copy(ROOT / "data" / "foreign_pools_a11.json", work / "data" / "foreign_pools_a11.json")
        for x in ("headroom_decision.json", "headroom_decision.json.sha256"):
            _sh.copy(HZ / x, out / x)
        if decision is not None:
            (out / "headroom_decision.json").write_text(decision)
            Path(str(out / "headroom_decision.json") + ".sha256").write_text(hashlib.sha256(decision.encode()).hexdigest() + "\n")
        calls = []

        def step_dec(m, ph, delete, dec):
            calls.append((m, ph, delete, dec))
            if not (out / f"engine_{m}.json").exists():
                (out / f"engine_{m}.json").write_text(json.dumps({"engine_kwargs": {"disable_custom_all_reduce": True, "enforce_eager": True}}))
            return (fail or {}).get((m, ph), 0)
        ns = {"RUN_FULL": True, "VLLM_OK": vllm_ok, "VLLM_REASON": "test", "OUT": out, "WORK": work, "dec_path": out / "headroom_decision.json",
              "MODELS_ONLY": models_only, "SESSION": session, "RUN_THINKING": False, "BUILD_ID": "bid", "pkg_version": lambda _: "0.26.0",
              "step_dec": step_dec, "json": json, "hashlib": hashlib, "Path": Path, "sys": sys, "subprocess": _sp, "time": _time, "os": _os}
        sys.path.insert(0, str(ROOT))
        exec(full_cell, ns)
        return out, calls

    with tempfile.TemporaryDirectory() as t1:
        out, calls = run_full(t1, ["q7"])
        man = json.loads((out / "run_manifest.json").read_text())
        assert calls == [("q7", "freerun", False, "greedy"), ("q7", "inject", True, "greedy")], calls
        assert man["models_run"] == ["q7"] and man["models_only"] == ["q7"] and man["status"] == {"q7": "complete"} and man["build_id"] == "bid"
        assert man["decision_sha256"] == hashlib.sha256((HZ / "headroom_decision.json").read_bytes()).hexdigest()
        assert man["engines"]["q7"]["engine_kwargs"] == {"disable_custom_all_reduce": True, "enforce_eager": True} and man["vllm_version"] == "0.26.0"
        assert Path(str(out / "run_manifest.json") + ".sha256").read_text().split()[0] == hashlib.sha256((out / "run_manifest.json").read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory() as t2:
        out, calls = run_full(t2, ["qw3_14a"], fail={("qw3_14a", "freerun"): 1})
        man = json.loads((out / "run_manifest.json").read_text())
        assert calls == [("qw3_14a", "freerun", False, "t07")] and man["status"] == {"qw3_14a": "failed in freerun"}    # stopped, no inject
        assert len(list(out.glob("failed_qw3_14a_freerun_*.json"))) == 1 and man["failures"][0]["rc"] == 1
    with tempfile.TemporaryDirectory() as t3:
        out, calls = run_full(t3, ["q14a"], fail={("q14a", "inject"): 3})
        man = json.loads((out / "run_manifest.json").read_text())
        assert man["status"] == {"q14a": "failed in inject"} and "engine lock" in man["failures"][0]["reason"]
    with tempfile.TemporaryDirectory() as t4:
        out, calls = run_full(t4, None)                                   # no MODELS_ONLY: all main models (all on 2 GPUs)
        assert [c[0] for c in calls] == ["q7", "q7", "q14a", "q14a", "qw3_14a", "qw3_14a"]
    for bad, needle, kw in ((["q3"], "must be a non-empty list of distinct main models", {}), (["q7", "q7"], "distinct", {}),
                            ([], "non-empty", {}), (["q7"], "needs vLLM", {"vllm_ok": False}),
                            (["q7"], "is not the A10 decision", {"decision": json.dumps({"main_models": ["q7"], "full_run_allowed": True})})):
        with tempfile.TemporaryDirectory() as tb:
            try:
                run_full(tb, bad, **kw); raise AssertionError(f"should refuse {bad} {kw}")
            except RuntimeError as e:
                assert needle in str(e), (needle, str(e))
    print("ok  A11 full-run cell: MODELS_ONLY runs only those models (refuses non-main / duplicate / empty), vLLM required, wrong "
          "decision refused, a failed phase stops the model and is marked, run_manifest records build / engines / vLLM / decision")
else:
    print("skip full-run cell execution (runs/headroom_a10 not present)")
print("all notebook tests passed")
