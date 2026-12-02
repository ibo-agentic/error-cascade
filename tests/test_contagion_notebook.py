"""Executes EVERY code cell of notebooks/contagion.ipynb in ONE fresh namespace (tests/nb_exec.py) with a MOCK model stack (tests/mock_stack.py).
The run cell's subprocess (`python -m ec.contagion run ...`) is emulated in-process from the notebook's own embedded copy of the project files.
Then the frozen analysis is run on the notebook's output (end to end: load, verify, regrade, decision).
Needs their code at the pinned commit (runs/paper_code_d95e009).  Run: python tests/test_contagion_notebook.py"""
import ast, builtins, contextlib, io, json, shutil, sys, tempfile, traceback, types
import numpy  # noqa: F401  (their code imports it; nb_exec drops modules a run imported)
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests")); sys.path.insert(0, str(ROOT / "notebooks")); sys.path.insert(0, str(ROOT / "analysis"))
import nb_exec as X  # noqa: E402
import mock_stack as M  # noqa: E402
from ec import sinha as S  # noqa: E402
import analyze_contagion as A  # noqa: E402  (imported before any module juggling)

NB = ROOT / "notebooks" / "contagion.ipynb"
PAPER = S.fetch_paper(ROOT / "runs" / "paper_code_d95e009")
nb = json.loads(NB.read_text(encoding="utf-8"))
SRC = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
QW3 = "Qwen/Qwen3-8B"
ARMS = ("F0", "F1", "N0", "N1", "P0", "P1")


def popen_emulator(calls):
    def popen(cmd, *a, cwd=None, env=None, **k):
        calls.append(("popen", list(map(str, cmd)), cwd))
        assert list(cmd[1:4]) == ["-m", "ec.contagion", "run"], cmd
        buf, rc = io.StringIO(), 0
        for m in [m for m in sys.modules if m == "ec" or m.startswith("ec.")]:
            del sys.modules[m]
        sys.path.insert(0, str(cwd))
        with contextlib.redirect_stdout(buf):
            try:
                import ec.contagion as C
                assert Path(C.__file__).resolve().parents[1] == Path(cwd).resolve(), C.__file__          # the embedded copy, not the repo's
                rc = C.main(list(map(str, cmd[3:])))
            except SystemExit as e:
                rc = e.code if isinstance(e.code, int) else 1
                print(e)
            except Exception:                                                                    # noqa: BLE001
                traceback.print_exc(file=buf); rc = 1
        return types.SimpleNamespace(stdout=iter(buf.getvalue().splitlines(True)), wait=lambda: rc)
    return popen


def run_nb(t, acc=100, think=False, settings=None, pre=None, **kw):
    M.reset(models={QW3: {"acc": (lambda n: acc[n]) if isinstance(acc, dict) else (lambda n: acc), "think": think}})
    tmp = Path(t)
    if not (tmp / "tmp_ec" / "paper_code").exists():
        shutil.copytree(PAPER, tmp / "tmp_ec" / "paper_code")
    if pre:
        pre(tmp)
    repo_ec = {m: sys.modules.pop(m) for m in list(sys.modules) if m == "ec" or m.startswith("ec.")}
    try:
        ns, calls, out = X.execute(NB, t, settings=settings, fake_modules=M.all_modules(False), popen_factory=popen_emulator, run_passthrough=("git",), **kw)
    finally:
        sys.modules.update(repo_ec)
    return ns, calls, out, tmp / "working" / "results" / "contagion"


def expect_fail(fn, *needles):
    try:
        fn()
    except RuntimeError as e:
        assert all(n in str(e) for n in needles), (needles, str(e)[-1500:])
        return
    raise AssertionError(f"expected a failure containing {needles}")


# ---------------- structure ----------------
assert nb["cells"][0]["cell_type"] == "code" and SRC[0].lstrip().startswith("BUILD_ID = "), "BUILD_ID is in the FIRST cell"
bid = next(l for l in SRC[0].split("\n") if l.startswith("BUILD_ID")).split("'")[1]
for old in list((ROOT / "kaggle").glob("*.ipynb")) + [ROOT / "notebooks" / "stage2_pilot_headroom.ipynb"]:
    assert bid not in old.read_text(encoding="utf-8"), f"BUILD_ID must be new ({old.name})"
import build_contagion_notebook as B  # noqa: E402
assert B.BUILD_ID == bid and json.loads(NB.read_text(encoding="utf-8")) == B.nb, "notebook is not what the builder makes: rebuild it"
for name, text in B.TEXT.items():
    assert (ROOT / name).read_bytes().decode("utf-8") == text, name
assert "DECODING = 'greedy'" in SRC[0] and all("BATCH" not in s and "extension" not in s for s in SRC if not s.startswith("# ---- project file"))
assert "MAX_MODEL_LEN = 8192" in SRC[0]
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
print("ok  notebook structure: BUILD_ID in the first cell and new; notebook = builder output; embedded files = repo files; no undefined names")

# ---------------- greedy main, small n, mock model ----------------
# the mock tokenizer is byte-level (about 4x a real tokenizer's token counts), so the tests raise max_model_len; one test below uses the real 8192
BIGLEN = "40000"
SET = {"N_SAMPLES": "20", "MAX_MODEL_LEN": BIGLEN}
PLANT = {101: 60, 121: 60, 91: 60}                    # the mock's n_turn = assistant turns + 1 = 80 + R + 1 (R = 20 -> 101, 40 -> 121, 10 -> 91)
with tempfile.TemporaryDirectory() as t:
    ns, calls, out, R = run_nb(t, acc=PLANT, settings=SET)
    assert "contagion seeds ok" in out and "OK: 0 think tags" in out and "switch-template diff" in out and "-You are an AI assistant." in out
    assert "headroom pilot R = 20" in out and "chosen R = 20" in out and "HEADROOM MARGINAL" not in out
    pops = [c for c in calls if c[0] == "popen"]
    assert len(pops) == 1 and pops[0][1][pops[0][1].index("--build-id") + 1] == bid and "greedy" in pops[0][1] and pops[0][1][pops[0][1].index("--n") + 1] == "20"
    assert "--batch" not in pops[0][1] and pops[0][1][pops[0][1].index("--max-model-len") + 1] == BIGLEN
    assert ns["C"].__file__.startswith(str(Path(t))), "cells ran the embedded copy"
    assert sorted(p.name for p in R.glob("contagion_greedy_main_*.jsonl")) == [f"contagion_greedy_main_{a}.jsonl" for a in sorted(ARMS)]
    assert sorted(p.name for p in (R / "headroom_pilot").glob("*.jsonl")) == ["contagion_greedy_pilotR20_F0.jsonl", "contagion_greedy_pilotR20_N0.jsonl"], "pilot saved separately"
    assert (R / "headroom_pilot" / "pilot_selection.json").exists()
    assert (R / "run_manifest_contagion_greedy_main.json").exists() and (R / "run_manifest_contagion_greedy_main.json.sha256").exists()
    for a in ARMS:
        assert f"prompt tokens {a}: mean" in out and f"[main] {a}: n = " in out
    assert "max" in out and "prompt length check: F0" in out and "prompt length check: N0" in out
    L = M.CONFIG["llm_calls"]
    assert len(L) == 1 and L[0]["disable_custom_all_reduce"] is True and L[0]["enforce_eager"] is True and L[0]["dtype"] == "half" and L[0]["model"] == QW3
    assert L[0]["revision"] == "b968826d9c46dd6066d109eabc6255188de91218" and L[0]["max_model_len"] == int(BIGLEN)
    assert {(g["temperature"], g["top_p"]) for g in M.CONFIG["gen_calls"] if g["max_tokens"] == 1024} == {(0.0, 1.0)}
    man = json.loads((R / "run_manifest_contagion_greedy_main.json").read_text())
    assert man["decoding"] == "greedy" and man["n"] == 20 and man["n_P"] == 10 and man["R"] == 20 and man["headroom_marginal"] is False
    assert sorted(man["files"]) == [f"contagion_greedy_main_{a}.jsonl" for a in sorted(man["arms"])] and len(man["pilot_files"]) == 2
    assert man["build_id"] == bid and man["engine_kwargs"] == {"disable_custom_all_reduce": True, "enforce_eager": True} and man["pilot_selection"]["R"] == 20
    assert 810_000_000 <= min(ns["SEEDS_USED"]) and max(ns["SEEDS_USED"]) <= 810_999_999 and all(812_000_000 <= s <= 812_999_999 for s in ns["PILOT_SEEDS"])
    recs = [json.loads(l) for l in (R / "contagion_greedy_main_F1.jsonl").read_text().splitlines()]
    assert len(recs) == 20 and all(not r["think_tag"] and r["R"] == 20 for r in recs) and 3 <= sum(r["g1"] for r in recs) <= 17     # planted ~60%
    assert len([json.loads(l) for l in (R / "contagion_greedy_main_P0.jsonl").read_text().splitlines()]) == 10
    assert ns["CHECK"]["think_tag_outputs"] == 0 and ns["CHECK"]["outputs"] == 20 * 4 + 10 * 2 + 20 * 2         # main + pilot outputs are checked
    M.CONFIG["gen_calls"].clear()                          # resume: the same working folder again -> every arm (pilot and main) is skipped
    ns2, calls2, out2, R2 = run_nb(t, acc=PLANT, settings=SET, pre=lambda tmp: None)
    assert out2.count("already done") == 2 + 6 and not [g for g in M.CONFIG["gen_calls"] if g["max_tokens"] == 1024], "finished arms are skipped (resume)"
print("ok  full greedy run with the mock model: pilot (R = 20) then main in one process, per-arm files + checksums, pilot saved apart, manifest with R, "
      "engine kwargs, greedy sampling, mean / max prompt tokens, resume skips finished arms")

# ---------------- pilot choices inside the notebook ----------------
with tempfile.TemporaryDirectory() as t:                  # R = 20 too easy (100%) -> R = 40 chosen; all F/N prompts have 80 + 40 prior turns
    ns, calls, out, R = run_nb(t, acc={101: 100, 121: 60, 91: 60}, settings=SET)
    man = json.loads((R / "run_manifest_contagion_greedy_main.json").read_text())
    assert man["R"] == 40 and not man["headroom_marginal"] and "chosen R = 40" in out
    assert sorted(p.name for p in (R / "headroom_pilot").glob("*.jsonl")) == [f"contagion_greedy_pilotR{r}_{a}.jsonl" for r in (20, 40) for a in ("F0", "N0")]
    recs = [json.loads(l) for l in (R / "contagion_greedy_main_N1.jsonl").read_text().splitlines()]
    assert all(r["R"] == 40 and len(r["keys"]) == 41 for r in recs)
    assert all("R" not in json.loads(l) for l in (R / "contagion_greedy_main_P1.jsonl").read_text().splitlines()), "P arms do not depend on R"
with tempfile.TemporaryDirectory() as t:                  # nothing qualifies: marginal, flagged, closest R chosen
    ns, calls, out, R = run_nb(t, acc={101: 100, 121: 100, 91: 100}, settings=SET)
    man = json.loads((R / "run_manifest_contagion_greedy_main.json").read_text())
    assert man["headroom_marginal"] is True and man["R"] == 20 and "HEADROOM MARGINAL" in out
    assert len(list((R / "headroom_pilot").glob("*.jsonl"))) == 6 and "(HEADROOM MARGINAL)" in out
print("ok  pilot inside the notebook: R = 40 when 20 is too easy; marginal flagged in the log, the manifest and the final cell")

# ---------------- fallback decoding ----------------
with tempfile.TemporaryDirectory() as t:
    ns, calls, out, R = run_nb(t, acc=PLANT, settings={**SET, "DECODING": "'t07'"})
    assert {(g["temperature"], g["top_p"]) for g in M.CONFIG["gen_calls"] if g["max_tokens"] == 1024} == {(0.7, 0.8)}
    assert all(811_000_000 <= s <= 811_999_999 for s in ns["SEEDS_USED"]) and (R / "contagion_t07_main_P1.jsonl").exists()
    man = json.loads((R / "run_manifest_contagion_t07_main.json").read_text())
    assert man["n"] == 20 and man["n_P"] == 20 and (R / "headroom_pilot" / "contagion_t07_pilotR20_F0.jsonl").exists()
expect_fail(lambda: run_nb(tempfile.mkdtemp(), settings={"DECODING": "'bogus'"}), "bogus")
print("ok  DECODING = 't07': T 0.7 / top-p 0.8, the 811M block, all six arms at the same n, its own pilot")

# ---------------- protocol failure, overlap refusal, context abort ----------------
with tempfile.TemporaryDirectory() as t:
    expect_fail(lambda: run_nb(t, acc=60, think=True, settings=SET), "PROTOCOL FAILURE", "140 of 140")


def plant_overlap(tmp):
    (tmp / "tmp_ec" / "data").mkdir(parents=True, exist_ok=True)         # stage2_seeds.json is not an embedded file, so it survives the file cells
    s = json.loads((ROOT / "data" / "contagion_seeds.json").read_text())["seeds"]["headroom_pilot"][5]
    (tmp / "tmp_ec" / "data" / "stage2_seeds.json").write_text(json.dumps({"seeds": [s]}))


with tempfile.TemporaryDirectory() as t:
    expect_fail(lambda: run_nb(t, settings=SET, pre=plant_overlap), "contagion seed check FAILED", "contagion_headroom and stage2 share 1 seed")
    assert not M.CONFIG["llm_calls"], "refused before any model was started"
with tempfile.TemporaryDirectory() as t:                  # default max_model_len 8192 with the byte-level mock tokenizer: prompts do not fit -> abort before the model starts
    expect_fail(lambda: run_nb(t, settings={"N_SAMPLES": "20"}), "CONTEXT OVERFLOW", "max_model_len 8192")
    assert not M.CONFIG["llm_calls"] and not M.CONFIG["gen_calls"], "nothing generated, the model was not even started"
print("ok  think tags -> PROTOCOL FAILURE after the results are saved; an overlapping seed file -> refused before any model runs; "
      "a prompt over max_model_len -> CONTEXT OVERFLOW before the model starts")

# ---------------- a prompt-length mismatch stops the run before any generation ----------------
import ec.contagion as CC  # noqa: E402
try:
    CC.token_check({"F0": 1000.0, "F1": 1020.0})
    raise AssertionError("a 2% mismatch was accepted")
except CC.ContagionError as e:
    assert "PROMPT LENGTH MISMATCH" in str(e)
print("ok  a token-count mismatch raises (prepare() calls token_check before the first generate)")

# ---------------- end to end: the frozen analysis on the notebook's output ----------------
with tempfile.TemporaryDirectory() as t:
    ns, calls, out, R = run_nb(t, acc=PLANT, settings=SET)
    keep = Path(t) / "main"; shutil.copytree(R, keep, ignore=shutil.ignore_patterns("code", "*.log"))
    mod = S.paper_module(PAPER)
    Mm, Rm = A.load_batch(keep)
    probs = A.verify_and_regrade(Mm, Rm, mod, registered_n=False, out=keep)
    assert probs == [], probs[:5]
    assert any("registered n" in p for p in A.verify_and_regrade(Mm, Rm, mod, registered_n=True))        # n = 20 is not the pre-registered n
    res = A.analyze_records(Rm, "greedy")
    assert res["n"] == {**{a: 20 for a in A.FN_ARMS}, "P0": 10, "P1": 10} and res["protocol_failures"] == 0 and res["decision"]["line"].startswith("DECISION: ")
    assert res["decision"]["code"] == "RUN_FALLBACK"       # the mock model ignores the noise, so H0 fails
    print("   decision on mock data:", res["decision"]["line"])
    tamper = Path(t) / "tamper"; shutil.copytree(keep, tamper)
    f = tamper / "contagion_greedy_main_F0.jsonl"
    f.write_text(f.read_text() + " ")
    try:
        A.load_batch(tamper)
        raise AssertionError("tampered file accepted")
    except SystemExit as e:
        assert "checksum mismatch" in str(e)
    Rm["F0"][0]["raw"] = "<answer>1234567</answer>"
    assert any("re-grading" in p for p in A.verify_and_regrade(Mm, Rm, mod, registered_n=False))
    # the pilot is cross-checked against the manifest and never read as data
    sel_f = keep / "headroom_pilot" / "pilot_selection.json"
    sel = json.loads(sel_f.read_text()); sel["R"] = 40; G_ = __import__("ec.gpu", fromlist=["x"])
    G_.write_json(sel_f, sel)
    Mm2, Rm2 = A.load_batch(keep)
    assert any("pilot" in p for p in A.verify_pilot(keep, Mm2))
    (keep / "headroom_pilot" / "contagion_greedy_pilotR20_F0.jsonl").write_text("x")
    assert any("checksum" in p or "pilot" in p for p in A.verify_pilot(keep, Mm2))
    raises = None
    try:
        A.merge_batches(Mm, Rm)
    except A.MergeRefused as e:
        raises = str(e)
    assert raises and "merge REFUSED" in raises
print("ok  end to end: manifest + checksums verify, histories at the manifest's R and gradings reproduce from the raw outputs, the pilot is cross-checked, "
      "the registered n is enforced, a decision line is printed, tampering is caught, any merge is refused")
print("all contagion notebook execution tests passed")
