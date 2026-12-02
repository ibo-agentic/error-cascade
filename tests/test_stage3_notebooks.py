"""Executes EVERY code cell of each generated Stage 3 notebook (notebooks/stage3_<model>.ipynb) in ONE fresh namespace (tests/nb_exec.py) with a MOCK model stack:
a fake vllm whose 'model' really reads the rendered prompt (dictionary, history, last key) and answers with a planted accuracy per (arm kind, number of turns), a fake
transformers whose chat template depends on the model family (Llama pins the date, Qwen3 adds the empty think stub), the fake Hugging Face Hub / Kaggle secrets of
tests/mock_stack.py. The run cell's subprocess (`python -m ec.stage3 run ...`) is emulated in-process from the notebook's own embedded copy of the project files.
Then the frozen analysis functions are run on the notebook's output (load, verify, regrade, pilot cross-check, claims) and the claim combiner on the result.
Needs their code at the pinned commit (runs/paper_code_d95e009).  Run: python tests/test_stage3_notebooks.py"""
import ast, builtins, contextlib, io, json, re, shutil, sys, tempfile, traceback, types
import numpy  # noqa: F401  (their code imports it; nb_exec drops modules a run imported)
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests")); sys.path.insert(0, str(ROOT / "notebooks")); sys.path.insert(0, str(ROOT / "analysis"))
import nb_exec as X  # noqa: E402
import mock_stack as M  # noqa: E402
from ec import sinha as S, stage3 as T  # noqa: E402
import analyze_stage3 as A  # noqa: E402  (imported before any module juggling)
import combine_stage3 as K  # noqa: E402
import build_stage3_notebook as B  # noqa: E402

PAPER = S.fetch_paper(ROOT / "runs" / "paper_code_d95e009")
MODELS = list(T.MODELS)
RUNKEYS = list(B.RUNS)                      # qwen3_8b, llama31_8b, olmo3_7b_partA, olmo3_7b_partB, qwen25_7b
NB = dict(B.NOTEBOOKS)
BIGLEN = "60000"            # the mock tokenizer is byte-level (about 4x a real tokenizer); one test uses the real 8192


# ---------------- mock model stack ----------------
class FakeTok:
    eos_token_id, pad_token_id = 0, 0

    def __init__(self, family):
        self.family = family

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False, **kw):
        msgs = [dict(m) for m in msgs]
        if self.family == "llama":
            msgs[0]["content"] = f"Cutting Knowledge Date: December 2023\nToday Date: {kw.get('date_string', 'TODAY')}\n\n" + msgs[0]["content"].strip()
        s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs) + "<|im_start|>assistant\n"
        return s + ("<think>\n\n</think>\n\n" if kw.get("enable_thinking") is False else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(text.encode("utf-8"))}


def stage3_modules(behaviour):
    """behaviour[repo] = {'A': f(n_turn) -> % correct, 'C': f(n_turn) -> % correct, 'think': bool}; default 100% everywhere."""
    class SamplingParams:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class LLM:
        def __init__(self, **kw):
            M.CONFIG["llm_calls"].append(kw)
            self.repo = kw["model"]

        def generate(self, prompts, params, use_tqdm=False):
            b = behaviour.get(self.repo, {})
            out = []
            for p, sp in zip(prompts, params):
                M.CONFIG["gen_calls"].append({"model": self.repo, "temperature": sp.temperature, "top_p": sp.top_p, "max_tokens": sp.max_tokens})
                txt = bytes(p["prompt_token_ids"]).decode("utf-8")
                sysm = re.search(r"<\|im_start\|>system\n(.*?)<\|im_end\|>\n<\|im_start\|>user\n", txt, re.S).group(1)
                d = ast.literal_eval(re.search(r"The dictionary to maintain:\n(\{.*\})\nReady", sysm).group(1))
                turns = re.findall(r"<\|im_start\|>(user|assistant)\n(.*?)<\|im_end\|>\n", txt[txt.index("<|im_start|>user"):], re.S)
                key = turns[-1][1]
                asst = [c for r, c in turns if r == "assistant"]
                prev = int(re.match(r"<answer>(-?\d+)</answer>", asst[-1]).group(1)) if asst else 0
                kind = "C" if "New task:" in txt else "A"
                n_turn = len(asst) + 1
                acc = b.get(kind, lambda n: 100)(n_turn)
                good = prev + d[key]
                text = f"<answer>{good}</answer>" if sp.seed % 100 < acc else f"<answer>{good + 1}</answer>"
                text = "I really do not know." if b.get("garbage") else text
                text = ("<think>hmm</think>" if b.get("think") else "") + text
                out.append(types.SimpleNamespace(outputs=[types.SimpleNamespace(text=text, token_ids=list(text.encode()), finish_reason="stop")]))
            return out

    v, inp = types.ModuleType("vllm"), types.ModuleType("vllm.inputs")
    v.__version__, v.LLM, v.SamplingParams, v.inputs = "0.26.0", LLM, SamplingParams, inp
    inp.TokensPrompt = lambda prompt_token_ids: {"prompt_token_ids": prompt_token_ids}
    tr = types.ModuleType("transformers")

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(repo, revision=None, **k):
            return FakeTok(next(f for (r, _, f, _) in T.MODELS.values() if r == repo))
    tr.AutoTokenizer = AutoTokenizer
    return {"vllm": v, "vllm.inputs": inp, "transformers": tr}


def all_modules(behaviour, with_secret=True):
    m = {**M.hub_module(), **stage3_modules(behaviour)}
    if with_secret:
        m.update(M.kaggle_secrets_module())
    return m


def popen_emulator(calls):
    def popen(cmd, *a, cwd=None, env=None, **k):
        calls.append(("popen", list(map(str, cmd)), cwd))
        assert list(cmd[1:4]) == ["-m", "ec.stage3", "run"], cmd
        buf, rc = io.StringIO(), 0
        for m in [m for m in sys.modules if m == "ec" or m.startswith("ec.")]:
            del sys.modules[m]
        sys.path.insert(0, str(cwd))
        with contextlib.redirect_stdout(buf):
            try:
                import ec.stage3 as T3
                assert Path(T3.__file__).resolve().parents[1] == Path(cwd).resolve(), T3.__file__          # the embedded copy, not the repo's
                rc = T3.main(list(map(str, cmd[3:])))
            except SystemExit as e:
                rc = e.code if isinstance(e.code, int) else 1
                print(e)
            except Exception:                                                                    # noqa: BLE001
                traceback.print_exc(file=buf); rc = 1
        return types.SimpleNamespace(stdout=iter(buf.getvalue().splitlines(True)), wait=lambda: rc)
    return popen


def run_nb(model, t, behaviour=None, settings=None, pre=None, with_secret=True, token=None, access=(), **kw):
    """model = the run key of B.RUNS (the notebook file name without stage3_)."""
    M.reset(token=token, token_access=set(access))
    tmp = Path(t)
    if not (tmp / "tmp_ec" / "paper_code").exists():
        shutil.copytree(PAPER, tmp / "tmp_ec" / "paper_code")
    if pre:
        pre(tmp)
    repo_ec = {m: sys.modules.pop(m) for m in list(sys.modules) if m == "ec" or m.startswith("ec.")}
    try:
        ns, calls, out = X.execute(NB[model], t, settings=settings, fake_modules=all_modules(behaviour or {}, with_secret), popen_factory=popen_emulator, run_passthrough=("git",), **kw)
    finally:
        sys.modules.update(repo_ec)
    return ns, calls, out, tmp / "working" / "results" / "stage3" / model


def expect_fail(fn, *needles):
    try:
        fn()
    except RuntimeError as e:
        assert all(n in str(e) for n in needles), (needles, str(e)[-1800:])
        return str(e)
    raise AssertionError(f"expected a failure containing {needles}")


# ---------------- structure (all four notebooks) ----------------
ids = {}
for k in RUNKEYS:
    model_k, part_k = B.RUNS[k]
    nb = json.loads(NB[k].read_text(encoding="utf-8"))
    SRC = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert nb["cells"][0]["cell_type"] == "code" and SRC[0].lstrip().startswith("BUILD_ID = "), "BUILD_ID is in the FIRST cell"
    g = lambda name: re.search(rf"^{name} = '([^']*)'", SRC[0], re.M).group(1)          # noqa: E731
    ids[k] = (g("BUILD_ID"), g("COMMON_ID"))
    assert g("MODEL_KEY") == model_k and g("PART") == part_k and g("MODEL_NAME") == T.MODELS[model_k][0] and g("REVISION") == T.MODELS[model_k][1], "the model (and part) is fixed in the first cell"
    assert (g("BUILD_ID"), g("COMMON_ID")) == (B.build_id(model_k, part_k), B.COMMON_ID) and nb == B.NBS[k], f"{k}: notebook is not what the builder makes: rebuild it"
    for name, text in B.TEXT.items():
        assert (ROOT / name).read_bytes().decode("utf-8") == text, name
    assert "MAX_MODEL_LEN = 8192" in SRC[0] and "TP = 2" in SRC[0] and "N_SAMPLES = None" in SRC[0]
    assert ("auth_check" in SRC[0]) and ("GATED_KEYS = " + repr(list(T.GATED)) in SRC[0])
    defined = set(dir(builtins))
    for n, src in enumerate(SRC):
        tree = ast.parse(src)
        stores = {x.id for x in ast.walk(tree) if isinstance(x, ast.Name) and isinstance(x.ctx, (ast.Store, ast.Del))}
        for x in ast.walk(tree):
            if isinstance(x, (ast.Import, ast.ImportFrom)):
                stores |= {(a.asname or a.name).split(".")[0] for a in x.names}
            if isinstance(x, (ast.FunctionDef, ast.ClassDef)):
                stores.add(x.name)
            if isinstance(x, (ast.FunctionDef, ast.Lambda)):
                stores |= {a.arg for a in x.args.args + x.args.kwonlyargs}
            if isinstance(x, ast.ExceptHandler) and x.name:
                stores.add(x.name)
        undefined = sorted({x.id for x in ast.walk(tree) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load)} - defined - stores)
        assert not undefined, f"{k}: code cell {n} uses undefined names {undefined}"
        defined |= stores
assert len({b for b, _ in ids.values()}) == 5 and len({c for _, c in ids.values()}) == 1, "own BUILD_ID per notebook (5 notebooks), one COMMON_ID"
assert not (ROOT / "notebooks" / "stage3_olmo3_7b.ipynb").exists() and all(not f.exists() for f in B.FORBIDDEN), "the single OLMo notebook must not exist"
assert sorted(B.RUNS) == ["llama31_8b", "olmo3_7b_partA", "olmo3_7b_partB", "qwen25_7b", "qwen3_8b"]
old = list((ROOT / "kaggle").glob("*.ipynb")) + [ROOT / "notebooks" / "stage2_pilot_headroom.ipynb", ROOT / "notebooks" / "contagion.ipynb"]
for f in old:
    txt = f.read_text(encoding="utf-8")
    assert not any(b in txt or c in txt for b, c in ids.values()), f"ids must be new ({f.name})"
print("ok  five notebooks (OLMo in two parts, no single OLMo notebook): first cell has BUILD_ID / COMMON_ID / model (fixed); notebook = builder output; embedded files = repo files; no undefined names; new ids")

# ---------------- full run, small n, mock model: Qwen3 ----------------
SET = {"N_SAMPLES": "20", "MAX_MODEL_LEN": BIGLEN}
Q3 = T.MODELS["qwen3_8b"][0]
PLANT = {"A": lambda n: {101: 60, 76: 60, 51: 60}[n], "C": lambda n: {101: 60, 121: 60, 91: 60}[n]}      # n_turn = L + 1 (A) or 80 + R + 1 (C)
with tempfile.TemporaryDirectory() as t:
    ns, calls, out, R = run_nb("qwen3_8b", t, {Q3: PLANT}, SET)
    assert "stage 3 seeds ok" in out and "OK: sanity gate passed; prompt lengths matched; 0 think tags" in out
    assert "headroom pilot L = 100" in out and "chosen L = 100" in out and "headroom pilot R = 20" in out and "chosen R = 20" in out and "MARGINAL" not in out
    pops = [c for c in calls if c[0] == "popen"]
    cmd = pops[0][1]
    assert len(pops) == 1 and cmd[cmd.index("--model") + 1] == "qwen3_8b" and cmd[cmd.index("--build-id") + 1] == ids["qwen3_8b"][0] and cmd[cmd.index("--common-id") + 1] == ids["qwen3_8b"][1]
    assert cmd[cmd.index("--n") + 1] == "20" and cmd[cmd.index("--max-model-len") + 1] == BIGLEN and cmd[cmd.index("--tp") + 1] == "2"
    assert ns["T"].__file__.startswith(str(Path(t))), "cells ran the embedded copy"
    names = sorted(p.name for p in R.glob("stage3_qwen3_8b_main_*.jsonl"))
    assert names == [f"stage3_qwen3_8b_main_{a}.jsonl" for a in sorted(T.ARMS)], names
    assert sorted(p.name for p in (R / "headroom_pilot").glob("*.jsonl")) == ["stage3_qwen3_8b_pilotL100_A0.jsonl", "stage3_qwen3_8b_pilotR20_F0.jsonl", "stage3_qwen3_8b_pilotR20_Nout0.jsonl"]
    assert (R / "headroom_pilot" / "pilot_selection_A.json").exists() and (R / "headroom_pilot" / "pilot_selection_C.json").exists()
    mp = R / "run_manifest_stage3_qwen3_8b_main.json"
    assert mp.exists() and (R / "run_manifest_stage3_qwen3_8b_main.json.sha256").exists()
    for a in T.ARMS:
        assert f"prompt tokens {a}: mean" in out and f"[main] {a}: n = " in out
    assert "prompt length check: A0" in out and "prompt length check: Nin0" in out and "prompt length check: F0" in out
    L = M.CONFIG["llm_calls"]
    assert len(L) == 1 and L[0]["disable_custom_all_reduce"] is True and L[0]["enforce_eager"] is True and L[0]["dtype"] == "half" and L[0]["model"] == Q3
    assert L[0]["revision"] == T.MODELS["qwen3_8b"][1] and L[0]["max_model_len"] == int(BIGLEN) and L[0]["tensor_parallel_size"] == 2
    assert {(g["temperature"], g["top_p"]) for g in M.CONFIG["gen_calls"] if g["max_tokens"] == 1024} == {(0.0, 1.0)}
    man = json.loads(mp.read_text())
    assert man["build_id"] == ids["qwen3_8b"][0] and man["common_id"] == ids["qwen3_8b"][1] and man["L"] == 100 and man["R"] == 20
    assert man["headroom_marginal_L"] is False and man["headroom_marginal_R"] is False and man["n"]["F0"] == 20 and man["n"]["Nin1"] == 20
    assert set(man["files"]) == {f"stage3_qwen3_8b_main_{a}.jsonl" for a in T.ARMS} and len(man["pilot_files"]) == 3
    # A3 in the output: its last five totals are clean
    a3 = [json.loads(l) for l in (R / "stage3_qwen3_8b_main_A3.jsonl").read_text().splitlines()]
    assert all(r["noise_prev"] == 0 and all(s < 95 for s, _ in r["draws"]) for r in a3)
    # ---- the frozen analysis on this output (end to end) ----
    mod = S.paper_module(PAPER)
    from ec.task import load_dictionary
    Mf, recs = A.load_batch(R)
    problems = A.verify_and_regrade(Mf, recs, mod, registered_n=False, out=R)
    assert problems == [], problems[:5]
    probs_n = A.verify_and_regrade(Mf, recs, mod, registered_n=True, out=R)
    assert any("registered n" in p for p in probs_n), "n = 20 is not the registered n"
    res = A.analyze_records(recs, Mf["family"], load_dictionary())
    assert res["protocol_failures"] == 0 and res["n"]["F0"] == 20
    # tampering is caught
    r0 = json.loads((R / "stage3_qwen3_8b_main_A0.jsonl").read_text().splitlines()[0])
    f = R / "stage3_qwen3_8b_main_A0.jsonl"
    f.write_text(f.read_text() + " ")
    try:
        A.load_batch(R)
    except SystemExit as e:
        assert "checksum" in str(e) or "missing" in str(e)
    else:
        raise AssertionError("a modified arm file must be refused")
    f.write_text(f.read_text().rstrip(" "))
    # a re-graded record that disagrees is reported (checksums recomputed so only the content check can see it)
    from ec import gpu as G
    rows = [json.loads(l) for l in f.read_text().splitlines()]
    rows[0]["g1"] = not rows[0]["g1"]
    G.write_jsonl(f, rows)
    man2 = json.loads(mp.read_text()); man2["files"][f.name] = G.sha256(f)
    G.write_json(mp, man2)
    Mf2, recs2 = A.load_batch(R)
    assert any("A0 sample 0" in p and "re-grading" in p for p in A.verify_and_regrade(Mf2, recs2, mod, registered_n=False))
print("ok  qwen3 greedy n = 20 (mock model): pilot L = 100 / R = 20, files + checksums + manifest ids, vLLM settings, A3 clean tail, analysis loads / verifies / regrades; tampering caught")

# ---------------- pilot choices ----------------
with tempfile.TemporaryDirectory() as t:
    beh = {"A": lambda n: {101: 5, 76: 5, 51: 60}[n], "C": lambda n: {101: 5, 121: 60, 91: 60}[n]}      # L: 100 and 75 out of band -> 50; R: 20 out -> 40
    ns, calls, out, R = run_nb("qwen3_8b", t, {Q3: beh}, SET)
    man = json.loads((R / "run_manifest_stage3_qwen3_8b_main.json").read_text())
    assert man["L"] == 50 and man["R"] == 40 and not man["headroom_marginal_L"] and not man["headroom_marginal_R"], (man["L"], man["R"])
    assert sorted(p.name for p in (R / "headroom_pilot").glob("*.jsonl")) == sorted(
        ["stage3_qwen3_8b_pilotL100_A0.jsonl", "stage3_qwen3_8b_pilotL75_A0.jsonl", "stage3_qwen3_8b_pilotL50_A0.jsonl", "stage3_qwen3_8b_pilotR20_F0.jsonl",
         "stage3_qwen3_8b_pilotR20_Nout0.jsonl", "stage3_qwen3_8b_pilotR40_F0.jsonl", "stage3_qwen3_8b_pilotR40_Nout0.jsonl"])
    Mf, recs = A.load_batch(R)
    assert A.verify_and_regrade(Mf, recs, S.paper_module(PAPER), registered_n=False, out=R) == []
with tempfile.TemporaryDirectory() as t:
    beh = {"A": lambda n: 100, "C": lambda n: 100}          # 100% everywhere: nothing qualifies, all distances tie (.15) -> the earlier setting, flagged marginal (the closest-setting rule itself is tested in test_stage3.py)
    ns, calls, out, R = run_nb("qwen3_8b", t, {Q3: beh}, SET)
    man = json.loads((R / "run_manifest_stage3_qwen3_8b_main.json").read_text())
    assert man["L"] == 100 and man["headroom_marginal_L"] is True and man["R"] == 20 and man["headroom_marginal_R"] is True, (man["L"], man["R"])
    assert "HEADROOM MARGINAL" in out
print("ok  pilot choices through the notebook: L 100 -> 75 -> 50, R 20 -> 40, and the marginal case (nothing qualifies: flagged, tie to the earlier setting)")

# ---------------- protocol failure, context overflow (seed-overlap refusals are tested in test_stage3.py; a changed embedded seeds file is refused by the verify cell) ----------------
with tempfile.TemporaryDirectory() as t:
    expect_fail(lambda: run_nb("qwen3_8b", t, {Q3: {**PLANT, "think": True}}, SET), "PROTOCOL FAILURE")
    R = Path(t) / "working" / "results" / "stage3" / "qwen3_8b"
    assert (R / "run_manifest_stage3_qwen3_8b_main.json").exists(), "results are saved even on a protocol failure"
with tempfile.TemporaryDirectory() as t:
    msg = expect_fail(lambda: run_nb("qwen3_8b", t, {Q3: PLANT}, {"N_SAMPLES": "20", "MAX_MODEL_LEN": "8192"}), "the run failed", "CONTEXT OVERFLOW")
    R = Path(t) / "working" / "results" / "stage3" / "qwen3_8b"
    assert not list(R.glob("stage3_*.jsonl")) and not M.CONFIG["llm_calls"], "nothing is generated and the model is never started on a context overflow"
print("ok  protocol failure (think tags, results kept), CONTEXT OVERFLOW at the real 8192 aborts before the model starts")

# ---------------- Llama: HF token check before any GPU work ----------------
LL, OL, Q25 = T.MODELS["llama31_8b"][0], T.MODELS["olmo3_7b"][0], T.MODELS["qwen25_7b"][0]
with tempfile.TemporaryDirectory() as t:
    m1 = expect_fail(lambda: run_nb("llama31_8b", t, {LL: PLANT}, SET, with_secret=False), "STOP", "gated", "HF_TOKEN", "no GPU time was used")
with tempfile.TemporaryDirectory() as t:
    m2 = expect_fail(lambda: run_nb("llama31_8b", t, {LL: PLANT}, SET, token="hf_x", access=()), "STOP", "NO access", "Olmo")
    assert not M.CONFIG["llm_calls"] and ("auth_check", LL, True) in M.CONFIG["hub_calls"]
    assert "hf_x" not in m2, "the token is never printed"
with tempfile.TemporaryDirectory() as t:
    ns, calls, out, R = run_nb("llama31_8b", t, {LL: PLANT}, SET, token="hf_x", access=(LL,))
    assert "Hugging Face access to meta-llama/Llama-3.1-8B-Instruct ok" in out and "OK: sanity gate passed; prompt lengths matched" in out and "0 think tags" not in out
    man = json.loads((R / "run_manifest_stage3_llama31_8b_main.json").read_text())
    assert man["family"] == "llama" and man["revision"] == T.MODELS["llama31_8b"][1] and M.CONFIG["llm_calls"][0]["model"] == LL
    rows = [json.loads(l) for l in (R / "stage3_llama31_8b_main_A0.jsonl").read_text().splitlines()]
    assert all(r["raw"].startswith("<answer>") for r in rows)
with tempfile.TemporaryDirectory() as t:                                   # a non-gated model never asks for a token; OLMo runs as part A and part B
    ns, calls, out, RA = run_nb("olmo3_7b_partA", Path(t) / "a", {OL: PLANT}, SET, with_secret=False)
    assert "Hugging Face access" not in out and "OK: sanity gate passed; prompt lengths matched" in out and "part A" in out
    man = json.loads((RA / "run_manifest_stage3_olmo3_7b_partA_main.json").read_text())
    assert man["family"] == "olmo" and man["part"] == "A" and M.CONFIG["llm_calls"][0]["model"] == OL and not [c for c in M.CONFIG["hub_calls"] if c[0] == "auth_check"]
    assert man["arms"] == list(T.ARMS_OF_PART["A"]) and man["L"] == 100 and man["R"] is None and man["pilot_selection_C"] is None and man["sanity_gate"]["passed"] is True
    assert sorted(p.name for p in RA.glob("stage3_olmo3_7b_main_*.jsonl")) == [f"stage3_olmo3_7b_main_{a}.jsonl" for a in sorted(T.ARMS_OF_PART["A"])]
    assert [p.name for p in (RA / "headroom_pilot").glob("*.jsonl")] == ["stage3_olmo3_7b_pilotL100_A0.jsonl"], "part A pilots over L only"
    cmd = [c for c in calls if c[0] == "popen"][0][1]
    assert cmd[cmd.index("--part") + 1] == "A" and cmd[cmd.index("--build-id") + 1] == ids["olmo3_7b_partA"][0]
    ns, calls, out, RB = run_nb("olmo3_7b_partB", Path(t) / "b", {OL: PLANT}, SET, with_secret=False)
    man = json.loads((RB / "run_manifest_stage3_olmo3_7b_partB_main.json").read_text())
    assert man["part"] == "B" and man["arms"] == list(T.ARMS_OF_PART["B"]) and man["L"] is None and man["R"] == 20 and man["pilot_selection_A"] is None
    assert sorted(p.name for p in (RB / "headroom_pilot").glob("*.jsonl")) == ["stage3_olmo3_7b_pilotR20_F0.jsonl", "stage3_olmo3_7b_pilotR20_Nout0.jsonl"], "part B pilots over R only"
    assert "a0_floor" not in man["sanity_gate"]["checks"] and man["build_id"] == ids["olmo3_7b_partB"][0] and man["common_id"] == ids["olmo3_7b_partA"][1]
with tempfile.TemporaryDirectory() as t:
    ns, calls, out, R = run_nb("qwen25_7b", t, {Q25: PLANT}, SET, with_secret=False)
    man = json.loads((R / "run_manifest_stage3_qwen25_7b_main.json").read_text())
    assert man["family"] == "qwen25" and M.CONFIG["llm_calls"][0]["model"] == Q25 and "OK: sanity gate passed; prompt lengths matched" in out
print("ok  Llama: missing token / token without access stop before any GPU work (token never printed); with access it runs; Olmo and Qwen2.5 run without a token")

# ---------------- sanity gate ----------------
def gate_fail(run, behaviour, *needles, **kw):
    with tempfile.TemporaryDirectory() as t:
        msg = expect_fail(lambda: run_nb(run, t, behaviour, SET, **kw), "SANITY GATE FAILED", *needles)
        model, part = B.RUNS[run]
        R = Path(t) / "working" / "results" / "stage3" / run
        man = json.loads(T.manifest_path(R, model, part).read_text())
        assert man["status"] == "SANITY_GATE_FAILED" and man["sanity_gate"]["passed"] is False and man["files"] == {} and man["pilot_files"], "gate result in the manifest, pilot saved"
        assert not list(R.glob("stage3_*_main_*.jsonl")), "no main-run generation"
        assert (R / "headroom_pilot" / "sanity_gate.json").exists() and list((R / "headroom_pilot").glob("*.jsonl"))
        assert json.loads((R / "headroom_pilot" / "sanity_gate.json").read_text()) == man["sanity_gate"]
        gens = [g for g in M.CONFIG["gen_calls"]]
        assert all(g["max_tokens"] == 1024 for g in gens) and len(gens) <= 3 * 50 + 3 * 100, "only pilot prompts were generated"
        try:
            A.load_batch(R)
        except SystemExit as e:
            assert "SANITY GATE FAILED" in str(e) and "REFUSED" in str(e)
        else:
            raise AssertionError("the analysis must refuse a sanity-gate-failed run")
        return msg, man


msg, man = gate_fail("qwen3_8b", {Q3: {"garbage": True}}, "parse-failure rate")
assert "A0 G1 accuracy is below 5%" in msg and sorted(man["sanity_gate"]["checks"]) == ["a0_floor", "parse_failure"] and len(man["pilot_files"]) >= 3
msg, man = gate_fail("qwen3_8b", {Q3: {"A": lambda n: 0, "C": lambda n: 100}}, "A0 G1 accuracy is below 5% at every L tried")     # parseable but always wrong at every L
assert "parse-failure rate" not in msg and man["sanity_gate"]["checks"]["a0_floor"]["acc_by_L"] == {"100": 0.0, "75": 0.0, "50": 0.0} and man["sanity_gate"]["checks"]["parse_failure"]["passed"]
msg, man = gate_fail("olmo3_7b_partA", {OL: {"garbage": True}}, "parse-failure rate")
msg, man = gate_fail("olmo3_7b_partB", {OL: {"garbage": True}}, "parse-failure rate")
assert "a0_floor" not in man["sanity_gate"]["checks"]
msg, man = gate_fail("llama31_8b", {LL: {"garbage": True}}, "parse-failure rate", token="hf_x", access=(LL,))
with tempfile.TemporaryDirectory() as t:                                   # one bad pilot arm is enough (a): only F0 produces garbage (prompts with the contagion switch), task A fine
    ns, calls, out, R = run_nb("qwen3_8b", Path(t) / "ok", {Q3: PLANT}, SET)
    man = json.loads((R / "run_manifest_stage3_qwen3_8b_main.json").read_text())
    g = man["sanity_gate"]
    assert man["status"] == "complete" and g["passed"] is True and g["checks"]["parse_failure"]["max_rate"] == 0.0 and g["checks"]["a0_floor"]["passed"]
    assert A.load_batch(R)[0]["sanity_gate"] == g and "sanity gate:" in out
    # a manifest whose gate result was altered is caught by the analysis (it recomputes the gate from the pilot files)
    Mf, recs = A.load_batch(R)
    Mf2 = dict(Mf, sanity_gate={**Mf["sanity_gate"], "passed": False})
    assert any("sanity-gate" in p for p in A.verify_pilot(R, Mf2))
print("ok  sanity gate: garbage output trips it (parse failures; A0 < 5% at every L; OLMo part A / part B; Llama), pilots saved, gate in the manifest, no main generation, analysis refuses; a normal mock passes and the analysis re-checks the gate")

# ---------------- OLMo as one part A + one part B ----------------
with tempfile.TemporaryDirectory() as t:
    mod = S.paper_module(PAPER)
    from ec.task import load_dictionary
    D = load_dictionary()
    runs = {}
    for k in ("olmo3_7b_partA", "olmo3_7b_partB", "qwen25_7b", "qwen3_8b"):
        ns, calls, out, R = run_nb(k, Path(t) / k, {T.MODELS[B.RUNS[k][0]][0]: {"A": lambda n: 100, "C": lambda n: 100}}, SET, with_secret=False)
        runs[k] = R
    Mm, recs, probs = A.load_runs([runs["olmo3_7b_partA"], runs["olmo3_7b_partB"]], mod=mod, registered_n=False)
    assert probs == [] and Mm["part"] == "A+B" and sorted(recs) == sorted(T.ARMS) and Mm["build_ids"] == {"A": ids["olmo3_7b_partA"][0], "B": ids["olmo3_7b_partB"][0]}
    assert Mm["L"] == 100 and Mm["R"] == 20 and Mm["common_id"] == ids["olmo3_7b_partA"][1]
    res = A.analyze_records(recs, Mm["family"], D)
    md = A.report(res, Mm, probs, [])
    assert "part A" in md and "part B" in md and "one part A + one part B" in md
    assert [A.load_runs([runs["olmo3_7b_partB"], runs["olmo3_7b_partA"]], mod=mod, registered_n=False)[0]["part"]] == ["A+B"], "directory order does not matter"

    def refused(dirs, *needles):
        try:
            A.load_runs(dirs, mod=mod, registered_n=False)
        except SystemExit as e:
            assert all(n in str(e) for n in needles), (needles, str(e))
            return
        raise AssertionError("expected a refusal " + str(needles))
    refused([runs["olmo3_7b_partA"]], "incomplete", "other part")
    refused([runs["olmo3_7b_partB"]], "incomplete")
    refused([runs["olmo3_7b_partA"], runs["olmo3_7b_partA"]], "exactly one part A and one part B")
    refused([runs["olmo3_7b_partA"], runs["qwen25_7b"]], "exactly one part A and one part B")
    refused([runs["olmo3_7b_partA"], runs["olmo3_7b_partB"], runs["qwen3_8b"]], "one run directory, or exactly two")
    refused([], "one run directory, or exactly two")
    # a part B of another COMMON_ID / another model's part
    import copy
    bdir = Path(t) / "b_foreign"
    shutil.copytree(runs["olmo3_7b_partB"], bdir)
    mp = T.manifest_path(bdir, "olmo3_7b", "B")
    from ec import gpu as G
    man = json.loads(mp.read_text()); man["common_id"] = "f" * 64
    G.write_json(mp, man)
    refused([runs["olmo3_7b_partA"], bdir], "common_id")
    man["common_id"] = ids["olmo3_7b_partA"][1]; man["build_id"] = ids["olmo3_7b_partA"][0]
    G.write_json(mp, man)
    refused([runs["olmo3_7b_partA"], bdir], "same BUILD_ID")
    # only OLMo may be split: relabel a qwen run as part A
    qdir = Path(t) / "q_as_A"
    shutil.copytree(runs["qwen25_7b"], qdir)
    qm = T.manifest_path(qdir, "qwen25_7b", "all")
    man = json.loads(qm.read_text()); man["part"] = "A"
    G.write_json(qm, man)
    refused([qdir, runs["olmo3_7b_partB"]], "REFUSED")
    # combine: OLMo as {A, B}, and the notebook ids of each part are checked
    cur = {"h": "1"}
    pay = lambda k, Mf, res, **kw: {"model_key": B.RUNS[k][0], "family": Mf["family"], "build_id": Mf["build_id"], "common_id": Mf["common_id"], "L": Mf["L"], "R": Mf["R"],       # noqa: E731
                                    "headroom_marginal_L": Mf["headroom_marginal_L"], "headroom_marginal_R": Mf["headroom_marginal_R"], "frozen_hashes": cur,
                                    "frozen_problems": [], "integrity_problems": [], "result": json.loads(json.dumps(res, default=float)), **kw}
    Mq, rq, _ = A.load_runs([runs["qwen3_8b"]], mod=mod, registered_n=False)
    P = [pay("qwen3_8b", Mq, A.analyze_records(rq, Mq["family"], D), build_ids=None),
         pay("olmo3_7b_partA", Mm, res, build_ids=Mm["build_ids"])]
    K.check_inputs(P, ROOT / "notebooks", current=cur)
    for bad, needle in ((dict(P[1], build_ids={"A": "0" * 64, "B": Mm["build_ids"]["B"]}), "part A"), (dict(P[1], build_ids={"B": Mm["build_ids"]["B"]}), "not exactly one part A and one part B"),
                        (dict(P[1], build_ids={"A": Mm["build_ids"]["A"], "B": Mm["build_ids"]["A"]}), "not exactly one part A and one part B"),
                        (dict(P[0], build_ids=Mm["build_ids"]), "not exactly one part A and one part B")):
        try:
            K.check_inputs([P[0], bad] if bad is not P[0] and bad["model_key"] != "qwen3_8b" else [bad], ROOT / "notebooks", current=cur)
        except K.CombineRefused as e:
            assert needle in str(e), (needle, str(e))
        else:
            raise AssertionError("must refuse " + needle)
    # a single-run OLMo result is accepted (its BUILD_ID is recomputed: the single notebook no longer exists)
    single = dict(P[1], build_id=B.build_id("olmo3_7b", "all"), build_ids=None, common_id=B.COMMON_ID)
    K.check_inputs([dict(P[0], common_id=B.COMMON_ID, build_id=B.build_id("qwen3_8b", "all")), single], ROOT / "notebooks", current=cur)
    try:
        K.check_inputs([dict(single, build_id="1" * 64)], ROOT / "notebooks", current=cur)
    except K.CombineRefused as e:
        assert "differ from the notebook" in str(e)
    else:
        raise AssertionError("a single OLMo run with a foreign BUILD_ID must be refused")
print("ok  OLMo: part A + part B merge (any order, same COMMON_ID, own BUILD_IDs); a lone part, two of a kind, other models, three dirs, foreign COMMON_ID / same BUILD_ID refused; combine checks both part ids; a single OLMo run is accepted")

# ---------------- combine across the mock runs (OLMo as part A + part B) ----------------
with tempfile.TemporaryDirectory() as t:
    outs = {}
    for k in RUNKEYS:
        model_k = B.RUNS[k][0]
        repo = T.MODELS[model_k][0]
        beh = {"A": lambda n: 100, "C": lambda n: 100}
        ns, calls, out, R = run_nb(k, Path(t) / k, {repo: beh}, SET, token="hf_x", access=(repo,))
        outs.setdefault(model_k, []).append(R)
    mod = S.paper_module(PAPER)
    from ec.task import load_dictionary
    D = load_dictionary()
    payloads = []
    cur = {"h": "1"}                                                          # stands in for the freeze hashes (the prereg is written by the freeze tool)
    for k, dirs in outs.items():
        Mf, recs, probs = A.load_runs(dirs, mod=mod, registered_n=False)
        assert probs == []
        res = A.analyze_records(recs, Mf["family"], D)
        payloads.append({"model_key": k, "family": Mf["family"], "build_id": Mf["build_id"], "build_ids": Mf.get("build_ids"), "common_id": Mf["common_id"], "L": Mf["L"], "R": Mf["R"],
                         "headroom_marginal_L": Mf["headroom_marginal_L"], "headroom_marginal_R": Mf["headroom_marginal_R"], "frozen_hashes": cur,
                         "frozen_problems": [], "integrity_problems": [], "result": json.loads(json.dumps(res, default=float))})
    K.check_inputs(payloads, ROOT / "notebooks", current=cur)                 # BUILD_ID / COMMON_ID of every run (both OLMo parts) == its notebook's
    assert len({p["common_id"] for p in payloads}) == 1 and len(payloads) == 4 and [p["build_ids"] is not None for p in payloads if p["model_key"] == "olmo3_7b"] == [True]
    cl, qs, nq = K.classify(payloads)
    assert set(cl) == set(A.CLAIMS) and nq == ["llama31_8b", "olmo3_7b"]
    bad = [dict(payloads[0], build_id="0" * 64)] + payloads[1:]
    try:
        K.check_inputs(bad, ROOT / "notebooks", current=cur)
    except K.CombineRefused as e:
        assert "differ from the notebook" in str(e)
    else:
        raise AssertionError("a BUILD_ID that is not the notebook's must be refused")
print("ok  mock runs of all five notebooks -> verify / regrade / analyse (OLMo merged from its two parts) -> combine accepts matching ids, refuses a foreign BUILD_ID")
print("all stage 3 notebook tests passed")
