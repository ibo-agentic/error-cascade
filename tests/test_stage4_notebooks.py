"""Executes EVERY code cell of each generated Stage 4 notebook (notebooks/stage4_<model>.ipynb) in ONE fresh namespace (tests/nb_exec.py) with a MOCK model stack: a fake vllm whose
'model' really reads the rendered prompt (the last position, the last moves) and answers with a planted accuracy per (task kind, K, number of turns), a fake transformers whose chat template
depends on the model family, the fake Hugging Face Hub / Kaggle secrets of tests/mock_stack.py. The run cell's subprocess (`python -m ec.stage4 run ...`) is emulated in-process from the
notebook's own embedded copy of the project files. Then the frozen analysis functions are run on the notebook's output and the combiner on the results.
Needs their code at the pinned commit (runs/paper_code_d95e009).  Run: python tests/test_stage4_notebooks.py"""
import ast, builtins, contextlib, io, json, re, shutil, sys, tempfile, traceback, types
import numpy  # noqa: F401
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests")); sys.path.insert(0, str(ROOT / "notebooks")); sys.path.insert(0, str(ROOT / "analysis"))
import nb_exec as X  # noqa: E402
import mock_stack as M  # noqa: E402
from ec import sinha as S, stage4 as T  # noqa: E402
import analyze_stage4 as A  # noqa: E402  (imported before any module juggling)
import combine_stage4 as K4  # noqa: E402
import build_stage4_notebook as B  # noqa: E402

PAPER = S.fetch_paper(ROOT / "runs" / "paper_code_d95e009")
MODELS = list(T.MODELS)
NB = dict(B.NOTEBOOKS)
BIGLEN = "60000"            # the mock tokenizer is byte-level (about 4x a real tokenizer); one test uses the real 8192
SET = {"N_SAMPLES": "20", "MAX_MODEL_LEN": BIGLEN}


class FakeTok:
    eos_token_id, pad_token_id = 0, 0

    def __init__(self, family):
        self.family = family

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False, **kw):
        msgs = [dict(m) for m in msgs]
        if self.family == "granite":                    # the Granite-3.3 shape: system text in the system role, no default text, no think instruction (the gate checks this)
            return "".join(f"<|start_of_role|>{m['role']}<|end_of_role|>{m['content']}<|end_of_text|>\n" for m in msgs) + "<|start_of_role|>assistant<|end_of_role|>"
        if self.family == "llama":
            msgs[0]["content"] = f"Cutting Knowledge Date: December 2023\nToday Date: {kw.get('date_string', 'TODAY')}\n\n" + msgs[0]["content"].strip()
        s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs) + "<|im_start|>assistant\n"
        return s + ("<think>\n\n</think>\n\n" if kw.get("enable_thinking") is False else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(text.encode("utf-8"))}


def stage4_modules(behaviour):
    """behaviour[repo] = {'W': f(K, n_turn) -> % correct, 'F': f(K, n_turn) -> % correct, 'think': bool, 'garbage': bool}; default 100%."""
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
                txt = re.sub(r"<\|start_of_role\|>(\w+)<\|end_of_role\|>", r"<|im_start|>\1\n", txt).replace("<|end_of_text|>\n", "<|im_end|>\n")      # Granite's markers -> the ChatML the mock parses
                sysm = re.search(r"<\|im_start\|>system\n(.*?)<\|im_end\|>\n<\|im_start\|>user\n", txt, re.S).group(1)
                turns = re.findall(r"<\|im_start\|>(user|assistant)\n(.*?)<\|im_end\|>\n", txt[txt.index("<|im_start|>user"):], re.S)
                last_user = turns[-1][1]
                asst = [c for r, c in turns if r == "assistant"]
                px, py = (int(v) for v in re.findall(r"-?\d+", asst[-1]))
                dx = {"north": (0, 1), "east": (1, 0), "south": (0, -1), "west": (-1, 0)}
                x, y = px, py
                moves = re.findall(r"(\d+) (north|east|south|west)", last_user)
                for n, d in moves:
                    x, y = x + dx[d][0] * int(n), y + dx[d][1] * int(n)
                kind = "F" if "spelled backwards" in sysm else "W"
                acc = b.get(kind, lambda K, n: 100)(len(moves), len(asst) + 1)
                text = f"<answer>{x}, {y}</answer>" if sp.seed % 100 < acc else f"<answer>{x + 1}, {y}</answer>"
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
    m = {**M.hub_module(), **stage4_modules(behaviour)}
    if with_secret:
        m.update(M.kaggle_secrets_module())
    return m


def popen_emulator(calls):
    def popen(cmd, *a, cwd=None, env=None, **k):
        calls.append(("popen", list(map(str, cmd)), cwd))
        assert list(cmd[1:4]) == ["-m", "ec.stage4", "run"], cmd
        buf, rc = io.StringIO(), 0
        for m in [m for m in sys.modules if m == "ec" or m.startswith("ec.")]:
            del sys.modules[m]
        sys.path.insert(0, str(cwd))
        with contextlib.redirect_stdout(buf):
            try:
                import ec.stage4 as T4
                assert Path(T4.__file__).resolve().parents[1] == Path(cwd).resolve(), T4.__file__          # the embedded copy, not the repo's
                rc = T4.main(list(map(str, cmd[3:])))
            except SystemExit as e:
                rc = e.code if isinstance(e.code, int) else 1
                print(e)
            except Exception:                                                                    # noqa: BLE001
                traceback.print_exc(file=buf); rc = 1
        return types.SimpleNamespace(stdout=iter(buf.getvalue().splitlines(True)), wait=lambda: rc)
    return popen


def run_nb(model, t, behaviour=None, settings=None, with_secret=True, token=None, access=(), **kw):
    M.reset(token=token, token_access=set(access))
    tmp = Path(t)
    if not (tmp / "tmp_ec" / "paper_code").exists():
        shutil.copytree(PAPER, tmp / "tmp_ec" / "paper_code")
    repo_ec = {m: sys.modules.pop(m) for m in list(sys.modules) if m == "ec" or m.startswith("ec.")}
    try:
        ns, calls, out = X.execute(NB[model], t, settings=settings, fake_modules=all_modules(behaviour or {}, with_secret), popen_factory=popen_emulator, run_passthrough=("git",), **kw)
    finally:
        sys.modules.update(repo_ec)
    return ns, calls, out, tmp / "working" / "results" / "stage4" / model


def expect_fail(fn, *needles):
    try:
        fn()
    except RuntimeError as e:
        assert all(n in str(e) for n in needles), (needles, str(e)[-1800:])
        return str(e)
    raise AssertionError(f"expected a failure containing {needles}")


# ---------------- structure ----------------
ids = {}
for k in MODELS:
    nb = json.loads(NB[k].read_text(encoding="utf-8"))
    SRC = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert nb["cells"][0]["cell_type"] == "code" and SRC[0].lstrip().startswith("BUILD_ID = "), "BUILD_ID is in the FIRST cell"
    g = lambda name: re.search(rf"^{name} = '([^']*)'", SRC[0], re.M).group(1)          # noqa: E731
    ids[k] = (g("BUILD_ID"), g("COMMON_ID"))
    assert g("MODEL_KEY") == k and g("MODEL_NAME") == T.MODELS[k][0] and g("REVISION") == T.MODELS[k][1], "the model is fixed in the first cell"
    assert (g("BUILD_ID"), g("COMMON_ID")) == (B.build_id(k), B.COMMON_ID) and nb == B.NBS[k], f"{k}: notebook is not what the builder makes: rebuild it"
    for name, text in B.TEXT.items():
        assert (ROOT / name).read_bytes().decode("utf-8") == text, name
    assert "MAX_MODEL_LEN = 8192" in SRC[0] and "TP = 2" in SRC[0] and "N_SAMPLES = None" in SRC[0] and "auth_check" in SRC[0] and ("GATED_KEYS = " + repr(list(T.GATED)) in SRC[0])
    joined = "\n".join(SRC)
    assert "REPLACE MODEL" in joined and "SANITY GATE FAILED" in joined and "RUN_RC == 5" in joined and "RUN_RC == 4" in joined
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
assert sorted(ids) == ["granite33_8b", "llama31_8b", "olmo3_7b", "qwen25_7b", "qwen3_8b"]
old = list((ROOT / "kaggle").glob("*.ipynb")) + [p for p in (ROOT / "notebooks").glob("*.ipynb") if not p.name.startswith("stage4_")]
for f in old:
    txt = f.read_text(encoding="utf-8")
    assert not any(b in txt or c in txt for b, c in ids.values()), f"ids must be new ({f.name})"
print("ok  five notebooks: first cell has BUILD_ID / COMMON_ID / model (fixed); notebook = builder output; embedded files = repo files; replace / gate messages present; no undefined names; new ids")

# ---------------- full run, small n, mock model: Qwen3 ----------------
Q3 = T.MODELS["qwen3_8b"][0]
PLANT = {"W": lambda K, n: 60, "F": lambda K, n: 60}
with tempfile.TemporaryDirectory() as t:
    ns, calls, out, R = run_nb("qwen3_8b", t, {Q3: PLANT}, SET)
    assert "stage 4 seeds ok" in out and "OK: sanity gate passed; prompt lengths matched; 0 think tags" in out
    assert "headroom pilot (K, L) = (2, 100)" in out and "chosen (K, L) = (2, 100)" in out and "headroom pilot R = 40 (K = 2)" in out and "chosen R = 40" in out
    cmd = [c for c in calls if c[0] == "popen"][0][1]
    assert cmd[cmd.index("--model") + 1] == "qwen3_8b" and cmd[cmd.index("--build-id") + 1] == ids["qwen3_8b"][0] and cmd[cmd.index("--common-id") + 1] == ids["qwen3_8b"][1]
    assert cmd[cmd.index("--n") + 1] == "20" and cmd[cmd.index("--max-model-len") + 1] == BIGLEN and cmd[cmd.index("--tp") + 1] == "2"
    assert ns["T"].__file__.startswith(str(Path(t))), "cells ran the embedded copy"
    assert sorted(p.name for p in R.glob("stage4_qwen3_8b_main_*.jsonl")) == [f"stage4_qwen3_8b_main_{a}.jsonl" for a in sorted(T.ARMS)]
    assert sorted(p.name for p in (R / "headroom_pilot").glob("*.jsonl")) == ["stage4_qwen3_8b_pilotR40_FM0.jsonl", "stage4_qwen3_8b_pilotWK2_L100_W0.jsonl"]
    assert all((R / "headroom_pilot" / f).exists() for f in ("pilot_selection_W.json", "pilot_selection_F.json", "sanity_gate.json"))
    for a in T.ARMS:
        assert f"prompt tokens {a}: mean" in out and f"[main] {a}: n = " in out
    assert "prompt length check: W0" in out and "prompt length check: FM0" in out and "context check W (K, L) = (2, 100)" in out and "context check W (K, L) = (3, 100)" in out
    L = M.CONFIG["llm_calls"]
    assert len(L) == 1 and L[0]["disable_custom_all_reduce"] is True and L[0]["enforce_eager"] is True and L[0]["dtype"] == "half" and L[0]["model"] == Q3
    assert L[0]["revision"] == T.MODELS["qwen3_8b"][1] and L[0]["max_model_len"] == int(BIGLEN) and L[0]["tensor_parallel_size"] == 2
    assert {(g["temperature"], g["top_p"]) for g in M.CONFIG["gen_calls"] if g["max_tokens"] == 1024} == {(0.0, 1.0)}
    man = json.loads(T.manifest_path(R, "qwen3_8b").read_text())
    assert man["status"] == "complete" and man["build_id"] == ids["qwen3_8b"][0] and man["common_id"] == ids["qwen3_8b"][1] and (man["K"], man["L"], man["R"]) == (2, 100, 40)
    assert man["n"]["W0"] == 20 and man["n"]["FU1"] == 20 and man["sanity_gate"]["passed"] is True and set(man["files"]) == {f"stage4_qwen3_8b_main_{a}.jsonl" for a in T.ARMS}
    # ---- the frozen analysis on this output (end to end) ----
    mod = S.paper_module(PAPER)
    Mf, recs = A.load_batch(R)
    problems = A.verify_and_regrade(Mf, recs, mod, registered_n=False, out=R)
    assert problems == [], problems[:5]
    assert any("registered n" in p for p in A.verify_and_regrade(Mf, recs, mod, registered_n=True, out=R)), "n = 20 is not the registered n"
    res = A.analyze_records(recs, Mf["family"])
    assert res["protocol_failures"] == 0 and res["n"]["FM0"] == 20 and set(res["claims"]) == set(A.CLAIMS)
    md = A.report(res, Mf, problems, [])
    assert "T0" in md and "T3" in md and "marker interaction" in md and "W1 copy fingerprint" in md
    f = R / "stage4_qwen3_8b_main_W0.jsonl"
    f.write_text(f.read_text() + " ")
    try:
        A.load_batch(R)
    except SystemExit as e:
        assert "checksum" in str(e) or "missing" in str(e)
    else:
        raise AssertionError("a modified arm file must be refused")
    f.write_text(f.read_text().rstrip(" "))
    from ec import gpu as G
    rows = [json.loads(l) for l in f.read_text().splitlines()]
    rows[0]["g1"] = not rows[0]["g1"]
    G.write_jsonl(f, rows)
    mp = T.manifest_path(R, "qwen3_8b")
    man2 = json.loads(mp.read_text()); man2["files"][f.name] = G.sha256(f)
    G.write_json(mp, man2)
    Mf2, recs2 = A.load_batch(R)
    assert any("W0 sample 0" in p and "re-grading" in p for p in A.verify_and_regrade(Mf2, recs2, mod, registered_n=False))
print("ok  qwen3 greedy n = 20 (mock model): pilot (2, 100) / R = 40, files + checksums + manifest ids, vLLM settings, precheck, analysis loads / verifies / regrades; tampering caught")

# ---------------- pilot choices, replacement, sanity gate, context ----------------
with tempfile.TemporaryDirectory() as t:
    beh = {"W": lambda K, n: {(2, 101): 5, (2, 51): 5, (1, 101): 5, (3, 51): 60, (1, 51): 60}[(K, n)], "F": lambda K, n: {121: 5, 101: 60, 91: 60}[n]}       # (3, 50) is the first qualifying setting; R 40 out -> 20
    ns, calls, out, R = run_nb("qwen3_8b", t, {Q3: beh}, SET)
    man = json.loads(T.manifest_path(R, "qwen3_8b").read_text())
    assert (man["K"], man["L"], man["R"]) == (3, 50, 20) and man["pilot_selection_F"]["K"] == 3, "the contagion pilot runs at the chosen K"
    assert sorted(p.name for p in (R / "headroom_pilot").glob("*.jsonl")) == sorted(
        ["stage4_qwen3_8b_pilotWK2_L100_W0.jsonl", "stage4_qwen3_8b_pilotWK2_L50_W0.jsonl", "stage4_qwen3_8b_pilotWK1_L100_W0.jsonl", "stage4_qwen3_8b_pilotWK3_L50_W0.jsonl",
         "stage4_qwen3_8b_pilotR40_FM0.jsonl", "stage4_qwen3_8b_pilotR20_FM0.jsonl"])
    Mf, recs = A.load_batch(R)
    assert A.verify_and_regrade(Mf, recs, S.paper_module(PAPER), registered_n=False, out=R) == []
    assert all(len(r["source_words"]) == 80 for r in recs["FM0"])
with tempfile.TemporaryDirectory() as t:                                                       # last setting (1, 50) and last R = 10
    beh = {"W": lambda K, n: 60 if (K, n) == (1, 51) else 5, "F": lambda K, n: 60 if n == 91 else 5}
    ns, calls, out, R = run_nb("qwen3_8b", t, {Q3: beh}, SET)
    man = json.loads(T.manifest_path(R, "qwen3_8b").read_text())
    assert (man["K"], man["L"], man["R"]) == (1, 50, 10) and len(list((R / "headroom_pilot").glob("*_W0.jsonl"))) == 5
with tempfile.TemporaryDirectory() as t:                                                       # the ceiling fallbacks (A5): only (3, 100) and only R = 80 qualify
    beh = {"W": lambda K, n: 60 if (K, n) == (3, 101) else 100, "F": lambda K, n: 60 if n == 161 else 100}
    ns, calls, out, R = run_nb("qwen3_8b", t, {Q3: beh}, SET)
    man = json.loads(T.manifest_path(R, "qwen3_8b").read_text())
    assert (man["K"], man["L"], man["R"]) == (3, 100, 80) and man["status"] == "complete" and man["pilot_selection_F"]["K"] == 3
    assert len(list((R / "headroom_pilot").glob("*_W0.jsonl"))) == 6 and len(list((R / "headroom_pilot").glob("*_FM0.jsonl"))) == 4
    Mf, recs = A.load_batch(R)
    assert A.verify_and_regrade(Mf, recs, S.paper_module(PAPER), registered_n=False, out=R) == []
print("ok  pilot choices through the notebook: (K, L) in the amended order incl. the ceiling fallback (3, 100); R 40 -> 20 -> 10 -> 80 at the chosen K")


def replace_case(run, behaviour, *needles):
    with tempfile.TemporaryDirectory() as t:
        msg = expect_fail(lambda: run_nb(run, t, behaviour, SET), "REPLACE MODEL", *needles)
        R = Path(t) / "working" / "results" / "stage4" / run
        man = json.loads(T.manifest_path(R, run).read_text())
        assert man["status"] == "REPLACE_MODEL" and man["files"] == {} and man["pilot_files"] and not list(R.glob("stage4_*_main_*.jsonl")), "no main run, pilot saved"
        assert "SANITY" not in msg
        try:
            A.load_batch(R)
        except SystemExit as e:
            assert "REPLACED" in str(e)
        else:
            raise AssertionError("the analysis must refuse a main analysis of a replaced model")
        return man, R


man, R0 = replace_case("qwen3_8b", {Q3: {"W": lambda K, n: 100, "F": lambda K, n: 100}}, "no (K, L) setting gave W0 accuracy within 30-85%")       # 100% everywhere: nothing qualifies (no marginal setting)
assert man["pilot_selection_W"]["replace"] is True and man["pilot_selection_W"]["value"] is None and man["pilot_selection_F"] is None and man["K"] is None and len(man["pilot_files"]) == 6, "all six W settings tried, the F pilot skipped"
man, R1 = replace_case("qwen3_8b", {Q3: {"W": lambda K, n: 60, "F": lambda K, n: 100}}, "no R gave FM0 accuracy within 30-85%")                      # W qualifies, no R does
assert man["pilot_selection_F"]["replace"] is True and man["R"] is None and (man["K"], man["L"]) == (2, 100) and len(man["pilot_files"]) == 5, "one W setting + all four R values"
print("ok  REPLACE MODEL: no marginal setting (W pilot none / F pilot none), pilot saved, manifest status, no main run, analysis refuses a main analysis")


def gate_case(run, behaviour, *needles):
    with tempfile.TemporaryDirectory() as t:
        msg = expect_fail(lambda: run_nb(run, t, behaviour, SET), "SANITY GATE FAILED", *needles)
        R = Path(t) / "working" / "results" / "stage4" / run
        man = json.loads(T.manifest_path(R, run).read_text())
        assert man["status"] == "SANITY_GATE_FAILED" and man["sanity_gate"]["passed"] is False and man["files"] == {} and man["pilot_files"] and not list(R.glob("stage4_*_main_*.jsonl"))
        assert json.loads((R / "headroom_pilot" / "sanity_gate.json").read_text()) == man["sanity_gate"] and msg.count("SANITY GATE FAILED") >= 1
        assert len(M.CONFIG["gen_calls"]) <= 10 * 20, "only pilot prompts were generated"
        try:
            A.load_batch(R)
        except SystemExit as e:
            assert "SANITY GATE FAILED" in str(e)
        else:
            raise AssertionError("the analysis must refuse a gate-failed run")


gate_case("qwen3_8b", {Q3: {"garbage": True}}, "parse-failure rate")
LL, OL, Q25 = T.MODELS["llama31_8b"][0], T.MODELS["olmo3_7b"][0], T.MODELS["qwen25_7b"][0]
with tempfile.TemporaryDirectory() as t:                                                    # normal run passes and the analysis re-checks the gate
    ns, calls, out, R = run_nb("qwen25_7b", t, {Q25: PLANT}, SET)
    Mf, recs = A.load_batch(R)
    assert Mf["sanity_gate"]["passed"] and "sanity gate:" in out
    assert any("sanity-gate" in p for p in A.verify_pilot(R, dict(Mf, sanity_gate={**Mf["sanity_gate"], "passed": False})))
with tempfile.TemporaryDirectory() as t:
    msg = expect_fail(lambda: run_nb("qwen3_8b", t, {Q3: PLANT}, {"N_SAMPLES": "20", "MAX_MODEL_LEN": "4000"}), "REPLACE MODEL", "context window")
    R = Path(t) / "working" / "results" / "stage4" / "qwen3_8b"
    assert not list(R.glob("stage4_*.jsonl")) and not M.CONFIG["llm_calls"], "nothing is generated and the model is never started when every setting overflows (A12: counted as not qualifying -> REPLACE MODEL)"
    man = json.loads(T.manifest_path(R, "qwen3_8b").read_text())
    assert man["status"] == "REPLACE_MODEL" and len(man["pilot_selection_W"]["skipped"]) == 6 and man["pilot_selection_W"]["accuracy"] == {}
print("ok  sanity gate (garbage output; gate in the manifest; analysis refuses; normal run passes and is re-checked); a limit below every setting (the byte-level mock tokenizer is about 4x a real one) skips every setting -> REPLACE MODEL before the model starts (A12)")

# ---------------- Llama token check, Olmo ----------------
with tempfile.TemporaryDirectory() as t:
    expect_fail(lambda: run_nb("llama31_8b", t, {LL: PLANT}, SET, with_secret=False), "STOP", "gated", "HF_TOKEN", "no GPU time was used")
with tempfile.TemporaryDirectory() as t:
    m2 = expect_fail(lambda: run_nb("llama31_8b", t, {LL: PLANT}, SET, token="hf_x", access=()), "STOP", "NO access")
    assert not M.CONFIG["llm_calls"] and "hf_x" not in m2
with tempfile.TemporaryDirectory() as t:
    ns, calls, out, R = run_nb("llama31_8b", t, {LL: PLANT}, SET, token="hf_x", access=(LL,))
    man = json.loads(T.manifest_path(R, "llama31_8b").read_text())
    assert man["family"] == "llama" and man["status"] == "complete" and "Hugging Face access to meta-llama/Llama-3.1-8B-Instruct ok" in out and "0 think tags" not in out
with tempfile.TemporaryDirectory() as t:
    ns, calls, out, R = run_nb("olmo3_7b", t, {OL: PLANT}, SET, with_secret=False)
    man = json.loads(T.manifest_path(R, "olmo3_7b").read_text())
    assert man["family"] == "olmo" and "Hugging Face access" not in out and M.CONFIG["llm_calls"][0]["model"] == OL
with tempfile.TemporaryDirectory() as t:                                                    # the second replacement model: Granite, no token, thinking off, its render gate runs on the mock Granite template
    GR = T.MODELS["granite33_8b"][0]
    ns, calls, out, R = run_nb("granite33_8b", t, {GR: PLANT}, SET, with_secret=False)
    man = json.loads(T.manifest_path(R, "granite33_8b").read_text())
    assert man["family"] == "granite" and man["status"] == "complete" and man["revision"] == T.MODELS["granite33_8b"][1] and M.CONFIG["llm_calls"][0]["model"] == GR
    assert "Hugging Face access" not in out and not [c for c in M.CONFIG["hub_calls"] if c[0] == "auth_check"]
    g = [v for k, v in man["gates"].items() if k.startswith("render_main_")]
    assert g and all(x["pass"] and x["granite_system_in_system_role"] and x["granite_no_default_system_text"] and x["granite_no_think_instruction"] and x["granite_no_date_but_the_pinned_one"] for x in g)
    Mf, recs = A.load_batch(R)
    assert A.verify_and_regrade(Mf, recs, S.paper_module(PAPER), registered_n=False, out=R) == []
print("ok  Llama: missing token / no access stop before any GPU work (token never printed), with access it runs; the replacement models Olmo and Granite run without a token (Granite's extra render checks pass)")

# ---------------- combine: completed models + a replaced one ----------------
with tempfile.TemporaryDirectory() as t:
    mod = S.paper_module(PAPER)
    cur = {"h": "1"}
    pays = []
    for k in ("qwen3_8b", "llama31_8b"):
        repo = T.MODELS[k][0]
        ns, calls, out, R = run_nb(k, Path(t) / k, {repo: PLANT}, SET, token="hf_x", access=(repo,))
        Mf, recs = A.load_batch(R)
        assert A.verify_and_regrade(Mf, recs, mod, registered_n=False, out=R) == []
        res = A.analyze_records(recs, Mf["family"])
        pays.append({"model_key": k, "family": Mf["family"], "status": "complete", "build_id": Mf["build_id"], "common_id": Mf["common_id"], "K": Mf["K"], "L": Mf["L"], "R": Mf["R"],
                     "frozen_hashes": cur, "frozen_problems": [], "integrity_problems": [], "result": json.loads(json.dumps(res, default=float))})
    pays.append({"model_key": "qwen25_7b", "family": "qwen25", "status": "REPLACE_MODEL", "build_id": ids["qwen25_7b"][0], "common_id": ids["qwen25_7b"][1], "frozen_hashes": cur,
                 "frozen_problems": [], "integrity_problems": [], "pilot_selection_W": {"accuracy": {"K2_L100": 1.0}}, "pilot_selection_F": None})
    K4.check_inputs(pays, ROOT / "notebooks", current=cur)
    cl, info = K4.classify(pays)
    assert info["replaced"] == ["qwen25_7b"] and info["completed"] == ["qwen3_8b", "llama31_8b"] and info["requirement_met"] and set(cl) == set(A.CLAIMS)
    assert "REPLACED MODELS" in K4.render(pays, cl, info)
    olmo = dict(pays[0], model_key="olmo3_7b", family="olmo", build_id=ids["olmo3_7b"][0])
    K4.check_inputs(pays + [olmo], ROOT / "notebooks", current=cur)                      # one main model was replaced: the replacement model is allowed
    try:
        K4.check_inputs(pays[:2] + [olmo], ROOT / "notebooks", current=cur)               # no main model was replaced: the replacement model is refused
    except K4.CombineRefused as e:
        assert "replacement model" in str(e)
    else:
        raise AssertionError("a replacement model without a replaced main model must be refused")
    bad = [dict(pays[0], build_id="0" * 64)] + pays[1:]
    try:
        K4.check_inputs(bad, ROOT / "notebooks", current=cur)
    except K4.CombineRefused as e:
        assert "differ from the notebook" in str(e)
    else:
        raise AssertionError("a BUILD_ID that is not the notebook's must be refused")
print("ok  mock runs -> verify / regrade / analyse -> combine accepts matching ids, counts a replaced model, refuses a foreign BUILD_ID")
print("all stage 4 notebook tests passed")
