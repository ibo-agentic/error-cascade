"""Executes EVERY code cell of the generated Stage 5 notebook (notebooks/stage5_qwen25_14b_awq.ipynb) in ONE fresh namespace (tests/nb_exec.py) with a MOCK model stack: a fake vllm whose 'model' really
reads the rendered prompt (last position + last moves) and answers with a planted accuracy per (task kind, K, number of turns), a fake transformers with a ChatML template, the fake Hugging Face Hub of
tests/mock_stack.py. The run cell's subprocess (`python -m ec.stage5 run ...`) is emulated in-process from the notebook's own embedded copy of the project files; the emulator also prints vLLM-like log
lines (Marlin kernel, KV cache size) so the quantization-check cell can be tested. Then the analysis is run on the notebook's output. Needs their code at the pinned commit (runs/paper_code_d95e009).
Run: python tests/test_stage5_notebook.py"""
import ast, builtins, contextlib, io, json, re, shutil, sys, tempfile, traceback, types
import numpy  # noqa: F401
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests")); sys.path.insert(0, str(ROOT / "notebooks")); sys.path.insert(0, str(ROOT / "analysis"))
import nb_exec as X  # noqa: E402
import mock_stack as M  # noqa: E402
from ec import sinha as S, stage5 as T  # noqa: E402
import analyze_stage5 as A  # noqa: E402  (imported before any module juggling)
import build_stage5_notebook as B  # noqa: E402

PAPER = S.fetch_paper(ROOT / "runs" / "paper_code_d95e009")
NB = B.NOTEBOOK
REPO = T.MODELS[T.MODEL_KEY][0]
BIGLEN = "60000"            # the mock tokenizer is byte-level (about 4x a real tokenizer); one test uses the real 8192
SET = {"N_SAMPLES": "20", "MAX_MODEL_LEN": BIGLEN}
VLLM_LINES = ["INFO 12-06 10:00:01 [auto_awq.py:473] Using MarlinLinearKernel for AutoAWQMarlinLinearMethod", "INFO 12-06 10:00:40 [kv_cache_utils.py:1] GPU KV cache size: 68,000 tokens",
              "INFO 12-06 10:00:40 [kv_cache_utils.py:2] Maximum concurrency for 8,192 tokens per request: 8.30x"]
ENGINE_LINES = {"lines": VLLM_LINES}


class FakeTok:
    eos_token_id, pad_token_id = 0, 0

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False, **kw):
        return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs) + "<|im_start|>assistant\n"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(text.encode("utf-8"))}


def stage5_modules(behaviour):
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
                turns = re.findall(r"<\|im_start\|>(user|assistant)\n(.*?)<\|im_end\|>\n", txt[txt.index("<|im_start|>user"):], re.S)
                asst = [c for r, c in turns if r == "assistant"]
                x, y = (int(v) for v in re.findall(r"-?\d+", asst[-1]))
                moves = re.findall(r"(\d+) (north|east|south|west)", turns[-1][1])
                dx = {"north": (0, 1), "east": (1, 0), "south": (0, -1), "west": (-1, 0)}
                for n, d in moves:
                    x, y = x + dx[d][0] * int(n), y + dx[d][1] * int(n)
                acc = b.get("F" if "spelled backwards" in sysm else "W", lambda K, n: 100)(len(moves), len(asst) + 1)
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
            assert repo == REPO and revision == T.MODELS[T.MODEL_KEY][1], "the tokenizer is loaded at the pinned revision"
            return FakeTok()
    tr.AutoTokenizer = AutoTokenizer
    return {"vllm": v, "vllm.inputs": inp, "transformers": tr}


def popen_emulator(calls):
    def popen(cmd, *a, cwd=None, env=None, **k):
        calls.append(("popen", list(map(str, cmd)), cwd))
        assert list(cmd[1:4]) == ["-m", "ec.stage5", "run"], cmd
        buf, rc = io.StringIO(), 0
        for line in ENGINE_LINES["lines"]:
            buf.write(line + "\n")
        for m in [m for m in sys.modules if m == "ec" or m.startswith("ec.")]:
            del sys.modules[m]
        sys.path.insert(0, str(cwd))
        with contextlib.redirect_stdout(buf):
            try:
                import ec.stage5 as T5
                assert Path(T5.__file__).resolve().parents[1] == Path(cwd).resolve(), T5.__file__          # the embedded copy, not the repo's
                rc = T5.main(list(map(str, cmd[3:])))
            except SystemExit as e:
                rc = e.code if isinstance(e.code, int) else 1
                print(e)
            except Exception:                                                                    # noqa: BLE001
                traceback.print_exc(file=buf); rc = 1
        return types.SimpleNamespace(stdout=iter(buf.getvalue().splitlines(True)), wait=lambda: rc)
    return popen


def run_nb(t, behaviour=None, settings=None, **kw):
    M.reset()
    tmp = Path(t)
    if not (tmp / "tmp_ec" / "paper_code").exists():
        shutil.copytree(PAPER, tmp / "tmp_ec" / "paper_code")
    repo_ec = {m: sys.modules.pop(m) for m in list(sys.modules) if m == "ec" or m.startswith("ec.")}
    try:
        ns, calls, out = X.execute(NB, t, settings=settings, fake_modules={**M.hub_module(), **stage5_modules(behaviour or {})}, popen_factory=popen_emulator, run_passthrough=("git",), **kw)
    finally:
        sys.modules.update(repo_ec)
    return ns, calls, out, tmp / "working" / "results" / "stage5" / T.MODEL_KEY


def expect_fail(fn, *needles):
    try:
        fn()
    except RuntimeError as e:
        assert all(n in str(e) for n in needles), (needles, str(e)[-1800:])
        return str(e)
    raise AssertionError(f"expected a failure containing {needles}")


# ---------------- structure ----------------
nb = json.loads(NB.read_text(encoding="utf-8"))
SRC = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
assert nb["cells"][0]["cell_type"] == "code" and SRC[0].lstrip().startswith("BUILD_ID = "), "BUILD_ID is in the FIRST cell"
g = lambda name: re.search(rf"^{name} = '([^']*)'", SRC[0], re.M).group(1)          # noqa: E731
IDS = (g("BUILD_ID"), g("COMMON_ID"))
assert g("MODEL_KEY") == T.MODEL_KEY and g("MODEL_NAME") == REPO and g("REVISION") == T.MODELS[T.MODEL_KEY][1], "the model is fixed in the first cell"
assert IDS == (B.build_id(), B.COMMON_ID) and nb == B.NB, "notebook is not what the builder makes: rebuild it (python notebooks/build_stage5_notebook.py)"
for name, text in B.TEXT.items():
    assert (ROOT / name).read_bytes().decode("utf-8") == text, name
assert {"ec/stage4.py", "ec/stage5.py", "data/stage5_seeds.json", "data/stage4_seeds.json", "data/stage4_grid_template.txt", "ec/stage3.py", "ec/contagion.py"} <= set(B.FILES)
assert "MAX_MODEL_LEN = 8192" in SRC[0] and "TP = 2" in SRC[0] and "N_SAMPLES = None" in SRC[0] and "GATED_KEYS = []" in SRC[0] and "RESUME_FROM = None" in SRC[0]
joined = "\n".join(SRC)
assert "NOT TESTABLE" in joined and "SANITY GATE FAILED" in joined and "RUN_RC == 5" in joined and "RUN_RC == 4" in joined and "PROTOCOL FAILURE" in joined and "quantization_check.json" in joined
assert "resumed" in joined and "RESUME_FROM" in joined and "stage5_*.jsonl" in joined and "ec.stage5" in joined and "ec.stage4', 'run'" not in joined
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
    assert not undefined, f"code cell {n} uses undefined names {undefined}"
    defined |= stores
others = list((ROOT / "kaggle").glob("*.ipynb")) + [p for p in (ROOT / "notebooks").glob("*.ipynb") if p.name != NB.name]
for f in others:
    txt = f.read_text(encoding="utf-8")
    assert not any(i in txt for i in IDS), f"ids must be new ({f.name})"
print("ok  one notebook: first cell has BUILD_ID / COMMON_ID / the pinned model (fixed); notebook = builder output; embedded files = repo files; NOT TESTABLE / gate / protocol / resume / quantization cells present; no undefined names; new ids")

# ---------------- full run, small n, mock model ----------------
PLANT = {"W": lambda K, n: 60, "F": lambda K, n: 60}
with tempfile.TemporaryDirectory() as t:
    ns, calls, out, R = run_nb(t, {REPO: PLANT}, SET)
    assert "stage 5 seeds ok" in out and "OK: sanity gate passed; prompt lengths matched; 0 think tags" in out
    assert "headroom pilot (K, L) = (2, 100)" in out and "chosen (K, L) = (2, 100)" in out and "headroom pilot R = 40 (K = 2): FU0" in out and "chosen R = 40" in out
    cmd = [c for c in calls if c[0] == "popen"][0][1]
    assert cmd[cmd.index("--model") + 1] == T.MODEL_KEY and cmd[cmd.index("--build-id") + 1] == IDS[0] and cmd[cmd.index("--common-id") + 1] == IDS[1]
    assert cmd[cmd.index("--n") + 1] == "20" and cmd[cmd.index("--max-model-len") + 1] == BIGLEN and cmd[cmd.index("--tp") + 1] == "2"
    assert ns["T"].__file__.startswith(str(Path(t))), "cells ran the embedded copy"
    assert sorted(p.name for p in R.glob("stage5_*_main_*.jsonl")) == [f"stage5_{T.MODEL_KEY}_main_{a}.jsonl" for a in sorted(T.ARMS)]
    assert all((R / "headroom_pilot" / f).exists() for f in ("pilot_selection_W.json", "pilot_selection_F.json", "sanity_gate.json"))
    for a in T.ARMS:
        assert f"prompt tokens {a}: mean" in out and f"[main] {a}: n = " in out
    L = M.CONFIG["llm_calls"]
    assert len(L) == 1 and L[0]["disable_custom_all_reduce"] is True and L[0]["enforce_eager"] is True and L[0]["dtype"] == "half" and L[0]["model"] == REPO and "quantization" not in L[0], \
        "vLLM detects AWQ from the model config; the engine settings are Stage 4's"
    assert L[0]["revision"] == T.MODELS[T.MODEL_KEY][1] and L[0]["max_model_len"] == int(BIGLEN) and L[0]["tensor_parallel_size"] == 2
    q = json.loads((R / "quantization_check.json").read_text())
    assert q["marlin_kernel_reported"] is True and q["fallback_warning"] is False and any("68,000 tokens" in l for l in q["kv_cache_lines"]) and (R / "quantization_check.json.sha256").exists()
    assert "Marlin kernel reported: True" in out and "WARNING" not in out
    man = json.loads(T.manifest_path(R, T.MODEL_KEY).read_text())
    assert man["status"] == "complete" and man["build_id"] == IDS[0] and man["common_id"] == IDS[1] and (man["K"], man["L"], man["R"]) == (2, 100, 40) and man["quantization_config"] == T.QUANT_CONFIG
    mod = S.paper_module(PAPER)
    Mf, recs = A.load_batch(R)
    assert A.verify_and_regrade(Mf, recs, mod, registered_n=False, out=R) == []
    res = A.analyze_records(recs, Mf["family"])
    assert res["protocol_failures"] == 0 and set(res["claims"]) == {"U0", "U1"} and "Verdict table" in A.report(res, Mf, [], [], A.read_quantization_check(R))
    first_out = R
    first_files = {p.name: p.read_bytes() for p in R.rglob("*") if p.is_file() and p.name.startswith("stage5_")}
    # ---- resume from this output in a NEW notebook run: nothing is generated, the finished files are copied in byte for byte ----
    with tempfile.TemporaryDirectory() as t2:
        ns2, calls2, out2, R2 = run_nb(t2, {REPO: PLANT}, {**SET, "RESUME_FROM": repr(first_out.as_posix())})
        assert out2.count("resumed ") >= 7 and "already done" in out2 and not [c for c in M.CONFIG["gen_calls"] if c["max_tokens"] == 1024], "a resumed notebook generates nothing when everything is finished"
        for name, data in first_files.items():
            f = next(R2.rglob(name))
            assert f.read_bytes() == data, name
        assert "OK: sanity gate passed" in out2
print("ok  full run (mock model): pilot, four arm files, vLLM settings (no quantization argument: auto-detected), pinned tokenizer, quantization / KV lines recorded, analysis verifies; a resumed notebook copies the finished files and generates nothing")

# ---------------- quantization warning, NOT TESTABLE, gate, protocol, overflow ----------------
with tempfile.TemporaryDirectory() as t:
    ENGINE_LINES["lines"] = ["WARNING 12-06 [auto_awq.py:325] Layer 'x' is not supported by AutoAWQMarlin. Falling back to unoptimized AWQ kernels."]
    try:
        ns, calls, out, R = run_nb(t, {REPO: PLANT}, SET)
        q = json.loads((R / "quantization_check.json").read_text())
        assert q["fallback_warning"] is True and q["marlin_kernel_reported"] is False and "WARNING: the log does not show the expected Marlin AWQ kernel" in out and "OK: sanity gate passed" in out, \
            "a fallback is recorded and warned about, never a stop (the data are already saved)"
    finally:
        ENGINE_LINES["lines"] = VLLM_LINES
with tempfile.TemporaryDirectory() as t:
    msg = expect_fail(lambda: run_nb(t, {REPO: {"W": lambda K, n: 100, "F": lambda K, n: 100}}, SET), "NOT TESTABLE", "no replacement model")
    R = Path(t) / "working" / "results" / "stage5" / T.MODEL_KEY
    man = json.loads(T.manifest_path(R, T.MODEL_KEY).read_text())
    assert man["status"] == "NOT_TESTABLE" and man["files"] == {} and man["pilot_files"] and not list(R.glob("stage5_*_main_*.jsonl")) and "SANITY" not in msg
    try:
        A.load_batch(R)
    except SystemExit as e:
        assert "NOT TESTABLE" in str(e)
    else:
        raise AssertionError("the analysis must refuse a main analysis of a NOT TESTABLE run")
with tempfile.TemporaryDirectory() as t:
    msg = expect_fail(lambda: run_nb(t, {REPO: {"garbage": True}}, SET), "SANITY GATE FAILED", "parse-failure rate")
    R = Path(t) / "working" / "results" / "stage5" / T.MODEL_KEY
    man = json.loads(T.manifest_path(R, T.MODEL_KEY).read_text())
    assert man["status"] == "SANITY_GATE_FAILED" and man["sanity_gate"]["passed"] is False and man["files"] == {} and not list(R.glob("stage5_*_main_*.jsonl")) and len(M.CONFIG["gen_calls"]) <= 10 * 20
with tempfile.TemporaryDirectory() as t:
    msg = expect_fail(lambda: run_nb(t, {REPO: {**PLANT, "think": True}}, SET), "PROTOCOL FAILURE", "think tags")
    R = Path(t) / "working" / "results" / "stage5" / T.MODEL_KEY
    assert json.loads(T.manifest_path(R, T.MODEL_KEY).read_text())["status"] == "complete", "the results are saved before the protocol check raises"
with tempfile.TemporaryDirectory() as t:
    msg = expect_fail(lambda: run_nb(t, {REPO: PLANT}, {"N_SAMPLES": "20", "MAX_MODEL_LEN": "4000"}), "NOT TESTABLE", "context window")
    R = Path(t) / "working" / "results" / "stage5" / T.MODEL_KEY
    man = json.loads(T.manifest_path(R, T.MODEL_KEY).read_text())
    assert man["status"] == "NOT_TESTABLE" and len(man["pilot_selection_W"]["skipped"]) == 6 and not M.CONFIG["llm_calls"] and not list(R.glob("*.jsonl")), "the model is never started when every setting overflows (A12)"
print("ok  quantization fallback is recorded and warned about (never a stop); NOT TESTABLE (no replacement model, analysis refuses); sanity gate; think-tag protocol check (results saved first); overflow of every setting -> NOT TESTABLE before the model starts")

# ---------------- no HF token, no secret needed ----------------
with tempfile.TemporaryDirectory() as t:
    ns, calls, out, R = run_nb(t, {REPO: PLANT}, SET)
    assert "Hugging Face access" not in out and not [c for c in M.CONFIG["hub_calls"] if c[0] == "auth_check"], "the model is ungated: no token check, no secret"
print("ok  the model is ungated: no token check and no secret")
print("all stage 5 notebook tests passed")
