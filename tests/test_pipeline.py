"""End-to-end CPU test of ec/gpu.py with the transformers fallback backend: tiny RANDOM Qwen2 model + the real (locally
cached) Qwen2.5-1.5B-Instruct tokenizer, offline. Checks: render gate; the fallback's own sampling loop (paired per-sample
seeds: same seed -> same output twice and independent of batch composition; greedy == transformers generate); stop
tokens; free run; injection files; k=8 vs clean length check; pool-floor skips; resume; smoke phase.
Run: python tests/test_pipeline.py"""
import json, os, sys, tempfile
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402
from transformers import AutoTokenizer, GenerationConfig, Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from ec import gpu as G  # noqa: E402
from ec import histories as H  # noqa: E402
from ec.task import key_sets, load_dictionary, start_template  # noqa: E402

def fixed_foreign(folder, tag, src, deltas, decision=None):
    """README A11.3 test setup: headroom_decision.json + an attached headroom pool file + the fixed-pool JSON pointing to them."""
    folder = Path(folder); (folder / "headroom").mkdir(parents=True, exist_ok=True)
    G.write_json(folder / "headroom_decision.json", decision or {"main_models": [tag, src], "decoding": {tag: "t07", src: "t07"}})
    G.write_json(folder / "headroom" / f"t07_pool_{src}.json", {"model": src, "rollouts": 20, "deltas": deltas})
    fx = folder / "fixed_foreign.json"
    fx.write_text(json.dumps({"headroom_decision_sha256": G.sha256(folder / "headroom_decision.json"), "sources": {
        tag: {"source_model": src, "decoding": "t07", "file": f"headroom/t07_pool_{src}.json",
              "file_sha256": G.sha256(folder / "headroom" / f"t07_pool_{src}.json"), "deltas": deltas}}}))
    return fx


repo, rev = G.MODELS["q15"][:2]
tok = AutoTokenizer.from_pretrained(repo, revision=rev)
stop = G.stop_ids(repo, rev, tok)
assert stop == [151643, 151645], stop                       # generation_config eos list + tokenizer eos
torch.manual_seed(0)
cfg = Qwen2Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=4096, tie_word_embeddings=True)
model = Qwen2ForCausalLM(cfg).eval()
be = G.HFBackend(repo, rev, 1, 4096, stop, model=model, tok=tok, bs=3)
rd = G.Renderer(tok, "q15")
D = load_dictionary(); system = start_template(D)
KS = key_sets(D, 6, 51, H.SEED)

# render gate on a real history
h, _ = H.condition_history("c_self_k8", H.conditions()["c_self_k8"], 0, KS[0], D, {"self": [5]}, "q15")
g = G.gate_render(rd, system, h)
assert g["pass"] and g["system_exact_incl_trailing_newlines"], g
text = rd.text(H.messages(system, h))
assert text.startswith("<|im_start|>system\n" + system) and text.endswith("<|im_start|>assistant\n") and text.count("<|im_start|>user\n") == 51
print("ok  render gate (system verbatim, 50 history turns + probe, chat template); stop tokens", stop)

# README A10: Qwen3 non-thinking rendering (tokenizers from the local HF cache; skipped if not cached)
for q3tag in ("qw3_8b", "qw3_14a"):
    try:
        qtok = AutoTokenizer.from_pretrained(G.MODELS[q3tag][0], revision=G.MODELS[q3tag][1])
    except Exception as e:                                                      # noqa: BLE001
        print(f"skip Qwen3 gate {q3tag} (tokenizer not cached: {type(e).__name__})"); continue
    qrd = G.Renderer(qtok, q3tag)
    assert qrd.kw == {"enable_thinking": False}
    qg = G.gate_render(qrd, system, h)
    qt = qrd.text(H.messages(system, h))
    assert qg["pass"] and qg["qwen3_nonthinking_stub_only"] and qt.endswith(G.NOTHINK_STUB) and qt.count("<think>") == 1, qg
    assert G.stop_ids(*G.MODELS[q3tag][:2], qtok) == [151643, 151645]
    qrd.kw = {}                                                                 # default template = thinking ON -> gate must fail
    assert not G.gate_render(qrd, system, h)["pass"]
    print(f"ok  Qwen3 non-thinking gate {q3tag}: only the template's empty <think></think> stub; thinking-on render refused")
assert G.has_think("<think>x</think><answer>1</answer>") and G.has_think("</think>") and not G.has_think("<answer>1</answer>")

# ---- fallback sampling loop (README A6) ----
full = [rd.ids(H.messages(system, H.condition_history("a_clean", {"kind": "clean", "k": 0}, s, KS[s], D)[0])) for s in range(5)]
prompts = [p[-(150 + 20 * i):] for i, p in enumerate(full)]       # shortened (tails) for CPU speed; different lengths -> padding
seeds = [G.req_seed(s) for s in range(5)]
r1 = be.generate(prompts, 0.7, 12, seeds)
r2 = be.generate(prompts, 0.7, 12, seeds)
assert r1 == r2, "same seeds must give the same outputs"
be1 = G.HFBackend(repo, rev, 1, 4096, stop, model=model, tok=tok, bs=1)
r3 = be1.generate(prompts, 0.7, 12, seeds)
assert r3 == r1, "per-sample generators: output must not depend on batch composition"
r4 = be.generate(prompts[::-1], 0.7, 12, seeds[::-1])[::-1]
assert r4 == r1, "order / batch partners must not matter"
r5 = be.generate(prompts, 0.7, 12, [G.req_seed(s, 9) for s in range(5)])
assert r5 != r1, "different seeds should give different samples"
assert all(n >= G.MIN_TOK for _, n, _ in r1)
# greedy loop == transformers generate (checks positions / cache handling with left padding)
gr = be.generate(prompts[:3], 0.0, 10, seeds[:3])
for p, (txt, n, fin) in zip(prompts[:3], gr):
    gc = GenerationConfig(do_sample=False, max_new_tokens=10, min_new_tokens=G.MIN_TOK, eos_token_id=stop, pad_token_id=tok.pad_token_id)
    ref = model.generate(input_ids=torch.tensor([p]), attention_mask=torch.ones(1, len(p), dtype=torch.long), generation_config=gc)[0, len(p):].tolist()
    body = ref[:-1] if ref and ref[-1] in stop else ref
    assert txt == tok.decode(body, skip_special_tokens=True), (txt, ref)
print("ok  fallback sampling: same seed twice identical; independent of batch size and order; seeds differ; greedy == generate()")

# ---- small run ----
G.N_INJECT, G.FREERUN_ROLLOUTS, G.FREERUN_BATCH, G.FREERUN_MAX, G.MAX_TOK, G.MAX_TOK_THINK, G.POOL_FLOOR = 4, 2, 2, 2, 6, 8, 1
H_N = H.N_TURNS
H.N_TURNS = 6                                    # short histories for CPU speed (constants are module-level)
with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp)
    meta = {"gates": {}, "timings_s": {}}
    G.freerun(be, rd, system, D, out, "q15", meta)
    fr = [json.loads(l) for l in open(out / "freerun_q15.jsonl")]
    assert len(fr) == 2 * 6 and G.done(out / "freerun_q15.jsonl") and G.done(out / "pool_q15.json")
    print("ok  freerun:", meta["freerun"])
    for f in out.glob("pool_q15.json*"):
        f.unlink()                                # no self pool -> self skipped; foreign from the fixed headroom pool (A11.3)
    try:
        G.run_conditions(be, rd, system, D, out, "q15", meta)           # no headroom decision attached -> refused
        raise AssertionError("must refuse without the attached headroom output")
    except SystemExit as e:
        assert "headroom_decision.json missing" in str(e)
    fx = fixed_foreign(out, "q15", "p35", [3, -7])
    sig = {"backend": "vllm", "version": "0.26.0", "engine_kwargs": {}, "tensor_parallel_size": 1, "dtype": "float16", "gpu": ["T4"]}
    meta = {"gates": {}, "timings_s": {}, "engine_signature": sig}
    G.run_conditions(be, rd, system, D, out, "q15", meta, foreign_path=fx)
    files = sorted(p.name for p in out.glob("inject_q15_*.jsonl"))
    assert "inject_q15_a_clean.jsonl" in files and "inject_q15_e_random_k8.jsonl" in files and "inject_q15_b_pad50.jsonl" in files
    assert not any("_self_" in f for f in files) and "c_self_k8" in meta["skipped_conditions"] and "inject_q15_d_foreign_k8.jsonl" in files
    assert all(r["extra_tokens_vs_clean"] > 0 for r in map(json.loads, open(out / "inject_q15_b_pad8.jsonl")))
    assert "e_random_k8" in meta["gates"]["length_k8_vs_clean"]
    assert all(r["engine"] == sig for r in map(json.loads, open(out / "inject_q15_a_clean.jsonl")))       # A11.1: signature in records
    print("ok  injection without a self pool: self skipped (logged); foreign from the fixed headroom pool; engine signature in records")
    G.write_json(out / "pool_q15.json", {"deltas": [1, -2, 10]})
    before = (out / "inject_q15_a_clean.jsonl").stat().st_mtime_ns
    meta = {"gates": {}, "timings_s": {}}
    G.run_conditions(be, rd, system, D, out, "q15", meta, foreign_path=fx)
    assert (out / "inject_q15_a_clean.jsonl").stat().st_mtime_ns == before
    assert meta["foreign_source"]["model"] == "p35" and meta["pool_sizes"] == {"self": 3, "foreign": 2}
    assert all(set(r["deltas"]) <= {3, -7} for r in map(json.loads, open(out / "inject_q15_d_foreign_k8.jsonl")))
    assert all(set(r["deltas"]) <= {1, -2, 10} for r in map(json.loads, open(out / "inject_q15_c_self_k2.jsonl")))
    lc = meta["gates"]["length_k8_vs_clean"]["c_self_k8"]
    assert lc["within_1pct"], lc
    assert len(list(out.glob("inject_q15_*.jsonl"))) == len(H.conditions()) and all(G.done(p) for p in out.glob("inject_q15_*.jsonl"))
    print("ok  pools present: foreign deltas only from the fixed pool; resume keeps finished files; k=8 length within 1%:", lc)
    # README A11.3 refusals: decision not the one the pools were fixed for; attached pool file altered
    bad = Path(tmp) / "badfx"; fxb = fixed_foreign(bad, "q15", "p35", [3, -7])
    G.write_json(bad / "headroom_decision.json", {"main_models": ["q15"]})
    try:
        G.foreign_pool_fixed(bad, "q15", fxb); raise AssertionError("must refuse another decision")
    except SystemExit as e:
        assert "is not the one the foreign pools were fixed for" in str(e)
    fxb = fixed_foreign(bad, "q15", "p35", [3, -7])
    G.write_json(bad / "headroom" / "t07_pool_p35.json", {"model": "p35", "deltas": [3, -7, 99]})
    try:
        G.foreign_pool_fixed(bad, "q15", fxb); raise AssertionError("must refuse an altered pool file")
    except SystemExit as e:
        assert "different from the fixed foreign pool" in str(e)
    try:
        G.foreign_pool_fixed(bad, "q7", fxb); raise AssertionError("must refuse a model without a fixed pool")
    except SystemExit as e:
        assert "no fixed foreign pool for q7" in str(e)
    # the real fixed file: built from the A10 headroom output (q7 <- q14a T 0.7; q14a, qw3_14a <- q7 greedy)
    RF = json.loads(G.FOREIGN_POOLS.read_text())
    assert {m: v["source_model"] for m, v in RF["sources"].items()} == {"q7": "q14a", "q14a": "q7", "qw3_14a": "q7"}
    assert {m: len(v["deltas"]) for m, v in RF["sources"].items()} == {"q7": 333, "q14a": 375, "qw3_14a": 375}
    hz = ROOT / "runs/headroom_a10/error-cascade-out"
    if hz.exists():
        assert G.sha256(hz / "headroom_decision.json") == RF["headroom_decision_sha256"]
        for m in RF["sources"]:
            assert G.foreign_pool_fixed(hz, m)[1] == RF["sources"][m]["deltas"]
    print("ok  A11.3 fixed foreign pools: refusals (other decision, altered pool, unknown model); real file matches the A10 output")
    # README A11.1 engine lock
    lk = Path(tmp) / "lock"; lk.mkdir()
    assert G.engine_lock(lk, "q7", sig) is None and G.engine_lock(lk, "q7", sig) is None
    msg = G.engine_lock(lk, "q7", {**sig, "engine_kwargs": {"disable_custom_all_reduce": True}})
    assert msg and "engine signature differs" in msg
    print("ok  A11.1 engine lock: first phase writes it, identical signature passes, a different one is refused")
    # thinking-style pooled conditions draw from the union of the main models' pools (README A3)
    G.write_json(out / "pool_q3.json", {"deltas": [4, 5]})
    meta = {"gates": {}, "timings_s": {}}
    G.run_conditions(be, rd, system, D, out, "q15", meta, thinking=True, variant="strip", n=3)
    assert meta["pool_sizes"] == {"pooled": 3 + 2}                  # q15 + q3 pools in this folder (no 4th-model pool any more)
    pr = [json.loads(l) for l in open(out / "inject_q15_strip_c_pooled_k4.jsonl")]
    assert all(set(r["deltas"]) <= {1, -2, 10, 4, 5} and r["own_prev"] - r["true_prev"] == sum(r["deltas"]) for r in pr)
    print("ok  pooled persistent injection for the thinking model (pool = union of main-model pools)")
    # smoke phase (README A6)
    sm = Path(tmp) / "sm"; sm.mkdir()
    rep = G.smoke(be, rd, system, D, sm, "q15", {"gates": {}, "timings_s": {}, "backend": {"name": "hf"}}, n=3)
    assert rep["paired_seeds"]["same_seed_same_order_identical"] == 1.0 and rep["paired_seeds"]["same_seed_reversed_order_identical"] == 1.0
    assert rep["estimate"]["total_hours"] > 0 and rep["length_k8_vs_clean"]["within_1pct"]
    assert G.done(sm / "smoke" / "smoke_report.json")
    print("ok  smoke phase: paired seeds", rep["paired_seeds"], "| self pool used:", rep["self_pool"]["used"])
    # ---- README A8: greedy main decoding -> main conditions at T 0, g_alt_* at T 0.7 ----
    gd = Path(tmp) / "greedy"; gd.mkdir()
    G.write_json(gd / "pool_q15.json", {"deltas": [1, -2, 10]}); G.write_json(gd / "pool_q3.json", {"deltas": [4, 5]})
    meta = {"gates": {}, "timings_s": {}}
    G.run_conditions(be, rd, system, D, gd, "q15", meta, decoding="greedy",
                     only=("a_clean", "c_self_k4", "g_alt_a_clean", "g_alt_c_self_k4"), foreign_path=fixed_foreign(gd, "q15", "q3", [4, 5]))
    T = {c: {r["temperature"] for r in map(json.loads, open(gd / f"inject_q15_{c}.jsonl"))} for c in ("a_clean", "c_self_k4", "g_alt_a_clean", "g_alt_c_self_k4")}
    assert T == {"a_clean": {0.0}, "c_self_k4": {0.0}, "g_alt_a_clean": {0.7}, "g_alt_c_self_k4": {0.7}}, T
    assert meta["decoding"] == "greedy"
    print("ok  A8 decoding: greedy main conditions at T 0, alternate-decoding checks at T 0.7")
    # ---- README A8: headroom phase (clean only) ----
    hd = Path(tmp) / "hd"; hd.mkdir()
    rep = G.headroom(be, rd, system, D, hd, "q15", {"gates": {}, "timings_s": {}, "backend": {"name": "hf"}}, n=4, rollouts=2)
    for dec in ("greedy", "t07"):
        r = rep[dec]
        assert 0 <= r["clean_new_error"] <= 1 and len(r["clean_new_error_ci"]) == 2 and 0 <= r["turn0_accuracy"] <= 1
        assert 0 <= r["freerun_step_accuracy"] <= 1 and r["clean_prompt_tok_per_s"] > 0
    assert rep["greedy"]["temperature"] == 0.0 and rep["t07"]["temperature"] == 0.7 and rep["estimate"]["full_run_hours"] > 0
    assert G.done(hd / "headroom" / "headroom_q15.json") and not list(hd.glob("inject_*")) and not list((hd / "headroom").glob("inject_*"))
    # raw outputs saved (audit fix: before, clean/turn-0 texts were discarded) and re-scoring them reproduces the report
    from ec.task import classify, parse
    for dec in ("greedy", "t07"):
        C = [json.loads(l) for l in open(hd / "headroom" / f"{dec}_clean_q15.jsonl")]
        T0 = [json.loads(l) for l in open(hd / "headroom" / f"{dec}_turn0_q15.jsonl")]
        assert G.done(hd / "headroom" / f"{dec}_clean_q15.jsonl") and len(C) == len(T0) == 4
        assert all(r["expected"] == r["own_prev"] + D[r["probe_key"]] and r["expected"] == r["own_prev"] + r["probe_value"] for r in C)
        ks_h = key_sets(D, 4, H.N_TURNS + 1, H.SEED)                                                     # the headroom draw
        assert all(r["key"] == ks_h[r["sample"]][0] and r["expected"] == D[r["key"]] for r in T0)     # turn 0 = first key
        assert all(r["probe_key"] == ks_h[r["sample"]][H.N_TURNS] for r in C)                         # probe = key after the history
        ne = sum(classify(parse(r["raw"]), r["own_prev"], r["probe_value"], truncated=r["finish"] == "length") != "correct" for r in C) / 4
        assert ne == rep[dec]["clean_new_error"] and sum(parse(r["raw"]) == r["expected"] for r in T0) / 4 == rep[dec]["turn0_accuracy"]
    assert rep["render_gate"]["pass"] and all(rep[d]["outputs_checked_for_think"] == 2 * 4 + 2 * H.N_TURNS for d in ("greedy", "t07"))
    assert all(isinstance(rep[d]["think_tag_outputs"], int) for d in ("greedy", "t07"))
    from ec.selection import choose, parity_compare
    assert choose({"q15": rep})["rows"]["q15"]["decoding"] in ("greedy", "t07")
    # ---- README A10: backend parity phase (same prompts, greedy); exact prompts saved ----
    recs = G.parity(be, rd, system, D, hd, "q15", {"backend": {"name": "hf"}}, n=4)
    P = [json.loads(l) for l in open(hd / "parity" / "prompts_q15.jsonl")]
    assert G.done(hd / "parity" / "parity_hf_q15.jsonl") and G.done(hd / "parity" / "prompts_q15.jsonl")
    assert [p["kind"] for p in P] == ["turn0"] * 4 + ["clean"] * 4 and all(p["ids"] == tok(p["text"], add_special_tokens=False)["input_ids"] for p in P)
    ks_h = key_sets(D, 4, H.N_TURNS + 1, H.SEED)
    assert all(p["expected"] == D[ks_h[p["sample"]][0]] for p in P if p["kind"] == "turn0")
    T0 = {r["sample"]: r["raw"] for r in (json.loads(l) for l in open(hd / "headroom" / "greedy_turn0_q15.jsonl"))}
    assert all(r["raw"] == T0[r["sample"]] for r in recs if r["kind"] == "turn0")      # parity prompts = headroom greedy turn-0 prompts
    again = G.parity(be, rd, system, D, hd / "headroom", "q15", {"backend": {"name": "hf"}}, n=4)
    pc = parity_compare(recs, again)
    assert not pc["flag"] and pc["by_kind"]["turn0"]["raw_agreement"] == 1.0 and pc["by_kind"]["clean"]["n"] == 4
    print("ok  A10 parity phase: turn-0 + clean prompts greedy, exact prompts saved, equal to the headroom prompts; comparison")
    print("ok  A8 headroom phase: both decodings, clean only (no injection files), CI, turn-0, free run, estimate")
H.N_TURNS = H_N
print("all pipeline tests passed")
