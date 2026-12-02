"""Pure tests: task (parser, classifier, key sampling) and histories (injection semantics, positions, padding).
Run: python tests/test_core.py"""
import re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ec import histories as H  # noqa: E402
from ec.task import INVALID, NOOP, classify, is_new_error, key_sets, load_dictionary, parse, start_template  # noqa: E402

D = load_dictionary()
assert len(D) == 100 and min(D.values()) == -99 and max(D.values()) == 97
s = start_template(D)
assert s.startswith("You are an AI assistant.") and str(D) in s and s.endswith("in <answer> tags.\n\n")
print("ok  dictionary checksum and template")

# parser (paper rules)
assert parse("<answer>57</answer>") == 57 and parse(" <answer> -12 </answer> extra") == -12
assert parse("57") == NOOP and parse("<answer>5 7</answer>") == INVALID and parse("<answer>12.0</answer>") == INVALID
assert parse("<answer>3</answer><answer>4</answer>") == 3
assert parse("<think>x <answer>1</answer></think><answer>9</answer>", enable_thinking=True) == 9
assert parse("<think>x <answer>1</answer></think><answer>9</answer>") == 1      # non-thinking: think tags not stripped
print("ok  parser")

# classifier: wrong UPDATE relative to own previous state; corrections separated
assert classify(10, 5, 5) == "correct" and classify(11, 5, 5) == "wrong"
assert classify(7, 5, 5, injected_deltas=[3]) == "correction"            # undid the +3 injected error
assert classify(2, 5, 5, injected_deltas=[3, 5]) == "correction"         # undid both
assert classify(5, 5, 5, injected_deltas=[3, 4]) == "wrong"              # 10 - 5 is not a subset sum of {3, 4}
assert classify(NOOP, 0, 1) == "noop" and classify(INVALID, 0, 1) == "invalid" and classify(NOOP, 0, 1, truncated=True) == "truncated"
assert not is_new_error("correct") and not is_new_error("correction") and is_new_error("correction", strict=True)
assert all(is_new_error(c) for c in ("wrong", "noop", "invalid", "truncated"))
print("ok  classifier (new error = wrong update; corrections; format failures)")

# key sets: fixed seed, with replacement
ks = key_sets(D, 400, 51, H.SEED)
assert ks == key_sets(D, 400, 51, H.SEED) and all(len(k) == 51 for k in ks) and any(len(set(k)) < 51 for k in ks)
assert key_sets(D, 5, 50, H.PHASE0_SEED) != [k[:50] for k in ks[:5]]
print("ok  key sets")


def wrong_updates(h):
    """Count wrong updates in a built history (written state vs previous written state + value)."""
    prev, n = 0, 0
    for (u, a), key in zip(h["turns"], keys):
        w = int(re.search(r"<answer>(-?\d+)</answer>", a).group(1))
        n += w != prev + D[key]
        prev = w
    return n


pools = {"self": [1, -1, 10, -45, 2], "foreign": [3, 7, -20]}
for sample in range(30):
    keys = ks[sample]
    pos = H.positions(sample)
    assert sorted(pos) == list(range(50))
    for name, spec in H.conditions().items():
        h, p = H.condition_history(name, spec, sample, keys, D, pools, "q15", 6, lambda t: len(t.split()))
        assert len(h["turns"]) == 50 and h["probe_key"] == keys[50] and h["probe_value"] == D[keys[50]]
        k = spec["k"]
        assert wrong_updates(h) == (k if spec["kind"] in ("self", "foreign", "random") else 0), name
        assert len(h["deltas"]) == (k if spec["kind"] != "pad" else 0) and h["own_prev"] - h["true_prev"] == sum(h["deltas"])
        if spec["kind"] in ("self", "foreign"):
            assert all(d in pools[spec["kind"]] for d in h["deltas"])
        if spec["kind"] == "random":
            # written state at each error position is in [-999, 999]
            for t in p:
                w = int(re.search(r"<answer>(-?\d+)</answer>", h["turns"][t][1]).group(1))
                assert -999 <= w <= 999
        if spec.get("where") == "last5":
            assert all(45 <= t <= 49 for t in p) and len(p) == 4
        elif spec.get("where") == "first10":
            assert all(0 <= t <= 9 for t in p) and len(p) == 4
        elif spec["kind"] in ("self", "foreign", "random"):
            assert p == pos[:k]
        if spec["kind"] == "pad":
            assert p == sorted(pos[:8]) and sum("\n\n" in u for u, _ in h["turns"]) == 8
            assert all(("\n\n" in h["turns"][t][0]) for t in p)
    # nesting: smaller k use a prefix of the same deltas and positions
    d8 = H.condition_history("c_self_k8", H.conditions()["c_self_k8"], sample, keys, D, pools, "q15")[0]["deltas"]
    d2 = H.condition_history("c_self_k2", H.conditions()["c_self_k2"], sample, keys, D, pools, "q15")[0]["deltas"]
    # deltas are applied in turn order; the k=2 set is the k=8 draw's first 2 (by position order)
    p8 = H.positions(sample)[:8]
    by_pos8 = dict(zip(p8, H.draw_deltas("pool", sample, 8, pools["self"], "q15-self")))
    assert d2 == [by_pos8[t] for t in sorted(p8[:2])] and d8 == [by_pos8[t] for t in sorted(p8)]
print("ok  histories: k injected errors = exactly k wrong updates; nested positions/deltas; recency; random range; padding")

# self vs foreign differ only in values (same positions)
hs = H.condition_history("c_self_k4", H.conditions()["c_self_k4"], 3, ks[3], D, pools, "q15")
hf = H.condition_history("d_foreign_k4", H.conditions()["d_foreign_k4"], 3, ks[3], D, pools, "q15")
assert hs[1] == hf[1]
# padding: neutral text
words = {w.lower() for s_ in H.PAD_SENTENCES for w in re.findall(r"[A-Za-z]+", s_)}
NUMBER_WORDS = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "hundred",
                "thousand", "first", "second", "third", "half", "dozen", "total", "sum", "answer", "plus", "minus", "add"}
assert not any(c.isdigit() for s_ in H.PAD_SENTENCES for c in s_)
assert not (words & set(D)) and not (words & NUMBER_WORDS), (words & set(D), words & NUMBER_WORDS)
assert len(H.PAD_SENTENCES) == 40
pt = H.padding_text(0, 5, 30, lambda t: len(t.split()))
assert len(pt.split()) >= 30 and pt == H.padding_text(0, 5, 30, lambda t: len(t.split()))
print("ok  padding text: no digits, number words, task words or dictionary keys; deterministic; reaches target")

# thinking conditions and kept-reasoning format
th = H.conditions(thinking=True)
assert set(th) == {"a_clean", "b_pad8", "c_pooled_k1", "c_pooled_k2", "c_pooled_k4", "c_pooled_k8"}
pooled = [1, -1, 10, -45, 2, 3, 7, -20]
h, p = H.condition_history("c_pooled_k8", th["c_pooled_k8"], 1, ks[1], D, {"pooled": pooled}, "q3think", reasoning=True)
assert all(d in pooled for d in h["deltas"]) and len(h["deltas"]) == 8
keys = ks[1]
assert wrong_updates(h) == 8                     # same persistent injection as the main models: k injections = k wrong updates
hs4 = H.condition_history("c_pooled_k4", th["c_pooled_k4"], 1, ks[1], D, {"pooled": pooled}, "q3think")[0]
assert wrong_updates(hs4) == 4 and hs4["own_prev"] - hs4["true_prev"] == sum(hs4["deltas"])
t0 = p[0]
u, a_ = h["turns"][t0]
m = re.search(r"so (-?\d+) \+ \((-?\d+)\) = (-?\d+)\.\n</think>\n\n<answer>(-?\d+)</answer>", a_)
assert m and int(m.group(3)) == int(m.group(4)) and int(m.group(1)) + int(m.group(2)) != int(m.group(3))   # wrong arithmetic shown
print("ok  thinking conditions: persistent pooled-delta injection (k = k wrong updates); kept reasoning shows the same wrong arithmetic")
print("all core tests passed")

# ---- A8 + A10 selection rule (pure) ----
from ec.selection import choose, foreign_of, parity_compare, table  # noqa: E402


def rep(g, t, hours=2.0, think=0):
    mk = lambda r: {"clean_new_error": r, "clean_new_error_ci": [max(0, r - .1), min(1, r + .1)], "clean_format_failure": 0.0,
                    "turn0_accuracy": 0.9, "freerun_step_accuracy": 0.8, "think_tag_outputs": think}
    return {"greedy": mk(g), "t07": mk(t), "estimate": {"full_run_hours": hours}}


# decoding and eligibility (unchanged from A8)
d = choose({"q15": rep(0.90, 0.95), "q3": rep(0.30, 0.45), "q7": rep(0.20, 0.20), "p35": rep(0.41, 0.40), "q14a": rep(0.05, 0.10)})
R = d["rows"]
assert R["q15"]["decoding"] == "greedy" and not R["q15"]["eligible"]           # greedy lower, but 90% > 40%
assert R["q3"]["decoding"] == "greedy" and R["q3"]["eligible"]                 # 30% <= 40%
assert R["q7"]["decoding"] == "t07" and R["q7"]["eligible"]                    # tie -> T 0.7
assert R["p35"]["decoding"] == "t07" and R["p35"]["eligible"]                  # 40% is eligible (<=)
# A10: no reserve clause - every eligible candidate is a main model (q14a included although 3 small models qualify)
assert d["main_models"] == ["q3", "q7", "p35", "q14a"] and d["full_run_allowed"] and d["dropped_by_cap"] == []
assert d["decoding"] == {"q3": "greedy", "q7": "t07", "p35": "t07", "q14a": "greedy"}
# fewer than 3 eligible -> no full run (failed runs count as not eligible)
d2 = choose({"q15": rep(0.9, 0.9), "q3": rep(0.3, 0.5), "q7": None, "p35": rep(0.5, 0.6), "q14a": rep(0.2, 0.1),
             "qw3_8b": rep(0.6, 0.7), "qw3_14a": None})
assert d2["main_models"] == ["q3", "q14a"] and not d2["full_run_allowed"] and d2["rows"]["q7"]["eligible"] is False
# only big models eligible: Qwen3 candidates count like any other
d3 = choose({"q15": rep(0.9, 0.9), "q3": rep(0.9, 0.9), "q7": rep(0.35, 0.3), "p35": rep(0.5, 0.6), "q14a": rep(0.2, 0.1),
             "qw3_8b": rep(0.1, 0.2), "qw3_14a": rep(0.5, 0.5)})
assert d3["main_models"] == ["q7", "q14a", "qw3_8b"] and d3["full_run_allowed"] and d3["decoding"]["qw3_8b"] == "greedy"
# cap at 4: (a) largest size spread log(max/min params), then (b) lowest summed estimated hours
H6 = {"q3": 2, "q7": 4, "p35": 3, "q14a": 6, "qw3_8b": 5, "qw3_14a": 7}
d4 = choose({m: rep(0.1, 0.2, h) for m, h in H6.items()})
assert d4["eligible"] == ["q3", "q7", "p35", "q14a", "qw3_8b", "qw3_14a"]
assert d4["main_models"] == ["q3", "q7", "p35", "q14a"] and d4["dropped_by_cap"] == ["qw3_8b", "qw3_14a"]   # spread 3.09-14.8; 15 h
d5 = choose({m: rep(0.1, 0.2, h if m != "q14a" else 8) for m, h in H6.items()})
assert d5["main_models"] == ["q3", "q7", "p35", "qw3_14a"]                    # q14a now slower than qw3_14a (same size)
d6 = choose({**{m: rep(0.1, 0.2, h) for m, h in H6.items()}, "q15": rep(0.1, 0.2, 50.0)})
assert d6["main_models"] == ["q15", "q3", "p35", "q14a"]                        # spread beats runtime: 1.5B kept despite 50 h
d7 = choose({m: rep(0.1, 0.2, 2.0) for m in ("q3", "q7", "p35", "q14a", "qw3_14a")})
assert d7["main_models"] == ["q3", "q7", "p35", "q14a"]                         # full tie -> pre-registered candidate order
d8 = choose({**{m: rep(0.1, 0.2, h) for m, h in H6.items()}, "q14a": {**rep(0.1, 0.2), "estimate": {}}})
assert "q14a" not in d8["main_models"] and "qw3_14a" in d8["main_models"]     # missing runtime estimate = infinite
t = table(d2)
assert "not available" in t and "full run allowed: False" in t and "q3       greedy *" in t
assert "<think>" in table(choose({"qw3_8b": rep(0.1, 0.2, think=3)})) and "<think>" not in table(d4)
# foreign sources (A8 rule extended to the A10 candidates)
assert foreign_of("q3", ["q3", "q7", "p35"]) == "p35" and foreign_of("p35", ["q3", "q7", "p35"]) == "q3"
assert foreign_of("q7", ["q7", "q14a", "qw3_8b"]) == "q14a" and foreign_of("q14a", ["q7", "q14a", "qw3_8b"]) == "q7"
assert foreign_of("qw3_8b", ["qw3_8b", "qw3_14a", "p35"]) == "p35" and foreign_of("p35", ["qw3_8b", "qw3_14a", "p35"]) == "qw3_8b"
assert foreign_of("qw3_8b", ["qw3_8b", "qw3_14a"]) == "qw3_14a"
print("ok  A10 selection rule: all candidates checked; <= 40% eligible; cap 4 by size spread then runtime; < 3 main -> no run")

# A10 backend parity: flag if more than 10% of greedy outputs differ between vLLM and transformers
def precs(raws, kind="turn0"):
    return [{"kind": kind, "sample": i, "raw": r, "parsed": int(r[8:-9]), "correct": r == "<answer>5</answer>"} for i, r in enumerate(raws)]


same = ["<answer>5</answer>"] * 40
four = ["<answer>7</answer>"] * 4 + ["<answer>5</answer>"] * 36
five = ["<answer>7</answer>"] * 5 + ["<answer>5</answer>"] * 35
p0 = parity_compare(precs(same) + precs(same, "clean"), precs(same) + precs(same, "clean"))
assert not p0["flag"] and p0["by_kind"]["turn0"]["raw_agreement"] == 1.0 and p0["by_kind"]["clean"]["accuracy_hf"] == 1.0
p4 = parity_compare(precs(same), precs(four))
assert not p4["flag"] and p4["by_kind"]["turn0"]["raw_agreement"] == 0.9                   # exactly 10% -> not flagged
p5 = parity_compare(precs(five) + precs(same, "clean"), precs(same) + precs(same, "clean"))
assert p5["flag"] and p5["by_kind"]["turn0"]["accuracy_vllm"] == 35 / 40 and p5["by_kind"]["turn0"]["accuracy_hf"] == 1.0
pc = parity_compare(precs(same) + precs(same, "clean"), precs(same) + precs(five, "clean"))
assert not pc["flag"] and pc["by_kind"]["clean"]["raw_agreement"] == 35 / 40      # clean probes reported, not flagged
assert parity_compare([], [])["flag"]                                              # nothing comparable -> flagged
dp = choose({"q15": rep(0.9, 0.9)}, parity={"q15": p5, "q3": p0})
assert dp["parity_flagged"] == ["q15"] and "BACKEND PARITY FAILURE for q15" in table(dp) and "FAILURE for q3" not in table(dp)
print("ok  A10 parity check: agreement and accuracy per backend; > 10% turn-0 disagreement flagged loudly in the table")
print("all core tests passed (incl. selection)")

# vLLM engine settings for tensor parallelism (Kaggle T4x2: custom all-reduce crashed in CUDA graph capture)
from ec.gpu import MODELS, engine_kwargs  # noqa: E402
EAGER = {"disable_custom_all_reduce": True, "enforce_eager": True}
assert engine_kwargs(1) == {} and engine_kwargs(2) == EAGER                     # README A11.1: one setting, no alternatives
for tag in ("q7", "q14a", "qw3_8b", "qw3_14a"):
    assert MODELS[tag][2] == 2 and engine_kwargs(MODELS[tag][2]) == EAGER
print("ok  A11.1: every TP=2 model starts with custom all-reduce off + eager mode (the setting that worked in A10)")

# command line: every argument list the notebook sends must parse (a duplicate option once broke every ec.gpu call)
from ec.gpu import build_parser  # noqa: E402
ap = build_parser()
base = ["--out", "/x", "--backend", "auto", "--backend-reason", ""]
for m, ph, extra in [("q15", "smoke", []), ("q15", "headroom", ["--delete-weights"]), ("q7", "freerun", ["--decoding", "greedy"]),
                     ("q3", "parity", ["--backend", "hf", "--backend-reason", "A10 parity check"]), ("qw3_8b", "headroom", []),
                     ("qw3_14a", "inject", ["--decoding", "t07", "--delete-weights"]), ("q14a", "freerun", ["--decoding", "t07"]),
                     ("q3think", "think", [])]:
    a = ap.parse_args(["--model", m, "--phase", ph] + base + extra)
    assert a.model == m and a.phase == ph
try:
    ap.parse_args(["--model", "q7", "--phase", "inject", "--out", "/x", "--vllm-eager"]); raise AssertionError("--vllm-eager must be gone")
except SystemExit:
    pass
print("ok  ec.gpu command line parses every notebook call; --vllm-eager removed (A11.1: no alternative engine settings)")
