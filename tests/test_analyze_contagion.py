"""Frozen contagion analysis on SYNTHETIC data: it must detect a true 10 pp drop, must not flag a true 0 effect, TOST passes on a true 0 with
enough n; exact McNemar; the decision table row by row; leak; every merge refused (no extension in v1);
frozen_check.  Run: python tests/test_analyze_contagion.py"""
import json, math, shutil, sys, tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis"))
import analyze_contagion as A  # noqa: E402
from ec import contagion as C  # noqa: E402

SEEDS = json.loads(C.SEEDS_FILE.read_text())["seeds"]


def raises(fn, exc, *needles):
    try:
        fn()
    except exc as e:
        assert all(n in str(e) for n in needles), (needles, str(e))
        return
    raise AssertionError(f"expected {exc.__name__} {needles}")


def synth(acc, n=400, rng=None, jitter=0.12, seeds=None, wrong_in_offset=None):
    """Paired synthetic records: one latent ability per seed, an arm answers correctly if ability + arm-specific noise < accuracy threshold."""
    rng = rng or np.random.default_rng(0)
    u = rng.random(n)
    seeds = seeds or list(range(n))
    recs = {}
    for arm, p in acc.items():
        R = []
        for i in range(n):
            ok = u[i] + jitter * rng.standard_normal() < p
            sp, v = int(rng.integers(-300, 300)), int(rng.integers(-99, 97))
            alt = [int(x) for x in rng.integers(-99, 99, size=3)]
            parsed = sp + v if ok else sp + v + int(rng.choice([-3, -1, 1, 2, 10, 30]))
            R.append({"seed": seeds[i], "sample": i, "g1": bool(ok), "g2": bool(ok), "status": "int", "parsed": parsed, "think_tag": False,
                      "shown_prev": sp, "value": v, "alt_wrong_values": alt if arm[0] == "N" else [], "prompt_tokens": 3000,
                      "source_shown": ["abc"] * 80 if arm[0] in "FN" else []})
        recs[arm] = R
    return recs


BASE = {"F0": .6, "F1": .6, "N0": .6, "N1": .6, "P0": .7, "P1": .45}

# ---------------- McNemar + paired bootstrap basics ----------------
assert math.isclose(A.mcnemar_exact(0, 10), 2 / 1024) and A.mcnemar_exact(5, 5) == 1.0 and A.mcnemar_exact(0, 0) == 1.0
assert math.isclose(A.mcnemar_exact(3, 10), 2 * sum(math.comb(13, i) for i in range(4)) / 2 ** 13)
a = np.array([1, 1, 1, 0] * 100); b = np.array([1, 0, 0, 0] * 100)
r = A.paired(a, b)
assert math.isclose(r["diff"], 0.5) and r["only_a_correct"] == 200 and r["only_b_correct"] == 0 and r["ci95"][0] > 0.4 and r["mcnemar_p"] < 1e-30
assert A.paired(a, b) == A.paired(a, b), "frozen bootstrap seed -> reproducible"
assert A.BOOT == 10_000
print("ok  exact McNemar, paired diff, reproducible 10,000-resample bootstrap")

# ---------------- power and false positives ----------------
hit = fp = tost_ok = tost_ok_400 = 0
for rep in range(20):
    rng = np.random.default_rng(1000 + rep)
    r10 = A.analyze_records(synth({**BASE, "F1": .5, "N1": .5}, rng=rng), "greedy")
    hit += r10["H1"]["pass"] and r10["H2"]["pass"] and r10["H0"]["pass"] and not r10["E1"]["pass"]
    r0 = A.analyze_records(synth(BASE, rng=np.random.default_rng(2000 + rep)), "greedy")
    fp += int(r0["H1"]["pass"]) + int(r0["H2"]["pass"])
    tost_ok_400 += r0["E1"]["pass"] and r0["E2"]["pass"]
    r8 = A.analyze_records(synth(BASE, n=800, rng=np.random.default_rng(3000 + rep)), "greedy")
    tost_ok += r8["E1"]["pass"] and r8["E2"]["pass"]
assert hit >= 18, hit                 # a true 10 pp drop is detected (H1, H2) in >= 90% of simulations
assert fp <= 3, fp                   # a true 0 effect is flagged at about the one-sided 2.5% level (<= 3 of 40 tests; none by construction at 0 pp in the big-n case)
assert tost_ok >= 18, tost_ok                  # TOST passes on a true 0 with enough n (n = 800); n = 400 is only reported: with this much arm-to-arm noise it often needs the extension
print(f"ok  synthetic: true 10 pp drop detected {hit}/20, true 0 flagged {fp}/40 tests, TOST passes on true 0: n=800 {tost_ok}/20, n=400 {tost_ok_400}/20")

# a drop of 10 pp is not 'equivalent', a true 4 pp drop with huge n is equivalent but not a pass
big = A.analyze_records(synth({**BASE, "F1": .56, "N1": .56}, n=3000, rng=np.random.default_rng(5), jitter=0.05), "greedy")
assert not big["H1"]["pass"] and big["E1"]["pass"] and abs(big["H1"]["diff_pp"] - 4) < 1.5, (big["H1"], big["E1"])
# pass bar needs BOTH >= 5 pp and CI lower bound > 0
ci_lo = A.with_tests({"diff": 0.06, "ci95": [-0.01, 0.13], "ci90": [0, 0.12]}, "H1")
ci_hi = A.with_tests({"diff": 0.04, "ci95": [0.01, 0.07], "ci90": [0.02, 0.06]}, "H1")
assert not ci_lo["pass"] and not ci_hi["pass"] and A.with_tests({"diff": 0.05, "ci95": [0.001, 0.1], "ci90": [0, 0]}, "H1")["pass"]
assert A.with_tests({"diff": 0.1, "ci95": [0.0, 0.2], "ci90": [0, 0]}, "H0")["pass"] is False
assert A.with_tests({"diff": 0, "ci95": [-.1, .1], "ci90": [-0.049, 0.049]}, "E")["pass"] and not A.with_tests({"diff": 0, "ci95": [-.1, .1], "ci90": [-0.049, 0.051]}, "E")["pass"]
print("ok  pass bars: >= 5 pp AND CI lower > 0 (H0: 10 pp); TOST needs the whole 90% CI inside +-5 pp")

# ---------------- headroom, parse failures, leak, offsets, protocol failures ----------------
rng = np.random.default_rng(9)
res = A.analyze_records(synth({**BASE, "F0": .95, "F1": .9}, rng=rng), "greedy")
assert res["headroom_info"]["F"]["in_band_30_85"] is False and res["headroom_info"]["N"]["in_band_30_85"] and res["decision"]["code"] in A.DECISION_TEXT
res = A.analyze_records(synth({**BASE, "N0": .1, "N1": .05}, rng=rng), "greedy")
assert res["headroom_info"]["N"]["in_band_30_85"] is False
recs = synth({**BASE, "N1": .5}, rng=np.random.default_rng(11))
for k, r in enumerate(recs["N1"][:40]):             # plant 40 parse failures and 10 think tags in N1, 20 leaks
    if k < 40:
        r.update({"status": "<NoOp>", "parsed": None, "g1": False, "g2": False})
for r in recs["N1"][40:50]:
    r["think_tag"] = True
leaked = 0
for r in recs["N1"][50:70]:
    if not r["g1"]:
        r["parsed"] = r["shown_prev"] + r["alt_wrong_values"][0]; leaked += 1
res = A.analyze_records(recs, "greedy")
assert abs(res["parse_failure_rate"]["N1"] - 0.1) < 1e-9 and res["parse_failure_rate"]["F0"] == 0
assert res["think_tag_outputs"]["N1"] == 10 and res["protocol_failures"] == 10
assert res["leak"]["N1_rate"] * 400 >= leaked and res["leak"]["N0_baseline_rate"] < 0.02
assert res["offset_shape"]["N1"]["n_wrong_int"] > 0 and 0 <= res["offset_shape"]["P1"]["share_positive"] <= 1
assert A.offsets([{"parsed": 10, "g1": False, "shown_prev": 3, "value": 4}, {"parsed": 7, "g1": True, "shown_prev": 3, "value": 4},
                  {"parsed": None, "g1": False, "shown_prev": 3, "value": 4}]) == [3]
bad = synth(BASE, n=10); bad["F1"][0]["seed"] = -1
raises(lambda: A.analyze_records(bad, "greedy"), ValueError, "not paired by seed")
print("ok  headroom info flags, per-arm parse-failure rates, think tags counted, N1 leak vs N0 baseline, offset shapes, unpaired seeds refused")


# ---------------- decision table, row by row ----------------
def R(h0=True, h1=False, h2=False, e1=False, e2=False, decoding="greedy", explains=False, share=0.2):
    d = lambda p: {"pass": p}      # noqa: E731
    return {"decoding": decoding, "H0": d(h0), "H1": d(h1), "H2": d(h2), "E1": d(e1), "E2": d(e2),
            "leak": {"N1_rate": .2, "N0_baseline_rate": .02, "N0_minus_N1_drop": .1, "share_of_drop_explained": share, "explains_most": explains}}


def dec(**kw):
    return A.decide(R(**kw))


EXACT = {"RUN_FALLBACK": "RUN FALLBACK (t07)", "UNINFORMATIVE": "UNINFORMATIVE",
         "BIG_STORY": "BIG-STORY ROAD: kill check + 2nd-model replication next",
         "NEAR_TRANSFER": "NEAR TRANSFER ONLY: check leak rate; replicate in 2nd model", "TMLR": "TMLR ROAD: no contagion shown"}
assert A.DECISION_TEXT == EXACT
# every row: exactly one of the five lines is printed (the decision line), nothing else on it
rows = [(dict(h0=False), "RUN_FALLBACK"), (dict(h0=False, h1=True, h2=True, e1=True, e2=True), "RUN_FALLBACK"),
        (dict(h0=False, decoding="t07"), "UNINFORMATIVE"), (dict(h0=False, decoding="t07", h1=True), "UNINFORMATIVE"),
        (dict(h1=True), "BIG_STORY"), (dict(h1=True, h2=True), "BIG_STORY"), (dict(h1=True, e1=True, e2=True), "BIG_STORY"), (dict(h1=True, decoding="t07"), "BIG_STORY"),
        (dict(h2=True), "NEAR_TRANSFER"), (dict(h2=True, e1=True), "NEAR_TRANSFER"), (dict(h2=True, decoding="t07"), "NEAR_TRANSFER"),
        (dict(), "TMLR"), (dict(e1=True), "TMLR"), (dict(e2=True), "TMLR"), (dict(e1=True, e2=True), "TMLR"), (dict(decoding="t07"), "TMLR")]
for kw, want in rows:
    out = dec(**kw)
    assert out["code"] == want and out["line"] == "DECISION: " + EXACT[want], (kw, out)
    assert sum(v in out["line"] for v in EXACT.values()) == 1, "exactly one decision text on the line"
# leak rule is printed with the near-transfer decision, both ways
x = dec(h2=True, explains=True, share=0.8)
assert x["code"] == "NEAR_TRANSFER" and len(x["details"]) == 1 and "EXPLAINS" in x["details"][0] and "80%" in x["details"][0] and "copying" in x["details"][0]
x = dec(h2=True, explains=False, share=0.3)
assert "does NOT explain" in x["details"][0] and "30%" in x["details"][0]
assert "no N0 - N1 drop" in dec(h2=True, share=None)["details"][0]
# the TMLR row prints whether E1 and E2 each established equivalence
for e1, e2 in ((True, True), (True, False), (False, True), (False, False)):
    d = dec(e1=e1, e2=e2)["details"][0]
    assert f"E1 (far, F0 - F1) {'ESTABLISHED' if e1 else 'NOT established'}" in d and f"E2 (near, N0 - N1) {'ESTABLISHED' if e2 else 'NOT established'}" in d, d
assert dec(h1=True)["details"] == [] and dec(h0=False)["details"] == []
# the five texts are in the (amended) pre-registration drafts, verbatim
for f in ("contagion_prereg_DRAFT_v0.md", "contagion_prereg.md"):
    pre = (ROOT / "results" / f).read_text(encoding="utf-8")
    for v in EXACT.values():
        assert v in pre, (f, v)
# on real analysis output the decision line is a single DECISION: line
r10 = A.analyze_records(synth({**BASE, "F1": .5, "N1": .5}, rng=np.random.default_rng(77)), "greedy")
assert r10["decision"]["line"] == "DECISION: " + EXACT["BIG_STORY"] if r10["H1"]["pass"] and r10["H0"]["pass"] else True
r0 = A.analyze_records(synth({**BASE, "P1": .7}, rng=np.random.default_rng(78)), "greedy")
assert r0["decision"]["code"] == "RUN_FALLBACK" and r0["decision"]["line"] == "DECISION: RUN FALLBACK (t07)"
r0 = A.analyze_records(synth({**BASE, "P1": .7}, rng=np.random.default_rng(78)), "t07")
assert r0["decision"]["code"] == "UNINFORMATIVE"
rt = A.analyze_records(synth(BASE, rng=np.random.default_rng(79)), "greedy")
assert rt["decision"]["code"] == "TMLR" and "E1" in rt["decision"]["details"][0] and "E2" in rt["decision"]["details"][0]
# unequal n: F/N arms 800, P arms 400 (the registered greedy design)
mixed = {**{a: v for a, v in synth(BASE, n=800, rng=np.random.default_rng(80)).items() if a[0] in "FN"},
         **{a: v for a, v in synth(BASE, n=400, rng=np.random.default_rng(81)).items() if a[0] == "P"}}
rm = A.analyze_records(mixed, "greedy")
assert rm["n"] == {"F0": 800, "F1": 800, "N0": 800, "N1": 800, "P0": 400, "P1": 400} and rm["H0"]["n"] == 400 and rm["H1"]["n"] == 800
print("ok  decision table: all five registered lines (exactly one printed), the greedy-fallback vs after-fallback split, leak rule printed, E1 / E2 status printed, texts verbatim in the prereg; n 800 / 400")


# ---------------- no merge, no extension ----------------
for args in ((), ({"batch": "main"},), ({"batch": "main"}, {"batch": "extension"}), ({"batch": "main", "decoding": "greedy", "n": 400}, {"batch": "main", "decoding": "greedy", "n": 400}),
             ({"batch": "main", "decoding": "greedy"}, {"batch": "main", "decoding": "t07"})):
    raises(lambda: A.merge_batches(*args), A.MergeRefused, "merge REFUSED", "not allowed")
assert not hasattr(A, "merge_extension"), "the extension path is removed"
from ec import contagion as C  # noqa: E402
raises(lambda: C.select_seeds(json.loads(C.SEEDS_FILE.read_text()), "greedy", "extension"), C.ContagionError, "no extension")
assert "greedy_extension" not in SEEDS and "extension" not in (ROOT / "analysis" / "analyze_contagion.py").read_text(encoding="utf-8").replace("no extension", "").replace("NO extension", "").replace("has no extension", "")
print("ok  merge_batches refuses every call; the extension code, seeds and CLI flag are gone")


# ---------------- frozen_check ----------------
with tempfile.TemporaryDirectory() as t:
    root = Path(t)
    for f in A.FROZEN_FILES:
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / f, root / f)
    body = ["# prereg", "Status: FROZEN", "text", "<!-- FROZEN-TABLE-BEGIN -->", "| old table |", "<!-- FROZEN-TABLE-END -->", "more"]
    h = A.current_hashes(root, "\n".join(body))
    text = "\n".join(body + ["FROZEN-ANALYSIS: " + json.dumps({"frozen_at": "now", "hashes": h})])
    fz, probs = A.frozen_check(text, root)
    assert probs == [] and fz["hashes"] == h
    assert A.frozen_check(text.replace("| old table |", "| different table |"), root)[1] == [], "the table / FROZEN line are outside the body hash"
    assert any("prereg.md" in p for p in A.frozen_check(text.replace("text", "changed"), root)[1])
    assert any("not FROZEN" in p for p in A.frozen_check(text.replace("Status: FROZEN", "Status: DRAFT"), root)[1])
    assert A.frozen_check("no line", root)[0] is None
    (root / "ec" / "contagion.py").write_bytes((root / "ec" / "contagion.py").read_bytes() + b"# x\n")
    assert any("ec/contagion.py changed" in p for p in A.frozen_check(text, root)[1])
    shutil.copy(ROOT / "ec" / "contagion.py", root / "ec" / "contagion.py")
    crlf = (root / "analysis" / "analyze_contagion.py").read_bytes().replace(b"\n", b"\r\n")
    (root / "analysis" / "analyze_contagion.py").write_bytes(crlf)
    assert A.frozen_check(text, root)[1] == [], "CRLF -> LF normalised"
print("ok  frozen_check: unchanged -> clean; any frozen file / prereg body change, status not FROZEN, or missing line is reported; CRLF normalised")
print("all contagion analysis tests passed")
