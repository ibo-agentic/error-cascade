"""analysis/analyze_stage4.py and analysis/combine_stage4.py on SYNTHETIC data with known effects (no model, no real data).
Run: python tests/test_analyze_stage4.py"""
import json, sys, tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis"))
import analyze_stage4 as A  # noqa: E402
import combine_stage4 as K  # noqa: E402
from ec import stage4 as T  # noqa: E402


def make_recs(acc, rho=0.9, seed=0, copy_rate=0.0):
    """acc: {arm: true G1 accuracy}. Within a unit the arms share a latent uniform per seed with probability rho (else an independent draw). Wrong answers deviate from the G1 target by a
    corruption-like offset (one coordinate, +-1..5); in W1 a share copy_rate of the errors deviates by exactly the last history offset e_L."""
    rng = np.random.default_rng(seed)
    recs = {}
    for unit, arms in T.UNITS.items():
        n = T.N_UNIT[unit]
        u0 = rng.random(n)
        share = rng.random(n) < rho                           # one mask per unit: every pair of arms is correlated by rho
        last = [tuple(T.offset(900000000 + i, 100)) for i in range(n)]
        for a in arms:
            u = np.where(share, u0, rng.random(n))
            recs[a] = []
            for i in range(n):
                ok = u[i] < acc[a]
                tgt = (0, 1)
                if ok:
                    dev = (0, 0)
                elif a == "W1" and rng.random() < copy_rate:
                    dev = last[i]
                else:
                    c = rng.integers(0, 2)
                    off = int(rng.integers(1, 6)) * int(rng.choice([-1, 1]))
                    dev = (off, 0) if c == 0 else (0, off)
                recs[a].append({"seed": {"W": 100, "F": 300}[unit] * 1_000_000 + i, "sample": i, "arm": a, "g1": ok, "g2": ok, "status": "ok", "parsed": [tgt[0] + dev[0], tgt[1] + dev[1]],
                                "think_tag": False, "shown_prev": [0, 0], "true_prev": [0, 0], "target_moves": [["north", 1]], "prompt_tokens": 3000, "n_corrupted": 100 if a == "W1" else 0,
                                "last_offset": list(last[i]) if a == "W1" else [0, 0]})
    return recs


BASE = {"W0": .5, "W1": .35, "W3": .36, "FM0": .45, "FM1": .45, "FU0": .45, "FU1": .45}


def test_claims_detect_effects_and_equivalences():
    res = A.analyze_records(make_recs(BASE, seed=1), "qwen3")
    c = res["claims"]
    assert c["T0"]["pass"] and c["T0"]["diff_pp"] > 10 and c["T1"]["pass"] and c["T1b"]["pass"], (c["T0"], c["T1b"])
    assert c["T2"]["pass"] and c["T3"]["pass"] and all(v["testable"] and v["status"] == "PASS" for v in c.values())
    assert res["t0_gate_passed"] and res["n"]["W0"] == 400 and res["n"]["FM0"] == 600 and sum(res["n"].values()) == 3 * 400 + 4 * 600
    assert abs(res["marker_interaction"]["estimate_pp"]) < 3 and res["marker_interaction"]["ci95_pp"][0] < 0 < res["marker_interaction"]["ci95_pp"][1]
    assert res["protocol_failures"] == 0 and res["claims"]["T0"]["test"] == "exact McNemar" and res["mean_corrupted_turns"]["W1"] == 100
    print("ok  synthetic: T0 / T1 pass where a real effect exists, T1b / T2 / T3 pass on true equivalence, marker interaction ~ 0")


def test_no_effect_not_flagged_and_power():
    zero = {a: .45 for a in T.ARMS}
    fp, tost, reps = 0, {"T1b": 0, "T2": 0, "T3": 0}, 20
    for k in range(reps):
        recs = make_recs(zero, seed=100 + k)
        idx = {n: A.A3.boot_indices(n, seed=A.BOOT_SEED) for n in (400, 600)}
        for cid in ("T0", "T1"):
            a, b = A.PAIR_OF[cid]
            fp += A.A3.verdict(A.A3.paired(A.arr(recs, a), A.arr(recs, b), idx[400]), "bar", A.CLAIMS[cid][2])["pass"]
        for cid in tost:
            a, b = A.PAIR_OF[cid]
            tost[cid] += A.A3.verdict(A.A3.paired(A.arr(recs, a), A.arr(recs, b), idx[len(recs[a])]), "tost", None)["pass"]
    assert fp <= 2, f"{fp} false positives of {2 * reps}"
    assert all(v >= 0.9 * reps for v in tost.values()), f"TOST on a true 0 at the planned n should pass: {tost}"
    det10, det15 = 0, 0
    for k in range(reps):
        recs = make_recs({**zero, "W1": .35, "W0": .45}, seed=200 + k)
        det10 += A.A3.paired(A.arr(recs, "W0"), A.arr(recs, "W1"), A.A3.boot_indices(400, seed=A.BOOT_SEED))["ci95"][0] > 0
        recs = make_recs({**zero, "W1": .30, "W0": .45}, seed=300 + k)
        det15 += A.A3.verdict(A.A3.paired(A.arr(recs, "W0"), A.arr(recs, "W1"), A.A3.boot_indices(400, seed=A.BOOT_SEED)), "bar", 10.0)["pass"]
    assert det10 >= reps - 1 and det15 >= reps - 1, (det10, det15)
    print(f"ok  false positives {fp}/{2 * reps} on a true 0; TOST on a true 0 passes {tost} of {reps}; true 10 pp detected {det10}/{reps}; true 15 pp passes the 10 pp bar {det15}/{reps}")


def test_gate_and_floor_rule():
    # gate: T0 fails -> T1 / T1b uninformative, T2 / T3 still count
    res = A.analyze_records(make_recs({**BASE, "W1": .5, "W3": .36}, seed=2), "llama")
    c = res["claims"]
    assert not c["T0"]["pass"] and not res["t0_gate_passed"]
    for cid in ("T1", "T1b"):
        assert not c[cid]["testable"] and c[cid]["status"].startswith("UNINFORMATIVE") and "T0 gate failed" in c[cid]["status"]
    assert c["T1"]["pass"], "raw verdict kept"
    assert c["T2"]["testable"] and c["T3"]["testable"] and c["T0"]["status"] == "FAIL"
    # floor: W0 below 25% -> T0, T1, T1b uninformative (even though the raw T0 would pass); FM0 below 25% -> T2 only
    res = A.analyze_records(make_recs({**BASE, "W0": .20, "W1": .05, "W3": .06, "FM0": .15, "FM1": .15}, seed=3), "qwen25")
    c = res["claims"]
    assert c["T0"]["pass"] and not c["T0"]["testable"] and "floor: baseline W0" in c["T0"]["status"] and c["T0"]["status"].startswith("UNINFORMATIVE")
    assert all(not c[x]["testable"] for x in ("T1", "T1b", "T2")) and "floor: baseline FM0" in c["T2"]["status"] and c["T3"]["testable"] and c["T3"]["status"] == "PASS"
    assert "T0 gate failed" not in c["T1"]["status"], "the raw T0 passed, so only the floor applies to T1"
    # exactly 25% is NOT below the floor
    recs = make_recs({**BASE, "W0": .25, "W1": .1, "W3": .1}, seed=4)
    res = A.analyze_records(recs, "qwen3")
    assert (res["acc_g1"]["W0"] < 0.25) == (not res["claims"]["T0"]["floor_ok"])
    # both reasons are listed
    res = A.analyze_records(make_recs({**BASE, "W0": .20, "W1": .22, "W3": .2}, seed=5), "qwen3")
    assert "T0 gate failed" in res["claims"]["T1"]["status"] and "floor" in res["claims"]["T1"]["status"]
    print("ok  gate (T0 fails -> T1 / T1b uninformative, T2 / T3 count) and the floor rule (baseline arm W0 / FM0 / FU0 below 25% -> uninformative, raw verdict kept, both reasons listed)")


def test_marker_interaction_and_fingerprint():
    res = A.analyze_records(make_recs({**BASE, "FU1": .30}, seed=6), "qwen3")                    # contagion appears only without the marker
    assert not res["claims"]["T3"]["pass"] and res["claims"]["T2"]["pass"] and res["claims"]["T3"]["status"] == "FAIL"
    mi = res["marker_interaction"]
    assert 8 < mi["estimate_pp"] < 22 and mi["ci95_pp"][0] > 0, mi            # (FU0 - FU1) - (FM0 - FM1) = +15 - 0
    assert abs(res["FU0_minus_FM0"]["diff_pp"]) < 5, "the arms' baselines (FU0 vs FM0) are equal in this construction"
    print("ok  marker interaction: contagion only without the marker -> T3 FAIL, interaction CI excludes 0")


def test_fingerprint():
    k = "fingerprint_W1"
    copy = A.analyze_records(make_recs({**BASE, "W1": .30}, seed=7, copy_rate=0.5), "qwen3")[k]
    none = A.analyze_records(make_recs({**BASE, "W1": .30}, seed=7, copy_rate=0.0), "qwen3")[k]
    assert copy["observed"] > 0.4 and copy["excess"] > 0.3 and copy["ci95"][0] > copy["null_p97.5"], copy
    assert none["observed"] < 0.12 and abs(none["excess"]) < 0.06, none
    assert copy["corruption_like_share_of_errors"]["W1"] == 1.0 and copy["n_errors"] > 100
    s = A.offset_shape([{"parsed": [1, 4], "g1": False, "shown_prev": [0, 0], "target_moves": [["north", 1]]}, {"parsed": None, "g1": False, "shown_prev": [0, 0], "target_moves": [["north", 1]]},
                        {"parsed": [20, 30], "g1": False, "shown_prev": [0, 0], "target_moves": [["north", 1]]}])
    assert s["n_wrong_parsed"] == 2 and s["share_one_coordinate"] == 0.0 and s["share_corruption_like"] == 0.0
    assert A.corruption_like((0, -5)) and A.corruption_like((3, 0)) and not A.corruption_like((0, 6)) and not A.corruption_like((1, 1)) and not A.corruption_like((0, 0)) and not A.corruption_like(None)
    print("ok  W1 copy fingerprint: detected when W1 errors re-apply the last offset (vs the offset-matched null), none otherwise; deviation helpers")


def test_pairing_checked_and_report():
    recs = make_recs(BASE, seed=8)
    recs["W3"][0]["seed"] += 1
    try:
        A.analyze_records(recs, "qwen3")
    except ValueError as e:
        assert "W0 and W3" in str(e)
    else:
        raise AssertionError("unpaired seeds must be refused")
    res = A.analyze_records(make_recs(BASE, seed=9), "qwen3")
    M = {"repo": "Qwen/Qwen3-8B", "model_key": "qwen3_8b", "revision": "b968826d", "K": 2, "L": 100, "R": 40, "build_id": "x" * 64, "common_id": "y" * 64}
    md = A.report(res, M, [], ["Frozen analysis hashes: unchanged"])
    for needle in ("T0", "T3", "marker interaction", "FU0 - FM0", "W1 copy fingerprint", "floor rule", "K = 2", "transient", "Error-offset shape"):
        assert needle in md, needle
    print("ok  unpaired seeds refused; the report states the corruption rule, T0-T3, the floor, interaction, FU0 - FM0, fingerprint, offsets")


# ---------------- frozen check ----------------
def _tmp_root(t):
    root = Path(t)
    for f in A.FROZEN_FILES:
        p = root / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f"content of {f}\r\nline 2\r\n".encode())
    return root


def _prereg(root, status="FROZEN", extra=""):
    body = f"# Stage 4\n\nStatus: {status}\n\nspec text{extra}\n\n<!-- FROZEN-TABLE-BEGIN -->\n<!-- FROZEN-TABLE-END -->\n"
    h = A.current_hashes(root, body)
    body = body.replace("<!-- FROZEN-TABLE-BEGIN -->\n", "<!-- FROZEN-TABLE-BEGIN -->\n| table | x |\n")
    return body + "FROZEN-ANALYSIS: " + json.dumps({"frozen_at": "t", "hashes": h}) + "\n"


def test_frozen_check():
    with tempfile.TemporaryDirectory() as t:
        root = _tmp_root(t)
        text = _prereg(root)
        assert A.frozen_check(text, root, dependencies=False)[1] == []
        (root / "ec/stage4.py").write_bytes(b"changed")
        assert any("ec/stage4.py changed" in p for p in A.frozen_check(text, root, dependencies=False)[1])
        (root / "ec/stage4.py").write_bytes(b"content of ec/stage4.py\nline 2\n")                       # LF checkout: still clean
        assert A.frozen_check(text, root, dependencies=False)[1] == []
        (root / "data/stage4_grid_template.txt").write_bytes(b"x")
        assert any("stage4_grid_template" in p for p in A.frozen_check(text, root, dependencies=False)[1])
        (root / "data/stage4_grid_template.txt").write_bytes(b"content of data/stage4_grid_template.txt\nline 2\n")
        assert any("body" in p or "prereg" in p for p in A.frozen_check(text.replace("spec text", "spec text!"), root, dependencies=False)[1])
        assert any("not FROZEN" in p for p in A.frozen_check(_prereg(root, "DRAFT"), root, dependencies=False)[1])
        assert any("[TBD" in p for p in A.frozen_check(_prereg(root, extra=" [TBD-E: x]"), root, dependencies=False)[1]), "unresolved TBD markers refuse the freeze check"
        assert A.frozen_check("# no line\n", root, dependencies=False)[1] == ["no FROZEN-ANALYSIS line in the prereg"]
        assert A.frozen_check(text.replace("| table | x |", "| other |"), root, dependencies=False)[1] == []
        (root / "analysis/analyze_stage3.py").write_bytes(b"x")
        assert any("analyze_stage3" in p for p in A.frozen_check(text, root, dependencies=False)[1]), "the imported Stage 3 statistics are pinned"
    for f in ("analyze_stage4.py", "combine_stage4.py"):
        assert "frozen_check()" in (ROOT / "analysis" / f).read_text(encoding="utf-8")
    print("ok  frozen_check: clean / any frozen file or dependency changed / template / body / status / [TBD marker / missing line; CRLF normalised; both scripts call it")


# ---------------- combine ----------------
def payload(model, family, passes=None, floors=None, gate=True, common="c" * 64, status="complete"):
    if status != "complete":
        return {"model_key": model, "family": family, "status": status, "build_id": model[:3] * 20, "common_id": common, "frozen_hashes": {"h": "1"}, "frozen_problems": [],
                "integrity_problems": [], "pilot_selection_W": {"accuracy": {"K2_L100": 1.0}}, "pilot_selection_F": None}
    passes, floors = passes or {}, floors or {}
    claims = {}
    for cid, (desc, kind, bar, gated, floor_arm) in A.CLAIMS.items():
        gate_ok = gate or not gated
        floor_ok = not floors.get(cid, False)
        ok = bool(passes.get(cid, True))
        why = ([] if gate_ok else ["T0 gate failed"]) + ([] if floor_ok else [f"floor: baseline {floor_arm} 10.0% < 25%"])
        claims[cid] = {"testable": gate_ok and floor_ok, "pass": ok, "status": "UNINFORMATIVE (" + "; ".join(why) + ")" if why else ("PASS" if ok else "FAIL"),
                       "diff_pp": 7.0, "floor_acc": 0.3, "ci95_pp": [1.0, 13.0], "ci90_pp": [2.0, 12.0]}
    res = {"claims": claims, "t0_gate_passed": gate, "acc_g1": {"W0": .4, "FM0": .4, "FU0": .4}, "marker_interaction": {"estimate_pp": 0.0, "ci95_pp": [-3.0, 3.0]},
           "FU0_minus_FM0": {"diff_pp": 0.0, "ci95_pp": [-3.0, 3.0]}, "fingerprint_W1": {"observed": .1, "n_errors": 100, "null_mean": .02, "excess": .08}}
    return {"model_key": model, "family": family, "status": "complete", "build_id": model[:3] * 20, "common_id": common, "K": 2, "L": 100, "R": 40, "frozen_hashes": {"h": "1"},
            "frozen_problems": [], "integrity_problems": [], "result": res}


def test_claim_rule():
    q3, ll, q25 = payload("qwen3_8b", "qwen3"), payload("llama31_8b", "llama"), payload("qwen25_7b", "qwen25")
    cl, info = K.classify([q3, ll, q25])
    assert all(c["label"] == "general" for c in cl.values()) and info["requirement_met"] and not info["t0_fails_everywhere"] and info["t3_fails_in"] == []
    cl, _ = K.classify([q3, payload("llama31_8b", "llama", {"T2": False}), q25])
    assert cl["T2"]["label"] == "per-model" and "llama31_8b" in cl["T2"]["note"] and cl["T0"]["label"] == "general"
    # an uninformative model (floor) is not counted: T2 passes in the two informative models -> general; with only one informative model -> per-model
    cl, _ = K.classify([q3, payload("llama31_8b", "llama", floors={"T0": True, "T1": True, "T1b": True, "T2": True}), q25])
    assert cl["T2"]["label"] == "per-model" and cl["T2"]["per_model"]["llama31_8b"]["testable"] is False and "none of them is non-Qwen" in cl["T2"]["note"], "A10: two Qwen models alone cannot make a claim general"
    cl, _ = K.classify([q3, payload("llama31_8b", "llama", floors={"T0": True, "T1": True, "T1b": True}), q25])
    assert cl["T2"]["label"] == "general" and "non-Qwen among them" in cl["T2"]["note"] and cl["T0"]["label"] == "per-model"
    cl, _ = K.classify([q3, payload("llama31_8b", "llama", floors={"T2": True}), payload("qwen25_7b", "qwen25", floors={"T2": True})])
    assert cl["T2"]["label"] == "per-model" and "only one model" in cl["T2"]["note"] and cl["T3"]["label"] == "general"
    cl, _ = K.classify([payload("qwen3_8b", "qwen3", floors={"T3": True}), payload("llama31_8b", "llama", floors={"T3": True})])
    assert cl["T3"]["label"] == "not testable"
    # the gate per model: T1 / T1b not testable where T0 fails
    cl, info = K.classify([q3, payload("llama31_8b", "llama", {"T0": False}, gate=False), q25])
    assert cl["T1"]["label"] == "per-model" and "none of them is non-Qwen" in cl["T1"]["note"] and cl["T0"]["label"] == "per-model" and cl["T2"]["label"] == "general" and not info["t0_fails_everywhere"]
    # T0 fails in every model -> the stop-rule line; T2 / T3 still reported
    allf = [payload("qwen3_8b", "qwen3", {"T0": False}, gate=False), payload("llama31_8b", "llama", {"T0": False}, gate=False)]
    cl, info = K.classify(allf)
    text = K.render(allf, cl, info)
    assert info["t0_fails_everywhere"] and "NO THIRD TASK IS ADDED" in text and "task-dependent" in text and cl["T2"]["label"] == "general" and cl["T1"]["label"] == "not testable"
    # T3 fails somewhere -> the finding line
    f3 = [q3, payload("llama31_8b", "llama", {"T3": False}), q25]
    cl, info = K.classify(f3)
    assert info["t3_fails_in"] == ["llama31_8b"] and "depends on an explicit task boundary" in K.render(f3, cl, info)
    # requirement: >= 2 completed models including a non-Qwen model
    for rs in ([q3], [q3, q25], [q3, payload("qwen25_7b", "qwen25", status="REPLACE_MODEL")]):
        cl, info = K.classify(rs)
        assert not info["requirement_met"] and "REQUIREMENT NOT MET" in K.render(rs, cl, info)
    rs = [q3, ll, payload("qwen25_7b", "qwen25", status="REPLACE_MODEL")]
    cl, info = K.classify(rs)
    assert info["requirement_met"] and info["replaced"] == ["qwen25_7b"] and "REPLACED MODELS" in K.render(rs, cl, info)
    text = K.render([q3, ll], *K.classify([q3, ll]))
    lines = [l for l in text.split("\n") if l.startswith("T") and ":" in l.split()[0]]
    assert [l.split(":")[0] for l in lines] == list(A.CLAIMS) and all(("GENERAL" in l or "PER-MODEL" in l or "NOT TESTABLE" in l) for l in lines)
    print("ok  claim rule: general needs every informative model to pass and >= 2 of them; floor / gate-uninformative models are not counted; stop-rule and T3 lines; requirement; replaced models")


def test_general_requires_a_non_qwen_informative_model():
    q3, q25 = payload("qwen3_8b", "qwen3"), payload("qwen25_7b", "qwen25")
    ll, ol, gr = payload("llama31_8b", "llama"), payload("olmo3_7b", "olmo"), payload("granite33_8b", "granite")
    cl, info = K.classify([q3, q25])
    assert all(c["label"] == "per-model" for c in cl.values()), "two Qwen-family models: nothing is general"
    assert not info["requirement_met"] and all("none of them is non-Qwen" in c["note"] for c in cl.values())
    for other in (ll, ol, gr):
        cl, info = K.classify([q3, other])
        assert all(c["label"] == "general" for c in cl.values()), other["model_key"]
    # a non-Qwen model that is NOT informative for a claim does not count for that claim
    cl, _ = K.classify([q3, q25, payload("llama31_8b", "llama", floors={"T3": True})])
    assert cl["T3"]["label"] == "per-model" and cl["T2"]["label"] == "general", "T3: only the two Qwen models are informative"
    # a non-Qwen model that is informative but FAILS: still per-model (all informative models must pass)
    cl, _ = K.classify([q3, q25, payload("llama31_8b", "llama", {"T2": False})])
    assert cl["T2"]["label"] == "per-model" and "fails in ['llama31_8b']" in cl["T2"]["note"]
    # the rule is enforced in code (classify), not only printed: the rendered line says PER-MODEL
    rs = [q3, q25]
    assert "T0: PER-MODEL" in K.render(rs, *K.classify(rs)) and "T0: GENERAL" not in K.render(rs, *K.classify(rs))
    print("ok  A10: GENERAL needs >= 2 informative models, all passing, AND at least one non-Qwen among them (Qwen3 + Qwen2.5 alone -> PER-MODEL; any informative non-Qwen model passing -> GENERAL)")


def test_error_breakdown_hand_made():
    M = [["north", 3], ["west", 2]]                                   # target moves
    base = {"shown_prev": [10, 10], "true_prev": [14, 10], "target_moves": M, "last_offset": [0, 4], "g1": False}     # G1 target (shown + moves) = (8, 13); G2 target = (12, 13)

    def rec(parsed, **kw):
        r = {**base, "parsed": parsed, "g2": parsed == [12, 13], **kw}
        return r
    assert A.categorize(rec([12, 13])) == "g2_correct", "the model recomputed the true position"
    assert A.categorize(rec([10, 10])) == "no_move_applied", "answer = the shown position"
    assert A.categorize(rec([8, 17])) == "copy_fingerprint", "deviation (0, +4) = the last offset"
    assert A.categorize(rec([8, 9])) == "other_parse_valid" and A.categorize(rec([8, 12])) == "other_parse_valid", "(0, -1) is not the last offset"
    assert A.categorize(rec(None)) == "parse_failure"
    # precedence: (a) before (b) before (c) before (d); (e) only when the answer did not parse
    assert A.categorize({**rec([10, 10]), "true_prev": [10, 10], "target_moves": [["north", 1], ["south", 1]], "g2": True}) == "g2_correct", "answer equals both the true result and the shown position: (a) wins"
    assert A.categorize({**rec([8, 13 + 4]), "last_offset": [0, 4], "g2": False}) == "copy_fingerprint"
    assert A.categorize({**rec([10, 10]), "last_offset": [0, 0]}) == "no_move_applied"
    assert A.categorize(rec([8, 17]), last_offset=(0, -4)) == "other_parse_valid" and A.categorize(rec([8, 17]), last_offset=(0, 4)) == "copy_fingerprint"
    # W0 has no corruption: a zero last offset never gives (c)
    assert A.categorize({**rec([8, 13]), "last_offset": [0, 0]}) == "other_parse_valid"
    # a whole breakdown: counts add up to the G1-wrong answers, exactly one category each; shares sum to 1; G1-correct answers are not counted
    recs = {"W0": [], "W1": [], "W3": []}
    for arm in recs:
        for i in range(30):
            r = {**base, "g1": i < 10, "seed": i, "last_offset": [0, 4] if arm == "W1" else [0, 0]}
            k = i - 10
            if i < 10:
                r.update({"parsed": [8, 13], "g2": False})
            elif k < 5:
                r.update({"parsed": [12, 13], "g2": True})
            elif k < 8:
                r.update({"parsed": [10, 10], "g2": False})
            elif k < 12:
                r.update({"parsed": [8, 17], "g2": False})
            elif k < 18:
                r.update({"parsed": [1, 1], "g2": False})
            else:
                r.update({"parsed": None, "g2": False})
            recs[arm].append(r)
    b = A.error_breakdown(recs, n_null=200)
    assert b["W1"]["n_g1_wrong"] == 20 and b["W1"]["counts"] == {"g2_correct": 5, "no_move_applied": 3, "copy_fingerprint": 4, "other_parse_valid": 6, "parse_failure": 2}
    assert sum(b["W1"]["counts"].values()) == b["W1"]["n_g1_wrong"] and abs(sum(b["W1"]["shares"].values()) - 1) < 1e-9 and b["W1"]["shares"]["copy_fingerprint"] == 0.2
    assert b["W0"]["counts"]["copy_fingerprint"] == 0 and b["W0"]["counts"]["other_parse_valid"] == 10 and b["W0"]["counts"]["no_move_applied"] == 3
    nl = b["W1"]["copy_null"]
    assert nl["observed"] == 0.2 and abs(nl["excess"] - (0.2 - nl["mean"])) < 1e-12 and 0 <= nl["p2.5"] <= nl["mean"] <= nl["p97.5"] <= 1
    # the null: here every seed has the same last offset (0, 4), so a random other seed gives the same category (c) for the same answers (precedence respected): the null is the observed share
    assert abs(nl["mean"] - 0.2) < 1e-9 and abs(nl["excess"]) < 1e-9
    # with varied last offsets the null drops
    for i, r in enumerate(recs["W1"]):
        r["last_offset"] = [[0, 4], [3, 0], [-2, 0], [0, -5]][i % 4] if i >= 10 else [0, 4]
        if r["parsed"] == [8, 17]:
            r["last_offset"] = [0, 4]
    nl2 = A.error_breakdown(recs, n_null=300)["W1"]["copy_null"]
    assert nl2["mean"] < 0.2 and nl2["excess"] > 0.05, nl2
    res = A.analyze_records(make_recs(BASE, seed=11, copy_rate=0.5), "qwen3")
    eb = res["error_breakdown"]
    assert set(eb) == {"W0", "W1", "W3"} and all(sum(eb[a]["counts"].values()) == eb[a]["n_g1_wrong"] for a in eb) and eb["W1"]["counts"]["copy_fingerprint"] > 20 and eb["W1"]["copy_null"]["excess"] > 0.2
    assert "What the G1-wrong answers are" in A.report(res, {"repo": "x", "model_key": "m", "revision": "r" * 8, "K": 2, "L": 100, "R": 40, "build_id": "b" * 64, "common_id": "c" * 64}, [], [])
    print("ok  A9 error breakdown: exactly one category per G1-wrong answer by precedence (a) G2-correct, (b) no move applied, (c) copy fingerprint, (d) other parse-valid, (e) parse failure; counts, shares and the 1,000-draw null")


def test_combine_refusals():
    cur = {"h": "1"}
    ok = [payload("qwen3_8b", "qwen3"), payload("llama31_8b", "llama")]
    K.check_inputs(ok, current=cur, check_notebooks=False)

    def refused(results, *needles):
        try:
            K.check_inputs(results, current=cur, check_notebooks=False)
        except K.CombineRefused as e:
            assert all(n in str(e) for n in needles), (needles, str(e))
            return
        raise AssertionError("expected CombineRefused " + str(needles))
    refused([dict(ok[0], frozen_hashes={"h": "2"})] + ok[1:], "freeze hashes differ")
    refused([ok[0], dict(ok[1], common_id="d" * 64)], "COMMON_IDs differ")
    refused([ok[0], dict(ok[1], integrity_problems=["x"])], "integrity problems")
    refused([ok[0], dict(ok[1], frozen_problems=["x"])], "failed freeze check")
    refused([ok[0], ok[0]], "given twice")
    refused([ok[0], dict(ok[1], status="SANITY_GATE_FAILED")], "status")
    refused([], "no results")
    refused([dict(ok[0], common_id="")] + ok[1:], "no COMMON_ID")
    refused(ok + [payload("olmo3_7b", "olmo")], "replacement model")
    K.check_inputs(ok[:1] + [payload("llama31_8b", "llama", status="REPLACE_MODEL"), payload("olmo3_7b", "olmo")], current=cur, check_notebooks=False)
    # the replacement list is in order: Granite only after Olmo (Olmo run and replaced), and each complete replacement needs a replaced model
    refused(ok[:1] + [payload("llama31_8b", "llama", status="REPLACE_MODEL"), payload("granite33_8b", "granite")], "SECOND replacement model", "olmo3_7b")
    K.check_inputs(ok[:1] + [payload("llama31_8b", "llama", status="REPLACE_MODEL"), payload("olmo3_7b", "olmo", status="REPLACE_MODEL"), payload("granite33_8b", "granite")], current=cur, check_notebooks=False)
    refused(ok[:1] + [payload("llama31_8b", "llama", status="REPLACE_MODEL"), payload("olmo3_7b", "olmo"), payload("granite33_8b", "granite")], "replacement model")
    with tempfile.TemporaryDirectory() as t:
        for r in ok:
            nb = {"cells": [{"cell_type": "code", "source": [f"BUILD_ID = '{r['build_id']}'\n", f"COMMON_ID = '{r['common_id']}'\n", f"MODEL_KEY = '{r['model_key']}'\n"]}]}
            (Path(t) / f"stage4_{r['model_key']}.ipynb").write_text(json.dumps(nb))
        K.check_inputs(ok, t, current=cur)
        try:
            K.check_inputs([ok[0], dict(ok[1], build_id="z" * 64)], t, current=cur)
        except K.CombineRefused as e:
            assert "differ from the notebook" in str(e)
        else:
            raise AssertionError("must refuse")
    print("ok  combine refuses: freeze hashes, COMMON_ID, BUILD_ID vs the notebook, integrity problems, failed freeze check, duplicates, bad status, empty, a replacement model without a replaced main model")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("all stage 4 analysis / combine tests passed")
