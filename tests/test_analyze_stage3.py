"""analysis/analyze_stage3.py and analysis/combine_stage3.py on SYNTHETIC data with known effects (no model, no real data).
Run: python tests/test_analyze_stage3.py"""
import json, sys, tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis"))
import analyze_stage3 as A  # noqa: E402
import combine_stage3 as K  # noqa: E402
from ec import stage3 as T  # noqa: E402
from ec.task import load_dictionary  # noqa: E402

D = load_dictionary()
WORDS = sorted(D)


def make_recs(acc, rho=0.9, seed=0, copy_rate=0.0, family="qwen3"):
    """acc: {arm: true G1 accuracy}. Within a unit the arms share a latent uniform per seed with probability rho (else an independent draw), so pairs are correlated
    like real paired arms. copy_rate: in Nin1, that share of answers is the running total + the corrupted value shown for the target word (when it is wrong)."""
    rng = np.random.default_rng(seed)
    recs = {}
    for unit, arms in T.UNITS.items():
        n = T.N_UNIT[unit]
        u0 = rng.random(n)
        base = {a: [] for a in arms}
        for a in arms:
            share = rng.random(n) < rho
            u = np.where(share, u0, rng.random(n))
            recs[a] = []
            for i in range(n):
                ok = u[i] < acc[a]
                prev, v = int(rng.integers(-500, 500)), int(rng.integers(-99, 100))
                words = [WORDS[j] for j in rng.integers(0, len(WORDS), 80)]
                key = WORDS[int(rng.integers(0, len(WORDS)))]
                if unit == "Nin":
                    words[int(rng.integers(0, 80))] = key
                off = rng.integers(1, 11, 80) * rng.choice([-1, 1], 80)
                bad = [int(x) for x in off + np.array([D[w] for w in words])]
                own = [t for t, w in enumerate(words) if w == key]
                if ok:
                    parsed = prev + v
                elif a == "Nin1" and own and rng.random() < copy_rate:
                    parsed = prev + bad[own[0]]
                else:
                    parsed = prev + v + int(rng.integers(1, 30)) * int(rng.choice([-1, 1]))
                good = [D[w] for w in words]
                recs[a].append({"seed": 900000000 + i if unit != "Nin" else 910000000 + i, "sample": i, "arm": a, "g1": bool(parsed == prev + v), "g2": bool(parsed == prev + v),
                                "status": "int", "parsed": parsed, "think_tag": False, "shown_prev": prev, "value": v, "prompt_tokens": 3000 + int(rng.integers(-5, 5)),
                                "n_noisy_turns": 0 if a in ("A0", "A0u") else 90, "keys": [WORDS[0]] * 5 + [key], "source_words": words,
                                "source_shown": bad if a.endswith("1") else good})
        # a pair shares its seeds (seed lists are per unit)
        for a in arms:
            for i, r in enumerate(recs[a]):
                r["seed"] = {"A": 100, "Au": 200, "F": 300, "Nin": 400, "Nout": 500}[unit] * 1_000_000 + i
    return recs


BASE = {"A0": .5, "A1": .35, "A2": .43, "A3": .36, "A0u": .55, "A1u": .45, "F0": .45, "F1": .45, "Nin0": .6, "Nin1": .3, "Nout0": .4, "Nout1": .4}


def test_claims_detect_effects_and_equivalences():
    res = A.analyze_records(make_recs(BASE, seed=1), "qwen3", D)
    c = res["claims"]
    assert c["S0"]["pass"] and c["S0"]["diff_pp"] > 10                   # A0 - A1 = 15 pp
    assert c["S1"]["pass"]                                               # A0 - A3 = 14 pp
    assert c["S1b"]["pass"], c["S1b"]                                    # A3 - A1 ~ +1 pp inside +-5
    assert c["S2"]["pass"]                                               # 10 pp >= 5 bar
    assert c["S3"]["pass"] and c["S6"]["pass"], (c["S3"], c["S6"])       # true 0
    assert c["S4"]["pass"] and c["S4"]["design"] == "unpaired" and c["S4"]["test"] == "Fisher exact"     # Nin0 - Nout0 = 20 pp
    assert c["S5"]["pass"]                                               # Nin0 - Nin1 = 30 pp
    assert all(v["testable"] for v in c.values()) and res["s0_gate_passed"]
    assert c["S0"]["design"] == "paired" and c["S0"]["test"] == "exact McNemar"
    assert abs(res["A2_dose"]["diff_pp"] - 7) < 5 and "ci95_pp" in res["A2_dose"]
    assert res["protocol_failures"] == 0 and res["n"]["F0"] == 600 and res["n"]["Nin0"] == 400 and res["n"]["A0u"] == 400
    print("ok  synthetic: S0-S6 pass where a real effect / equivalence exists; S4 is unpaired (Fisher); A2 dose reported")


def test_no_effect_not_flagged_and_power():
    zero = {a: .45 for a in T.ARMS}
    rng_fp, pass_tost = 0, {"S1b": 0, "S3": 0, "S6": 0}
    reps = 20
    for k in range(reps):
        recs = make_recs(zero, seed=100 + k)
        idx = {n: A.boot_indices(n) for n in (400, 600)}
        for cid in ("S0", "S1", "S2", "S5"):                                        # bar claims on a true 0
            a, b = A.PAIR_OF[cid]
            r = A.verdict(A.paired(A.arr(recs, a), A.arr(recs, b), idx[len(recs[a])]), "bar", A.CLAIMS[cid][2])
            rng_fp += r["pass"]
        r = A.verdict(A.unpaired(A.arr(recs, "Nin0"), A.arr(recs, "Nout0")), "bar", 10.0)
        rng_fp += r["pass"]
        for cid in pass_tost:
            a, b = A.PAIR_OF[cid]
            r = A.verdict(A.paired(A.arr(recs, a), A.arr(recs, b), idx[len(recs[a])]), "tost", None)
            pass_tost[cid] += r["pass"]
    assert rng_fp <= 2, f"{rng_fp} false positives of {reps * 5} bar tests on a true 0"
    assert all(v >= 0.9 * reps for v in pass_tost.values()), f"TOST on a true 0 at the planned n should pass: {pass_tost}"
    det10, det_bar = 0, 0
    for k in range(reps):
        recs = make_recs({**zero, "A1": .35, "Nin1": .35, "Nin0": .45}, seed=200 + k)              # true 10 pp for S0, S5
        for cid, bar in (("S0", 10.0), ("S5", 10.0)):
            a, b = A.PAIR_OF[cid]
            r = A.verdict(A.paired(A.arr(recs, a), A.arr(recs, b), A.boot_indices(len(recs[a]))), "bar", bar)
            det10 += r["ci95"][0] > 0
        recs = make_recs({**zero, "A1": .30, "Nin1": .30, "Nin0": .45}, seed=300 + k)              # true 15 pp: the 10 pp bar is passed
        for cid in ("S0", "S5"):
            a, b = A.PAIR_OF[cid]
            det_bar += A.verdict(A.paired(A.arr(recs, a), A.arr(recs, b), A.boot_indices(len(recs[a]))), "bar", 10.0)["pass"]
    assert det10 >= 2 * reps - 1, f"a true 10 pp effect should be detected (CI lower > 0): {det10} of {2 * reps}"
    assert det_bar >= 2 * reps - 1, det_bar
    print(f"ok  false positives {rng_fp}/{reps * 5} on a true 0; TOST passes on a true 0 at the planned n {pass_tost} of {reps}; true 10 pp detected {det10}/{2 * reps}, true 15 pp passes the bar {det_bar}/{2 * reps}")


def test_gate():
    acc = {**BASE, "A1": .5, "A3": .36, "A1u": .55}                                  # S0: A0 - A1 = 0 -> gate fails; S1 / S2 would 'pass' on raw numbers
    res = A.analyze_records(make_recs(acc, seed=2), "llama", D)
    c = res["claims"]
    assert not c["S0"]["pass"] and not res["s0_gate_passed"]
    for cid in ("S1", "S1b", "S2"):
        assert not c[cid]["testable"] and c[cid]["status"].startswith("UNINFORMATIVE"), c[cid]
    for cid in ("S3", "S4", "S5", "S6"):
        assert c[cid]["testable"] and c[cid]["status"] in ("PASS", "FAIL"), "S3-S6 still count when S0 fails"
    assert c["S1"]["pass"], "the raw verdict is kept for the record"
    assert res["protocol_failures"] is None, "think tags are a protocol check for Qwen3 only"
    print("ok  S0 gate: S1 / S1b / S2 uninformative when S0 fails (raw verdict kept), S3-S6 still testable")


def test_fingerprint():
    res_copy = A.analyze_records(make_recs({**BASE, "Nin1": .3}, seed=3, copy_rate=0.5), "qwen3", D)["fingerprint_Nin"]
    res_none = A.analyze_records(make_recs({**BASE, "Nin1": .3}, seed=3, copy_rate=0.0), "qwen3", D)["fingerprint_Nin"]
    k = "Nin1|all answers|total"
    assert res_copy[k]["observed"] > 0.25 and res_copy[k]["excess_off_ci95"][0] > 0.15 and res_copy[k]["excess_spec_ci95"][0] > 0.15, res_copy[k]
    assert res_copy["Nin0|all answers|total"]["observed"] < 0.05, "the Nin0 baseline shows no copying"
    assert res_copy["drop_explained"]["share"] > 0.3
    assert res_none[k]["observed"] < 0.03 and abs(res_none[k]["excess_off"]) < 0.03 and res_none[k]["excess_off_ci95"][0] <= 0.02, res_none[k]
    print("ok  copy fingerprint: detected when Nin1 copies the corrupted value (vs offset null and spec null), none otherwise; N0 baseline ~0")


def test_pairing_checked_and_report():
    recs = make_recs(BASE, seed=4)
    recs["A3"][0]["seed"] += 1
    try:
        A.analyze_records(recs, "qwen3", D)
    except ValueError as e:
        assert "A0 and A3" in str(e)
    else:
        raise AssertionError("unpaired seeds must be refused")
    recs = make_recs(BASE, seed=5)
    res = A.analyze_records(recs, "qwen3", D)
    M = {"repo": "Qwen/Qwen3-8B", "model_key": "qwen3_8b", "revision": "b968826d", "L": 100, "R": 20, "headroom_marginal_L": False, "headroom_marginal_R": True,
         "build_id": "x" * 64, "common_id": "y" * 64}
    md = A.report(res, M, [], ["Frozen analysis hashes: unchanged"])
    assert "S0" in md and "S6" in md and "A2 dose" in md and "How A3 was built" in md and "draw-for-draw" in md and "MARGINAL" not in md and "headroom marginal" in md
    assert "reset to the true running totals" in md and "Nin copy fingerprint" in md and "Error-offset shape" in md
    print("ok  unpaired seeds refused; the report states how A3 was built, S0-S6, dose, fingerprint, offsets")


# ---------------- frozen check ----------------
def _tmp_root(t):
    root = Path(t)
    for f in A.FROZEN_FILES:
        p = root / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f"content of {f}\r\nline 2\r\n".encode())
    return root


def _prereg(root, status="FROZEN"):
    body = f"# Stage 3\n\nStatus: {status}\n\nspec text\n\n<!-- FROZEN-TABLE-BEGIN -->\n<!-- FROZEN-TABLE-END -->\n"
    h = A.current_hashes(root, body)
    body = body.replace("<!-- FROZEN-TABLE-BEGIN -->\n", "<!-- FROZEN-TABLE-BEGIN -->\n| table | x |\n")
    return body + "FROZEN-ANALYSIS: " + json.dumps({"frozen_at": "t", "hashes": h}) + "\n"


def test_frozen_check():
    with tempfile.TemporaryDirectory() as t:
        root = _tmp_root(t)
        text = _prereg(root)
        fz, probs = A.frozen_check(text, root, dependencies=False)
        assert probs == [], probs
        (root / "ec/stage3.py").write_bytes(b"changed")
        assert any("ec/stage3.py changed" in p for p in A.frozen_check(text, root, dependencies=False)[1])
        (root / "ec/stage3.py").write_bytes(b"content of ec/stage3.py\nline 2\n")                       # LF checkout of the same file: still clean (CRLF normalised)
        assert A.frozen_check(text, root, dependencies=False)[1] == []
        assert any("body" in p or "prereg" in p for p in A.frozen_check(text.replace("spec text", "spec text!"), root, dependencies=False)[1])
        assert any("not FROZEN" in p for p in A.frozen_check(_prereg(root, "DRAFT"), root, dependencies=False)[1])
        assert A.frozen_check("# no line\n", root, dependencies=False)[1] == ["no FROZEN-ANALYSIS line in the prereg"]
        assert A.frozen_check(text.replace("| table | x |", "| other table |"), root, dependencies=False)[1] == [], "the table itself is not part of the body hash"
        (root / "data/contagion_seeds.json").write_bytes(b"x")
        assert any("contagion_seeds" in p for p in A.frozen_check(text, root, dependencies=False)[1]), "reused frozen dependencies are pinned too"
    # both scripts run it first
    for f in ("analyze_stage3.py", "combine_stage3.py"):
        src = (ROOT / "analysis" / f).read_text(encoding="utf-8")
        assert "frozen_check()" in src and src.index("frozen_check()") < src.index("check_inputs(results") if f.startswith("combine") else "frozen_check()" in src
    print("ok  frozen_check: clean / any frozen file or dependency changed / body changed / status / missing line; CRLF normalised; both scripts call it")


# ---------------- combine ----------------
def payload(model, family, passes, gate=True, common="c" * 64, build=None):
    claims = {}
    for cid, (desc, kind, bar, gated) in A.CLAIMS.items():
        testable = gate or not gated
        ok = bool(passes.get(cid, False))
        claims[cid] = {"testable": testable, "pass": ok, "status": ("PASS" if ok else "FAIL") if testable else "UNINFORMATIVE (S0 gate failed: reported, no claim)",
                       "diff_pp": 7.0, "ci95_pp": [1.0, 13.0], "ci90_pp": [2.0, 12.0]}
    fp = {"Nin1|all answers|total": {"observed": .1, "excess_off": .05}, "Nin0|all answers|total": {"observed": .01}, "drop_explained": {"share": .3}}
    return {"model_key": model, "family": family, "build_id": build or model[:3] * 20, "common_id": common, "L": 100, "R": 20, "headroom_marginal_L": False,
            "headroom_marginal_R": False, "frozen_hashes": {"h": "1"}, "frozen_problems": [], "integrity_problems": [],
            "result": {"claims": claims, "s0_gate_passed": gate, "fingerprint_Nin": fp, "A2_dose": {"diff_pp": 5.0, "ci95_pp": [1.0, 9.0]}}}


ALL = {cid: True for cid in A.CLAIMS}


def test_claim_rule():
    q3, ll, q25 = payload("qwen3_8b", "qwen3", ALL), payload("llama31_8b", "llama", ALL), payload("qwen25_7b", "qwen25", ALL)
    cl, qs, nq = K.classify([q3, ll, q25])
    assert all(c["label"] == "general" for c in cl.values()) and not qs and nq == ["llama31_8b"]
    # a claim failing in one model -> per-model (with the failure shown)
    cl, _, _ = K.classify([q3, payload("llama31_8b", "llama", {**ALL, "S3": False}), q25])
    assert cl["S3"]["label"] == "per-model" and "llama31_8b" in cl["S3"]["note"] and cl["S0"]["label"] == "general"
    # S0 fails in the non-Qwen model: its S1/S1b/S2 are not testable there; they stay general if they pass in the remaining models (>= 2)
    cl, qs, _ = K.classify([q3, payload("llama31_8b", "llama", {**ALL, "S0": False}, gate=False), q25])
    assert cl["S1"]["label"] == "general" and cl["S2"]["label"] == "general" and cl["S0"]["label"] == "per-model" and cl["S3"]["label"] == "general"
    assert qs is True, "S0 failed in every non-Qwen model"
    assert cl["S1"]["per_model"]["llama31_8b"]["testable"] is False
    # only one model testable and passing -> per-model (cannot be general)
    cl, _, _ = K.classify([q3, payload("llama31_8b", "llama", ALL, gate=False), payload("qwen25_7b", "qwen25", ALL, gate=False)])
    assert cl["S1"]["label"] == "per-model" and "only one model" in cl["S1"]["note"] and cl["S3"]["label"] == "general"
    # S0 fails everywhere -> S1 / S1b / S2 not testable
    cl, qs, _ = K.classify([payload("qwen3_8b", "qwen3", {}, gate=False), payload("olmo3_7b", "olmo", {}, gate=False)])
    assert all(cl[c]["label"] == "not testable" for c in ("S1", "S1b", "S2")) and cl["S0"]["label"] == "per-model" and qs
    # a Qwen2.5 model with a failed S0 does not make the effect 'Qwen-specific' on its own (it is Qwen family); Llama passing -> not Qwen-specific
    _, qs, _ = K.classify([payload("qwen3_8b", "qwen3", ALL), payload("qwen25_7b", "qwen25", {**ALL, "S0": False}, gate=False), payload("llama31_8b", "llama", ALL)])
    assert qs is False
    text = K.render([q3, ll], *K.classify([q3, ll]))
    lines = [l for l in text.split("\n") if l.startswith("S") and ":" in l.split()[0]]
    assert [l.split(":")[0] for l in lines] == list(A.CLAIMS) and all(("GENERAL" in l or "PER-MODEL" in l or "NOT TESTABLE" in l) for l in lines[:8]), lines
    assert "Per-model results" in text and "Nin copy fingerprint" in text
    assert "MISSING" in K.render([q3], *K.classify([q3]))
    assert "Qwen-specific" in K.render([payload("qwen3_8b", "qwen3", ALL), payload("olmo3_7b", "olmo", {}, gate=False)], *K.classify([payload("qwen3_8b", "qwen3", ALL), payload("olmo3_7b", "olmo", {}, gate=False)]))
    print("ok  claim rule: general / per-model / not testable, the S0 gate per model, Qwen-specific note, one line per claim")


def test_combine_refusals():
    cur = {"h": "1"}
    ok = [payload("qwen3_8b", "qwen3", ALL), payload("llama31_8b", "llama", ALL)]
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
    refused([], "no results")
    refused([dict(ok[0], common_id="")] + ok[1:], "no COMMON_ID")
    # BUILD_ID / COMMON_ID are checked against the model's notebook
    with tempfile.TemporaryDirectory() as t:
        for r in ok:
            nb = {"cells": [{"cell_type": "code", "source": [f"BUILD_ID = '{r['build_id']}'\n", f"COMMON_ID = '{r['common_id']}'\n", f"MODEL_KEY = '{r['model_key']}'\n", "PART = 'all'\n"]}]}
            (Path(t) / f"stage3_{r['model_key']}.ipynb").write_text(json.dumps(nb))
        K.check_inputs(ok, t, current=cur)
        for bad, needle in ((dict(ok[1], build_id="z" * 64), "differ from the notebook"), (dict(ok[1], common_id="e" * 64), "differ from the notebook")):
            try:
                K.check_inputs([ok[0], bad], t, current=cur)
            except K.CombineRefused as e:
                assert needle in str(e) or "COMMON_IDs differ" in str(e), str(e)
            else:
                raise AssertionError("must refuse")
    print("ok  combine refuses: freeze hashes, COMMON_ID mismatch, BUILD_ID / COMMON_ID vs the notebook, integrity problems, failed freeze check, duplicates, empty")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("all stage 3 analysis / combine tests passed")
