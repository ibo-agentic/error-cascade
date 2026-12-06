"""analysis/analyze_stage5.py on synthetic records built with the REAL Stage 4 / 5 builders and grading (nested correct sets give exact paired differences): U0 (bar) and U1 (TOST) verdicts, the 25%
floor rule, U1 NOT gated by U0, the pairing statement and the section-5 wording, the reported-only items (FU0 - FU1, the A9 five-category breakdown for W0 and W1 with its null, the W1 copy
fingerprint, parse failures, token counts), frozen_check() behaviour, loading / tamper detection / regrading, the NOT TESTABLE and gate-failed paths, and the end-to-end analysis of a mock run's output
(the mock model of tests/test_stage5.py). No combiner exists on purpose. Run: python tests/test_analyze_stage5.py"""
import json, sys, tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis")); sys.path.insert(0, str(ROOT / "tests"))
import analyze_stage5 as A  # noqa: E402
import analyze_stage4 as A4  # noqa: E402
import test_stage5 as TS  # noqa: E402  (the mock model, run_main_mock, helpers; importing runs no test)
from ec import gpu as G, stage4 as T4, stage5 as T  # noqa: E402

MOD, D = TS.MOD, TS.D
K, L, R = 2, 30, 10


def make_recs(n, k_w0, k_w1, k_fu0, k_fu1, wrong=None, seed0=0):
    """Real builder records for n seeds with graded answers: arm X is G1-correct on seeds i < k_X (nested sets). `wrong(arm, i, rec)` -> raw text for a G1-wrong answer (default: x + 1)."""
    seeds_w = list(range(900_000_000 + seed0, 900_000_000 + seed0 + n))
    seeds_f = list(range(901_000_000 + seed0, 901_000_000 + seed0 + n))
    data = T.build_main(MOD, D, K, L, R, {"W": seeds_w, "F": seeds_f})
    ks = {"W0": k_w0, "W1": k_w1, "FU0": k_fu0, "FU1": k_fu1}
    recs = {}
    for a, d in data.items():
        rows = []
        for i, r in enumerate(d["recs"]):
            tgt = T4.apply_moves(tuple(r["shown_prev"]), [tuple(m) for m in r["target_moves"]])
            text = f"<answer>{tgt[0]}, {tgt[1]}</answer>" if i < ks[a] else (wrong(a, i, r) if wrong and a[0] == "W" else f"<answer>{tgt[0] + 1}, {tgt[1]}</answer>")
            r = dict(r)
            r.update(T4.grade_record(r, text))
            r.update({"n_out_tokens": 7, "finish": "stop", "prompt_tokens": 3000 + i, "engine": None, "decoding": "greedy", "batch": "main"})
            rows.append(r)
        recs[a] = rows
    return recs


def test_u0_and_u1_verdicts():
    # U0 passes (60% vs 40%: +20 pp), U1 passes (identical arms: diff 0, 90% CI [0, 0] inside +-5): the pairing statement may be made
    res = A.analyze_records(make_recs(200, 120, 80, 100, 100))
    c0, c1 = res["claims"]["U0"], res["claims"]["U1"]
    assert c0["status"] == "PASS" and abs(c0["diff_pp"] - 20.0) < 1e-9 and c0["ci95_pp"][0] > 0 and c0["kind"] == "bar" and c0["bar_pp"] == 10.0 and c0["arms"] == ["W0", "W1"]
    assert c1["status"] == "PASS" and c1["diff_pp"] == 0.0 and c1["kind"] == "tost" and c1["arms"] == ["FU0", "FU1"] and c1["ci90_pp"] == [0.0, 0.0]
    assert any("MAY BE MADE" in l for l in res["paper_claims"]) and any("the cross-task null also holds for a 14B model (4-bit)" in l for l in res["paper_claims"])
    # the bar needs BOTH the 10 pp and a lower CI bound above 0: 9 pp fails even with a CI above 0; exactly 10 pp with a CI above 0 passes
    res = A.analyze_records(make_recs(400, 200, 164, 100, 100))                       # +9.0 pp
    assert res["claims"]["U0"]["status"] == "FAIL" and res["claims"]["U0"]["ci95_pp"][0] > 0 and abs(res["claims"]["U0"]["diff_pp"] - 9.0) < 1e-9
    assert any("within-task harm below our bar at 14B (4-bit)" in l and "95% CI" in l for l in res["paper_claims"])
    res = A.analyze_records(make_recs(400, 200, 160, 100, 100))                       # +10.0 pp
    assert res["claims"]["U0"]["status"] == "PASS" and abs(res["claims"]["U0"]["diff_pp"] - 10.0) < 1e-9
    # a large W0 - W1 with a CI that reaches 0 does not pass (small n)
    res = A.analyze_records(make_recs(20, 12, 10, 10, 10))                           # +10 pp but the CI includes 0
    assert res["claims"]["U0"]["diff_pp"] == 10.0 and res["claims"]["U0"]["ci95_pp"][0] <= 0 and res["claims"]["U0"]["status"] == "FAIL"
    # U1 fails when the spread is larger than +-5 pp: FU1 15 pp lower; the far-null wording and the narrowed scope; the pairing statement is NOT made
    res = A.analyze_records(make_recs(200, 120, 80, 100, 70))
    assert res["claims"]["U0"]["status"] == "PASS" and res["claims"]["U1"]["status"] == "FAIL" and abs(res["claims"]["U1"]["diff_pp"] - 15.0) < 1e-9
    assert any("the far null was not confirmed at 14B" in l and "narrowed to 7-8B" in l for l in res["paper_claims"]) and any("NOT MADE" in l for l in res["paper_claims"])
    # TOST: a point estimate inside +-5 whose 90% CI leaves the interval fails
    res = A.analyze_records(make_recs(60, 40, 20, 30, 28))                           # +3.3 pp, small n -> wide CI
    assert res["claims"]["U1"]["ci90_pp"][1] >= 5.0 and res["claims"]["U1"]["status"] == "FAIL"
    # U1 counts whatever U0's result is: U0 fails, U1 still tested and passes; no pairing statement
    res = A.analyze_records(make_recs(200, 100, 100, 100, 100))
    assert res["claims"]["U0"]["status"] == "FAIL" and res["claims"]["U1"]["status"] == "PASS" and res["claims"]["U1"]["testable"] is True and "gate_ok" not in res["claims"]["U1"]
    assert any("NOT MADE" in l for l in res["paper_claims"])
    print("ok  U0 (bar: >= 10 pp AND 95% CI lower > 0) and U1 (TOST +-5 pp, 90% CI) verdicts, pairing statement only if both pass, section-5 wording, U1 not gated by U0")


def test_floor_rule():
    res = A.analyze_records(make_recs(200, 100, 40, 100, 100))                        # W0 = 50% fine
    assert res["claims"]["U0"]["floor_ok"] and res["claims"]["U0"]["floor_arm"] == "W0" and res["claims"]["U1"]["floor_arm"] == "FU0"
    res = A.analyze_records(make_recs(200, 49, 10, 100, 100))                         # W0 = 24.5% < 25%: U0 uninformative (raw verdict kept)
    c0 = res["claims"]["U0"]
    assert c0["status"].startswith("UNINFORMATIVE (floor: baseline W0 24.5% < 25%") and c0["testable"] is False and c0["pass"] is True and res["claims"]["U1"]["status"] == "PASS"
    assert any(l.startswith("U0: uninformative (floor)") for l in res["paper_claims"]) and any("NOT MADE" in l for l in res["paper_claims"])
    res = A.analyze_records(make_recs(200, 100, 40, 49, 49))                          # FU0 = 24.5%: U1 uninformative
    assert res["claims"]["U1"]["status"].startswith("UNINFORMATIVE (floor: baseline FU0") and res["claims"]["U0"]["status"] == "PASS" and any(l.startswith("U1: uninformative (floor)") for l in res["paper_claims"])
    res = A.analyze_records(make_recs(200, 100, 40, 50, 50))                          # exactly 25% is informative
    assert res["claims"]["U1"]["status"] == "PASS"
    print("ok  floor rule: a baseline arm (W0 for U0, FU0 for U1) below 25% makes only that claim uninformative (raw verdict reported); exactly 25% is informative")


def test_reported_items_and_breakdown():
    def wrong(arm, i, r):
        tgt = T4.apply_moves(tuple(r["shown_prev"]), [tuple(m) for m in r["target_moves"]])
        cat = i % 5
        if cat == 0:                                                              # (a) G2-correct: the TRUE position + moves
            t = T4.apply_moves(tuple(r["true_prev"]), [tuple(m) for m in r["target_moves"]])
            if t == tgt:                                                          # W0 has no corruption: G2 == G1; fall back to 'other'
                t = (tgt[0] + 7, tgt[1])
            return f"<answer>{t[0]}, {t[1]}</answer>"
        if cat == 1:                                                              # (b) no move applied
            return f"<answer>{r['shown_prev'][0]}, {r['shown_prev'][1]}</answer>"
        if cat == 2:                                                              # (c) copy fingerprint: G1 target + the last corruption offset
            lo = r["last_offset"]
            return f"<answer>{tgt[0] + lo[0] + (3 if lo == [0, 0] else 0)}, {tgt[1] + lo[1]}</answer>"
        if cat == 3:                                                              # (e) parse failure
            return "I do not know"
        return f"<answer>{tgt[0] + 11}, {tgt[1] - 13}</answer>"                   # (d) other
    recs = make_recs(100, 0, 0, 40, 30, wrong=wrong)
    res = A.analyze_records(recs)
    bd = res["error_breakdown"]
    assert set(bd) == {"W0", "W1"}, "the A9 breakdown covers W0 and W1 only"
    for a in ("W0", "W1"):
        c = bd[a]["counts"]
        assert bd[a]["n_g1_wrong"] == 100 == sum(c.values()) and set(c) == set(A4.CATEGORIES), "every G1-wrong answer in exactly one category"
        assert c["parse_failure"] == 20
    assert bd["W0"]["counts"]["no_move_applied"] == 20 and bd["W0"]["counts"]["other_parse_valid"] == 60 and bd["W0"]["counts"]["g2_correct"] == 0
    # W1: by precedence (a) G2-correct beats (b) no-move beats (c) copy: an answer planted as (b) / (c) can coincide with the G2 target (the shown position equals the true target when the moves
    # net to the offset): the categories stay exclusive and each is within 2 of the planted 20
    c1 = bd["W1"]["counts"]
    assert all(abs(c1[k] - 20) <= 2 for k in ("g2_correct", "no_move_applied", "copy_fingerprint", "other_parse_valid")), c1
    assert "copy_null" in bd["W1"] and abs(bd["W1"]["copy_null"]["observed"] - c1["copy_fingerprint"] / 100) < 1e-12
    assert bd["W0"]["counts"]["copy_fingerprint"] == 0, "W0 has no corruption offset: nothing can be a copy"
    fp = res["fingerprint_W1"]
    assert fp["n_errors"] == 100 and "null_mean" in fp and set(fp["corruption_like_share_of_errors"]) == {"W0", "W1"} and 0 <= fp["observed"] <= 1
    assert res["parse_failure_rate"]["W0"] == 0.2 and res["parse_failure_rate"]["FU0"] == 0.0 and res["think_tag_outputs"] == {a: 0 for a in A.ARMS} and res["protocol_failures"] == 0
    assert res["mean_prompt_tokens"]["W0"] == 3000 + 49.5 and res["max_prompt_tokens"]["W0"] == 3099 and res["mean_output_tokens"]["W0"] == 7.0
    d = res["FU0_minus_FU1"]
    assert abs(d["diff_pp"] - 10.0) < 1e-9 and len(d["ci95_pp"]) == 2 and d["only_a_correct"] == 10 and d["only_b_correct"] == 0 and 0 < d["p_value"] < 0.01
    md = A.report(res, {"repo": "r", "model_key": "m", "revision": "r" * 40, "K": K, "L": L, "R": R, "build_id": "b" * 64, "common_id": "c" * 64}, [], ["note"], {"marlin_kernel_reported": True, "fallback_warning": False, "kernel_lines": ["x"]})
    for needle in ("Verdict table", "U0:", "U1:", "Pairing statement", "(reported) FU0 - FU1", "copy fingerprint", "G1-wrong", "Quantization kernel", "not merged into Stage 4"):
        assert needle in md, needle
    print("ok  reported items: FU0 - FU1 with CI and McNemar, the five-category breakdown (W0, W1) with the copy null, the W1 fingerprint, parse failures, token counts")


def test_frozen_check():
    assert A.frozen_check(text="# no line") == (None, ["no FROZEN-ANALYSIS line in the prereg"])
    base = "# Stage 5 x\n\n**Status: FROZEN**\n\nProject: error-cascade\n\nbody\n"
    h = A.current_hashes(prereg_text=base)
    line = "FROZEN-ANALYSIS: " + json.dumps({"frozen_at": "t", "hashes": h})
    f, probs = A.frozen_check(text=base + line + "\n", dependencies=False)
    assert probs == [] and f["frozen_at"] == "t"
    _, probs = A.frozen_check(text=base.replace("body", "other body") + line + "\n", dependencies=False)
    assert any("prereg" in p and "changed since the freeze" in p for p in probs), "an edited prereg is caught"
    _, probs = A.frozen_check(text=base.replace("**Status: FROZEN**\n\n", "") + line + "\n", dependencies=False)
    assert any("status is not FROZEN" in p for p in probs)
    _, probs = A.frozen_check(text=base + "[TBD-X]\n" + line + "\n", dependencies=False)
    assert any("[TBD" in p for p in probs)
    h2 = dict(h); h2["analysis/analyze_stage5.py"] = "0" * 64
    _, probs = A.frozen_check(text=base + "FROZEN-ANALYSIS: " + json.dumps({"frozen_at": "t", "hashes": h2}) + "\n", dependencies=False)
    assert any("analysis/analyze_stage5.py changed since the freeze" in p for p in probs), "a changed frozen file is caught"
    assert set(h) == set(A.FROZEN_FILES) | {A.BODY_KEY} and "ec/stage4.py" in h and "ec/stage5.py" in h and "data/stage5_seeds.json" in h and "notebooks/build_stage5_notebook.py" in h
    f, probs = A.frozen_check(text=base + line + "\n", dependencies=True)
    assert not any(p.startswith("Stage 4 freeze:") for p in probs), "the Stage 4 freeze (and the Stage 3 / contagion / Stage 1c freezes behind it) verifies clean"
    print("ok  frozen_check: no line / edited prereg / status / [TBD / a changed frozen file are all reported; the file set covers the Stage 5 code, seeds, notebook builder and the reused Stage 4 files")


def test_loading_tamper_and_regrade():
    with tempfile.TemporaryDirectory() as t:
        rc, _, _ = TS.run_main_mock(t, TS.MockBackend())
        assert rc == 0
        Mf, recs = A.load_batch(t)
        assert A.verify_and_regrade(Mf, recs, MOD, registered_n=False, out=t) == []
        f = Path(t) / f"stage5_{T.MODEL_KEY}_main_W0.jsonl"
        f.write_text(f.read_text() + " ")
        try:
            A.load_batch(t)
        except SystemExit as e:
            assert "checksum" in str(e) or "missing" in str(e)
        else:
            raise AssertionError("a modified arm file must be refused")
        f.write_text(f.read_text().rstrip(" "))
        rows = [json.loads(l) for l in f.read_text().splitlines()]
        rows[0]["g1"] = not rows[0]["g1"]
        G.write_jsonl(f, rows)
        mp = T.manifest_path(t, T.MODEL_KEY)
        man2 = json.loads(mp.read_text()); man2["files"][f.name] = G.sha256(f)
        G.write_json(mp, man2)
        Mf2, recs2 = A.load_batch(t)
        assert any("W0 sample 0" in p and "re-grading" in p for p in A.verify_and_regrade(Mf2, recs2, MOD, registered_n=False)), "a flipped grade is caught by the re-grading"
        # registered-run requirements: n, vLLM version, GPUs, max_model_len, model pin, quantization config
        probs = A.verify_and_regrade(Mf, recs, MOD, registered_n=True)
        assert any("registered n" in p for p in probs) and any("engine differs from the registered one" in p for p in probs) and any("max_model_len" in p for p in probs)
        bad = dict(Mf, revision="0" * 40, quantization_config={"bits": 8})
        probs = A.verify_and_regrade(bad, recs, MOD, registered_n=False)
        assert any("is not the registered" in p for p in probs) and any("quantization config" in p for p in probs)
        assert A.read_quantization_check(t) is None
        G.write_json(Path(t) / "quantization_check.json", {"marlin_kernel_reported": True, "fallback_warning": False, "kernel_lines": []})
        assert A.read_quantization_check(t)["marlin_kernel_reported"] is True
    # a Stage 4 run directory is refused
    s4 = ROOT / "runs" / "stage4" / "qwen25_7b" / "extracted" / "results" / "stage4" / "qwen25_7b"
    if s4.exists():
        try:
            A.load_manifest(s4)
        except SystemExit as e:
            assert "REFUSED" in str(e)
        else:
            raise AssertionError("a Stage 4 run directory must be refused")
    assert not (ROOT / "analysis" / "combine_stage5.py").exists(), "Stage 5 is NOT merged into Stage 4's claim counting: no combiner"
    print("ok  loading: checksum tamper refused, flipped grade caught by the re-grading, registered-run requirements (n, vLLM, GPUs, max_model_len, pin, quantization config), a Stage 4 directory refused, no combiner exists")


def test_end_to_end_and_cli():
    with tempfile.TemporaryDirectory() as t, tempfile.TemporaryDirectory() as resdir:
        rc, _, _ = TS.run_main_mock(t, TS.MockBackend(acc=lambda kind, k, n: 70 if kind == "W" else 55))
        assert rc == 0
        G.write_json(Path(t) / "quantization_check.json", {"marlin_kernel_reported": True, "fallback_warning": False, "kernel_lines": ["Using MarlinLinearKernel for AutoAWQMarlinLinearMethod"]})
        # the CLI refuses without a freeze (no results/stage5_prereg.md FROZEN-ANALYSIS line)
        try:
            A.main([t, "--results", resdir])
        except SystemExit as e:
            assert "REFUSED" in str(e)
        else:
            raise AssertionError("an unfrozen prereg must be refused")
        # --allow-unfrozen labels the output; the mock run is n = 20, so the registered-n / engine integrity problems are expected and make the CLI exit 2 AFTER writing the files
        try:
            A.main([t, "--results", resdir, "--allow-unfrozen"])
        except SystemExit as e:
            assert e.code == 2
        out = json.loads((Path(resdir) / f"stage5_results_{T.MODEL_KEY}.json").read_text())
        probs = out["integrity_problems"]
        assert out["status"] == "complete" and probs and all(("registered n" in p or "engine differs" in p or "max_model_len" in p) for p in probs), probs
        assert out["notes"][0].startswith("NON-CONFIRMATORY") and out["quantization_check"]["marlin_kernel_reported"] is True and set(out["result"]["claims"]) == {"U0", "U1"}
        md = (Path(resdir) / f"stage5_results_{T.MODEL_KEY}.md").read_text(encoding="utf-8")
        assert "## Verdict table" in md and "## What the result means for the paper" in md and "Marlin kernel reported: True" in md
    with tempfile.TemporaryDirectory() as t, tempfile.TemporaryDirectory() as resdir:               # NOT TESTABLE: a result file without an analysis
        rc, _, _ = TS.run_main_mock(t, TS.MockBackend(acc=100))
        assert rc == 5
        A.main([t, "--results", resdir, "--allow-unfrozen"])
        out = json.loads((Path(resdir) / f"stage5_results_{T.MODEL_KEY}.json").read_text())
        assert out["status"] == "NOT_TESTABLE" and out["integrity_problems"] == [] and out["pilot_selection_W"]["replace"] is True and "result" not in out
    with tempfile.TemporaryDirectory() as t, tempfile.TemporaryDirectory() as resdir:               # a failed sanity gate is refused
        rc, _, _ = TS.run_main_mock(t, TS.MockBackend(garbage=True))
        assert rc == 4
        try:
            A.main([t, "--results", resdir, "--allow-unfrozen"])
        except SystemExit as e:
            assert "SANITY GATE FAILED" in str(e)
        else:
            raise AssertionError("a gate-failed run must be refused")
    print("ok  end to end on a mock run: refuses without a freeze; with --allow-unfrozen writes md + json (labelled non-confirmatory, quantization check included); NOT TESTABLE gives a result file without analysis; a failed gate is refused")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("all stage 5 analysis tests passed")
