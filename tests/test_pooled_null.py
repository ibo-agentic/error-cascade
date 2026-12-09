"""Tests for analysis/exploratory/pooled_null.py ([E] exploratory): sign convention, bootstrap on a toy case, DerSimonian-Laird against hand-computed examples,
TOST margins, the exact McNemar power, and the reproduction check on the real Stage 5 and contagion data.   python tests/test_pooled_null.py"""
import copy
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis")); sys.path.insert(0, str(ROOT / "analysis" / "exploratory"))
import pooled_null as P   # noqa: E402


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol


def test_sign_convention():
    clean = np.array([1, 1, 0, 0, 1, 1, 0, 1], float)
    wrong = np.array([1, 0, 0, 0, 0, 1, 0, 0], float)
    idx = np.random.default_rng(1).integers(0, 8, size=(2000, 8))
    s = P.row_stats(clean, wrong, idx)
    assert close(s["harm_pp"], 100 * (clean.mean() - wrong.mean())) and s["harm_pp"] > 0           # wrong history hurt -> positive
    assert (s["clean_only"], s["wrong_only"]) == (3, 0)
    r = P.row_stats(wrong, clean, idx)
    assert close(r["harm_pp"], -s["harm_pp"])                                                       # swapping the arms flips the sign
    assert s["informative"] is True and P.row_stats(np.zeros(8), np.zeros(8), idx)["informative"] is False   # floor: clean accuracy >= 25%
    assert close(P.row_stats(np.array([1, 0, 0, 0.]), np.zeros(4), idx[:, :4] % 4)["acc_clean"], 0.25) and P.row_stats(np.array([1, 0, 0, 0.]), np.zeros(4), idx[:, :4] % 4)["informative"]
    print("ok sign convention")


def test_bootstrap_toy():
    n = 20
    clean, wrong = np.ones(n), np.zeros(n)                                                         # every pair differs by exactly +1
    idx = np.random.default_rng(5).integers(0, n, size=(1000, n))
    s = P.row_stats(clean, wrong, idx)
    assert s["ci95"] == [100.0, 100.0] and s["ci90"] == [100.0, 100.0] and close(s["var_pp2"], 0.0)
    # 10 of 20 pairs +1, the rest 0: mean 0.5, bootstrap SD = sqrt(.25 / 20) = 0.1118 (x100 for pp); resampling is deterministic given the indices
    clean = np.array([1] * 10 + [0] * 10, float)
    wrong = np.zeros(20)
    idx = np.random.default_rng(7).integers(0, 20, size=(10_000, 20))
    s = P.row_stats(clean, wrong, idx)
    assert close(s["harm_pp"], 50.0)
    assert abs(s["se_pp"] - 11.18) < 0.4, s["se_pp"]
    assert s["ci95"][0] < 50 < s["ci95"][1] and s["ci90"][0] >= s["ci95"][0] and s["ci90"][1] <= s["ci95"][1]
    assert P.row_stats(clean, wrong, idx) == s
    print("ok bootstrap toy")


def test_meta_hand_computed():
    m = P.dl_meta([1, 2, 3], [1, 1, 1])                                    # Q = 2, df = 2, C = 2 -> tau2 = 0
    assert close(m["Q"], 2.0) and close(m["tau2_pp2"], 0.0) and close(m["I2"], 0.0)
    assert close(m["fixed"]["pooled_pp"], 2.0) and close(m["random"]["pooled_pp"], 2.0) and close(m["fixed"]["se_pp"], 1 / math.sqrt(3))
    m = P.dl_meta([0, 2, 4], [1, 1, 1])                                    # Q = 8, tau2 = (8 - 2) / 2 = 3, I2 = 0.75, w* = 1/4
    assert close(m["Q"], 8.0) and close(m["tau2_pp2"], 3.0) and close(m["I2"], 0.75)
    assert close(m["random"]["pooled_pp"], 2.0) and close(m["random"]["se_pp"], math.sqrt(4 / 3)) and close(m["fixed"]["se_pp"], 1 / math.sqrt(3))
    lo, hi = m["random"]["ci95"]
    assert close(lo, 2 - 1.959964 * math.sqrt(4 / 3)) and close(hi, 2 + 1.959964 * math.sqrt(4 / 3))
    m = P.dl_meta([1, 3], [1, 4])                                          # w = (1, .25): FE = 1.4, Q = 0.8, df = 1, tau2 = max(0, -0.2 / 0.4) = 0
    assert close(m["fixed"]["pooled_pp"], 1.4) and close(m["Q"], 0.8) and close(m["tau2_pp2"], 0.0) and close(m["random"]["pooled_pp"], 1.4)
    m = P.dl_meta([-1.0, 0.5], [0.25, 0.25])                               # w = 4 each: FE = -0.25, Q = 2 * 4 * 0.75^2 = 4.5, df = 1, C = 8 - 32 / 8 = 4, tau2 = 3.5 / 4 = 0.875
    assert close(m["Q"], 4.5) and close(m["tau2_pp2"], 0.875) and close(m["random"]["pooled_pp"], -0.25)
    print("ok meta-analysis against hand-computed examples")


def test_margins():
    assert P.margins_pass([-1.5, 1.5]) == {"2": True, "3": True, "4": True, "5": True}
    assert P.margins_pass([-2.5, 1.0]) == {"2": False, "3": True, "4": True, "5": True}
    assert P.margins_pass([-2.0, 1.0])["2"] is False                        # strictly inside is required
    assert P.margins_pass([0.1, 5.2]) == {"2": False, "3": False, "4": False, "5": False}
    print("ok TOST margins")


def test_power():
    assert P._kcrit(5) == -1 and P._kcrit(6) == 0                           # exact two-sided McNemar needs at least 6 discordant pairs
    n, nd = 600, 40
    pd = nd / n
    assert mcnemar_ok(P.mcnemar_power(n, pd, 0.0)) and P.mcnemar_power(n, pd, 0.0) <= 0.05
    pw = [P.mcnemar_power(n, pd, d) for d in (0.01, 0.02, 0.03, 0.04, 0.05)]
    assert all(x < y for x, y in zip(pw, pw[1:])), pw                       # power rises with the effect
    m = P.mde(n, nd)
    assert m is not None and abs(P.mcnemar_power(n, pd, m / 100) - 0.8) < 0.03
    nm = P.mde_normal(n, nd)
    assert abs(m - nm) / nm < 0.25, (m, nm)
    assert P.mde(600, 5) is None and P.mde(600, 0) is None
    print("ok power")


def mcnemar_ok(x):
    return 0.0 <= x <= 1.0


def test_cluster_boot_shapes():
    rng = np.random.default_rng(3)
    rows = []
    for m in ("a", "b", "c"):
        d = rng.choice([-1.0, 0.0, 1.0], size=200, p=[0.02, 0.96, 0.02])
        rows.append({"model": m, "n": 200, "seeds_key": "shared", "_d": d, "harm_pp": 100 * d.mean()})
    w = np.ones(3)
    a = P.cluster_boot(rows, w, "seed", 11, b=300)
    b = P.cluster_boot(rows, w, "seed", 11, b=300)
    assert np.array_equal(a, b)                                              # deterministic
    c = P.cluster_boot(rows, w, "both", 11, b=300)
    assert abs(a.mean() - np.mean([r["harm_pp"] for r in rows])) < 0.5 and c.std() >= 0
    print("ok cluster bootstrap")


def test_no_floor_pool():
    mk = lambda i, marker, acc: {"id": i, "group": "cross", "marker": marker, "informative": acc >= 0.25, "acc_clean": acc, "harm_pp": 0.0}      # noqa: E731
    rows = [mk("a", "marked", 0.40), mk("b", "marked", 0.22), mk("c", "unmarked", 0.50), mk("d", "unmarked", 0.085), {"id": "w", "group": "within", "marker": None, "informative": True}]
    assert [r["id"] for r in P.pool_rows(rows, "all")] == ["a", "c"]                         # floor: rows below 25% are dropped
    assert [r["id"] for r in P.pool_rows(rows, "all", floor=False)] == ["a", "b", "c", "d"]  # no floor: all unrelated-task rows, never a within-task row
    assert [r["id"] for r in P.pool_rows(rows, "marked", floor=False)] == ["a", "b"] and [r["id"] for r in P.pool_rows(rows, "unmarked", floor=False)] == ["c", "d"]
    # the real 11-row pool (from the written results, if present): 11 rows, 4 models, the 9-row pool unchanged, and the pool is the DL pool of exactly those rows
    import json
    f = ROOT / "results" / "exploratory" / "pooled_null.json"
    if f.exists():
        j = json.loads(f.read_text(encoding="utf-8"))
        S = j["sensitivity_no_floor"]["pools"]
        assert len(S["all"]["rows"]) == 11 and S["all"]["meta"]["k"] == 11 and len(j["pools"]["all"]["rows"]) == 9
        assert S["marked"]["meta"]["k"] == 7 and S["unmarked"]["meta"]["k"] == 4
        rows_by = {r["id"]: r for r in j["rows"]}
        d = [rows_by[i]["harm_pp"] for i in S["all"]["rows"]]
        v = [rows_by[i]["var_pp2"] for i in S["all"]["rows"]]
        m = P.dl_meta(d, v)
        assert close(m["random"]["pooled_pp"], S["all"]["meta"]["random"]["pooled_pp"]) and close(m["fixed"]["pooled_pp"], S["all"]["meta"]["fixed"]["pooled_pp"])
        extra = set(S["all"]["rows"]) - set(j["pools"]["all"]["rows"])
        assert extra == {"stage3:qwen3_8b:S3", "stage3:llama31_8b:S3"}, extra
    print("ok no-floor (11-row) pool")


def test_revised_figure():
    import json
    import struct
    f = ROOT / "results" / "exploratory" / "pooled_null.json"
    if not f.exists():
        print("skip figure test (no results json)")
        return
    j = json.loads(f.read_text(encoding="utf-8"))
    rows = j["rows"]
    groups = P.main_layout(rows)
    titles = [g for g, _ in groups]
    assert titles == ["Same task", "Different task, shared words", "Different task, unrelated"]
    ids = {g: [r["test"] for r in rs] for g, rs in groups}
    assert sorted(ids["Same task"]) == sorted(["S0"] * 3 + ["T0"] * 3 + ["U0"]) and ids["Different task, shared words"] == ["H2"]
    assert sorted(ids["Different task, unrelated"]) == sorted(["H1"] + ["S3"] * 3 + ["T2"] * 3 + ["T3"] * 3 + ["U1"])        # all 11, below-floor rows included
    assert "S5" not in sum(ids.values(), []) and [r["test"] for _, rs in P.appendix_layout(rows) for r in rs].count("S5") == 3
    labels = [P.row_label(r) for _, rs in groups for r in rs]
    assert len(labels) == 19 and all(("S0" not in l and "T0" not in l and "n=" not in l) for l in labels)                      # model + task, no stage codes, no n
    assert sum("(below floor)" in l for l in labels) == sum(not r["informative"] for _, rs in groups for r in rs) == 3
    assert "Qwen3-8B · grid walk, no marker" in labels and "Qwen3-8B · running sum" in labels
    # the pooled diamond is the 11-row no-floor random-effects pool
    assert j["sensitivity_no_floor"]["pools"]["all"]["meta"]["k"] == 11
    assert j["figure"]["rows_drawn"] == 19 and j["figure"]["xlim"][0] == -6.0 and close(j["figure"]["xlim"][1], max(25.0, j["figure"]["largest_upper_ci"] + 2))
    assert j["figure"]["size_in"] == [6.3, 4.2]
    # "Same task" order: running sum rows first, then grid walk rows, the common model order inside each task
    same = [(r["test"], r["model"]) for r in groups[0][1]]
    assert same == [("S0", "qwen3_8b"), ("S0", "llama31_8b"), ("S0", "qwen25_7b"), ("T0", "qwen3_8b"), ("T0", "llama31_8b"), ("T0", "qwen25_7b"), ("U0", "qwen25_14b_awq")], same
    # file size: 6.3 x 4.2 in at 300 dpi
    for name, h in (("relatedness_forest", 4.2), ("cache_loss_forest", 2.6)):
        png = (ROOT / "results" / "exploratory" / f"{name}.png").read_bytes()
        w, hh = struct.unpack(">II", png[16:24])
        assert (w, hh) == (1890, round(h * 300)), (name, w, hh)
    assert (ROOT / "results" / "exploratory" / "relatedness_forest_v1.png").exists() and (ROOT / "results" / "exploratory" / "relatedness_forest_caption.md").exists()
    print("ok revised figure layout, labels, file sizes")


def test_reproduction_real_data():
    if not (ROOT / "runs" / "stage5" / "qwen25_14b_awq" / "extracted").exists() or not (ROOT / "runs" / "contagion" / "greedy" / "extracted").exists():
        print("skip reproduction (raw outputs not present)")
        return
    from ec import sinha as S
    mod = S.paper_module(S.fetch_paper(str(P.PAPER_DIR)))
    loaded = {k: P.load_source(*k, mod) for k in (("stage5", "qwen25_14b_awq"), ("contagion", "qwen3_8b"))}
    checks, bad = P.reproduce(loaded)
    assert checks and not bad, bad
    by = {c["claim"]: c for c in checks}
    assert abs(by["Stage 5 Qwen2.5-14B-AWQ U0"]["recomputed_diff_pp"] - 7.5) < 0.1 and abs(by["Stage 5 Qwen2.5-14B-AWQ U1"]["recomputed_diff_pp"] - 0.33) < 0.1
    assert abs(by["Contagion Qwen3-8B H1"]["recomputed_diff_pp"] - 0.5) < 0.1
    # a tampered stored number is caught
    tam = copy.deepcopy(loaded)
    tam[("stage5", "qwen25_14b_awq")]["res"]["claims"]["U0"]["diff_pp"] += 0.5
    _, bad2 = P.reproduce(tam)
    assert bad2 and "U0" in bad2[0]["claim"]
    print("ok reproduction on the real Stage 5 and contagion data; tampering is detected")


if __name__ == "__main__":
    for t in (test_sign_convention, test_bootstrap_toy, test_meta_hand_computed, test_margins, test_power, test_cluster_boot_shapes, test_no_floor_pool, test_revised_figure, test_reproduction_real_data):
        t()
    print("all pooled_null tests passed")
