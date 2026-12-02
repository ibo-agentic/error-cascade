"""analysis/explore_1c_rule.py on SYNTHETIC records whose correct outputs are known by construction, including an "imitating" model whose
offsets are drawn from its own step noise (E6c must detect it) and a "degrading" model whose offsets follow a history-independent shape
(E6c must not flag it). Nothing here reads the real Stage 1c data. Run: python tests/test_explore_1c_rule.py"""
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis"))
import explore_1c_conditional as C  # noqa: E402
import explore_1c_rule as X  # noqa: E402

V = 5


def world(N, p, seed, model="follow", q=0.7, shape_scale=6.0, E=None):
    """One p of synthetic records (the format explore_1c_conditional.build returns). Noise as in Sinha: with prob p a draw in -10..10.
    model: 'follow' (answer = G1 target), 'imitate' (with prob q the offset is one of the sample's OWN non-zero step-noise values),
    'degrade' (with prob q a history-independent offset, discrete Laplace shaped, scale shape_scale)."""
    rng = np.random.default_rng(seed)
    if E is None:
        E = np.where(rng.random((N, 99)) < p, rng.integers(-10, 11, (N, 99)), 0)
    TR = np.tile(np.arange(1, 100) * 3, (N, 1))
    SH = TR + E
    g = SH[:, 98] + V
    NS = E[:, 1:] - E[:, :-1]
    o = np.zeros(N, int)
    for i in range(N):
        if model == "follow" or rng.random() >= q:
            continue
        if model == "imitate":
            own = NS[i][NS[i] != 0]
            own = own[np.abs(own) <= 20]
            if len(own):
                o[i] = rng.choice(own)
        else:
            while o[i] == 0:
                o[i] = int(np.clip(np.round(rng.laplace(0, shape_scale)), -30, 30))
    ans = g + o
    return {"N": N, "E": E, "TR": TR, "SH": SH, "v": np.full(N, V), "ans": ans, "g1": o == 0, "g2": ans == TR[:, 98] + V,
            "cat": np.array(["other"] * N, dtype=object), "cs": [[] for _ in range(N)], "keys": [None] * N}


def worlds(model_by_p, N=400, seed=0, q=0.7, shape_scale=6.0):
    """{p: arrays}; the same key-sequence index at every p (paired)."""
    return {p: world(N, p, seed * 100 + k, m, q, shape_scale) for k, (p, m) in enumerate(model_by_p.items())}


# ---------------- derived quantities ----------------
E = np.zeros((1, 99), int)
E[0, 10], E[0, 11], E[0, 50], E[0, 97] = 4, 4, -3, 2                       # turns 11, 12, 51, 98 corrupted; turn 99 clean
d = X.derive({0.5: {**world(1, 0.0, 1, E=E), "N": 1}})[0.5]
NS = d["NS"][0]
assert NS.shape == (98,) and NS[9] == 4 and NS[10] == 0 and NS[11] == -4 and NS[49] == -3 and NS[50] == 3          # n_t at t = 11, 12, 13, 51, 52
assert NS[96] == 2 and NS[97] == -2                                                                                     # t = 98, 99
assert d["corr98"][0] == 4 and d["clean99"][0] and d["cons_all"][0] == (NS == 0).sum()
assert d["cons_w"][1][0] == 0 and d["cons_w"][3][0] == 1 and d["cons_w"][5][0] == 3 and d["cons_w"][20][0] == 20 - 2          # last w steps: n_99 = -2 | t = 97..99 has n_97 = 0 | ...
assert d["g"][0] == 3 * 99 + V and d["o"][0] == 0 and d["parsed"][0]
print("ok  derive: step noise n_t, consistent steps (all and in the last w turns), clean turn 99, target g, offset o")

# ---------------- TV distance and histograms ----------------
a, b = np.zeros(X.NOFF), np.zeros(X.NOFF)
a[X.MAXO + 1], a[X.MAXO - 2] = 3, 1; b[X.MAXO + 1], b[X.MAXO - 2] = 1, 3
assert X.tv(a, a)[0] == 0 and abs(X.tv(a, b)[0] - 0.5) < 1e-12
c = np.zeros(X.NOFF); c[X.MAXO + 7] = 5
assert X.tv(a, c)[0] == 1.0
o = np.array([3, -2, 0, 31, 7]); mask = np.array([True, True, True, True, False])
H = X.offset_hist(o, mask)
assert H.sum() == 2 and H[0, X.MAXO + 3] == 1 and H[1, X.MAXO - 2] == 1 and H[2].sum() == 0 and H[3].sum() == 0 and H[4].sum() == 0   # zero, >30 and unmasked dropped
SH_ = X.step_hist(np.array([[1, 1, -2, 0, 20], [0, 0, 0, 0, 0]]))
assert SH_[0, X.MAXO + 1] == 2 and SH_[0, X.MAXO - 2] == 1 and SH_[0, X.MAXO] == 0 and SH_[0, X.MAXO + 20] == 1 and SH_[1].sum() == 0
print("ok  total-variation distance and the offset / step-noise histograms")

# ---------------- batched logistic regression ----------------
rng = np.random.default_rng(0)
Xm = np.column_stack([np.ones(300), rng.normal(size=300)]); ym = (rng.random(300) < 1 / (1 + np.exp(-(0.3 + 0.8 * Xm[:, 1])))).astype(float)
bb = X.logit_fit(Xm, ym)
assert np.allclose(bb, C.logit(Xm, ym, np.ones(300)), atol=1e-5)
yb = np.array([1] * 30 + [0] * 20 + [1] * 10 + [0] * 40, float); xb = np.array([1.0] * 50 + [0.0] * 50)
assert abs(X.logit_batch(np.column_stack([np.ones(100), xb]), yb, np.ones((1, 100)), lam=0.0)[0][1] - (np.log(30 / 20) - np.log(10 / 40))) < 1e-6
Wt = np.random.default_rng(1).integers(0, 3, (4, 300)).astype(float)
bat = X.logit_batch(Xm, ym, Wt)
assert all(np.allclose(bat[k], X.logit_fit(Xm, ym, Wt[k]), atol=1e-6) for k in range(4))                      # batching == one fit at a time
assert np.allclose(X.loglik(bb, Xm, ym, np.ones(300)), (ym * np.log(1 / (1 + np.exp(-Xm @ bb))) + (1 - ym) * np.log(1 - 1 / (1 + np.exp(-Xm @ bb)))).sum())
print("ok  batched IRLS logistic == single fits == closed form; weighted log-likelihood")


# ---------------- E6a ----------------
def with_outcome(D, fn, seed=0):
    """Replace G1 correctness by a Bernoulli draw with probability fn(d) per sample (planted truth)."""
    r = np.random.default_rng(seed)
    for p, dd in D.items():
        dd["g1"] = r.random(dd["N"]) < fn(dd)
    return D


base = {p: world(400, p, 10 + k) for k, p in enumerate((0.0, 0.1, 0.25, 0.5, 0.75, 1.0))}
D = X.derive(base)
W = C.cluster_weights(400, B=150, seed=X.SEED)
# truth 1: accuracy depends only on the number of consistent steps (logit slope 0.5 per 10 steps)
D1 = with_outcome(X.derive(base), lambda dd: 1 / (1 + np.exp(-(-3.0 + 0.5 * dd["cons_all"] / 10))), seed=1)
R1 = X.rows(D1)
co = X.e6a_coefficients(R1, W, fe=False)
c_ii = co["ii: consistent steps t=2..99 (per 10)"][0]
assert abs(c_ii["log_odds"] - 0.5) < 0.12 and c_ii["ci"][0] < 0.5 < c_ii["ci"][1] + 0.1 and abs(c_ii["odds_ratio"] - np.exp(c_ii["log_odds"])) < 1e-12
assert set(co) == set(X.specs()) and len(co) == 8 + 4 + 5
fe = X.e6a_coefficients(R1, W, fe=True)
assert abs(fe["ii: consistent steps t=2..99 (per 10)"][0]["log_odds"] - 0.5) < 0.2
lo1 = X.lopo(R1, None)
assert max(lo1["per_model"], key=lo1["per_model"].get) in ("ii: consistent steps t=2..99 (per 10)", "joint i+ii", "joint ii+iv", "joint i+ii+iv") or \
    lo1["per_model"]["ii: consistent steps t=2..99 (per 10)"] > lo1["per_model"]["intercept only"]
assert lo1["per_model"]["ii: consistent steps t=2..99 (per 10)"] > lo1["per_model"]["intercept only"] + 0.01                      # the planted predictor generalises across p
assert len(lo1["per_p"]["intercept only"]) == 6
# truth 2: accuracy depends only on turn 99 being clean (+1.5 logit); consistent steps carry no extra information in the joint model
D2 = with_outcome(X.derive(base), lambda dd: 1 / (1 + np.exp(-(-1.0 + 1.5 * dd["clean99"]))), seed=2)
R2 = X.rows(D2)
joint = X.e6a_coefficients(R2, W, fe=True)["joint ii+iv"]
assert abs(joint[1]["log_odds"] - 1.5) < 0.35 and abs(joint[0]["log_odds"]) < 0.3 and joint[0]["ci"][0] < 0 < joint[0]["ci"][1] + 0.05
lo2 = X.lopo(R2, W, boot_models=("iv: turn 99 clean", "ii: consistent steps t=2..99 (per 10)"))
assert lo2["per_model"]["iv: turn 99 clean"] > lo2["per_model"]["ii: consistent steps t=2..99 (per 10)"]
dv = lo2["diff_vs_ref"]["iv: turn 99 clean"]
assert dv["est"] > 0 and dv["ci"][0] < dv["est"] < dv["ci"][1]
print("ok  E6a: planted consistent-step effect recovered (with / without p fixed effects) and ranked by leave-one-p-out; clean-last-turn truth ranks iv above ii")

# clustering at a fixed number of corrupted turns
Dc = X.derive(base)
dd5 = with_outcome(Dc, lambda dd: np.clip(0.3 + 0.004 * (dd["cons_all"] - 60), 0.02, 0.98), seed=3)           # more consistent steps -> higher accuracy
cl = X.e6a_clustering(dd5, W)
assert cl["pooled_diff"] > 0.02 and cl["ci"][0] < cl["pooled_diff"] < cl["ci"][1] and len(cl["bins"]) >= 3
assert all(b["n_high"] >= 8 and b["n_low"] >= 8 for b in cl["bins"]) and cl["corr_cons_correlation"] < 0
# calibration under a true null (outcome independent of every history feature): over 20 fixed null draws the mean estimate is ~0 and the
# CI excludes 0 only occasionally (measured separately over 150 draws: 6.7% against the nominal 5%)
nulls = [X.e6a_clustering(with_outcome(X.derive(base), lambda dd: np.full(dd["N"], 0.4), seed=1000 + k), W) for k in range(20)]
est = np.array([c["pooled_diff"] for c in nulls])
assert abs(est.mean()) < 0.02 and est.std() < 0.04
assert sum(not (c["ci"][0] < 0 < c["ci"][1]) for c in nulls) <= 4
print("ok  E6a: clustering test (fixed corrupted-turn count) detects a planted consistent-step effect and not a null")

# ---------------- E6b ----------------
Wb = C.cluster_weights(400, B=200, seed=X.SEED)
Dimi = X.derive(worlds({0.0: "degrade", 0.5: "imitate", 1.0: "imitate"}, seed=5))
r = X.e6b(Dimi, Wb)
g_imi = r["groups"]["pooled p>=0.5 | last corrupted"]
assert g_imi["tv_vs_step_noise"][0] < g_imi["tv_vs_p0_errors"][0]
assert g_imi["tv_vs_step_noise"][1][1] < g_imi["tv_vs_p0_errors"][1][0]                  # the whole CI of the step-noise distance is below the p = 0 distance
assert g_imi["tv_vs_step_boot_mean"] > g_imi["tv_vs_step_noise"][0]                      # empirical-histogram TV is biased upward under resampling (documented)
assert 0 < g_imi["frac_le20_of_errors"][0] <= 1 and r["p0_n_errors"] > 100 and r["hist"]["p=0 errors"].sum() > 100
Ddeg = X.derive(worlds({0.0: "degrade", 0.5: "degrade", 1.0: "degrade"}, seed=6, shape_scale=2.0))      # a shape clearly unlike step noise
rd = X.e6b(Ddeg, Wb)
g_deg = rd["groups"]["pooled p>=0.5 | last corrupted"]
assert g_deg["tv_vs_p0_errors"][0] + 0.1 < g_deg["tv_vs_step_noise"][0]
assert g_deg["tv_vs_p0_errors"][1][1] < g_deg["tv_vs_step_noise"][1][0]                   # CIs do not overlap
assert g_imi["tv_vs_p0_errors"][0] > g_deg["tv_vs_p0_errors"][0] + 0.05
# limitation: with a degrading shape SIMILAR to step noise (Laplace scale 6) and ~400 errors, TV cannot tell the two apart
Dsim = X.derive(worlds({0.0: "degrade", 0.5: "degrade", 1.0: "degrade"}, seed=6, shape_scale=6.0))
g_sim = X.e6b(Dsim, Wb)["groups"]["pooled p>=0.5 | last corrupted"]
assert abs(g_sim["tv_vs_p0_errors"][0] - g_sim["tv_vs_step_noise"][0]) < 0.08
print("ok  E6b: an imitating model sits closer to the step-noise shape, a degrading model closer to the p = 0 error shape (TV with CIs)")

# ---------------- E6c ----------------
# hand example: sample 0 has step noise {+3, +3, -2}; an error with offset +3 -> f_own = 2/3; offset 9 -> 0
NS0 = np.zeros((2, 98), int); NS0[0, [5, 20, 60]] = [3, 3, -2]; NS0[1, [7]] = [9]
NSH, T = X.step_hist(NS0), (NS0 != 0).sum(1)
assert abs(X.own_fraction(NSH, T, np.array([3]), np.array([0]))[0] - 2 / 3) < 1e-12 and X.own_fraction(NSH, T, np.array([9]), np.array([0]))[0] == 0
assert np.isnan(X.own_fraction(X.step_hist(np.zeros((1, 98), int)), np.zeros(1), np.array([1]), np.array([0]))[0])
win = np.zeros((1, 98), int); win[0, 97] = 4; win[0, 90] = 7                                                  # n_99 = 4, n_92 = 7
rec = lambda w, off: X.perm_test_recent(np.vstack([win, np.zeros((5, 98), int)]), np.array([0]), np.array([0] * 0 + [off]) if False else np.array([off] + [0] * 5), w, n_perm=20)
assert rec(1, 4)["obs"] == 1.0 and rec(1, 7)["obs"] == 0.0 and rec(10, 7)["obs"] == 1.0 and rec(3, 7)["obs"] == 0.0
# determinism
Dp = X.derive(worlds({0.0: "degrade", 0.5: "imitate"}, seed=7))
idx = X.errors_for_fingerprint(Dp[0.5])
t1, t2 = (X.perm_test_own(Dp[0.5]["NS"], idx, Dp[0.5]["o"], 100, 3) for _ in range(2))
assert t1["obs"] == t2["obs"] and t1["p"] == t2["p"] and np.array_equal(t1["null"], t2["null"]) and 0 < t1["p"] <= 1
# imitating model: the offset comes from the sample's own step noise -> detected, per p and pooled, own and recent
Dimi = X.derive(worlds({0.0: "degrade", 0.25: "imitate", 0.5: "imitate", 1.0: "imitate"}, seed=8))
ri = X.e6c(Dimi, n_perm=300, seed=11)
for p in (0.25, 0.5, 1.0):
    assert ri["own"][p]["p"] < 0.01 and ri["own"][p]["obs"] > ri["own"][p]["null_mean"], (p, ri["own"][p])   # ratio shrinks as histories get denser
assert ri["own"]["pooled p>0"]["p"] < 0.005 and ri["own"]["pooled p>0"]["n"] > 200
assert ri["recent"][10]["pooled p>0"]["p"] < 0.01 and ri["recent"][10]["pooled p>0"]["obs"] > ri["recent"][10]["pooled p>0"]["null_mean"]
# its p = 0 phantom check (answers cannot depend on the phantom history) shows nothing
assert ri["phantom"]["own"]["pooled phantom"]["p"] > 0.01 and abs(ri["phantom"]["own"]["pooled phantom"]["obs"] - ri["phantom"]["own"]["pooled phantom"]["null_mean"]) < 0.01
# degrading model: offsets follow a history-independent shape -> not flagged (a null true: require p > 0.01 in at least 4 of 5 fixed seeds, none below 0.001)
ps_own, ps_rec = [], []
for s in range(5):
    Dg = X.derive(worlds({0.0: "degrade", 0.5: "degrade", 1.0: "degrade"}, seed=20 + s))
    rg = X.e6c(Dg, n_perm=300, seed=11 + s)
    ps_own.append(rg["own"]["pooled p>0"]["p"]); ps_rec.append(rg["recent"][10]["pooled p>0"]["p"])
    assert abs(rg["own"]["pooled p>0"]["obs"] - rg["own"]["pooled p>0"]["null_mean"]) < 0.01
assert sum(p > 0.01 for p in ps_own) >= 4 and min(ps_own) > 0.001 and sum(p > 0.01 for p in ps_rec) >= 4, (ps_own, ps_rec)
print("ok  E6c: imitating model detected (per p, pooled, recent steps; p0 phantom clean); degrading model not flagged (p-values", [round(x, 2) for x in ps_own], ")")

# ---------------- report ----------------
Dt = X.derive(worlds({0.0: "degrade", 0.5: "imitate", 1.0: "imitate"}, N=150, seed=9))
Wt = C.cluster_weights(150, B=40, seed=X.SEED)
Rt = X.rows(Dt)
fake = {"B": 40, "n_perm": 30, "verify": {"samples": 450, "shown_totals_checked": 44550},
        "e6a": {"noFE": X.e6a_coefficients(Rt, Wt, False), "FE": X.e6a_coefficients(Rt, Wt, True)},
        "e6a_lopo": X.lopo(Rt, Wt, boot_models=("iv: turn 99 clean",)), "e6a_cluster": X.e6a_clustering(Dt, Wt), "e6b": X.e6b(Dt, Wt), "e6c": X.e6c(Dt, 30, 1)}
md = X.report(fake)
assert md.split("\n")[0] == "# EXPLORATORY — NOT PRE-REGISTERED" and all(f"## E6{k}." in md for k in "abc")
assert "Null check at p = 0" in md and "Leave-one-p-out" in md.replace("leave", "Leave")
assert X.summary(fake).split("\n")[0] == "EXPLORATORY — NOT PRE-REGISTERED" and "E6c:" in X.summary(fake)
src = (ROOT / "analysis" / "explore_1c_rule.py").read_text(encoding="utf-8")
assert len(re.findall(r"write_text\(|open\([^)]*['\"][wa]b?['\"]", src)) == 1 and "OUT.write_text(" in src
assert X.OUT == ROOT / "results" / "stage1c_exploratory_rule.md" and X.SEED == 20261203 and X.B == 10_000 and X.N_PERM == 1000
print("ok  report header, sections, null-check table; the script writes only results/stage1c_exploratory_rule.md; seed 20261203, 10,000 resamples")
print("all explore_1c_rule tests passed")
