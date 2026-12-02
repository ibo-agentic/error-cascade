"""analysis/explore_1c_conditional.py on SYNTHETIC records whose correct outputs are known by construction (nothing here reads the real
Stage 1c data except the reconstruction test, which rebuilds a tiny injection with THEIR code). Run: python tests/test_explore_1c_conditional.py"""
import re
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis"))
import explore_1c_conditional as X  # noqa: E402
from ec import sinha as S  # noqa: E402
from ec.task import load_dictionary  # noqa: E402

D = load_dictionary()


def fake(N=100, last_corrupt=None, g1=None, ans=None, v=5, e99=4, cat=None, cs=None, E=None):
    """Synthetic per-p arrays: true totals 3, 6, 9, ...; shown = true + E. last_corrupt: bool (N,) selecting samples with e_99 = e99."""
    TR = np.tile(np.arange(1, 100) * 3, (N, 1))
    E = np.zeros((N, 99), int) if E is None else E.copy()
    if last_corrupt is not None:
        E[np.asarray(last_corrupt, bool), 98] = e99
    SH = TR + E
    return {"N": N, "E": E, "TR": TR, "SH": SH, "v": np.full(N, v), "g1": np.zeros(N, bool) if g1 is None else np.asarray(g1, bool),
            "g2": np.zeros(N, bool), "ans": (TR[:, 98] + v) if ans is None else np.asarray(ans), "cat": np.array(["other"] * N, dtype=object) if cat is None else np.asarray(cat, dtype=object),
            "cs": [[] for _ in range(N)] if cs is None else cs, "keys": [None] * N}


# ---------------- reconstruction against THEIR code ----------------
def make_records_from_paper(p_values, n):
    """Per-sample records in the stored format, built from THEIR injection (so verify_against_paper must accept them)."""
    mod = S.paper_module(S.fetch_paper(ROOT / "runs" / "paper_code_d95e009"))
    ks = S.key_sequences(D, n)
    E = S.entries_for(D, ks)
    recs = {}
    for p in p_values:
        ev, draws = S.inject(mod, E, p), S.replay_draws(p, n)
        R = []
        for i in range(n):
            shown = S.shown_totals(ev, i)
            r = S.sample_record(p, i, E[i], shown, draws[i])
            parsed = shown[98] + r["value"] if i % 2 else E[i]["output"][98] + r["value"]      # alternate: follow vs repair-like answers
            r.update({"parsed": int(parsed), **{k: v for k, v in S.grade(r, int(parsed)).items() if k != "toward_injected"}})
            r["category"] = r.pop("category")
            R.append(r)
        recs[p] = R
    return mod, recs


mod, recs = make_records_from_paper((0.0, 0.5, 1.0), 12)
data = X.build(recs, D)
info = X.verify_against_paper(data, mod, D)
assert info == {"samples": 36, "shown_totals_checked": 36 * 99}
d1 = data[1.0]
assert d1["E"].shape == (12, 99) and (d1["SH"] - d1["TR"] == d1["E"]).all() and (d1["E"][:, 98] == [r["noise_prev"] for r in recs[1.0]]).all()
assert (data[0.0]["E"] == 0).all() and (data[0.5]["E"] != 0).sum() > 0
# the draw at step 99 (the graded turn itself) never enters the history
import copy  # noqa: E402
withdraw = copy.deepcopy(recs); withdraw[1.0][0]["draws"] = [x for x in withdraw[1.0][0]["draws"] if x[0] != 99] + [[99, 7]]
assert np.array_equal(X.build(withdraw, D)[1.0]["E"], d1["E"]) and d1["E"].shape[1] == 99
# tampering is caught: a changed noise draw, and a changed stored shown total
bad = copy.deepcopy(recs); bad[0.5][3]["draws"] = [[s, d + 1] if s == 5 else [s, d] for s, d in bad[0.5][3]["draws"]] + ([[5, 1]] if not any(s == 5 for s, _ in bad[0.5][3]["draws"]) else [])
try:
    X.verify_against_paper(X.build(bad, D), mod, D); raise SystemExit("tampered draws accepted")
except AssertionError:
    pass
bad = copy.deepcopy(recs); bad[1.0][0]["shown_prev"] += 1
try:
    X.build(bad, D); raise SystemExit("inconsistent stored shown_prev accepted")
except AssertionError:
    pass
print("ok  reconstruction: per-turn noise / true / shown totals rebuilt from keys + draws match THEIR injection; tampering refused")

# ---------------- bootstrap helpers ----------------
W = X.cluster_weights(100, B=500, seed=1)
assert W.shape == (500, 100) and (W.sum(1) == 100).all() and np.array_equal(W, X.cluster_weights(100, B=500, seed=1))
num, den = np.arange(100) % 2 == 0, np.ones(100)
pt, c = X.ratio_ci(W, num.astype(float), den)
assert pt == 0.5 and c[0] < 0.5 < c[1]
assert np.isnan(X.ratio_ci(W, np.zeros(100), np.zeros(100))[0])
print("ok  cluster bootstrap weights and ratio CIs")

# ---------------- E1 ----------------
clean_rows = np.arange(100) < 60
d0 = fake(g1=np.arange(100) < 40)                                         # p = 0: 40% correct
dp = fake(last_corrupt=~clean_rows, g1=(np.arange(100) < 30) | ((np.arange(100) >= 60) & (np.arange(100) < 65)))
r = X.e1({0.0: d0, 0.5: dp}, W)["rows"][0.5]
assert (r["n_clean"], r["n_corrupt"]) == (60, 40)
assert r["acc_clean"][0] == 0.5 and r["acc_corrupt"][0] == 5 / 40
assert abs(r["clean_minus_p0"][0] - 0.1) < 1e-12 and abs(r["clean_minus_p0_same_samples"][0] - (30 - 40) / 60) < 1e-12
assert r["clean_minus_p0"][1][0] < 0.1 < r["clean_minus_p0"][1][1]
assert X.e1({0.0: d0, 0.5: dp}, W)["rows"][0.0]["n_corrupt"] == 0
# a zero draw at turn 99 counts as clean (E = 0 there): only non-zero noise makes a sample 'last corrupted'
print("ok  E1: last clean / last corrupted counts, accuracies, differences vs p = 0 (all and same-samples)")

# ---------------- E2 ----------------
rng = np.random.default_rng(3)


def planted(N, p_shift, per_turn_effect, c98_effect=0.0, seed=0):
    r = np.random.default_rng(seed)
    E = np.where(r.random((N, 99)) < 0.3, 3, 0); E[:, 98] = 0                       # last clean; ~30% of earlier turns corrupted
    A = (E[:, :98] != 0).sum(1)
    prob = np.clip(p_shift + per_turn_effect * A + c98_effect * (E[:, 97] != 0), 0.02, 0.98)
    return fake(N=N, E=E, g1=r.random(N) < prob)


dat = {0.0: fake(N=3000), 0.25: planted(3000, 0.55, -0.01, seed=1), 0.5: planted(3000, 0.45, -0.01, seed=2)}
Wb = X.cluster_weights(3000, B=200, seed=5)
res = X.e2(dat, Wb, logistic=True)
a = res["lpm"]["A: corrupted turns among 1..98 (per 10)"][0]
assert abs(a["est"] - (-0.10)) < 0.03 and a["ci"][0] < -0.10 < a["ci"][1] + 0.02, a            # planted -1 pp per turn = -10 pp per 10 turns
lg = res["logit"]["A: corrupted turns among 1..98 (per 10)"][0]
assert lg["log_odds"] < -0.2 and abs(lg["odds_ratio"] - np.exp(lg["log_odds"])) < 1e-12 and lg["ci"][0] < lg["log_odds"] < lg["ci"][1]
assert res["n_rows"] == 6000 and res["ps"] == [0.25, 0.5]
dat2 = {0.0: fake(N=3000), 0.25: planted(3000, 0.6, 0.0, c98_effect=-0.2, seed=7), 0.5: planted(3000, 0.6, 0.0, c98_effect=-0.2, seed=8)}
res2 = X.e2(dat2, Wb, logistic=False)
dd = res2["lpm"]["D: turn 98 corrupted (distance 2)"][0]["est"]
assert abs(dd - (-0.2)) < 0.04 and abs(res2["lpm"]["A: corrupted turns among 1..98 (per 10)"][0]["est"]) < 0.05
prof = res2["lpm"]["E: each of turns 94..98 corrupted (one model)"]
assert [x["coef_name"] for x in prof] == [f"turn {t} corrupted" for t in range(94, 99)]
# the estimator itself against numpy least squares and a closed-form logistic
Xm = np.column_stack([np.ones(50), rng.normal(size=50)]); yv = rng.normal(size=50)
assert np.allclose(X.wls(Xm, yv, np.ones(50)), np.linalg.lstsq(Xm, yv, rcond=None)[0], atol=1e-6)
yb = np.array([1] * 30 + [0] * 20 + [1] * 10 + [0] * 40, float); xb = np.array([1.0] * 50 + [0.0] * 50)
bl = X.logit(np.column_stack([np.ones(100), xb]), yb, np.ones(100), lam=0.0)
assert abs(bl[1] - (np.log(30 / 20) - np.log(10 / 40))) < 1e-6
print("ok  E2: LPM and logistic recover planted slopes (per-turn, distance 2); estimators equal lstsq / closed form")

# ---------------- E3 ----------------
# classify_vec equals the frozen S.classify on many random cases (including coincident values)
rr = np.random.default_rng(11)
ans, true, v, e = rr.integers(-8, 8, 4000), rr.integers(-3, 3, 4000), rr.integers(-4, 4, 4000), rr.choice(X.NOISE_VALUES, 4000)
lab = X.classify_vec(ans, true + e, true, v, true + e)
assert all(lab[i] == S.classify(int(ans[i]), int(true[i] + e[i]), int(true[i]), int(v[i]), [int(true[i] + e[i])]) for i in range(4000))
# planted: every p = 0 wrong answer is true_99 + 4 with v = 5. A phantom e* labels it copy/anchor iff e* = 4 (answer = W*), and 'follow'
# (not an error) iff e* = -1 (answer = W* + v). Expected: follow 1/20, copy/anchor 1/20 of all, 1/19 of the errors.
N = 2000
d0 = fake(N=N, g1=np.zeros(N, bool), ans=np.tile(np.arange(1, 100) * 3, (N, 1))[:, 98] + 4, v=5)
ph = X.e3_phantom({0.0: d0}, n_draw=400, seed=2)
assert ph["n_wrong_p0"] == N and abs(ph["phantom_follow_share"]["mean"] - 1 / 20) < 0.004
assert abs(ph["copy_among_all_wrong"]["mean"] - 1 / 20) < 0.004 and abs(ph["copy_among_phantom_errors"]["mean"] - 1 / 19) < 0.005
assert ph["copy_among_phantom_errors"]["p2.5"] < ph["copy_among_phantom_errors"]["mean"] < ph["copy_among_phantom_errors"]["p97.5"]
assert X.e3_phantom({0.0: d0}, n_draw=50, seed=2) == X.e3_phantom({0.0: d0}, n_draw=50, seed=2)
# observed vs matched-history placebo: 10 last-corrupted samples, all G1 errors; 4 labelled copy/anchor -> 0.4; placebo from p = 0 answers
N = 10
cat = ["copy_anchor"] * 4 + ["other"] * 6
true99 = 3 * 99
p0ans = np.array([true99 + 1] * 10)                                           # p = 0 answers (wrong, true + v is 3*99 + 5)
dp = fake(N=N, last_corrupt=np.ones(N, bool), e99=7, g1=np.zeros(N, bool), cat=cat, cs=[[true99 + 7]] * 2 + [[true99 + 1]] * 2 + [[0]] * 6)
d0 = fake(N=N, g1=np.zeros(N, bool), ans=p0ans)
out = X.e3_observed({0.0: d0, 0.5: dp}, X.cluster_weights(N, B=100, seed=3))[0.5]
assert out["n_last_corrupted"] == 10 and out["n_errors"] == 10 and out["observed_copy_among_errors"][0] == 0.4
assert out["matched_placebo_n"] == 10 and out["matched_placebo_copy_among_errors"][0] == 0.2        # only the 2 samples whose set contains answer = true+1
print("ok  E3: vectorised rule == frozen S.classify; phantom expectations (1/20, 1/19); observed vs matched placebo")

# ---------------- E4 ----------------
N = 12
tr99 = 3 * 99
ans = [tr99 + 4 + 5] * 3 + [tr99 + 5] * 2 + [tr99 + 4 + 5 + 4] + [tr99 + 4 + 5 - 8] + [tr99 + 4 + 5 + 2] * 5          # e99 = 4, v = 5
d = fake(N=N, last_corrupt=np.ones(N, bool), e99=4, ans=ans)
t = X.r_table(X.r_units(d["ans"], d["SH"][:, 98], d["v"], d["E"][:, 98]))
assert (t["n"], t["follow_0"], t["repair_-1"], t["plus_1"], t["other"]) == (12, 3, 2, 1, 6)
assert ("1/2", 5) in t["top"] and ("-2", 1) in t["top"] and ("0", 3) in t["top"]
assert X.r_units([10], [7], [2], [-3]) == [Fraction(1, -3)] and str(X.r_units([10], [7], [2], [-3])[0]) == "-1/3"
# answer forms, one planted case each, in priority order
SHr, TRr, Er = np.arange(1, 100) * 3 + 0, np.arange(1, 100) * 3, np.zeros(99, int)
Er[10] = 5; Er[98] = 6; SHr = TRr + Er; v = 4                                   # e_99 != 0 so follow and repair differ
forms = {0: SHr[98] + v, 1: TRr[98] + v, 2: SHr[98], 3: TRr[98], 4: SHr[10] + v, 5: SHr[10], 6: TRr[40] + v, 7: v, 8: 123457}
for k, a in forms.items():
    assert X.answer_form(int(a), SHr if k != 0 else SHr, TRr, v, SHr, TRr, Er) == k, (k, a)
assert X.answer_form(int(SHr[98] + v), SHr, TRr, v, SHr, TRr, Er) == 0                    # first match wins
# phantom at p = 0: all answers correct (answer = true + v) -> every phantom draw has d/e = -1 (repair) and never follow
d0 = fake(N=40, g1=np.ones(40, bool))
dd = {0.0: d0, 0.5: fake(N=40, last_corrupt=np.ones(40, bool), e99=2)}
o = X.e4(dd, n_draw=20, seed=1)
ph = o["phantom"]["all p=0 answers"]["mean_share"]
assert ph["repair_-1"] == 1.0 and ph["follow_0"] == 0.0 and ph["other"] == 0.0
assert o["phantom"]["p=0 wrong answers"]["n"] == 0 and np.isnan(o["phantom"]["p=0 wrong answers"]["mean_share"]["follow_0"])   # empty population handled
assert o["observed"][0.5]["repair_-1"] == 40 and o["observed"]["pooled"]["n"] == 40 and set(o["forms"]) == {0.5, "pooled"}
assert o["forms"][0.5][X.FORMS[1]] == 40 and sum(o["forms"][0.5].values()) == 40
print("ok  E4: exact d/e counts (0, -1, +1, other), fractions, answer forms in priority order, phantom shares")

# ---------------- E5 ----------------
x, n, s = [1, 3, 5], [10, 10, 10], [1, 2, 3]
ca = X.cochran_armitage(x, n, s)
assert abs(ca["z"] - 4 / np.sqrt(4.2)) < 1e-12 and 0 < ca["p_two_sided"] < 0.06
assert X.cochran_armitage([3, 3, 3], [10, 10, 10], s)["z"] == 0 and X.cochran_armitage([5, 3, 1], n, s)["z"] < 0
N = 200
dd = {0.0: fake(N=N, ans=np.full(N, 7))}
for p, k in ((0.1, 20), (0.5, 60), (1.0, 120)):                                # copy/anchor rate among last-corrupted: 10%, 30%, 60% of 200
    cat = ["copy_anchor"] * k + ["other"] * (N - k)
    dd[p] = fake(N=N, last_corrupt=np.ones(N, bool), e99=3, cat=cat, g1=np.zeros(N, bool))
o = X.e5(dd, X.cluster_weights(N, B=300, seed=2))
assert [o["rows"][p]["copy_per_sample"][0] for p in (0.1, 0.5, 1.0)] == [0.1, 0.3, 0.6]
assert o["rows"][0.5]["copy_per_error"][0] == 0.3 and o["rows"][0.1]["n"] == 200
assert o["rows"][0.1]["copy_per_sample"][1][0] < 0.1 < o["rows"][0.1]["copy_per_sample"][1][1]
assert o["trend"]["z"] > 5 and o["slope_per_0.1_p"][0] > 0.04 and o["slope_per_0.1_p"][1][0] > 0      # rising rate: clear positive trend
assert o["rows"][0.5]["placebo_per_sample"][0] == 0                                  # placebo answers (7) match no corrupted set
print("ok  E5: per-sample / per-error copy rates, placebo, Cochran-Armitage trend and slope")

# ---------------- report ----------------
N = 100
r0 = fake(N=N, g1=np.arange(N) < 40, ans=np.where(np.arange(N) < 40, 3 * 99 + 5, 3 * 99 + 6))
r5 = fake(N=N, last_corrupt=np.arange(N) >= 60, e99=4, g1=np.arange(N) < 30, cat=np.where(np.arange(N) >= 90, "copy_anchor", "other"),
          cs=[[3 * 99 + 4] if i >= 60 else [] for i in range(N)])
rd = {0.0: r0, 0.5: r5}
Wr = X.cluster_weights(N, B=60, seed=4)
fake_R = {"verify": {"samples": 200, "shown_totals_checked": 19800}, "e1": X.e1(rd, Wr), "e2": X.e2(rd, Wr, logistic=True),
          "e3": {"phantom": X.e3_phantom(rd, 20), "observed": X.e3_observed(rd, Wr)}, "e4": X.e4(rd, 10), "e5": X.e5(rd, Wr)}
md = X.report(fake_R)
assert md.split("\n")[0] == "# EXPLORATORY — NOT PRE-REGISTERED" and "Reconstruction check" in md
assert all(f"## E{k}." in md for k in range(1, 6)) and "matched-history" in md.lower()
assert X.summary(fake_R).split("\n")[0] == "EXPLORATORY — NOT PRE-REGISTERED" and "E5:" in X.summary(fake_R)
# the script writes only its own report file and never opens any existing result / frozen file for writing
src = (ROOT / "analysis" / "explore_1c_conditional.py").read_text(encoding="utf-8")
assert len(re.findall(r"write_text\(|open\([^)]*['\"][wa]b?['\"]", src)) == 1 and "OUT.write_text(" in src
assert X.OUT.name == "stage1c_exploratory_conditional.md" and X.OUT.parent == ROOT / "results"
print("ok  report header 'EXPLORATORY — NOT PRE-REGISTERED'; the script writes only results/stage1c_exploratory_conditional.md")
print("all explore_1c_conditional tests passed")
