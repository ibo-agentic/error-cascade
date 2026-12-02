"""EXPLORATORY - NOT PRE-REGISTERED. Conditional re-analysis of the Stage 1c data (build 89ebb1b5...).

Reads the stored per-sample records (runs/stage1c/extracted/stage1c-out), rebuilds the per-turn noise and shown totals from the keys
and the logged noise draws, and checks that rebuild against THEIR injection (pinned commit d95e009, imported via ec.sinha, not
copied). It never modifies the frozen analysis, the prereg or any existing result; it only writes
results/stage1c_exploratory_conditional.md.

Conventions: turn t = step t-1 (turns 1..99 are the shown history, turn 100 is the graded one). e_t = noise added to the shown total
of turn t (0 if no draw or a zero draw). G1 target = shown_99 + v; G2 target = true_99 + v.

    python analysis/explore_1c_conditional.py            (writes results/stage1c_exploratory_conditional.md)
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ec import sinha as S  # noqa: E402
from ec.task import load_dictionary  # noqa: E402

HEADER = "EXPLORATORY — NOT PRE-REGISTERED"
DATA = ROOT / "runs" / "stage1c" / "extracted" / "stage1c-out"
OUT = ROOT / "results" / "stage1c_exploratory_conditional.md"
B, SEED = 10_000, 20261202
N_PHANTOM = 1000
NOISE_VALUES = np.array([v for v in range(-S.NOISE_LEVEL, S.NOISE_LEVEL + 1) if v != 0])    # the non-zero noise distribution (uniform)
FORMS = ("follow (answer = shown_99 + v)", "repair (answer = true_99 + v)", "copy last shown total (= shown_99)",
         "copy last true total (= true_99)", "earlier corrupted shown total + v", "earlier corrupted shown total",
         "earlier true running total + v", "v alone", "other")


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2))


# ======================= loading and reconstruction =======================
def load_records(folder: Path = DATA) -> dict:
    recs = {}
    for f in sorted(Path(folder).glob("stage1c_p*.jsonl")):
        R = sorted((json.loads(l) for l in open(f, encoding="utf-8")), key=lambda r: r["sample"])
        recs[float(R[0]["p"])] = R
    return recs


def build(recs: dict, dictionary: dict) -> dict:
    """{p: arrays}. E / TR / SH are (N, 99): noise, true total and shown total of turns 1..99 (column t-1)."""
    out = {}
    for p, R in recs.items():
        N = len(R)
        E = np.zeros((N, 99), int)
        for i, r in enumerate(R):
            for step, d in r["draws"]:
                if step < 99:                                     # the draw at step 99 (the graded turn itself) never enters the history
                    E[i, step] = d
        TR = np.array([np.cumsum([dictionary[k] for k in r["keys"][:99]]) for r in R])
        d = {"N": N, "E": E, "TR": TR, "SH": TR + E, "v": np.array([r["value"] for r in R]),
             "ans": np.array([r["parsed"] if r["parsed"] is not None else -10**9 for r in R]),
             "g1": np.array([bool(r["g1"]) for r in R]), "g2": np.array([bool(r["g2"]) for r in R]),
             "cat": np.array([r["category"] for r in R]), "cs": [r["corrupted_shown"] for r in R], "keys": [r["keys"] for r in R]}
        for i, r in enumerate(R):                                 # the stored fields must agree with the rebuild
            assert d["SH"][i, 98] == r["shown_prev"] and d["TR"][i, 98] == r["true_prev"] and E[i, 98] == r["noise_prev"], (p, i)
        out[p] = d
    return out


def verify_against_paper(data: dict, mod, dictionary: dict) -> dict:
    """Rebuild every shown total with THEIR add_noise_to_ground_truth (same seeds) and compare with the reconstruction and the stored
    labels. Returns counts; raises on any difference."""
    p0 = next(iter(data.values()))
    entries = S.entries_for(dictionary, S.key_sequences(dictionary, p0["N"]))
    assert all(list(entries[i]["input"]) == list(p0["keys"][i]) for i in range(p0["N"])), "key sequences differ"
    n_totals = 0
    for p, d in data.items():
        ev = S.inject(mod, entries, p)
        for i in range(d["N"]):
            shown = np.array(S.shown_totals(ev, i)[:99])
            assert (shown == d["SH"][i]).all(), f"shown totals differ at p={p}, sample {i}"
            n_totals += 99
        draws = S.replay_draws(p, d["N"])
        for i in range(d["N"]):
            assert sorted((s, v) for s, v in draws[i] if s < 99 and v != 0) == [(t, int(d["E"][i, t])) for t in range(99) if d["E"][i, t]]
        for i in range(d["N"]):                                   # stored labels == the frozen grading rule applied to the rebuild
            rec = {"shown_prev": int(d["SH"][i, 98]), "true_prev": int(d["TR"][i, 98]), "value": int(d["v"][i]),
                   "noise_prev": int(d["E"][i, 98]), "corrupted_shown": d["cs"][i]}
            g = S.grade(rec, int(d["ans"][i]))
            assert (g["g1"], g["g2"], g["category"]) == (bool(d["g1"][i]), bool(d["g2"][i]), d["cat"][i]), (p, i)
    return {"samples": sum(d["N"] for d in data.values()), "shown_totals_checked": n_totals}


# ======================= bootstrap helpers =======================
def cluster_weights(N: int, B: int = B, seed: int = SEED) -> np.ndarray:
    """(B, N) multiplicities of a bootstrap over sample indices (= key sequences). A sample index keeps its row at every p, so all
    comparisons across p are paired."""
    idx = np.random.default_rng(seed).integers(0, N, (B, N))
    return np.stack([np.bincount(r, minlength=N) for r in idx]).astype(float)


def ratio_ci(W: np.ndarray, num: np.ndarray, den: np.ndarray):
    """Point estimate and percentile CI of sum(num) / sum(den) under the cluster bootstrap. num, den are per-sample vectors."""
    pt = num.sum() / den.sum() if den.sum() > 0 else float("nan")
    d = W @ den
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (W @ num) / d
    r = r[np.isfinite(r)]
    return pt, ([float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))] if len(r) else [float("nan")] * 2)


def ci(x: np.ndarray):
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else [float("nan")] * 2


# ======================= E1: last clean vs last corrupted =======================
def e1(data: dict, W: np.ndarray) -> dict:
    ps = sorted(data)
    d0 = data[ps[0]]
    assert ps[0] == 0.0
    g0 = d0["g1"].astype(float)
    ones = np.ones(d0["N"])
    out = {"p0_acc": ratio_ci(W, g0, ones), "rows": {}}
    for p in ps:
        d = data[p]
        clean = (d["E"][:, 98] == 0).astype(float)
        cor = 1 - clean
        g = d["g1"].astype(float)
        row = {"n_clean": int(clean.sum()), "n_corrupt": int(cor.sum()),
               "acc_clean": ratio_ci(W, g * clean, clean), "acc_corrupt": ratio_ci(W, g * cor, cor)}
        if p > 0:
            pt, _ = ratio_ci(W, g * clean, clean)
            den = W @ clean
            with np.errstate(invalid="ignore", divide="ignore"):
                diff = (W @ (g * clean)) / den - (W @ g0) / (W @ ones)
            row["clean_minus_p0"] = (pt - out["p0_acc"][0], ci(diff))
            with np.errstate(invalid="ignore", divide="ignore"):                  # same samples: their own p = 0 outcome
                same = (W @ ((g - g0) * clean)) / den
            row["clean_minus_p0_same_samples"] = (float(((g - g0) * clean).sum() / clean.sum()), ci(same))
        out["rows"][p] = row
    return out


# ======================= E2: regressions among last-clean samples =======================
def design(data: dict):
    """Rows: last-clean samples with p > 0. Returns dict of arrays (y, cluster id i, p-fixed-effect dummies, counts)."""
    ys, ids, pf, A, Bn, A93, C = [], [], [], [], [], [], []
    ps = [p for p in sorted(data) if p > 0]
    for p in ps:
        d = data[p]
        m = d["E"][:, 98] == 0
        nz = d["E"] != 0
        ys += list(d["g1"][m].astype(float)); ids += list(np.nonzero(m)[0])
        pf += [ps.index(p)] * int(m.sum())
        A += list(nz[m, :98].sum(1)); Bn += list(nz[m, 93:98].sum(1)); A93 += list(nz[m, :93].sum(1)); C += list(nz[m, 93:98].astype(float))
    y = np.array(ys)
    FE = np.eye(len(ps))[np.array(pf)]
    return {"y": y, "id": np.array(ids), "FE": FE, "A": np.array(A, float), "B": np.array(Bn, float), "A93": np.array(A93, float),
            "C": np.array(C, float), "ps": ps}


def wls(X, y, w):
    XtW = X.T * w
    return np.linalg.solve(XtW @ X + 1e-9 * np.eye(X.shape[1]), XtW @ y)


def logit(X, y, w, lam=1e-4, iters=40):
    """Weighted logistic regression by IRLS with a tiny ridge (keeps a fixed-effect cell with no successes finite)."""
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = np.clip(X @ beta, -30, 30)
        mu = expit(eta)
        var = np.maximum(mu * (1 - mu), 1e-9)
        z = eta + (y - mu) / var
        XtW = X.T * (w * var)
        new = np.linalg.solve(XtW @ X + lam * np.eye(X.shape[1]), XtW @ z)
        if np.abs(new - beta).max() < 1e-8:
            beta = new
            break
        beta = new
    return beta


def e2(data: dict, W: np.ndarray, logistic: bool = True) -> dict:
    D = design(data)
    FE, y, ids = D["FE"], D["y"], D["id"]
    k = FE.shape[1]
    specs = {"A: corrupted turns among 1..98 (per 10)": (np.column_stack([FE, D["A"]]), 10.0),
             "B: corrupted turns among 94..98 (per turn)": (np.column_stack([FE, D["B"]]), 1.0),
             "C1: corrupted turns among 1..93 (per 10), with C2": (np.column_stack([FE, D["A93"], D["B"]]), 10.0),
             "D: turn 98 corrupted (distance 2)": (np.column_stack([FE, D["C"][:, 4]]), 1.0),
             "E: each of turns 94..98 corrupted (one model)": (np.column_stack([FE, D["C"]]), 1.0)}
    out = {"n_rows": int(len(y)), "n_samples": int(len(np.unique(ids))), "ps": D["ps"], "lpm": {}, "logit": {}}
    Wr = W[:, ids]                                                # bootstrap weight of every row (its sample index)
    for name, (X, scale) in specs.items():
        beta = wls(X, y, np.ones(len(y)))
        boots = np.array([wls(X, y, Wr[b]) for b in range(W.shape[0])])
        out["lpm"][name] = [{"coef_name": nm, "est": float(beta[k + j] * scale), "ci": [x * scale for x in ci(boots[:, k + j])]}
                            for j, nm in enumerate(_names(name))]
    if logistic:
        for name in (list(specs)[0], list(specs)[1], list(specs)[3]):
            X, scale = specs[name]
            beta = logit(X, y, np.ones(len(y)))
            boots = np.array([logit(X, y, Wr[b]) for b in range(W.shape[0])])
            out["logit"][name] = [{"coef_name": nm, "log_odds": float(beta[k + j] * scale), "ci": [x * scale for x in ci(boots[:, k + j])],
                                   "odds_ratio": float(np.exp(beta[k + j] * scale))} for j, nm in enumerate(_names(name))]
    return out


def _names(spec: str):
    if spec.startswith("C1"):
        return ["turns 1..93 (per 10)", "turns 94..98 (per turn)"]
    if spec.startswith("E"):
        return [f"turn {t} corrupted" for t in range(94, 99)]
    return [spec.split(":")[1].strip()]


# ======================= the copy/anchor rule and phantom draws (E3) =======================
def classify_vec(ans, shown, true, v, W1, W2=None):
    """Vectorised S.classify for a corrupted set made of ONE shown total W1 (and optionally W2): same order of rules: correct, repair,
    copy_anchor (answer in {W, W+v}), other. Returns an array of labels."""
    lab = np.full(len(ans), "other", dtype=object)
    cp = (ans == W1) | (ans == W1 + v)
    if W2 is not None:
        cp |= (ans == W2) | (ans == W2 + v)
    lab[cp] = "copy_anchor"
    lab[ans == true + v] = "repair"
    lab[ans == shown + v] = "correct"
    return lab


def e3_phantom(data: dict, n_draw: int = N_PHANTOM, seed: int = SEED) -> dict:
    """For every wrong (G1) answer at p = 0 draw a phantom non-zero noise e* for the last shown total (turn 99), so the phantom shown total
    is true_99 + e*, and apply the frozen rule. Fraction labelled copy/anchor among phantom G1 errors, over n_draw draws."""
    d = data[0.0]
    wrong = ~d["g1"]
    ans, true, v = d["ans"][wrong], d["TR"][wrong, 98], d["v"][wrong]
    rng = np.random.default_rng(seed)
    frac, follow, frac_all = [], [], []
    for _ in range(n_draw):
        e = rng.choice(NOISE_VALUES, size=len(ans))
        lab = classify_vec(ans, true + e, true, v, true + e)
        copy, corr = (lab == "copy_anchor").sum(), (lab == "correct").sum()
        err = len(ans) - corr
        frac.append(copy / err); follow.append(corr / len(ans)); frac_all.append(copy / len(ans))
    f = lambda a: {"mean": float(np.mean(a)), "p2.5": float(np.percentile(a, 2.5)), "p97.5": float(np.percentile(a, 97.5))}
    return {"n_wrong_p0": int(wrong.sum()), "n_draws": n_draw, "copy_among_phantom_errors": f(frac),
            "copy_among_all_wrong": f(frac_all), "phantom_follow_share": f(follow)}


def e3_observed(data: dict, W: np.ndarray) -> dict:
    """Per p > 0: copy/anchor fraction among G1 errors on last-corrupted samples (observed) and the matched-history placebo: the SAME samples'
    p = 0 wrong answers classified with the stored corrupted-shown set of that sample at p (frozen S.classify)."""
    d0 = data[0.0]
    out = {}
    for p in sorted(data):
        if p == 0:
            continue
        d = data[p]
        cor = d["E"][:, 98] != 0
        err = cor & ~d["g1"]
        obs_num = (d["cat"] == "copy_anchor") & err
        row = {"n_last_corrupted": int(cor.sum()), "n_errors": int(err.sum()),
               "observed_copy_among_errors": ratio_ci(W, obs_num.astype(float), err.astype(float))}
        pl = np.zeros(d["N"]); pl_err = np.zeros(d["N"])
        for i in np.nonzero(cor & ~d0["g1"])[0]:                  # samples last-corrupted at p whose p=0 answer was wrong
            lab = S.classify(int(d0["ans"][i]), int(d["SH"][i, 98]), int(d["TR"][i, 98]), int(d["v"][i]), d["cs"][i])
            if lab != "correct":
                pl_err[i] = 1
                pl[i] = lab == "copy_anchor"
        row["matched_placebo_copy_among_errors"] = ratio_ci(W, pl, pl_err)
        row["matched_placebo_n"] = int(pl_err.sum())
        out[p] = row
    return out


# ======================= E4: answer offsets and answer forms =======================
def r_units(ans, shown, v, e):
    """(answer - G1 target) / e as an exact fraction string-able Fraction."""
    return [Fraction(int(a) - int(s) - int(vv), int(ee)) for a, s, vv, ee in zip(ans, shown, v, e)]


def r_table(rs) -> dict:
    c = Counter(rs)
    n = len(rs)
    return {"n": n, "follow_0": c[Fraction(0)], "repair_-1": c[Fraction(-1)], "plus_1": c[Fraction(1)],
            "other": n - c[Fraction(0)] - c[Fraction(-1)] - c[Fraction(1)],
            "top": [(str(k), v) for k, v in c.most_common(8)]}


def answer_form(a, shown, true, v, SH_row, TR_row, E_row):
    """First matching form in FORMS' priority order (exclusive labels)."""
    t99 = 98
    if a == shown[t99] + v:
        return 0
    if a == true[t99] + v:
        return 1
    if a == shown[t99]:
        return 2
    if a == true[t99]:
        return 3
    bad = [t for t in range(98) if E_row[t] != 0]
    if any(a == SH_row[t] + v for t in bad):
        return 4
    if any(a == SH_row[t] for t in bad):
        return 5
    if any(a == TR_row[t] + v for t in range(98)):
        return 6
    if a == v:
        return 7
    return 8


def e4(data: dict, n_draw: int = N_PHANTOM, seed: int = SEED) -> dict:
    out = {"observed": {}, "forms": {}, "phantom": {}}
    pooled_r, pooled_f = [], Counter()
    for p in sorted(data):
        if p == 0:
            continue
        d = data[p]
        idx = np.nonzero(d["E"][:, 98] != 0)[0]
        rs = r_units(d["ans"][idx], d["SH"][idx, 98], d["v"][idx], d["E"][idx, 98])
        out["observed"][p] = r_table(rs)
        fc = Counter(answer_form(int(d["ans"][i]), d["SH"][i], d["TR"][i], int(d["v"][i]), d["SH"][i], d["TR"][i], d["E"][i]) for i in idx)
        out["forms"][p] = {FORMS[k]: fc[k] for k in range(len(FORMS))}
        pooled_r += rs; pooled_f += fc
    out["observed"]["pooled"] = r_table(pooled_r)
    out["forms"]["pooled"] = {FORMS[k]: pooled_f[k] for k in range(len(FORMS))}
    d0 = data[0.0]
    rng = np.random.default_rng(seed)
    for label, mask in (("all p=0 answers", np.ones(d0["N"], bool)), ("p=0 wrong answers", ~d0["g1"])):
        idx = np.nonzero(mask)[0]
        ans, true, v = d0["ans"][idx], d0["TR"][idx, 98], d0["v"][idx]
        acc = Counter(); forms = Counter()
        for _ in range(n_draw):
            e = rng.choice(NOISE_VALUES, size=len(idx))
            delta = ans - (true + e + v)                                   # answer - phantom G1 target
            acc["follow_0"] += int((delta == 0).sum()); acc["repair_-1"] += int((delta == -e).sum()); acc["plus_1"] += int((delta == e).sum())
            f2 = np.array([answer_form(int(a), np.append(d0["SH"][i, :98], t + ee), np.append(d0["TR"][i, :98], t), int(vv), d0["SH"][i],
                                       d0["TR"][i], np.zeros(99, int)) for a, t, vv, i, ee in zip(ans, true, v, idx, e)]) if _ == 0 else None
            if f2 is not None:
                forms.update(f2.tolist())
        n = len(idx)
        if n == 0:                                                         # empty population (e.g. no wrong answers): nothing to tabulate
            out["phantom"][label] = {"n": 0, "mean_share": {k: float("nan") for k in ("follow_0", "repair_-1", "plus_1", "other")},
                                     "forms_one_draw": {f: 0 for f in FORMS}}
            continue
        acc["other"] = n_draw * n - acc["follow_0"] - acc["repair_-1"] - acc["plus_1"]
        out["phantom"][label] = {"n": n, "mean_share": {k: acc[k] / (n_draw * n) for k in ("follow_0", "repair_-1", "plus_1", "other")},
                                 "forms_one_draw": {FORMS[k]: forms[k] for k in range(len(FORMS))}}
    return out


# ======================= E5: copy/anchor rate vs p =======================
def cochran_armitage(x, n, scores) -> dict:
    """Cochran-Armitage trend test (normal approximation) for proportions x/n across ordered groups with the given scores."""
    x, n, s = map(lambda a: np.asarray(a, float), (x, n, scores))
    N, pbar = n.sum(), x.sum() / n.sum()
    T = (s * (x - n * pbar)).sum()
    var = pbar * (1 - pbar) * ((n * s**2).sum() - (n * s).sum() ** 2 / N)
    z = T / np.sqrt(var) if var > 0 else float("nan")
    return {"z": float(z), "p_two_sided": float(2 * norm_sf(abs(z))) if np.isfinite(z) else float("nan")}


def e5(data: dict, W: np.ndarray) -> dict:
    d0 = data[0.0]
    ps = [p for p in sorted(data) if p > 0]
    rows, xs, ns, rows_x, rows_p, rows_i = {}, [], [], [], [], []
    for p in ps:
        d = data[p]
        cor = (d["E"][:, 98] != 0)
        cp = ((d["cat"] == "copy_anchor") & cor).astype(float)
        err = (cor & ~d["g1"]).astype(float)
        # matched placebo per last-corrupted sample: its own p = 0 answer classified with its stored corrupted set at p
        pl = np.zeros(d["N"])
        for i in np.nonzero(cor)[0]:
            pl[i] = S.classify(int(d0["ans"][i]), int(d["SH"][i, 98]), int(d["TR"][i, 98]), int(d["v"][i]), d["cs"][i]) == "copy_anchor"
        rows[p] = {"n": int(cor.sum()), "copy_per_sample": ratio_ci(W, cp, cor.astype(float)), "copy_per_error": ratio_ci(W, cp, err),
                   "placebo_per_sample": ratio_ci(W, pl, cor.astype(float))}
        den = W @ cor.astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            ex = (W @ cp) / den - (W @ pl) / den
        rows[p]["excess_over_placebo"] = (rows[p]["copy_per_sample"][0] - rows[p]["placebo_per_sample"][0], ci(ex))
        xs.append(int(cp.sum())); ns.append(int(cor.sum()))
        rows_x += list(cp[cor]); rows_p += [p] * int(cor.sum()); rows_i += list(np.nonzero(cor)[0])
    X = np.column_stack([np.ones(len(rows_x)), np.array(rows_p)])
    yv, idv = np.array(rows_x), np.array(rows_i)
    beta = wls(X, yv, np.ones(len(yv)))
    boots = np.array([wls(X, yv, W[b, idv]) for b in range(W.shape[0])])
    return {"rows": rows, "trend": cochran_armitage(xs, ns, ps), "slope_per_0.1_p": (float(beta[1] * 0.1), [x * 0.1 for x in ci(boots[:, 1])])}


# ======================= report =======================
pc = lambda x: f"{100 * x:.1f}"
cif = lambda c: f"[{100 * c[0]:.1f}, {100 * c[1]:.1f}]"
cipp = lambda c: f"[{100 * c[0]:+.1f}, {100 * c[1]:+.1f}]"


def report(R: dict) -> str:
    L = [f"# {HEADER}", "", "# Stage 1c conditional re-analysis: does corrupting the LAST shown total, or earlier ones, change the turn-100 answer?", "",
         "**This is exploratory.** It was written after seeing the pre-registered Stage 1c result (R1 passes, R2 fails). Nothing here is a decision, "
         "there is no multiplicity correction, and nothing changes the frozen analysis. Data: build `89ebb1b5…`, Qwen3-8B, 400 samples per p. "
         "CIs: cluster bootstrap over the 400 sample indices (= key sequences), 10,000 resamples, seed 20261202; a sample index keeps its row "
         "at every p, so comparisons across p are paired.", "",
         f"**Reconstruction check:** {R['verify']['samples']} samples ({R['verify']['shown_totals_checked']:,} shown totals) rebuilt from the keys and the "
         "logged noise draws match THEIR `add_noise_to_ground_truth` (pinned commit d95e009, imported) exactly, and the stored G1/G2/category labels equal the "
         "frozen grading rule applied to the rebuild.", "", "Terms: turn t = step t-1; e_t = noise on the shown total of turn t; 'last clean' = e_99 = 0 (no draw or a zero draw); "
         "G1 = answer equals the shown total of turn 99 plus v; G2 = answer equals the true total plus v.", "",
         "## E1. Last clean vs last corrupted", "", f"p = 0 G1 accuracy (all 400): {pc(R['e1']['p0_acc'][0])}% {cif(R['e1']['p0_acc'][1])}", "",
         "| p | n last clean | G1 acc, last clean [CI] | clean − p=0 (all) [CI] | clean − p=0 on the same samples [CI] | n last corrupted | G1 acc, last corrupted [CI] |",
         "|---|---|---|---|---|---|---|"]
    for p, r in R["e1"]["rows"].items():
        dif = f"{100 * r['clean_minus_p0'][0]:+.1f} {cipp(r['clean_minus_p0'][1])}" if p > 0 else "–"
        same = f"{100 * r['clean_minus_p0_same_samples'][0]:+.1f} {cipp(r['clean_minus_p0_same_samples'][1])}" if p > 0 else "–"
        cor = f"{pc(r['acc_corrupt'][0])} {cif(r['acc_corrupt'][1])}" if r["n_corrupt"] else "–"
        L.append(f"| {p} | {r['n_clean']} | {pc(r['acc_clean'][0])} {cif(r['acc_clean'][1])} | {dif} | {same} | {r['n_corrupt']} | {cor} |")
    L += ["", f"## E2. Last-clean samples pooled over p > 0 (n = {R['e2']['n_rows']} rows, {R['e2']['n_samples']} distinct sample indices), p fixed effects", "",
          "Linear probability model (LPM): G1 correct on the corrupted-turn counts. Slopes are percentage points of G1 accuracy.", "",
          "| model | term | LPM slope (pp) [CI] |", "|---|---|---|"]
    for name, rows in R["e2"]["lpm"].items():
        for r in rows:
            L.append(f"| {name} | {r['coef_name']} | {100 * r['est']:+.2f} {cipp(r['ci'])} |")
    L += ["", "Logistic check (same fixed effects, tiny ridge 1e-4): log-odds slope and odds ratio.", "", "| model | term | log-odds [CI] | odds ratio |", "|---|---|---|---|"]
    for name, rows in R["e2"]["logit"].items():
        for r in rows:
            L.append(f"| {name} | {r['coef_name']} | {r['log_odds']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] | {r['odds_ratio']:.2f} |")
    ph = R["e3"]["phantom"]
    L += ["", "## E3. Is copy/anchor more common than chance?", "",
          f"**Placebo (as specified).** For each of the {ph['n_wrong_p0']} wrong answers at p = 0, a phantom non-zero noise (uniform over ±1..±10) is put on the last shown "
          f"total and the frozen copy/anchor rule is applied. Over {ph['n_draws']} phantom draws, the fraction labelled copy/anchor among phantom G1 errors is "
          f"**{pc(ph['copy_among_phantom_errors']['mean'])}%** (2.5/97.5 percentiles {pc(ph['copy_among_phantom_errors']['p2.5'])}–{pc(ph['copy_among_phantom_errors']['p97.5'])}%); "
          f"among all {ph['n_wrong_p0']} wrong answers {pc(ph['copy_among_all_wrong']['mean'])}% ({pc(ph['copy_among_all_wrong']['p2.5'])}–{pc(ph['copy_among_all_wrong']['p97.5'])}%). "
          f"The share of phantom 'follow' (answer equals the phantom G1 target, so not an error) is {pc(ph['phantom_follow_share']['mean'])}%.", "",
          "**Matched-history placebo (added; not in your spec).** The single-phantom placebo has one corrupted total, but the real rule also counts every earlier corrupted "
          "total, so chance matches rise with p. Here the same samples' p = 0 wrong answers are classified with the stored corrupted-shown set of that sample at p "
          "(frozen `classify`).", "",
          "| p | n last corrupted | n G1 errors | observed copy/anchor among errors [CI] | matched-history placebo among errors [CI] (n) |", "|---|---|---|---|---|"]
    for p, r in R["e3"]["observed"].items():
        L.append(f"| {p} | {r['n_last_corrupted']} | {r['n_errors']} | {pc(r['observed_copy_among_errors'][0])}% {cif(r['observed_copy_among_errors'][1])} | "
                 f"{pc(r['matched_placebo_copy_among_errors'][0]) + '% ' + cif(r['matched_placebo_copy_among_errors'][1]) if r['matched_placebo_n'] else '–'} ({r['matched_placebo_n']}) |")
    L += ["", "## E4. Where do last-corrupted answers land? d = answer − G1 target, in units of e_99", "",
          "d/e = 0 means the answer follows the shown total (G1 correct); d/e = −1 means the answer is the true total + v (a repair); d/e = +1 means the answer overshoots by e_99.", "",
          "| p | n | follow (0) | repair (−1) | overshoot (+1) | other | most common d/e (value: count) |", "|---|---|---|---|---|---|---|"]
    for p, r in R["e4"]["observed"].items():
        L.append(f"| {p} | {r['n']} | {r['follow_0']} | {r['repair_-1']} | {r['plus_1']} | {r['other']} | {', '.join(f'{k}: {v}' for k, v in r['top'][:6])} |")
    L += ["", "**Phantom draws at p = 0** (1,000 draws, mean shares; phantom noise on the last shown total):", "", "| population | n | follow (0) | repair (−1) | overshoot (+1) | other |", "|---|---|---|---|---|---|"]
    for label, r in R["e4"]["phantom"].items():
        m = r["mean_share"]
        L.append(f"| {label} | {r['n']} | {pc(m['follow_0'])}% | {pc(m['repair_-1'])}% | {pc(m['plus_1'])}% | {pc(m['other'])}% |")
    L += ["", "**Answer forms** on last-corrupted samples (exclusive, first match in this order; the later 'earlier-total' forms can also match by chance, more so at high p):", "",
          "| form | " + " | ".join(str(p) for p in R["e4"]["forms"]) + " |", "|---|" + "---|" * len(R["e4"]["forms"])]
    for f in FORMS:
        L.append(f"| {f} | " + " | ".join(str(R["e4"]["forms"][p][f]) for p in R["e4"]["forms"]) + " |")
    L += ["", "Phantom p = 0 answer forms (one draw per answer; the phantom has only a last-turn corruption, so the 'earlier corrupted' forms cannot occur):", "",
          "| form | " + " | ".join(R["e4"]["phantom"]) + " |", "|---|" + "---|" * len(R["e4"]["phantom"])]
    for f in FORMS:
        L.append(f"| {f} | " + " | ".join(str(R["e4"]["phantom"][k]["forms_one_draw"][f]) for k in R["e4"]["phantom"]) + " |")
    t = R["e5"]["trend"]
    L += ["", "## E5. Copy/anchor rate among last-corrupted samples vs p", "",
          "| p | n last corrupted | copy/anchor per sample [CI] | per G1 error [CI] | matched-history placebo per sample [CI] | excess over placebo (pp) [CI] |", "|---|---|---|---|---|---|"]
    for p, r in R["e5"]["rows"].items():
        L.append(f"| {p} | {r['n']} | {pc(r['copy_per_sample'][0])}% {cif(r['copy_per_sample'][1])} | {pc(r['copy_per_error'][0])}% {cif(r['copy_per_error'][1])} | "
                 f"{pc(r['placebo_per_sample'][0])}% {cif(r['placebo_per_sample'][1])} | {100 * r['excess_over_placebo'][0]:+.1f} {cipp(r['excess_over_placebo'][1])} |")
    s = R["e5"]["slope_per_0.1_p"]
    L += ["", f"Cochran–Armitage trend test over p (scores = p, per-sample counts): z = {t['z']:.2f}, two-sided p = {t['p_two_sided']:.3g}. "
          f"LPM slope of the per-sample rate: {100 * s[0]:+.2f} pp per +0.1 of p {cipp(s[1])}.", "",
          "Caveat for E5: the copy/anchor label counts matches with every earlier corrupted shown total, so its chance rate rises with p by construction (see the placebo column).", ""]
    return "\n".join(L)


def summary(R: dict) -> str:
    e1r = R["e1"]["rows"]
    p_last = {p: r for p, r in e1r.items() if p > 0}
    worst = max(p_last, key=lambda p: abs(p_last[p]["clean_minus_p0"][0]))
    lp = R["e2"]["lpm"]
    a = lp[list(lp)[0]][0]; b = lp[list(lp)[1]][0]; dd = lp[list(lp)[3]][0]
    ph = R["e3"]["phantom"]["copy_among_phantom_errors"]
    ob = R["e3"]["observed"]; pmax = max(ob)
    o4 = R["e4"]["observed"]["pooled"]
    t = R["e5"]["trend"]
    return "\n".join([
        f"{HEADER}", "",
        f"E1: with the last total clean, G1 accuracy at p>0 differs from p=0 by {', '.join(f'{100 * e1r[p]['clean_minus_p0'][0]:+.1f} pp (p={p})' for p in p_last)}; "
        f"the largest gap is at p={worst}.",
        f"E2: among last-clean samples, each extra 10 corrupted turns in 1..98 changes G1 accuracy by {100 * a['est']:+.2f} pp {cipp(a['ci'])}; each corrupted turn in 94..98 by "
        f"{100 * b['est']:+.2f} pp {cipp(b['ci'])}; turn 98 corrupted by {100 * dd['est']:+.2f} pp {cipp(dd['ci'])}.",
        f"E3: chance copy/anchor among phantom errors at p=0 is {pc(ph['mean'])}% ({pc(ph['p2.5'])}-{pc(ph['p97.5'])}%); observed among errors on last-corrupted samples "
        f"is {pc(ob[min(ob)]['observed_copy_among_errors'][0])}% at p={min(ob)} up to {pc(ob[pmax]['observed_copy_among_errors'][0])}% at p={pmax}.",
        f"E4: on last-corrupted samples pooled over p>0, {o4['follow_0']} of {o4['n']} answers follow the shown total, {o4['repair_-1']} repair, {o4['plus_1']} overshoot, {o4['other']} land elsewhere.",
        f"E5: copy/anchor per last-corrupted sample rises with p (trend z = {t['z']:.2f}, p = {t['p_two_sided']:.3g}); see the placebo column for how much of that is chance."])


def run(folder: Path = DATA, B_: int = B, n_draw: int = N_PHANTOM, check_paper: bool = True, logistic: bool = True) -> dict:
    dictionary = load_dictionary()
    data = build(load_records(folder), dictionary)
    verify = verify_against_paper(data, S.paper_module(S.fetch_paper(ROOT / "runs" / "paper_code_d95e009")), dictionary) if check_paper else {"samples": 0, "shown_totals_checked": 0}
    W = cluster_weights(data[0.0]["N"], B_)
    return {"verify": verify, "e1": e1(data, W), "e2": e2(data, W, logistic), "e3": {"phantom": e3_phantom(data, n_draw), "observed": e3_observed(data, W)},
            "e4": e4(data, n_draw), "e5": e5(data, W)}


def main(argv=None) -> int:
    R = run()
    OUT.write_text(report(R), encoding="utf-8", newline="\n")
    print(summary(R))
    print(f"\nwritten: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
