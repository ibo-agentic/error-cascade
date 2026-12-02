"""EXPLORATORY - NOT PRE-REGISTERED. Second re-analysis of the Stage 1c data (build 89ebb1b5...): is the turn-100 answer governed by
a simple rule about the history's step noise?

Builds on analysis/explore_1c_conditional.py (imported: its exact reconstruction of every per-turn shown total, checked against THEIR
code at commit d95e009). Never modifies a frozen file or an existing result; it only writes results/stage1c_exploratory_rule.md.

Definitions (per sample): e_t = shown_t - true_t for turns 1..99. Step noise n_t = e_t - e_{t-1} for t = 2..99 (a consistent step is
n_t = 0). g = shown_99 + v_100 (the G1 target). Offset o = answer - g (parseable integer answers only; a G1 error has o != 0).

    python analysis/explore_1c_rule.py            (writes results/stage1c_exploratory_rule.md)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis"))
import explore_1c_conditional as C  # noqa: E402
from ec import sinha as S  # noqa: E402
from ec.task import load_dictionary  # noqa: E402

HEADER = "EXPLORATORY — NOT PRE-REGISTERED"
OUT = ROOT / "results" / "stage1c_exploratory_rule.md"
B, SEED = 10_000, 20261203
N_PERM = 1000
WINDOWS = (1, 3, 5, 10, 20)
RECENT = (1, 3, 10)
MAXO = 30                                     # offsets histogrammed on [-30, 30]
NOFF = 2 * MAXO + 1
UNPARSED = -10**9


# ======================= derived per-sample quantities =======================
def derive(data: dict) -> dict:
    """Adds, per p: NS (N, 98) step noise n_t (column t-2), counts, the G1 target g and the offset o (NaN-free: parsed mask)."""
    out = {}
    for p, d in data.items():
        E = d["E"]
        NS = E[:, 1:] - E[:, :-1]                                  # n_t = e_t - e_{t-1}, t = 2..99  -> column t-2
        g = d["SH"][:, 98] + d["v"]
        parsed = d["ans"] != UNPARSED
        o = np.where(parsed, d["ans"] - g, 0)
        x = dict(d)
        x.update({"NS": NS, "g": g, "o": o, "parsed": parsed, "corr98": (E[:, :98] != 0).sum(1), "cons_all": (NS == 0).sum(1),
                  "clean99": (E[:, 98] == 0), "cons_w": {w: (NS[:, 98 - w:] == 0).sum(1) for w in WINDOWS}})
        out[p] = x
    return out


# ======================= batched logistic regression (cluster-bootstrap speed) =======================
def logit_batch(X: np.ndarray, y: np.ndarray, Wr: np.ndarray, lam: float = 1e-4, iters: int = 30, chunk: int = 500) -> np.ndarray:
    """Weighted logistic regression (IRLS, tiny ridge) for many weight vectors at once. Wr: (b, n) row weights; returns (b, p)."""
    out = []
    p = X.shape[1]
    for s in range(0, Wr.shape[0], chunk):
        w = Wr[s:s + chunk]
        beta = np.zeros((w.shape[0], p))
        for _ in range(iters):
            eta = np.clip(beta @ X.T, -30, 30)
            mu = expit(eta)
            var = np.maximum(mu * (1 - mu), 1e-9)
            z = eta + (y[None, :] - mu) / var
            ww = w * var
            A = ((ww[:, :, None] * X[None]).transpose(0, 2, 1) @ X) + lam * np.eye(p)
            r = (ww * z) @ X
            new = np.linalg.solve(A, r[..., None])[..., 0]
            done = np.abs(new - beta).max() < 1e-7
            beta = new
            if done:
                break
        out.append(beta)
    return np.vstack(out)


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit_fit(X, y, w=None):
    return logit_batch(X, y, (np.ones(len(y)) if w is None else w)[None])[0]


def loglik(beta, X, y, w):
    """(b,) weighted log-likelihood of rows (X, y) under each coefficient vector; w: (b, n) or (n,)."""
    mu = np.clip(expit(np.atleast_2d(beta) @ X.T), 1e-12, 1 - 1e-12)
    return (np.atleast_2d(w) * (y[None] * np.log(mu) + (1 - y[None]) * np.log(1 - mu))).sum(1)


# ======================= E6a: consistent-step model =======================
def rows(D: dict) -> dict:
    """All samples at all p stacked: outcome, cluster id (sample index), p index, and the predictors in their reporting units."""
    ps = sorted(D)
    cols = {k: [] for k in ("y", "id", "pi", "corr", "cons", "clean99", "corr_raw", "cons_raw")} | {f"w{w}": [] for w in WINDOWS}
    for k, p in enumerate(ps):
        d = D[p]
        n = d["N"]
        cols["y"] += list(d["g1"].astype(float)); cols["id"] += list(range(n)); cols["pi"] += [k] * n
        cols["corr"] += list(d["corr98"] / 10); cols["cons"] += list(d["cons_all"] / 10); cols["clean99"] += list(d["clean99"].astype(float))
        cols["corr_raw"] += list(d["corr98"]); cols["cons_raw"] += list(d["cons_all"])
        for w in WINDOWS:
            cols[f"w{w}"] += list(d["cons_w"][w].astype(float))
    out = {k: np.array(v, float) for k, v in cols.items()}
    out["id"] = out["id"].astype(int); out["pi"] = out["pi"].astype(int); out["ps"] = ps
    return out


def specs() -> dict:
    """name -> list of (term label, column key). Separate models first, then joint ones."""
    S1 = {"i: corrupted turns 1..98 (per 10)": [("corrupted turns (per 10)", "corr")],
          "ii: consistent steps t=2..99 (per 10)": [("consistent steps (per 10)", "cons")]}
    for w in WINDOWS:
        S1[f"iii: consistent steps in last {w} (per step)"] = [(f"consistent steps in last {w}", f"w{w}")]
    S1["iv: turn 99 clean"] = [("turn 99 clean", "clean99")]
    J = {"joint i+iv": [("corrupted turns (per 10)", "corr"), ("turn 99 clean", "clean99")],
         "joint ii+iv": [("consistent steps (per 10)", "cons"), ("turn 99 clean", "clean99")],
         "joint i+ii": [("corrupted turns (per 10)", "corr"), ("consistent steps (per 10)", "cons")],
         "joint i+ii+iv": [("corrupted turns (per 10)", "corr"), ("consistent steps (per 10)", "cons"), ("turn 99 clean", "clean99")]}
    for w in WINDOWS:
        J[f"joint i+iii({w})+iv"] = [("corrupted turns (per 10)", "corr"), (f"consistent steps in last {w}", f"w{w}"), ("turn 99 clean", "clean99")]
    return {**S1, **J}


def design_matrix(R: dict, keys: list, fe: bool) -> np.ndarray:
    cols = [R[k] for k in keys]
    base = np.eye(len(R["ps"]))[R["pi"]] if fe else np.ones((len(R["y"]), 1))
    return np.column_stack([base] + cols) if cols else base


def e6a_coefficients(R: dict, W: np.ndarray, fe: bool) -> dict:
    out = {}
    Wr = W[:, R["id"]]
    nb = len(R["ps"]) if fe else 1
    for name, terms in specs().items():
        X = design_matrix(R, [k for _, k in terms], fe)
        beta = logit_fit(X, R["y"])
        boots = logit_batch(X, R["y"], Wr)
        out[name] = [{"term": lab, "log_odds": float(beta[nb + j]), "ci": C.ci(boots[:, nb + j]), "odds_ratio": float(np.exp(beta[nb + j]))}
                     for j, (lab, _) in enumerate(terms)]
    return out


def lopo_models() -> dict:
    sp = specs()
    m = {"intercept only": [], "p (linear)": ["__p"]}
    m.update({name: [k for _, k in terms] for name, terms in sp.items()})
    return m


def lopo(R: dict, W: np.ndarray | None, models: dict | None = None, ref: str = "i: corrupted turns 1..98 (per 10)", boot_models=()) -> dict:
    """Leave-one-p-out predictive log-likelihood (no p fixed effects: train on the other p values, predict the held-out p). Point
    estimates for every model; for `boot_models` also the cluster-bootstrap CI of the per-sample difference vs `ref`."""
    models = models or lopo_models()
    pnum = np.array(R["ps"])[R["pi"]]
    R = {**R, "__p": pnum}
    n = len(R["y"])
    out = {"per_model": {}, "per_p": {}, "diff_vs_ref": {}}
    folds = [(R["pi"] != k, R["pi"] == k) for k in range(len(R["ps"]))]

    def total(keys, Wb):
        """(b,) total held-out log-likelihood summed over the folds; Wb (b, n) row weights."""
        X = design_matrix(R, keys, fe=False)
        tot, per = np.zeros(Wb.shape[0]), []
        for tr, te in folds:
            beta = logit_batch(X[tr], R["y"][tr], Wb[:, tr])
            ll = loglik(beta, X[te], R["y"][te], Wb[:, te])
            tot += ll; per.append(ll)
        return tot, per
    ones = np.ones((1, n))
    ll_ref = None
    for name, keys in models.items():
        tot, per = total(keys, ones)
        out["per_model"][name] = float(tot[0] / n)
        out["per_p"][name] = {str(p): float(per[k][0] / (R["pi"] == k).sum()) for k, p in enumerate(R["ps"])}
    if W is not None and boot_models:
        Wr = W[:, R["id"]]
        ref_tot, _ = total(models[ref], Wr)
        for name in boot_models:
            tot, _ = total(models[name], Wr)
            diff = (tot - ref_tot) / n
            out["diff_vs_ref"][name] = {"est": out["per_model"][name] - out["per_model"][ref], "ci": C.ci(diff)}
    return out


def e6a_clustering(D: dict, W: np.ndarray, width: int = 10, min_group: int = 8) -> dict:
    """For a FIXED number of corrupted turns (bins of `width`), does having more consistent steps predict higher G1 accuracy? Median split
    of the consistent-step count inside each bin (ties at the median excluded; split fixed on the original data), pooled over bins weighted
    by bin size. Rows: samples with p > 0."""
    R = rows({p: d for p, d in D.items() if p > 0})
    corr, cons, y, ids = R["corr_raw"], R["cons_raw"], R["y"], R["id"]
    bins = (corr // width).astype(int)
    Wr = W[:, ids]
    num_b, den, per_bin = np.zeros(W.shape[0]), 0.0, []
    est_num = 0.0
    for b in sorted(set(bins)):
        m = bins == b
        med = np.median(cons[m])
        hi, lo = m & (cons > med), m & (cons < med)
        if hi.sum() < min_group or lo.sum() < min_group:
            continue
        diff = y[hi].mean() - y[lo].mean()
        with np.errstate(invalid="ignore", divide="ignore"):
            dboot = (Wr @ (y * hi)) / (Wr @ hi.astype(float)) - (Wr @ (y * lo)) / (Wr @ lo.astype(float))
        wgt = float(m.sum())
        per_bin.append({"bin": f"{b * width}-{b * width + width - 1}", "n": int(m.sum()), "n_high": int(hi.sum()), "n_low": int(lo.sum()),
                        "median_consistent": float(med), "acc_high": float(y[hi].mean()), "acc_low": float(y[lo].mean()), "diff": float(diff)})
        num_b += wgt * np.nan_to_num(dboot); den += wgt; est_num += wgt * diff
    return {"bins": per_bin, "pooled_diff": float(est_num / den) if den else float("nan"),
            "ci": C.ci(num_b / den) if den else [float("nan")] * 2,
            "corr_cons_correlation": float(np.corrcoef(corr, cons)[0, 1]),
            "corr_cons_correlation_within_p": {str(p): float(np.corrcoef(d["corr98"], d["cons_all"])[0, 1]) for p, d in D.items() if p > 0}}


# ======================= E6b: offset shape =======================
def offset_hist(o: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(N, NOFF) one-hot of each masked sample's offset on [-MAXO, MAXO]; samples outside the mask or beyond MAXO give a zero row."""
    H = np.zeros((len(o), NOFF))
    ok = mask & (np.abs(o) <= MAXO) & (o != 0)
    H[np.nonzero(ok)[0], (o[ok] + MAXO).astype(int)] = 1
    return H


def step_hist(NS: np.ndarray) -> np.ndarray:
    """(N, NOFF) counts of each non-zero step-noise value per sample (step noise lies in [-20, 20])."""
    H = np.zeros((NS.shape[0], NOFF))
    for v in range(-MAXO, MAXO + 1):
        if v:
            H[:, v + MAXO] = (NS == v).sum(1)
    return H


def tv(a: np.ndarray, b: np.ndarray):
    """Total-variation distance between two count vectors (or rows of count matrices), normalised."""
    a, b = np.atleast_2d(a).astype(float), np.atleast_2d(b).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 0.5 * np.abs(a / a.sum(1, keepdims=True) - b / b.sum(1, keepdims=True)).sum(1)


def e6b(D: dict, W: np.ndarray) -> dict:
    ps = [p for p in sorted(D) if p > 0]
    d0 = D[0.0]
    err0 = (~d0["g1"]) & d0["parsed"]
    H0 = offset_hist(d0["o"], err0)
    groups = {f"p={p}": [p] for p in ps} | {"pooled p>=0.5": [p for p in ps if p >= 0.5]}
    out = {"groups": {}, "hist": {}}
    for gname, plist in groups.items():
        NSH = sum(step_hist(D[p]["NS"]) for p in plist)
        for kind in ("last clean", "last corrupted"):
            Hs, n_all, n_le20 = [], 0, 0
            for p in plist:
                d = D[p]
                sel = (d["clean99"] if kind == "last clean" else ~d["clean99"])
                err = sel & (~d["g1"]) & d["parsed"]
                Hs.append(offset_hist(d["o"], err))
                n_all += int(err.sum()); n_le20 += int((err & (np.abs(d["o"]) <= 20)).sum())
            H = sum(Hs)
            Hb, H0b, Sb = W @ H, W @ H0, W @ NSH
            tv0, tvs = tv(Hb, H0b), tv(Hb, Sb)
            e_all = sum(((D[p]["clean99"] if kind == "last clean" else ~D[p]["clean99"]) & (~D[p]["g1"]) & D[p]["parsed"]).astype(float) for p in plist)
            e_le20 = sum(((D[p]["clean99"] if kind == "last clean" else ~D[p]["clean99"]) & (~D[p]["g1"]) & D[p]["parsed"] & (np.abs(D[p]["o"]) <= 20)).astype(float) for p in plist)
            out["groups"][f"{gname} | {kind}"] = {
                "n_errors": n_all, "n_le30": int(H.sum()), "frac_le20_of_errors": C.ratio_ci(W, e_le20, e_all),
                "frac_le20_of_le30": C.ratio_ci(W, e_le20, H.sum(1)) if H.sum() else (float("nan"), [float("nan")] * 2),
                "tv_vs_p0_errors": (float(tv(H.sum(0), H0.sum(0))[0]) if H.sum() else float("nan"), C.ci(tv0)),
                "tv_vs_step_noise": (float(tv(H.sum(0), NSH.sum(0))[0]) if H.sum() else float("nan"), C.ci(tvs)),
                "tv_vs_p0_boot_mean": float(np.nanmean(tv0)), "tv_vs_step_boot_mean": float(np.nanmean(tvs))}
            if gname == "pooled p>=0.5":
                out["hist"][f"{kind} (pooled p>=0.5)"] = H.sum(0)
        if gname == "pooled p>=0.5":
            out["hist"]["step noise (pooled p>=0.5)"] = NSH.sum(0)
    out["hist"]["p=0 errors"] = H0.sum(0)
    out["p0_n_errors"] = int(err0.sum()); out["p0_frac_le20"] = float(((np.abs(d0["o"]) <= 20) & err0).sum() / max(err0.sum(), 1))
    return out


# ======================= E6c: own-history fingerprint =======================
def own_fraction(NSH: np.ndarray, T: np.ndarray, o: np.ndarray, j: np.ndarray) -> np.ndarray:
    """f_j(o): fraction of sample j's own non-zero step-noise values equal to o. NSH (N, NOFF) counts, T (N,) non-zero totals."""
    t = T[j]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(t > 0, NSH[j, (o + MAXO).astype(int)] / t, np.nan)


def perm_test_own(NS: np.ndarray, err_idx: np.ndarray, o: np.ndarray, n_perm: int = N_PERM, seed: int = SEED) -> dict:
    """Mean over the errors of f_own (offset equal to the sample's own non-zero step noise) vs a null in which each error's step-noise list
    is replaced by that of a random OTHER sample at the same p. One-sided permutation p-value."""
    N = NS.shape[0]
    NSH = step_hist(NS)
    T = (NS != 0).sum(1)
    oe = o[err_idx]
    own = own_fraction(NSH, T, oe, err_idx)
    keep = np.isfinite(own)
    if keep.sum() == 0:
        return {"n": 0, "obs": float("nan"), "null_mean": float("nan"), "p": float("nan"), "null": np.array([])}
    ii, oe = err_idx[keep], oe[keep]
    rng = np.random.default_rng(seed)
    r = rng.integers(0, N - 1, (n_perm, len(ii)))
    j = (ii[None, :] + 1 + r) % N                                    # uniform over the other N-1 samples
    f = own_fraction(NSH, T, np.broadcast_to(oe, j.shape).ravel(), j.ravel()).reshape(j.shape)
    null = np.nanmean(f, axis=1)
    obs = float(np.nanmean(own[keep]))
    return {"n": int(keep.sum()), "obs": obs, "null_mean": float(null.mean()), "p": float((1 + (null >= obs).sum()) / (1 + n_perm)), "null": null}


def perm_test_recent(NS: np.ndarray, err_idx: np.ndarray, o: np.ndarray, w: int, n_perm: int = N_PERM, seed: int = SEED) -> dict:
    """Fraction of errors whose offset equals one of the sample's own step-noise values among the last w steps, vs the same null."""
    N = NS.shape[0]
    win = NS[:, 98 - w:]
    oe = o[err_idx]
    own = (win[err_idx] == oe[:, None]).any(1).astype(float)
    rng = np.random.default_rng(seed + w)
    r = rng.integers(0, N - 1, (n_perm, len(err_idx)))
    j = (err_idx[None, :] + 1 + r) % N
    hit = (win[j] == oe[None, :, None]).any(2)
    null = hit.mean(1)
    obs = float(own.mean()) if len(own) else float("nan")
    return {"n": int(len(err_idx)), "obs": obs, "null_mean": float(null.mean()), "p": float((1 + (null >= obs).sum()) / (1 + n_perm)), "null": null}


def errors_for_fingerprint(d: dict) -> np.ndarray:
    return np.nonzero((~d["g1"]) & d["parsed"] & (d["o"] != 0) & (np.abs(d["o"]) <= 20))[0]


def e6c(D: dict, n_perm: int = N_PERM, seed: int = SEED) -> dict:
    ps = [p for p in sorted(D) if p > 0]
    out = {"own": {}, "recent": {w: {} for w in RECENT}, "phantom": {"own": {}, "recent": {w: {} for w in RECENT}}}
    pooled_obs, pooled_null, pooled_n = [], [], 0
    pooled_rec = {w: ([], [], 0) for w in RECENT}
    for p in ps:
        d = D[p]
        idx = errors_for_fingerprint(d)
        r = perm_test_own(d["NS"], idx, d["o"], n_perm, seed)
        out["own"][p] = {k: v for k, v in r.items() if k != "null"}
        if r["n"]:
            pooled_obs.append(r["obs"] * r["n"]); pooled_null.append(r["null"] * r["n"]); pooled_n += r["n"]
        for w in RECENT:
            rr = perm_test_recent(d["NS"], idx, d["o"], w, n_perm, seed)
            out["recent"][w][p] = {k: v for k, v in rr.items() if k != "null"}
            a, b, c = pooled_rec[w]
            pooled_rec[w] = (a + [rr["obs"] * rr["n"]], b + [rr["null"] * rr["n"]], c + rr["n"])
    if pooled_n:
        po, pn = sum(pooled_obs) / pooled_n, sum(pooled_null) / pooled_n
        out["own"]["pooled p>0"] = {"n": pooled_n, "obs": float(po), "null_mean": float(pn.mean()), "p": float((1 + (pn >= po).sum()) / (1 + n_perm))}
    for w in RECENT:
        a, b, c = pooled_rec[w]
        if c:
            po, pn = sum(a) / c, sum(b) / c
            out["recent"][w]["pooled p>0"] = {"n": c, "obs": float(po), "null_mean": float(pn.mean()), "p": float((1 + (pn >= po).sum()) / (1 + n_perm))}
    # null check at p = 0: the p = 0 answers carry no corruption; give each p = 0 sample the step-noise history of the SAME key sequence
    # at p (a phantom), and run the identical procedure
    d0 = D[0.0]
    idx0 = errors_for_fingerprint(d0)
    ph_obs, ph_null, ph_n = [], [], 0
    ph_rec = {w: ([], [], 0) for w in RECENT}
    for p in ps:
        NSp = D[p]["NS"]
        r = perm_test_own(NSp, idx0, d0["o"], n_perm, seed)
        out["phantom"]["own"][p] = {k: v for k, v in r.items() if k != "null"}
        if r["n"]:
            ph_obs.append(r["obs"] * r["n"]); ph_null.append(r["null"] * r["n"]); ph_n += r["n"]
        for w in RECENT:
            rr = perm_test_recent(NSp, idx0, d0["o"], w, n_perm, seed)
            out["phantom"]["recent"][w][p] = {k: v for k, v in rr.items() if k != "null"}
            a, b, c = ph_rec[w]
            ph_rec[w] = (a + [rr["obs"] * rr["n"]], b + [rr["null"] * rr["n"]], c + rr["n"])
    if ph_n:
        po, pn = sum(ph_obs) / ph_n, sum(ph_null) / ph_n
        out["phantom"]["own"]["pooled phantom"] = {"n": ph_n, "obs": float(po), "null_mean": float(pn.mean()), "p": float((1 + (pn >= po).sum()) / (1 + n_perm))}
    for w in RECENT:
        a, b, c = ph_rec[w]
        if c:
            po, pn = sum(a) / c, sum(b) / c
            out["phantom"]["recent"][w]["pooled phantom"] = {"n": c, "obs": float(po), "null_mean": float(pn.mean()), "p": float((1 + (pn >= po).sum()) / (1 + n_perm))}
    return out


# ======================= report =======================
pc = lambda x: f"{100 * x:.1f}"
cif = lambda c: f"[{100 * c[0]:.1f}, {100 * c[1]:.1f}]"


def fmt_coef(rows_):
    return "<br>".join(f"{r['term']}: {r['log_odds']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] (OR {r['odds_ratio']:.2f})" for r in rows_)


def report(R: dict) -> str:
    L = [f"# {HEADER}", "", "# Stage 1c second exploratory re-analysis: consistent steps, offset shape, and an own-history fingerprint", "",
         "**This is exploratory.** It was written after seeing the pre-registered Stage 1c result and after the first exploratory analysis. Nothing here is a decision, "
         "there is no multiplicity correction, and nothing changes the frozen analysis. Data: build `89ebb1b5…`, Qwen3-8B, 400 samples per p. "
         f"Cluster bootstrap over the 400 key sequences, {R['B']:,} resamples, seed {SEED}; permutations: {R['n_perm']:,}, same seed family.", "",
         f"**Reconstruction check (from `explore_1c_conditional`):** {R['verify']['samples']} samples ({R['verify']['shown_totals_checked']:,} shown totals) rebuilt from the keys and "
         "the logged draws match THEIR injection exactly.", "",
         "Definitions: e_t = shown_t − true_t (turns 1..99); step noise n_t = e_t − e_{t−1} (t = 2..99), a *consistent step* is n_t = 0; g = shown_99 + v (G1 target); "
         "offset o = answer − g (a G1 error has o ≠ 0).", "",
         "## E6a. Does accuracy track consistent steps?", "",
         "Logistic regression of G1 correctness on the history predictors, all samples at all p (2,400 rows, 400 clusters). Coefficients are log-odds "
         "(counts per 10 turns, window counts per step); 'with p fixed effects' adds one intercept per p, 'without' has a single intercept.", "",
         "| model | without p fixed effects | with p fixed effects |", "|---|---|---|"]
    for name in R["e6a"]["noFE"]:
        L.append(f"| {name} | {fmt_coef(R['e6a']['noFE'][name])} | {fmt_coef(R['e6a']['FE'][name])} |")
    lo = R["e6a_lopo"]
    L += ["", "**Leave-one-p-out predictive log-likelihood** (no p fixed effects; train on the other five p values, predict the held-out p; mean per sample, higher is better; "
          "the CI is the cluster bootstrap of the difference to model i):", "", "| model | mean held-out log-lik per sample | difference vs model i [CI] |", "|---|---|---|"]
    for name, v in sorted(lo["per_model"].items(), key=lambda kv: -kv[1]):
        dv = lo["diff_vs_ref"].get(name)
        L.append(f"| {name} | {v:.4f} | " + (f"{dv['est']:+.4f} [{dv['ci'][0]:+.4f}, {dv['ci'][1]:+.4f}]" if dv else "–") + " |")
    cl = R["e6a_cluster"]
    L += ["", "**For a fixed number of corrupted turns, does clustering of the corruption (more consistent steps) predict higher accuracy?** Samples with p > 0, binned by the "
          "number of corrupted turns (width 10); inside each bin, samples above vs below the median consistent-step count (ties excluded), pooled over bins weighted by bin size.", "",
          "| corrupted turns | n | median consistent steps | n high / low | acc high | acc low | diff (pp) |", "|---|---|---|---|---|---|---|"]
    for b in cl["bins"]:
        L.append(f"| {b['bin']} | {b['n']} | {b['median_consistent']:.0f} | {b['n_high']} / {b['n_low']} | {pc(b['acc_high'])}% | {pc(b['acc_low'])}% | {100 * b['diff']:+.1f} |")
    L += ["", f"Pooled difference (more − fewer consistent steps, same number of corrupted turns): **{100 * cl['pooled_diff']:+.2f} pp** {cif(cl['ci']).replace('[', '[').replace(']', ']')}. "
          f"Correlation between corrupted-turn count and consistent-step count: {cl['corr_cons_correlation']:+.2f} pooled; within p: "
          + ", ".join(f"p={p}: {v:+.2f}" for p, v in cl["corr_cons_correlation_within_p"].items()) + ".", "",
          "## E6b. Offset shape of G1 errors (|o| ≤ 30)", "",
          f"Total-variation (TV) distance between the offset histogram of the group and (1) the p = 0 error offsets (n = {R['e6b']['p0_n_errors']}, {pc(R['e6b']['p0_frac_le20'])}% with |o| ≤ 20), "
          "(2) the pooled non-zero step-noise distribution at the same p. TV 0 = same shape, 1 = disjoint. CIs: cluster bootstrap.", "",
          "| group | errors | with \\|o\\|≤30 | share with \\|o\\|≤20 (of all errors) [CI] | TV vs p=0 errors [CI] | TV vs step noise [CI] |", "|---|---|---|---|---|---|"]
    for name, g in R["e6b"]["groups"].items():
        t0, ts = g["tv_vs_p0_errors"], g["tv_vs_step_noise"]
        L.append(f"| {name} | {g['n_errors']} | {g['n_le30']} | {pc(g['frac_le20_of_errors'][0])}% {cif(g['frac_le20_of_errors'][1])} | "
                 f"{t0[0]:.3f} [{t0[1][0]:.3f}, {t0[1][1]:.3f}] (boot mean {g['tv_vs_p0_boot_mean']:.3f}) | "
                 f"{ts[0]:.3f} [{ts[1][0]:.3f}, {ts[1][1]:.3f}] (boot mean {g['tv_vs_step_boot_mean']:.3f}) |")
    h = R["e6b"]["hist"]
    L += ["", "**Reading the TV columns:** TV between two *empirical* histograms is biased upward when counts are small, and bootstrap resamples add further sampling noise, so the "
          "percentile CI can lie above the point estimate (the bootstrap mean is shown to make this visible). Compare groups with similar counts, and read rows with few errors "
          "(e.g. p = 1.0 last clean) as unreliable.", "", "Offset histogram, share of each group's mass by |offset| bin (negative / positive):", "",
          "| group | n | 1–5 | 6–10 | 11–20 | 21–30 |", "|---|---|---|---|---|---|"]
    for name, v in h.items():
        tot = v.sum()
        cells = []
        for lo_, hi_ in ((1, 5), (6, 10), (11, 20), (21, 30)):
            neg = v[[MAXO - k for k in range(lo_, hi_ + 1)]].sum(); pos = v[[MAXO + k for k in range(lo_, hi_ + 1)]].sum()
            cells.append(f"{100 * neg / tot:.1f}% / {100 * pos / tot:.1f}%")
        L.append(f"| {name} | {int(tot)} | " + " | ".join(cells) + " |")
    L += ["", "## E6c. Own-history fingerprint (main test)", "",
          "For every G1 error with 0 < |o| ≤ 20: **f_own** = fraction of the sample's own non-zero step-noise values (t = 2..99) equal to o. Null: replace the sample's step-noise list "
          f"by that of a random other sample at the same p ({R['n_perm']:,} permutations); one-sided permutation p = P(null mean ≥ observed).", "",
          "| p | errors | mean f_own | null mean | ratio | permutation p |", "|---|---|---|---|---|---|"]
    for p, r in R["e6c"]["own"].items():
        L.append(f"| {p} | {r['n']} | {r['obs']:.4f} | {r['null_mean']:.4f} | {r['obs'] / r['null_mean'] if r['null_mean'] else float('nan'):.2f} | {r['p']:.4f} |")
    L += ["", "Recent steps only: fraction of errors whose offset equals one of the sample's own n_t among the last w steps, vs the same null.", "",
          "| w | p | errors | observed | null mean | permutation p |", "|---|---|---|---|---|---|"]
    for w, d in R["e6c"]["recent"].items():
        for p, r in d.items():
            L.append(f"| {w} | {p} | {r['n']} | {pc(r['obs'])}% | {pc(r['null_mean'])}% | {r['p']:.4f} |")
    L += ["", "**Null check at p = 0 (phantom histories).** Each p = 0 sample is given the step-noise history of the same key sequence at p, and the identical procedure is run on the "
          "p = 0 errors. The p = 0 answers cannot depend on that history, so no effect is expected.", "",
          "| statistic | phantom p | errors | observed | null mean | permutation p |", "|---|---|---|---|---|---|"]
    for p, r in R["e6c"]["phantom"]["own"].items():
        L.append(f"| f_own | {p} | {r['n']} | {r['obs']:.4f} | {r['null_mean']:.4f} | {r['p']:.4f} |")
    for w, d in R["e6c"]["phantom"]["recent"].items():
        for p, r in d.items():
            if p == "pooled phantom":
                L.append(f"| recent w={w} | {p} | {r['n']} | {pc(r['obs'])}% | {pc(r['null_mean'])}% | {r['p']:.4f} |")
    L += ["", "Caveat: the offsets of different errors of one sample are not independent of its history in other ways (e.g. the answer is anchored to g, which contains e_99); "
          "the permutation null keeps the step-noise distribution but breaks the sample's own link to its answer.", ""]
    return "\n".join(L)


def summary(R: dict) -> str:
    a, lo = R["e6a"], R["e6a_lopo"]
    best = max(lo["per_model"], key=lo["per_model"].get)
    own = R["e6c"]["own"].get("pooled p>0")
    ph = R["e6c"]["phantom"]["own"].get("pooled phantom")
    g1, g2 = R["e6b"]["groups"]["pooled p>=0.5 | last corrupted"], R["e6b"]["groups"]["pooled p>=0.5 | last clean"]
    cl = R["e6a_cluster"]
    return "\n".join([
        HEADER, "",
        f"E6a: the best leave-one-p-out model is '{best}' (held-out log-lik {lo['per_model'][best]:.4f}; corrupted-turn count {lo['per_model']['i: corrupted turns 1..98 (per 10)']:.4f}, "
        f"consistent-step count {lo['per_model']['ii: consistent steps t=2..99 (per 10)']:.4f}, clean last turn {lo['per_model']['iv: turn 99 clean']:.4f}, intercept only {lo['per_model']['intercept only']:.4f}). "
        f"For a fixed number of corrupted turns, more consistent steps change accuracy by {100 * cl['pooled_diff']:+.2f} pp {cif(cl['ci'])}.",
        f"E6b: pooled over p>=0.5, last-corrupted errors are at TV {g1['tv_vs_p0_errors'][0]:.3f} from the p=0 error shape and {g1['tv_vs_step_noise'][0]:.3f} from the step-noise shape; "
        f"last-clean errors {g2['tv_vs_p0_errors'][0]:.3f} and {g2['tv_vs_step_noise'][0]:.3f}.",
        f"E6c: pooled over p>0, the offset equals the sample's own step noise with mean fraction {own['obs']:.4f} vs {own['null_mean']:.4f} under the permutation null (p = {own['p']:.4f}, {own['n']} errors); "
        f"the p = 0 phantom check gives {ph['obs']:.4f} vs {ph['null_mean']:.4f} (p = {ph['p']:.3f}).",
        "E6d: see the report for the per-p tables."])


def run(folder: Path = C.DATA, B_: int = B, n_perm: int = N_PERM, check_paper: bool = True) -> dict:
    dictionary = load_dictionary()
    data = C.build(C.load_records(folder), dictionary)
    verify = C.verify_against_paper(data, S.paper_module(S.fetch_paper(ROOT / "runs" / "paper_code_d95e009")), dictionary) if check_paper else {"samples": 0, "shown_totals_checked": 0}
    D = derive(data)
    W = C.cluster_weights(data[0.0]["N"], B_, SEED)
    Rr = rows(D)
    boot_models = ("ii: consistent steps t=2..99 (per 10)", "iv: turn 99 clean", "joint i+iv", "joint ii+iv", "joint i+ii+iv", "iii: consistent steps in last 5 (per step)")
    return {"B": B_, "n_perm": n_perm, "verify": verify,
            "e6a": {"noFE": e6a_coefficients(Rr, W, fe=False), "FE": e6a_coefficients(Rr, W, fe=True)},
            "e6a_lopo": lopo(Rr, W, boot_models=boot_models), "e6a_cluster": e6a_clustering(D, W), "e6b": e6b(D, W), "e6c": e6c(D, n_perm, SEED)}


def main(argv=None) -> int:
    R = run()
    OUT.write_text(report(R), encoding="utf-8", newline="\n")
    print(summary(R))
    print(f"\nwritten: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
