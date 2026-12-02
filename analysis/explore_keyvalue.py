"""EXPLORATORY - NOT PRE-REGISTERED. Key-value interference analysis (E7: Stage 1c data, E8: contagion greedy data).

Question: does the model's wrong answer / lower accuracy depend on what the history shows for the TARGET KEY itself (its implied value),
or only on how many corrupted turns the history contains?

Definitions (E7, Stage 1c; turns 1..99 are the shown history, turn 100 = T is graded; k_t = keys[t-1]):
  s_t shown total (s_0 = 0), v_t true value of k_t, iv_t = s_t - s_{t-1} implied value of the key at turn t; iv_t is "wrong" iff iv_t != v_t.
  Target key = keys[99]. Group A: never appeared at turns 1..99. B: appeared, most recent earlier occurrence has a correct implied value.
  C: appeared, most recent earlier occurrence has a wrong implied value.
Histories are rebuilt exactly as in analysis/explore_1c_conditional.py (its load_records / build / verify_against_paper are imported, not copied;
every shown total is re-derived with THEIR add_noise_to_ground_truth). E8 rebuilds the contagion histories with ec/contagion.py through the frozen
analysis' own loader and verifier. This script only reads; it writes results/exploratory_keyvalue.md and never touches a frozen file.

Nulls. Two are reported for every fingerprint. "spec null": the quantity computed with the implied value of a random earlier turn that has a DIFFERENT
key (as requested). "offset null" (added): the same, but the other turn's *error offset* (iv_t' - v_t', over turns with a wrong implied value) is
transplanted onto the target key's true value, i.e. answer == s_{T-1} + v + (iv_t' - v_t'). The offset null is the fair one: the implied-value errors of
the target key are small noise differences around v, so a model whose errors are merely near the truth would match them by chance more often than it matches
another key's implied value (which also contains the other key's different true value).
    python analysis/explore_keyvalue.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis"))
import explore_1c_conditional as X  # noqa: E402
from ec import sinha as S  # noqa: E402
from ec.task import load_dictionary  # noqa: E402

HEADER = "EXPLORATORY — NOT PRE-REGISTERED"
OUT = ROOT / "results" / "exploratory_keyvalue.md"
B, SEED, N_NULL = 10_000, 20261204, 1000
GROUPS = ("A", "B", "C")
CONTAGION_OUT = ROOT / "runs" / "contagion" / "greedy" / "extracted" / "results" / "contagion"
LEN = 99                                    # turns of shown history in Stage 1c


# ======================= generic helpers =======================
def cluster_weights(N, B_=B, seed=SEED):
    return X.cluster_weights(N, B_, seed)


def ratio(W, num, den):
    """Point estimate and percentile 95% CI of sum(num)/sum(den) over a cluster bootstrap (W: (B, N) multiplicities)."""
    return X.ratio_ci(W, np.asarray(num, float), np.asarray(den, float))


def diff_ratio(W, n1, d1, n2, d2):
    """r1 - r2 (two ratios over possibly different sample sets, same bootstrap draws): (point, CI)."""
    n1, d1, n2, d2 = (np.asarray(a, float) for a in (n1, d1, n2, d2))
    if d1.sum() == 0 or d2.sum() == 0:
        return float("nan"), [float("nan")] * 2
    with np.errstate(invalid="ignore", divide="ignore"):
        bs = (W @ n1) / (W @ d1) - (W @ n2) / (W @ d2)
    return float(n1.sum() / d1.sum() - n2.sum() / d2.sum()), X.ci(bs)


def pct(a, b=None):
    return {"mean": float(np.mean(a)), "p2.5": float(np.percentile(a, 2.5)), "p97.5": float(np.percentile(a, 97.5))}


# ======================= E7: structure per p =======================
def prepare(d, dictionary):
    """d: one p-level of explore_1c_conditional.build (needs N, E, SH, v, ans, g1, keys). Adds the implied values and the target-key group."""
    N, SH = d["N"], d["SH"]
    prev = np.zeros_like(SH)
    prev[:, 1:] = SH[:, :-1]
    IV = SH - prev
    V = np.array([[dictionary[k] for k in ks[:LEN]] for ks in d["keys"]])
    WR = IV != V
    tgt = [ks[LEN] for ks in d["keys"]]
    group = np.empty(N, dtype="<U1")
    occ, other = [], []
    for i in range(N):
        ks = d["keys"][i]
        pos = [t for t in range(LEN) if ks[t] == tgt[i]]
        occ.append(np.array(pos, int))
        other.append(np.array([t for t in range(LEN) if ks[t] != tgt[i]], int))
        group[i] = "A" if not pos else ("C" if WR[i, pos[-1]] else "B")
    return {**d, "IV": IV, "V": V, "WR": WR, "tgt": tgt, "group": group, "occ": occ, "other": other, "ncor": (d["E"] != 0).sum(1)}


def prepare_all(data, dictionary):
    return {p: prepare(d, dictionary) for p, d in data.items()}


def e7a(P, W):
    """Per group and p: n and G1 accuracy with cluster-bootstrap CI."""
    out = {}
    for p, d in P.items():
        g = d["g1"].astype(float)
        out[p] = {}
        for G in GROUPS:
            m = (d["group"] == G).astype(float)
            out[p][G] = {"n": int(m.sum()), "acc": ratio(W, g * m, m) if m.sum() else (float("nan"), [float("nan")] * 2)}
        out[p]["all"] = {"n": d["N"], "acc": ratio(W, g, np.ones(d["N"]))}
    return out


def pooled_fe(Ps, W):
    """LPM with p fixed effects over p > 0: G1 ~ 1 + B + C + p dummies. Cluster bootstrap (sample index) for B-A, C-A, C-B."""
    y = np.concatenate([d["g1"] for d in Ps]).astype(float)
    grp = np.concatenate([d["group"] for d in Ps])
    pid = np.concatenate([np.full(d["N"], j) for j, d in enumerate(Ps)])
    sid = np.concatenate([np.arange(d["N"]) for d in Ps])
    cols = [np.ones(len(y)), (grp == "B").astype(float), (grp == "C").astype(float)] + [(pid == j).astype(float) for j in range(1, len(Ps))]
    Xm = np.column_stack(cols)
    names = ["B - A", "C - A", "C - B"]
    use_B, use_C = (grp == "B").any(), (grp == "C").any()

    def fit(w):
        A = Xm.T @ (Xm * w[:, None]) + 1e-9 * np.eye(Xm.shape[1])
        b = np.linalg.solve(A, Xm.T @ (w * y))
        return np.array([b[1], b[2], b[2] - b[1]])
    est = fit(np.ones(len(y)))
    bs = np.array([fit(W[b][sid]) for b in range(W.shape[0])])
    return {"n_rows": int(len(y)), "n": {g: int((grp == g).sum()) for g in GROUPS},
            "effects": {nm: (float(est[j]), X.ci(bs[:, j])) for j, nm in enumerate(names)}, "has_B": bool(use_B), "has_C": bool(use_C)}


def e7b(P, W, B_pool=None):
    ps = sorted(P)
    p0 = P[ps[0]]
    assert ps[0] == 0.0
    out = {"A_vs_p0": {}, "C_vs_A": {}, "C_vs_B": {}, "B_vs_A": {}}
    gA0 = p0["g1"].astype(float)
    for p in ps[1:]:
        d = P[p]
        g = d["g1"].astype(float)
        A = (d["group"] == "A").astype(float)
        assert (A == (p0["group"] == "A")).all(), "group A (target never seen) must be the same sample set at every p"
        pt = float(((g - gA0) * A).sum() / A.sum())
        with np.errstate(invalid="ignore", divide="ignore"):
            bs = (W @ ((g - gA0) * A)) / (W @ A)
        out["A_vs_p0"][p] = {"n": int(A.sum()), "acc_A_p": float((g * A).sum() / A.sum()), "acc_A_p0": float((gA0 * A).sum() / A.sum()), "diff": (pt, X.ci(bs))}
        m = {G: (d["group"] == G).astype(float) for G in GROUPS}
        for key, xy in (("C_vs_A", "CA"), ("C_vs_B", "CB"), ("B_vs_A", "BA")):
            x, y = xy[0], xy[1]
            out[key][p] = {"n": (int(m[x].sum()), int(m[y].sum())), "diff": diff_ratio(W, g * m[x], m[x], g * m[y], m[y])}
    mA, mB = (p0["group"] == "A").astype(float), (p0["group"] == "B").astype(float)
    out["B_vs_A_p0"] = {"n": (int(mB.sum()), int(mA.sum())), "diff": diff_ratio(W, gA0 * mB, mB, gA0 * mA, mA)}
    out["pooled"] = pooled_fe([P[p] for p in ps[1:]], W)
    return out


# ---------- fingerprints (E7c) ----------
def fingerprint(d, elig, rng, n_null=N_NULL):
    """Per eligible sample (bool mask): observed match of the answer with s_{T-1} + iv(most recent occurrence of the target key) and with
    s_{T-1} + iv(any earlier occurrence), plus the two nulls (spec / offset-matched). Returns per-sample observed vectors and null count vectors."""
    N = d["N"]
    obs = {"recent": np.zeros(N), "any": np.zeros(N)}
    nul = {f"{k}_{f}": np.zeros(n_null) for k in ("spec", "off") for f in ("recent", "any")}
    n_off_empty = 0
    for i in np.flatnonzero(elig):
        s, a, v = int(d["SH"][i, LEN - 1]), int(d["ans"][i]), int(d["v"][i])
        pos = d["occ"][i]
        m = len(pos)
        ivs = d["IV"][i, pos]
        obs["recent"][i] = a == s + ivs[-1]
        obs["any"][i] = bool((a == s + ivs).any())
        cand = d["other"][i]
        if len(cand):
            M = (a - s) == d["IV"][i, cand]
            dr = rng.integers(0, len(cand), (n_null, m))
            nul["spec_recent"] += M[dr[:, 0]]
            nul["spec_any"] += M[dr].any(1)
        cw = cand[d["WR"][i, cand]] if len(cand) else cand
        if len(cw):
            M = (a - s - v) == (d["IV"][i, cw] - d["V"][i, cw])
            dr = rng.integers(0, len(cw), (n_null, m))
            nul["off_recent"] += M[dr[:, 0]]
            nul["off_any"] += M[dr].any(1)
        else:
            n_off_empty += 1
    return obs, nul, n_off_empty


def fp_pool(Ds, W, rng, n_null=N_NULL, phantom_ans=None):
    """Pool the fingerprint over a list of prepared p-levels. elig = group C and G1 error. Returns the summary dict."""
    N = Ds[0]["N"]
    obs = {"recent": np.zeros(N), "any": np.zeros(N)}
    nul = None
    den = np.zeros(N)
    n_el = 0
    for d in Ds:
        elig = (d["group"] == "C") & (~d["g1"])
        o, nl, _ = fingerprint(d, elig, rng, n_null)
        for k in obs:
            obs[k] += o[k]
        nul = nl if nul is None else {k: nul[k] + nl[k] for k in nul}
        den += elig
        n_el += int(elig.sum())
    out = {"n_eligible": n_el}
    if n_el == 0:
        return out
    for form in ("recent", "any"):
        pt, c = ratio(W, obs[form], den)
        row = {"observed": (pt, c)}
        for kind in ("spec", "off"):
            rate = nul[f"{kind}_{form}"] / n_el
            nm = pct(rate)
            row[f"null_{kind}"] = nm
            row[f"excess_{kind}"] = (pt - nm["mean"], [c[0] - nm["mean"], c[1] - nm["mean"]])
        out[form] = row
    return out


def e7c(P, W, rng, n_null=N_NULL):
    ps = [p for p in sorted(P) if p > 0]
    res = {"real": {p: fp_pool([P[p]], W, rng, n_null) for p in ps}, "real_pooled": fp_pool([P[p] for p in ps], W, rng, n_null)}
    phantom = {}
    d0 = P[0.0]
    for p in ps:                      # phantom: the noise pattern the sample would get at p, applied to p = 0 answers (which never saw it)
        dph = dict(P[p])
        dph["ans"] = d0["ans"]
        dph["g1"] = d0["ans"] == P[p]["SH"][:, LEN - 1] + P[p]["v"]            # G1 in the phantom frame
        phantom[p] = fp_pool([dph], W, rng, n_null)
    res["phantom"] = phantom
    allph = []
    for p in ps:
        dph = dict(P[p]); dph["ans"] = d0["ans"]; dph["g1"] = d0["ans"] == P[p]["SH"][:, LEN - 1] + P[p]["v"]
        allph.append(dph)
    res["phantom_pooled"] = fp_pool(allph, W, rng, n_null)
    return res


# ---------- logistic regression (E7d) ----------
def logit_fit(Xm, y, iters=60, ridge=1e-6):
    k = Xm.shape[1]
    b = np.zeros(k)
    for _ in range(iters):
        mu = X.expit(Xm @ b)
        w = mu * (1 - mu) + 1e-9
        H = Xm.T @ (Xm * w[:, None]) + ridge * np.eye(k)
        step = np.linalg.solve(H, Xm.T @ (y - mu) - ridge * b)
        b = b + step
        if np.abs(step).max() < 1e-9:
            break
    mu = X.expit(Xm @ b)
    w = mu * (1 - mu) + 1e-9
    H = Xm.T @ (Xm * w[:, None]) + ridge * np.eye(k)
    return b, mu, H


def cluster_cov(Xm, y, mu, H, ids):
    sc = Xm * (y - mu)[:, None]
    S_ = np.zeros((int(ids.max()) + 1, Xm.shape[1]))
    np.add.at(S_, ids, sc)
    Hi = np.linalg.inv(H)
    return Hi @ (S_.T @ S_) @ Hi


def e7d(P):
    """G1 ~ group (A ref; B, C) + p fixed effects + number of corrupted turns (per 10). Rows = every (p, sample). Cluster-robust CIs (cluster = sample index)."""
    ps = sorted(P)
    y = np.concatenate([d["g1"] for d in P.values()]).astype(float)
    grp = np.concatenate([d["group"] for d in P.values()])
    pid = np.concatenate([np.full(d["N"], j) for j, d in enumerate(P.values())])
    ids = np.concatenate([np.arange(d["N"]) for d in P.values()])
    nc = np.concatenate([d["ncor"] for d in P.values()]) / 10.0
    base = [np.ones(len(y))] + [(pid == j).astype(float) for j in range(1, len(ps))]
    bn = ["intercept"] + [f"p={ps[j]}" for j in range(1, len(ps))]
    gB, gC = (grp == "B").astype(float), (grp == "C").astype(float)

    def model(label, extra):
        cols = list(base); names = list(bn)
        for nm, c in extra:
            if c.std() > 0:
                cols.append(c); names.append(nm)
        Xm = np.column_stack(cols)
        b, mu, H = logit_fit(Xm, y)
        V = cluster_cov(Xm, y, mu, H, ids)
        se = np.sqrt(np.diag(V))
        ll = float(np.sum(y * np.log(mu + 1e-12) + (1 - y) * np.log(1 - mu + 1e-12)))
        coefs = {nm: {"log_odds": float(b[j]), "ci": [float(b[j] - 1.96 * se[j]), float(b[j] + 1.96 * se[j])], "odds_ratio": float(np.exp(b[j]))}
                 for j, nm in enumerate(names) if not nm.startswith("p=") and nm != "intercept"}
        return {"label": label, "loglik": ll, "n_rows": int(len(y)), "coefs": coefs}
    return {"M1: group + p": model("M1: group + p", [("group B (vs A)", gB), ("group C (vs A)", gC)]),
            "M2: group + p + corrupted turns": model("M2: group + p + corrupted turns", [("group B (vs A)", gB), ("group C (vs A)", gC), ("corrupted turns (per 10)", nc)]),
            "M3: p + corrupted turns": model("M3: p + corrupted turns", [("corrupted turns (per 10)", nc)])}


def run_e7(data, dictionary, B_=B, n_null=N_NULL):
    P = prepare_all(data, dictionary)
    W = cluster_weights(data[0.0]["N"], B_)
    rng = np.random.default_rng(SEED)
    return {"a": e7a(P, W), "b": e7b(P, W), "c": e7c(P, W, rng, n_null), "d": e7d(P)}


# ======================= E8: contagion =======================
def e8_prepare(M, recs, mod, dictionary):
    """Per seed: groups, the corrupted S2 values (turn-wise) and the pieces of the fingerprints. Everything is checked against the records."""
    from ec import contagion as C
    R, seeds = M["R"], M["seeds"]
    n = len(seeds)
    rows = []
    for i, s in enumerate(seeds):
        smp = C.make_sample(mod, dictionary, s, R)
        r0, r1, f0 = recs["N0"][i], recs["N1"][i], recs["F0"][i]
        assert r0["keys"] == r1["keys"] == f0["keys"] == smp["FN"]["input"] and r1["source_shown"] == smp["S2_bad"] and r0["source_true"] == smp["S2_ok"]
        key = r0["keys"][R]
        words = smp["words"]
        own = np.array([t for t in range(C.SOURCE_TURNS) if words[t] == key], int)
        oth = np.array([t for t in range(C.SOURCE_TURNS) if words[t] != key], int)
        if key not in set(words):
            grp = "iii"
        elif key in set(r0["keys"][:R]):
            grp = "ii"
        else:
            grp = "i"
        rows.append({"group": grp, "key": key, "v": dictionary[key], "prev": r0["shown_prev"], "own": own, "oth": oth,
                     "bad": np.array(smp["S2_bad"]), "wv": np.array([dictionary[w] for w in words])})
    return rows


E8_GROUPS = ("i", "ii", "iii")
E8_LABEL = {"i": "(i) target among the 80 source words, not in running-sum turns 81..80+R",
            "ii": "(ii) among the source words AND in the running-sum turns", "iii": "(iii) not among the source words"}


def e8_diffs(rows, recs, W):
    grp = np.array([r["group"] for r in rows])
    out = {"n": {g: int((grp == g).sum()) for g in E8_GROUPS}, "acc": {}, "diff": {}, "did": {}}
    for pair in (("N0", "N1"), ("F0", "F1")):
        a, b = (np.array([bool(r["g1"]) for r in recs[x]], float) for x in pair)
        d = a - b
        key = f"{pair[0]} - {pair[1]}"
        out["diff"][key] = {}
        for g in list(E8_GROUPS) + ["all"]:
            m = (np.ones(len(grp)) if g == "all" else (grp == g).astype(float))
            pt, c = ratio(W, d * m, m) if m.sum() else (float("nan"), [float("nan")] * 2)
            out["diff"][key][g] = {"n": int(m.sum()), "diff": (pt, c), "acc_a": float((a * m).sum() / max(m.sum(), 1)), "acc_b": float((b * m).sum() / max(m.sum(), 1)),
                                   "only_a": int(((a == 1) & (b == 0) & (m == 1)).sum()), "only_b": int(((a == 0) & (b == 1) & (m == 1)).sum())}
        out["did"][key] = {}
        for g1_, g2_ in (("i", "iii"), ("ii", "iii"), ("i", "ii")):
            m1, m2 = (grp == g1_).astype(float), (grp == g2_).astype(float)
            out["did"][key][f"{g1_} - {g2_}"] = diff_ratio(W, d * m1, m1, d * m2, m2)
    return out


def e8_fingerprint(rows, rec_arm, W, rng, n_null=N_NULL):
    """Answer == shown_prev + (corrupted value shown for the target word at its source turns); N0: the value that WOULD have been shown (S2_bad).
    Computed over seeds whose target word is among the source words (groups i and ii). Also the 'value alone' form. Nulls: spec = a different
    word's corrupted value; offset = a different word's corruption offset (bad - true value) added to the target word's true value."""
    n = len(rows)
    sel = np.array([r["group"] in ("i", "ii") for r in rows])
    ans = np.array([np.nan if r["parsed"] is None else r["parsed"] for r in rec_arm], float)
    err = np.array([not bool(r["g1"]) for r in rec_arm])
    res = {}
    forms = {"total": lambda r, a: a - r["prev"], "alone": lambda r, a: a}
    obs = {f: np.zeros(n) for f in forms}
    nul = {f"{f}_{k}": np.zeros((n_null, n)) for f in forms for k in ("spec", "off")}
    for i in np.flatnonzero(sel):
        r, a = rows[i], ans[i]
        if np.isnan(a):
            continue
        for f, fn in forms.items():
            x = fn(r, a)
            obs[f][i] = float((x == r["bad"][r["own"]]).any())
            m = len(r["own"])
            oth = r["oth"]
            Ms = x == r["bad"][oth]
            nul[f"{f}_spec"][:, i] = Ms[rng.integers(0, len(oth), (n_null, m))].any(1)
            Mo = (x - r["v"]) == (r["bad"][oth] - r["wv"][oth])
            nul[f"{f}_off"][:, i] = Mo[rng.integers(0, len(oth), (n_null, m))].any(1)
    for gname, mask in (("i", np.array([r["group"] == "i" for r in rows])), ("ii", np.array([r["group"] == "ii" for r in rows])), ("i+ii", sel)):
        for pop, pm in (("all answers", mask), ("G1 errors only", mask & err)):
            den = pm.astype(float)
            if den.sum() == 0:
                continue
            for f in forms:
                pt, c = ratio(W, obs[f] * den, den)
                row = {"n": int(den.sum()), "observed": (pt, c)}
                for kind in ("spec", "off"):
                    rate = (nul[f"{f}_{kind}"] * den).sum(1) / den.sum()
                    nm = pct(rate)
                    row[f"null_{kind}"] = nm
                    row[f"excess_{kind}"] = (pt - nm["mean"], [c[0] - nm["mean"], c[1] - nm["mean"]])
                res[(gname, pop, f)] = row
    return res, obs, nul


def e8_run(rows, recs, W, rng, n_null=N_NULL):
    out = {"N1": None, "N0": None}
    raw = {}
    for arm in ("N1", "N0"):
        out[arm], obs, nul = e8_fingerprint(rows, recs[arm], W, rng, n_null)
        raw[arm] = obs
    sel = np.array([r["group"] in ("i", "ii") for r in rows]).astype(float)
    out["paired"] = {}
    for f in ("total", "alone"):
        d = raw["N1"][f] - raw["N0"][f]
        out["paired"][f] = ratio(W, d * sel, sel)
    return out


def e8_diag(M, recs, mod, dictionary, B_=B, n_null=N_NULL):
    rows = e8_prepare(M, recs, mod, dictionary)
    W = cluster_weights(len(rows), B_)
    rng = np.random.default_rng(SEED)
    return {"R": M["R"], "n": len(rows), "diffs": e8_diffs(rows, recs, W), "fp": e8_run(rows, recs, W, rng, n_null)}


# ======================= report =======================
def f1(x):
    return f"{100 * x:.1f}" if np.isfinite(x) else "–"


def cif(c):
    return f"[{100 * c[0]:+.1f}, {100 * c[1]:+.1f}]" if np.isfinite(c[0]) else "–"


def dpp(t):
    return f"{100 * t[0]:+.1f} pp {cif(t[1])}" if np.isfinite(t[0]) else "–"


def rate(t):
    return f"{100 * t[0]:.1f}% [{100 * t[1][0]:.1f}, {100 * t[1][1]:.1f}]"


def nullfmt(nm):
    return f"{100 * nm['mean']:.1f}% ({100 * nm['p2.5']:.1f}–{100 * nm['p97.5']:.1f})"


def fp_rows(res, label_prefix=""):
    L = []
    for form, nice in (("recent", "most recent occurrence"), ("any", "any earlier occurrence")):
        if form not in res:
            continue
        r = res[form]
        L.append(f"| {label_prefix}{nice} | {res['n_eligible']} | {rate(r['observed'])} | {nullfmt(r['null_spec'])} | {dpp(r['excess_spec'])} | {nullfmt(r['null_off'])} | {dpp(r['excess_off'])} |")
    return L


def report_e7(R, V):
    L = [f"# E7. Key-value interference in the Stage 1c data", "",
         f"Rebuild check: {V['samples']} samples, {V['shown_totals_checked']} shown totals re-derived with Sinha et al.'s `add_noise_to_ground_truth` and graded with the frozen rule; no difference.", "",
         "Definitions: iv_t = s_t − s_{t−1}; wrong iff iv_t ≠ v_t. Target key = key of the graded turn (turn 100). **A** never appeared earlier; **B** appeared and its most recent earlier "
         "occurrence has a correct implied value; **C** appeared and that occurrence has a wrong implied value. Cluster bootstrap over key sequences (10,000 resamples, seed 20261204; "
         "a sample index keeps its row at every p).", "",
         "Note: a corrupted shown total at turn t makes iv_t wrong and also iv_{t+1} (the total drops back), so C also contains keys whose last occurrence directly followed a corrupted turn.", "",
         "## E7a. G1 accuracy by target-key group", "", "| p | group | n | G1 acc % [95% CI] |", "|---|---|---|---|"]
    for p, r in R["a"].items():
        for G in GROUPS + ("all",):
            c = r[G]
            L.append(f"| {p} | {G} | {c['n']} | {rate(c['acc']) if c['n'] else '–'} |")
    b = R["b"]
    L += ["", "## E7b. Key tests", "", "**Group A at p > 0 vs the same samples at p = 0** (same sample set; difference of G1 accuracy):", "",
          "| p | n (A) | acc A at p | acc A at p = 0 | difference [95% CI] |", "|---|---|---|---|---|"]
    for p, r in b["A_vs_p0"].items():
        L.append(f"| {p} | {r['n']} | {f1(r['acc_A_p'])} | {f1(r['acc_A_p0'])} | {dpp(r['diff'])} |")
    for key, nice in (("C_vs_A", "C − A"), ("C_vs_B", "C − B"), ("B_vs_A", "B − A")):
        L += ["", f"**{nice}** within p (difference of G1 accuracy; different sample sets):", "", "| p | n | difference [95% CI] |", "|---|---|---|"]
        for p, r in b[key].items():
            L.append(f"| {p} | {r['n'][0]} vs {r['n'][1]} | {dpp(r['diff'])} |")
    bp = b["B_vs_A_p0"]
    L += ["", f"**Baseline at p = 0 (no noise at all):** B − A = {dpp(bp['diff'])} (n = {bp['n'][0]} vs {bp['n'][1]}). Keys that appeared earlier are harder targets than unseen keys even in a clean history, "
          "so B − A and C − A at p > 0 contain this baseline gap; C − B (same 'seen' status) is the cleaner contrast."]
    po = b["pooled"]
    L += ["", f"**Pooled over p > 0 with p fixed effects** (linear probability model, {po['n_rows']} rows; group sizes {po['n']}; cluster bootstrap):", ""]
    for nm, t in po["effects"].items():
        L.append(f"* {nm}: {dpp(t)}")
    c = R["c"]
    L += ["", "## E7c. Fingerprint: do group-C G1 errors reuse the target key's wrong implied value?", "",
          "Among G1 errors in group C: share with answer = s_{T−1} + iv (implied value of the target key at its most recent / at any earlier occurrence). "
          "Spec null: the same with the implied value of a random earlier turn with a different key (1,000 draws; mean and 2.5–97.5 percentile of the share). "
          "Offset null (added, see header): the other turn's error offset (iv − v, over wrong turns) transplanted onto the target key's true value. Excess = observed − null mean.", "",
          "| population | n errors in C | observed [95% CI] | spec null | excess vs spec | offset null | excess vs offset null |", "|---|---|---|---|---|---|---|"]
    for p, r in c["real"].items():
        L += fp_rows(r, f"p = {p}: ") if r["n_eligible"] else [f"| p = {p} | 0 | – | – | – | – | – |"]
    L += fp_rows(c["real_pooled"], "**pooled p>0**: ")
    L += ["", "**Phantom control at p = 0.** The noise pattern each sample would get at p is applied (as phantom) to the p = 0 history, groups and implied values are recomputed from it, "
          "and the p = 0 answers (which never saw that noise) are fingerprinted against it. No effect expected: excess ≈ 0.", "",
          "| population | n errors in C | observed [95% CI] | spec null | excess vs spec | offset null | excess vs offset null |", "|---|---|---|---|---|---|---|"]
    for p, r in c["phantom"].items():
        L += fp_rows(r, f"phantom p = {p}: ") if r["n_eligible"] else [f"| phantom p = {p} | 0 | – | – | – | – | – |"]
    L += fp_rows(c["phantom_pooled"], "**phantom pooled**: ") if c["phantom_pooled"]["n_eligible"] else []
    d = R["d"]
    L += ["", "## E7d. Logistic regression of G1", "",
          "G1 ~ group (A = reference) + p fixed effects + number of corrupted turns (turns 1..99 with a non-zero draw; per 10 turns). All p, one row per (p, sample); "
          "95% CIs from cluster-robust (sample index) standard errors.", "", "| model | term | log-odds [95% CI] | odds ratio | log-likelihood |", "|---|---|---|---|---|"]
    for mname, m in d.items():
        for nm, c_ in m["coefs"].items():
            L.append(f"| {mname} | {nm} | {c_['log_odds']:+.3f} [{c_['ci'][0]:+.3f}, {c_['ci'][1]:+.3f}] | {c_['odds_ratio']:.2f} | {m['loglik']:.1f} |")
    return L


def report_e8(E):
    L = ["# E8. Key-value interference in the contagion data (greedy)", "",
         f"Histories rebuilt with `ec/contagion.py` (frozen analysis' loader and verifier), R = {E['R']}, n = {E['n']} paired seeds. Every seed's target word is classified: "
         + "; ".join(E8_LABEL[g] + f": n = {E['diffs']['n'][g]}" for g in E8_GROUPS) + ". Target words are the keys of the running-sum turns; source words (len ≥ 4, not all letters equal) are the same for F and N.", "",
         "## E8b. Paired differences by group (paired bootstrap over seeds, 10,000 resamples, 95% CI)", ""]
    for key, rows in E["diffs"]["diff"].items():
        L += [f"**{key}** (G1):", "", "| group | n | acc first arm % | acc second arm % | difference [95% CI] | discordant (first only / second only) |", "|---|---|---|---|---|---|"]
        for g in list(E8_GROUPS) + ["all"]:
            r = rows[g]
            L.append(f"| {g} | {r['n']} | {f1(r['acc_a'])} | {f1(r['acc_b'])} | {dpp(r['diff'])} | {r['only_a']} / {r['only_b']} |")
        L += ["", "Difference between groups (bootstrap of the two group differences): " + "; ".join(f"{k}: {dpp(v)}" for k, v in E["diffs"]["did"][key].items()), ""]
    L += ["## E8c. Fingerprint in N1 vs N0", "",
          "Per seed whose target word appears among the source words (groups i, ii): answer = (shown total at the last running-sum turn) + (a corrupted S2 value shown for the target word at "
          "its source turns). N0 uses the value that would have been shown (same seeds, same corruption draws). 'alone' = answer equals that corrupted value itself (as in the frozen leak rule). "
          "Spec null: a different source word's corrupted value; offset null (added): a different word's corruption offset (corrupted − true value) added to the target word's true value. 1,000 draws.", "",
          "| arm | group | population | form | n | observed [95% CI] | spec null | excess vs spec | offset null | excess vs offset null |", "|---|---|---|---|---|---|---|---|---|---|"]
    for arm in ("N1", "N0"):
        for (g, pop, f), r in E["fp"][arm].items():
            L.append(f"| {arm} | {g} | {pop} | {f} | {r['n']} | {rate(r['observed'])} | {nullfmt(r['null_spec'])} | {dpp(r['excess_spec'])} | {nullfmt(r['null_off'])} | {dpp(r['excess_off'])} |")
    L += ["", "Paired N1 − N0 match rate over groups i+ii (paired bootstrap): total form " + dpp(E["fp"]["paired"]["total"]) + "; alone form " + dpp(E["fp"]["paired"]["alone"]) + ".", ""]
    return L


def summary(R7, E8):
    a = R7["b"]["A_vs_p0"]
    c = R7["c"]["real_pooled"]
    ph = R7["c"]["phantom_pooled"]
    d = R7["d"]
    d_ = E8["diffs"]["diff"]["N0 - N1"]
    po = R7["b"]["pooled"]["effects"]
    L = [HEADER, "", "## Summary (numbers only; no pre-registered threshold applies)", "",
         "1. Sinha's drop in group A (target key never seen before), same samples vs p = 0: " + "; ".join(f"p = {p}: {dpp(r['diff'])}" for p, r in a.items()) + ".",
         f"   Pooled (p fixed effects): C − A {dpp(po['C - A'])}, B − A {dpp(po['B - A'])}, C − B {dpp(po['C - B'])}.",
         f"2. Group-C G1 errors equal to s_(T-1) + iv(most recent occurrence): {rate(c['recent']['observed']) if 'recent' in c else '–'}; offset null "
         f"{nullfmt(c['recent']['null_off']) if 'recent' in c else '–'}, excess {dpp(c['recent']['excess_off']) if 'recent' in c else '–'}; spec null "
         f"{nullfmt(c['recent']['null_spec']) if 'recent' in c else '–'}. Phantom (p = 0) excess over offset null: {dpp(ph['recent']['excess_off']) if 'recent' in ph else '–'}.",
         "3. Contagion N0 − N1 by group: " + "; ".join(f"{g}: {dpp(d_[g]['diff'])} (n = {d_[g]['n']})" for g in E8_GROUPS) + f"; all: {dpp(d_['all']['diff'])}.",
         "   Group differences (bootstrap): " + "; ".join(f"{k}: {dpp(v)}" for k, v in E8["diffs"]["did"]["N0 - N1"].items()) + ".", ""]
    return "\n".join(L)


def make_report(R7, V, E8):
    L = [HEADER, "", "Exploratory analysis written after the Stage 1c and contagion data were seen. Nothing here is pre-registered; no frozen file or existing result is modified. "
         "Reads `runs/stage1c/extracted/stage1c-out` and `runs/contagion/greedy/extracted`.", "", summary(R7, E8).split("\n", 2)[2], ""]
    L += report_e7(R7, V) + [""] + report_e8(E8)
    return "\n".join(L) + "\n"


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t0 = time.time()
    dictionary = load_dictionary()
    mod = S.paper_module(S.fetch_paper(ROOT / "runs" / "paper_code_d95e009"))
    data = X.build(X.load_records(), dictionary)
    V = X.verify_against_paper(data, mod, dictionary)
    print("E7: Stage 1c rebuild verified;", V, f"({time.time() - t0:.0f}s)")
    R7 = run_e7(data, dictionary)
    print(f"E7 done ({time.time() - t0:.0f}s)")
    import analyze_contagion as A
    M, recs = A.load_batch(CONTAGION_OUT)
    problems = A.verify_and_regrade(M, recs, mod, out=CONTAGION_OUT)
    assert not problems, problems[:5]
    print("E8: contagion rebuild verified by the frozen verifier;", f"({time.time() - t0:.0f}s)")
    E8 = e8_diag(M, recs, mod, dictionary)
    md = make_report(R7, V, E8)
    OUT.write_text(md, encoding="utf-8", newline="\n")
    print(summary(R7, E8))
    print(f"written: {OUT} ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
