"""[E] EXPLORATORY, POST HOC - NOT PRE-REGISTERED. Checks for the ACL short paper. Reads frozen data through the frozen loaders; edits nothing frozen.

  1. Near-leak dose-response: contagion near arms N0/N1 (greedy) and Stage 3 Nin/Nout per model, binned by how many times the target word occurs among the
     source-history words (0, 1, 2, 3+).
  2. Recovery share R = (X3 - X1) / (X0 - X1) (Stage 4 W arms; Stage 3 A arms) and lambda = -5 / ln(1 - R), with joint paired bootstrap CIs.
  3. Stage 1c: G1 accuracy vs corruption rate p, straight line and quadratic fits.
Writes results/exploratory/acl_checks.md and .json. Bootstrap: 10,000 resamples over seeds (over key sequences for Stage 1c), fixed seeds.
    python analysis/exploratory/acl_checks.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis"))

TAG = "[E] exploratory, post hoc"
B, SEED = 10_000, 20261207
BIN_LABELS = ("0", "1", "2", "3+")
CONTAGION_OUT = ROOT / "runs" / "contagion" / "greedy" / "extracted" / "results" / "contagion"
S3_MODELS = ("qwen3_8b", "llama31_8b", "qwen25_7b")
S4_MODELS = ("qwen3_8b", "llama31_8b", "qwen25_7b")
CLEAN_WINDOW = 5


def s3_dir(m):
    return ROOT / "runs" / "stage3" / m / "extracted" / "results" / "stage3" / m


def s4_dir(m):
    return ROOT / "runs" / "stage4" / m / "extracted" / "results" / "stage4" / m


# ---------------- generic helpers ----------------
def boot_idx(n, seed, b=B):
    return np.random.default_rng(seed).integers(0, n, size=(b, n))


def pct(x, lo=2.5, hi=97.5):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, lo)), float(np.percentile(x, hi))] if len(x) else [float("nan")] * 2


def bin_of(count):
    return min(int(count), 3)


def repeat_count(rec):
    """How many of the source-history words equal the target word (the key of the last turn)."""
    key = rec["keys"][-1]
    return sum(w == key for w in rec["source_words"])


def paired_diff(a, b, seed):
    """a, b: 0/1 arrays over the same seeds. mean(a) - mean(b), paired bootstrap 95% CI over seeds."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    if n == 0:
        return {"n": 0, "acc_a": None, "acc_b": None, "diff_pp": None, "ci95_pp": [None, None]}
    dv = (a - b)[boot_idx(n, seed)].mean(axis=1)
    return {"n": n, "acc_a": float(a.mean()), "acc_b": float(b.mean()), "diff_pp": 100 * float((a - b).mean()), "ci95_pp": [100 * x for x in pct(dv)]}


def share(num, den, seed):
    """sum(num) / sum(den) with a bootstrap over the items; None when den is empty."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if den.sum() == 0:
        return {"n": 0, "k": 0, "share": None, "ci95": [None, None]}
    idx = boot_idx(len(num), seed)
    with np.errstate(invalid="ignore", divide="ignore"):
        bs = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    return {"n": int(den.sum()), "k": int(num.sum()), "share": float(num.sum() / den.sum()), "ci95": pct(bs)}


def copy_flags(rec_arm, bad_rec):
    """Per seed: (copy as running total, copy as bare value). The planted wrong value of the target word = the corrupted values shown at the source turns where the
    source word is the target word (bad_rec = the N1 / Nin1 record of the same seed; N0 / Nin0 are compared against the values that WOULD have been shown).
    total form: parsed - shown_prev equals a planted value; alone form: parsed equals a planted value. Parse failures count as no copy. Empty (no source turn
    with the target word) -> False."""
    key = bad_rec["keys"][-1]
    planted = {v for w, v in zip(bad_rec["source_words"], bad_rec["source_shown"]) if w == key}
    p = rec_arm.get("parsed")
    if p is None or not planted:
        return False, False
    return (p - rec_arm["shown_prev"]) in planted, p in planted


# ---------------- 1. near-leak dose-response ----------------
def dose_response(rec0, rec1, seed=SEED):
    """rec0, rec1: records of the clean arm and the wrong-history arm for the same seeds (same order). One row per repeat-count bin."""
    assert [r["seed"] for r in rec0] == [r["seed"] for r in rec1]
    cnt = np.array([bin_of(repeat_count(r)) for r in rec1])
    assert [bin_of(repeat_count(r)) for r in rec0] == list(cnt)
    g0 = np.array([bool(r["g1"]) for r in rec0], float)
    g1 = np.array([bool(r["g1"]) for r in rec1], float)
    f1 = np.array([copy_flags(r, b) for r, b in zip(rec1, rec1)], float).reshape(-1, 2)
    f0 = np.array([copy_flags(r, b) for r, b in zip(rec0, rec1)], float).reshape(-1, 2)
    rows = []
    for k, lab in enumerate(BIN_LABELS):
        m = cnt == k
        d = paired_diff(g0[m], g1[m], seed + 10 * k)
        e1, e0 = 1 - g1[m], 1 - g0[m]
        row = {"bin": lab, **d, "n_err_1": int(e1.sum()), "n_err_0": int(e0.sum())}
        if k == 0:
            row["copy"] = None            # no planted value for a word that never appeared
        else:
            row["copy"] = {"N1_total": share(f1[m, 0] * e1, e1, seed + 100 + k), "N1_alone": share(f1[m, 1] * e1, e1, seed + 200 + k),
                           "N0_total": share(f0[m, 0] * e0, e0, seed + 300 + k), "N0_alone": share(f0[m, 1] * e0, e0, seed + 400 + k)}
        rows.append(row)
    return rows


# ---------------- 2. recovery share and decay ----------------
def lam_of(R):
    return -CLEAN_WINDOW / math.log(1 - R) if 0 < R < 1 else None


def recovery(x0, x1, x3, seed=SEED):
    """x0, x1, x3: 0/1 arrays over the SAME seeds (clean baseline, fully corrupted, clean recent window). R = (x3 - x1) / (x0 - x1); the same resampled seeds
    are used for all three arms in every draw."""
    x0, x1, x3 = (np.asarray(x, float) for x in (x0, x1, x3))
    n = len(x0)
    idx = boot_idx(n, seed)
    m0, m1, m3 = x0[idx].mean(1), x1[idx].mean(1), x3[idx].mean(1)
    den = m0 - m1
    with np.errstate(invalid="ignore", divide="ignore"):
        Rb = (m3 - m1) / den
    d0, d1, d3 = x0.mean(), x1.mean(), x3.mean()
    R = float((d3 - d1) / (d0 - d1)) if d0 != d1 else None
    zero = den == 0
    low = (~zero) & (Rb <= 0)
    high = (~zero) & (Rb >= 1)
    ok = (~zero) & (Rb > 0) & (Rb < 1)
    lam_b = -CLEAN_WINDOW / np.log(1 - Rb[ok])
    return {"n": n, "acc": [float(d0), float(d1), float(d3)], "R": R, "R_ci95": pct(Rb[~zero]), "lambda": lam_of(R) if R is not None else None,
            "lambda_ci95": pct(lam_b) if ok.any() else [None, None], "draws": B, "draws_valid": int(ok.sum()), "draws_R_le_0": int(low.sum()),
            "draws_R_ge_1": int(high.sum()), "draws_denominator_zero": int(zero.sum())}


# ---------------- 3. dose vs corruption rate (Stage 1c) ----------------
def chi2_sf(x, df):
    if x <= 0:
        return 1.0
    if df % 2 == 0:
        return math.exp(-x / 2) * sum((x / 2) ** i / math.factorial(i) for i in range(df // 2))
    s = math.erfc(math.sqrt(x / 2))
    term = math.sqrt(2 * x / math.pi) * math.exp(-x / 2)
    tot = 0.0
    for i in range(1, (df - 1) // 2 + 1):
        tot += term
        term = term * x / (2 * i + 1)
    return s + tot


def fit_poly(p, m, deg):
    A = np.vander(p, deg + 1, increasing=True)
    coef, *_ = np.linalg.lstsq(A, m, rcond=None)
    return coef, A @ coef


def dose_fits(ps, Y, seed=SEED):
    """ps: corruption rates; Y: (len(ps), N) 0/1 G1 outcomes, column j = the same key sequence at every p. OLS on the cell means (equal n per p, so identical to OLS on
    the individual outcomes). Bootstrap over key sequences (columns), refitting in every draw."""
    ps = np.asarray(ps, float)
    K, N = Y.shape
    m = Y.mean(axis=1)
    idx = boot_idx(N, seed)
    Mb = np.stack([Y[:, i].mean(axis=1) for i in idx])                        # (B, K)
    out = {"p": list(map(float, ps)), "n_per_p": N, "acc": [float(x) for x in m], "acc_ci95": [pct(Mb[:, k]) for k in range(K)], "fits": {}}
    for name, deg in (("line", 1), ("quadratic", 2)):
        coef, fit = fit_poly(ps, m, deg)
        cb = np.stack([fit_poly(ps, Mb[b], deg)[0] for b in range(B)])
        fb = np.stack([fit_poly(ps, Mb[b], deg)[1] for b in range(B)])
        res = m - fit
        rb = Mb - fb
        var = np.maximum(fit * (1 - fit), 1e-9) / N                           # binomial variance of a cell mean at the fitted value
        chi = float((res ** 2 / var).sum())
        df = K - (deg + 1)
        rss = float((res ** 2).sum())
        out["fits"][name] = {"coef": [float(c) for c in coef], "coef_ci95": [pct(cb[:, j]) for j in range(deg + 1)], "fitted": [float(x) for x in fit],
                             "residual_pp": [100 * float(r) for r in res], "residual_ci95_pp": [[100 * x for x in pct(rb[:, k])] for k in range(K)],
                             "rss_pp2": 1e4 * rss, "residual_sd_pp": 100 * math.sqrt(rss / df) if df > 0 else None, "chi2_binomial": chi, "df": df,
                             "p_chi2": chi2_sf(chi, df) if df > 0 else None, "aic_cellmeans": K * math.log(rss / K) + 2 * (deg + 1) if rss > 0 else None,
                             "residual_ci_all_contain_0": all(lo <= 0 <= hi for lo, hi in rb_ci(rb))}
    q = out["fits"]["quadratic"]["coef_ci95"][2]
    out["quadratic_term_ci_contains_0"] = bool(q[0] <= 0 <= q[1])
    return out


def rb_ci(rb):
    return [pct(rb[:, k]) for k in range(rb.shape[1])]


# ---------------- formatting ----------------
def f1(x):
    return "n/a" if x is None else f"{x:.1f}"


def fci(c, scale=1.0, d=1):
    return "n/a" if c is None or c[0] is None else f"[{c[0] * scale:.{d}f}, {c[1] * scale:.{d}f}]"


def fshare(s):
    if s is None:
        return "n/a"
    if s["share"] is None:
        return "n = 0"
    return f"{100 * s['share']:.1f}% {fci(s['ci95'], 100)} ({s['k']}/{s['n']})"


def dose_table(rows, a0, a1):
    L = [f"| repeat count | n items | {a0} acc % | {a1} acc % | {a0} − {a1} (pp) | 95% CI | {a1} errors (n) | {a1} copy share, total form | {a1} copy share, value alone | "
         f"{a0} errors (n) | {a0} copy share, total form (reference) | {a0} copy share, value alone (reference) |", "|" + "---|" * 12]
    for r in rows:
        if r["n"] == 0:
            continue                    # bins with no items (e.g. repeat count 0 in Nin, ≥ 1 in Nout) are not shown
        c = r["copy"]
        L.append(f"| {r['bin']} | {r['n']} | " + (f"{100 * r['acc_a']:.1f} | {100 * r['acc_b']:.1f} | {r['diff_pp']:+.1f} | {fci(r['ci95_pp'])}" if r["n"] else "n/a | n/a | n/a | n/a") +
                 f" | {r['n_err_1']} | " + (" | ".join(fshare(c[k]) for k in ("N1_total", "N1_alone")) if c else "n/a | n/a") + f" | {r['n_err_0']} | " +
                 (" | ".join(fshare(c[k]) for k in ("N0_total", "N0_alone")) if c else "n/a | n/a") + " |")
    return L


# ---------------- main ----------------
def run():
    import analyze_contagion as AC
    import analyze_stage3 as A3
    import analyze_stage4 as A4
    import explore_1c_conditional as X
    res = {"tag": TAG, "bootstrap": {"resamples": B, "seed": SEED}}
    # --- 1a. contagion near arms
    M, recs = AC.load_batch(CONTAGION_OUT)
    AC.check_paired_seeds(recs)
    res["contagion"] = {"n_seeds": len(recs["N0"]), "R": M["R"], "rows": dose_response(recs["N0"], recs["N1"])}
    # --- 1b. Stage 3 Nin / Nout
    res["stage3_dose"] = {}
    for m in S3_MODELS:
        M3, r3 = A3.load_batch(s3_dir(m))
        A3.check_paired_seeds(r3)
        res["stage3_dose"][m] = {"Nin": dose_response(r3["Nin0"], r3["Nin1"]), "Nout": dose_response(r3["Nout0"], r3["Nout1"]), "n_in": len(r3["Nin0"]), "n_out": len(r3["Nout0"])}
        res["stage3_dose"][m]["recovery"] = recovery(*(np.array([bool(r["g1"]) for r in r3[a]], float) for a in ("A0", "A1", "A3")), seed=SEED + 3)
        for a in ("A0", "A1", "A3"):
            assert [r["seed"] for r in r3[a]] == [r["seed"] for r in r3["A0"]]
    # --- 2. Stage 4 recovery
    res["stage4_recovery"] = {}
    for m in S4_MODELS:
        M4, r4 = A4.load_batch(s4_dir(m))
        for a in ("W0", "W1", "W3"):
            assert [r["seed"] for r in r4[a]] == [r["seed"] for r in r4["W0"]]
        res["stage4_recovery"][m] = recovery(*(np.array([bool(r["g1"]) for r in r4[a]], float) for a in ("W0", "W1", "W3")), seed=SEED + 4)
    # --- 3. Stage 1c
    d = X.load_records()
    ps = sorted(d)
    assert all([r["sample"] for r in d[p]] == list(range(len(d[ps[0]]))) for p in ps), "samples must be paired across p"
    Y = np.array([[bool(r["g1"]) for r in d[p]] for p in ps], float)
    res["stage1c"] = dose_fits(ps, Y)
    return res


def report(res):
    L = [f"# ACL checks, tables only: {TAG}", "",
         f"Every section below is {TAG}: not pre-registered, no pass bars. Frozen files and frozen data are only read. Bootstrap: {B:,} resamples, fixed seed {SEED} (offsets per table). "
         "CIs are 95% percentile intervals. n is given in every cell.", "",
         "Definitions. Repeat count = number of the source-history words equal to the target word (the key of the last turn); bins 0, 1, 2, 3+. Leak = clean arm − wrong-history arm "
         "(paired bootstrap over seeds within the bin). Copy share = share of the arm's G1 errors whose answer equals a planted wrong value of the target word (a corrupted value "
         "shown at one of its source turns; for the clean arm, the value that would have been shown): total form = parsed − shown running total equals the value; value alone = parsed "
         "equals the value. Not defined for repeat count 0 (no planted value). Parse failures count as no copy.", ""]
    c = res["contagion"]
    L += [f"## 1a. Contagion near arms N0 / N1 (greedy), by repeat count: {TAG}", "", f"n = {c['n_seeds']} paired seeds; source history = 80 turns; R = {c['R']} running-sum turns.", ""]
    L += dose_table(c["rows"], "N0", "N1") + [""]
    L += [f"## 1b. Stage 3 Nin / Nout by repeat count, per model: {TAG}", "", "Nin: the target word is among the source words by construction (repeat count ≥ 1); Nout: it is not (repeat count 0).", ""]
    for m, v in res["stage3_dose"].items():
        L += [f"### {m} (Nin n = {v['n_in']} paired seeds, Nout n = {v['n_out']})", "", "Nin0 / Nin1:", ""] + dose_table(v["Nin"], "Nin0", "Nin1") + ["", "Nout0 / Nout1:", ""] + dose_table(v["Nout"], "Nout0", "Nout1") + [""]
    L += [f"## 2. Recovery share R and decay constant λ: {TAG}", "", "R = (X3 − X1) / (X0 − X1): Stage 4 grid walk X = W (W0, W1, W3); Stage 3 X = A (A0, A1, A3). λ = −5 / ln(1 − R) (exponential decay over turns, clean window 5). "
          "Paired bootstrap resamples seeds jointly across the three arms. R and λ CIs use the draws where they are defined (λ: 0 < R < 1; R: denominator ≠ 0); the counts of draws with "
          "R ≤ 0, R ≥ 1 or a zero denominator are given, out of 10,000.", "",
          "| data | model | n seeds | X0 % | X1 % | X3 % | R | R 95% CI | λ (turns) | λ 95% CI | draws used | draws R ≤ 0 | draws R ≥ 1 | draws denominator 0 |", "|" + "---|" * 14]
    for name, src in (("Stage 4 W", res["stage4_recovery"]), ("Stage 3 A", {m: v["recovery"] for m, v in res["stage3_dose"].items()})):
        for m, r in src.items():
            a = r["acc"]
            L.append(f"| {name} | {m} | {r['n']} | {100 * a[0]:.1f} | {100 * a[1]:.1f} | {100 * a[2]:.1f} | " + (f"{r['R']:.3f}" if r["R"] is not None else "n/a") + f" | {fci(r['R_ci95'], 1, 3)} | " +
                     (f"{r['lambda']:.2f}" if r["lambda"] is not None else "undefined (R outside (0, 1))") + f" | {fci(r['lambda_ci95'], 1, 2)} | {r['draws_valid']} | {r['draws_R_le_0']} | {r['draws_R_ge_1']} | {r['draws_denominator_zero']} |")
    s = res["stage1c"]
    L += ["", f"## 3. Stage 1c: G1 accuracy vs corruption rate p: {TAG}", "", f"n = {s['n_per_p']} key sequences per p, paired across p (the same sample index at every p). Bootstrap over key sequences, refitting in each draw.", "",
          "| p | n | G1 acc % | 95% CI | line fit % | line residual (pp) | residual 95% CI | quadratic fit % | quadratic residual (pp) | residual 95% CI |", "|" + "---|" * 10]
    ln, qd = s["fits"]["line"], s["fits"]["quadratic"]
    for k, p in enumerate(s["p"]):
        L.append(f"| {p:g} | {s['n_per_p']} | {100 * s['acc'][k]:.1f} | {fci(s['acc_ci95'][k], 100)} | {100 * ln['fitted'][k]:.1f} | {ln['residual_pp'][k]:+.2f} | {fci(ln['residual_ci95_pp'][k], 1, 2)} | "
                 f"{100 * qd['fitted'][k]:.1f} | {qd['residual_pp'][k]:+.2f} | {fci(qd['residual_ci95_pp'][k], 1, 2)} |")
    L += ["", "Fits (OLS on the six cell means, equal n per p): accuracy = a + b·p (line), a + b·p + c·p² (quadratic). Coefficients in accuracy units per unit p.", "",
          "| fit | a (95% CI) | b (95% CI) | c (95% CI) | RSS (pp²) | residual SD (pp) | df | χ² (binomial variance) | p (χ²) | AIC (cell means) | all residual CIs contain 0 |", "|" + "---|" * 11]
    for name, f in (("line", ln), ("quadratic", qd)):
        co = [f"{f['coef'][j]:+.4f} {fci(f['coef_ci95'][j], 1, 4)}" for j in range(len(f["coef"]))]
        co += ["n/a"] * (3 - len(co))
        L.append(f"| {name} | " + " | ".join(co) + f" | {f['rss_pp2']:.2f} | {f1(f['residual_sd_pp'])} | {f['df']} | {f['chi2_binomial']:.2f} | " + (f"{f['p_chi2']:.3g}" if f["p_chi2"] is not None else "n/a") +
                 f" | {f['aic_cellmeans']:.2f} | {'yes' if f['residual_ci_all_contain_0'] else 'no'} |")
    L += ["", f"Quadratic coefficient c: 95% CI contains 0: {'yes' if s['quadratic_term_ci_contains_0'] else 'no'}. The χ² uses independent-binomial variances at the fitted value; the six cells share the same key sequences, so the "
          "bootstrap residual intervals are the paired-aware check.", ""]
    return "\n".join(L)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    res = run()
    out = ROOT / "results" / "exploratory"
    out.mkdir(parents=True, exist_ok=True)
    (out / "acl_checks.md").write_text(report(res), encoding="utf-8", newline="\n")
    (out / "acl_checks.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("written", out / "acl_checks.md")


if __name__ == "__main__":
    main()
