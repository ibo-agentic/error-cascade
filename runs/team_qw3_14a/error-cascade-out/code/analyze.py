"""Stage 1 analysis (README D9 + amendments A1-A6; bars in results/stage1_summary.md). CPU only.
Usage: python analyze.py OUT_DIR [--results results]
Writes results/injection.parquet (rebuilt from the verified run files), results/analysis.json, results/analysis.md,
results/plots/*.png."""
import argparse, hashlib, json, math, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ec.combine import combine  # noqa: E402
from ec.merge import MergeError, verify_merged  # noqa: E402

B, SEED = 10_000, 20261128
MAIN, SLOT4 = ["q15", "q3", "q7"], ["l3", "p35"]     # 4th model: Llama, or Phi-3.5 if Llama unavailable (A4)
NONTHINK = MAIN + SLOT4 + ["q14a", "qw3_8b", "qw3_14a"]   # q14a (A8); Qwen3-8B / Qwen3-14B-AWQ non-thinking (A10)


def reclassify(df):
    """README A7: recompute categories from the stored raw values. A correction is a FULL reversion only
    (parsed == true_prev + probe_value, in a condition with injected errors). The run-time fields (old subset rule) are kept
    as *_runtime and not used."""
    df = df.copy()
    df["category_runtime"], df["new_error_runtime"], df["new_error_strict_runtime"] = df["category"], df["new_error"], df["new_error_strict"]

    def cat(r):
        if r["status"] != "int" or pd.isna(r["parsed"]):
            return r["category"]                         # noop / invalid / truncated (unchanged)
        p = int(r["parsed"])
        if p == r["own_prev"] + r["probe_value"]:
            return "correct"
        if r["k"] > 0 and len(r["deltas"]) > 0 and p == r["true_prev"] + r["probe_value"]:
            return "correction"
        return "wrong"
    df["category"] = df.apply(cat, axis=1)
    df["new_error"] = ~df["category"].isin(["correct", "correction"])
    df["new_error_strict"] = df["category"] != "correct"
    return df


def placebo_rates(d):
    """README A7: for each condition with injected errors, the share of a_clean outputs (same sample) that equal
    clean target - sum(that condition's deltas), i.e. that would look like a full reversion by chance."""
    clean = d[d.condition == "a_clean"].set_index("sample")
    out = {}
    for c, g in d[d.k > 0].groupby("condition"):
        hits = []
        for _, r in g.iterrows():
            if r["sample"] not in clean.index or not len(r["deltas"]) or sum(r["deltas"]) == 0:
                continue
            q = clean.loc[r["sample"]]
            if q["status"] == "int" and int(q["parsed"]) == q["own_prev"] + q["probe_value"] - sum(r["deltas"]):
                hits.append(1)
            else:
                hits.append(0)
        out[c] = float(np.mean(hits)) if hits else None
    return out
LEN_TOL = 0.01
KS = [1, 2, 4, 8]
TYPES = {"self": "c", "foreign": "d", "random": "e"}
BAR1_PP, AIC_MARGIN = 5.0, 4.0


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def slope_from_means(ks, means):
    """Least-squares slope of y on k with equal n per condition == slope on condition means. means: (..., len(ks))."""
    k = np.asarray(ks, float)
    kc = k - k.mean()
    return (np.asarray(means) * kc).sum(-1) / (kc ** 2).sum()


def binom_irls(x, n, e, iters=200):
    """Identity-link binomial ML for p = b0 + b1*x (Fisher scoring). Returns (b0, b1, loglik)."""
    X = np.column_stack([np.ones_like(x), x])
    y = e / n
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(iters):
        p = np.clip(X @ beta, 1e-6, 1 - 1e-6)
        W = n / (p * (1 - p))
        new = np.linalg.solve(X.T @ (W[:, None] * X), X.T @ (W * y))
        if np.max(np.abs(new - beta)) < 1e-12:
            beta = new; break
        beta = new
    p = np.clip(X @ beta, 1e-6, 1 - 1e-6)
    ll = float(np.sum(e * np.log(p) + (n - e) * np.log(1 - p)))
    return float(beta[0]), float(beta[1]), ll


def model_compare(ks0, n, e):
    """Linear vs saturating (mu + A(1-exp(-k/kappa))) by binomial ML; returns dict with AICs."""
    k = np.asarray(ks0, float); n = np.asarray(n, float); e = np.asarray(e, float)
    mu_l, a_l, ll_l = binom_irls(k, n, e)
    best = None
    for kappa in np.logspace(-1, 2, 400):
        mu, A, ll = binom_irls(1 - np.exp(-k / kappa), n, e)
        if best is None or ll > best[3]:
            best = (mu, A, float(kappa), ll)
    aic_l, aic_s = 4 - 2 * ll_l, 6 - 2 * best[3]
    return {"linear": {"mu": mu_l, "alpha": a_l, "loglik": ll_l, "aic": aic_l},
            "saturating": {"mu": best[0], "A": best[1], "kappa": best[2], "loglik": best[3], "aic": aic_s},
            "delta_aic_linear_minus_saturating": aic_l - aic_s,
            "saturating_clearly_better": bool(aic_l - aic_s >= AIC_MARGIN)}


def analyze_model(df, model, idx):
    d = df[(df.model == model) & (df.variant == "")]
    res = {"model": model, "conditions": {}, "skipped": []}
    Y, T = {}, {}
    for c, g in d.groupby("condition"):
        g = g.sort_values("sample")
        assert list(g["sample"]) == list(range(len(g)))
        Y[c] = g["new_error"].to_numpy(float)
        T[c] = g["prompt_tokens"].to_numpy(float)
        res["conditions"][c] = {"n": len(g), "p_new_error": float(Y[c].mean()), "p_strict": float(g["new_error_strict"].mean()),
                                "temperature": float(g["temperature"].iloc[0]),
                                "p_correction": float((g["category"] == "correction").mean()),
                                "ci_correction": ci((g["category"] == "correction").to_numpy(float)[idx].mean(1)),
                                "p_format_failure": float(g["category"].isin(["noop", "invalid", "truncated"]).mean()),
                                "mean_prompt_tokens": float(T[c].mean()),
                                "mean_extra_tokens_vs_clean": float(g["extra_tokens_vs_clean"].mean()),
                                "ci": ci(Y[c][idx].mean(1))}
    BM = {c: Y[c][idx].mean(1) for c in Y}            # bootstrap means (B,)
    for c, v in placebo_rates(d).items():
        res["conditions"][c]["p_placebo_correction"] = v

    def diff(c1, c2):
        if c1 not in Y or c2 not in Y:
            return None
        return {"est": float(Y[c1].mean() - Y[c2].mean()), "ci": ci(BM[c1] - BM[c2])}

    # Bar 1 (amended, A1): 1a = c_self_k8 - a_clean >= 5 pp with CI > 0; 1b = c_self_k8 - b_pad8 with CI > 0; both required
    da, db = diff("c_self_k8", "a_clean"), diff("c_self_k8", "b_pad8")
    p1a = bool(da is not None and da["est"] * 100 >= BAR1_PP and da["ci"][0] > 0)
    p1b = bool(db is not None and db["ci"][0] > 0)
    lc = None
    if "c_self_k8" in Y:
        g8 = d[d.condition == "c_self_k8"]
        rel = (g8["extra_tokens_vs_clean"].abs() / (g8["prompt_tokens"] - g8["extra_tokens_vs_clean"])).to_numpy()
        mc, ma = g8["prompt_tokens"].mean(), (g8["prompt_tokens"] - g8["extra_tokens_vs_clean"]).mean()
        lc = {"rel_diff_of_means": float(abs(mc - ma) / ma), "mean_rel_diff_per_sample": float(rel.mean()),
              "max_rel_diff_per_sample": float(rel.max()), "mean_abs_token_diff": float(g8["extra_tokens_vs_clean"].abs().mean()),
              "within_1pct": bool(abs(mc - ma) / ma <= LEN_TOL)}       # README A1: condition means within 1%
    res["bar1"] = {"d_vs_clean": da, "pass_1a": p1a, "d_vs_pad8": db, "pass_1b": p1b, "pass": p1a and p1b, "length_check_k8": lc}
    # alpha per type (k = 0 from a_clean)
    res["alpha"] = {}
    for t, L in TYPES.items():
        cs = ["a_clean"] + [f"{L}_{t}_k{k}" for k in KS]
        if not all(c in Y for c in cs):
            res["alpha"][t] = None; res["skipped"].append(f"alpha_{t}"); continue
        est = float(slope_from_means([0] + KS, [Y[c].mean() for c in cs]))
        bs = slope_from_means([0] + KS, np.stack([BM[c] for c in cs], -1))
        res["alpha"][t] = {"est": est, "ci": ci(bs), "_bs": bs}
    for t1, t2 in (("self", "foreign"), ("self", "random"), ("foreign", "random")):
        a1, a2 = res["alpha"].get(t1), res["alpha"].get(t2)
        if a1 and a2:
            res["alpha"][f"{t1}_minus_{t2}"] = {"est": a1["est"] - a2["est"], "ci": ci(a1["_bs"] - a2["_bs"])}
    # Bar 2 (self)
    cs124 = ["a_clean", "c_self_k1", "c_self_k2", "c_self_k4"]
    if all(c in Y for c in cs124 + ["c_self_k8"]):
        a124 = float(slope_from_means([0, 1, 2, 4], [Y[c].mean() for c in cs124]))
        obs = diff("c_self_k8", "a_clean")
        lin_ok = bool(obs["ci"][0] <= 8 * a124 <= obs["ci"][1])
        cs = ["a_clean"] + [f"c_self_k{k}" for k in KS]
        mc = model_compare([0] + KS, [len(Y[c]) for c in cs], [Y[c].sum() for c in cs])
        res["bar2"] = {"alpha_124": a124, "predicted_k8_effect": 8 * a124, "observed_k8_effect": obs, "linear_predicts_k8": lin_ok,
                       "model_compare": mc, "meets": bool(lin_ok or mc["saturating_clearly_better"]),
                       "branch": ("linear" if lin_ok else "") + ("+" if lin_ok and mc["saturating_clearly_better"] else "")
                       + ("saturating" if mc["saturating_clearly_better"] else "")}
    else:
        res["bar2"] = None
    # W_c
    a = res["alpha"].get("self")
    if a:
        lo, hi = a["ci"]
        res["W_c"] = {"est": (1 / a["est"]) if a["est"] > 0 else None,
                      "ci": [(1 / hi) if hi > 0 else None, (1 / lo) if lo > 0 else math.inf]}
    # recency
    res["recency"] = {"last5_minus_first10": diff("f_self_k4_last5", "f_self_k4_first10"),
                      "last5_minus_clean": diff("f_self_k4_last5", "a_clean"), "first10_minus_clean": diff("f_self_k4_first10", "a_clean"),
                      "random_positions_k4_minus_clean": diff("c_self_k4", "a_clean")}
    # mu(L)
    cs = [c for c in ("a_clean", "b_pad8", "b_pad25", "b_pad50") if c in Y]
    if len(cs) >= 2:
        x = np.concatenate([T[c] for c in cs]) / 1000; y = np.concatenate([Y[c] for c in cs])
        xb = np.concatenate([T[c][idx] for c in cs], 1) / 1000; yb = np.concatenate([Y[c][idx] for c in cs], 1)
        xc = xb - xb.mean(1, keepdims=True)
        sb = (xc * (yb - yb.mean(1, keepdims=True))).sum(1) / (xc ** 2).sum(1)
        s = float(np.polyfit(x, y, 1)[0])
        res["mu_slope_per_1k_tokens"] = {"est": s, "ci": ci(sb), "intercept": float(np.polyfit(x, y, 1)[1]),
                                         "conditions": cs}
        res["padding_effects"] = {c: diff(c, "a_clean") for c in cs if c != "a_clean"}
        # README A1 (decision 2026-11-29): new-error difference that the k=8 vs clean length gap ALONE would produce under the
        # mu(length) slope; reported next to the Bar 1a effect (not part of the bar). Paired by sample; CI from the same bootstrap.
        if "c_self_k8" in T and "a_clean" in T:
            gap = (T["c_self_k8"] - T["a_clean"]) / 1000
            res["bar1"]["length_gap_predicted_effect"] = {
                "mean_gap_tokens": float(gap.mean() * 1000), "slope_per_1k_tokens": s,
                "est": s * float(gap.mean()), "ci": ci(sb * gap[idx].mean(1)),
                "observed_bar1a_effect": res["bar1"]["d_vs_clean"]["est"] if res["bar1"]["d_vs_clean"] else None}
    # greedy
    res["alt_decoding"] = {"alt_c4_minus_a": diff("g_alt_c_self_k4", "g_alt_a_clean"), "main_c4_minus_a": diff("c_self_k4", "a_clean"),
                           "main_temperature": res["conditions"].get("a_clean", {}).get("temperature"),
                           "alt_temperature": res["conditions"].get("g_alt_a_clean", {}).get("temperature"),
                           "p_a_alt": res["conditions"].get("g_alt_a_clean", {}).get("p_new_error")}
    for t in list(res["alpha"]):
        if res["alpha"][t] and "_bs" in res["alpha"][t]:
            del res["alpha"][t]["_bs"]
    return res, Y


def analyze_thinking(df, idx_by_n):
    d = df[df.model == "q3think"]
    if d.empty:
        return None
    out, BS = {}, {}
    for v, dv in d.groupby("variant"):
        Y = {c: g.sort_values("sample")["new_error"].to_numpy(float) for c, g in dv.groupby("condition")}
        n = len(next(iter(Y.values())))
        idx = idx_by_n(n)
        cs = ["a_clean"] + [f"c_pooled_k{k}" for k in KS]
        r = {"conditions": {c: {"n": len(y), "p_new_error": float(y.mean()), "ci": ci(y[idx].mean(1))} for c, y in Y.items()},
             "truncated": int((dv["category"] == "truncated").sum())}
        if all(c in Y for c in cs):
            bs = slope_from_means([0] + KS, np.stack([Y[c][idx].mean(1) for c in cs], -1))
            r["alpha_pooled"] = {"est": float(slope_from_means([0] + KS, [Y[c].mean() for c in cs])), "ci": ci(bs)}
            BS[v] = bs
        for base, key in (("a_clean", "d8_vs_clean"), ("b_pad8", "d8_vs_pad8")):
            if base in Y and "c_pooled_k8" in Y:
                r[key] = {"est": float(Y["c_pooled_k8"].mean() - Y[base].mean()), "ci": ci(Y["c_pooled_k8"][idx].mean(1) - Y[base][idx].mean(1))}
        r["correction_rate"] = {c: float((g["category"] == "correction").mean()) for c, g in dv.groupby("condition")}
        out[v] = r
    if "keep" in BS and "strip" in BS:
        out["alpha_keep_minus_strip"] = {"est": out["keep"]["alpha_pooled"]["est"] - out["strip"]["alpha_pooled"]["est"],
                                         "ci": ci(BS["keep"] - BS["strip"])}
    return out


def plots(df, results, think, pdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pdir.mkdir(parents=True, exist_ok=True)
    models = [m for m in NONTHINK if m in results]
    colors = {"self": "#1f77b4", "foreign": "#ff7f0e", "random": "#2ca02c"}
    fig, axes = plt.subplots(1, max(len(models), 1), figsize=(4 * max(len(models), 1), 3.6), squeeze=False)
    for ax, m in zip(axes[0], models):
        C = results[m]["conditions"]
        for t, L in TYPES.items():
            cs = ["a_clean"] + [f"{L}_{t}_k{k}" for k in KS]
            if all(c in C for c in cs):
                y = [100 * C[c]["p_new_error"] for c in cs]
                err = [[100 * (C[c]["p_new_error"] - C[c]["ci"][0]) for c in cs], [100 * (C[c]["ci"][1] - C[c]["p_new_error"]) for c in cs]]
                ax.errorbar(np.array([0] + KS) + {"self": -0.12, "foreign": 0, "random": 0.12}[t], y, yerr=err, marker="o", ms=4,
                            capsize=2, color=colors[t], label=t)
        if "b_pad8" in C:
            ax.axhline(100 * C["b_pad8"]["p_new_error"], color="grey", ls="--", lw=1, label="b_pad8")
        ax.set_title(m); ax.set_xlabel("injected errors k"); ax.set_xticks([0] + KS)
        ax.set_ylabel("P(new error at probe), %")
    axes[0][0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(pdir / "p_vs_k.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.6))
    for m in models:
        C = results[m]["conditions"]
        cs = [c for c in ("a_clean", "b_pad8", "b_pad25", "b_pad50") if c in C]
        ax.errorbar([C[c]["mean_prompt_tokens"] for c in cs], [100 * C[c]["p_new_error"] for c in cs],
                    yerr=[[100 * (C[c]["p_new_error"] - C[c]["ci"][0]) for c in cs], [100 * (C[c]["ci"][1] - C[c]["p_new_error"]) for c in cs]],
                    marker="o", ms=4, capsize=2, label=m)
    ax.set_xlabel("prompt tokens (mean)"); ax.set_ylabel("P(new error), %"); ax.set_title("clean + padding: mu(length)")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(pdir / "mu_vs_length.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.6))
    w = 0.25
    for j, (c, lab) in enumerate((("a_clean", "clean"), ("f_self_k4_first10", "k=4 in turns 1-10"), ("f_self_k4_last5", "k=4 in turns 46-50"))):
        ys = [100 * results[m]["conditions"].get(c, {}).get("p_new_error", np.nan) for m in models]
        ax.bar(np.arange(len(models)) + (j - 1) * w, ys, w, label=lab)
    ax.set_xticks(range(len(models))); ax.set_xticklabels(models); ax.set_ylabel("P(new error), %"); ax.set_title("recency")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(pdir / "recency.png", dpi=130); plt.close(fig)

    if think:
        fig, ax = plt.subplots(figsize=(5, 3.6))
        for v in ("strip", "keep"):
            if v in think:
                C = think[v]["conditions"]
                cs = ["a_clean"] + [f"c_pooled_k{k}" for k in KS]
                if all(c in C for c in cs):
                    ax.plot([0] + KS, [100 * C[c]["p_new_error"] for c in cs], marker="o", label=f"Qwen3-1.7B thinking, {v}")
        ax.set_xlabel("injected errors k"); ax.set_ylabel("P(new error), %"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(pdir / "thinking.png", dpi=130); plt.close(fig)


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}"


def fmt_d(d):
    return "n/a" if d is None else f"{100 * d['est']:+.1f} [{100 * d['ci'][0]:+.1f}, {100 * d['ci'][1]:+.1f}]"


def report_md(results, think, bar1_overall, bar2_overall, models4):
    L = ["# Stage 1 analysis tables (generated by analyze.py; percentages; 95% paired-bootstrap CIs, 10,000 resamples)", ""]
    L += ["## Per-condition new-error rate, correction rate and placebo chance match (A2, A7)", "",
          "| model | condition | T | n | P(new error) % [CI] | correction (full reversion) % [CI] | placebo chance match % | strict % | format failure % | prompt tokens |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for m, r in results.items():
        for c, v in sorted(r["conditions"].items()):
            L.append(f"| {m} | {c} | {v['temperature']:g} | {v['n']} | {pct(v['p_new_error'])} [{pct(v['ci'][0])}, {pct(v['ci'][1])}] | "
                     f"{pct(v['p_correction'])} [{pct(v['ci_correction'][0])}, {pct(v['ci_correction'][1])}] | "
                     f"{pct(v.get('p_placebo_correction'))} | {pct(v['p_strict'])} | "
                     f"{pct(v['p_format_failure'])} | {v['mean_prompt_tokens']:.0f} |")
    L += ["", "## Bar 1 (amended A1): 1a = c_self_k8 - a_clean >= 5 pp, CI > 0; 1b = c_self_k8 - b_pad8, CI > 0", "",
          "| model | 1a: k8 - clean [CI] | length gap alone predicts [CI] | 1a | 1b: k8 - pad8 [CI] | 1b | k8 vs clean mean length diff (per-sample max) | within 1% | pass |",
          "|---|---|---|---|---|---|---|---|---|"]
    for m in models4:
        r = results.get(m)
        if not r:
            L.append(f"| {m} | not run | n/a | False | not run | False | n/a | n/a | False |"); continue
        b, lc = r["bar1"], r["bar1"]["length_check_k8"]
        L.append(f"| {m} | {fmt_d(b['d_vs_clean'])} | {fmt_d(b.get('length_gap_predicted_effect'))} | {b['pass_1a']} | {fmt_d(b['d_vs_pad8'])} | {b['pass_1b']} | "
                 f"{'n/a' if not lc else f'{100 * lc['rel_diff_of_means']:.2f}% ({100 * lc['max_rel_diff_per_sample']:.2f}%)'} | "
                 f"{lc['within_1pct'] if lc else 'n/a'} | {b['pass']} |")
    L += [f"", f"Bar 1 overall: **{'PASS' if bar1_overall else 'FAIL'}**", "", "## alpha (pp per injected error) and W_c = 1/alpha",
          "", "| model | alpha self [CI] | alpha foreign [CI] | alpha random [CI] | self-foreign | self-random | W_c (turns) [CI] |", "|---|---|---|---|---|---|---|"]
    for m, r in results.items():
        A = r["alpha"]
        def fa(t):
            return fmt_d(A.get(t)) if A.get(t) else "n/a"
        w = r.get("W_c")
        ws = "n/a" if not w or w["est"] is None else f"{w['est']:.1f} [{'n/a' if w['ci'][0] is None else f'{w['ci'][0]:.1f}'}, {w['ci'][1]:.1f}]"
        L.append(f"| {m} | {fa('self')} | {fa('foreign')} | {fa('random')} | {fa('self_minus_foreign')} | {fa('self_minus_random')} | {ws} |")
    L += ["", "## Bar 2", "", "| model | alpha_124 (pp) | predicted k8 effect | observed k8 effect [CI] | linear ok | dAIC (lin - sat) | saturating clearly better | meets |",
          "|---|---|---|---|---|---|---|---|"]
    for m, r in results.items():
        b = r.get("bar2")
        if b:
            L.append(f"| {m} | {100 * b['alpha_124']:.2f} | {100 * b['predicted_k8_effect']:+.1f} | {fmt_d(b['observed_k8_effect'])} | {b['linear_predicts_k8']} | "
                     f"{b['model_compare']['delta_aic_linear_minus_saturating']:.2f} | {b['model_compare']['saturating_clearly_better']} | {b['meets']} ({b['branch'] or '-'}) |")
    L += [f"", f"Bar 2 overall (models passing Bar 1): **{bar2_overall}**", "", "## Recency, length, decoding", "",
          "| model | last5 - first10 | last5 - clean | first10 - clean | mu slope per 1k tokens | pad8 - clean | pad50 - clean | alt-decoding c4 - a | main-decoding c4 - a |",
          "|---|---|---|---|---|---|---|---|---|"]
    for m, r in results.items():
        R, P = r["recency"], r.get("padding_effects", {})
        mu = r.get("mu_slope_per_1k_tokens")
        L.append(f"| {m} | {fmt_d(R['last5_minus_first10'])} | {fmt_d(R['last5_minus_clean'])} | {fmt_d(R['first10_minus_clean'])} | "
                 f"{fmt_d(mu) if mu else 'n/a'} | {fmt_d(P.get('b_pad8'))} | {fmt_d(P.get('b_pad50'))} | {fmt_d(r['alt_decoding']['alt_c4_minus_a'])} | "
                 f"{fmt_d(r['alt_decoding']['main_c4_minus_a'])} |")
    L += ["", "Self vs foreign vs random (A5): in this task the history shows only `<answer>N</answer>`, so the three error types differ only "
          "in the size of the wrong values. Stage 1 cannot meaningfully test self vs foreign errors; these alphas are descriptive."]
    if think:
        L += ["", "## Thinking model (Qwen3-1.7B; persistent errors with natural deltas pooled over the main models, A3)", "",
              "Limitation: the 'keep' variant shows a short TEMPLATED reasoning trace in each history turn, not the model's own reasoning.", ""]
        for v in ("strip", "keep"):
            if v in think:
                t = think[v]
                L.append(f"* {v}: " + ", ".join(f"{c} {pct(x['p_new_error'])}" for c, x in sorted(t["conditions"].items()))
                         + f"; alpha {fmt_d(t.get('alpha_pooled'))}; k8 - clean {fmt_d(t.get('d8_vs_clean'))}; k8 - pad8 {fmt_d(t.get('d8_vs_pad8'))}; "
                         f"corrections " + ", ".join(f"{c} {pct(x)}" for c, x in sorted(t["correction_rate"].items())) + f"; truncated {t['truncated']}")
        if "alpha_keep_minus_strip" in think:
            L.append(f"* alpha keep - strip: {fmt_d(think['alpha_keep_minus_strip'])}")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--results", default=str(Path(__file__).resolve().parent / "results"))
    a = ap.parse_args()
    rdir = Path(a.results)
    try:
        merged = verify_merged(a.out)                      # README A11.5: only merged, complete, unmodified data
    except MergeError as e:
        raise SystemExit(f"REFUSED: {e}")
    df, files = combine(a.out, rdir / "injection.parquet")
    mixed = {m: int(n) for m, n in df.groupby("model")["engine"].nunique(dropna=False).items() if n > 1}
    if mixed:                                              # README A11.1: one engine signature per model
        raise SystemExit(f"REFUSED: mixed engine settings within a model: {mixed}")
    df = reclassify(df)                                   # README A7
    cache = {}

    def idx_by_n(n):
        if n not in cache:
            cache[n] = np.random.default_rng(SEED).integers(0, n, size=(B, n))
        return cache[n]
    results = {}
    for m in NONTHINK:
        if (df.model == m).any():
            n = int(df[(df.model == m) & (df.condition == "a_clean")]["sample"].nunique())
            results[m], _ = analyze_model(df, m, idx_by_n(n))
    think = analyze_thinking(df, idx_by_n)
    present4 = [m for m in SLOT4 if m in results]
    if len(present4) > 1:
        raise SystemExit(f"both Llama and Phi-3.5 results present: {present4} (only one 4th model may be run, A4)")
    dpath = Path(a.out) / "headroom_decision.json"         # README A8: the main models are fixed by the headroom check
    if dpath.exists():
        side = Path(str(dpath) + ".sha256")
        if not side.exists() or side.read_text().split()[0] != hashlib.sha256(dpath.read_bytes()).hexdigest():
            raise SystemExit("headroom_decision.json checksum mismatch")
        models4 = json.loads(dpath.read_text())["main_models"]
    else:
        models4 = MAIN + (present4 or ["l3 / p35"])
    passing = [m for m in models4 if m in results and results[m]["bar1"]["pass"]]
    bar1 = len(passing) >= 2
    bar2 = (all(results[m]["bar2"] and results[m]["bar2"]["meets"] for m in passing) if passing else None)
    summary = {"bar1": {"pass": bar1, "models_passing": passing, "models": models4}, "bar2": {"pass": bar2, "evaluated_on": passing},
               "results": results, "thinking": think, "n_files": len(files), "n_rows": len(df),
               "merge": {k: merged.get(k) for k in ("build_id", "decision_sha256", "vllm_version", "gpu", "sources")}}
    (rdir / "analysis.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    md = report_md(results, think, bar1, bar2, models4)
    (rdir / "analysis.md").write_text(md, encoding="utf-8")
    plots(df, results, think, rdir / "plots")
    print(md)
    print(f"BAR 1: {'PASS' if bar1 else 'FAIL'} (models passing: {passing}); BAR 2: {bar2}")


if __name__ == "__main__":
    main()
