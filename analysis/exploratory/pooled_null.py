"""[E] EXPLORATORY, POST HOC - NOT PRE-REGISTERED. Pooled cross-task estimate for the ACL short paper. Reads frozen data through the frozen loaders, graders and analysis helpers;
edits nothing frozen. Writes results/exploratory/{pooled_null.md, pooled_null.json, thinking_check.md, relatedness_forest.png, relatedness_forest.svg}.

Sign convention everywhere: HARM = clean-history accuracy - wrong-history accuracy, in percentage points (positive = the wrong history hurt).
Steps: 0 reproduce the frozen headline numbers (stops on any mismatch > 0.1 pt), 1 unit table, 2 pooled estimate (DerSimonian-Laird random effects and fixed effect),
3 largest harm not ruled out and TOST margins 2/3/4/5, 4 cluster-bootstrap sensitivity, 5 minimum detectable effect, 6 figure, 7 thinking-mode check.
    python analysis/exploratory/pooled_null.py
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis"))

TAG = "[E] exploratory, post hoc"
B = 10_000
SEED = 20261209                      # exploratory bootstrap seed for everything below that is not a reuse of a frozen resampling
FLOOR = 0.25                         # frozen floor rule (Stage 4 / 5): clean-arm accuracy at least 25%
MARGINS = (2.0, 3.0, 4.0, 5.0)
TOL = 0.1                            # reproduction tolerance, percentage points
OUT = ROOT / "results" / "exploratory"
CONTAGION_OUT = ROOT / "runs" / "contagion" / "greedy" / "extracted" / "results" / "contagion"
PAPER_DIR = ROOT / "runs" / "paper_code_d95e009"

MODEL_LABEL = {"qwen3_8b": "Qwen3-8B", "llama31_8b": "Llama-3.1-8B", "qwen25_7b": "Qwen2.5-7B", "qwen25_14b_awq": "Qwen2.5-14B-AWQ"}
S3_MODELS = ("qwen3_8b", "llama31_8b", "qwen25_7b")
GROUP_TITLE = {"within": "Same-task harm", "near": "Shared-word leak", "cross": "Unrelated-task change", "other": "Other (information only)"}

# two-sided t quantiles (no scipy): df -> (97.5%, 95%)
T_Q = {1: (12.706, 6.314), 2: (4.303, 2.920), 3: (3.182, 2.353), 4: (2.776, 2.132), 5: (2.571, 2.015)}


def src_dir(kind, model):
    if kind == "contagion":
        return CONTAGION_OUT
    return ROOT / "runs" / kind / model / "extracted" / "results" / kind / model


def rel(p):
    return str(Path(p).resolve().relative_to(ROOT)).replace("\\", "/")


# ---------------- row specification ----------------
# (kind, model, test id of the frozen claim, group, marker, clean arm, wrong arm, description)
def row_specs():
    R = []
    for m in S3_MODELS:
        R.append(("stage3", m, "S0", "within", None, "A0", "A1", "Sinha running sum, own history corrupted"))
    for m in S3_MODELS:
        R.append(("stage4", m, "T0", "within", None, "W0", "W1", "grid walk, own history corrupted"))
    R.append(("stage5", "qwen25_14b_awq", "U0", "within", None, "W0", "W1", "grid walk, own history corrupted"))
    R.append(("contagion", "qwen3_8b", "H2", "near", None, "N0", "N1", "shared-word leak: target word among the wrong source words"))
    for m in S3_MODELS:
        R.append(("stage3", m, "S5", "near", None, "Nin0", "Nin1", "shared-word leak: target word among the wrong source words"))
    R.append(("contagion", "qwen3_8b", "H1", "cross", "marked", "F0", "F1", "word reversal earlier, running sum after a 'New task:' header"))
    for m in S3_MODELS:
        R.append(("stage3", m, "S3", "cross", "marked", "F0", "F1", "word reversal earlier, running sum after a 'New task:' header"))
    for m in S3_MODELS:
        R.append(("stage4", m, "T2", "cross", "marked", "FM0", "FM1", "word reversal earlier, grid walk after a 'New task:' header"))
    for m in S3_MODELS:
        R.append(("stage4", m, "T3", "cross", "unmarked", "FU0", "FU1", "word reversal earlier, grid walk, no marker"))
    R.append(("stage5", "qwen25_14b_awq", "U1", "cross", "unmarked", "FU0", "FU1", "word reversal earlier, grid walk, no marker"))
    for m in S3_MODELS:
        R.append(("stage3", m, "S6", "other", None, "Nout0", "Nout1", "shared vocabulary, target word NOT among the wrong source words"))
    return R


STAGE_LABEL = {"contagion": "Contagion", "stage3": "Stage 3", "stage4": "Stage 4", "stage5": "Stage 5"}


# ---------------- loading (frozen loaders, frozen re-grading, frozen analysis) ----------------
def load_source(kind, model, mod):
    """Returns {M, recs, problems, res, out}: the manifest, the records, the frozen verify_and_regrade problems (empty = every history and grade reproduced from the raw
    outputs), and the frozen analyze_records output."""
    import analyze_contagion as AC
    import analyze_stage3 as A3
    import analyze_stage4 as A4
    import analyze_stage5 as A5
    from ec.task import load_dictionary
    out = src_dir(kind, model)
    if kind == "contagion":
        M, recs = AC.load_batch(out)
        AC.check_paired_seeds(recs)
        prob = AC.verify_and_regrade(M, recs, mod, out=out)
        res = AC.analyze_records(recs, M["decoding"])
    elif kind == "stage3":
        M, recs, prob = A3.load_runs([str(out)], mod=mod)
        res = A3.analyze_records(recs, M["family"], load_dictionary())
    elif kind == "stage4":
        M, recs = A4.load_batch(out)
        prob = A4.verify_and_regrade(M, recs, mod, out=str(out))
        res = A4.analyze_records(recs, M["family"])
    elif kind == "stage5":
        M, recs = A5.load_batch(out)
        prob = A5.verify_and_regrade(M, recs, mod, out=str(out))
        res = A5.analyze_records(recs, M["family"])
    else:
        raise ValueError(kind)
    return {"M": M, "recs": recs, "problems": list(prob), "res": res, "out": out}


def boot_idx(kind, n):
    """The frozen resampling indices of each stage (same seed and size as the frozen analysis)."""
    import analyze_contagion as AC
    import analyze_stage3 as A3
    import analyze_stage4 as A4
    import analyze_stage5 as A5
    if kind == "contagion":
        return AC.boot_indices(n)
    if kind == "stage3":
        return A3.boot_indices(n)
    if kind == "stage4":
        return A3.boot_indices(n, seed=A4.BOOT_SEED)
    return A3.boot_indices(n, seed=A5.BOOT_SEED)


def frozen_claim(res, kind, cid):
    return res[cid] if kind == "contagion" else res["claims"][cid]


# ---------------- Step 1: one row ----------------
def pct(x, lo, hi):
    return [float(np.percentile(x, lo)), float(np.percentile(x, hi))]


def row_stats(clean, wrong, idx):
    """clean, wrong: 0/1 arrays over the SAME seeds. HARM = mean(clean) - mean(wrong) in pp; paired bootstrap over seeds with the given resampling indices (the frozen ones)."""
    a, b = np.asarray(clean, float), np.asarray(wrong, float)
    assert a.shape == b.shape
    d = a - b
    dv = 100 * d[idx].mean(axis=1)
    return {"n": int(len(a)), "acc_clean": float(a.mean()), "acc_wrong": float(b.mean()), "harm_pp": 100 * float(d.mean()), "ci95": pct(dv, 2.5, 97.5), "ci90": pct(dv, 5, 95),
            "var_pp2": float(np.var(dv, ddof=1)), "se_pp": float(np.std(dv, ddof=1)), "clean_only": int(((a == 1) & (b == 0)).sum()), "wrong_only": int(((a == 0) & (b == 1)).sum()),
            "informative": bool(a.mean() >= FLOOR)}


def margins_pass(ci90):
    return {f"{m:g}": bool(ci90[0] > -m and ci90[1] < m) for m in MARGINS}


def build_rows(loaded):
    rows = []
    for kind, model, cid, group, marker, ca, wa, desc in row_specs():
        L = loaded[(kind, model)]
        recs = L["recs"]
        a = np.array([bool(r["g1"]) for r in recs[ca]], float)
        b = np.array([bool(r["g1"]) for r in recs[wa]], float)
        seeds = [r["seed"] for r in recs[ca]]
        assert seeds == [r["seed"] for r in recs[wa]], "arms must be paired by seed"
        st = row_stats(a, b, boot_idx(kind, len(a)))
        fc = frozen_claim(L["res"], kind, cid)
        row = {"id": f"{kind}:{model}:{cid}", "kind": kind, "stage": STAGE_LABEL[kind], "model": model, "model_label": MODEL_LABEL[model], "test": cid, "group": group, "marker": marker,
               "arms": [ca, wa], "description": desc, **st, "margins_pass": margins_pass(st["ci90"]), "upper95": st["ci95"][1],
               "frozen_diff_pp": float(fc["diff_pp"]), "frozen_ci95_pp": [float(x) for x in fc["ci95_pp"]], "frozen_ci90_pp": [100 * float(x) for x in fc["ci90"]],
               "sources": source_files(kind, model, ca, wa), "seeds_key": f"{kind}:{len(seeds)}:{seeds[0]}:{seeds[-1]}:{sum(seeds)}"}
        row["_d"] = (a - b)                       # per-seed paired difference (not written to json)
        rows.append(row)
    return rows


def source_files(kind, model, ca, wa):
    out = src_dir(kind, model)
    pat = {"contagion": "contagion_greedy_main_{a}.jsonl", "stage3": "stage3_{m}_main_{a}.jsonl", "stage4": "stage4_{m}_main_{a}.jsonl", "stage5": "stage5_{m}_main_{a}.jsonl"}[kind]
    files = [rel(out / pat.format(m=model, a=a)) for a in (ca, wa)]
    js = {"contagion": "results/contagion_results.json", "stage3": f"results/stage3/stage3_results_{model}.json", "stage4": f"results/stage4/stage4_results_{model}.json",
          "stage5": "results/stage5_results.json"}[kind]
    return files + [js]


# ---------------- Step 0: reproduction ----------------
def reproduce(loaded, rows=None):
    """Compare the frozen analysis re-run on the raw outputs with the stored results json, for every claim this script uses. Returns a list of per-claim dicts and a list of mismatches.
    A mismatch is any difference > 0.1 pp in the HARM or in either end of the 95% CI, or any difference in accuracy > 0.1 pt, or a frozen integrity problem."""
    checks, bad = [], []
    stored = {}
    for kind, model, cid, *_ in row_specs():
        key = (kind, model)
        if key not in loaded:                      # a subset of sources may be checked (tests)
            continue
        L = loaded[key]
        if key not in stored:
            p = {"contagion": ROOT / "results" / "contagion_results.json", "stage3": ROOT / "results" / "stage3" / f"stage3_results_{model}.json",
                 "stage4": ROOT / "results" / "stage4" / f"stage4_results_{model}.json", "stage5": ROOT / "results" / "stage5_results.json"}[kind]
            j = json.loads(p.read_text(encoding="utf-8"))
            stored[key] = (p, j["result"])
        p, sj = stored[key]
        new, old = frozen_claim(L["res"], kind, cid), frozen_claim(sj, kind, cid)
        c = {"claim": f"{STAGE_LABEL[kind]} {MODEL_LABEL[model]} {cid}", "file": rel(p), "n": new["n"] if not isinstance(new["n"], list) else new["n"],
             "recomputed_diff_pp": float(new["diff_pp"]), "stored_diff_pp": float(old["diff_pp"]), "recomputed_ci95_pp": [float(x) for x in new["ci95_pp"]],
             "stored_ci95_pp": [float(x) for x in old["ci95_pp"]], "recomputed_acc": [float(new["acc_a"]), float(new["acc_b"])], "stored_acc": [float(old["acc_a"]), float(old["acc_b"])]}
        dmax = max(abs(c["recomputed_diff_pp"] - c["stored_diff_pp"]), *(abs(x - y) for x, y in zip(c["recomputed_ci95_pp"], c["stored_ci95_pp"])),
                   *(100 * abs(x - y) for x, y in zip(c["recomputed_acc"], c["stored_acc"])))
        c["max_abs_difference_pt"] = float(dmax)
        c["match"] = bool(dmax <= TOL and new.get("status") == old.get("status") if "status" in old else dmax <= TOL)
        checks.append(c)
        if not c["match"]:
            bad.append(c)
    for key, L in loaded.items():
        if L["problems"]:
            bad.append({"claim": f"integrity {key}", "problems": L["problems"][:5]})
    if rows is not None:                           # the rows' own numbers (frozen resampling) must equal the frozen claim values exactly
        for r in rows:
            if abs(r["harm_pp"] - r["frozen_diff_pp"]) > 1e-9 or any(abs(x - y) > 1e-9 for x, y in zip(r["ci95"], r["frozen_ci95_pp"])):
                bad.append({"claim": r["id"], "problem": "row HARM / CI differs from the frozen analysis' own value"})
    return checks, bad


# ---------------- Step 2: meta-analysis ----------------
def dl_meta(d, v, z95=1.959964, z90=1.644854):
    """d: effects (pp); v: their variances (pp^2). Returns fixed-effect and DerSimonian-Laird random-effects pooled estimates with 95% and 90% CIs, Q, I^2, tau^2."""
    d, v = np.asarray(d, float), np.asarray(v, float)
    k = len(d)
    w = 1 / v
    fe = float((w * d).sum() / w.sum())
    se_fe = float(1 / math.sqrt(w.sum()))
    Q = float((w * (d - fe) ** 2).sum())
    df = k - 1
    C = float(w.sum() - (w ** 2).sum() / w.sum())
    tau2 = max(0.0, (Q - df) / C) if (df > 0 and C > 0) else 0.0
    ws = 1 / (v + tau2)
    re_ = float((ws * d).sum() / ws.sum())
    se_re = float(1 / math.sqrt(ws.sum()))
    I2 = max(0.0, (Q - df) / Q) if (df > 0 and Q > 0) else 0.0

    def block(m, se):
        return {"pooled_pp": m, "se_pp": se, "ci95": [m - z95 * se, m + z95 * se], "ci90": [m - z90 * se, m + z90 * se], "upper95": m + z95 * se,
                "margins_pass": margins_pass([m - z90 * se, m + z90 * se])}
    return {"k": k, "Q": Q, "df": df, "tau2_pp2": float(tau2), "I2": float(I2), "fixed": block(fe, se_fe), "random": block(re_, se_re), "w_fixed": w.tolist(), "w_random": ws.tolist()}


def pool_rows(rows, which, floor=True):
    """Unrelated-task rows of a pool. floor=False keeps the rows below the 25% clean-accuracy floor too (sensitivity analysis)."""
    ok = lambda r: r["group"] == "cross" and (r["informative"] or not floor)                        # noqa: E731
    if which == "all":
        return [r for r in rows if ok(r)]
    return [r for r in rows if ok(r) and r["marker"] == which]


# ---------------- Step 4: cluster bootstrap ----------------
def cluster_boot(sel, weights, mode, seed, b=B):
    """Bootstrap of the weighted pooled mean with the original (fixed) weights.
      mode 'seed'  : resample seeds; rows that share the same seed list (same sequences) share the same resampled indices in every draw (joint resampling).
      mode 'model' : resample whole models with replacement (a model carries all its rows); row HARMs fixed.
      mode 'both'  : both in each draw (crossed resampling of sequences and models)."""
    rng = np.random.default_rng(seed)
    w = np.asarray(weights, float)
    blocks = {}
    for r in sel:
        blocks.setdefault(r["seeds_key"], r["n"])
    models = sorted({r["model"] for r in sel})
    members = {m: [i for i, r in enumerate(sel) if r["model"] == m] for m in models}
    h0 = np.array([r["harm_pp"] for r in sel])
    out = np.empty(b)
    for t in range(b):
        if mode in ("seed", "both"):
            ib = {k: rng.integers(0, n, n) for k, n in blocks.items()}
            h = np.array([100 * r["_d"][ib[r["seeds_key"]]].mean() for r in sel])
        else:
            h = h0
        if mode in ("model", "both"):
            drawn = rng.integers(0, len(models), len(models))
            ix = [i for j in drawn for i in members[models[j]]]
            out[t] = (w[ix] * h[ix]).sum() / w[ix].sum()
        else:
            out[t] = (w * h).sum() / w.sum()
    return out


def model_t_interval(sel):
    """Cluster-robust interval across models: mean of the model means (each model's rows averaged), t quantile with (models - 1) df. None with fewer than 2 models."""
    models = sorted({r["model"] for r in sel})
    k = len(models)
    if k < 2 or k - 1 not in T_Q:
        return None
    mm = np.array([np.mean([r["harm_pp"] for r in sel if r["model"] == m]) for m in models])
    se = float(mm.std(ddof=1) / math.sqrt(k))
    t95, t90 = T_Q[k - 1]
    m = float(mm.mean())
    return {"models": k, "model_means_pp": {MODEL_LABEL[m_]: float(x) for m_, x in zip(models, mm)}, "mean_pp": m, "se_pp": se, "ci95": [m - t95 * se, m + t95 * se], "ci90": [m - t90 * se, m + t90 * se]}


def cluster_block(sel, meta):
    res = {}
    for wname, wkey in (("fixed", "w_fixed"), ("random", "w_random")):
        res[wname] = {}
        for mode in ("seed", "model", "both"):
            s = cluster_boot(sel, meta[wkey], mode, SEED + 7)
            ci95, ci90 = pct(s, 2.5, 97.5), pct(s, 5, 95)
            a = meta[wname]
            res[wname][mode] = {"ci95": ci95, "ci90": ci90, "width95": ci95[1] - ci95[0], "analytic_width95": a["ci95"][1] - a["ci95"][0],
                                "width_ratio": (ci95[1] - ci95[0]) / (a["ci95"][1] - a["ci95"][0]), "margins_pass": margins_pass(ci90), "upper95": ci95[1]}
    res["model_t"] = model_t_interval(sel)
    return res


# ---------------- Step 5: power (exact McNemar) ----------------
_LF = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, 5001)))])


def _kcrit(D, alpha=0.05):
    """Largest k with exact two-sided McNemar p = min(1, 2 P(Bin(D, .5) <= k)) <= alpha; -1 if none."""
    tot, k = 0, -1
    for i in range(D + 1):
        tot += math.comb(D, i)
        if min(1.0, 2 * tot / 2 ** D) <= alpha:
            k = i
        else:
            break
    return k


def mcnemar_power(n, pd, delta, alpha=0.05):
    """Exact power of the two-sided exact McNemar test for n pairs, discordance rate pd = P(discordant), effect delta = P(clean right, wrong wrong) - P(clean wrong, wrong right)
    (harm, as a proportion). D ~ Bin(n, pd); given D the 'harm-direction' count is Bin(D, q), q = (pd + delta) / (2 pd)."""
    q = (pd + delta) / (2 * pd)
    q = min(max(q, 1e-12), 1 - 1e-12)
    D = np.arange(0, n + 1)
    logp = _LF[n] - _LF[D] - _LF[n - D] + D * math.log(pd) + (n - D) * math.log1p(-pd)
    pD = np.exp(logp)
    tot = 0.0
    for d in D[pD > 1e-13]:
        k = _kcrit(int(d), alpha)
        if k < 0:
            continue
        j = np.arange(0, k + 1)
        base = _LF[d] - _LF[j] - _LF[d - j]
        low = np.exp(base + j * math.log(q) + (d - j) * math.log1p(-q)).sum()
        up = np.exp(base + j * math.log1p(-q) + (d - j) * math.log(q)).sum()
        tot += pD[d] * (low + up)
    return float(tot)


def mde(n, n_disc, power=0.8, alpha=0.05):
    """Smallest harm (pp) the exact McNemar test detects with the given power, at the observed discordance rate n_disc / n. Bisection to 0.01 pp. None if even the maximal effect fails."""
    pd = n_disc / n
    if n_disc == 0:
        return None
    lo, hi = 0.0, pd * (1 - 1e-9)
    if mcnemar_power(n, pd, hi, alpha) < power:
        return None
    for _ in range(40):
        mid = (lo + hi) / 2
        if mcnemar_power(n, pd, mid, alpha) >= power:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-5:
            break
    return 100 * hi


def mde_normal(n, n_disc, z_a=1.959964, z_b=0.841621):
    """Normal approximation cross-check: delta = (z_a sqrt(pd) + z_b sqrt(pd - delta^2)) / sqrt(n), solved by fixed point."""
    pd = n_disc / n
    d = z_a * math.sqrt(pd / n)
    for _ in range(100):
        d = (z_a * math.sqrt(pd) + z_b * math.sqrt(max(pd - d * d, 0.0))) / math.sqrt(n)
    return 100 * d


# ---------------- Step 6: figure ----------------
def make_figure_v1(rows, pooled, out_dir=OUT, stem="relatedness_forest_v1"):
    """The first (stage-code) version of the figure, kept for reproducibility; the shipped v1 files were written by it. Not called by run()."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11, "svg.fonttype": "none"})
    style = {"qwen3_8b": ("#0072B2", "o"), "llama31_8b": ("#E69F00", "s"), "qwen25_7b": ("#000000", "^"), "qwen25_14b_awq": ("#56B4E9", "P")}
    shown = [r for r in rows if r["group"] in ("within", "near", "cross") and r["informative"]]
    hidden = [r for r in rows if r["group"] in ("within", "near", "cross") and not r["informative"]]
    order = {"within": 0, "near": 1, "cross": 2}
    mk = {"marked": 0, "unmarked": 1, None: 0}
    stage_ord = {"Contagion": 0, "Stage 3": 1, "Stage 4": 2, "Stage 5": 3}
    shown.sort(key=lambda r: (order[r["group"]], mk[r["marker"]], stage_ord[r["stage"]], list(MODEL_LABEL).index(r["model"])))
    ys, y, last = [], 0.0, None
    heads = {}
    for r in shown:
        if r["group"] != last:
            y -= 1.3 if last is not None else 0.6
            heads[r["group"]] = y
            y -= 0.9
            last = r["group"]
        ys.append(y)
        y -= 1.0
    py = y - 0.5                                                   # pooled diamond row
    fig, ax = plt.subplots(figsize=(12.5, 10.5))
    ax.axvspan(-5, 5, color="#D9D9D9", alpha=0.7, lw=0, zorder=0)
    ax.axvline(0, color="black", lw=1.2, zorder=1)
    labels = []
    for r, yy in zip(shown, ys):
        c, m = style[r["model"]]
        ax.plot(r["ci95"], [yy, yy], color=c, lw=2.2, zorder=2, solid_capstyle="butt")
        ax.plot([r["harm_pp"]], [yy], marker=m, color=c, ms=9, mec="white", mew=0.8, zorder=3, ls="none")
        mkr = "" if r["marker"] is None else f", {r['marker']}"
        labels.append((yy, f"{r['model_label']}, {r['stage']} {r['test']}{mkr} (n={r['n']})"))
    for g, yy in heads.items():
        ax.text(-0.012, yy, GROUP_TITLE[g], transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=12, fontweight="bold")
    if pooled:
        p = pooled["random"]
        ax.plot(p["ci95"], [py, py], color="black", lw=2.2, zorder=2)
        ax.plot([p["pooled_pp"]], [py], marker="D", color="black", ms=13, mec="white", mew=0.8, zorder=3, ls="none")
        labels.append((py, f"Pooled, random effects ({pooled['k']} rows)"))
    ax.set_yticks([yy for yy, _ in labels])
    ax.set_yticklabels([t for _, t in labels])
    ax.set_ylim(py - 1.0, 0.2)
    lo = min([r["ci95"][0] for r in shown] + [-8]) - 1
    hi = max([r["ci95"][1] for r in shown] + [8]) + 1
    ax.set_xlim(lo, hi)
    ax.set_xlabel("HARM = clean-history accuracy minus wrong-history accuracy, percentage points" + chr(10) + "(positive = the wrong history hurt)")
    ax.set_title("Harm by task relatedness [E exploratory]", loc="left", pad=12)
    ax.grid(axis="x", color="#BBBBBB", lw=0.6, alpha=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    handles = [plt.Line2D([], [], marker=style[m][1], color=style[m][0], ls="-", lw=2, ms=9, label=MODEL_LABEL[m]) for m in style if any(r["model"] == m for r in shown)]
    handles += [plt.Line2D([], [], marker="D", color="black", ls="-", lw=2, ms=10, label="pooled (unrelated-task rows)"), plt.Rectangle((0, 0), 1, 1, color="#D9D9D9", label="±5 pp band")]
    ax.legend(handles=handles, loc="lower right", frameon=False)
    foot = "Horizontal lines: paired bootstrap 95% CI over seeds. "
    if hidden:
        foot += "Not drawn (clean accuracy below 25%, uninformative): " + "; ".join(f"{r['model_label']} {r['stage']} {r['test']} ({100 * r['acc_clean']:.1f}%)" for r in hidden) + "."
    import textwrap
    fig.text(0.01, 0.005, "\n".join(textwrap.wrap(foot, 135)), ha="left", va="bottom", fontsize=11)
    fig.subplots_adjust(left=0.40, right=0.98, top=0.93, bottom=0.15)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    fig.savefig(out_dir / f"{stem}.svg")
    plt.close(fig)
    return [f"{r['model_label']} {r['stage']} {r['test']}" for r in hidden]


# ---------------- Step 6 (revised): two-column figure ----------------
TASK_LABEL = {"S0": "running sum", "T0": "grid walk", "U0": "grid walk", "H2": "running sum", "H1": "running sum", "S3": "running sum", "T2": "grid walk",
              "T3": "grid walk, no marker", "U1": "grid walk, no marker", "S5": "running sum", "S6": "running sum"}
MODEL_STYLE = {"qwen3_8b": ("#0072B2", "o"), "llama31_8b": ("#E69F00", "s"), "qwen25_7b": ("#000000", "^"), "qwen25_14b_awq": ("#56B4E9", "H")}
FIG_W, FIG_H = 6.3, 4.2


def row_label(r):
    """Model plus task (no stage code, no n); '(below floor)' when the clean accuracy is under 25%."""
    return f"{r['model_label']} · {TASK_LABEL[r['test']]}" + ("" if r["informative"] else " (below floor)")


def main_layout(rows):
    """Groups top to bottom with their rows. Every row is kept, including those below the floor."""
    mods = list(MODEL_LABEL)
    pick = lambda tests: sorted([r for r in rows if r["test"] in tests], key=lambda r: (tests.index(r["test"]), mods.index(r["model"])))      # noqa: E731
    return [("Same task", pick(["S0", "T0", "U0"])),                                      # task (running sum, then grid walk), then the common model order
            ("Different task, shared words", pick(["H2"])),
            ("Different task, unrelated", pick(["H1", "S3", "T2", "T3", "U1"]))]


def appendix_layout(rows):
    mods = list(MODEL_LABEL)
    pick = lambda t: sorted([r for r in rows if r["test"] == t], key=lambda r: mods.index(r["model"]))                                       # noqa: E731
    return [("Target word in the history", pick("S5")), ("Target word absent, information only", pick("S6"))]


def _draw(groups, xlim, pooled=None, legend=True, legend_loc="upper right", legend_below=False, xlabel="HARM (clean − wrong-history accuracy, pp)"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "svg.fonttype": "none", "axes.linewidth": 0.6})
    y, items, heads, last_group = 0.0, [], [], None
    for title, rs in groups:
        y -= 0.35 if last_group is not None else 0.0
        heads.append((y, title))
        y -= 1.0
        for r in rs:
            items.append((r, y))
            y -= 1.0
        last_group = title
    py = None
    if pooled:
        y -= 0.45
        py = y
        y -= 0.9
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.axvspan(-5, 5, color="#D9D9D9", alpha=0.7, lw=0, zorder=0)
    ax.axvline(0, color="black", lw=0.8, zorder=1)
    ticks = []
    for r, yy in items:
        c, m = MODEL_STYLE[r["model"]]
        ax.plot(r["ci95"], [yy, yy], color=c, lw=1.4, zorder=2, solid_capstyle="butt")
        hollow = not r["informative"]
        ax.plot([r["harm_pp"]], [yy], marker=m, ms=5.5 if m != "H" else 6.5, mfc="white" if hollow else c, mec=c, mew=1.4 if hollow else 0.8, zorder=3, ls="none")
        ticks.append((yy, row_label(r)))
    for yy, t in heads:
        ax.text(-0.015, yy, t, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8, fontweight="bold")
    if pooled:
        a = pooled["meta"]["random"]
        t = pooled["cluster"]["model_t"]
        ax.plot(t["ci95"], [py + 0.3, py + 0.3], color="black", lw=0.8, ls=(0, (4, 2)), zorder=2)
        ax.plot(a["ci95"], [py, py], color="black", lw=1.3, zorder=2, solid_capstyle="butt", marker="|", ms=6, mew=1.3)
        ax.plot([a["pooled_pp"]], [py], marker="D", ms=4.5, color="black", mec="white", mew=0.4, zorder=3, ls="none")
        ticks.append((py, f"Pooled, {pooled['meta']['k']} comparisons"))
    ax.set_yticks([t[0] for t in ticks])
    ax.set_yticklabels([t[1] for t in ticks])
    ax.tick_params(axis="y", length=2, pad=2)
    ax.tick_params(axis="x", length=2.5, pad=2)
    ax.set_ylim(y + 0.2, 0.55)
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel, labelpad=2)
    ax.grid(axis="x", color="#BBBBBB", lw=0.4, alpha=0.6, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    leg = None
    if legend:
        used = {r["model"] for _, rs in groups for r in rs}
        H = [plt.Line2D([], [], marker=MODEL_STYLE[m][1], color=MODEL_STYLE[m][0], ls="-", lw=1.4, ms=5.5 if MODEL_STYLE[m][1] != "H" else 6.5, label=MODEL_LABEL[m]) for m in MODEL_STYLE if m in used]
        H.append(plt.Line2D([], [], marker="o", mfc="white", mec="#555555", mew=1.4, color="#555555", ls="none", ms=5.5, label="open = below floor"))
        if legend_below:                                   # one horizontal row under the x axis label, outside the plot area
            leg = fig.legend(handles=H, loc="lower center", ncol=len(H), frameon=False, handlelength=1.3, columnspacing=0.9, handletextpad=0.4, borderpad=0.1, bbox_to_anchor=(0.5, 0.0))
        else:
            leg = ax.legend(handles=H, loc=legend_loc, ncol=1, frameon=True, framealpha=1.0, edgecolor="none", borderpad=0.3, labelspacing=0.25, handlelength=1.8, borderaxespad=0.2)
    fig.subplots_adjust(left=0.40, right=0.985, top=0.99, bottom=(0.82 if legend_below else 0.5) / FIG_H)
    return fig, ax, leg, items


def _legend_clear(fig, ax, leg, items):
    """True when no drawn CI line that sits in the legend's vertical span reaches the legend's left edge."""
    if leg is None:
        return True
    fig.canvas.draw()
    bb = leg.get_window_extent().transformed(ax.transData.inverted())
    return all(not (bb.y0 - 0.3 <= yy <= bb.y1 + 0.3 and r["ci95"][1] >= bb.x0 - 0.3) for r, yy in items)


def make_figure_main(rows, sens_pool, out_dir=OUT, stem="relatedness_forest", height=None):
    """Two-column main figure, legend in one row below the x axis (outside the plot). x axis from -6 to max(25, largest upper CI drawn + 2)."""
    global FIG_H
    groups = main_layout(rows)
    drawn = [r for _, rs in groups for r in rs]
    top = max(max(r["ci95"][1] for r in drawn), sens_pool["meta"]["random"]["ci95"][1], sens_pool["cluster"]["model_t"]["ci95"][1])
    xmax = max(25.0, top + 2)
    import matplotlib.pyplot as plt
    keep = FIG_H
    FIG_H = height or FIG_H
    try:
        fig, ax, leg, items = _draw(groups, (-6, xmax), pooled=sens_pool, legend_below=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / f"{stem}.png", dpi=300)
        fig.savefig(out_dir / f"{stem}.svg")
        size = list(fig.get_size_inches())
        plt.close(fig)
    finally:
        FIG_H = keep
    return {"size_in": size, "xlim": [-6.0, float(xmax)], "largest_upper_ci": float(top), "rows_drawn": len(drawn), "hollow": [row_label(r) for r in drawn if not r["informative"]]}


def make_figure_appendix(rows, out_dir=OUT, stem="cache_loss_forest"):
    groups = appendix_layout(rows)
    drawn = [r for _, rs in groups for r in rs]
    lo = min(r["ci95"][0] for r in drawn) - 2
    hi = max(r["ci95"][1] for r in drawn) + 2
    import matplotlib.pyplot as plt
    global FIG_H
    keep, FIG_H = FIG_H, 2.6
    try:
        xmax = hi
        while True:
            fig, ax, leg, items = _draw(groups, (lo, xmax), pooled=None, legend_loc="lower right")
            if _legend_clear(fig, ax, leg, items) or xmax > hi + 30:
                break
            plt.close(fig)
            xmax += 0.5
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / f"{stem}.png", dpi=300)
        fig.savefig(out_dir / f"{stem}.svg")
        plt.close(fig)
    finally:
        FIG_H = keep
    return {"xlim": [float(lo), float(xmax)], "rows_drawn": len(drawn), "hollow": [row_label(r) for r in drawn if not r["informative"]]}


def caption_text(rows, sens, info):
    """Draft caption for relatedness_forest.png (written to relatedness_forest_caption.md)."""
    n = sorted({r["n"] for _, rs in main_layout(rows) for r in rs})
    m, t = sens["meta"]["random"], sens["cluster"]["model_t"]
    return (f"**Figure N [E exploratory, post hoc].** Harm from a wrong history, by how related the history is to the target task. HARM is the accuracy with a clean history minus the accuracy with a wrong "
            f"history, in percentage points; a positive value means the wrong history hurt, zero means no effect. Each marker is one model on one task (colour and shape identify the model). Horizontal bars are paired bootstrap 95% "
            f"confidence intervals over seeds (10,000 resamples; the two arms of a comparison share the same seeds). Each row uses 400 (same task), 800 (contagion, shared words and one unrelated-task comparison) or 600 "
            f"(all other unrelated-task comparisons) seeds per arm. Open markers are comparisons whose clean-history accuracy is below 25% (marked \"below floor\"); they are drawn but carry little information. "
            f"\"No marker\" means the earlier word-reversal history was followed directly by the target task without a \"New task:\" header; the other unrelated-task rows include that header. "
            f"The grey band is ±5 pp. The diamond pools all {sens['meta']['k']} unrelated-task comparisons (including those below the floor) by DerSimonian-Laird random effects, "
            f"weighting each by the inverse of its bootstrap variance: {m['pooled_pp']:+.2f} pp, 95% CI [{m['ci95'][0]:+.2f}, {m['ci95'][1]:+.2f}] (solid line). The thinner dashed line is the most cautious interval, a t interval "
            f"across the {t['models']} model means: [{t['ci95'][0]:+.2f}, {t['ci95'][1]:+.2f}]. The comparisons come from four models and share some sequences, so the solid interval, which treats them as independent, is probably too narrow; the dashed interval allows for the model-level dependence. "
            f"This figure is exploratory and was not preregistered.\n")


# ---------------- Step 7: thinking-mode check ----------------
def find_line(path, pattern, nth=1):
    p = ROOT / path
    k = 0
    for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if re.search(pattern, line):
            k += 1
            if k == nth:
                return i, line.strip()
    return None, None


def raw_counts(out):
    """Substring counts of <think> / </think> over every raw output (main + pilot jsonl) of a run, and the sum of the recorded think_tag flags."""
    n_rec = n_open = n_close = flags = 0
    files = sorted(Path(out).glob("*.jsonl")) + sorted((Path(out) / "headroom_pilot").glob("*.jsonl"))
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            n_rec += 1
            t = str(r.get("raw", ""))
            n_open += t.count("<think>")
            n_close += t.count("</think>")
            flags += bool(r.get("think_tag"))
    return {"files": len(files), "records": n_rec, "think_open": n_open, "think_close": n_close, "think_tag_flags": flags}


def manifest_gates(out):
    ms = sorted(Path(out).glob("run_manifest_*_main.json"))
    m = json.loads(ms[0].read_text(encoding="utf-8"))
    g = m.get("gates", {})
    stub = [v.get("qwen3_nonthinking_stub_only") for v in g.values() if "qwen3_nonthinking_stub_only" in v]
    nothink = [v.get("no_think_tag_in_prompt") for v in g.values() if "no_think_tag_in_prompt" in v]
    ln, txt = find_line(rel(ms[0]), r"qwen3_nonthinking_stub_only|no_think_tag_in_prompt")
    return {"manifest": rel(ms[0]), "gates": len(g), "stub_gates": len(stub), "stub_all_true": bool(stub) and all(stub), "no_think_gates": len(nothink),
            "no_think_all_true": bool(nothink) and all(nothink), "first_line": ln, "first_text": txt}


def thinking_check(out_dir=OUT):
    L = ["# Thinking-mode check [E] exploratory, post hoc", "",
         "Question: was thinking enabled or disabled in each Qwen3-8B run (contagion, Stage 3, Stage 4) and in the Qwen2.5-14B run (Stage 5)? Evidence is read from code (file:line), "
         "from each run's own manifest (render gates recorded at run time) and from the raw outputs (substring counts of `<think>` / `</think>` in every raw output, main and pilot).", "",
         "How Qwen3 switches thinking off: `enable_thinking=False` makes the chat template end the generation prompt with an empty `<think>\\n\\n</think>\\n\\n` stub (`G.NOTHINK_STUB`); "
         "the render gate `qwen3_nonthinking_stub_only` checks that the rendered prompt ends with exactly that stub and has exactly one `<think>` and one `</think>`. "
         "The model's outputs are then counted separately and must contain none.", ""]
    res = {}
    gl = lambda path, pat, nth=1: find_line(path, pat, nth)               # noqa: E731
    stub_def = gl("ec/gpu.py", r"^NOTHINK_STUB")
    qset = gl("ec/gpu.py", r"^QWEN3_NOTHINK")
    gpu_kw = gl("ec/gpu.py", r"self\.kw = \(\{\"date_string\"")
    runs = [
        ("Contagion, Qwen3-8B (greedy), registry key `qw3_8b`", "contagion", "qwen3_8b",
         [("ec/contagion.py", r"assert rd\.kw == \{\"enable_thinking\": False\}", "run-time assertion in the contagion run: the renderer's template arguments are exactly `{\"enable_thinking\": False}`"),
          ("ec/contagion.py", r"rd = G\.Renderer\(tok, MODEL\)", "the renderer used for every prompt"),
          ("ec/gpu.py", r"self\.kw = \(\{\"date_string\"", "renderer rule: key in `QWEN3_NOTHINK` -> `{\"enable_thinking\": False}`"),
          ("ec/gpu.py", r"^QWEN3_NOTHINK", "`qw3_8b` is in `QWEN3_NOTHINK`"),
          ("ec/contagion.py", r"qwen3_nonthinking_stub_only", "the render gate recorded in the manifest")]),
        ("Stage 3, Qwen3-8B", "stage3", "qwen3_8b",
         [("ec/stage3.py", r"self\.kw = \{\"enable_thinking\": False\} if family == \"qwen3\"", "renderer rule: family `qwen3` -> `{\"enable_thinking\": False}`"),
          ("ec/stage3.py", r"rd = Renderer\(tok, family\)", "the renderer used for every prompt"),
          ("ec/stage3.py", r"g\[\"qwen3_nonthinking_stub_only\"\]", "the render gate recorded in the manifest")]),
        ("Stage 4, Qwen3-8B", "stage4", "qwen3_8b",
         [("ec/stage4.py", r"^class Renderer\(T3\.Renderer\)", "inherits Stage 3's renderer; only `granite` overrides `kw`, so `qwen3` keeps `{\"enable_thinking\": False}`"),
          ("ec/stage4.py", r"rd = Renderer\(tok, family\)", "the renderer used for every prompt"),
          ("ec/stage4.py", r"g = T3\.gate\(rd, msgs, system\)", "Stage 4's gate calls Stage 3's gate (the stub check)")]),
        ("Stage 5, Qwen2.5-14B-Instruct-AWQ", "stage5", "qwen25_14b_awq",
         [("ec/stage5.py", r"^Renderer, gate = T4\.Renderer, T4\.gate", "Stage 5 reuses Stage 4's renderer and gate"),
          ("ec/stage5.py", r"rd = Renderer\(tok, family\)", "the renderer used for every prompt"),
          ("ec/stage3.py", r"self\.kw = \{\"enable_thinking\": False\} if family == \"qwen3\"", "family `qwen25` is not `qwen3` or `llama`, so `kw` stays `{}`: NO thinking flag is passed to the template"),
          ("ec/stage3.py", r"g\[\"no_think_tag_in_prompt\"\]", "the render gate recorded in the manifest for non-Qwen3 families: no `<think>` in the prompt")]),
    ]
    for title, kind, model, refs in runs:
        out = src_dir(kind, model)
        rc, mg = raw_counts(out), manifest_gates(out)
        res[f"{kind}:{model}"] = {"raw": rc, "manifest": mg, "code": []}
        if kind == "stage5":
            status = "no thinking argument is passed to the template, no `<think>` in any rendered prompt or output (that Qwen2.5 has no thinking mode is not shown from the repo, see the last section)"
        else:
            status = "thinking DISABLED (`enable_thinking=False`)"
        L += [f"## {title}", "", f"**Result: {status}.**", "", "| evidence | file:line | text / count |", "|---|---|---|"]
        for path, pat, why in refs:
            ln, txt = gl(path, pat)
            res[f"{kind}:{model}"]["code"].append({"file": path, "line": ln, "text": txt})
            L.append(f"| {why} | `{path}:{ln}` | `{(txt or 'NOT FOUND').replace('|', '/')}` |" if ln else f"| {why} | not found | pattern `{pat}` |")
        if stub_def[0] and kind != "stage5":
            L.append(f"| the stub constant | `ec/gpu.py:{stub_def[0]}` | `{stub_def[1]}` |")
        L.append(f"| run-time render gate | `{mg['manifest']}:{mg['first_line']}` | {mg['gates']} gates recorded; " +
                 (f"`qwen3_nonthinking_stub_only` true in {mg['stub_gates']} of {mg['stub_gates']}" if mg["stub_gates"] else f"`no_think_tag_in_prompt` true in all {mg['no_think_gates']} of {mg['no_think_gates']}" if mg["no_think_all_true"] else "gate values not all true") + " |")
        L.append(f"| raw outputs | `{rel(out)}/*.jsonl`, `headroom_pilot/*.jsonl` | {rc['records']:,} records in {rc['files']} files: `<think>` {rc['think_open']}, `</think>` {rc['think_close']}, think_tag flags {rc['think_tag_flags']} |")
        L.append("")
    # system prompt / templates: no think instruction
    prompt_hits, parser_hits = [], []
    for p in sorted((ROOT / "data").glob("*template*.txt")) + [ROOT / "ec" / "task.py"]:
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"/no_think|/think|enable_thinking|<think>", line):
                (parser_hits if p.name == "task.py" else prompt_hits).append(f"`{rel(p)}:{i}`")
    L += ["## System prompts and templates", "",
          "A search of `data/*template*.txt` (every task text and the grid template) and `ec/task.py` (the start template and the output parser) for `/no_think`, `/think`, `enable_thinking` and `<think>`: "
          + ("hits in prompt templates: " + ", ".join(prompt_hits) if prompt_hits else "no hit in any prompt template, so no prompt text switches thinking on or off by instruction") + ". "
          + ("Hits in `ec/task.py` (" + ", ".join(parser_hits) + ") are the output parser, `parse(text, enable_thinking=...)`, which strips a think block from the model's OUTPUT; they are not part of any prompt." if parser_hits else "")
          + " The only mechanism that sets thinking is the chat-template argument shown above.", "",
          "## What is NOT shown from the repo", "",
          "* That the Qwen2.5 chat template has no thinking branch (Qwen2.5-7B, Qwen2.5-14B) is a property of the model's `tokenizer_config.json` (`chat_template`) on the Hub at the pinned revisions "
          "(Qwen2.5-14B-Instruct-AWQ `539535859b135b0244c91f3e59816150c8056698`), which is not stored in the repo. What would show it: print the template from the tokenizer at that revision "
          "(no model weights needed). The repo shows that no thinking argument is passed, that the rendered prompts contain no `<think>` (manifest gate) and that the outputs contain none.",
          "* The Qwen3 prompts themselves are not stored in the raw outputs (only the model outputs and builder fields). The stub is shown by the manifest gates recorded at run time, "
          "not by a saved prompt string."]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "thinking_check.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    return res


# ---------------- report ----------------
def f1(x, d=1):
    return "n/a" if x is None else f"{x:.{d}f}"


def fci(c, d=1):
    return "n/a" if c is None else f"[{c[0]:+.{d}f}, {c[1]:+.{d}f}]"


def yn(b):
    return "yes" if b else "no"


def run(skip_figure=False):
    from ec import sinha as S
    mod = S.paper_module(S.fetch_paper(str(PAPER_DIR)))
    keys = sorted({(k, m) for k, m, *_ in row_specs()})
    loaded = {}
    for k, m in keys:
        loaded[(k, m)] = load_source(k, m, mod)
        print("loaded", k, m, "integrity problems:", len(loaded[(k, m)]["problems"]), flush=True)
    rows = build_rows(loaded)
    checks, bad = reproduce(loaded, rows)
    res = {"tag": TAG, "bootstrap": {"resamples": B, "seed": SEED, "note": "row CIs reuse the frozen resampling (same seeds, same indices) so they equal the frozen CIs"},
           "reproduction": {"checks": checks, "mismatches": bad, "ok": not bad}}
    if bad:
        res["stopped"] = "Step 0 did not reproduce; nothing else was computed"
        return res, rows, loaded
    # Step 2/3/4
    pools = {}
    for name in ("all", "marked", "unmarked"):
        sel = pool_rows(rows, name)
        meta = dl_meta([r["harm_pp"] for r in sel], [r["var_pp2"] for r in sel])
        cl = cluster_block(sel, meta)
        pools[name] = {"rows": [r["id"] for r in sel], "models": sorted({r["model"] for r in sel}), "meta": {k: v for k, v in meta.items()}, "cluster": cl}
    # per-row cluster check (the frozen unit is the seed; recompute with a different generator)
    for r in rows:
        if r["group"] != "cross":
            continue
        rng = np.random.default_rng(SEED + 1)
        ix = rng.integers(0, r["n"], size=(B, r["n"]))
        dv = 100 * r["_d"][ix].mean(axis=1)
        c95 = pct(dv, 2.5, 97.5)
        r["seed_level_recheck"] = {"ci95": c95, "width95": c95[1] - c95[0], "frozen_width95": r["ci95"][1] - r["ci95"][0], "ratio": (c95[1] - c95[0]) / (r["ci95"][1] - r["ci95"][0])}
    # Step 5
    for r in rows:
        if r["group"] != "cross":
            continue
        nd = r["clean_only"] + r["wrong_only"]
        r["power"] = {"n_discordant": nd, "discordance_rate": nd / r["n"], "mde_exact_pp": mde(r["n"], nd), "mde_normal_pp": mde_normal(r["n"], nd) if nd else None,
                      "method": "exact two-sided McNemar test, alpha 0.05, 80% power, exact power at the observed discordance rate (no simulation)"}
    res["pools"] = pools
    nf = {}
    for name in ("all", "marked", "unmarked"):
        sel = pool_rows(rows, name, floor=False)
        meta = dl_meta([r["harm_pp"] for r in sel], [r["var_pp2"] for r in sel])
        nf[name] = {"rows": [r["id"] for r in sel], "models": sorted({r["model"] for r in sel}), "meta": meta, "cluster": cluster_block(sel, meta)}
    res["sensitivity_no_floor"] = {"note": "ALL unrelated-task rows (the 25% clean-accuracy floor is not applied); the floor was not part of the Stage 3 or contagion preregistrations", "pools": nf}
    res["rows"] = [{k: v for k, v in r.items() if k != "_d"} for r in rows]
    res["floor_note"] = ("The 25% floor is a Stage 4 / Stage 5 rule. It is applied here to every row, including Stage 3 and contagion rows, which were not tested under it in their frozen analyses.")
    res["thinking"] = thinking_check()
    res["below_floor_rows"] = [f"{r['model_label']} {r['stage']} {r['test']}" for r in rows if r["group"] in ("within", "near", "cross") and not r["informative"]]
    if not skip_figure:
        sens_all = res["sensitivity_no_floor"]["pools"]["all"]
        res["figure"] = make_figure_main(rows, sens_all)
        res["figure_appendix"] = make_figure_appendix([r for r in rows if r["test"] in ("S5", "S6")])
        cap = "# Draft caption for relatedness_forest.png [E]" + chr(10) + chr(10) + caption_text(rows, sens_all, res["figure"])
        (OUT / "relatedness_forest_caption.md").write_text(cap, encoding="utf-8", newline=chr(10))
    return res, rows, loaded


def report(res, rows):
    if "stopped" in res:
        L = [f"# Pooled cross-task estimate, {TAG}", "", f"STOPPED at Step 0: {res['stopped']}.", "", "Mismatches:", ""]
        for b in res["reproduction"]["mismatches"]:
            L.append(f"* {json.dumps(b, default=float)}")
        return "\n".join(L) + "\n"
    P = res["pools"]
    rd = {r["id"]: r for r in res["rows"]}
    cross = [r for r in res["rows"] if r["group"] == "cross"]
    inf = [r for r in cross if r["informative"]]
    allm, mk, um = P["all"]["meta"], P["marked"]["meta"], P["unmarked"]["meta"]
    # five-line summary (numbers filled in; wording only states what the numbers show)
    passed = lambda b: ", ".join(m for m, v in b["margins_pass"].items() if v) or "none"                      # noqa: E731
    cl_both = P["all"]["cluster"]["random"]["both"]
    L = [f"# Pooled cross-task estimate: {TAG}", "",
         "**Summary (plain English; HARM = clean minus wrong history, pp; positive = the wrong history hurt).**", "",
         f"1. Step 0 reproduced: all {len(res['reproduction']['checks'])} frozen claims used here match the stored results to 0.1 pt, and every history and grade was re-derived from the raw outputs.",
         f"2. {len(inf)} of {len(cross)} unrelated-task rows are informative (clean accuracy at least 25%). Pooled HARM (random effects) = {allm['random']['pooled_pp']:+.2f} pp, "
         f"95% CI {fci(allm['random']['ci95'], 2)}; marked rows {mk['random']['pooled_pp']:+.2f} {fci(mk['random']['ci95'], 2)}; unmarked rows {um['random']['pooled_pp']:+.2f} {fci(um['random']['ci95'], 2)}.",
         f"3. Largest harm the pooled data cannot rule out (upper end of the 95% CI): all {allm['random']['upper95']:+.2f} pp, marked {mk['random']['upper95']:+.2f}, unmarked {um['random']['upper95']:+.2f}. "
         f"Equivalence margins passed by the pooled 90% CI (random effects): all: {passed(allm['random'])}; marked: {passed(mk['random'])}; unmarked: {passed(um['random'])} (pp).",
         f"4. The analytic interval treats rows as independent, but they come from only {len(P['all']['models'])} models and some rows reuse the same sequences. Against the fixed-effect analytic width, resampling sequences "
         f"widens the all-rows interval {P['all']['cluster']['fixed']['seed']['width_ratio']:.2f}x, models {P['all']['cluster']['fixed']['model']['width_ratio']:.2f}x, both {P['all']['cluster']['fixed']['both']['width_ratio']:.2f}x, "
         f"and a t interval across the model means {(P['all']['cluster']['model_t']['ci95'][1] - P['all']['cluster']['model_t']['ci95'][0]) / (allm['random']['ci95'][1] - allm['random']['ci95'][0]):.2f}x the random-effects width "
         f"(crossed resampling, random-effects weights: 95% CI {fci(cl_both['ci95'], 2)}); see section 4.",
         "5. This is exploratory and post hoc: it pools nulls from different tasks, models and stages with small variation in design, uses a 25% floor that Stage 3 and contagion were not frozen under, "
         "and four models cannot support a precise between-model variance estimate.", "",
         f"Bootstrap: {B:,} resamples. Row CIs reuse each stage's frozen resampling (same seeds and indices as the frozen analysis), so they equal the frozen CIs. All other resampling uses seed {SEED}.", ""]
    # section 0
    L += ["## 0. Reproduction of the frozen headline numbers", "",
          "The frozen loaders, the frozen `verify_and_regrade` (rebuilds every history and re-parses every raw output) and the frozen `analyze_records` were re-run on the raw outputs and compared with the stored results json.", "",
          "| claim | n | recomputed HARM | stored HARM | recomputed 95% CI | stored 95% CI | max difference (pt) | match |", "|---|---|---|---|---|---|---|---|"]
    for c in res["reproduction"]["checks"]:
        L.append(f"| {c['claim']} | {c['n']} | {c['recomputed_diff_pp']:+.2f} | {c['stored_diff_pp']:+.2f} | {fci(c['recomputed_ci95_pp'], 2)} | {fci(c['stored_ci95_pp'], 2)} | {c['max_abs_difference_pt']:.3f} | {yn(c['match'])} |")
    L.append("")
    # section 1
    L += ["## 1. Unit table", "",
          "One row per (model, test). HARM and CIs: paired bootstrap over seeds (95% and 90% percentile intervals). 'informative' = clean accuracy at least 25%. SE is the bootstrap SD (the variance used for pooling = SE²). "
          "Marker: whether the first target-task turn after the unrelated history carries a 'New task:' header (contagion and Stage 3 'switch' template, Stage 4 FM) or not (Stage 4 FU, Stage 5 FU).", "",
          "| group | stage | model | test | marker | n | clean % | wrong % | HARM (pp) | 95% CI | 90% CI | SE | clean-only / wrong-only correct | informative |", "|" + "---|" * 14]
    for g in ("within", "near", "cross", "other"):
        for r in res["rows"]:
            if r["group"] != g:
                continue
            L.append(f"| {GROUP_TITLE[g]} | {r['stage']} | {r['model_label']} | {r['test']} {r['arms'][0]}-{r['arms'][1]} | {r['marker'] or '-'} | {r['n']} | {100 * r['acc_clean']:.1f} | {100 * r['acc_wrong']:.1f} | "
                     f"{r['harm_pp']:+.2f} | {fci(r['ci95'], 2)} | {fci(r['ci90'], 2)} | {r['se_pp']:.2f} | {r['clean_only']} / {r['wrong_only']} | {yn(r['informative'])} |")
    L += ["", "Sources (raw outputs read, plus the frozen result file each row is checked against):", ""]
    for r in res["rows"]:
        L.append(f"* {r['stage']} {r['model_label']} {r['test']} ({r['arms'][0]} vs {r['arms'][1]}): " + ", ".join(f"`{s}`" for s in r["sources"]))
    L += ["", f"{res['floor_note']} Rows below the floor are listed in the table but are not pooled and not drawn. 'Other' rows (Stage 3 Nout) are information only: they use the "
          "word-reversal-free value-lookup design with the target word absent from the source words, which does not fit the three relatedness groups.", ""]
    # section 2
    L += ["## 2. Pooled cross-task estimate (informative unrelated-task rows only)", "",
          "Weights = 1 / variance of each row's HARM, where the variance is the variance of the row's bootstrap draws (10,000 paired resamples over seeds, the frozen resampling), in pp². "
          "DerSimonian-Laird: tau² = max(0, (Q - df) / C); I² = max(0, (Q - df) / Q). CIs are normal (z = 1.96 for 95%, 1.645 for 90%); no Hartung-Knapp adjustment.", "",
          "| pool | model | rows | pooled HARM (pp) | SE | 95% CI | 90% CI | Q (df) | I² | tau² (pp²) |", "|" + "---|" * 10]
    for name, label in (("all", "all unrelated-task rows"), ("marked", "marked rows only"), ("unmarked", "unmarked rows only")):
        m = P[name]["meta"]
        for key, lab in (("random", "random effects (DL)"), ("fixed", "fixed effect")):
            a = m[key]
            L.append(f"| {label} | {lab} | {m['k']} | {a['pooled_pp']:+.2f} | {a['se_pp']:.2f} | {fci(a['ci95'], 2)} | {fci(a['ci90'], 2)} | {m['Q']:.2f} ({m['df']}) | {100 * m['I2']:.0f}% | {m['tau2_pp2']:.3f} |")
    L += ["", "Rows in each pool: "] + [f"* {name}: " + ", ".join(f"{rd[i]['stage']} {rd[i]['model_label']} {rd[i]['test']}" for i in P[name]["rows"]) for name in ("all", "marked", "unmarked")]
    L += ["", "**Independence.** The pooled intervals above assume independent rows. They are not:",
          f"* Only {len(P['all']['models'])} distinct models contribute ({', '.join(MODEL_LABEL[m] for m in P['all']['models'])}); Qwen3-8B appears in contagion and Stage 4 (same revision), Qwen2.5-7B in Stage 3 and Stage 4. "
          "The two Qwen2.5 models are one family and Qwen3 is from the same developer, so even the four models are not independent draws.",
          "* In Stage 4 the marked (FM) and unmarked (FU) rows of a model use the same 600 seeds, the same word-reversal histories and the same grid moves, and differ only in the 'New task:' text; "
          "the all-rows pool therefore counts those sequences twice per model.",
          "* Within a stage all models were run on the same seeds (the same sequences). Contagion, Stage 3, Stage 4 and Stage 5 use disjoint seed blocks (checked by the frozen seed-overlap code).",
          "* Effect of the dependence: the analytic interval is too narrow whenever rows are positively correlated. Section 4 quantifies this; it does not remove it.", ""]
    # section 3
    L += ["## 3. How small an effect can we rule out", "",
          "'Largest harm not ruled out' = upper end of the 95% CI of HARM. TOST margin m passes if the 90% CI lies inside ±m pp (pass = ✓). All four margins are reported as they come out.", "",
          "| estimate | HARM (pp) | 95% CI | upper end of 95% CI | 90% CI | ±2 | ±3 | ±4 | ±5 |", "|" + "---|" * 9]
    tick = lambda d, k: "✓" if d["margins_pass"][k] else "✗"                                                   # noqa: E731
    for r in cross:
        flag = "" if r["informative"] else " (uninformative, floor)"
        L.append(f"| {r['stage']} {r['model_label']} {r['test']} ({r['marker']}){flag} | {r['harm_pp']:+.2f} | {fci(r['ci95'], 2)} | {r['upper95']:+.2f} | {fci(r['ci90'], 2)} | "
                 + " | ".join(tick(r, k) for k in ("2", "3", "4", "5")) + " |")
    for name, label in (("all", "POOLED all rows"), ("marked", "POOLED marked rows"), ("unmarked", "POOLED unmarked rows")):
        for key, lab in (("random", "RE"), ("fixed", "FE")):
            a = P[name]["meta"][key]
            L.append(f"| {label} ({lab}) | {a['pooled_pp']:+.2f} | {fci(a['ci95'], 2)} | {a['upper95']:+.2f} | {fci(a['ci90'], 2)} | " + " | ".join(tick(a, k) for k in ("2", "3", "4", "5")) + " |")
    L.append("")
    # section 4
    fr = [r for r in cross if r["informative"]]
    L += ["## 4. Sensitivity on the interval method", "",
          "**What the frozen analysis resampled:** seeds. Each seed is one independently generated conversation (one history, one graded answer per arm); the two arms of a row share the seed, and the same resampled "
          "seed indices are applied to both arms (paired bootstrap). I checked that there is no higher level inside a row: seeds are unique within every arm, and each seed contributes exactly one observation per arm. "
          "So for a single row the cluster bootstrap at the highest nesting level IS the frozen bootstrap; the recheck below uses a different random generator and differs only by Monte-Carlo noise.", "",
          "| row | frozen 95% CI width (pp) | seed-level recheck 95% CI | recheck width | ratio |", "|---|---|---|---|---|"]
    for r in fr:
        s = r["seed_level_recheck"]
        L.append(f"| {r['stage']} {r['model_label']} {r['test']} | {s['frozen_width95']:.2f} | {fci(s['ci95'], 2)} | {s['width95']:.2f} | {s['ratio']:.3f} |")
    L += ["", "**Pooled estimate.** The levels above the seed are the sequences shared between rows and the models. Bootstrap of the weighted pooled mean with the original weights held fixed "
          "(tau² and the weights are not re-estimated inside the bootstrap). 'seeds': resample sequences, jointly for rows that share the same seeds (the same index vector in every draw); "
          "'models': resample whole models with replacement (a model carries all its rows); 'both': both in every draw (crossed resampling). The last block is a t interval across model means. "
          "Width ratio = bootstrap 95% width / analytic 95% width of the same weighting. For random-effects weights the analytic SE includes tau² while the bootstrap holds the weights fixed and does not, so "
          "the fixed-effect lines are the cleaner read of what dependence alone does.", "",
          "| pool | weights | resampling | 95% CI | 90% CI | upper 95% | width ratio vs analytic | ±2 | ±3 | ±4 | ±5 |", "|" + "---|" * 11]
    for name in ("all", "marked", "unmarked"):
        cl = P[name]["cluster"]
        for wn in ("random", "fixed"):
            for mode, lab in (("seed", "seeds (joint)"), ("model", "models"), ("both", "seeds and models")):
                c = cl[wn][mode]
                L.append(f"| {name} | {wn} | {lab} | {fci(c['ci95'], 2)} | {fci(c['ci90'], 2)} | {c['ci95'][1]:+.2f} | {c['width_ratio']:.2f} | " + " | ".join(tick(c, k) for k in ("2", "3", "4", "5")) + " |")
        t = cl["model_t"]
        if t:
            L.append(f"| {name} | model means | t interval, {t['models'] - 1} df | {fci(t['ci95'], 2)} | {fci(t['ci90'], 2)} | {t['ci95'][1]:+.2f} | "
                     f"{(t['ci95'][1] - t['ci95'][0]) / (P[name]['meta']['random']['ci95'][1] - P[name]['meta']['random']['ci95'][0]):.2f} | "
                     + " | ".join("✓" if (t["ci90"][0] > -m and t["ci90"][1] < m) else "✗" for m in MARGINS) + " |")
    L += ["", "Model means used for the t interval (average of a model's rows): " + "; ".join(f"{name}: " + ", ".join(f"{k} {v:+.2f}" for k, v in (P[name]["cluster"]["model_t"] or {"model_means_pp": {}})["model_means_pp"].items()) for name in P), "",
          "Caveat: with 3 to 4 models a model-level bootstrap or t interval is itself unstable; it is shown to indicate the direction and rough size of the widening, not as a calibrated interval.", ""]
    # section 5
    L += ["## 5. Power: minimum detectable effect", "",
          "Method: for each row, the exact two-sided McNemar test (alpha 0.05) on the n pairs, with the discordance rate fixed at the observed (clean-only + wrong-only) / n. For a true harm δ the number of "
          "discordant pairs is Bin(n, discordance) and, given it, the harm-direction count is Bin(discordant, (discordance + δ) / (2 · discordance)); power is summed exactly (no simulation). "
          "MDE = the smallest δ with power at least 80%. A normal-approximation value is given as a cross-check. The observed discordance includes whatever effect there is, so this is an approximation.", "",
          "| row | n | discordant pairs | discordance rate | MDE exact (pp) | MDE normal approx (pp) | informative |", "|---|---|---|---|---|---|---|"]
    for r in cross:
        p = r["power"]
        L.append(f"| {r['stage']} {r['model_label']} {r['test']} ({r['marker']}) | {r['n']} | {p['n_discordant']} | {100 * p['discordance_rate']:.1f}% | {f1(p['mde_exact_pp'], 2) if p['mde_exact_pp'] is not None else 'not reachable (note)'} | {f1(p['mde_normal_pp'], 2)} | {yn(r['informative'])} |")
    L += ["", "Note on 'not reachable': at the observed discordance rate the exact McNemar test cannot reach 80% power for any effect size (an effect cannot exceed the discordance; with this few discordant pairs the exact test "
          "often cannot even reach p <= 0.05, which needs at least 6 discordant pairs). The normal approximation, which ignores that discreteness, is shown for these rows and is optimistic.", "",
          "## 6. Notes", "",
          "* Figure: `results/exploratory/relatedness_forest.png` and `.svg` are drafts for review. Thinking-mode check: `results/exploratory/thinking_check.md`.",
          "* Not drawn / not pooled (clean accuracy below 25%): " + (", ".join(res.get("figure_not_drawn", [])) or "none") + ".",
          "* Nothing here changes a frozen verdict."]
    L += sensitivity_section(res)
    return "\n".join(L) + "\n"


def sensitivity_section(res):
    """Appended after the existing sections: the three pools again with every unrelated-task row (no 25% floor)."""
    S = res["sensitivity_no_floor"]["pools"]
    P = res["pools"]
    rd = {r["id"]: r for r in res["rows"]}
    tick = lambda d, k: "✓" if d["margins_pass"][k] else "✗"                                                   # noqa: E731
    L = ["", "## 7. Sensitivity: no floor", "",
         "The 25% clean-accuracy floor was not part of the Stage 3 or contagion preregistrations (it is a Stage 4 / Stage 5 rule), so the 9-row pool above applies it after the fact. "
         "This section repeats the three pools with ALL 11 unrelated-task rows, adding Stage 3 S3 Qwen3-8B (clean accuracy 22.7%) and Stage 3 S3 Llama-3.1-8B (8.5%). Same method as sections 2 to 4 "
         "(weights = 1 / bootstrap variance; DerSimonian-Laird; normal 95% / 90% CIs; t interval across model means). 'floor' rows are the 9-row pools from section 2, repeated for comparison.", "",
         "| pool | rows | models | weighting | HARM (pp) | 95% CI | 90% CI | I² | tau² | ±2 | ±3 | ±4 | ±5 |", "|" + "---|" * 13]
    for name in ("all", "marked", "unmarked"):
        for tag, src in (("no floor", S), ("floor", P)):
            m = src[name]["meta"]
            for key, lab in (("random", "random effects"), ("fixed", "fixed effect")):
                a = m[key]
                L.append(f"| {name} ({tag}) | {m['k']} | {len(src[name]['models'])} | {lab} | {a['pooled_pp']:+.2f} | {fci(a['ci95'], 2)} | {fci(a['ci90'], 2)} | {100 * m['I2']:.0f}% | {m['tau2_pp2']:.3f} | "
                         + " | ".join(tick(a, k) for k in ("2", "3", "4", "5")) + " |")
    L += ["", "Rows added by dropping the floor: " + ", ".join(f"{rd[i]['stage']} {rd[i]['model_label']} {rd[i]['test']} ({100 * rd[i]['acc_clean']:.1f}%, HARM {rd[i]['harm_pp']:+.2f})"
                                                              for i in S["all"]["rows"] if i not in P["all"]["rows"]) + ".", "",
          "Most cautious interval: t interval across model means (model mean = average of that model's rows; t quantile with models - 1 df). Models in the 'all' pool: "
          + ", ".join(MODEL_LABEL[m] for m in S["all"]["models"]) + ".", "",
          "| pool | version | models (df) | mean of model means | 95% CI | 90% CI | upper 95% | ±2 | ±3 | ±4 | ±5 |", "|" + "---|" * 11]
    for name in ("all", "marked", "unmarked"):
        for tag, src in (("no floor", S), ("floor", P)):
            t = src[name]["cluster"]["model_t"]
            if not t:
                L.append(f"| {name} | {tag} | n/a | | | | | | | | |")
                continue
            L.append(f"| {name} | {tag} | {t['models']} ({t['models'] - 1}) | {t['mean_pp']:+.2f} | {fci(t['ci95'], 2)} | {fci(t['ci90'], 2)} | {t['ci95'][1]:+.2f} | "
                     + " | ".join("✓" if (t["ci90"][0] > -m and t["ci90"][1] < m) else "✗" for m in MARGINS) + " |")
    L += ["", "Crossed resampling of sequences and models (random-effects weights held fixed), no floor vs floor:", "", "| pool | version | 95% CI | 90% CI | ±2 | ±3 | ±4 | ±5 |", "|" + "---|" * 8]
    for name in ("all", "marked", "unmarked"):
        for tag, src in (("no floor", S), ("floor", P)):
            c = src[name]["cluster"]["random"]["both"]
            L.append(f"| {name} | {tag} | {fci(c['ci95'], 2)} | {fci(c['ci90'], 2)} | " + " | ".join(tick(c, k) for k in ("2", "3", "4", "5")) + " |")
    return L + [""]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    res, rows, _ = run()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pooled_null.md").write_text(report(res, rows), encoding="utf-8", newline="\n")
    (OUT / "pooled_null.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    if "stopped" in res:
        print("STOPPED: Step 0 did not reproduce", json.dumps(res["reproduction"]["mismatches"], default=float)[:2000])
        sys.exit(3)
    print("written", OUT / "pooled_null.md")


if __name__ == "__main__":
    main()
