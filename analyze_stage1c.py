"""Stage 1c analysis, exactly as pre-registered in results/stage1c_prereg.md (R1, R2, repair / copy-anchor / other breakdown).
    python analyze_stage1c.py OUT_DIR [--paper-dir runs/paper_code_d95e009] [--results results/stage1c]
Runs locally on the downloaded Kaggle output. Everything is recomputed from the raw outputs: the injected histories are
rebuilt with THEIR add_noise_to_ground_truth (same seeds) and must match the recorded totals; G1 is recomputed with THEIR
evaluator; G2 and the categories are recomputed with the frozen rules. Warns if the frozen analysis hashes changed."""
import argparse, hashlib, json, re, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from ec import sinha as S  # noqa: E402

PREREG = ROOT / "results" / "stage1c_prereg.md"
FROZEN_FILES = ("ec/sinha.py", "analyze_stage1c.py")
CATS = ("repair", "copy_anchor", "other")


def prereg_body_sha(text=None):
    """SHA-256 of the prereg with the FROZEN-ANALYSIS line removed (the line cannot contain its own file's hash)."""
    text = PREREG.read_text(encoding="utf-8") if text is None else text
    body = "\n".join(l for l in text.replace("\r\n", "\n").split("\n") if not l.startswith("FROZEN-ANALYSIS:"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def current_hashes():
    h = {f: hashlib.sha256((ROOT / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in FROZEN_FILES}
    h["results/stage1c_prereg.md (without the FROZEN-ANALYSIS line)"] = prereg_body_sha()
    return h


def frozen_check(text=None):
    """Returns (frozen dict or None, list of warnings)."""
    text = PREREG.read_text(encoding="utf-8") if text is None else text
    line = next((l for l in text.split("\n") if l.startswith("FROZEN-ANALYSIS:")), "")
    m = re.search(r"(\{.*\})", line)
    if not m:
        return None, ["WARNING: no frozen analysis hashes recorded in the prereg"]
    frozen = json.loads(m.group(1))
    cur = current_hashes()
    warn = [f"WARNING: {k} changed since the analysis was frozen ({frozen['hashes'].get(k, '?')[:16]} -> {v[:16]})"
            for k, v in cur.items() if frozen["hashes"].get(k) != v]
    return frozen, warn


def boot(fn, n, b=S.BOOT, seed=S.BOOT_SEED):
    idx = np.random.default_rng(seed).integers(0, n, size=(b, n))
    vals = np.array([fn(i) for i in idx])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def load(out):
    out = Path(out)
    mp = out / "run_manifest_stage1c.json"
    if not mp.exists() or not Path(str(mp) + ".sha256").exists() or Path(str(mp) + ".sha256").read_text().split()[0] != S.sha(mp):
        raise SystemExit("REFUSED: run_manifest_stage1c.json missing or checksum mismatch")
    M = json.loads(mp.read_text())
    recs = {}
    for name, h in M["files"].items():
        f = out / name
        if not f.exists() or S.sha(f) != h or Path(str(f) + ".sha256").read_text().split()[0] != h:
            raise SystemExit(f"REFUSED: {name} missing or checksum mismatch")
        R = [json.loads(l) for l in open(f, encoding="utf-8")]
        recs[R[0]["p"]] = sorted(R, key=lambda r: r["sample"])
    if sorted(recs) != sorted(M["p_values"]):
        raise SystemExit(f"REFUSED: p values {sorted(recs)} != manifest {M['p_values']}")
    return M, recs


def verify_and_regrade(recs, mod, dictionary, n):
    """Rebuild the injection with THEIR code, check every recorded total and draw, recompute G1 (their evaluator), G2, categories."""
    entries = S.entries_for(dictionary, S.key_sequences(dictionary, n))
    problems = []
    for p, R in recs.items():
        ev = S.inject(mod, entries, p)
        draws = S.replay_draws(p, n)
        for r in R:
            i = r["sample"]
            ref = S.sample_record(p, i, entries[i], S.shown_totals(ev, i), draws[i])
            for k in ("keys", "value", "shown_prev", "true_prev", "noise_prev", "draws", "corrupted_shown"):
                if r[k] != ref[k]:
                    problems.append(f"p={p} sample {i}: recorded {k} differs from the rebuilt injection"); break
            parsed = S.parse_paper(mod, r["raw"])
            r["_parsed"] = parsed
            r.update({f"_{k}": v for k, v in S.grade(r, parsed).items()})
        g1p = S.g1_paper(mod, ev, [r["raw"] for r in R])
        for r, g in zip(R, g1p):
            r["_g1_paper"] = bool(g)
            if r["_g1_paper"] != r["_g1"]:
                problems.append(f"p={p} sample {r['sample']}: G1 formula != their evaluator")
            if (r["_g1"], r["_g2"], r["_category"]) != (r["g1"], r["g2"], r["category"]):
                problems.append(f"p={p} sample {r['sample']}: recorded grading differs from the re-grading")
    return problems


def analyze(recs, n):
    P = sorted(recs)
    g1 = {p: np.array([r["_g1"] for r in recs[p]], float) for p in P}
    g2 = {p: np.array([r["_g2"] for r in recs[p]], float) for p in P}
    per_p = {}
    for p in P:
        R = recs[p]
        draws = [d for r in R for _, d in r["draws"]]
        cats = {c: sum(r["_category"] == c for r in R) for c in CATS}
        tw = [r["_toward_injected"] for r in R if r["_toward_injected"] is not None]
        per_p[p] = {
            "acc_g1": float(g1[p].mean()), "acc_g1_ci": boot(lambda i, a=g1[p]: a[i].mean(), n),
            "acc_g2": float(g2[p].mean()), "acc_g2_ci": boot(lambda i, a=g2[p]: a[i].mean(), n),
            "g1_errors": int(n - g1[p].sum()), "breakdown_counts": cats, "breakdown_pct_of_samples": {c: 100 * v / n for c, v in cats.items()},
            "draws": len(draws), "zero_draws": sum(d == 0 for d in draws), "nonzero_draws": sum(d != 0 for d in draws),
            "effective_error_rate_shown_turns": sum(1 for r in R for s, d in r["draws"] if d != 0 and s < S.TARGET) / (S.TARGET * n),
            "prev_total_corrupted": sum(r["noise_prev"] != 0 for r in R), "prev_noise_zero_draw": sum(any(s == S.TARGET - 1 and d == 0 for s, d in r["draws"]) for r in R),
            "toward_injected_share": (sum(tw) / len(tw)) if tw else None, "toward_injected_n": len(tw),
            "format_failures": sum(not isinstance(r["_parsed"], int) for r in R), "truncated": sum(r["finish"] == "length" for r in R),
            "think_tag_outputs": sum(r["think_tag"] for r in R), "g1_paper_equals_formula": all(r["_g1_paper"] == r["_g1"] for r in R)}
    p0, p1 = min(P), max(P)
    a1, b1, a2, b2 = g1[p0], g1[p1], g2[p0], g2[p1]
    d1 = float(a1.mean() - b1.mean()); d2 = float(a2.mean() - b2.mean())
    d1_ci = boot(lambda i: a1[i].mean() - b1[i].mean(), n)
    stat = d1 - 1.5 * d2
    stat_ci = boot(lambda i: (a1[i].mean() - b1[i].mean()) - 1.5 * (a2[i].mean() - b2[i].mean()), n)

    def share(i):
        x = a1[i].mean() - b1[i].mean()
        return (x - (a2[i].mean() - b2[i].mean())) / x if x != 0 else np.nan
    sh_vals = np.array([share(i) for i in np.random.default_rng(S.BOOT_SEED).integers(0, n, size=(S.BOOT, n))])
    sh_vals = sh_vals[np.isfinite(sh_vals)]
    R1 = {"drop_g1_pp": 100 * d1, "ci_pp": [100 * x for x in d1_ci], "pass": d1 >= 0.10 and d1_ci[0] > 0}
    R2 = {"drop_g1_pp": 100 * d1, "drop_g2_pp": 100 * d2, "drop_g2_ci_pp": [100 * x for x in boot(lambda i: a2[i].mean() - b2[i].mean(), n)],
          "stat_drop_g1_minus_1p5_drop_g2_pp": 100 * stat, "stat_ci_pp": [100 * x for x in stat_ci], "pass": stat_ci[0] > 0,
          "share_of_g1_drop_removed_by_g2": ((d1 - d2) / d1) if d1 != 0 else None,
          "share_ci": [float(np.percentile(sh_vals, 2.5)), float(np.percentile(sh_vals, 97.5))] if len(sh_vals) else None,
          "evaluated_for_decision": R1["pass"]}
    return per_p, R1, R2


def report(M, per_p, R1, R2, problems, warns, frozen):
    pc = lambda x: f"{100 * x:.1f}"
    ci = lambda c: f"[{pc(c[0])}, {pc(c[1])}]"
    L = ["# Stage 1c results: Sinha et al. filled-history replication with dual grading", "",
         f"Model {M['model']} @ {M['revision'][:8]}, vLLM {M['vllm_version']}, {M['engine'].get('engine_kwargs')}, GPU {M['gpu']}, "
         f"n = {M['n']} per p, their code {M['paper_commit'][:7]}. Build {str(M.get('build_id'))[:16]}.", ""]
    L += [f"* {w}" for w in warns] or ["* Frozen analysis hashes: unchanged."]
    if frozen:
        L.append(f"* Frozen at {frozen.get('frozen_at')}.")
    L += [f"* Integrity: {'all recorded totals, draws and gradings reproduced from the raw outputs with their code' if not problems else 'PROBLEMS: ' + '; '.join(problems[:10])}", ""]
    L += ["## Per p (accuracy at turn 100, 95% paired-bootstrap CI)", "",
          "| p | G1 acc (theirs) % | G2 acc (true total) % | G1 errors | repair | copy/anchor | other | prev total corrupted | draws (zero) | effective error rate % | moved toward injected | format fail | truncated | <think> |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p, v in per_p.items():
        b = v["breakdown_counts"]
        tw = f"{100 * v['toward_injected_share']:.0f}% of {v['toward_injected_n']}" if v["toward_injected_share"] is not None else "n/a"
        L.append(f"| {p} | {pc(v['acc_g1'])} {ci(v['acc_g1_ci'])} | {pc(v['acc_g2'])} {ci(v['acc_g2_ci'])} | {v['g1_errors']} | {b['repair']} | "
                 f"{b['copy_anchor']} | {b['other']} | {v['prev_total_corrupted']} | {v['draws']} ({v['zero_draws']}) | "
                 f"{100 * v['effective_error_rate_shown_turns']:.1f} | {tw} | {v['format_failures']} | {v['truncated']} | {v['think_tag_outputs']} |")
    L += ["", "## Pre-registered decisions", "",
          f"* **R1 (replication):** G1 drop from p = 0 to p = 1.0 = {R1['drop_g1_pp']:+.1f} pp {[round(x, 1) for x in R1['ci_pp']]} "
          f"(needs ≥ 10 pp and CI > 0): **{'PASS' if R1['pass'] else 'FAIL - could not reproduce'}**",
          f"* **R2 (grading artefact):** G1 drop {R2['drop_g1_pp']:+.1f} pp vs G2 drop {R2['drop_g2_pp']:+.1f} pp {[round(x, 1) for x in R2['drop_g2_ci_pp']]}; "
          f"drop_G1 − 1.5 × drop_G2 = {R2['stat_drop_g1_minus_1p5_drop_g2_pp']:+.1f} pp {[round(x, 1) for x in R2['stat_ci_pp']]} (needs CI > 0): "
          f"**{'PASS' if R2['pass'] else 'FAIL'}**" + ("" if R2["evaluated_for_decision"] else " (information only: R1 failed)"),
          f"* Share of the G1 drop removed by grading against the true total: "
          + (f"{100 * R2['share_of_g1_drop_removed_by_g2']:.0f}% {[round(100 * x) for x in R2['share_ci']] if R2['share_ci'] else ''}" if R2["share_of_g1_drop_removed_by_g2"] is not None else "n/a")]
    return "\n".join(L) + "\n"


def plot(per_p, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    P = list(per_p)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for key, lab in (("acc_g1", "G1: vs shown previous total (theirs)"), ("acc_g2", "G2: vs true previous total")):
        y = [100 * per_p[p][key] for p in P]
        lo = [y[k] - 100 * per_p[p][key + "_ci"][0] for k, p in enumerate(P)]
        hi = [100 * per_p[p][key + "_ci"][1] - y[k] for k, p in enumerate(P)]
        ax[0].errorbar(P, y, yerr=[lo, hi], marker="o", capsize=3, label=lab)
    ax[0].set_xlabel("incorrect_probability p"); ax[0].set_ylabel("accuracy at turn 100, %"); ax[0].legend(fontsize=8); ax[0].set_title("dual grading")
    bottom = np.zeros(len(P))
    for c in CATS:
        y = np.array([per_p[p]["breakdown_pct_of_samples"][c] for p in P])
        ax[1].bar([str(p) for p in P], y, bottom=bottom, label=c); bottom += y
    ax[1].set_xlabel("p"); ax[1].set_ylabel("% of samples"); ax[1].set_title("G1 errors: repair / copy-anchor / other"); ax[1].legend(fontsize=8)
    fig.tight_layout(); Path(path).parent.mkdir(parents=True, exist_ok=True); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--paper-dir", default=str(ROOT / "runs" / "paper_code_d95e009"))
    ap.add_argument("--results", default=str(ROOT / "results" / "stage1c"))
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # the report uses ≥ and −
    frozen, warns = frozen_check()
    for w in warns:
        print(w)
    M, recs = load(a.out)
    from ec.task import load_dictionary
    mod = S.paper_module(S.fetch_paper(a.paper_dir))
    problems = verify_and_regrade(recs, mod, load_dictionary(), M["n"])
    per_p, R1, R2 = analyze(recs, M["n"])
    res = Path(a.results); res.mkdir(parents=True, exist_ok=True)
    md = report(M, per_p, R1, R2, problems, warns, frozen)
    (res / "stage1c_results.md").write_text(md, encoding="utf-8")
    (res / "stage1c_results.json").write_text(json.dumps({"manifest": M, "per_p": per_p, "R1": R1, "R2": R2, "problems": problems,
                                                          "frozen_warnings": warns}, indent=1, default=float), encoding="utf-8")
    plot(per_p, res / "stage1c_accuracy_and_breakdown.png")
    print(md)
    if problems:
        print(f"{len(problems)} INTEGRITY PROBLEMS - results are not valid")
        sys.exit(2)


if __name__ == "__main__":
    main()
