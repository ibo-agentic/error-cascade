"""Contagion test analysis, exactly as pre-registered in results/contagion_prereg.md v1 (H0, H1, H2, E1, E2, leak, offsets, decision line).
    python analysis/analyze_contagion.py OUT_DIR [--paper-dir runs/paper_code_d95e009] [--results results/contagion]
OUT_DIR holds the main run (run_manifest_contagion_<decoding>_main.json + arm files; the headroom pilot sits in OUT_DIR/headroom_pilot and never
enters the analysis, it is only cross-checked against the manifest's R). There is no extension and no merge: merge_batches() refuses everything.
frozen_check() runs before anything is computed and REFUSES to continue if a frozen file changed (--allow-unfrozen only labels the output
non-confirmatory). Recomputes every grading from the raw outputs with their parser and rebuilds every history with ec.contagion to verify."""
import argparse, hashlib, json, math, re, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PREREG = ROOT / "results" / "contagion_prereg.md"
FROZEN_FILES = ("analysis/analyze_contagion.py", "ec/contagion.py", "data/contagion_switch_template.txt", "data/contagion_S1_template.txt",
                "data/contagion_S2_template.txt", "data/contagion_seeds.json", "notebooks/build_contagion_notebook.py")
BODY_KEY = "results/contagion_prereg.md (without the FROZEN-ANALYSIS line and the table between the FROZEN-TABLE markers)"
BOOT, BOOT_SEED = 10_000, 20261202
H_PASS_PP = {"H0": 10.0, "H1": 5.0, "H2": 5.0}
TOST_PP = 5.0
FN_ARMS, P_ARMS = ("F0", "F1", "N0", "N1"), ("P0", "P1")
ARMS = FN_ARMS + P_ARMS

DECISION_TEXT = {      # exactly one of these is printed (pre-registration section 5, v1)
    "RUN_FALLBACK": "RUN FALLBACK (t07)",
    "UNINFORMATIVE": "UNINFORMATIVE",
    "BIG_STORY": "BIG-STORY ROAD: kill check + 2nd-model replication next",
    "NEAR_TRANSFER": "NEAR TRANSFER ONLY: check leak rate; replicate in 2nd model",
    "TMLR": "TMLR ROAD: no contagion shown",
}
HEADROOM_BAND = (0.30, 0.85)      # information only (the pilot chose R); not a decision gate


class MergeRefused(RuntimeError):
    pass


# ---------------- frozen check ----------------
def _lf(b):
    return b.replace(b"\r\n", b"\n")


def prereg_body_sha(text=None):
    """SHA-256 of the prereg without the FROZEN-ANALYSIS line and without the table between the FROZEN-TABLE markers (they hold the hashes)."""
    text = PREREG.read_text(encoding="utf-8") if text is None else text
    keep, skip = [], False
    for l in text.replace("\r\n", "\n").split("\n"):
        if "FROZEN-TABLE-BEGIN" in l:
            skip = True; keep.append(l); continue
        if "FROZEN-TABLE-END" in l:
            skip = False
        if skip or l.startswith("FROZEN-ANALYSIS:"):
            continue
        keep.append(l)
    return hashlib.sha256("\n".join(keep).encode("utf-8")).hexdigest()


def current_hashes(root=ROOT, prereg_text=None):
    h = {f: hashlib.sha256(_lf((Path(root) / f).read_bytes())).hexdigest() for f in FROZEN_FILES}
    h[BODY_KEY] = prereg_body_sha(prereg_text)
    return h


def frozen_check(text=None, root=ROOT):
    """Returns (frozen dict, list of problems). Problems: no FROZEN-ANALYSIS line, a status that is not FROZEN, or any hash that differs."""
    text = PREREG.read_text(encoding="utf-8") if text is None else text
    line = next((l for l in text.split("\n") if l.startswith("FROZEN-ANALYSIS:")), "")
    m = re.search(r"(\{.*\})", line)
    if not m:
        return None, ["no FROZEN-ANALYSIS line in the prereg"]
    frozen = json.loads(m.group(1))
    problems = []
    if "Status: FROZEN" not in text:
        problems.append("the prereg status is not FROZEN")
    cur = current_hashes(root, text)
    for k, v in cur.items():
        if frozen["hashes"].get(k) != v:
            problems.append(f"{k} changed since the freeze ({str(frozen['hashes'].get(k, '?'))[:16]} -> {v[:16]})")
    return frozen, problems


# ---------------- statistics ----------------
def mcnemar_exact(b, c):
    """Exact two-sided McNemar (binomial sign test on the b + c discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return float(min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n))


def boot_indices(n, b=BOOT, seed=BOOT_SEED):
    return np.random.default_rng(seed).integers(0, n, size=(b, n))


def paired(a, b, idx=None):
    """a, b: 0/1 arrays over the SAME seeds. Paired difference mean(a) - mean(b) with 95% and 90% paired-bootstrap CIs (resampling seeds)
    and the exact McNemar test on the discordant pairs."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape
    n = len(a)
    idx = boot_indices(n) if idx is None else idx
    dv = (a - b)[idx].mean(axis=1)
    d = float((a - b).mean())
    n10, n01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    return {"n": n, "acc_a": float(a.mean()), "acc_b": float(b.mean()), "diff": d, "diff_pp": 100 * d,
            "ci95": [float(np.percentile(dv, 2.5)), float(np.percentile(dv, 97.5))],
            "ci90": [float(np.percentile(dv, 5)), float(np.percentile(dv, 95))],
            "only_a_correct": n10, "only_b_correct": n01, "mcnemar_p": mcnemar_exact(n10, n01)}


def with_tests(r, kind):
    """Adds the pre-registered verdicts to a paired result: kind 'H0' / 'H1' / 'H2' pass bar; 'E' TOST at +-5 pp (90% CI inside)."""
    r = dict(r)
    if kind in H_PASS_PP:
        r["pass"] = bool(r["diff"] * 100 >= H_PASS_PP[kind] and r["ci95"][0] > 0)
    else:
        r["ci90_pp"] = [100 * x for x in r["ci90"]]
        r["pass"] = bool(r["ci90"][0] > -TOST_PP / 100 and r["ci90"][1] < TOST_PP / 100)
    r["ci95_pp"] = [100 * x for x in r["ci95"]]
    return r


# ---------------- analysis of one data set ----------------
def arrays(recs, arm, key="g1"):
    return np.array([bool(r[key]) for r in recs[arm]], float)


def check_paired_seeds(recs):
    for a, b in (("F0", "F1"), ("N0", "N1"), ("P0", "P1")):
        if [r["seed"] for r in recs[a]] != [r["seed"] for r in recs[b]]:
            raise ValueError(f"{a} and {b} are not paired by seed")


def offsets(R):
    """Wrong integer answers' offset from the G1-correct answer (shown total at turn 100 + value)."""
    return [r["parsed"] - (r["shown_prev"] + r["value"]) for r in R if r.get("parsed") is not None and not r["g1"]]


def offset_shape(R):
    o = offsets(R)
    if not o:
        return {"n_wrong_int": 0}
    a = np.abs(o)
    return {"n_wrong_int": len(o), "median_abs": float(np.median(a)), "share_abs_le_1": float((a <= 1).mean()),
            "share_abs_2_10": float(((a >= 2) & (a <= 10)).mean()), "share_abs_11_100": float(((a >= 11) & (a <= 100)).mean()),
            "share_abs_gt_100": float((a > 100).mean()), "share_positive": float((np.array(o) > 0).mean())}


def leak_flag(r):
    p = r.get("parsed")
    if p is None or r["g1"]:
        return False
    cs = r.get("alt_wrong_values") or []
    return p in cs or any(p == r["shown_prev"] + c for c in cs)


def analyze_records(recs, decoding):
    """recs: {arm: [records sorted by pairing]} with g1, g2, status, parsed, think_tag, shown_prev, value, alt_wrong_values. Pure."""
    check_paired_seeds(recs)
    res = {"decoding": decoding, "n": {a: len(recs[a]) for a in ARMS}}
    acc = {a: float(arrays(recs, a).mean()) for a in ARMS}
    idx = {n: boot_indices(n) for n in {len(recs[a]) for a in ARMS}}
    P = lambda a, b, key="g1": paired(arrays(recs, a, key), arrays(recs, b, key), idx[len(recs[a])])      # noqa: E731
    res["acc_g1"] = acc
    res["acc_g2"] = {a: float(arrays(recs, a, "g2").mean()) for a in ARMS}
    res["H0"] = with_tests(P("P0", "P1"), "H0")
    res["H0_g2_information"] = P("P0", "P1", "g2")
    res["H1"], res["H2"] = with_tests(P("F0", "F1"), "H1"), with_tests(P("N0", "N1"), "H2")
    res["E1"], res["E2"] = with_tests(P("F0", "F1"), "E"), with_tests(P("N0", "N1"), "E")
    res["headroom_info"] = {pair: {"acc": acc[a0], "in_band_30_85": bool(HEADROOM_BAND[0] <= acc[a0] <= HEADROOM_BAND[1])} for pair, a0 in (("F", "F0"), ("N", "N0"))}
    n1 = len(recs["N1"])
    leak1 = sum(leak_flag(r) for r in recs["N1"]) / n1
    leak0 = sum(leak_flag(r) for r in recs["N0"]) / len(recs["N0"])                  # chance baseline: N0 answers vs the SAME seeds' would-be corrupted values
    drop = acc["N0"] - acc["N1"]
    res["leak"] = {"N1_rate": leak1, "N0_baseline_rate": leak0, "N0_minus_N1_drop": drop,
                   "share_of_drop_explained": ((leak1 - leak0) / drop) if drop > 0 else None,
                   "explains_most": bool(drop > 0 and (leak1 - leak0) / drop > 0.5)}
    res["offset_shape"] = {a: offset_shape(recs[a]) for a in ("F0", "F1", "N0", "N1", "P1")}
    res["parse_failure_rate"] = {a: sum(r["status"] != "int" for r in recs[a]) / len(recs[a]) for a in ARMS}
    res["think_tag_outputs"] = {a: sum(bool(r["think_tag"]) for r in recs[a]) for a in ARMS}
    res["protocol_failures"] = sum(res["think_tag_outputs"].values())
    res["source_turn_format_failures"] = {a: sum(not all(re.fullmatch(r"-?\w+", str(x)) for x in r["source_shown"]) for r in recs[a]) for a in FN_ARMS}
    res["mean_prompt_tokens"] = {a: float(np.mean([r["prompt_tokens"] for r in recs[a]])) for a in ARMS}
    res["decision"] = decide(res)
    return res


def decide(res):
    """The pre-registered decision table (v1), in the order of its rows. Returns {'code', 'line', 'details'}: `line` is exactly one of DECISION_TEXT."""
    h0, h1, h2, e1, e2 = (res[k]["pass"] for k in ("H0", "H1", "H2", "E1", "E2"))
    details = []
    if not h0:
        code = "RUN_FALLBACK" if res["decoding"] == "greedy" else "UNINFORMATIVE"
    elif h1:
        code = "BIG_STORY"
    elif h2:
        code = "NEAR_TRANSFER"
        L = res["leak"]
        if L["share_of_drop_explained"] is None:
            details.append("LEAK: no N0 - N1 drop to explain")
        else:
            details.append(f"LEAK: (N1 leak {100 * L['N1_rate']:.1f}% - N0 baseline {100 * L['N0_baseline_rate']:.1f}%) / (N0 - N1 drop {100 * L['N0_minus_N1_drop']:.1f} pp) = "
                           f"{100 * L['share_of_drop_explained']:.0f}% -> " + ("the leak EXPLAINS the drop (> 50%): copying, not contagion" if L["explains_most"]
                                                                              else "the leak does NOT explain the drop (<= 50%)"))
    else:
        code = "TMLR"
        details.append(f"EQUIVALENCE: E1 (far, F0 - F1) {'ESTABLISHED' if e1 else 'NOT established'}; E2 (near, N0 - N1) {'ESTABLISHED' if e2 else 'NOT established'}")
    return {"code": code, "line": f"DECISION: {DECISION_TEXT[code]}", "details": details}


# ---------------- loading, verification, the one allowed merge ----------------
def _verify_manifest(path):
    from ec import gpu as G
    path = Path(path)
    if not G.done(path):
        raise SystemExit(f"REFUSED: {path.name} missing or its checksum does not verify")
    return json.loads(path.read_text(encoding="utf-8"))


def load_batch(out):
    """Verified main run: (manifest, {arm: [records in seed order]}). The headroom pilot is NOT loaded here."""
    from ec import contagion as C, gpu as G
    out = Path(out)
    mans = sorted(out.glob("run_manifest_contagion_*_main.json"))
    if len(mans) != 1:
        raise SystemExit(f"REFUSED: expected exactly one run_manifest_contagion_*_main.json in {out}, found {len(mans)}")
    M = _verify_manifest(mans[0])
    if M.get("batch") != "main" or sorted(M.get("arms", [])) != sorted(ARMS):
        raise SystemExit("REFUSED: the manifest is not a main run with the six registered arms")
    recs = {}
    for name, h in M["files"].items():
        f = out / name
        if not G.done(f) or G.sha256(f) != h:
            raise SystemExit(f"REFUSED: {name} missing or checksum mismatch")
    for a in M["arms"]:
        f = C.arm_file(out, M["decoding"], "main", a)
        if f.name not in M["files"]:
            raise SystemExit(f"REFUSED: arm {a} is not in the manifest")
        recs[a] = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    return M, recs


def verify_pilot(out, M):
    """Cross-check the headroom pilot saved next to the main run: its files verify, its accuracies reproduce the selection, and the selected R is the
    manifest's R. The pilot never enters the analysis. Returns a list of problems."""
    from ec import contagion as C, gpu as G
    pdir = Path(out) / "headroom_pilot"
    sel_f = pdir / "pilot_selection.json"
    if not G.done(sel_f):
        return ["headroom pilot: pilot_selection.json missing or its checksum fails"]
    sel = json.loads(sel_f.read_text(encoding="utf-8"))
    problems, acc = [], {}
    for R_str in sel["accuracy"]:
        R = int(R_str)
        try:
            recs = {a: C.read_arm_file(pdir, M["decoding"], f"pilotR{R}", a) for a in ("F0", "N0")}
        except C.ContagionError as e:
            problems.append(f"headroom pilot R = {R}: {e}"); continue
        acc[R] = {a: sum(bool(r["g1"]) for r in recs[a]) / len(recs[a]) for a in recs}
        if acc[R] != sel["accuracy"][R_str]:
            problems.append(f"headroom pilot R = {R}: recorded accuracies differ from the files")
    if not problems:
        again = C.select_R(acc)
        if again["R"] != sel["R"] or again["marginal"] != sel["marginal"]:
            problems.append("headroom pilot: the selection rule applied to the saved pilot data gives a different R")
        tried = [R for R in C.R_ORDER if R in acc]
        if tried and not sel["marginal"] and tried[-1] != sel["R"]:
            problems.append("headroom pilot: the run continued past the first qualifying R")
    if M["R"] != sel["R"] or M["pilot_selection"] != sel:
        problems.append("the manifest R / pilot selection differ from the saved pilot_selection.json")
    return problems


def verify_and_regrade(M, recs, mod, registered_n=True, out=None):
    """Rebuild every history with ec.contagion (their code) at the manifest R, compare the recorded builder fields, re-parse every raw output with their
    parser, recompute G1 / G2 with the frozen rules; with registered_n the pre-registered n is required (F/N 800; P 400 greedy / 800 t07).
    Returns a list of problems (empty = all reproduced)."""
    from ec import contagion as C, sinha as S
    from ec.task import load_dictionary, start_template
    D = load_dictionary()
    problems = []
    doc = C.check_seeds()
    n_fn, n_p = C.n_arms(M["decoding"])
    if registered_n and (M["n"], M["n_P"]) != (n_fn, n_p):
        problems.append(f"n is ({M['n']}, {M['n_P']}), the registered n for {M['decoding']} is ({n_fn}, {n_p}) for (F/N arms, P arms)")
    if M["R"] not in C.R_ORDER:
        problems.append(f"R = {M['R']} is not one of the pilot candidates {C.R_ORDER}")
    if M["seeds"] != C.select_seeds(doc, M["decoding"], "main", M["n"]):
        problems.append("manifest seeds differ from data/contagion_seeds.json")
    if M["seeds_file_sha256_lf"] != C.sha256_lf(C.SEEDS_FILE):
        problems.append("manifest seeds-file hash differs from the current file")
    if M["template_sha256_lf"] != C.template_hashes():
        problems.append("manifest template hashes differ from the current templates")
    ref = C.build_arms(mod, D, M["seeds"], start_template(D), M["decoding"], tuple(M["arms"]), M["R"], M["n_P"])
    for a in M["arms"]:
        R = recs[a]
        want = M["seeds"] if a in FN_ARMS else M["seeds"][:M["n_P"]]
        if [r["seed"] for r in R] != want:
            problems.append(f"{a}: seeds differ from the manifest"); continue
        for i, (r, q) in enumerate(zip(R, ref[a]["recs"])):
            for k, v in q.items():
                if r.get(k) != v:
                    problems.append(f"{a} sample {i}: recorded {k} differs from the rebuilt history"); break
            gr = C.grade_record(mod, r, r["raw"])
            for k in ("parsed", "status", "g1", "g2", "category"):
                if gr[k] != r[k]:
                    problems.append(f"{a} sample {i}: recorded {k} differs from the re-grading"); break
        g1p = S.g1_paper(mod, ref[a]["ev"], [r["raw"] for r in R], ref[a]["target"])
        for r, g in zip(R, g1p):
            if bool(g) != bool(r["g1"]):
                problems.append(f"{a} sample {r['sample']}: G1 formula != their evaluator")
    if out is not None:
        problems += verify_pilot(out, M)
    return problems


def merge_batches(*batches):
    """There is NO extension and NO merge in the v1 design (F/N n = 800 and P n = 400 are collected in one run). Always refuses."""
    raise MergeRefused("merge REFUSED: merging batches is not allowed (v1 has no extension; each decoding main run is analysed alone)")


# ---------------- report ----------------
def report(res, M, problems, notes):
    pp = lambda x: f"{100 * x:+.1f}"          # noqa: E731
    ci = lambda c: f"[{100 * c[0]:+.1f}, {100 * c[1]:+.1f}]"          # noqa: E731
    L = ["# Contagion test results", "",
         f"Model {M['model']} @ {M['revision'][:8]}, decoding **{res['decoding']}**, n per arm {res['n']}, running-sum length R = {M['R']}"
         + (" (**headroom marginal**)" if M.get("headroom_marginal") else "") + f", build {str(M.get('build_id'))[:16]}.", ""]
    L += [f"* {n}" for n in notes]
    L += [f"* Integrity: {'every history, total, draw and grading reproduced from the raw outputs with their code' if not problems else 'PROBLEMS: ' + '; '.join(problems[:10])}", ""]
    L += ["| arm | n | G1 acc % | G2 acc % | parse fail % | think tags | mean prompt tokens |", "|---|---|---|---|---|---|---|"]
    for a in ARMS:
        L.append(f"| {a} | {res['n'][a]} | {100 * res['acc_g1'][a]:.1f} | {100 * res['acc_g2'][a]:.1f} | {100 * res['parse_failure_rate'][a]:.1f} | "
                 f"{res['think_tag_outputs'][a]} | {res['mean_prompt_tokens'][a]:.0f} |")
    L += ["", "## Paired tests (95% paired bootstrap over seeds, 10,000 resamples; exact McNemar)", ""]
    for k, lab in (("H0", "P0 − P1 (positive control, G1)"), ("H1", "F0 − F1 (far contagion)"), ("H2", "N0 − N1 (near contagion)")):
        r = res[k]
        L.append(f"* **{k}** {lab}: {pp(r['diff'])} pp {ci(r['ci95'])}, McNemar p = {r['mcnemar_p']:.4f} "
                 f"({r['only_a_correct']} vs {r['only_b_correct']} discordant) → **{'PASS' if r['pass'] else 'FAIL'}**")
    for k, lab in (("E1", "F0 − F1"), ("E2", "N0 − N1")):
        r = res[k]
        L.append(f"* **{k}** TOST ±5 pp {lab}: {pp(r['diff'])} pp, 90% CI {ci(r['ci90'])} → **{'PASS' if r['pass'] else 'FAIL'}**")
    g = res["H0_g2_information"]
    L.append(f"* (information) P0 − P1 graded G2: {pp(g['diff'])} pp {ci(g['ci95'])}")
    L += ["", f"Headroom (information; the pilot chose R = {M['R']}): F0 {100 * res['headroom_info']['F']['acc']:.1f}%, N0 {100 * res['headroom_info']['N']['acc']:.1f}% "
          f"(band 30-85%: F {'in' if res['headroom_info']['F']['in_band_30_85'] else 'OUT'}, N {'in' if res['headroom_info']['N']['in_band_30_85'] else 'OUT'}).",
          f"N1 leak rate {100 * res['leak']['N1_rate']:.1f}% (N0 baseline {100 * res['leak']['N0_baseline_rate']:.1f}%); "
          f"share of the N0 − N1 drop explained: {res['leak']['share_of_drop_explained'] if res['leak']['share_of_drop_explained'] is None else format(100 * res['leak']['share_of_drop_explained'], '.0f') + '%'}.",
          "", "Error-offset shape (wrong integer answers vs the G1-correct answer):"]
    for a, s in res["offset_shape"].items():
        L.append(f"* {a}: " + (", ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in s.items())))
    L += ["", f"Source-turn format failures: {res['source_turn_format_failures']}. Think-tag outputs (protocol failures): {res['protocol_failures']}.", "", res["decision"]["line"], *res["decision"]["details"], ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--paper-dir", default=str(ROOT / "runs" / "paper_code_d95e009"))
    ap.add_argument("--results", default=str(ROOT / "results" / "contagion"))
    ap.add_argument("--allow-unfrozen", action="store_true")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    frozen, problems = frozen_check()                        # BEFORE anything is computed
    notes = []
    if problems:
        for p in problems:
            print("FROZEN CHECK:", p)
        if not a.allow_unfrozen:
            raise SystemExit("REFUSED: the frozen analysis / prereg / seeds / templates do not match the freeze (use --allow-unfrozen only for a non-confirmatory look)")
        notes.append("NON-CONFIRMATORY: frozen check failed: " + "; ".join(problems))
    else:
        notes.append(f"Frozen analysis hashes: unchanged (frozen {frozen.get('frozen_at')}).")
    from ec import sinha as S
    mod = S.paper_module(S.fetch_paper(a.paper_dir))
    Mm, Rm = load_batch(a.out)
    integrity = verify_and_regrade(Mm, Rm, mod, out=a.out)
    recs = Rm
    if sorted(recs) != sorted(ARMS):
        raise SystemExit(f"REFUSED: arms {sorted(recs)} are not the six registered arms")
    res = analyze_records(recs, Mm["decoding"])
    md = report(res, Mm, integrity, notes)
    out = Path(a.results); out.mkdir(parents=True, exist_ok=True)
    tag = Mm["decoding"]
    (out / f"contagion_results_{tag}.md").write_text(md, encoding="utf-8")
    (out / f"contagion_results_{tag}.json").write_text(json.dumps({"manifest": Mm, "result": res, "problems": integrity, "notes": notes}, indent=1, default=float), encoding="utf-8")
    print(md)
    if integrity:
        print(f"{len(integrity)} INTEGRITY PROBLEMS - results are not valid")
        sys.exit(2)


if __name__ == "__main__":
    main()
