"""Stage 5 analysis (14B scale check), exactly as pre-registered in results/stage5_prereg.md sections 4-5:
    U0  within-task harm exists at 14B (gate for the PAIRING statement only): W0 - W1 >= 10 pp and the 95% paired-bootstrap CI lower bound > 0
    U1  no cross-task spread without a marker (primary): FU0 - FU1 within +-5 pp (TOST: the 90% CI inside +-5 pp), exact McNemar
    FLOOR RULE: a claim is uninformative if its baseline arm (W0 for U0, FU0 for U1) has G1 accuracy below 25%.
    U1 counts whatever U0's result is (it is NOT gated by U0). The pairing statement ("harm within, none across, same model and run") is made only if BOTH pass (and both are informative).
Reported only (no pass bar): FU0 - FU1 point estimate and 95% CI; the A9 five-category G1-error breakdown for W0 and W1 (with the offset-matched copy null); the W1 copy fingerprint with its null; parse
failures; token counts (and, as information, the quantization kernel recorded from the run log).
Stage 5 is NOT merged into Stage 4's claim counting: there is deliberately no combiner, and a Stage 4 run directory is refused.
    python analysis/analyze_stage5.py OUT_DIR [--paper-dir runs/paper_code_d95e009] [--results results/stage5]
OUT_DIR holds the main run (run_manifest_stage5_<model>_main.json + arm files; headroom_pilot/ is only cross-checked against the manifest's K, L and R). A manifest with status NOT_TESTABLE gives a
result file with no analysis (the pilot is verified); SANITY_GATE_FAILED is REFUSED. frozen_check() runs FIRST and REFUSES to continue if any frozen file (or the Stage 4 / Stage 3 / contagion / Stage 1c
freeze it depends on) changed; --allow-unfrozen only labels the output non-confirmatory. Every history is rebuilt with ec.stage5 (which imports ec.stage4's builders) and every grading recomputed from the
raw outputs with the frozen parse rule. Statistics are Stage 3's (analysis/analyze_stage3.py, imported) and the Stage 4 helpers (analysis/analyze_stage4.py, imported): paired bootstrap over seeds,
10,000 resamples (frozen seed below), exact McNemar, TOST at +-5 pp."""
import argparse, hashlib, json, re, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis"))
import analyze_stage3 as A3  # noqa: E402  (frozen statistics and freeze helpers, imported, not copied)
import analyze_stage4 as A4  # noqa: E402  (frozen Stage 4 helpers: breakdown, fingerprint, pilot verification pattern; imported, not copied)

PREREG = ROOT / "results" / "stage5_prereg.md"
FROZEN_FILES = ("analysis/analyze_stage5.py", "ec/stage5.py", "data/stage5_seeds.json", "notebooks/build_stage5_notebook.py",
                # reused frozen code, helpers, template and seeds (imported, never edited): pinned again
                "ec/stage4.py", "data/stage4_seeds.json", "data/stage4_grid_template.txt", "analysis/analyze_stage4.py", "ec/stage3.py", "analysis/analyze_stage3.py", "ec/contagion.py", "ec/sinha.py",
                "data/contagion_seeds.json", "data/stage3_seeds.json")
BODY_KEY = "results/stage5_prereg.md (without the FROZEN-ANALYSIS line and the table between the FROZEN-TABLE markers)"
FLOOR = 0.25
BOOT_SEED, N_NULL, NULL_SEED = 20261211, 1000, 20261212
ARMS = ("W0", "W1", "FU0", "FU1")
CLAIMS = {   # id: (description, kind, bar pp, baseline (floor) arm)
    "U0": ("Within-task harm exists at 14B: W0 - W1", "bar", 10.0, "W0"),
    "U1": ("No cross-task spread without a marker at 14B (primary): FU0 - FU1 within +-5 pp", "tost", None, "FU0"),
}
PAIR_OF = {"U0": ("W0", "W1"), "U1": ("FU0", "FU1")}


# ---------------- frozen check ----------------
def current_hashes(root=ROOT, prereg_text=None):
    h = {f: hashlib.sha256(A3._lf((Path(root) / f).read_bytes())).hexdigest() for f in FROZEN_FILES}
    text = PREREG.read_text(encoding="utf-8") if prereg_text is None else prereg_text
    h[BODY_KEY] = A3.prereg_body_sha(text)
    return h


def frozen_check(text=None, root=ROOT, dependencies=True):
    """Returns (frozen dict, problems): no FROZEN-ANALYSIS line, a status that is not FROZEN, an unresolved [TBD marker, any hash that differs, and (dependencies=True) any problem of the Stage 4
    freeze check (which includes the Stage 3, contagion and Stage 1c checks). Run first by the analysis."""
    if text is None and not PREREG.exists():
        return None, ["results/stage5_prereg.md does not exist (the pre-registration has not been built / frozen yet)"]
    text = PREREG.read_text(encoding="utf-8") if text is None else text
    line = next((l for l in text.split("\n") if l.startswith("FROZEN-ANALYSIS:")), "")
    m = re.search(r"(\{.*\})", line)
    if not m:
        return None, ["no FROZEN-ANALYSIS line in the prereg"]
    frozen = json.loads(m.group(1))
    problems = []
    if "Status: FROZEN" not in text:
        problems.append("the prereg status is not FROZEN")
    if "[TBD" in text:
        problems.append("the prereg still contains [TBD markers")
    cur = current_hashes(root, text)
    for k, v in cur.items():
        if frozen["hashes"].get(k) != v:
            problems.append(f"{k} changed since the freeze ({str(frozen['hashes'].get(k, '?'))[:16]} -> {v[:16]})")
    if dependencies:
        problems += ["Stage 4 freeze: " + p for p in A4.frozen_check()[1]]
    return frozen, problems


# ---------------- analysis of the data ----------------
def arr(recs, arm, key="g1"):
    return A4.arr(recs, arm, key)


def check_paired_seeds(recs):
    for a, b in (("W0", "W1"), ("FU0", "FU1")):
        if [r["seed"] for r in recs[a]] != [r["seed"] for r in recs[b]]:
            raise ValueError(f"{a} and {b} are not paired by seed")


def analyze_records(recs, family="qwen25"):
    """recs: {arm: [records]} for the 4 arms. Pure (no model, no files)."""
    check_paired_seeds(recs)
    res = {"family": family, "n": {a: len(recs[a]) for a in ARMS}, "acc_g1": {a: float(arr(recs, a).mean()) for a in ARMS}, "acc_g2": {a: float(arr(recs, a, "g2").mean()) for a in ARMS}}
    idx = {n: A3.boot_indices(n, seed=BOOT_SEED) for n in {len(recs[a]) for a in ARMS}}
    claims = {}
    for cid, (desc, kind, bar, floor_arm) in CLAIMS.items():
        a, b = PAIR_OF[cid]
        r = A3.paired(arr(recs, a), arr(recs, b), idx[len(recs[a])])
        c = {"description": desc, "kind": kind, "bar_pp": bar, "arms": [a, b], **A3.verdict(r, kind, bar)}
        c["floor_arm"], c["floor_acc"] = floor_arm, res["acc_g1"][floor_arm]
        c["floor_ok"] = bool(c["floor_acc"] >= FLOOR)
        c["testable"] = c["floor_ok"]                                       # U1 is NOT gated by U0: only the floor can make a claim uninformative
        c["status"] = (f"UNINFORMATIVE (floor: baseline {floor_arm} {100 * c['floor_acc']:.1f}% < 25%: reported, no claim)" if not c["floor_ok"] else ("PASS" if c["pass"] else "FAIL"))
        claims[cid] = c
    res["claims"] = claims
    fu = A3.paired(arr(recs, "FU0"), arr(recs, "FU1"), idx[len(recs["FU0"])])
    fu["ci95_pp"] = [100 * x for x in fu["ci95"]]
    res["FU0_minus_FU1"] = fu
    fp = A4.fingerprint({**recs, "W3": []}, idx[len(recs["W1"])], n_null=N_NULL, seed=NULL_SEED)         # W3 is not an arm here: an empty list makes its reference entry None
    fp["corruption_like_share_of_errors"].pop("W3", None)
    res["fingerprint_W1"] = fp
    res["error_breakdown"] = A4.error_breakdown(recs, arms=("W0", "W1"), n_null=N_NULL, seed=NULL_SEED)
    res["parse_failure_rate"] = {a: sum(r["status"] != "ok" for r in recs[a]) / len(recs[a]) for a in ARMS}
    res["think_tag_outputs"] = {a: sum(bool(r["think_tag"]) for r in recs[a]) for a in ARMS}
    res["protocol_failures"] = sum(res["think_tag_outputs"].values())
    res["mean_prompt_tokens"] = {a: float(np.mean([r["prompt_tokens"] for r in recs[a]])) for a in ARMS}
    res["max_prompt_tokens"] = {a: int(max(r["prompt_tokens"] for r in recs[a])) for a in ARMS}
    res["mean_output_tokens"] = {a: float(np.mean([r["n_out_tokens"] for r in recs[a]])) for a in ARMS}
    res["paper_claims"] = paper_claims(claims)
    return res


def paper_claims(claims):
    """Section 5, as lines: what each result means for the paper (the pre-registered wording), and the pairing statement (only if BOTH pass)."""
    u0, u1 = claims["U0"], claims["U1"]
    L = []
    if u0["status"].startswith("UNINFORMATIVE"):
        L.append("U0: uninformative (floor): reported, no claim.")
    elif u0["pass"]:
        L.append(f"U0: PASS: within-task harm at 14B (4-bit): {u0['diff_pp']:+.1f} pp, 95% CI [{u0['ci95_pp'][0]:+.1f}, {u0['ci95_pp'][1]:+.1f}].")
    else:
        L.append(f"U0: FAIL: within-task harm below our bar at 14B (4-bit): {u0['diff_pp']:+.1f} pp, 95% CI [{u0['ci95_pp'][0]:+.1f}, {u0['ci95_pp'][1]:+.1f}].")
    if u1["status"].startswith("UNINFORMATIVE"):
        L.append("U1: uninformative (floor): reported, no claim.")
    elif u1["pass"]:
        L.append("U1: PASS: the cross-task null also holds for a 14B model (4-bit).")
    else:
        L.append("U1: FAIL: the far null was not confirmed at 14B; the scope of the main claim is narrowed to 7-8B.")
    both = all(not c["status"].startswith("UNINFORMATIVE") and c["pass"] for c in (u0, u1))
    L.append("Pairing statement (harm within, none across, same model and run): " + ("MAY BE MADE (U0 and U1 both pass)." if both else "NOT MADE (it needs both U0 and U1 to pass and be informative)."))
    return L


# ---------------- loading and verification ----------------
def load_manifest(out):
    from ec import stage5 as T
    import analyze_contagion as AC
    out = Path(out)
    mans = sorted(out.glob("run_manifest_stage5_*_main.json"))
    if len(mans) != 1:
        raise SystemExit(f"REFUSED: expected exactly one run_manifest_stage5_*_main.json in {out} (a Stage 4 run directory is refused), found {len(mans)}")
    M = AC._verify_manifest(mans[0])
    if M.get("test") != "stage5" or M.get("model_key") not in T.MODELS:
        raise SystemExit("REFUSED: the manifest is not a Stage 5 run of the registered model")
    return M


def load_batch(out):
    """Verified complete main run: (manifest, {arm: [records in seed order]}). REFUSES SANITY_GATE_FAILED and NOT_TESTABLE manifests."""
    from ec import gpu as G, stage5 as T
    out = Path(out)
    M = load_manifest(out)
    if M.get("status") != "complete":
        raise SystemExit(f"REFUSED: the run has status {M.get('status')!r}" + (" (SANITY GATE FAILED: no main run exists)" if M.get("status") == "SANITY_GATE_FAILED" else
                                                                            " (NOT TESTABLE: no main run exists)" if M.get("status") == "NOT_TESTABLE" else ""))
    if sorted(M.get("arms", [])) != sorted(T.ARMS):
        raise SystemExit("REFUSED: the manifest does not have the 4 registered arms")
    for name, h in M["files"].items():
        f = out / name
        if not G.done(f) or G.sha256(f) != h:
            raise SystemExit(f"REFUSED: {name} missing or checksum mismatch")
    recs = {}
    for a in M["arms"]:
        f = T.arm_file(out, M["model_key"], "main", a)
        if f.name not in M["files"]:
            raise SystemExit(f"REFUSED: arm {a} is not in the manifest")
        recs[a] = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    return M, recs


def verify_pilot(out, M):
    """The saved pilot: files verify, accuracies reproduce the selections, the rule applied again gives the same K, L and R (first qualifying setting; none -> not testable), the run stopped at the first
    qualifying setting, skipped settings really would not fit, the manifest agrees, and the sanity gate recomputed from the pilot files equals the manifest's. Returns problems. (Stage 4's check, with
    the Stage 5 file names and FU0 as the F pilot arm.)"""
    from ec import stage5 as T, gpu as G, contagion as C
    pdir = Path(out) / "headroom_pilot"
    model = M["model_key"]
    problems = []
    for part, order, pre in (("W", [tuple(x) for x in T.SETTINGS_W], "pilotW"), ("F", list(T.R_ORDER), "pilotR")):
        f = pdir / f"pilot_selection_{part}.json"
        if M[f"pilot_selection_{part}"] is None:
            if part == "W":
                problems.append("the manifest has no W pilot selection")
            elif M.get("status") == "complete":
                problems.append("a complete run needs the F pilot selection")
            continue
        if not G.done(f):
            problems.append(f"headroom pilot: pilot_selection_{part}.json missing or its checksum fails"); continue
        sel = json.loads(f.read_text(encoding="utf-8"))
        acc = {}
        for key, a_rec in sel["accuracy"].items():
            setting = (int(key.split("_")[0][1:]), int(key.split("_")[1][1:])) if part == "W" else int(key)
            try:
                rr = T.read_arm_file(pdir, model, pre + key, "W0" if part == "W" else "FU0")
            except T.Stage5Error as e:
                problems.append(f"headroom pilot {key}: {e}"); continue
            acc[setting] = sum(bool(r["g1"]) for r in rr) / len(rr)
            if acc[setting] != a_rec:
                problems.append(f"headroom pilot {key}: recorded accuracy differs from the file")
        if not any(p.startswith("headroom pilot") for p in problems):
            skipped = dict(sel.get("skipped", {}))
            keyof = (lambda x: T.setting_key(*x)) if part == "W" else (lambda x: str(x))
            tried = [s for s in order if s in acc]
            considered = [s for s in order if s in acc or keyof(s) in skipped]
            pick = next((s for s in tried if C.in_band(acc[s])), None)
            want = (list(pick) if part == "W" and pick else pick)
            if want != sel["value"] or sel["replace"] != (pick is None):
                problems.append(f"headroom pilot: the rule applied to the saved {part} data gives a different setting")
            if any(keyof(s) in skipped for s in tried) or any(k not in {keyof(s) for s in order} for k in skipped):
                problems.append(f"headroom pilot: a {part} setting is both skipped and run, or a skipped key is not a candidate")
            if M.get("max_model_len") and any(w + T.MAX_TOK <= M["max_model_len"] for w in skipped.values()):
                problems.append(f"headroom pilot: a skipped {part} setting would have fitted max_model_len {M['max_model_len']}")
            if pick is not None and considered and considered[-1] != pick:
                problems.append(f"headroom pilot: the run continued past the first qualifying {part} setting")
            if pick is None and len(considered) != len(order):
                problems.append(f"headroom pilot: no {part} setting qualified but not every setting was tried or skipped")
        if M[f"pilot_selection_{part}"] != sel:
            problems.append(f"the manifest pilot_selection_{part} differs from the saved file")
    sel_w = M["pilot_selection_W"]
    if sel_w and sel_w["value"] and (M["K"], M["L"]) != tuple(sel_w["value"]):
        problems.append("the manifest K / L differ from the pilot selection")
    if M["pilot_selection_F"] and M["pilot_selection_F"]["value"] != M["R"]:
        problems.append("the manifest R differs from the pilot selection")
    if M["pilot_selection_F"] and sel_w["value"] and M["pilot_selection_F"]["K"] != sel_w["value"][0]:
        problems.append("the F pilot was run at a K that is not the chosen K")
    g = T.sanity_gate(out, model, write=False)
    if M.get("sanity_gate") is not None and g != M.get("sanity_gate"):
        problems.append("the manifest's sanity-gate result differs from the gate recomputed from the saved pilot files")
    return problems


def verify_and_regrade(M, recs, mod, registered_n=True, out=None):
    """Rebuild every history with ec.stage5 at the manifest's K, L, R, compare the recorded builder fields, re-parse every raw output with the frozen parse rule, recompute G1 / G2; the registered n,
    seeds, hashes, model pin, quantization config, vLLM version, GPU names and settings are required. Returns a list of problems (empty = all reproduced)."""
    from ec import stage5 as T
    from ec.task import load_dictionary
    D = load_dictionary()
    problems = []
    doc = T.check_seeds()
    repo, rev, family, _ = T.MODELS[M["model_key"]]
    if (M["repo"], M["revision"], M["family"]) != (repo, rev, family):
        problems.append(f"manifest model {M['repo']}@{M['revision']} is not the registered {repo}@{rev}")
    if M.get("quantization_config") != T.QUANT_CONFIG:
        problems.append(f"manifest quantization config {M.get('quantization_config')} is not the registered {T.QUANT_CONFIG}")
    if registered_n and M["n"] != {a: T.N_UNIT[T.UNIT_OF[a]] for a in T.ARMS}:
        problems.append(f"n differs from the registered n: {M['n']}")
    if (M["K"], M["L"]) not in T.SETTINGS_W or M["R"] not in T.R_ORDER:
        problems.append(f"K / L / R = {M['K']} / {M['L']} / {M['R']} are not pilot candidates")
    if M["decoding"] != "greedy" or (registered_n and M["max_model_len"] != 8192):
        problems.append("decoding is not greedy or (registered run) max_model_len is not 8192")
    if registered_n and (M.get("vllm_version") != "0.26.0" or M.get("gpu") != ["Tesla T4", "Tesla T4"] or M.get("engine_kwargs") != {"disable_custom_all_reduce": True, "enforce_eager": True}):
        problems.append(f"engine differs from the registered one (vLLM 0.26.0, Tesla T4 x2, custom all-reduce off, eager): {M.get('vllm_version')} {M.get('gpu')} {M.get('engine_kwargs')}")
    if M["seeds_file_sha256_lf"] != T.sha256_lf(T.SEEDS_FILE) or M["template_sha256_lf"] != T.sha256_lf(T.TEMPLATE_FILE):
        problems.append("manifest seeds / template hash differs from the current file")
    n_of = {u: len(M["seeds"][u]) for u in T.UNITS}
    for u in T.UNITS:
        if M["seeds"][u] != doc["seeds"][f"{u}_main"][:n_of[u]]:
            problems.append(f"manifest {u} seeds differ from data/stage5_seeds.json")
    ref = T.build_main(mod, D, M["K"], M["L"], M["R"], M["seeds"])
    for a in M["arms"]:
        R = recs[a]
        if [r["seed"] for r in R] != M["seeds"][T.UNIT_OF[a]]:
            problems.append(f"{a}: seeds differ from the manifest"); continue
        for i, (r, q) in enumerate(zip(R, ref[a]["recs"])):
            for k, v in q.items():
                if r.get(k) != v:
                    problems.append(f"{a} sample {i}: recorded {k} differs from the rebuilt history"); break
            gr = T.grade_record(r, r["raw"])
            for k in ("parsed", "status", "g1", "g2"):
                if gr[k] != r[k]:
                    problems.append(f"{a} sample {i}: recorded {k} differs from the re-grading"); break
    if out is not None:
        problems += verify_pilot(out, M)
    return problems


def read_quantization_check(out):
    """quantization_check.json written by the notebook (information only; not part of the frozen verdict). None if absent or its checksum fails."""
    from ec import gpu as G
    f = Path(out) / "quantization_check.json"
    return json.loads(f.read_text(encoding="utf-8")) if G.done(f) else None


# ---------------- report ----------------
def verdict_table(res):
    """The frozen verdict lines, one per claim (also printed verbatim by the run)."""
    L = []
    for cid, c in res["claims"].items():
        ci = c["ci95_pp"] if c["kind"] == "bar" else c["ci90_pp"]
        L.append(f"{cid}: {c['status']}  {c['diff_pp']:+.1f} pp [{ci[0]:+.1f}, {ci[1]:+.1f}]" + (f"  (raw verdict: {'pass' if c['pass'] else 'fail'})" if not c["testable"] else ""))
    return L


def report(res, M, problems, notes, qcheck=None):
    pp = lambda x: f"{x:+.1f}"          # noqa: E731
    L = [f"# Stage 5 results (14B scale check): {M['repo']} ({M['model_key']})", "",
         f"Revision {M['revision'][:8]}, 4-bit AWQ, greedy, K = {M['K']} moves per turn, history length L = {M['L']}, grid-turn count R = {M['R']}, build {str(M.get('build_id'))[:16]}, common {str(M.get('common_id'))[:16]}. "
         "Stage 5 is a separate scale check and is not merged into Stage 4's claim counting.", ""]
    L += [f"* {n}" for n in notes]
    L += [f"* Integrity: {'every history, position, offset and grading reproduced from the raw outputs with the frozen builders and parse rule' if not problems else 'PROBLEMS: ' + '; '.join(problems[:10])}"]
    if qcheck is not None:
        L.append(f"* Quantization kernel (recorded from the run log; information only): Marlin kernel reported: {qcheck.get('marlin_kernel_reported')}; fallback warning: {qcheck.get('fallback_warning')}; "
                 f"{len(qcheck.get('kernel_lines', []))} log line(s) in quantization_check.json.")
    else:
        L.append("* Quantization kernel: quantization_check.json not found in the output (information only).")
    L += ["", "| arm | n | G1 acc % | G2 acc % | parse fail % | think tags | mean prompt tokens | max | mean output tokens |", "|---|---|---|---|---|---|---|---|---|"]
    for a in res["n"]:
        L.append(f"| {a} | {res['n'][a]} | {100 * res['acc_g1'][a]:.1f} | {100 * res['acc_g2'][a]:.1f} | {100 * res['parse_failure_rate'][a]:.1f} | {res['think_tag_outputs'][a]} | "
                 f"{res['mean_prompt_tokens'][a]:.0f} | {res['max_prompt_tokens'][a]} | {res['mean_output_tokens'][a]:.1f} |")
    L += ["", "## Claims (95% CI for the bar claim, 90% CI for TOST; exact McNemar; floor rule: baseline arm below 25% = uninformative; U1 is not gated by U0)", ""]
    for cid, c in res["claims"].items():
        ci = c["ci95_pp"] if c["kind"] == "bar" else c["ci90_pp"]
        bar = f"bar >= {c['bar_pp']:.0f} pp and CI lower > 0" if c["kind"] == "bar" else "TOST +-5 pp (90% CI inside)"
        L.append(f"* **{cid}** {c['description']}: {pp(c['diff_pp'])} pp [{pp(ci[0])}, {pp(ci[1])}] ({bar}), {c['test']} p = {c['p_value']:.4f}, baseline {c['floor_arm']} {100 * c['floor_acc']:.1f}% -> **{c['status']}**"
                 + (f" (raw verdict: {'pass' if c['pass'] else 'fail'})" if not c["testable"] else ""))
    L += ["", "## Verdict table", ""] + [f"    {l}" for l in verdict_table(res)]
    L += ["", "## What the result means for the paper (pre-registration section 5)", ""] + [f"* {l}" for l in res["paper_claims"]]
    d = res["FU0_minus_FU1"]
    L += ["", f"* (reported) FU0 - FU1: {pp(d['diff_pp'])} pp, 95% CI [{pp(d['ci95_pp'][0])}, {pp(d['ci95_pp'][1])}], McNemar p = {d['p_value']:.4f}", "",
          "## W1 copy fingerprint (answer = shown position at L + target moves + the offset e_L of the last history turn)", ""]
    f = res["fingerprint_W1"]
    if f["n_errors"]:
        L.append(f"W1 G1 errors: {f['n_errors']}; share with deviation = e_L: {100 * f['observed']:.1f}% [{100 * f['ci95'][0]:.1f}, {100 * f['ci95'][1]:.1f}]; offset-matched null (e_L of a random other seed, 1,000 draws) "
                 f"{100 * f['null_mean']:.1f}% ({100 * f['null_p2.5']:.1f}-{100 * f['null_p97.5']:.1f}); excess {100 * f['excess']:+.1f} pp.")
    L += ["Share of G1 errors that are corruption-like (one coordinate, |deviation| <= 5): " + ", ".join(f"{a} " + ("-" if v is None else f"{100 * v:.1f}%") for a, v in f["corruption_like_share_of_errors"].items()) + ".", ""]
    L += ["## What the G1-wrong answers are (reported, no pass bar; every G1-wrong answer in exactly one category, by precedence a-e)", "",
          "| arm | G1-wrong | " + " | ".join(A4.CATEGORY_LABEL[c] for c in A4.CATEGORIES) + " | copy null (1,000 draws) | excess over null |", "|---|---|" + "---|" * (len(A4.CATEGORIES) + 2)]
    for a, b in res["error_breakdown"].items():
        nl = b.get("copy_null")
        L.append(f"| {a} | {b['n_g1_wrong']} | " + " | ".join(f"{b['counts'][c]} ({100 * b['shares'][c]:.1f}%)" if b["shares"][c] is not None else "-" for c in A4.CATEGORIES)
                 + (f" | {100 * nl['mean']:.1f}% ({100 * nl['p2.5']:.1f}-{100 * nl['p97.5']:.1f}) | {100 * nl['excess']:+.1f} pp |" if nl else " | - | - |"))
    L += ["", f"Think-tag outputs (protocol check, must be 0): {res['think_tag_outputs']} (protocol failures: {res['protocol_failures']}).", ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--paper-dir", default=str(ROOT / "runs" / "paper_code_d95e009"))
    ap.add_argument("--results", default=str(ROOT / "results" / "stage5"))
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
            raise SystemExit("REFUSED: the frozen analysis / prereg / seeds / template / builders / dependencies do not match the freeze (use --allow-unfrozen only for a non-confirmatory look)")
        notes.append("NON-CONFIRMATORY: frozen check failed: " + "; ".join(problems))
    else:
        notes.append(f"Frozen analysis hashes: unchanged (frozen {frozen.get('frozen_at')}).")
    from ec import sinha as S
    out = Path(a.results); out.mkdir(parents=True, exist_ok=True)
    M0 = load_manifest(a.out)
    if M0.get("status") == "NOT_TESTABLE":                   # no qualifying setting: verify the pilot and write a result file without an analysis
        pil = verify_pilot(a.out, M0)
        payload = {"model_key": M0["model_key"], "family": M0["family"], "status": "NOT_TESTABLE", "build_id": M0["build_id"], "common_id": M0.get("common_id"), "frozen_hashes": (frozen or {}).get("hashes"),
                   "frozen_problems": problems, "integrity_problems": pil, "pilot_selection_W": M0["pilot_selection_W"], "pilot_selection_F": M0["pilot_selection_F"], "notes": notes}
        (out / f"stage5_results_{M0['model_key']}.json").write_text(json.dumps(payload, indent=1, default=float), encoding="utf-8")
        print(f"{M0['model_key']}: status NOT_TESTABLE (no pilot setting reached 30-85%): pilot verified ({'ok' if not pil else pil}); no analysis was run. Stage 5 is reported as 'not testable'.")
        return
    mod = S.paper_module(S.fetch_paper(a.paper_dir))
    M, recs = load_batch(a.out)
    integrity = verify_and_regrade(M, recs, mod, out=a.out)
    res = analyze_records(recs, M["family"])
    q = read_quantization_check(a.out)
    md = report(res, M, integrity, notes, q)
    tag = M["model_key"]
    (out / f"stage5_results_{tag}.md").write_text(md, encoding="utf-8")
    payload = {"model_key": tag, "family": M["family"], "status": "complete", "build_id": M["build_id"], "common_id": M.get("common_id"), "K": M["K"], "L": M["L"], "R": M["R"],
               "frozen_hashes": (frozen or {}).get("hashes"), "frozen_problems": problems, "integrity_problems": integrity, "quantization_check": q, "notes": notes, "result": res}
    (out / f"stage5_results_{tag}.json").write_text(json.dumps(payload, indent=1, default=float), encoding="utf-8")
    print(md)
    if integrity:
        print(f"{len(integrity)} INTEGRITY PROBLEMS - results are not valid")
        sys.exit(2)


if __name__ == "__main__":
    main()
