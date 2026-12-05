"""Stage 4 analysis for ONE model, exactly as pre-registered in results/stage4_prereg.md (T0, T1, T1b, T2, T3, the T0 gate, the 25% floor rule, and the reported-only items:
marker interaction, FU0 - FM0, the W1 copy fingerprint, error-offset shapes, parse failures, token counts).
    python analysis/analyze_stage4.py OUT_DIR [--paper-dir runs/paper_code_d95e009] [--results results/stage4]
OUT_DIR holds one model's main run (run_manifest_stage4_<model>_main.json + arm files; the headroom pilot sits in OUT_DIR/headroom_pilot, never enters the analysis and is only
cross-checked against the manifest's K, L and R). A manifest with status REPLACE_MODEL gives a result file with no analysis (the model was replaced; its pilot is verified); a manifest
with status SANITY_GATE_FAILED is REFUSED. frozen_check() runs FIRST and REFUSES to continue if any frozen file (or the Stage 3 / contagion / Stage 1c freeze it depends on)
changed; --allow-unfrozen only labels the output non-confirmatory. Every history is rebuilt with ec.stage4 and every grading recomputed from the raw outputs with the frozen parse rule.
Statistics are Stage 3's (imported from analysis/analyze_stage3.py): paired bootstrap over seeds, 10,000 resamples, 95% CI for bar claims, 90% CI for TOST (+-5 pp), exact McNemar.
A bar claim passes if the difference is >= the bar and the 95% CI lower bound is > 0. FLOOR RULE: a claim is uninformative for a model if its baseline arm (W0 for T0 / T1 / T1b,
FM0 for T2, FU0 for T3) has G1 accuracy below 25%."""
import argparse, hashlib, json, re, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis"))
import analyze_stage3 as A3  # noqa: E402  (frozen Stage 3 statistics and freeze helpers, imported, not copied)

PREREG = ROOT / "results" / "stage4_prereg.md"
FROZEN_FILES = ("analysis/analyze_stage4.py", "analysis/combine_stage4.py", "ec/stage4.py", "data/stage4_seeds.json", "data/stage4_grid_template.txt", "notebooks/build_stage4_notebook.py",
                # reused frozen code, helpers and seeds (imported, never edited): pinned again
                "ec/stage3.py", "analysis/analyze_stage3.py", "ec/contagion.py", "ec/sinha.py", "data/contagion_seeds.json", "data/stage3_seeds.json")
BODY_KEY = "results/stage4_prereg.md (without the FROZEN-ANALYSIS line and the table between the FROZEN-TABLE markers)"
FLOOR = 0.25
BOOT_SEED, N_NULL, NULL_SEED = 20261207, 1000, 20261208
CLAIMS = {   # id: (description, kind, bar pp, gated by T0, floor (baseline) arm)
    "T0": ("Self-conditioning exists on the grid walk (gate): W0 - W1", "bar", 10.0, False, "W0"),
    "T1": ("Clean recent positions do not remove the drop: W0 - W3", "bar", 5.0, True, "W0"),
    "T1b": ("...and barely reduce it (secondary): W3 - W1 within +-5 pp", "tost", None, True, "W0"),
    "T2": ("Far contagion is null, with a marker: FM0 - FM1 within +-5 pp", "tost", None, False, "FM0"),
    "T3": ("Far contagion is null, without a marker: FU0 - FU1 within +-5 pp", "tost", None, False, "FU0"),
}
PAIR_OF = {"T0": ("W0", "W1"), "T1": ("W0", "W3"), "T1b": ("W3", "W1"), "T2": ("FM0", "FM1"), "T3": ("FU0", "FU1")}


# ---------------- frozen check ----------------
def current_hashes(root=ROOT, prereg_text=None):
    h = {f: hashlib.sha256(A3._lf((Path(root) / f).read_bytes())).hexdigest() for f in FROZEN_FILES}
    text = PREREG.read_text(encoding="utf-8") if prereg_text is None else prereg_text
    h[BODY_KEY] = A3.prereg_body_sha(text)
    return h


def frozen_check(text=None, root=ROOT, dependencies=True):
    """Returns (frozen dict, problems): no FROZEN-ANALYSIS line, a status that is not FROZEN, an unresolved [TBD marker, any hash that differs, and (dependencies=True) any problem
    of the Stage 3 freeze check (which includes the contagion and Stage 1c checks). Both analysis scripts call this first."""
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
        problems += ["Stage 3 freeze: " + p for p in A3.frozen_check()[1]]
    return frozen, problems


# ---------------- statistics ----------------
def arr(recs, arm, key="g1"):
    return np.array([bool(r[key]) for r in recs[arm]], float)


def boot_mean(x, idx):
    """Mean and 95% percentile CI of an arbitrary per-seed array under the paired bootstrap (resampling seeds)."""
    x = np.asarray(x, float)
    dv = x[idx].mean(axis=1)
    return {"estimate": float(x.mean()), "estimate_pp": 100 * float(x.mean()), "ci95": [float(np.percentile(dv, 2.5)), float(np.percentile(dv, 97.5))],
            "ci95_pp": [100 * float(np.percentile(dv, 2.5)), 100 * float(np.percentile(dv, 97.5))]}


def deviation(r):
    """parsed - G1 target (shown_prev + target moves) as (dx, dy), or None for parse failures."""
    from ec import stage4 as T
    if r.get("parsed") is None:
        return None
    t = T.apply_moves(tuple(r["shown_prev"]), [tuple(m) for m in r["target_moves"]])
    return (r["parsed"][0] - t[0], r["parsed"][1] - t[1])


def corruption_like(dev):
    """A deviation that looks like a transient corruption: exactly one non-zero coordinate, magnitude 1..5."""
    return dev is not None and (dev[0] == 0) != (dev[1] == 0) and max(abs(dev[0]), abs(dev[1])) <= 5


def offset_shape(R):
    """Wrong parsed answers' deviation from the G1-correct answer: share with one non-zero coordinate, share corruption-like (|.| <= 5), median Manhattan distance."""
    devs = [deviation(r) for r in R if r.get("parsed") is not None and not r["g1"]]
    if not devs:
        return {"n_wrong_parsed": 0}
    man = np.array([abs(d[0]) + abs(d[1]) for d in devs])
    return {"n_wrong_parsed": len(devs), "share_one_coordinate": float(np.mean([(d[0] == 0) != (d[1] == 0) for d in devs])), "share_corruption_like": float(np.mean([corruption_like(d) for d in devs])),
            "median_manhattan": float(np.median(man)), "share_manhattan_le_1": float((man <= 1).mean()), "share_manhattan_gt_10": float((man > 10).mean())}


def fingerprint(recs, idx, n_null=N_NULL, seed=NULL_SEED):
    """W1 copy fingerprint: among W1 G1 errors, the share whose answer is the shown position at L + the target moves with an extra offset EQUAL to the corruption the model last saw
    (the offset e_L of the last history turn): answer == shown_prev + moves + e_L. Offset-matched null: the same test with the last offset of a randomly drawn OTHER seed (same offset
    distribution), 1,000 draws. Also reported: the share of G1 errors that are corruption-like (one coordinate, |.| <= 5) in W0, W1 and W3 (W0 / W3 as references)."""
    rng = np.random.default_rng(seed)
    R = recs["W1"]
    n = len(R)
    err = np.array([not r["g1"] for r in R])
    dev = [deviation(r) for r in R]
    last = [tuple(r["last_offset"]) for r in R]
    obs = np.array([float(d is not None and d == last[i]) for i, d in enumerate(dev)])
    den = err.astype(float)
    row = {"n_errors": int(den.sum())}
    if den.sum() > 0:
        pt = float((obs * den).sum() / den.sum())
        bs = (obs * den)[idx].sum(1) / np.maximum(den[idx].sum(1), 1)
        ex = np.flatnonzero(err)
        nul = np.zeros(n_null)
        for k in range(n_null):
            other = rng.integers(0, n, len(ex))
            nul[k] = np.mean([dev[i] is not None and dev[i] == last[j] for i, j in zip(ex, other)])
        row.update({"observed": pt, "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                    "null_mean": float(nul.mean()), "null_p2.5": float(np.percentile(nul, 2.5)), "null_p97.5": float(np.percentile(nul, 97.5)), "excess": pt - float(nul.mean())})
    row["corruption_like_share_of_errors"] = {a: (float(np.mean([corruption_like(deviation(r)) for r in recs[a] if not r["g1"]])) if any(not r["g1"] for r in recs[a]) else None) for a in ("W0", "W1", "W3")}
    return row


CATEGORIES = ("g2_correct", "no_move_applied", "copy_fingerprint", "other_parse_valid", "parse_failure")
CATEGORY_LABEL = {"g2_correct": "(a) G2-correct (the model recomputed the true position)", "no_move_applied": "(b) no move applied (answer = the shown position)",
                  "copy_fingerprint": "(c) copy fingerprint (answer = shown + moves + the last corruption offset)", "other_parse_valid": "(d) other parse-valid answer", "parse_failure": "(e) parse failure"}


def categorize(r, last_offset=None):
    """The category of ONE G1-wrong record, by precedence: (e) parse failure if the answer did not parse; else (a) G2-correct; else (b) the answer equals the shown position (no move applied);
    else (c) the deviation from the G1 target equals the last corruption offset (last_offset, default the record's own); else (d). Exactly one category."""
    if r.get("parsed") is None:
        return "parse_failure"
    if r["g2"]:
        return "g2_correct"
    if list(r["parsed"]) == list(r["shown_prev"]):
        return "no_move_applied"
    lo = tuple(r["last_offset"]) if last_offset is None else tuple(last_offset)
    dev = deviation(r)
    if lo != (0, 0) and dev == lo:
        return "copy_fingerprint"
    return "other_parse_valid"


def error_breakdown(recs, arms=("W0", "W1", "W3"), n_null=N_NULL, seed=NULL_SEED):
    """Reported (no pass bar): per arm, every G1-wrong answer in exactly one category (see categorize), counts and shares, plus the 1,000-draw offset-matched null for category (c): the share of the
    arm's G1-wrong answers that would fall in (c) if the last corruption offset were that of a randomly drawn OTHER seed (same offset distribution; precedence (a), (b) respected)."""
    rng = np.random.default_rng(seed)
    out = {}
    for arm in arms:
        R = recs[arm]
        wrong = [r for r in R if not r["g1"]]
        cats = [categorize(r) for r in wrong]
        row = {"n_g1_wrong": len(wrong), "counts": {c: cats.count(c) for c in CATEGORIES}, "shares": {c: (cats.count(c) / len(wrong) if wrong else None) for c in CATEGORIES}}
        if wrong:
            last = np.array([r["last_offset"] for r in R])                         # (n, 2) over all seeds of the arm
            idx_wrong = np.array([i for i, r in enumerate(R) if not r["g1"]])
            dev = [deviation(R[i]) for i in idx_wrong]
            ok_dev = np.array([d is not None for d in dev])
            devarr = np.array([d if d is not None else (10 ** 6, 10 ** 6) for d in dev])
            base = np.array([c in ("other_parse_valid", "copy_fingerprint") for c in cats])            # only these can become (c): not (a), (b), (e)
            share = np.zeros(n_null)
            for k in range(n_null):
                other = rng.integers(0, len(R), len(idx_wrong))
                lo = last[other]
                hit = base & ok_dev & ((lo != 0).any(axis=1)) & (devarr == lo).all(axis=1)
                share[k] = hit.sum() / len(idx_wrong)
            obs = cats.count("copy_fingerprint") / len(wrong)
            row["copy_null"] = {"mean": float(share.mean()), "p2.5": float(np.percentile(share, 2.5)), "p97.5": float(np.percentile(share, 97.5)), "observed": obs, "excess": obs - float(share.mean())}
        out[arm] = row
    return out


# ---------------- analysis of one model's data ----------------
def check_paired_seeds(recs):
    for a, b in (("W0", "W1"), ("W0", "W3"), ("FM0", "FM1"), ("FM0", "FU0"), ("FM0", "FU1")):
        if [r["seed"] for r in recs[a]] != [r["seed"] for r in recs[b]]:
            raise ValueError(f"{a} and {b} are not paired by seed")


def analyze_records(recs, family):
    """recs: {arm: [records]} for the 7 arms. Pure (no model, no files)."""
    from ec import stage4 as T
    check_paired_seeds(recs)
    res = {"family": family, "n": {a: len(recs[a]) for a in T.ARMS}, "acc_g1": {a: float(arr(recs, a).mean()) for a in T.ARMS}, "acc_g2": {a: float(arr(recs, a, "g2").mean()) for a in T.ARMS}}
    idx = {n: A3.boot_indices(n, seed=BOOT_SEED) for n in {len(recs[a]) for a in T.ARMS}}
    claims = {}
    for cid, (desc, kind, bar, gated, floor_arm) in CLAIMS.items():
        a, b = PAIR_OF[cid]
        r = A3.paired(arr(recs, a), arr(recs, b), idx[len(recs[a])])
        claims[cid] = {"description": desc, "kind": kind, "bar_pp": bar, "arms": [a, b], **A3.verdict(r, kind, bar)}
    gate = claims["T0"]["pass"] and res["acc_g1"]["W0"] >= FLOOR
    for cid, (desc, kind, bar, gated, floor_arm) in CLAIMS.items():
        c = claims[cid]
        c["gated_by_T0"], c["floor_arm"], c["floor_acc"] = gated, floor_arm, res["acc_g1"][floor_arm]
        c["gate_ok"] = bool(claims["T0"]["pass"] or not gated)                  # the T0 gate passes if T0 passes (T0 itself is never gated)
        c["floor_ok"] = bool(res["acc_g1"][floor_arm] >= FLOOR)
        c["testable"] = bool(c["gate_ok"] and c["floor_ok"])                     # testable AND informative
        why = []
        if not c["gate_ok"]:
            why.append("T0 gate failed")
        if not c["floor_ok"]:
            why.append(f"floor: baseline {floor_arm} {100 * res['acc_g1'][floor_arm]:.1f}% < 25%")
        c["status"] = "UNINFORMATIVE (" + "; ".join(why) + ": reported, no claim)" if why else ("PASS" if c["pass"] else "FAIL")
    res["claims"], res["t0_gate_passed"] = claims, bool(claims["T0"]["pass"])
    d_u, d_m = arr(recs, "FU0") - arr(recs, "FU1"), arr(recs, "FM0") - arr(recs, "FM1")
    n = len(d_u)
    res["marker_interaction"] = boot_mean(d_u - d_m, idx[n])                       # (FU0 - FU1) - (FM0 - FM1)
    res["FU0_minus_FM0"] = A3.paired(arr(recs, "FU0"), arr(recs, "FM0"), idx[n])
    res["FU0_minus_FM0"]["ci95_pp"] = [100 * x for x in res["FU0_minus_FM0"]["ci95"]]
    res["fingerprint_W1"] = fingerprint(recs, idx[len(recs["W1"])])
    res["offset_shape"] = {a: offset_shape(recs[a]) for a in T.ARMS}
    res["error_breakdown"] = error_breakdown(recs)
    res["parse_failure_rate"] = {a: sum(r["status"] != "ok" for r in recs[a]) / len(recs[a]) for a in T.ARMS}
    res["think_tag_outputs"] = {a: sum(bool(r["think_tag"]) for r in recs[a]) for a in T.ARMS}
    res["protocol_failures"] = sum(res["think_tag_outputs"].values()) if family == "qwen3" else None
    res["mean_prompt_tokens"] = {a: float(np.mean([r["prompt_tokens"] for r in recs[a]])) for a in T.ARMS}
    res["max_prompt_tokens"] = {a: int(max(r["prompt_tokens"] for r in recs[a])) for a in T.ARMS}
    res["mean_corrupted_turns"] = {a: float(np.mean([r["n_corrupted"] for r in recs[a]])) for a in T.ARMS_W}
    return res


# ---------------- loading and verification ----------------
def load_manifest(out):
    from ec import stage4 as T
    import analyze_contagion as AC
    out = Path(out)
    mans = sorted(out.glob("run_manifest_stage4_*_main.json"))
    if len(mans) != 1:
        raise SystemExit(f"REFUSED: expected exactly one run_manifest_stage4_*_main.json in {out}, found {len(mans)}")
    M = AC._verify_manifest(mans[0])
    if M.get("test") != "stage4" or M.get("model_key") not in T.MODELS:
        raise SystemExit("REFUSED: the manifest is not a Stage 4 run of a registered model")
    return M


def load_batch(out):
    """Verified complete main run: (manifest, {arm: [records in seed order]}). REFUSES SANITY_GATE_FAILED and REPLACE_MODEL manifests."""
    from ec import gpu as G, stage4 as T
    out = Path(out)
    M = load_manifest(out)
    if M.get("status") != "complete":
        raise SystemExit(f"REFUSED: the run has status {M.get('status')!r}" + (" (SANITY GATE FAILED: no main run exists)" if M.get("status") == "SANITY_GATE_FAILED" else
                                                                            " (the model was REPLACED: no main run exists)" if M.get("status") == "REPLACE_MODEL" else ""))
    if sorted(M.get("arms", [])) != sorted(T.ARMS):
        raise SystemExit("REFUSED: the manifest does not have the 7 registered arms")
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
    """The saved pilot: files verify, accuracies reproduce the selections, the rule applied again gives the same K, L and R (first qualifying setting; none -> replace), the run stopped at the
    first qualifying setting, the manifest agrees, and the sanity gate recomputed from the pilot files equals the manifest's. Returns problems."""
    from ec import stage4 as T, gpu as G, contagion as C
    pdir = Path(out) / "headroom_pilot"
    model = M["model_key"]
    problems = []
    for part, tag, order, pre in (("W", "W", [tuple(x) for x in T.SETTINGS_W], "pilotW"), ("F", "F", list(T.R_ORDER), "pilotR")):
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
            batch = pre + (key if part == "W" else key)
            try:
                rr = T.read_arm_file(pdir, model, batch, "W0" if part == "W" else "FM0")
            except T.Stage4Error as e:
                problems.append(f"headroom pilot {key}: {e}"); continue
            acc[setting] = sum(bool(r["g1"]) for r in rr) / len(rr)
            if acc[setting] != a_rec:
                problems.append(f"headroom pilot {key}: recorded accuracy differs from the file")
        if not any(p.startswith("headroom pilot") for p in problems):
            skipped = dict(sel.get("skipped", {}))                  # amendment A12: a setting whose prompts exceed the context window is skipped = not qualifying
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
    """Rebuild every history with ec.stage4 at the manifest's K, L, R, compare the recorded builder fields, re-parse every raw output with the frozen parse rule, recompute G1 / G2;
    the registered n, seeds, hashes, revision and settings are required. Returns a list of problems (empty = all reproduced)."""
    from ec import stage4 as T
    from ec.task import load_dictionary
    D = load_dictionary()
    problems = []
    doc = T.check_seeds()
    repo, rev, family, _ = T.MODELS[M["model_key"]]
    if (M["repo"], M["revision"], M["family"]) != (repo, rev, family):
        problems.append(f"manifest model {M['repo']}@{M['revision']} is not the registered {repo}@{rev}")
    if registered_n and M["n"] != {a: T.N_UNIT[T.UNIT_OF[a]] for a in T.ARMS}:
        problems.append(f"n differs from the registered n: {M['n']}")
    if (M["K"], M["L"]) not in T.SETTINGS_W or M["R"] not in T.R_ORDER:
        problems.append(f"K / L / R = {M['K']} / {M['L']} / {M['R']} are not pilot candidates")
    if M["decoding"] != "greedy" or (registered_n and M["max_model_len"] != 8192):
        problems.append("decoding is not greedy or (registered run) max_model_len is not 8192")
    if M["seeds_file_sha256_lf"] != T.sha256_lf(T.SEEDS_FILE) or M["template_sha256_lf"] != T.sha256_lf(T.TEMPLATE_FILE):
        problems.append("manifest seeds / template hash differs from the current file")
    n_of = {u: len(M["seeds"][u]) for u in T.UNITS}
    for u in T.UNITS:
        if M["seeds"][u] != doc["seeds"][f"{u}_main"][:n_of[u]]:
            problems.append(f"manifest {u} seeds differ from data/stage4_seeds.json")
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


# ---------------- report ----------------
def report(res, M, problems, notes):
    pp = lambda x: f"{x:+.1f}"          # noqa: E731
    L = [f"# Stage 4 results: {M['repo']} ({M['model_key']})", "",
         f"Revision {M['revision'][:8]}, greedy, K = {M['K']} moves per turn, history length L = {M['L']}, grid-turn count R = {M['R']}, build {str(M.get('build_id'))[:16]}, common {str(M.get('common_id'))[:16]}.", ""]
    L += [f"* {n}" for n in notes]
    L += [f"* Integrity: {'every history, position, offset and grading reproduced from the raw outputs with the frozen builders and parse rule' if not problems else 'PROBLEMS: ' + '; '.join(problems[:10])}", "",
          "Corruption: shown_t = true_t + e_t with a fresh non-zero offset in +-1..5 on one random coordinate per corrupted turn (transient: it never enters the next true position). "
          "W1 corrupts turns 1..L; W3 corrupts turns 1..L-5 (same offsets as W1) and leaves the last five clean. Mean corrupted turns per sample: "
          + ", ".join(f"{a} {res['mean_corrupted_turns'][a]:.1f}" for a in res["mean_corrupted_turns"]) + ".", "",
          "| arm | n | G1 acc % | G2 acc % | parse fail % | think tags | mean prompt tokens | max |", "|---|---|---|---|---|---|---|---|"]
    for a in res["n"]:
        L.append(f"| {a} | {res['n'][a]} | {100 * res['acc_g1'][a]:.1f} | {100 * res['acc_g2'][a]:.1f} | {100 * res['parse_failure_rate'][a]:.1f} | {res['think_tag_outputs'][a]} | {res['mean_prompt_tokens'][a]:.0f} | {res['max_prompt_tokens'][a]} |")
    L += ["", "## Claims (95% CI for bar claims, 90% CI for TOST; exact McNemar; floor rule: baseline arm below 25% = uninformative)", ""]
    for cid, c in res["claims"].items():
        ci = c["ci95_pp"] if c["kind"] == "bar" else c["ci90_pp"]
        bar = f"bar >= {c['bar_pp']:.0f} pp and CI lower > 0" if c["kind"] == "bar" else "TOST +-5 pp (90% CI inside)"
        L.append(f"* **{cid}** {c['description']}: {pp(c['diff_pp'])} pp [{pp(ci[0])}, {pp(ci[1])}] ({bar}), {c['test']} p = {c['p_value']:.4f}, baseline {c['floor_arm']} {100 * c['floor_acc']:.1f}% -> **{c['status']}**"
                 + (f" (raw verdict: {'pass' if c['pass'] else 'fail'})" if not c["testable"] else ""))
    mi, d = res["marker_interaction"], res["FU0_minus_FM0"]
    L += [f"* (reported) marker interaction (FU0 - FU1) - (FM0 - FM1): {pp(mi['estimate_pp'])} pp [{pp(mi['ci95_pp'][0])}, {pp(mi['ci95_pp'][1])}]",
          f"* (reported) FU0 - FM0 (cost of the missing marker alone): {pp(d['diff_pp'])} pp [{pp(d['ci95_pp'][0])}, {pp(d['ci95_pp'][1])}], McNemar p = {d['p_value']:.4f}", "",
          "## W1 copy fingerprint (answer = shown position at L + target moves + the offset e_L of the last history turn)", ""]
    f = res["fingerprint_W1"]
    if f["n_errors"]:
        L.append(f"W1 G1 errors: {f['n_errors']}; share with deviation = e_L: {100 * f['observed']:.1f}% [{100 * f['ci95'][0]:.1f}, {100 * f['ci95'][1]:.1f}]; offset-matched null (e_L of a random other seed, 1,000 draws) "
                 f"{100 * f['null_mean']:.1f}% ({100 * f['null_p2.5']:.1f}-{100 * f['null_p97.5']:.1f}); excess {100 * f['excess']:+.1f} pp.")
    L += ["Share of G1 errors that are corruption-like (one coordinate, |deviation| <= 5): " + ", ".join(f"{a} " + ("-" if v is None else f"{100 * v:.1f}%") for a, v in f["corruption_like_share_of_errors"].items()) + ".", "",
          ""]
    L += ["## What the G1-wrong answers are (reported, no pass bar; every G1-wrong answer in exactly one category, by precedence a-e)", "",
          "| arm | G1-wrong | " + " | ".join(CATEGORY_LABEL[c] for c in CATEGORIES) + " | copy null (1,000 draws) | excess over null |", "|---|---|" + "---|" * (len(CATEGORIES) + 2)]
    for a, b in res["error_breakdown"].items():
        nl = b.get("copy_null")
        L.append(f"| {a} | {b['n_g1_wrong']} | " + " | ".join(f"{b['counts'][c]} ({100 * b['shares'][c]:.1f}%)" if b["shares"][c] is not None else "-" for c in CATEGORIES)
                 + (f" | {100 * nl['mean']:.1f}% ({100 * nl['p2.5']:.1f}-{100 * nl['p97.5']:.1f}) | {100 * nl['excess']:+.1f} pp |" if nl else " | - | - |"))
    L += ["", "## Error-offset shape (wrong parsed answers vs the G1-correct answer)", ""]
    for a, s in res["offset_shape"].items():
        if s["n_wrong_parsed"]:
            L.append(f"* {a}: " + ", ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in s.items()))
    L += ["", f"Think-tag outputs: {res['think_tag_outputs']}" + (f" (protocol failures: {res['protocol_failures']})" if res["protocol_failures"] is not None else " (not a protocol check for this model)") + ".", ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--paper-dir", default=str(ROOT / "runs" / "paper_code_d95e009"))
    ap.add_argument("--results", default=str(ROOT / "results" / "stage4"))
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
    from ec import sinha as S, stage4 as T
    out = Path(a.results); out.mkdir(parents=True, exist_ok=True)
    M0 = load_manifest(a.out)
    if M0.get("status") == "REPLACE_MODEL":                  # the model was replaced: verify the pilot and write a result file without an analysis
        pil = verify_pilot(a.out, M0)
        payload = {"model_key": M0["model_key"], "family": M0["family"], "status": "REPLACE_MODEL", "build_id": M0["build_id"], "common_id": M0.get("common_id"), "frozen_hashes": (frozen or {}).get("hashes"),
                   "frozen_problems": problems, "integrity_problems": pil, "pilot_selection_W": M0["pilot_selection_W"], "pilot_selection_F": M0["pilot_selection_F"], "notes": notes}
        (out / f"stage4_results_{M0['model_key']}.json").write_text(json.dumps(payload, indent=1, default=float), encoding="utf-8")
        print(f"{M0['model_key']}: status REPLACE_MODEL (no setting reached 30-85%): pilot verified ({'ok' if not pil else pil}); no analysis was run.")
        return
    mod = S.paper_module(S.fetch_paper(a.paper_dir))
    M, recs = load_batch(a.out)
    integrity = verify_and_regrade(M, recs, mod, out=a.out)
    res = analyze_records(recs, M["family"])
    md = report(res, M, integrity, notes)
    tag = M["model_key"]
    (out / f"stage4_results_{tag}.md").write_text(md, encoding="utf-8")
    payload = {"model_key": tag, "family": M["family"], "status": "complete", "build_id": M["build_id"], "common_id": M.get("common_id"), "K": M["K"], "L": M["L"], "R": M["R"],
               "frozen_hashes": (frozen or {}).get("hashes"), "frozen_problems": problems, "integrity_problems": integrity, "notes": notes, "result": res}
    (out / f"stage4_results_{tag}.json").write_text(json.dumps(payload, indent=1, default=float), encoding="utf-8")
    print(md)
    if integrity:
        print(f"{len(integrity)} INTEGRITY PROBLEMS - results are not valid")
        sys.exit(2)


if __name__ == "__main__":
    main()
