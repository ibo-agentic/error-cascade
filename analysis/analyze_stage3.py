"""Stage 3 analysis for ONE model, exactly as pre-registered in results/stage3_prereg.md (S0-S6, the S0 gate, the Nin1 copy fingerprint, the A2 dose point,
error-offset shapes, parse failures, token counts).
    python analysis/analyze_stage3.py OUT_DIR [OUT_DIR_PART_B] [--paper-dir runs/paper_code_d95e009] [--results results/stage3]
OLMo: one complete run directory, or EXACTLY two (one part A + one part B, same COMMON_ID, own BUILD_IDs); anything else is refused. A run whose manifest says SANITY_GATE_FAILED is refused.
OUT_DIR holds one model's main run (run_manifest_stage3_<model>_main.json + arm files; the headroom pilot sits in OUT_DIR/headroom_pilot, never enters the
analysis and is only cross-checked against the manifest's L and R). frozen_check() runs FIRST and REFUSES to continue if any frozen file (or the Stage 1c /
contagion freeze it depends on) changed; --allow-unfrozen only labels the output non-confirmatory. Every history is rebuilt with ec.stage3 (their code) and every
grading recomputed from the raw outputs with their parser.
Statistics: paired differences with a paired bootstrap over seeds (10,000 resamples, seed 20261205) and the exact McNemar test; TOST = the 90% bootstrap CI inside
+-5 pp. S4 compares two different seed sets (Nin vs Nout), so it uses an independent two-sample bootstrap and Fisher's exact test. A difference passes a 'bar' claim
if it is >= the bar and the 95% CI lower bound is > 0."""
import argparse, hashlib, json, math, re, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis"))

PREREG = ROOT / "results" / "stage3_prereg.md"
FROZEN_FILES = ("analysis/analyze_stage3.py", "analysis/combine_stage3.py", "ec/stage3.py", "data/stage3_seeds.json", "notebooks/build_stage3_notebook.py",
                # reused frozen code, templates and seeds (imported, never edited): pinned again so that Stage 3 cannot silently run on changed dependencies
                "ec/contagion.py", "ec/sinha.py", "data/contagion_switch_template.txt", "data/contagion_S1_template.txt", "data/contagion_S2_template.txt",
                "data/contagion_seeds.json")
BODY_KEY = "results/stage3_prereg.md (without the FROZEN-ANALYSIS line and the table between the FROZEN-TABLE markers)"
BOOT, BOOT_SEED = 10_000, 20261205
N_NULL, NULL_SEED = 1000, 20261206
TOST_PP = 5.0

CLAIMS = {   # id: (description, kind, bar in pp or None, gated by S0)
    "S0": ("Sinha's effect exists (gate): A0 - A1", "bar", 10.0, False),
    "S1": ("Clean recent totals do not remove the drop: A0 - A3", "bar", 5.0, True),
    "S1b": ("...and barely reduce it (secondary): A3 - A1 within +-5 pp", "tost", None, True),
    "S2": ("The drop exists for never-seen target keys: A0u - A1u", "bar", 5.0, True),
    "S3": ("Far contagion is null: F0 - F1 within +-5 pp", "tost", None, False),
    "S4": ("Correct own history works as a cache: Nin0 - Nout0", "bar", 10.0, False),
    "S5": ("Wrong history removes the cache: Nin0 - Nin1", "bar", 10.0, False),
    "S6": ("...with no effect when there is no cache: Nout0 - Nout1 within +-5 pp", "tost", None, False),
}
PAIR_OF = {"S0": ("A0", "A1"), "S1": ("A0", "A3"), "S1b": ("A3", "A1"), "S2": ("A0u", "A1u"), "S3": ("F0", "F1"), "S4": ("Nin0", "Nout0"), "S5": ("Nin0", "Nin1"), "S6": ("Nout0", "Nout1")}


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


def frozen_check(text=None, root=ROOT, dependencies=True):
    """Returns (frozen dict, list of problems): no FROZEN-ANALYSIS line, a status that is not FROZEN, any hash that differs, and (dependencies=True) any problem
    reported by the contagion freeze check or the Stage 1c freeze check, which Stage 3 relies on. Both analysis scripts call this first."""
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
    if dependencies:
        import analyze_contagion as AC
        problems += ["contagion freeze: " + p for p in AC.frozen_check()[1]]
        import analyze_stage1c as A1
        problems += ["Stage 1c freeze: " + p for p in A1.frozen_check()[1]]
    return frozen, problems


# ---------------- statistics ----------------
def boot_indices(n, b=BOOT, seed=BOOT_SEED):
    return np.random.default_rng(seed).integers(0, n, size=(b, n))


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return float(min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n))


def fisher_exact(a, n1, b, n2):
    """Two-sided Fisher exact test for k1 = a of n1 vs k2 = b of n2 (sum of the probabilities <= the observed one)."""
    k, n = a + b, n1 + n2
    lo, hi = max(0, k - n2), min(k, n1)
    pr = lambda x: math.comb(n1, x) * math.comb(n2, k - x) / math.comb(n, k)       # noqa: E731
    p0 = pr(a)
    return float(min(1.0, sum(pr(x) for x in range(lo, hi + 1) if pr(x) <= p0 * (1 + 1e-9))))


def _summ(d, dv, extra):
    return {**extra, "diff": float(d), "diff_pp": 100 * float(d), "ci95": [float(np.percentile(dv, 2.5)), float(np.percentile(dv, 97.5))],
            "ci90": [float(np.percentile(dv, 5)), float(np.percentile(dv, 95))]}


def paired(a, b, idx=None):
    """a, b: 0/1 arrays over the SAME seeds. mean(a) - mean(b), 95% / 90% paired-bootstrap CIs (resampling seeds), exact McNemar."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape
    idx = boot_indices(len(a)) if idx is None else idx
    n10, n01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    return _summ((a - b).mean(), (a - b)[idx].mean(axis=1), {"design": "paired", "n": len(a), "acc_a": float(a.mean()), "acc_b": float(b.mean()),
                                                              "only_a_correct": n10, "only_b_correct": n01, "p_value": mcnemar_exact(n10, n01), "test": "exact McNemar"})


def unpaired(a, b, seed=BOOT_SEED):
    """Two different seed sets: independent bootstrap of each arm, Fisher's exact test."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ia, ib = boot_indices(len(a), seed=seed), boot_indices(len(b), seed=seed + 1)
    dv = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    return _summ(a.mean() - b.mean(), dv, {"design": "unpaired", "n": [len(a), len(b)], "acc_a": float(a.mean()), "acc_b": float(b.mean()),
                                           "p_value": fisher_exact(int(a.sum()), len(a), int(b.sum()), len(b)), "test": "Fisher exact"})


def verdict(r, kind, bar):
    r = dict(r)
    r["ci95_pp"] = [100 * x for x in r["ci95"]]
    r["ci90_pp"] = [100 * x for x in r["ci90"]]
    if kind == "bar":
        r["pass"] = bool(r["diff"] * 100 >= bar and r["ci95"][0] > 0)
    else:
        r["pass"] = bool(r["ci90"][0] > -TOST_PP / 100 and r["ci90"][1] < TOST_PP / 100)
    return r


def arr(recs, arm, key="g1"):
    return np.array([bool(r[key]) for r in recs[arm]], float)


def offset_shape(R):
    """Wrong integer answers' offset from the G1-correct answer (shown total at the last history turn + value)."""
    o = [r["parsed"] - (r["shown_prev"] + r["value"]) for r in R if r.get("parsed") is not None and not r["g1"]]
    if not o:
        return {"n_wrong_int": 0}
    a = np.abs(o)
    return {"n_wrong_int": len(o), "median_abs": float(np.median(a)), "share_abs_le_1": float((a <= 1).mean()), "share_abs_2_10": float(((a >= 2) & (a <= 10)).mean()),
            "share_abs_11_100": float(((a >= 11) & (a <= 100)).mean()), "share_abs_gt_100": float((a > 100).mean()), "share_positive": float((np.array(o) > 0).mean())}


# ---------------- Nin1 copy fingerprint ----------------
def fingerprint(recs, dictionary, n_null=N_NULL, seed=NULL_SEED, idx=None):
    """Nin: answer == shown total at the last running-sum turn + (a corrupted S2 value shown for the TARGET word at its source turns). The Nin1 answers are tested
    against the values that were shown; the Nin0 answers against the values that WOULD have been shown (the same seeds' corrupted values, which are the Nin1 histories').
    Null (offset-matched): a different source word's corruption offset (corrupted - true value) added to the target word's true value, drawn as many times as the
    target word occurs; 'spec null': a different word's corrupted value itself. 1,000 draws. Also the 'value alone' form. Over all answers and over G1 errors only."""
    rng = np.random.default_rng(seed)
    n = len(recs["Nin1"])
    idx = boot_indices(n) if idx is None else idx
    bad = [np.array(r["source_shown"]) for r in recs["Nin1"]]
    words = [r["source_words"] for r in recs["Nin1"]]
    keys = [r["keys"][-1] for r in recs["Nin1"]]
    wv = [np.array([dictionary[w] for w in ws]) for ws in words]
    out = {}
    for arm in ("Nin1", "Nin0"):
        rr = recs[arm]
        ans = np.array([np.nan if r["parsed"] is None else r["parsed"] for r in rr], float)
        err = np.array([not bool(r["g1"]) for r in rr])
        forms = {"total": lambda i, a: a - rr[i]["shown_prev"], "alone": lambda i, a: a}
        obs = {f: np.zeros(n) for f in forms}
        nul = {f"{f}_{k}": np.zeros((n_null, n)) for f in forms for k in ("spec", "off")}
        for i in range(n):
            if np.isnan(ans[i]):
                continue
            own = np.array([t for t, w in enumerate(words[i]) if w == keys[i]], int)
            oth = np.array([t for t, w in enumerate(words[i]) if w != keys[i]], int)
            assert len(own) >= 1, "Nin: the target word must appear among the source words"
            for f, fn in forms.items():
                x = fn(i, ans[i])
                obs[f][i] = float((x == bad[i][own]).any())
                m = len(own)
                nul[f"{f}_spec"][:, i] = (x == bad[i][oth])[rng.integers(0, len(oth), (n_null, m))].any(1)
                nul[f"{f}_off"][:, i] = ((x - rr[i]["value"]) == (bad[i][oth] - wv[i][oth]))[rng.integers(0, len(oth), (n_null, m))].any(1)
        for pop, mask in (("all answers", np.ones(n, bool)), ("G1 errors only", err)):
            den = mask.astype(float)
            if den.sum() == 0:
                continue
            for f in forms:
                num = obs[f] * den
                pt = float(num.sum() / den.sum())
                bs = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1)
                row = {"n": int(den.sum()), "observed": pt, "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
                for kind in ("spec", "off"):
                    rate = (nul[f"{f}_{kind}"] * den).sum(1) / den.sum()
                    nm = {"mean": float(rate.mean()), "p2.5": float(np.percentile(rate, 2.5)), "p97.5": float(np.percentile(rate, 97.5))}
                    row[f"null_{kind}"] = nm
                    row[f"excess_{kind}"] = pt - nm["mean"]
                    row[f"excess_{kind}_ci95"] = [row["ci95"][0] - nm["mean"], row["ci95"][1] - nm["mean"]]
                out[f"{arm}|{pop}|{f}"] = row
    a1, a0 = arr(recs, "Nin1", "g1").mean(), arr(recs, "Nin0", "g1").mean()
    drop = float(a0 - a1)
    t1, t0 = out["Nin1|all answers|total"], out["Nin0|all answers|total"]
    out["drop_explained"] = {"nin0_minus_nin1": drop, "copy_excess_nin1_minus_nin0_baseline": t1["observed"] - t0["observed"],
                             "share": ((t1["observed"] - t0["observed"]) / drop) if drop > 0 else None}
    return out


# ---------------- analysis of one model's data ----------------
def check_paired_seeds(recs):
    for a, b in (("A0", "A1"), ("A0", "A2"), ("A0", "A3"), ("A0u", "A1u"), ("F0", "F1"), ("Nin0", "Nin1"), ("Nout0", "Nout1")):
        if [r["seed"] for r in recs[a]] != [r["seed"] for r in recs[b]]:
            raise ValueError(f"{a} and {b} are not paired by seed")


def analyze_records(recs, family, dictionary):
    """recs: {arm: [records]} with g1, status, parsed, think_tag, shown_prev, value, ... Pure (no model, no files)."""
    from ec import stage3 as T
    check_paired_seeds(recs)
    arms = T.ARMS
    res = {"family": family, "n": {a: len(recs[a]) for a in arms}, "acc_g1": {a: float(arr(recs, a).mean()) for a in arms},
           "acc_g2": {a: float(arr(recs, a, "g2").mean()) for a in arms}}
    idx = {n: boot_indices(n) for n in {len(recs[a]) for a in arms}}
    claims = {}
    for cid, (desc, kind, bar, gated) in CLAIMS.items():
        a, b = PAIR_OF[cid]
        r = unpaired(arr(recs, a), arr(recs, b)) if cid == "S4" else paired(arr(recs, a), arr(recs, b), idx[len(recs[a])])
        claims[cid] = {"description": desc, "kind": kind, "bar_pp": bar, "arms": [a, b], **verdict(r, kind, bar)}
    gate = claims["S0"]["pass"]
    for cid, (desc, kind, bar, gated) in CLAIMS.items():
        claims[cid]["gated_by_S0"] = gated
        claims[cid]["testable"] = bool(gate or not gated)
        claims[cid]["status"] = ("UNINFORMATIVE (S0 gate failed: reported, no claim)" if not claims[cid]["testable"] else ("PASS" if claims[cid]["pass"] else "FAIL"))
    res["claims"], res["s0_gate_passed"] = claims, bool(gate)
    res["A2_dose"] = paired(arr(recs, "A0"), arr(recs, "A2"), idx[len(recs["A0"])])                 # A0 - A2, reported, no pass bar
    res["A2_dose"]["ci95_pp"] = [100 * x for x in res["A2_dose"]["ci95"]]
    res["fingerprint_Nin"] = fingerprint(recs, dictionary, idx=idx[len(recs["Nin1"])])
    res["offset_shape"] = {a: offset_shape(recs[a]) for a in ("A1", "A2", "A3", "A1u", "F1", "Nin1", "Nout1", "A0", "Nin0", "Nout0")}
    res["parse_failure_rate"] = {a: sum(r["status"] != "int" for r in recs[a]) / len(recs[a]) for a in arms}
    res["think_tag_outputs"] = {a: sum(bool(r["think_tag"]) for r in recs[a]) for a in arms}
    res["protocol_failures"] = sum(res["think_tag_outputs"].values()) if family == "qwen3" else None
    res["mean_prompt_tokens"] = {a: float(np.mean([r["prompt_tokens"] for r in recs[a]])) for a in arms}
    res["max_prompt_tokens"] = {a: int(max(r["prompt_tokens"] for r in recs[a])) for a in arms}
    res["source_turn_format_failures"] = {a: sum(not all(re.fullmatch(r"-?\w+", str(x)) for x in r["source_shown"]) for r in recs[a]) for a in ("F0", "F1", "Nin0", "Nin1", "Nout0", "Nout1")}
    res["noise_summary"] = {a: float(np.mean([r["n_noisy_turns"] for r in recs[a]])) for a in T.ARMS_A}
    return res


# ---------------- loading and verification ----------------
def load_batch(out):
    """Verified main run: (manifest, {arm: [records in seed order]}). The headroom pilot is NOT loaded here."""
    from ec import gpu as G, stage3 as T
    import analyze_contagion as AC
    out = Path(out)
    mans = sorted(out.glob("run_manifest_stage3_*_main.json"))
    if len(mans) != 1:
        raise SystemExit(f"REFUSED: expected exactly one run_manifest_stage3_*_main.json in {out}, found {len(mans)}")
    M = AC._verify_manifest(mans[0])
    if M.get("status") != "complete":
        raise SystemExit(f"REFUSED: {mans[0].name} has status {M.get('status')!r}" + (" (SANITY GATE FAILED: no main run exists; see sanity_gate in the manifest)" if M.get("status") == "SANITY_GATE_FAILED" else ""))
    part = M.get("part")
    if M.get("test") != "stage3" or part not in T.PARTS or M.get("model_key") not in T.MODELS or sorted(M.get("arms", [])) != sorted(T.ARMS_OF_PART[part]) \
            or (part != "all" and M["model_key"] not in T.SPLIT_MODELS):
        raise SystemExit("REFUSED: the manifest is not a Stage 3 main run (all 12 arms, or part A / B of a split model) of a registered model")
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
    """The headroom pilot saved next to the main run: files verify, accuracies reproduce the selections, the rule applied again gives the same L and R, the run
    stopped at the first qualifying setting, and the manifest's L / R are the selected ones. Returns problems."""
    from ec import stage3 as T, gpu as G
    pdir = Path(out) / "headroom_pilot"
    problems = []
    model = M["model_key"]
    for part, order, arms, key, pre in (("A", T.L_ORDER, ("A0",), "L", "pilotL"), ("C", T.R_ORDER, ("F0", "Nout0"), "R", "pilotR")):
        if M[f"pilot_selection_{part}"] is None:                 # this run (part A / B) has no such pilot
            if ("A" if part == "A" else "F") in T.PARTS[M["part"]]:
                problems.append(f"the manifest has no pilot selection {part}")
            continue
        f = pdir / f"pilot_selection_{part}.json"
        if not G.done(f):
            problems.append(f"headroom pilot: pilot_selection_{part}.json missing or its checksum fails"); continue
        sel = json.loads(f.read_text(encoding="utf-8"))
        acc = {}
        for s_str in sel["accuracy"]:
            s = int(s_str)
            try:
                rr = {a: T.read_arm_file(pdir, model, f"{pre}{s}", a) for a in arms}
            except T.Stage3Error as e:
                problems.append(f"headroom pilot {key} = {s}: {e}"); continue
            acc[s] = {a: sum(bool(r["g1"]) for r in rr[a]) / len(rr[a]) for a in arms}
            if acc[s] != sel["accuracy"][s_str]:
                problems.append(f"headroom pilot {key} = {s}: recorded accuracies differ from the files")
        if not any(p.startswith(f"headroom pilot {key}") for p in problems):
            again = T.select_setting(acc, order, arms)
            if again["value"] != sel["value"] or again["marginal"] != sel["marginal"]:
                problems.append(f"headroom pilot: the selection rule applied to the saved {part} data gives a different {key}")
            tried = [x for x in order if x in acc]
            if tried and not sel["marginal"] and tried[-1] != sel["value"]:
                problems.append(f"headroom pilot: the run continued past the first qualifying {key}")
        if M[key] != sel["value"] or M[f"pilot_selection_{part}"] != sel or M[f"headroom_marginal_{key}"] != sel["marginal"]:
            problems.append(f"the manifest {key} / pilot selection differ from the saved pilot_selection_{part}.json")
    g = T.sanity_gate(out, model, M["part"], write=False)
    if g != M.get("sanity_gate") or not g["passed"]:
        problems.append("the manifest's sanity-gate result differs from the gate recomputed from the saved pilot files, or it did not pass")
    return problems


def verify_and_regrade(M, recs, mod, registered_n=True, out=None):
    """Rebuild every history with ec.stage3 at the manifest's L and R, compare the recorded builder fields, re-parse every raw output with their parser, recompute
    G1 / G2 with the frozen rules and with their evaluator; the registered n, seeds, hashes and revisions are required. Returns a list of problems (empty = all reproduced)."""
    from ec import contagion as C, sinha as S, stage3 as T
    from ec.task import load_dictionary, start_template
    D = load_dictionary()
    problems = []
    doc = T.check_seeds()
    model = M["model_key"]
    repo, rev, family, _ = T.MODELS[model]
    if (M["repo"], M["revision"], M["family"]) != (repo, rev, family):
        problems.append(f"manifest model {M['repo']}@{M['revision']} is not the registered {repo}@{rev}")
    arms_here = T.ARMS_OF_PART[M["part"]]
    units_here = T.PARTS[M["part"]]
    if registered_n and M["n"] != {a: T.N_UNIT[T.UNIT_OF[a]] for a in arms_here}:
        problems.append(f"n differs from the registered n: {M['n']}")
    if ("A" in units_here and M["L"] not in T.L_ORDER) or ("F" in units_here and M["R"] not in T.R_ORDER):
        problems.append(f"L = {M['L']} / R = {M['R']} are not pilot candidates {T.L_ORDER} / {T.R_ORDER}")
    if M["decoding"] != "greedy" or (registered_n and M["max_model_len"] != 8192):
        problems.append("decoding is not greedy or (registered run) max_model_len is not 8192")
    if M["seeds_file_sha256_lf"] != T.sha256_lf(T.SEEDS_FILE):
        problems.append("manifest seeds-file hash differs from the current file")
    if M["template_sha256_lf"] != C.template_hashes():
        problems.append("manifest template hashes differ from the current templates")
    s = doc["seeds"]
    n_of = {u: len(M["seeds"][u]) for u in units_here}
    for u in [x for x in ("A", "Au", "F") if x in units_here]:
        if M["seeds"][u] != s[f"{u}_main"][:n_of[u]]:
            problems.append(f"manifest {u} seeds differ from data/stage3_seeds.json")
    for u in [x for x in ("Nin", "Nout") if x in units_here]:
        if M["seeds"][u] != T.select_pool(mod, D, s[f"{u}_pool"], u, M["R"], n_of[u]):
            problems.append(f"manifest {u} seeds differ from the constraint-selected seeds at R = {M['R']}")
    system = start_template(D)
    ref = T.build_main(mod, D, system, M["L"], M["R"], M["seeds"])
    for a in M["arms"]:
        R = recs[a]
        want = M["seeds"][T.UNIT_OF[a]]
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


def merge_parts(parts):
    """parts = [(M, recs), (M, recs)] of one split model: EXACTLY one part A and one part B of the same model, revision, seeds file and COMMON_ID (each with its own
    BUILD_ID). Returns (merged manifest, merged records); anything else raises SystemExit."""
    from ec import stage3 as T
    if len(parts) != 2 or sorted(m["part"] for m, _ in parts) != ["A", "B"]:
        raise SystemExit("REFUSED: two run directories must be exactly one part A and one part B of the same split model, got parts " + str([m.get("part") for m, _ in parts]))
    ma, mb = (next(m for m, _ in parts if m["part"] == x) for x in ("A", "B"))
    ra, rb = (next(r for m, r in parts if m["part"] == x) for x in ("A", "B"))
    if ma["model_key"] != mb["model_key"] or ma["model_key"] not in T.SPLIT_MODELS:
        raise SystemExit(f"REFUSED: parts of {ma['model_key']} and {mb['model_key']}: only {T.SPLIT_MODELS} run in two parts, and both parts must be the same model")
    for k in ("common_id", "revision", "repo", "seeds_file_sha256_lf", "decoding", "paper_commit"):
        if ma.get(k) != mb.get(k) or not ma.get(k):
            raise SystemExit(f"REFUSED: part A and part B differ in {k} ({str(ma.get(k))[:16]} vs {str(mb.get(k))[:16]}): they were not run from the same frozen code")
    if ma["build_id"] == mb["build_id"]:
        raise SystemExit("REFUSED: part A and part B carry the same BUILD_ID (each part has its own)")
    M = {**ma, "part": "A+B", "arms": list(ma["arms"]) + list(mb["arms"]), "n": {**ma["n"], **mb["n"]}, "R": mb["R"], "headroom_marginal_R": mb["headroom_marginal_R"],
         "pilot_selection_C": mb["pilot_selection_C"], "seeds": {**ma["seeds"], **mb["seeds"]}, "files": {**ma["files"], **mb["files"]},
         "build_id": ma["build_id"], "build_ids": {"A": ma["build_id"], "B": mb["build_id"]}, "sanity_gate": {"A": ma["sanity_gate"], "B": mb["sanity_gate"]}}
    return M, {**ra, **rb}


def load_runs(outs, paper_dir=None, mod=None, registered_n=True):
    """One run directory (all 12 arms, or ... a split model's single run) or EXACTLY one part A and one part B directory of the same split model with matching
    COMMON_ID. Every run is verified (checksums, rebuild, regrade, pilot, sanity gate) on its own; returns (M, recs, problems)."""
    from ec import stage3 as T
    if len(outs) not in (1, 2):
        raise SystemExit(f"REFUSED: give one run directory, or exactly two (OLMo part A and part B); got {len(outs)}")
    loaded = [(*load_batch(o), o) for o in outs]
    problems = []
    for M, recs, o in loaded:
        problems += [f"[{M['model_key']} part {M['part']}] {p}" for p in verify_and_regrade(M, recs, mod, registered_n=registered_n, out=o)]
    if len(outs) == 1:
        M, recs, _ = loaded[0]
        if M["part"] != "all":
            raise SystemExit(f"REFUSED: {M['model_key']} part {M['part']} alone is incomplete: it needs the other part ({'B' if M['part'] == 'A' else 'A'}) of the same COMMON_ID")
        return M, recs, problems
    M, recs = merge_parts([(m, r) for m, r, _ in loaded])
    return M, recs, problems


# ---------------- report ----------------
def report(res, M, problems, notes):
    pp = lambda x: f"{x:+.1f}"          # noqa: E731
    bid = " + ".join(f"part {k} {v[:16]}" for k, v in M["build_ids"].items()) if M.get("build_ids") else str(M.get("build_id"))[:16]
    L = [f"# Stage 3 results: {M['repo']} ({M['model_key']})", "",
         f"Revision {M['revision'][:8]}, greedy, history length L = {M['L']}" + (" (**headroom marginal**)" if M["headroom_marginal_L"] else "") +
         f", running-sum length R = {M['R']}" + (" (**headroom marginal**)" if M["headroom_marginal_R"] else "") + f", build {bid}, common {str(M.get('common_id'))[:16]}"
         + (" (run as one part A + one part B notebook)" if M.get("build_ids") else "") + ".", ""]
    L += [f"* {n}" for n in notes]
    L += [f"* Integrity: {'every history, total, draw and grading reproduced from the raw outputs with their code' if not problems else 'PROBLEMS: ' + '; '.join(problems[:10])}", "",
          "How A3 was built: Sinha's `add_noise_to_ground_truth(noise_level=10, err_probability=1.0)` with the same seeded random stream as A1 (A3's noise on turns 1..L-5 is "
          "draw-for-draw A1's), then the shown totals of turns L-4..L were reset to the true running totals (turns L-4..L clean). Mean noisy turns per sample: "
          + ", ".join(f"{a} {res['noise_summary'][a]:.1f}" for a in ("A1", "A2", "A3", "A1u")) + ".", "",
          "| arm | n | G1 acc % | parse fail % | think tags | mean prompt tokens | max |", "|---|---|---|---|---|---|---|"]
    for a in res["n"]:
        L.append(f"| {a} | {res['n'][a]} | {100 * res['acc_g1'][a]:.1f} | {100 * res['parse_failure_rate'][a]:.1f} | {res['think_tag_outputs'][a]} | {res['mean_prompt_tokens'][a]:.0f} | {res['max_prompt_tokens'][a]} |")
    L += ["", "## Claims (95% CI for bar claims, 90% CI for TOST; exact McNemar, Fisher for S4)", ""]
    for cid, c in res["claims"].items():
        ci = c["ci95_pp"] if c["kind"] == "bar" else c["ci90_pp"]
        bar = f"bar >= {c['bar_pp']:.0f} pp and CI lower > 0" if c["kind"] == "bar" else "TOST +-5 pp (90% CI inside)"
        L.append(f"* **{cid}** {c['description']}: {pp(c['diff_pp'])} pp [{pp(ci[0])}, {pp(ci[1])}] ({bar}), {c['test']} p = {c['p_value']:.4f} -> **{c['status']}**"
                 + (f" (raw verdict: {'pass' if c['pass'] else 'fail'})" if not c["testable"] else ""))
    d = res["A2_dose"]
    L.append(f"* (reported) A2 dose point, A0 - A2 (p = 0.5): {pp(d['diff_pp'])} pp [{pp(d['ci95_pp'][0])}, {pp(d['ci95_pp'][1])}], McNemar p = {d['p_value']:.4f}")
    L += ["", "## Nin copy fingerprint (answer = running total + the corrupted value shown for the target word)", "",
          "Offset null: a different word's corruption offset added to the target word's true value (1,000 draws); spec null: a different word's corrupted value itself. Nin0 is the baseline "
          "(its answers against the values that would have been shown).", "", "| arm | population | form | n | observed [95% CI] | offset null | excess vs offset null | spec null | excess vs spec null |", "|---|---|---|---|---|---|---|---|---|"]
    f = lambda x: f"{100 * x:.1f}%"          # noqa: E731
    for k, r in res["fingerprint_Nin"].items():
        if "|" not in k:
            continue
        arm, pop, form = k.split("|")
        L.append(f"| {arm} | {pop} | {form} | {r['n']} | {f(r['observed'])} [{f(r['ci95'][0])}, {f(r['ci95'][1])}] | {f(r['null_off']['mean'])} ({f(r['null_off']['p2.5'])}-{f(r['null_off']['p97.5'])}) | "
                 f"{100 * r['excess_off']:+.1f} pp | {f(r['null_spec']['mean'])} | {100 * r['excess_spec']:+.1f} pp |")
    de = res["fingerprint_Nin"]["drop_explained"]
    L += ["", f"Nin0 - Nin1 drop {100 * de['nin0_minus_nin1']:.1f} pp; copy match rate Nin1 minus Nin0 baseline {100 * de['copy_excess_nin1_minus_nin0_baseline']:+.1f} pp"
          + (f" = {100 * de['share']:.0f}% of the drop." if de["share"] is not None else "."), "", "## Error-offset shape (wrong integer answers vs the G1-correct answer)", ""]
    for a, s in res["offset_shape"].items():
        L.append(f"* {a}: " + (", ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in s.items())))
    L += ["", f"Source-turn format failures: {res['source_turn_format_failures']}. Think-tag outputs: {res['think_tag_outputs']}"
          + (f" (protocol failures: {res['protocol_failures']})" if res["protocol_failures"] is not None else " (not a protocol check for this model)") + ".", ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="+", help="one run directory, or exactly two (OLMo part A and part B)")
    ap.add_argument("--paper-dir", default=str(ROOT / "runs" / "paper_code_d95e009"))
    ap.add_argument("--results", default=str(ROOT / "results" / "stage3"))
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
            raise SystemExit("REFUSED: the frozen analysis / prereg / seeds / builders / dependencies do not match the freeze (use --allow-unfrozen only for a non-confirmatory look)")
        notes.append("NON-CONFIRMATORY: frozen check failed: " + "; ".join(problems))
    else:
        notes.append(f"Frozen analysis hashes: unchanged (frozen {frozen.get('frozen_at')}).")
    from ec import sinha as S
    from ec.task import load_dictionary
    mod = S.paper_module(S.fetch_paper(a.paper_dir))
    M, recs, integrity = load_runs(a.out, mod=mod)
    res = analyze_records(recs, M["family"], load_dictionary())
    md = report(res, M, integrity, notes)
    out = Path(a.results); out.mkdir(parents=True, exist_ok=True)
    tag = M["model_key"]
    (out / f"stage3_results_{tag}.md").write_text(md, encoding="utf-8")
    payload = {"model_key": tag, "family": M["family"], "build_id": M["build_id"], "build_ids": M.get("build_ids"), "common_id": M.get("common_id"), "L": M["L"], "R": M["R"],
               "headroom_marginal_L": M["headroom_marginal_L"], "headroom_marginal_R": M["headroom_marginal_R"],
               "frozen_hashes": (frozen or {}).get("hashes"), "frozen_problems": problems, "integrity_problems": integrity, "notes": notes, "result": res}
    (out / f"stage3_results_{tag}.json").write_text(json.dumps(payload, indent=1, default=float), encoding="utf-8")
    print(md)
    if integrity:
        print(f"{len(integrity)} INTEGRITY PROBLEMS - results are not valid")
        sys.exit(2)


if __name__ == "__main__":
    main()
