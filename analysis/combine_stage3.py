"""Stage 3: turn the per-model analyses into paper claims, exactly as in results/stage3_prereg.md section 6.
    python analysis/combine_stage3.py RESULT_JSON [RESULT_JSON ...] [--results results/stage3] [--notebooks notebooks]
Each RESULT_JSON is the output of analysis/analyze_stage3.py for one model. frozen_check() (the same function the per-model analysis runs) is executed FIRST and
REFUSES to continue on any mismatch. It also REFUSES inputs whose freeze hashes differ from the current frozen files, whose BUILD_ID / COMMON_ID differ from the
ones in that model's notebook, whose COMMON_ID differs between models, that carry integrity problems or a failed freeze check, or that name the same model twice.
Rules (section 6):
  * Gate: if S0 fails for a model, its S1 / S1b / S2 are uninformative for that model (reported, no claim); its S3-S6 still count.
  * Claim counting: a claim is stated as GENERAL only if it passes in ALL models where it was testable (and was testable in at least two models); otherwise it is
    stated PER-MODEL, with the failures shown; NOT TESTABLE if no model could test it.
  * If S0 fails in every non-Qwen-family model (Llama / Olmo) the paper says the self-conditioning effect itself is Qwen-specific in our setup.
Prints exactly one line per claim saying GENERAL, PER-MODEL or NOT TESTABLE, followed by the per-model results."""
import argparse, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis"))
import analyze_stage3 as A3  # noqa: E402  (frozen_check and the claim list live there)

QWEN_FAMILIES = ("qwen3", "qwen25")
SPLIT = ("olmo3_7b",)             # run as one part A + one part B notebook (or, accepted, as one run)
LABEL = {"general": "GENERAL", "per-model": "PER-MODEL", "not testable": "NOT TESTABLE"}


class CombineRefused(RuntimeError):
    pass


def notebook_ids(path):
    src = "".join("".join(c["source"]) for c in json.loads(Path(path).read_text(encoding="utf-8"))["cells"][:1])
    g = lambda name: re.search(rf"^{name} = '([^']*)'", src, re.M)          # noqa: E731
    b, c, m, p = g("BUILD_ID"), g("COMMON_ID"), g("MODEL_KEY"), g("PART")
    if not (b and c and m and p):
        raise CombineRefused(f"{path}: no BUILD_ID / COMMON_ID / MODEL_KEY / PART in the first cell")
    return b.group(1), c.group(1), m.group(1), p.group(1)


def expected_ids(model, part, notebooks_dir):
    """(BUILD_ID, COMMON_ID) a run of `model` / `part` must carry: read from its notebook; a single OLMo run (its single notebook was removed) is recomputed from the builder."""
    name = f"stage3_{model}.ipynb" if part == "all" else f"stage3_{model}_part{part}.ipynb"
    f = Path(notebooks_dir) / name
    if f.exists():
        b, c, m, p = notebook_ids(f)
        if m != model or p != part:
            raise CombineRefused(f"{name}: the notebook is for {m} part {p}, not {model} part {part}")
        return b, c
    if model in SPLIT and part == "all":
        sys.path.insert(0, str(ROOT / "notebooks"))
        import build_stage3_notebook as B
        return B.build_id(model, "all"), B.COMMON_ID
    raise CombineRefused(f"no notebook {name} to check the BUILD_ID against")


def check_inputs(results, notebooks_dir=ROOT / "notebooks", current=None, check_notebooks=True):
    """results: list of loaded analyze_stage3 JSON payloads. Raises CombineRefused on any mismatch. A split model (OLMo) is accepted as ONE run (no build_ids) or as
    exactly one part A + one part B (build_ids = {'A', 'B'}, merged by analyze_stage3 from directories with matching COMMON_ID); anything else is refused."""
    if not results:
        raise CombineRefused("no results given")
    cur = current if current is not None else A3.current_hashes()
    seen, commons = set(), set()
    for r in results:
        m = r["model_key"]
        if m in seen:
            raise CombineRefused(f"{m} given twice")
        seen.add(m)
        bids = r.get("build_ids")
        if bids is not None and (m not in SPLIT or sorted(bids) != ["A", "B"] or bids["A"] == bids["B"]):
            raise CombineRefused(f"{m}: build_ids {sorted(bids)} are not exactly one part A and one part B of a split model ({SPLIT})")
        if r.get("integrity_problems"):
            raise CombineRefused(f"{m}: the per-model analysis reported integrity problems: {r['integrity_problems'][:3]}")
        if r.get("frozen_problems"):
            raise CombineRefused(f"{m}: the per-model analysis ran with a failed freeze check (non-confirmatory): {r['frozen_problems'][:3]}")
        fh = r.get("frozen_hashes")
        if not fh or fh != cur:
            diff = [k for k in set(cur) | set(fh or {}) if (fh or {}).get(k) != cur.get(k)]
            raise CombineRefused(f"{m}: its freeze hashes differ from the current frozen files ({diff[:4]})")
        if not r.get("common_id"):
            raise CombineRefused(f"{m}: no COMMON_ID in the result")
        commons.add(r["common_id"])
        if check_notebooks:
            for part, bid in (bids.items() if bids else [("all", r["build_id"])]):
                b, c = expected_ids(m, part, notebooks_dir)
                if b != bid or c != r["common_id"]:
                    raise CombineRefused(f"{m} part {part}: BUILD_ID / COMMON_ID {bid[:12]} / {r['common_id'][:12]} differ from the notebook's {b[:12]} / {c[:12]}")
    if len(commons) != 1:
        raise CombineRefused("the models were not run with the same frozen code: COMMON_IDs differ " + str(sorted(c[:12] for c in commons)))


def classify(results):
    """Pure. results: list of analyze_stage3 payloads. Returns {claim: {'label', 'per_model': {model: {...}}, 'note'}} plus the Qwen-specific flag."""
    out = {}
    for cid, (desc, kind, bar, gated) in A3.CLAIMS.items():
        per = {r["model_key"]: {"testable": r["result"]["claims"][cid]["testable"], "pass": r["result"]["claims"][cid]["pass"],
                                "status": r["result"]["claims"][cid]["status"], "diff_pp": r["result"]["claims"][cid]["diff_pp"],
                                "ci_pp": r["result"]["claims"][cid]["ci95_pp" if kind == "bar" else "ci90_pp"]} for r in results}
        testable = [m for m, v in per.items() if v["testable"]]
        passed = [m for m in testable if per[m]["pass"]]
        if not testable:
            label, note = "not testable", "no model could test it (S0 failed everywhere)"
        elif len(testable) >= 2 and len(passed) == len(testable):
            label, note = "general", f"passes in all {len(testable)} models where it was testable"
        elif len(testable) == 1 and len(passed) == 1:
            label, note = "per-model", f"testable and passing in only one model ({testable[0]}): not general"
        else:
            label, note = "per-model", f"passes in {len(passed)} of {len(testable)} testable models" + (f"; fails in {[m for m in testable if m not in passed]}" if len(passed) < len(testable) else "")
        out[cid] = {"description": desc, "label": label, "note": note, "per_model": per}
    non_qwen = [r for r in results if r["family"] not in QWEN_FAMILIES]
    qwen_specific = bool(non_qwen) and all(not r["result"]["claims"]["S0"]["pass"] for r in non_qwen)
    return out, qwen_specific, [r["model_key"] for r in non_qwen]


def render(results, claims, qwen_specific, non_qwen):
    L = ["Stage 3 combined claims (pre-registration section 6)", ""]
    for cid, c in claims.items():
        L.append(f"{cid}: {LABEL[c['label']]}  [{c['description']}] ({c['note']})")
    L.append("")
    if not non_qwen:
        L.append("WARNING: no non-Qwen-family model (Llama / Olmo) among the inputs: the required non-Qwen replication is MISSING.")
    elif qwen_specific:
        L.append("S0 FAILS IN EVERY NON-QWEN MODEL: the paper says the self-conditioning effect itself is Qwen-specific in our setup (a finding to report, not hide).")
    L += ["", "Per-model results:", ""]
    for r in results:
        res = r["result"]
        L.append(f"{r['model_key']} ({r['family']}), L = {r['L']}{' MARGINAL' if r['headroom_marginal_L'] else ''}, R = {r['R']}{' MARGINAL' if r['headroom_marginal_R'] else ''}: "
                 f"S0 gate {'passed' if res['s0_gate_passed'] else 'FAILED'}")
        for cid in claims:
            v = claims[cid]["per_model"][r["model_key"]]
            L.append(f"  {cid}: {v['status']}  {v['diff_pp']:+.1f} pp [{v['ci_pp'][0]:+.1f}, {v['ci_pp'][1]:+.1f}]")
        de = res["fingerprint_Nin"]["drop_explained"]
        L.append(f"  Nin copy fingerprint: Nin1 {100 * res['fingerprint_Nin']['Nin1|all answers|total']['observed']:.1f}% (offset-null excess {100 * res['fingerprint_Nin']['Nin1|all answers|total']['excess_off']:+.1f} pp); "
                 f"Nin0 baseline {100 * res['fingerprint_Nin']['Nin0|all answers|total']['observed']:.1f}%; share of the drop {('%.0f%%' % (100 * de['share'])) if de['share'] is not None else 'n/a'}")
        d = res["A2_dose"]
        L.append(f"  A2 dose (A0 - A2): {d['diff_pp']:+.1f} pp [{d['ci95_pp'][0]:+.1f}, {d['ci95_pp'][1]:+.1f}]")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("results_json", nargs="+")
    ap.add_argument("--results", default=str(ROOT / "results" / "stage3"))
    ap.add_argument("--notebooks", default=str(ROOT / "notebooks"))
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    frozen, problems = A3.frozen_check()                      # FIRST, like the per-model analysis
    if problems:
        for p in problems:
            print("FROZEN CHECK:", p)
        raise SystemExit("REFUSED: the frozen analysis / prereg / seeds / builders / dependencies do not match the freeze")
    results = [json.loads(Path(p).read_text(encoding="utf-8")) for p in a.results_json]
    try:
        check_inputs(results, a.notebooks)
    except CombineRefused as e:
        raise SystemExit(f"REFUSED: {e}")
    claims, qwen_specific, non_qwen = classify(results)
    text = render(results, claims, qwen_specific, non_qwen)
    out = Path(a.results); out.mkdir(parents=True, exist_ok=True)
    (out / "stage3_combined.md").write_text(text, encoding="utf-8")
    (out / "stage3_combined.json").write_text(json.dumps({"claims": claims, "qwen_specific": qwen_specific, "non_qwen_models": non_qwen}, indent=1, default=float), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
