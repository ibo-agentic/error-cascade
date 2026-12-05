"""Stage 4: turn the per-model analyses into paper claims, exactly as in results/stage4_prereg.md section 6.
    python analysis/combine_stage4.py RESULT_JSON [RESULT_JSON ...] [--results results/stage4] [--notebooks notebooks]
Each RESULT_JSON is the output of analysis/analyze_stage4.py for one model: a completed run, or a model whose manifest said REPLACE_MODEL (no analysis; counted as replaced).
frozen_check() (the same function the per-model analysis runs) is executed FIRST and REFUSES to continue on any mismatch. It also REFUSES inputs whose freeze hashes differ from the
current frozen files, whose BUILD_ID / COMMON_ID differ from the ones in that model's notebook, whose COMMON_ID differs between models, that carry integrity problems or a failed freeze
check, that name the same model twice, or that use a replacement model although no main model was replaced.
Rules (section 6):
  * Gate: if T0 fails for a model, its T1 / T1b are uninformative for that model (reported, no claim); its T2 and T3 still count.
  * Floor rule: a claim is uninformative for a model if its baseline arm (W0 for T0 / T1 / T1b, FM0 for T2, FU0 for T3) is below 25% G1 accuracy.
  * Claim counting: GENERAL only if the claim passes in EVERY model where it was testable and informative, with at least 2 such models; otherwise PER-MODEL, with the failures
    shown; NOT TESTABLE if no model was informative.
  * If T0 fails in every model: "self-conditioning was not found on the grid walk in our setup" (supports "task-dependent"); T2 and T3 are still reported; NO THIRD TASK IS ADDED.
  * If T3 fails (contagion without a marker) in an informative model: the far-contagion null depends on an explicit task boundary (a finding, not a problem to hide).
  * Requirement of the main run: at least 2 completed models including at least 1 non-Qwen model; otherwise the output says so.
Prints exactly one line per claim saying GENERAL, PER-MODEL or NOT TESTABLE, followed by the per-model results."""
import argparse, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis"))
import analyze_stage4 as A4  # noqa: E402  (frozen_check and the claim list live there)

QWEN_FAMILIES = ("qwen3", "qwen25")
MAIN_MODELS, REPLACEMENT_MODELS = ("qwen3_8b", "llama31_8b", "qwen25_7b"), ("olmo3_7b", "granite33_8b")      # replacement list, in order
LABEL = {"general": "GENERAL", "per-model": "PER-MODEL", "not testable": "NOT TESTABLE"}


class CombineRefused(RuntimeError):
    pass


def notebook_ids(path):
    src = "".join("".join(c["source"]) for c in json.loads(Path(path).read_text(encoding="utf-8"))["cells"][:1])
    g = lambda name: re.search(rf"^{name} = '([^']*)'", src, re.M)          # noqa: E731
    b, c, m = g("BUILD_ID"), g("COMMON_ID"), g("MODEL_KEY")
    if not (b and c and m):
        raise CombineRefused(f"{path}: no BUILD_ID / COMMON_ID / MODEL_KEY in the first cell")
    return b.group(1), c.group(1), m.group(1)


def check_inputs(results, notebooks_dir=ROOT / "notebooks", current=None, check_notebooks=True):
    """results: list of loaded analyze_stage4 JSON payloads. Raises CombineRefused on any mismatch."""
    if not results:
        raise CombineRefused("no results given")
    cur = current if current is not None else A4.current_hashes()
    seen, commons = set(), set()
    for r in results:
        m = r["model_key"]
        if m in seen:
            raise CombineRefused(f"{m} given twice")
        seen.add(m)
        if r.get("status") not in ("complete", "REPLACE_MODEL"):
            raise CombineRefused(f"{m}: status {r.get('status')!r} is not a result of a completed run or a replaced model")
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
            b, c, mk = notebook_ids(Path(notebooks_dir) / f"stage4_{m}.ipynb")
            if mk != m or b != r["build_id"] or c != r["common_id"]:
                raise CombineRefused(f"{m}: BUILD_ID / COMMON_ID {r['build_id'][:12]} / {r['common_id'][:12]} differ from the notebook's {b[:12]} / {c[:12]}")
    if len(commons) != 1:
        raise CombineRefused("the models were not run with the same frozen code: COMMON_IDs differ " + str(sorted(c[:12] for c in commons)))
    replaced = [r["model_key"] for r in results if r["status"] == "REPLACE_MODEL"]
    used_repl = [r["model_key"] for r in results if r["status"] == "complete" and r["model_key"] in REPLACEMENT_MODELS]
    if len(used_repl) > len(replaced):
        raise CombineRefused(f"replacement model(s) {used_repl} completed but only {len(replaced)} model(s) were replaced ({replaced}): a replacement model enters only in place of a replaced one")
    given = [r["model_key"] for r in results]
    for k, name in enumerate(REPLACEMENT_MODELS[1:], start=1):
        if name in given and REPLACEMENT_MODELS[k - 1] not in given:
            raise CombineRefused(f"{name} is the SECOND replacement model: it enters only after {REPLACEMENT_MODELS[k - 1]} (the first on the list) was run and replaced")


def classify(results):
    """Pure. results: payloads. Returns (claims, notes dict)."""
    done = [r for r in results if r["status"] == "complete"]
    replaced = [r["model_key"] for r in results if r["status"] == "REPLACE_MODEL"]
    out = {}
    for cid, (desc, kind, bar, gated, floor_arm) in A4.CLAIMS.items():
        per = {}
        for r in done:
            c = r["result"]["claims"][cid]
            per[r["model_key"]] = {"testable": c["testable"], "pass": c["pass"], "status": c["status"], "diff_pp": c["diff_pp"], "floor_acc": c["floor_acc"],
                                   "ci_pp": c["ci95_pp" if kind == "bar" else "ci90_pp"]}
        testable = [m for m, v in per.items() if v["testable"]]
        passed = [m for m in testable if per[m]["pass"]]
        fam = {r["model_key"]: r["family"] for r in done}
        non_qwen_testable = [m for m in testable if fam[m] not in QWEN_FAMILIES]
        if not testable:
            label, note = "not testable", "no model was informative (gate failed or baseline below 25% everywhere)"
        elif len(testable) >= 2 and len(passed) == len(testable) and non_qwen_testable:
            label, note = "general", f"passes in all {len(testable)} models where it was testable and informative (non-Qwen among them: {non_qwen_testable})"
        elif len(testable) >= 2 and len(passed) == len(testable):
            label, note = "per-model", f"passes in all {len(testable)} informative models but none of them is non-Qwen ({testable}): not general"
        elif len(testable) == 1 and len(passed) == 1:
            label, note = "per-model", f"informative and passing in only one model ({testable[0]}): not general"
        else:
            label, note = "per-model", f"passes in {len(passed)} of {len(testable)} informative models" + (f"; fails in {[m for m in testable if m not in passed]}" if len(passed) < len(testable) else "")
        out[cid] = {"description": desc, "label": label, "note": note, "per_model": per}
    t0_fail_all = bool(done) and all(r["result"]["claims"]["T0"]["status"] == "FAIL" for r in done)
    t3_fail = [r["model_key"] for r in done if r["result"]["claims"]["T3"]["status"] == "FAIL"]
    non_qwen_done = [r["model_key"] for r in done if r["family"] not in QWEN_FAMILIES]
    return out, {"t0_fails_everywhere": t0_fail_all, "t3_fails_in": t3_fail, "replaced": replaced, "completed": [r["model_key"] for r in done],
                 "requirement_met": len(done) >= 2 and bool(non_qwen_done), "non_qwen_completed": non_qwen_done}


def render(results, claims, info):
    L = ["Stage 4 combined claims (pre-registration section 6)", ""]
    for cid, c in claims.items():
        L.append(f"{cid}: {LABEL[c['label']]}  [{c['description']}] ({c['note']})")
    L.append("")
    if not info["requirement_met"]:
        L.append(f"REQUIREMENT NOT MET: the main run needs at least 2 completed models including at least 1 non-Qwen model; completed: {info['completed']}, non-Qwen completed: {info['non_qwen_completed']}.")
    if info["replaced"]:
        L.append(f"REPLACED MODELS (no main run; no headroom setting reached 30-85%): {info['replaced']}")
    if info["t0_fails_everywhere"]:
        L.append("T0 FAILS IN EVERY MODEL: the paper says \"self-conditioning was not found on the grid walk in our setup\", which supports \"task-dependent\". T2 and T3 are still reported. "
                 "NO THIRD TASK IS ADDED (the stop rule).")
    if info["t3_fails_in"]:
        L.append(f"T3 FAILS in {info['t3_fails_in']}: contagion appears without a marker: the paper says the far-contagion null depends on an explicit task boundary (a finding, not a problem to hide).")
    L += ["", "Per-model results:", ""]
    for r in results:
        if r["status"] != "complete":
            L.append(f"{r['model_key']} ({r['family']}): REPLACED (pilot: W {r['pilot_selection_W']['accuracy']}; F {(r['pilot_selection_F'] or {}).get('accuracy')})")
            continue
        res = r["result"]
        L.append(f"{r['model_key']} ({r['family']}), K = {r['K']}, L = {r['L']}, R = {r['R']}: T0 gate {'passed' if res['t0_gate_passed'] else 'FAILED'}; baseline G1 %: "
                 f"W0 {100 * res['acc_g1']['W0']:.1f}, FM0 {100 * res['acc_g1']['FM0']:.1f}, FU0 {100 * res['acc_g1']['FU0']:.1f}")
        for cid in claims:
            v = claims[cid]["per_model"][r["model_key"]]
            L.append(f"  {cid}: {v['status']}  {v['diff_pp']:+.1f} pp [{v['ci_pp'][0]:+.1f}, {v['ci_pp'][1]:+.1f}]")
        mi, d = res["marker_interaction"], res["FU0_minus_FM0"]
        L.append(f"  marker interaction (FU0 - FU1) - (FM0 - FM1): {mi['estimate_pp']:+.1f} pp [{mi['ci95_pp'][0]:+.1f}, {mi['ci95_pp'][1]:+.1f}]; FU0 - FM0: {d['diff_pp']:+.1f} pp [{d['ci95_pp'][0]:+.1f}, {d['ci95_pp'][1]:+.1f}]")
        f = res["fingerprint_W1"]
        if f.get("observed") is not None:
            L.append(f"  W1 copy fingerprint: {100 * f['observed']:.1f}% of {f['n_errors']} errors vs offset-matched null {100 * f['null_mean']:.1f}% (excess {100 * f['excess']:+.1f} pp)")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("results_json", nargs="+")
    ap.add_argument("--results", default=str(ROOT / "results" / "stage4"))
    ap.add_argument("--notebooks", default=str(ROOT / "notebooks"))
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    frozen, problems = A4.frozen_check()                      # FIRST, like the per-model analysis
    if problems:
        for p in problems:
            print("FROZEN CHECK:", p)
        raise SystemExit("REFUSED: the frozen analysis / prereg / seeds / template / builders / dependencies do not match the freeze")
    results = [json.loads(Path(p).read_text(encoding="utf-8")) for p in a.results_json]
    try:
        check_inputs(results, a.notebooks)
    except CombineRefused as e:
        raise SystemExit(f"REFUSED: {e}")
    claims, info = classify(results)
    text = render(results, claims, info)
    out = Path(a.results); out.mkdir(parents=True, exist_ok=True)
    (out / "stage4_combined.md").write_text(text, encoding="utf-8")
    (out / "stage4_combined.json").write_text(json.dumps({"claims": claims, "info": info}, indent=1, default=float), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
