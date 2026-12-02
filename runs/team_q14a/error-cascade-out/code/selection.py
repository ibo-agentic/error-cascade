"""README A8 + A10: model and decoding selection from the clean-only headroom check; backend parity check. Pure Python; no model."""
import itertools, math

THRESHOLD = 0.40
CANDIDATES = ("q15", "q3", "q7", "SLOT4", "q14a", "qw3_8b", "qw3_14a")   # pre-registered order (SLOT4 = l3 or p35)
SLOT4_TAGS = ("l3", "p35")
PARAMS_B = {"q15": 1.54, "q3": 3.09, "q7": 7.62, "l3": 3.21, "p35": 3.82, "q14a": 14.8, "qw3_8b": 8.19, "qw3_14a": 14.8}
MAX_MAIN, MIN_MAIN = 4, 3
PARITY_MAX_DISAGREE = 0.10
RULE = ("A10 (replaces the A8 reserve clause): decoding = greedy if its clean new-error rate is lower than at T 0.7 (point "
        "estimates), else T 0.7; every candidate is checked and is eligible if its clean new-error rate at the chosen decoding is "
        "<= 40%; main models = all eligible, capped at 4: the 4-subset with the largest size spread log(max/min parameters), ties -> "
        "lowest summed estimated full-run hours, ties -> candidate order; fewer than 3 main models -> no full run.")
KEYS = ("clean_new_error", "clean_new_error_ci", "clean_format_failure", "turn0_accuracy", "freerun_step_accuracy")


def cap(eligible, hours, max_main=MAX_MAIN):
    """README A10 cap: keep all if <= max_main, else the max_main-subset with the largest log size spread, then the lowest summed
    estimated full-run hours (missing estimate = infinite), then the earliest in candidate order (input order)."""
    if len(eligible) <= max_main:
        return list(eligible)

    def key(sub):
        p = [PARAMS_B[m] for m in sub]
        h = sum(hours.get(m) if hours.get(m) is not None else math.inf for m in sub)
        return (-round(math.log(max(p) / min(p)), 9), h, [eligible.index(m) for m in sub])
    return list(min(itertools.combinations(eligible, max_main), key=key))


def choose(reports, slot4="p35", threshold=THRESHOLD, parity=None):
    """reports: {model: headroom report dict or None (failed to run)}. parity: {model: parity_compare result} or None.
    Returns the decision dict written to headroom_decision.json."""
    rows = {}
    for m, rep in reports.items():
        if not rep or "greedy" not in rep or "t07" not in rep:
            rows[m] = {"decoding": None, "clean_new_error": None, "eligible": False, "note": "headroom check did not complete"}
            continue
        g, t = rep["greedy"]["clean_new_error"], rep["t07"]["clean_new_error"]
        dec = "greedy" if g < t else "t07"
        rate = g if dec == "greedy" else t
        rows[m] = {"decoding": dec, "clean_new_error": rate, "eligible": rate <= threshold,
                   "by_decoding": {d: {k: rep[d][k] for k in KEYS} for d in ("greedy", "t07")},
                   "think_tag_outputs": {d: rep[d].get("think_tag_outputs") for d in ("greedy", "t07")},
                   "estimated_full_run_hours": rep.get("estimate", {}).get("full_run_hours")}
    order = [slot4 if c == "SLOT4" else c for c in CANDIDATES]
    order += [m for m in rows if m not in order]
    eligible = [m for m in order if rows.get(m, {}).get("eligible")]
    main = cap(eligible, {m: rows[m]["estimated_full_run_hours"] for m in eligible})
    par = parity or {}
    return {"rule": RULE, "threshold": threshold, "slot4": slot4, "rows": rows, "eligible": eligible, "main_models": main,
            "dropped_by_cap": [m for m in eligible if m not in main],
            "decoding": {m: rows[m]["decoding"] for m in main}, "full_run_allowed": len(main) >= MIN_MAIN,
            "parity": par, "parity_flagged": sorted(m for m, p in par.items() if p.get("flag"))}


def foreign_of(tag, main):
    """README D3 / A4 / A8 / A10: Qwen models take the 4th model's deltas (Llama or Phi-3.5) if it is a main model, else the first
    other main model in the order q3, q7, q15, q14a, qw3_8b, qw3_14a; the 4th model takes the first main model in the order
    q3, q15, q7, q14a, qw3_8b, qw3_14a."""
    if tag in SLOT4_TAGS:
        return next((m for m in ("q3", "q15", "q7", "q14a", "qw3_8b", "qw3_14a") if m in main), None)
    s4 = next((m for m in SLOT4_TAGS if m in main), None)
    return s4 or next((m for m in ("q3", "q7", "q15", "q14a", "qw3_8b", "qw3_14a") if m in main and m != tag), None)


def parity_compare(vllm_recs, hf_recs, max_disagree=PARITY_MAX_DISAGREE):
    """README A10: same prompts, greedy, two backends. Per kind (turn0, clean): exact raw-output agreement (stripped), parsed-answer
    agreement, accuracy per backend. flag = raw disagreement > 10% on the TURN-0 prompts (the pre-registered check). Clean-probe
    agreement is reported only: ~2,000-token prompts are sensitive to harmless kernel-level rounding (locally, bf16 vs fp16 in
    the same backend changed 20% of q15 clean outputs at equal accuracy)."""
    out = {}
    for kind in ("turn0", "clean"):
        a = {r["sample"]: r for r in vllm_recs if r["kind"] == kind}
        b = {r["sample"]: r for r in hf_recs if r["kind"] == kind}
        common = sorted(set(a) & set(b))
        if not common:
            continue
        n = len(common)
        out[kind] = {"n": n, "raw_agreement": sum(a[s]["raw"].strip() == b[s]["raw"].strip() for s in common) / n,
                     "parsed_agreement": sum(a[s]["parsed"] == b[s]["parsed"] for s in common) / n,
                     "accuracy_vllm": sum(a[s]["correct"] for s in common) / n, "accuracy_hf": sum(b[s]["correct"] for s in common) / n}
    flag = "turn0" not in out or 1 - out["turn0"]["raw_agreement"] > max_disagree
    return {"by_kind": out, "flag": flag, "max_disagreement": max_disagree}


def table(decision):
    """Plain-text table for the notebook: one line per model and decoding; * marks the decoding chosen by the rule."""
    L = [f"{'model':8} {'decoding':9} {'clean new-error [95% CI]':26} {'turn-0 acc':10} {'free-run step acc':18} {'passes rule':11} {'est. full-run h':15}",
         "-" * 102]
    for m, r in decision["rows"].items():
        if r["clean_new_error"] is None:
            L.append(f"{m:8} {'-':9} not available ({r['note']})")
            continue
        for d, v in r["by_decoding"].items():
            chosen = d == r["decoding"]
            ce = f"{100 * v['clean_new_error']:.1f}% [{100 * v['clean_new_error_ci'][0]:.1f}, {100 * v['clean_new_error_ci'][1]:.1f}]"
            est = f"{r['estimated_full_run_hours']:.1f}" if chosen and r.get("estimated_full_run_hours") else ""
            L.append(f"{m:8} {d + (' *' if chosen else ''):9} {ce:26} {100 * v['turn0_accuracy']:9.0f}% {100 * v['freerun_step_accuracy']:17.1f}% "
                     f"{('yes' if r['eligible'] else 'no') if chosen else '':11} {est:15}")
        th = r.get("think_tag_outputs") or {}
        if any(th.values()):
            L.append(f"{'':8} !!! outputs containing <think>/</think>: {th} (non-thinking mode expected none)")
    L += ["* = decoding chosen by the rule (greedy only if strictly lower clean error)",
          f"eligible: {decision['eligible']}   dropped by the cap of {MAX_MAIN}: {decision['dropped_by_cap']}",
          f"main models: {decision['main_models']}   decoding: {decision['decoding']}   full run allowed: {decision['full_run_allowed']}"]
    if decision["parity"]:
        L += ["", "BACKEND PARITY (greedy, same prompts; vLLM vs transformers):"]
        for m, p in decision["parity"].items():
            for k, v in p["by_kind"].items():
                L.append(f"  {m:8} {k:6} raw agreement {100 * v['raw_agreement']:5.1f}%  parsed agreement {100 * v['parsed_agreement']:5.1f}%  "
                         f"acc vLLM {100 * v['accuracy_vllm']:5.1f}%  acc transformers {100 * v['accuracy_hf']:5.1f}%")
        for m in decision["parity_flagged"]:
            L += ["!" * 102, f"!!! BACKEND PARITY FAILURE for {m}: vLLM and transformers disagree on more than "
                  f"{100 * PARITY_MAX_DISAGREE:.0f}% of greedy outputs for the same prompts - the backend itself may add errors !!!", "!" * 102]
    return "\n".join(L)
