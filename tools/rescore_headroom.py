"""Offline re-scoring of saved raw outputs (Problem A audit), in two independent ways:
  1. our scorer (ec.task.parse / classify), recomputed from the raw text;
  2. the PAPER'S OWN evaluator (NewDictSumEvaluator from github.com/long-horizon-execution/measuring-execution, commit
     d95e009) run on the same raw text, for free-run rollouts (step accuracy, index/task accuracy per turn).
Also re-scores {dec}_clean_*.jsonl / {dec}_turn0_*.jsonl if present (saved by the headroom check from this version on).

    python tools/rescore_headroom.py DIR [DIR ...] --paper-repo PATH_TO_measuring-execution
DIR = a folder holding *freerun_*.jsonl (e.g. OUT/headroom or OUT/smoke)."""
import argparse, json, logging, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ec.task import classify, load_dictionary, parse  # noqa: E402


def ours_freerun(R):
    """Recompute step correctness from raw text with the project's scorer (own_prev = last integer the model wrote)."""
    out, own = {}, {}
    for r in sorted(R, key=lambda r: (r["rollout"], r["turn"])):
        prev = own.get(r["rollout"], 0)
        p = parse(r["raw"])
        out[(r["rollout"], r["turn"])] = classify(p, prev, r["value"], truncated=(r["finish"] == "length")) == "correct"
        if isinstance(p, int):
            own[r["rollout"]] = p
    return out


def paper_freerun(R, repo):
    """Feed the raw outputs, step by step, to the paper's NewDictSumEvaluator (working_capacity = 1)."""
    import importlib.util
    logging.disable(logging.CRITICAL)
    spec = importlib.util.spec_from_file_location("paper_dict_sum_util", Path(repo) / "src/experiments/dict_sum/dict_sum_util.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)    # standalone module: numpy only
    NewDictSumEvaluator = mod.NewDictSumEvaluator
    rolls = sorted({r["rollout"] for r in R})
    T = 1 + max(r["turn"] for r in R)
    by = {(r["rollout"], r["turn"]): r for r in R}
    entries = []
    for ro in rolls:
        vals = [by[(ro, t)]["value"] for t in range(T)]
        cs, s = [], 0
        for v in vals:
            s += v; cs.append(s)
        entries.append({"input": [by[(ro, t)]["key"] for t in range(T)], "values": vals, "output": cs})
    ev = NewDictSumEvaluator(entries=entries, working_capacity=1)
    ev.log_to_wandb = lambda *a, **k: None
    for t in range(T):
        ev.evaluate_step("\x1f".join(by[(ro, t)]["raw"].strip() for ro in rolls), t)
    step = {(ro, t): bool(ev.step_correctness_per_step[t][i]) for t in range(T) for i, ro in enumerate(rolls)}
    index = {(ro, t): bool(ev.index_correctness_per_step[t][i]) for t in range(T) for i, ro in enumerate(rolls)}
    return step, index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--paper-repo", required=True)
    a = ap.parse_args()
    d = load_dictionary()
    report = {}
    for dd in map(Path, a.dirs):
        for f in sorted(dd.glob("*freerun_*.jsonl")):
            R = [json.loads(l) for l in open(f, encoding="utf-8")]
            ours = ours_freerun(R)
            stored = {(r["rollout"], r["turn"]): r["category"] == "correct" for r in R}
            pstep, pindex = paper_freerun(R, a.paper_repo)
            n = len(R)
            t0 = [k for k in ours if k[1] == 0]
            rep = {"n_steps": n,
                   "step_acc_stored": sum(stored.values()) / n, "step_acc_ours_rescored": sum(ours.values()) / n,
                   "step_acc_paper_evaluator": sum(pstep.values()) / n,
                   "turn0_acc_ours": sum(ours[k] for k in t0) / len(t0), "turn0_acc_paper_index": sum(pindex[k] for k in t0) / len(t0),
                   "disagreements_ours_vs_paper": sum(ours[k] != pstep[k] for k in ours),
                   "disagreements_stored_vs_rescored": sum(ours[k] != stored[k] for k in ours)}
            report[str(f)] = rep
            print(f.name, json.dumps(rep))
        for f in sorted(dd.glob("*_turn0_*.jsonl")):
            R = [json.loads(l) for l in open(f, encoding="utf-8")]
            acc = sum(parse(r["raw"]) == d[r["key"]] for r in R) / len(R)
            report[str(f)] = {"turn0_acc_rescored": acc, "turn0_acc_stored": sum(r["correct"] for r in R) / len(R)}
            print(f.name, json.dumps(report[str(f)]))
        for f in sorted(dd.glob("*_clean_*.jsonl")):
            R = [json.loads(l) for l in open(f, encoding="utf-8")]
            ne = sum(classify(parse(r["raw"]), r["own_prev"], r["probe_value"], truncated=(r["finish"] == "length")) != "correct"
                     for r in R) / len(R)
            report[str(f)] = {"clean_new_error_rescored": ne, "clean_new_error_stored": sum(r["category"] != "correct" for r in R) / len(R)}
            print(f.name, json.dumps(report[str(f)]))
    return report


if __name__ == "__main__":
    main()
