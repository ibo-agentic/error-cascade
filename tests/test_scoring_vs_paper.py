"""Scoring audit regression (Problem A): our step scoring must equal the paper's evaluator (NewDictSumEvaluator,
measuring-execution commit d95e009) on real model outputs and on hand cases.
Fixture: the Kaggle smoke free run of Qwen2.5-1.5B (20 rollouts x 50 turns, T 0.7, vLLM 0.26.0, raw text saved).
The paper's evaluator gave step accuracy 0.015 and turn-0 accuracy 0.30 on it, with 0 per-step disagreements with ours.
If PAPER_REPO points to a checkout of that repo, the paper's evaluator is re-run live on both.
Run: python tests/test_scoring_vs_paper.py"""
import json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from ec.task import NOOP, load_dictionary, parse  # noqa: E402
from rescore_headroom import ours_freerun, paper_freerun  # noqa: E402

D = load_dictionary()
PAPER = os.environ.get("PAPER_REPO")


def rollouts(seqs):
    return [{"rollout": r, "turn": t, "key": k, "value": D[k], "raw": raw, "finish": "stop"}
            for r, seq in enumerate(seqs) for t, (k, raw) in enumerate(seq)]


# hand cases (paper rules): step 0 starts from 0; a NoOp keeps the model's previous integer state; the FIRST <answer> tag
# counts; a correct update from a wrong own state is a correct step; the true running sum after an own error is NOT.
# drive=-45 alone=46 adult=84 apple=2
HAND = rollouts([
    [("drive", "<answer>-45</answer>"), ("alone", "no tag"), ("adult", "<answer>39</answer><answer>1</answer>"),
     ("apple", "<answer>41</answer>")],                                   # T, F (noop), T (-45+84), T
    [("drive", "<answer>-44</answer>"), ("alone", "<answer>2</answer>"), ("adult", "<answer>85</answer>"),
     ("apple", "<answer>-1</answer>")],                                   # F, T (-44+46), F (true sum 85 != 2+84), F
])
WANT = [True, False, True, True, False, True, False, False]
o = ours_freerun(HAND)
assert [o[(r, t)] for r in (0, 1) for t in range(4)] == WANT, o
assert parse("no tag") == NOOP and parse("<answer>39</answer><answer>1</answer>") == 39
if PAPER:
    p, _ = paper_freerun(HAND, PAPER)
    assert [p[(r, t)] for r in (0, 1) for t in range(4)] == WANT, p
print("ok  hand cases (own-state step accuracy, NoOp carry-over, first tag)" + (" = paper evaluator (live)" if PAPER else ""))

# real outputs: Kaggle smoke free run
F = ROOT / "runs/kaggle_smoke/error-cascade-out/smoke/freerun_q15.jsonl"
if F.exists():
    R = [json.loads(l) for l in open(F, encoding="utf-8")]
    o = ours_freerun(R)
    stored = {(r["rollout"], r["turn"]): r["category"] == "correct" for r in R}
    assert o == stored                                                    # stored categories reproducible from raw text
    assert sum(o.values()) == 15 and sum(o[k] for k in o if k[1] == 0) == 6   # 0.015 step acc, 0.30 turn-0 (paper evaluator values)
    for r in R:                                                           # expected answer = own previous state + d[key]
        assert r["value"] == D[r["key"]]
    if PAPER:
        p, idx = paper_freerun(R, PAPER)
        assert p == o and all(idx[k] == o[k] for k in o if k[1] == 0)
    print("ok  smoke free run (1000 steps): our scoring == stored" + (" == paper evaluator (live)" if PAPER else " (paper values pinned)"))
else:
    print("skip smoke fixture (runs/kaggle_smoke not present)")
print("all scoring-vs-paper tests passed")
