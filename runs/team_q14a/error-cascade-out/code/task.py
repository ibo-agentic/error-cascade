"""Task rebuild of Sinha et al. (arXiv 2509.09677) key-value running sum, multi-turn, non-CoT, one key per turn (K = 1).
Prompt text is copied verbatim from the paper's public code (github.com/long-horizon-execution/measuring-execution,
commit d95e00975cae702ba99f15ad3bbdf83cb0c2f848, src/experiments/dict_sum/exp.py, _initialize_non_cot_templates,
working_capacity == 1). Dictionary: data/dictionary.json from huggingface.co/datasets/arvindh75/Long-Horizon-Execution
(revision 7e4901fbb42b88144a65782052d0c8d87a358edc). Pure Python; no model."""
import hashlib, itertools, json, random, re
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
DICT_SHA = "33d783c31d664d791a6ff08671b86775cac681768d2853987d528c30457c017e"
CODE_COMMIT = "d95e00975cae702ba99f15ad3bbdf83cb0c2f848"
DATASET_REV = "7e4901fbb42b88144a65782052d0c8d87a358edc"


def load_dictionary(path=None):
    p = Path(path) if path else DATA / "dictionary.json"
    raw = p.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DICT_SHA, "dictionary.json checksum mismatch"
    return json.loads(raw)


def start_template(dictionary):
    """Verbatim copy of the paper's non-CoT START_TEMPLATE for working_capacity == 1 (used as the system message)."""
    return (
        "You are an AI assistant. I will provide you with a dictionary and then give you keys one at a time. "
        "Your task is to keep a running total (starting from 0) by adding the value associated with each key I provide.\n\n"
        "For each key I provide, respond with the current total enclosed between <answer></answer> tags.\n\n"
        "Examples:\n"
        "Dictionary to maintain: {'apple': 5, 'banana': 0, 'cherry': 7, 'grape': -4, 'kiwi': 2, 'mango': -1}\n\n"
        "**User**: apple\n"
        "**Assistant**: <answer>5</answer>\n\n"
        "**User**: banana\n"
        "**Assistant**: <answer>5</answer>\n\n"
        "**User**: cherry\n"
        "**Assistant**: <answer>12</answer>\n\n"
        "**User**: grape\n"
        "**Assistant**: <answer>8</answer>\n\n"
        "**User**: kiwi\n"
        "**Assistant**: <answer>10</answer>\n\n"
        "**User**: mango\n"
        "**Assistant**: <answer>9</answer>\n\n"
        "Now, here is the actual task:"
        f"The dictionary to maintain:\n"
        f"{dictionary}\n"
        "Ready to start!\n"
        "IMPORTANT: DO NOT OUTPUT ANY OTHER TEXT OUTSIDE ANSWER TAGS. Do not perform any calculations. Only provide the final running sum OF ALL TURNS in <answer> tags.\n\n"
    )


def key_sets(dictionary, n, length, seed):
    """n key sequences of `length` keys, drawn uniformly WITH replacement (as the paper's random.choices)."""
    rng = random.Random(seed)
    keys = list(dictionary)
    return [rng.choices(keys, k=length) for _ in range(n)]


# ---- parsing: the paper's DictSumOutputParser.parse for one chunk ----
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
NOOP, INVALID = "<NoOp>", "<IncorrectFormat>"


def parse(text, enable_thinking=False):
    t = _THINK.sub("", str(text)).strip() if enable_thinking else str(text).strip()
    m = _ANSWER.search(t)
    if not m:
        return NOOP
    try:
        return int(m.group(1).strip())
    except ValueError:
        return INVALID


def classify(parsed, own_prev, value, injected_deltas=(), truncated=False):
    """README D4. A NEW error is a wrong UPDATE relative to the model's own previous state (the last state written in its
    history), not a wrong running state. Categories:
      correct     parsed == own_prev + value
      correction  parsed == own_prev + value - sum(S) for a non-empty subset S of the injected deltas still in the state
                  (the model undid one or more injected errors; not a new error in the main metric)
      wrong       any other integer
      noop / invalid / truncated   format failures (count as new errors, as in the paper)"""
    if truncated and not isinstance(parsed, int):
        return "truncated"
    if parsed == NOOP:
        return "noop"
    if parsed == INVALID:
        return "invalid"
    if parsed == own_prev + value:
        return "correct"
    ds = list(injected_deltas)
    for r in range(1, len(ds) + 1):
        for sub in itertools.combinations(ds, r):
            if parsed == own_prev + value - sum(sub):
                return "correction"
    return "wrong"


def is_new_error(category, strict=False):
    """Main metric: everything except correct and correction. Strict (sensitivity): corrections also count as errors."""
    if category == "correct":
        return False
    if category == "correction":
        return strict
    return True


def answer(n):
    """History format of an assistant turn (the paper keeps only the answer tag for non-CoT models)."""
    return f"<answer>{n}</answer>"
