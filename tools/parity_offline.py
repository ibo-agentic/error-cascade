"""README A10: compare a local transformers run with the Kaggle backends on the EXACT saved prompts (token ids).
    python tools/parity_offline.py OUT/parity --model q15 --dtype bfloat16
Reads prompts_{model}.jsonl, runs greedy locally (ec.gpu decoding settings: MAX_TOK, MIN_TOK, stop tokens), writes
parity_local-{dtype}_{model}.jsonl next to them and prints ec.selection.parity_compare against every parity_*_{model}.jsonl."""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ec.gpu import MAX_TOK, MODELS, HFBackend, req_seed, stop_ids  # noqa: E402
from ec.selection import parity_compare  # noqa: E402
from ec.task import parse  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir"); ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"]); ap.add_argument("--bs", type=int, default=4)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    d = Path(a.dir)
    P = [json.loads(l) for l in open(d / f"prompts_{a.model}.jsonl", encoding="utf-8")]
    repo, rev = MODELS[a.model][:2]
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = AutoModelForCausalLM.from_pretrained(repo, revision=rev, dtype=getattr(torch, a.dtype)).to(dev).eval()
    be = HFBackend(repo, rev, 1, 8192, stop_ids(repo, rev, tok), model=m, tok=tok, bs=a.bs)
    res = be.generate([p["ids"] for p in P], 0.0, MAX_TOK, [req_seed(p["sample"]) for p in P])
    recs = [{"kind": p["kind"], "sample": p["sample"], "expected": p["expected"], "raw": x[0],
             "parsed": q if isinstance(q, int) else None, "correct": q == p["expected"], "n_out_tokens": x[1], "finish": x[2]}
            for p, x in zip(P, res) for q in [parse(x[0])]]
    out = d / f"parity_local-{a.dtype}_{a.model}.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    for f in sorted(d.glob(f"parity_*_{a.model}.jsonl")):
        if f != out:
            other = [json.loads(l) for l in open(f, encoding="utf-8")]
            print(f"local {a.dtype} vs {f.name}:", json.dumps(parity_compare(other, recs)))


if __name__ == "__main__":
    main()
