"""Scoring audit (Problem A): dump turn-0 and clean-probe examples as plain text with the exact rendered prompt, raw output,
parsed value and expected answer, using the project's own rendering/parsing code. Runs a local transformers reference
(any CUDA GPU or CPU) at a chosen dtype, greedy, so precision effects (T4 = fp16 only) can be separated from scoring.

    python tools/audit_turn0.py --model q3 --dtype bfloat16 --n 40 --dump 10 --out audit/
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ec import histories as H                                          # noqa: E402
from ec.gpu import MAX_TOK, MODELS, Renderer, stop_ids                  # noqa: E402
from ec.task import classify, key_sets, load_dictionary, parse, start_template  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--dump", type=int, default=10)
    ap.add_argument("--clean", action="store_true", help="also run the clean 50-turn probe (headroom measurement point)")
    ap.add_argument("--out", default="audit")
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    repo, rev, _, _ = MODELS[a.model]
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    rd = Renderer(tok, a.model)
    stop = stop_ids(repo, rev, tok)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = AutoModelForCausalLM.from_pretrained(repo, revision=rev, dtype=getattr(torch, a.dtype)).to(dev).eval()
    d = load_dictionary()
    system = start_template(d)
    ks = key_sets(d, a.n, H.N_TURNS + 1, H.SEED)          # identical key sets to the headroom check

    def gen(msgs):
        ids = torch.tensor([rd.ids(msgs)], device=dev)
        with torch.no_grad():
            o = m.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAX_TOK, min_new_tokens=2, do_sample=False,
                           eos_token_id=stop, pad_token_id=stop[0], temperature=None, top_p=None, top_k=None,
                           repetition_penalty=1.0)   # model generation_config sets 1.05-1.1; the run uses none (vLLM generation_config="vllm")
        return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.model}_{a.dtype}"
    lines, ok, t0 = [], 0, time.time()
    for s in range(a.n):
        key = ks[s][0]
        msgs = H.messages(system, {"turns": [], "probe_key": key})
        raw = gen(msgs)
        p = parse(raw)
        exp = d[key]
        ok += p == exp
        if s < a.dump:
            lines += [f"===== sample {s} | turn 0 | key {key!r} | expected = 0 + d[{key!r}] = {exp} | parsed {p!r} | "
                      f"{'CORRECT' if p == exp else 'WRONG'}",
                      "--- rendered prompt (chat template applied) ---" if s == 0 else
                      "--- rendered prompt: same system text as sample 0; tail only ---",
                      rd.text(msgs) if s == 0 else rd.text(msgs)[-80:],
                      "--- raw output ---", repr(raw), ""]
    res = {"model": a.model, "dtype": a.dtype, "device": torch.cuda.get_device_name() if dev == "cuda" else "cpu",
           "n": a.n, "turn0_accuracy": ok / a.n, "seconds": time.time() - t0}
    if a.clean:
        err = 0
        for s in range(a.n):
            h, _ = H.condition_history("a_clean", {"kind": "clean", "k": 0}, s, ks[s], d)
            raw = gen(H.messages(system, h))
            c = classify(parse(raw), h["own_prev"], h["probe_value"])
            err += c != "correct"
            if s < 3:
                lines += [f"===== clean probe sample {s} | own_prev {h['own_prev']} + d[{h['probe_key']!r}]={h['probe_value']} "
                          f"-> expected {h['own_prev'] + h['probe_value']} | raw {raw!r} | {c}", ""]
        res["clean_new_error"] = err / a.n
    (out / f"turn0_{tag}.txt").write_text("\n".join(lines), encoding="utf-8")
    (out / f"turn0_{tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
