"""GPU-hour estimate for the contagion test from the Stage 1c throughput (Kaggle T4 x2, Qwen3-8B, vLLM, ~99 turns, n = 400 per p).
    python analysis/contagion_gpu_estimate.py
Method: Stage 1c's prompt-token throughput (prompt tokens / wall seconds, generation only, mean over its six p values) and its per-run overhead (model load,
from the exit-code line of run.log minus the summed generation time). Our prompts are not tokenised here (no tokenizer offline): token counts are
estimated from characters with a Stage 1c calibration, tokens = a * characters + 5 * messages (chat-template overhead), a fitted on Stage 1c's own
recorded mean of prompt tokens. Greedy decoding costs the same as T = 0.7 (outputs are ~10 tokens). GPU-hours = wall-clock x 2 GPUs."""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
S1C = ROOT / "runs" / "stage1c" / "extracted" / "stage1c-out"
GPUS, MSG_TOK = 2, 5


def stage1c_throughput():
    meta = json.loads((S1C / "meta_stage1c.json").read_text())
    wall = sum(meta["timings_s"].values())
    ptok = sum(meta["prompt_tokens"].values())
    m = re.findall(r"exit code 0 after (\d+) s", (S1C / "run.log").read_text(errors="replace"))
    overhead = (float(m[-1]) - wall) if m else 300.0
    n = meta["n"] * len(meta["timings_s"])
    return {"wall_s": wall, "prompt_tokens": ptok, "tok_per_s": ptok / wall, "overhead_s": overhead, "prompts": n, "mean_tokens": ptok / n}


def chars_and_msgs(msgs):
    return sum(len(m["content"]) for m in msgs), len(msgs)


def estimate(n_probe=40):
    from ec import contagion as C, sinha as S
    from ec.task import load_dictionary, start_template
    D = load_dictionary()
    system = start_template(D)
    T = stage1c_throughput()
    ks = S.key_sequences(D, n_probe)
    ent = S.entries_for(D, ks)
    ch = [chars_and_msgs(S.messages(system, e["input"], e["output"])) for e in ent]
    c1, m1 = sum(c for c, _ in ch) / n_probe, sum(m for _, m in ch) / n_probe
    a = (T["mean_tokens"] - MSG_TOK * m1) / c1                     # tokens per character, calibrated on Stage 1c's recorded prompt tokens
    mod = S.paper_module(S.fetch_paper(ROOT / "runs" / "paper_code_d95e009"))
    seeds = C.select_seeds(json.loads(C.SEEDS_FILE.read_text()), "greedy", "main", n_probe)
    est = {}
    for R in C.R_ORDER:
        data = C.build_arms(mod, D, seeds, system, "greedy", C.ARMS, R, n_probe)
        for arm, v in data.items():
            cm = [chars_and_msgs(m) for m in v["msgs"]]
            est.setdefault(R, {})[arm] = a * sum(c for c, _ in cm) / len(cm) + MSG_TOK * sum(m for _, m in cm) / len(cm)
    return T, a, est


def hours(tok, T, runs=1):
    wall = tok / T["tok_per_s"] + T["overhead_s"] * runs
    return wall / 3600, wall / 3600 * GPUS


def main():
    from ec import contagion as C
    T, a, est = estimate()
    print(f"Stage 1c: {T['prompts']} prompts, mean {T['mean_tokens']:.0f} prompt tokens, generation wall {T['wall_s']:.0f} s "
          f"-> {T['tok_per_s']:.0f} prompt tok/s on T4 x2; per-run overhead (model load etc.) {T['overhead_s']:.0f} s; calibration {a:.4f} tokens/char")
    for R, e in est.items():
        print(f"estimated mean prompt tokens, R = {R:2d}: " + ", ".join(f"{k} {v:.0f}" for k, v in e.items()))
    rows = {}

    def tok(R, n):
        return sum(est[R][k] * v for k, v in n.items())

    def pilot_tok(Rs):
        return sum(tok(R, {"F0": C.N_PILOT, "N0": C.N_PILOT}) for R in Rs)

    nf, npg = C.n_arms("greedy")
    nft, npt = C.n_arms("t07")
    print(f"\nplan: pilot F0 + N0, n = {C.N_PILOT} each, R = 20 (then 40, 10 only if needed); main greedy F/N n = {nf}, P n = {npg}; fallback: pilot again + all six arms n = {nft}")
    print(f"{'unit':58s} {'prompts':>7s} {'prompt tok':>11s} {'wall h (T4 x2)':>15s} {'GPU-hours':>10s}")
    for label, Rs in (("pilot, R = 20 qualifies", (20,)), ("pilot, R = 20 and 40 needed", (20, 40)), ("pilot, all three R (marginal)", (20, 40, 10))):
        tk = pilot_tok(Rs); w, g = hours(tk, T, 0)
        rows[label] = g
        print(f"{label:58s} {2 * C.N_PILOT * len(Rs):7d} {tk / 1e6:10.2f}M {w:15.2f} {g:10.2f}")
    for R in C.R_ORDER:
        n = {"F0": nf, "F1": nf, "N0": nf, "N1": nf, "P0": npg, "P1": npg}
        tk = tok(R, n); w, g = hours(tk, T, 0)
        rows[f"main greedy R = {R}"] = g
        print(f"{f'main greedy (4 x {nf} F/N + 2 x {npg} P), R = {R}':58s} {sum(n.values()):7d} {tk / 1e6:10.2f}M {w:15.2f} {g:10.2f}")
    for R in C.R_ORDER:
        n = {k: nft for k in C.ARMS}
        tk = tok(R, n); w, g = hours(tk, T, 0)
        rows[f"fallback R = {R}"] = g
        print(f"{f'fallback t07 main (6 x {nft}), R = {R}':58s} {sum(n.values()):7d} {tk / 1e6:10.2f}M {w:15.2f} {g:10.2f}")
    one_run = lambda extra_tok: hours(extra_tok, T, 1)[1]      # one notebook run = one model load; the pilot shares it with the main run   # noqa: E731
    g_typ = one_run(pilot_tok((20,)) + tok(20, {"F0": nf, "F1": nf, "N0": nf, "N1": nf, "P0": npg, "P1": npg}))
    g_worst = one_run(pilot_tok((20, 40, 10)) + tok(40, {"F0": nf, "F1": nf, "N0": nf, "N1": nf, "P0": npg, "P1": npg}))
    f_typ = one_run(pilot_tok((20,)) + tok(20, {k: nft for k in C.ARMS}))
    f_worst = one_run(pilot_tok((20, 40, 10)) + tok(40, {k: nft for k in C.ARMS}))
    print(f"\nGREEDY RUN (pilot + main, one notebook run incl. model load): typical (R = 20 qualifies) {g_typ:.2f} GPU-hours, worst case (all three R, main at R = 40) {g_worst:.2f}")
    print(f"FALLBACK RUN (pilot + main, separate notebook run): typical {f_typ:.2f} GPU-hours, worst case {f_worst:.2f}")
    print(f"both runs, typical {g_typ + f_typ:.2f}, worst {g_worst + f_worst:.2f} GPU-hours (GPU-hours = wall-clock x 2 GPUs; wall-clock = half)")
    print("(estimate: +-25% for tokenisation differences of reversed words / digits vs Stage 1c numeric turns; the notebook prints the real per-arm token means)")


if __name__ == "__main__":
    main()
