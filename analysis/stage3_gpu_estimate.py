"""GPU-hour estimate for Stage 3, per model, from the Stage 1c and contagion throughput logs (Kaggle T4 x2, vLLM, TP 2).
    python analysis/stage3_gpu_estimate.py
Method. (1) Throughput = prompt tokens / generation seconds, measured on Stage 1c (runs/stage1c: ~3k-token running-sum prompts) and on the frozen contagion run
(runs/contagion/greedy: every arm's recorded mean prompt tokens x n over its logged seconds, ~3.6k-token prompts); typical = the token-weighted contagion mean (the
closer match: the same prompt lengths and the same model), per-run overhead = (contagion log wall-clock) - (summed generation seconds): tokenisation precheck, model
download and load, pilot start-up. (2) Prompt tokens of the Stage 3 arms are estimated from characters with the Stage 1c calibration (as analysis/contagion_gpu_estimate.py;
no tokenizer offline), using the real Stage 3 builders. (3) Per model the unmeasured differences are covered by factors: typical = 1.0; worst case = token factor x speed factor
below, applied on top of the worst setting (all pilots needed, L = 100, R = 40). The factors are ASSUMPTIONS (only Qwen3-8B has been measured); the table says which.
GPU-hours = wall-clock x 2 GPUs. A model whose worst-case wall-clock exceeds 11 h is flagged (the Kaggle session limit is 12 h)."""
import json, re, sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis"))
import contagion_gpu_estimate as CE  # noqa: E402

GPUS, LIMIT_H = 2, 11.0
CONTAGION = ROOT / "runs" / "contagion" / "greedy" / "extracted" / "results" / "contagion"
# worst-case assumptions per model: (token factor vs the Qwen tokenizer, speed factor vs Qwen3-8B), with the reason
FACTORS = {"qwen3_8b": (1.0, 1.0, "measured model: Stage 1c / contagion runs"),
           "qwen25_7b": (1.10, 1.15, "same tokenizer family as Qwen3; 7.6B parameters; assumed up to 10% more tokens and 15% slower in the worst case"),
           "llama31_8b": (1.25, 1.25, "128k-vocab tokenizer (digits in groups of 3: probably FEWER tokens than Qwen, but assumed up to 25% more); 8.0B parameters, GQA"),
           "olmo3_7b": (1.25, 1.60, "tokenizer unknown offline (assumed up to 25% more tokens); config checked 2026-12-02: 32 layers, 32 KV heads (no GQA, ~512 KB of KV per token vs ~144 KB "
                                    "for Qwen3-8B), sliding window 4096 on 3 of 4 layers: far fewer concurrent sequences on 2 x T4, so a 60% slowdown is assumed in the worst case")}


def contagion_throughput():
    """Token-weighted prompt tok/s over the contagion run's main arms, and the per-run overhead from its log."""
    man = json.loads((CONTAGION / "run_manifest_contagion_greedy_main.json").read_text())
    log = (CONTAGION / "run.log").read_text(errors="replace")
    secs = {m.group(1): int(m.group(2)) for m in re.finditer(r"main (\w\d): G1 acc [\d.]+, parse failures \d+, think-tag outputs \d+ \((\d+)s\)", log)}
    pt = man["prompt_tokens"]["main"]
    toks = {a: pt[a]["mean"] * pt[a]["n"] for a in secs}
    all_secs = sum(int(m.group(1)) for m in re.finditer(r"\((\d+)s\)", "\n".join(l for l in log.splitlines() if "G1 acc" in l)))
    t0 = datetime.strptime(re.search(r"===== contagion greedy (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", log).group(1), "%Y-%m-%d %H:%M:%S")
    t1 = datetime.strptime(re.search(r"(\d\d:\d\d:\d\d) DONE contagion", log).group(1), "%H:%M:%S").replace(year=t0.year, month=t0.month, day=t0.day)
    wall = (t1 - t0).total_seconds()
    return {"tok_per_s": sum(toks.values()) / sum(secs.values()), "per_arm": {a: toks[a] / secs[a] for a in secs}, "overhead_s": wall - all_secs, "wall_s": wall, "gen_s": all_secs}


def estimate_tokens(n_probe=40):
    """Mean estimated prompt tokens per Stage 3 arm for the settings that matter: L in (100, 75, 50), R in (10, 20, 40)."""
    from ec import contagion as C, sinha as S, stage3 as T
    from ec.task import load_dictionary, start_template
    D = load_dictionary()
    system = start_template(D)
    T1 = CE.stage1c_throughput()
    ks = S.key_sequences(D, n_probe)
    ent = S.entries_for(D, ks)
    ch = [CE.chars_and_msgs(S.messages(system, e["input"], e["output"])) for e in ent]
    c1, m1 = sum(c for c, _ in ch) / n_probe, sum(m for _, m in ch) / n_probe
    a = (T1["mean_tokens"] - CE.MSG_TOK * m1) / c1
    mod = S.paper_module(S.fetch_paper(ROOT / "runs" / "paper_code_d95e009"))
    doc = T.check_seeds()
    est = {}
    tok = lambda msgs: a * sum(len(m["content"]) for m in msgs) + CE.MSG_TOK * len(msgs)          # noqa: E731
    for L in T.L_ORDER:
        for unit in ("A", "Au"):
            d = T.build_unit(mod, D, system, unit, T.unit_seeds(doc, unit, mod, D, n=n_probe), L, 20)
            for arm, v in d.items():
                est.setdefault(("L", L), {})[arm] = sum(tok(m) for m in v["msgs"]) / len(v["msgs"])
    for R in T.R_ORDER:
        for unit in ("F", "Nin", "Nout"):
            d = T.build_unit(mod, D, system, unit, T.unit_seeds(doc, unit, mod, D, R=R, n=n_probe), 100, R)
            for arm, v in d.items():
                est.setdefault(("R", R), {})[arm] = sum(tok(m) for m in v["msgs"]) / len(v["msgs"])
    return T1, a, est


def main():
    from ec import stage3 as T
    th = contagion_throughput()
    T1, a, est = estimate_tokens()
    print(f"Stage 1c: {T1['tok_per_s']:.0f} prompt tok/s (generation only), overhead {T1['overhead_s']:.0f} s per run; calibration {a:.4f} tokens/char")
    print(f"contagion run: {th['tok_per_s']:.0f} prompt tok/s token-weighted ({', '.join(f'{k} {v:.0f}' for k, v in th['per_arm'].items())}); wall {th['wall_s'] / 3600:.2f} h = "
          f"generation {th['gen_s'] / 3600:.2f} h + overhead {th['overhead_s'] / 60:.0f} min (precheck, download, load, pilot start-up)")
    for key, e in est.items():
        print(f"estimated mean prompt tokens, {key[0]} = {key[1]}: " + ", ".join(f"{k} {v:.0f}" for k, v in e.items()))
    eta = {arm: T.N_UNIT[T.UNIT_OF[arm]] for arm in T.ARMS}
    thr, ovh = th["tok_per_s"], th["overhead_s"]

    def tokens(L, R, pilots_L, pilots_R):
        main = sum(est[("L", L)][a_] * eta[a_] for a_ in T.ARMS_A) + sum(est[("R", R)][a_] * eta[a_] for a_ in T.ARMS_C)
        pl = sum(est[("L", x)]["A0"] * T.N_PILOT for x in pilots_L)
        pr = sum((est[("R", x)]["F0"] + est[("R", x)]["Nout0"]) * T.N_PILOT for x in pilots_R)
        return main, pl + pr
    prompts_main = sum(eta.values())
    print(f"\nplan per model: {prompts_main} main prompts (A arms {sum(eta[x] for x in T.ARMS_A)}, contagion arms {sum(eta[x] for x in T.ARMS_C)}) + pilots "
          f"(typical 50 + 100 prompts; worst 150 + 300); one notebook run = one model load")
    main_t, pil_t = tokens(100, 20, (100,), (20,))
    wmain_t, wpil_t = tokens(100, 40, T.L_ORDER, T.R_ORDER)
    print(f"{'model':12s} {'typical wall h':>14s} {'typical GPU-h':>13s} {'worst wall h':>13s} {'worst GPU-h':>12s}  note")
    rows = {}
    for m in T.MODELS:
        tf, sf, why = FACTORS[m]
        typ = ((main_t + pil_t) / thr + ovh) / 3600
        worst = ((wmain_t + wpil_t) * tf / (thr / sf) + ovh * 1.5) / 3600           # overhead x 1.5: a 15 GB download on a slow day
        flag = ("  *** WORST CASE EXCEEDS 11 h WALL-CLOCK (Kaggle limit 12 h): split the run (resume) ***" if worst > LIMIT_H
                else "  (!) worst case within 10% of the 11 h line: watch the pilot's first arm timing" if worst > 0.9 * LIMIT_H else "")
        rows[m] = (typ, worst)
        print(f"{m:12s} {typ:14.2f} {typ * GPUS:13.2f} {worst:13.2f} {worst * GPUS:12.2f}  " + ("[ONE combined run: for reference only, OLMo now runs as two notebooks, see below] " if m in T.SPLIT_MODELS else "") + f"{why}{flag}")
    # OLMo runs as two notebooks (amendment v1): each part is its own run on its own account, with its own model load and its own 11 h line
    tf, sf, why = FACTORS["olmo3_7b"]
    mainA = sum(est[("L", 100)][a_] * eta[a_] for a_ in T.ARMS_A); mainA_w = mainA
    pilA, pilA_w = est[("L", 100)]["A0"] * T.N_PILOT, sum(est[("L", x)]["A0"] * T.N_PILOT for x in T.L_ORDER)
    mainB, mainB_w = (sum(est[("R", 20)][a_] * eta[a_] for a_ in T.ARMS_C), sum(est[("R", 40)][a_] * eta[a_] for a_ in T.ARMS_C))
    pilB, pilB_w = ((est[("R", 20)]["F0"] + est[("R", 20)]["Nout0"]) * T.N_PILOT, sum((est[("R", x)]["F0"] + est[("R", x)]["Nout0"]) * T.N_PILOT for x in T.R_ORDER))
    print("\nOLMo split (each part = one notebook run = one model load):")
    parts = {}
    for name, typ_tok, worst_tok, what in (("part A", mainA + pilA, mainA + pilA_w, "pilot over L on A0 + A0 A1 A2 A3 A0u A1u (2400 prompts)"),
                                           ("part B", mainB + pilB, mainB_w + pilB_w, "pilot over R on F0 / Nout0 + F0 F1 Nin0 Nin1 Nout0 Nout1 (2800 prompts)")):
        typ = (typ_tok / thr + ovh) / 3600
        worst = (worst_tok * tf / (thr / sf) + ovh * 1.5) / 3600
        parts[name] = (typ, worst)
        flag = "  *** EXCEEDS 11 h ***" if worst > LIMIT_H else ""
        print(f"  olmo3_7b {name}: typical {typ:.2f} h wall-clock ({typ * GPUS:.2f} GPU-h), WORST CASE {worst:.2f} h wall-clock ({worst * GPUS:.2f} GPU-h)  [{what}]{flag}")
    rows["olmo3_7b"] = (sum(v[0] for v in parts.values()), sum(v[1] for v in parts.values()))
    for fallback, label in (("llama31_8b", "with Llama"), ("olmo3_7b", "with the Olmo fallback instead of Llama")):
        ms = ("qwen3_8b", fallback, "qwen25_7b")
        ty, wo = sum(rows[m][0] for m in ms), sum(rows[m][1] for m in ms)
        print(f"\nthree models {label}: typical {ty:.1f} wall-clock h = {GPUS * ty:.1f} GPU-hours; worst case {wo:.1f} h = {GPUS * wo:.1f} GPU-hours (one notebook run per model, each on its own account)")
    print("(typical = L = 100 and R = 20 qualify; worst = all pilots needed, L = 100, R = 40, token and speed factors above, overhead x 1.5; the draft's 8-10 GPU-hours / 4-5 h estimate is the typical case; "
          "estimate +-25% for the Qwen3 numbers, the other models' factors are assumptions until a pilot is run)")


if __name__ == "__main__":
    main()
