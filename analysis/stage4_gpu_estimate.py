"""GPU-hour estimate for Stage 4, per model, from the contagion run's measured throughput (Kaggle T4 x2, vLLM, TP 2; the same method and factors as analysis/stage3_gpu_estimate.py, imported).
    python analysis/stage4_gpu_estimate.py            (optional: STAGE4_TOKDIR=<dir with Qwen_Qwen2.5-7B-Instruct.json> and the `tokenizers` package on the path -> real Qwen token counts;
                                                       otherwise tokens are estimated from characters, tokens = 0.4076 x characters + 5 x messages, the Stage 1c calibration)
Plan per model: 3 x 400 + 4 x 600 = 3,600 main prompts + the pilots (n = 100 per setting: W0 at up to 6 (K, L) settings; FM0 at up to 4 R values) in ONE notebook run (one model load).
Typical = the first setting qualifies ((K, L) = (2, 100), R = 40). Worst case = all pilot settings tried (W at all six, F at all four R with K = 3), the main run at the longest settings
(the longest W setting, (3, 100); K = 3 and R = 80 for F), the token and speed factors per model (Stage 3's, plus Granite's), overhead x 1.5. A model that ends in REPLACE MODEL costs only the pilot (also printed). Flags a model whose worst case exceeds 11 h wall-clock
(the Kaggle session limit is 12 h). GPU-hours = wall-clock x 2 GPUs."""
import os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis"))
import contagion_gpu_estimate as CE  # noqa: E402
import stage3_gpu_estimate as E3  # noqa: E402

GPUS, LIMIT_H = 2, 11.0
FACTORS = {**E3.FACTORS, "granite33_8b": (1.30, 1.30, "config checked 2026-12-03: 40 layers, 8 KV heads (GQA, ~160 KB of KV per token, like Qwen3-8B), 8.17B parameters; 49k-vocabulary tokenizer: assumed up to 30% more "
                                               "tokens than Qwen and up to 30% slower in the worst case")}      # worst-case assumptions: (token factor, speed factor, reason); only Qwen3-8B is measured


def token_fn():
    d = os.environ.get("STAGE4_TOKDIR")
    f = Path(d) / "Qwen_Qwen2.5-7B-Instruct.json" if d else None
    if f and f.exists():
        try:
            from tokenizers import Tokenizer
            tk = Tokenizer.from_file(str(f))
            return (lambda msgs: len(tk.encode("".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs) + "<|im_start|>assistant\n").ids)), "real Qwen tokenizer.json counts"
        except ImportError:
            pass
    return (lambda msgs: 0.4076 * sum(len(m["content"]) for m in msgs) + CE.MSG_TOK * len(msgs)), "ESTIMATE from characters (0.4076 tokens/char + 5 per message)"


def mean_tokens(n_probe=30):
    from ec import sinha as S, stage4 as T
    from ec.task import load_dictionary
    D = load_dictionary()
    mod = S.paper_module(S.fetch_paper(ROOT / "runs" / "paper_code_d95e009"))
    doc = T.check_seeds()
    tok, how = token_fn()
    ws, fs = T.unit_seeds(doc, "W", n=n_probe), T.unit_seeds(doc, "F", n=n_probe)
    w, f = {}, {}
    for K, L in T.SETTINGS_W:
        d = T.build_w_unit(ws, K, L)
        w[(K, L)] = {a: sum(tok(m) for m in v["msgs"]) / len(v["msgs"]) for a, v in d.items()}
    for K in (1, 2, 3):
        for R in T.R_ORDER:
            d = T.build_f_unit(mod, D, fs, K, R)
            f[(K, R)] = {a: sum(tok(m) for m in v["msgs"]) / len(v["msgs"]) for a, v in d.items()}
    return w, f, how


def main():
    from ec import stage4 as T
    th = E3.contagion_throughput()
    w, f, how = mean_tokens()
    thr, ovh = th["tok_per_s"], th["overhead_s"]
    print(f"throughput from the contagion run: {thr:.0f} prompt tok/s token-weighted; overhead {ovh / 60:.0f} min per run (precheck, download, load, pilot start-up); tokens: {how}")
    for k, v in w.items():
        print(f"mean prompt tokens W (K={k[0]}, L={k[1]}): " + ", ".join(f"{a} {x:.0f}" for a, x in v.items()))
    for k, v in f.items():
        if k[0] in (2, 3):
            print(f"mean prompt tokens F (K={k[0]}, R={k[1]}): " + ", ".join(f"{a} {x:.0f}" for a, x in v.items()))
    nW, nF, npil = T.N_UNIT["W"], T.N_UNIT["F"], T.N_PILOT

    def main_tokens(wk, fk):
        return sum(w[wk][a] * nW for a in T.ARMS_W) + sum(f[fk][a] * nF for a in T.ARMS_F)
    typ_main = main_tokens((2, 100), (2, 40))
    typ_pilot = w[(2, 100)]["W0"] * npil + f[(2, 40)]["FM0"] * npil
    wmax = max(w, key=lambda k: sum(w[k].values()))
    fmax = max(((3, R) for R in T.R_ORDER), key=lambda k: sum(f[k].values()))
    worst_main = main_tokens(wmax, fmax)
    print(f"worst main settings: W {wmax}, F {fmax}")
    worst_pilot = sum(w[s]["W0"] * npil for s in T.SETTINGS_W) + sum(f[(3, R)]["FM0"] * npil for R in T.R_ORDER)
    replace_pilot = sum(w[s]["W0"] * npil for s in T.SETTINGS_W)                          # a model with no qualifying (K, L) stops after the W pilot
    print(f"\nplan per model: {sum(T.N_UNIT[T.UNIT_OF[a]] for a in T.ARMS)} main prompts ({3 * nW} W + {4 * nF} F) + pilots (n = {npil} per setting: typical 1 + 1 settings; worst {len(T.SETTINGS_W)} + {len(T.R_ORDER)} settings); one notebook run = one model load")
    print(f"{'model':12s} {'typical wall h':>14s} {'typical GPU-h':>13s} {'worst wall h':>13s} {'worst GPU-h':>12s} {'REPLACE wall h':>15s}  note")
    rows = {}
    for m in T.MODELS:
        tf, sf, why = FACTORS[m]
        typ = ((typ_main + typ_pilot) / thr + ovh) / 3600
        worst = ((worst_main + worst_pilot) * tf / (thr / sf) + ovh * 1.5) / 3600
        rep = (replace_pilot * tf / (thr / sf) + ovh * 1.5) / 3600
        flag = ("  *** WORST CASE EXCEEDS 11 h WALL-CLOCK (Kaggle limit 12 h) ***" if worst > LIMIT_H else "  (!) worst case within 10% of the 11 h line" if worst > 0.9 * LIMIT_H else "")
        rows[m] = (typ, worst, rep)
        print(f"{m:12s} {typ:14.2f} {typ * GPUS:13.2f} {worst:13.2f} {worst * GPUS:12.2f} {rep:15.2f}  {why[:70]}{flag}")
    main3 = ("qwen3_8b", "llama31_8b", "qwen25_7b")
    for m in T.MODELS:
        pass
    ty, wo = sum(rows[m][0] for m in main3), sum(rows[m][1] for m in main3)
    print(f"\nthree main models: typical {ty:.1f} wall-clock h = {GPUS * ty:.1f} GPU-hours; worst case {wo:.1f} h = {GPUS * wo:.1f} GPU-hours (one notebook run per model, each on its own account); "
          f"each replacement model (olmo3_7b up to {rows['olmo3_7b'][1]:.1f} h, granite33_8b up to {rows['granite33_8b'][1]:.1f} h worst case) is run only if a model before it on the list reports REPLACE MODEL")
    print("every notebook's worst case: " + ", ".join(f"{m} {r[1]:.1f} h" for m, r in rows.items()) + f" -> {'ALL UNDER 11 h' if all(r[1] < LIMIT_H for r in rows.values()) else 'SOME OVER 11 h (flagged above)'}")
    print("(typical: the first (K, L) and R qualify; worst: all pilot settings, longest main settings, token and speed factors of analysis/stage3_gpu_estimate.py (assumptions for the unmeasured models), overhead x 1.5; "
          "every notebook's worst case is far below the Kaggle 12 h session limit unless flagged above)")


if __name__ == "__main__":
    main()
