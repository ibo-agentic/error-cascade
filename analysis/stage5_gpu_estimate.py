"""GPU-hour estimate for Stage 5 (Qwen2.5-14B-Instruct-AWQ on Kaggle T4 x2, vLLM 0.26.0, TP 2, max_model_len 8192), calibrated on the MEASURED Stage 4 run of the 7B sibling
(runs/stage4/qwen25_7b: same tokenizer, same prompts, same arms W0 / W1 / FU0 / FU1 at (K, L) = (2, 100), R = 40, same engine settings).
    python analysis/stage5_gpu_estimate.py
Method. (1) Measured 7B throughput = prompt tokens / generation seconds per arm kind (W: W0 and W1; F: FU0 and FU1) and for the two pilots, from the run's manifest (mean prompt tokens x n) and run.log
(seconds per arm); per-run overhead = wall-clock of the log (first marker to DONE) minus the summed generation seconds (precheck, download, model load, pilot start-up). (2) Prompt tokens of settings that were
not run are ESTIMATED from characters with a per-kind calibration on the measured (2, 100) / (2, 40) means: tokens = a x characters + 5 x messages, a fitted per kind on the real Stage 5 builders (the
Qwen2.5 tokenizer is the same for 7B and 14B, so token counts transfer). (3) 14B-AWQ speed factors, ASSUMPTIONS (nothing is measured for the 14B model): typical 2.0x slower than the 7B (prefill is compute
bound and the non-embedding parameters double: 13.1B vs 6.5B; the 4-bit Marlin kernel dequantises in registers, so weight bandwidth is not the limit); worst case 3.0x (a further 1.5x for Marlin's reduced
sm75 variant, fp16 only with 2 pipeline stages, and for the smaller KV cache: ~192 KiB of KV per token vs ~56 KiB for the 7B, so fewer concurrent sequences). Overhead: typical = the 7B's measured
overhead, worst case = 1.5x that. Typical = the first (K, L) = (2, 100) and R = 40 qualify; worst = every pilot setting tried (W at all six, F at all four R with K = 3), then the main run at the longest
settings ((3, 100) for W, K = 3 and R = 80 for F). A run that ends in NOT TESTABLE costs only the pilot (also printed). GPU-hours = wall-clock x 2 GPUs. A worst case above 11 h is flagged (the Kaggle
session limit is 12 h)."""
import json, re, sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis"))

GPUS, LIMIT_H, MSG_TOK = 2, 11.0, 5
SPEED_TYPICAL, SPEED_WORST, OVERHEAD_WORST = 2.0, 3.0, 1.5
REF = ROOT / "runs" / "stage4" / "qwen25_7b" / "extracted" / "results" / "stage4" / "qwen25_7b"


def measured():
    man = json.loads((REF / "run_manifest_stage4_qwen25_7b_main.json").read_text())
    log = (REF / "run.log").read_text(errors="replace")
    secs = {m.group(1) + "_" + m.group(2): int(m.group(3)) for m in re.finditer(r"(?m)^\S+ (main|pilotWK2_L100|pilotR40) (\w+): G1 acc [\d.]+, parse failures \d+, think-tag outputs \d+ \((\d+)s\)", log)}
    pt = man["prompt_tokens"]
    mean = {"main_" + a: v["mean"] for a, v in pt["main"].items()}
    n = {"main_" + a: v["n"] for a, v in pt["main"].items()}
    for tag, arm in (("pilotWK2_L100", "W0"), ("pilotR40", "FM0")):
        mean[f"{tag}_{arm}"], n[f"{tag}_{arm}"] = pt[tag][arm]["mean"], pt[tag][arm]["n"]
    t0 = datetime.strptime(re.search(r"===== stage4 qwen25_7b (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", log).group(1), "%Y-%m-%d %H:%M:%S")
    t1 = datetime.strptime(re.search(r"(\d\d:\d\d:\d\d) DONE stage 4", log).group(1), "%H:%M:%S").replace(year=t0.year, month=t0.month, day=t0.day)
    wall = (t1 - t0).total_seconds()
    thr = lambda keys: sum(mean[k] * n[k] for k in keys) / sum(secs[k] for k in keys)          # noqa: E731
    return {"thr_W": thr(["main_W0", "main_W1"]), "thr_F": thr(["main_FU0", "main_FU1"]), "thr_pilot_W": thr(["pilotWK2_L100_W0"]), "thr_pilot_F": thr(["pilotR40_FM0"]),
            "overhead_s": wall - sum(secs.values()), "wall_s": wall, "gen_s": sum(secs.values()), "mean_W": mean["main_W0"], "mean_F": (mean["main_FU0"] + mean["main_FU1"]) / 2}


def chars(msgs):
    return sum(len(m["content"]) for m in msgs), len(msgs)


def token_tables(m, n_probe=30):
    """Estimated mean prompt tokens for every candidate setting (per arm kind), calibrated per kind on the measured means."""
    from ec import sinha as S, stage5 as T
    from ec.task import load_dictionary
    D = load_dictionary()
    mod = S.paper_module(S.fetch_paper(ROOT / "runs" / "paper_code_d95e009"))
    doc = T.check_seeds()
    ws, fs = T.unit_seeds(doc, "W", n=n_probe), T.unit_seeds(doc, "F", n=n_probe)

    def mc(unit):                      # mean chars and messages of a unit's first arm
        c = [chars(x) for x in unit[next(iter(unit))]["msgs"]]
        return sum(a for a, _ in c) / len(c), sum(b for _, b in c) / len(c)
    cw, mw = mc(T.build_w_unit(ws, 2, 100, ("W0",)))
    cf, mf = mc(T.build_f_unit(mod, D, fs, 2, 40, ("FU0",)))
    aw, af = (m["mean_W"] - MSG_TOK * mw) / cw, (m["mean_F"] - MSG_TOK * mf) / cf
    w, f = {}, {}
    for K, L in T.SETTINGS_W:
        c, k = mc(T.build_w_unit(ws, K, L, ("W0",)))
        w[(K, L)] = aw * c + MSG_TOK * k
    for K in (1, 2, 3):
        for R in T.R_ORDER:
            c, k = mc(T.build_f_unit(mod, D, fs, K, R, ("FU0",)))
            f[(K, R)] = af * c + MSG_TOK * k
    return w, f, (aw, af)


def main():
    from ec import stage5 as T
    m = measured()
    w, f, (aw, af) = token_tables(m)
    print(f"measured on the Stage 4 qwen25_7b run (Kaggle T4 x2): throughput W {m['thr_W']:.0f} prompt tok/s, F {m['thr_F']:.0f}, pilot W {m['thr_pilot_W']:.0f}, pilot F {m['thr_pilot_F']:.0f}; "
          f"overhead {m['overhead_s'] / 60:.1f} min per run (wall {m['wall_s'] / 3600:.2f} h, generation {m['gen_s'] / 3600:.2f} h)")
    print(f"token model: W tokens = {aw:.4f} x chars + {MSG_TOK} x msgs, F tokens = {af:.4f} x chars + {MSG_TOK} x msgs (calibrated on the measured means {m['mean_W']:.0f} and {m['mean_F']:.0f})")
    for k, v in w.items():
        print(f"estimated mean prompt tokens W (K={k[0]}, L={k[1]}): {v:.0f}")
    for k, v in f.items():
        if k[0] in (2, 3):
            print(f"estimated mean prompt tokens F (K={k[0]}, R={k[1]}): {v:.0f}")
    nW, nF, npil = T.N_UNIT["W"], T.N_UNIT["F"], T.N_PILOT
    n_main_w, n_main_f = len(T.ARMS_W) * nW, len(T.ARMS_F) * nF
    sec7 = lambda toks, thr: toks / thr                                                                    # noqa: E731
    typ_gen7 = sec7(w[(2, 100)] * n_main_w, m["thr_W"]) + sec7(f[(2, 40)] * n_main_f, m["thr_F"]) + sec7(w[(2, 100)] * npil, m["thr_pilot_W"]) + sec7(f[(2, 40)] * npil, m["thr_pilot_F"])
    wmax = max(w, key=lambda k: w[k])
    fmax = max(((3, R) for R in T.R_ORDER), key=lambda k: f[k])
    worst_gen7 = sec7(w[wmax] * n_main_w, m["thr_W"]) + sec7(f[fmax] * n_main_f, m["thr_F"]) + sum(sec7(w[s] * npil, m["thr_pilot_W"]) for s in T.SETTINGS_W) + sum(sec7(f[(3, R)] * npil, m["thr_pilot_F"]) for R in T.R_ORDER)
    rep_gen7 = sum(sec7(w[s] * npil, m["thr_pilot_W"]) for s in T.SETTINGS_W)                              # no qualifying (K, L): stops after the W pilot
    ovh = m["overhead_s"]
    typ = (typ_gen7 * SPEED_TYPICAL + ovh) / 3600
    worst = (worst_gen7 * SPEED_WORST + ovh * OVERHEAD_WORST) / 3600
    rep = (rep_gen7 * SPEED_WORST + ovh * OVERHEAD_WORST) / 3600
    print(f"\nplan: {n_main_w + n_main_f} main prompts ({n_main_w} W + {n_main_f} F) + pilots (n = {npil} per setting: typical 1 + 1 settings; worst {len(T.SETTINGS_W)} + {len(T.R_ORDER)}); one notebook run = one model load")
    print(f"worst main settings: W {wmax} ({w[wmax]:.0f} tokens), F {fmax} ({f[fmax]:.0f} tokens)")
    print(f"7B-equivalent generation time: typical {typ_gen7 / 3600:.2f} h, worst {worst_gen7 / 3600:.2f} h")
    print(f"\n{'':32s} {'wall-clock h':>12s} {'GPU-h (x2)':>11s}")
    print(f"{'typical (first settings qualify)':32s} {typ:12.2f} {typ * GPUS:11.2f}")
    print(f"{'worst case (all pilots, longest)':32s} {worst:12.2f} {worst * GPUS:11.2f}" + ("   *** EXCEEDS 11 h (Kaggle limit 12 h) ***" if worst > LIMIT_H else "   (!) within 10% of the 11 h line" if worst > 0.9 * LIMIT_H else "   (under the 11 h line)"))
    print(f"{'NOT TESTABLE (W pilot only)':32s} {rep:12.2f} {rep * GPUS:11.2f}")
    print(f"assumptions: 14B-AWQ speed factor {SPEED_TYPICAL}x (typical) / {SPEED_WORST}x (worst) the measured 7B; overhead x1 / x{OVERHEAD_WORST}; token counts transfer from the 7B (same tokenizer); nothing on the 14B is measured")


if __name__ == "__main__":
    main()
