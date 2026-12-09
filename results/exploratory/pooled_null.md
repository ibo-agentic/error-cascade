# Pooled cross-task estimate: [E] exploratory, post hoc

**Summary (plain English; HARM = clean minus wrong history, pp; positive = the wrong history hurt).**

1. Step 0 reproduced: all 25 frozen claims used here match the stored results to 0.1 pt, and every history and grade was re-derived from the raw outputs.
2. 9 of 11 unrelated-task rows are informative (clean accuracy at least 25%). Pooled HARM (random effects) = -0.33 pp, 95% CI [-0.84, +0.18]; marked rows -0.42 [-1.36, +0.53]; unmarked rows -0.38 [-0.95, +0.18].
3. Largest harm the pooled data cannot rule out (upper end of the 95% CI): all +0.18 pp, marked +0.53, unmarked +0.18. Equivalence margins passed by the pooled 90% CI (random effects): all: 2, 3, 4, 5; marked: 2, 3, 4, 5; unmarked: 2, 3, 4, 5 (pp).
4. The analytic interval treats rows as independent, but they come from only 4 models and some rows reuse the same sequences. Against the fixed-effect analytic width, resampling sequences widens the all-rows interval 1.06x, models 1.11x, both 1.91x, and a t interval across the model means 2.01x the random-effects width (crossed resampling, random-effects weights: 95% CI [-1.07, +0.41]); see section 4.
5. This is exploratory and post hoc: it pools nulls from different tasks, models and stages with small variation in design, uses a 25% floor that Stage 3 and contagion were not frozen under, and four models cannot support a precise between-model variance estimate.

Bootstrap: 10,000 resamples. Row CIs reuse each stage's frozen resampling (same seeds and indices as the frozen analysis), so they equal the frozen CIs. All other resampling uses seed 20261209.

## 0. Reproduction of the frozen headline numbers

The frozen loaders, the frozen `verify_and_regrade` (rebuilds every history and re-parses every raw output) and the frozen `analyze_records` were re-run on the raw outputs and compared with the stored results json.

| claim | n | recomputed HARM | stored HARM | recomputed 95% CI | stored 95% CI | max difference (pt) | match |
|---|---|---|---|---|---|---|---|
| Stage 3 Qwen3-8B S0 | 400 | +9.25 | +9.25 | [+4.50, +14.00] | [+4.50, +14.00] | 0.000 | yes |
| Stage 3 Llama-3.1-8B S0 | 400 | +3.00 | +3.00 | [+0.25, +6.00] | [+0.25, +6.00] | 0.000 | yes |
| Stage 3 Qwen2.5-7B S0 | 400 | +18.00 | +18.00 | [+13.00, +23.01] | [+13.00, +23.01] | 0.000 | yes |
| Stage 4 Qwen3-8B T0 | 400 | +7.75 | +7.75 | [+2.75, +12.75] | [+2.75, +12.75] | 0.000 | yes |
| Stage 4 Llama-3.1-8B T0 | 400 | +15.00 | +15.00 | [+10.25, +19.75] | [+10.25, +19.75] | 0.000 | yes |
| Stage 4 Qwen2.5-7B T0 | 400 | +11.75 | +11.75 | [+7.00, +16.50] | [+7.00, +16.50] | 0.000 | yes |
| Stage 5 Qwen2.5-14B-AWQ U0 | 400 | +7.50 | +7.50 | [+2.75, +12.25] | [+2.75, +12.25] | 0.000 | yes |
| Contagion Qwen3-8B H2 | 800 | +12.38 | +12.38 | [+9.12, +15.62] | [+9.12, +15.62] | 0.000 | yes |
| Stage 3 Qwen3-8B S5 | 400 | +36.50 | +36.50 | [+31.50, +41.50] | [+31.50, +41.50] | 0.000 | yes |
| Stage 3 Llama-3.1-8B S5 | 400 | +11.00 | +11.00 | [+7.75, +14.25] | [+7.75, +14.25] | 0.000 | yes |
| Stage 3 Qwen2.5-7B S5 | 400 | +50.00 | +50.00 | [+44.74, +55.00] | [+44.74, +55.00] | 0.000 | yes |
| Contagion Qwen3-8B H1 | 800 | +0.50 | +0.50 | [-1.12, +2.12] | [-1.12, +2.12] | 0.000 | yes |
| Stage 3 Qwen3-8B S3 | 600 | -1.33 | -1.33 | [-3.50, +0.67] | [-3.50, +0.67] | 0.000 | yes |
| Stage 3 Llama-3.1-8B S3 | 600 | +0.33 | +0.33 | [-0.83, +1.50] | [-0.83, +1.50] | 0.000 | yes |
| Stage 3 Qwen2.5-7B S3 | 600 | -2.50 | -2.50 | [-4.33, -0.67] | [-4.33, -0.67] | 0.000 | yes |
| Stage 4 Qwen3-8B T2 | 600 | -0.67 | -0.67 | [-2.00, +0.67] | [-2.00, +0.67] | 0.000 | yes |
| Stage 4 Llama-3.1-8B T2 | 600 | +0.50 | +0.50 | [-0.17, +1.33] | [-0.17, +1.33] | 0.000 | yes |
| Stage 4 Qwen2.5-7B T2 | 600 | -0.67 | -0.67 | [-1.83, +0.50] | [-1.83, +0.50] | 0.000 | yes |
| Stage 4 Qwen3-8B T3 | 600 | -0.83 | -0.83 | [-2.33, +0.50] | [-2.33, +0.50] | 0.000 | yes |
| Stage 4 Llama-3.1-8B T3 | 600 | -0.50 | -0.50 | [-1.33, +0.33] | [-1.33, +0.33] | 0.000 | yes |
| Stage 4 Qwen2.5-7B T3 | 600 | -0.33 | -0.33 | [-1.50, +0.83] | [-1.50, +0.83] | 0.000 | yes |
| Stage 5 Qwen2.5-14B-AWQ U1 | 600 | +0.33 | +0.33 | [-1.17, +1.83] | [-1.17, +1.83] | 0.000 | yes |
| Stage 3 Qwen3-8B S6 | 400 | -11.25 | -11.25 | [-15.75, -7.00] | [-15.75, -7.00] | 0.000 | yes |
| Stage 3 Llama-3.1-8B S6 | 400 | +1.00 | +1.00 | [-0.75, +2.75] | [-0.75, +2.75] | 0.000 | yes |
| Stage 3 Qwen2.5-7B S6 | 400 | +1.50 | +1.50 | [-1.75, +4.75] | [-1.75, +4.75] | 0.000 | yes |

## 1. Unit table

One row per (model, test). HARM and CIs: paired bootstrap over seeds (95% and 90% percentile intervals). 'informative' = clean accuracy at least 25%. SE is the bootstrap SD (the variance used for pooling = SE²). Marker: whether the first target-task turn after the unrelated history carries a 'New task:' header (contagion and Stage 3 'switch' template, Stage 4 FM) or not (Stage 4 FU, Stage 5 FU).

| group | stage | model | test | marker | n | clean % | wrong % | HARM (pp) | 95% CI | 90% CI | SE | clean-only / wrong-only correct | informative |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Same-task harm | Stage 3 | Qwen3-8B | S0 A0-A1 | - | 400 | 42.2 | 33.0 | +9.25 | [+4.50, +14.00] | [+5.25, +13.25] | 2.41 | 67 / 30 | yes |
| Same-task harm | Stage 3 | Llama-3.1-8B | S0 A0-A1 | - | 400 | 12.2 | 9.2 | +3.00 | [+0.25, +6.00] | [+0.50, +5.50] | 1.50 | 24 / 12 | no |
| Same-task harm | Stage 3 | Qwen2.5-7B | S0 A0-A1 | - | 400 | 61.0 | 43.0 | +18.00 | [+13.00, +23.01] | [+13.75, +22.25] | 2.59 | 96 / 24 | yes |
| Same-task harm | Stage 4 | Qwen3-8B | T0 W0-W1 | - | 400 | 55.2 | 47.5 | +7.75 | [+2.75, +12.75] | [+3.50, +12.00] | 2.53 | 69 / 38 | yes |
| Same-task harm | Stage 4 | Llama-3.1-8B | T0 W0-W1 | - | 400 | 48.2 | 33.2 | +15.00 | [+10.25, +19.75] | [+11.00, +19.00] | 2.43 | 81 / 21 | yes |
| Same-task harm | Stage 4 | Qwen2.5-7B | T0 W0-W1 | - | 400 | 44.8 | 33.0 | +11.75 | [+7.00, +16.50] | [+7.75, +15.75] | 2.44 | 73 / 26 | yes |
| Same-task harm | Stage 5 | Qwen2.5-14B-AWQ | U0 W0-W1 | - | 400 | 59.5 | 52.0 | +7.50 | [+2.75, +12.25] | [+3.50, +11.50] | 2.40 | 62 / 32 | yes |
| Shared-word leak | Contagion | Qwen3-8B | H2 N0-N1 | - | 800 | 40.6 | 28.2 | +12.38 | [+9.12, +15.62] | [+9.62, +15.12] | 1.68 | 148 / 49 | yes |
| Shared-word leak | Stage 3 | Qwen3-8B | S5 Nin0-Nin1 | - | 400 | 58.8 | 22.2 | +36.50 | [+31.50, +41.50] | [+32.25, +40.75] | 2.54 | 151 / 5 | yes |
| Shared-word leak | Stage 3 | Llama-3.1-8B | S5 Nin0-Nin1 | - | 400 | 14.5 | 3.5 | +11.00 | [+7.75, +14.25] | [+8.25, +13.75] | 1.69 | 47 / 3 | no |
| Shared-word leak | Stage 3 | Qwen2.5-7B | S5 Nin0-Nin1 | - | 400 | 72.0 | 22.0 | +50.00 | [+44.74, +55.00] | [+45.50, +54.25] | 2.68 | 209 / 9 | yes |
| Unrelated-task change | Contagion | Qwen3-8B | H1 F0-F1 | marked | 800 | 26.4 | 25.9 | +0.50 | [-1.12, +2.12] | [-0.88, +1.88] | 0.83 | 24 / 20 | yes |
| Unrelated-task change | Stage 3 | Qwen3-8B | S3 F0-F1 | marked | 600 | 22.7 | 24.0 | -1.33 | [-3.50, +0.67] | [-3.17, +0.33] | 1.06 | 16 / 24 | no |
| Unrelated-task change | Stage 3 | Llama-3.1-8B | S3 F0-F1 | marked | 600 | 8.5 | 8.2 | +0.33 | [-0.83, +1.50] | [-0.50, +1.33] | 0.58 | 7 / 5 | no |
| Unrelated-task change | Stage 3 | Qwen2.5-7B | S3 F0-F1 | marked | 600 | 40.0 | 42.5 | -2.50 | [-4.33, -0.67] | [-4.00, -1.00] | 0.95 | 9 / 24 | yes |
| Unrelated-task change | Stage 4 | Qwen3-8B | T2 FM0-FM1 | marked | 600 | 45.0 | 45.7 | -0.67 | [-2.00, +0.67] | [-1.83, +0.50] | 0.71 | 7 / 11 | yes |
| Unrelated-task change | Stage 4 | Llama-3.1-8B | T2 FM0-FM1 | marked | 600 | 41.2 | 40.7 | +0.50 | [-0.17, +1.33] | [+0.00, +1.17] | 0.37 | 4 / 1 | yes |
| Unrelated-task change | Stage 4 | Qwen2.5-7B | T2 FM0-FM1 | marked | 600 | 30.3 | 31.0 | -0.67 | [-1.83, +0.50] | [-1.67, +0.33] | 0.58 | 4 / 8 | yes |
| Unrelated-task change | Stage 4 | Qwen3-8B | T3 FU0-FU1 | unmarked | 600 | 45.5 | 46.3 | -0.83 | [-2.33, +0.50] | [-2.00, +0.33] | 0.72 | 7 / 12 | yes |
| Unrelated-task change | Stage 4 | Llama-3.1-8B | T3 FU0-FU1 | unmarked | 600 | 41.2 | 41.7 | -0.50 | [-1.33, +0.33] | [-1.17, +0.17] | 0.44 | 2 / 5 | yes |
| Unrelated-task change | Stage 4 | Qwen2.5-7B | T3 FU0-FU1 | unmarked | 600 | 28.2 | 28.5 | -0.33 | [-1.50, +0.83] | [-1.33, +0.67] | 0.58 | 5 / 7 | yes |
| Unrelated-task change | Stage 5 | Qwen2.5-14B-AWQ | U1 FU0-FU1 | unmarked | 600 | 60.0 | 59.7 | +0.33 | [-1.17, +1.83] | [-0.83, +1.50] | 0.74 | 11 / 9 | yes |
| Other (information only) | Stage 3 | Qwen3-8B | S6 Nout0-Nout1 | - | 400 | 33.2 | 44.5 | -11.25 | [-15.75, -7.00] | [-15.00, -7.50] | 2.24 | 20 / 65 | yes |
| Other (information only) | Stage 3 | Llama-3.1-8B | S6 Nout0-Nout1 | - | 400 | 6.0 | 5.0 | +1.00 | [-0.75, +2.75] | [-0.50, +2.50] | 0.93 | 9 / 5 | no |
| Other (information only) | Stage 3 | Qwen2.5-7B | S6 Nout0-Nout1 | - | 400 | 48.8 | 47.2 | +1.50 | [-1.75, +4.75] | [-1.25, +4.25] | 1.66 | 25 / 19 | yes |

Sources (raw outputs read, plus the frozen result file each row is checked against):

* Stage 3 Qwen3-8B S0 (A0 vs A1): `runs/stage3/qwen3_8b/extracted/results/stage3/qwen3_8b/stage3_qwen3_8b_main_A0.jsonl`, `runs/stage3/qwen3_8b/extracted/results/stage3/qwen3_8b/stage3_qwen3_8b_main_A1.jsonl`, `results/stage3/stage3_results_qwen3_8b.json`
* Stage 3 Llama-3.1-8B S0 (A0 vs A1): `runs/stage3/llama31_8b/extracted/results/stage3/llama31_8b/stage3_llama31_8b_main_A0.jsonl`, `runs/stage3/llama31_8b/extracted/results/stage3/llama31_8b/stage3_llama31_8b_main_A1.jsonl`, `results/stage3/stage3_results_llama31_8b.json`
* Stage 3 Qwen2.5-7B S0 (A0 vs A1): `runs/stage3/qwen25_7b/extracted/results/stage3/qwen25_7b/stage3_qwen25_7b_main_A0.jsonl`, `runs/stage3/qwen25_7b/extracted/results/stage3/qwen25_7b/stage3_qwen25_7b_main_A1.jsonl`, `results/stage3/stage3_results_qwen25_7b.json`
* Stage 4 Qwen3-8B T0 (W0 vs W1): `runs/stage4/qwen3_8b/extracted/results/stage4/qwen3_8b/stage4_qwen3_8b_main_W0.jsonl`, `runs/stage4/qwen3_8b/extracted/results/stage4/qwen3_8b/stage4_qwen3_8b_main_W1.jsonl`, `results/stage4/stage4_results_qwen3_8b.json`
* Stage 4 Llama-3.1-8B T0 (W0 vs W1): `runs/stage4/llama31_8b/extracted/results/stage4/llama31_8b/stage4_llama31_8b_main_W0.jsonl`, `runs/stage4/llama31_8b/extracted/results/stage4/llama31_8b/stage4_llama31_8b_main_W1.jsonl`, `results/stage4/stage4_results_llama31_8b.json`
* Stage 4 Qwen2.5-7B T0 (W0 vs W1): `runs/stage4/qwen25_7b/extracted/results/stage4/qwen25_7b/stage4_qwen25_7b_main_W0.jsonl`, `runs/stage4/qwen25_7b/extracted/results/stage4/qwen25_7b/stage4_qwen25_7b_main_W1.jsonl`, `results/stage4/stage4_results_qwen25_7b.json`
* Stage 5 Qwen2.5-14B-AWQ U0 (W0 vs W1): `runs/stage5/qwen25_14b_awq/extracted/results/stage5/qwen25_14b_awq/stage5_qwen25_14b_awq_main_W0.jsonl`, `runs/stage5/qwen25_14b_awq/extracted/results/stage5/qwen25_14b_awq/stage5_qwen25_14b_awq_main_W1.jsonl`, `results/stage5_results.json`
* Contagion Qwen3-8B H2 (N0 vs N1): `runs/contagion/greedy/extracted/results/contagion/contagion_greedy_main_N0.jsonl`, `runs/contagion/greedy/extracted/results/contagion/contagion_greedy_main_N1.jsonl`, `results/contagion_results.json`
* Stage 3 Qwen3-8B S5 (Nin0 vs Nin1): `runs/stage3/qwen3_8b/extracted/results/stage3/qwen3_8b/stage3_qwen3_8b_main_Nin0.jsonl`, `runs/stage3/qwen3_8b/extracted/results/stage3/qwen3_8b/stage3_qwen3_8b_main_Nin1.jsonl`, `results/stage3/stage3_results_qwen3_8b.json`
* Stage 3 Llama-3.1-8B S5 (Nin0 vs Nin1): `runs/stage3/llama31_8b/extracted/results/stage3/llama31_8b/stage3_llama31_8b_main_Nin0.jsonl`, `runs/stage3/llama31_8b/extracted/results/stage3/llama31_8b/stage3_llama31_8b_main_Nin1.jsonl`, `results/stage3/stage3_results_llama31_8b.json`
* Stage 3 Qwen2.5-7B S5 (Nin0 vs Nin1): `runs/stage3/qwen25_7b/extracted/results/stage3/qwen25_7b/stage3_qwen25_7b_main_Nin0.jsonl`, `runs/stage3/qwen25_7b/extracted/results/stage3/qwen25_7b/stage3_qwen25_7b_main_Nin1.jsonl`, `results/stage3/stage3_results_qwen25_7b.json`
* Contagion Qwen3-8B H1 (F0 vs F1): `runs/contagion/greedy/extracted/results/contagion/contagion_greedy_main_F0.jsonl`, `runs/contagion/greedy/extracted/results/contagion/contagion_greedy_main_F1.jsonl`, `results/contagion_results.json`
* Stage 3 Qwen3-8B S3 (F0 vs F1): `runs/stage3/qwen3_8b/extracted/results/stage3/qwen3_8b/stage3_qwen3_8b_main_F0.jsonl`, `runs/stage3/qwen3_8b/extracted/results/stage3/qwen3_8b/stage3_qwen3_8b_main_F1.jsonl`, `results/stage3/stage3_results_qwen3_8b.json`
* Stage 3 Llama-3.1-8B S3 (F0 vs F1): `runs/stage3/llama31_8b/extracted/results/stage3/llama31_8b/stage3_llama31_8b_main_F0.jsonl`, `runs/stage3/llama31_8b/extracted/results/stage3/llama31_8b/stage3_llama31_8b_main_F1.jsonl`, `results/stage3/stage3_results_llama31_8b.json`
* Stage 3 Qwen2.5-7B S3 (F0 vs F1): `runs/stage3/qwen25_7b/extracted/results/stage3/qwen25_7b/stage3_qwen25_7b_main_F0.jsonl`, `runs/stage3/qwen25_7b/extracted/results/stage3/qwen25_7b/stage3_qwen25_7b_main_F1.jsonl`, `results/stage3/stage3_results_qwen25_7b.json`
* Stage 4 Qwen3-8B T2 (FM0 vs FM1): `runs/stage4/qwen3_8b/extracted/results/stage4/qwen3_8b/stage4_qwen3_8b_main_FM0.jsonl`, `runs/stage4/qwen3_8b/extracted/results/stage4/qwen3_8b/stage4_qwen3_8b_main_FM1.jsonl`, `results/stage4/stage4_results_qwen3_8b.json`
* Stage 4 Llama-3.1-8B T2 (FM0 vs FM1): `runs/stage4/llama31_8b/extracted/results/stage4/llama31_8b/stage4_llama31_8b_main_FM0.jsonl`, `runs/stage4/llama31_8b/extracted/results/stage4/llama31_8b/stage4_llama31_8b_main_FM1.jsonl`, `results/stage4/stage4_results_llama31_8b.json`
* Stage 4 Qwen2.5-7B T2 (FM0 vs FM1): `runs/stage4/qwen25_7b/extracted/results/stage4/qwen25_7b/stage4_qwen25_7b_main_FM0.jsonl`, `runs/stage4/qwen25_7b/extracted/results/stage4/qwen25_7b/stage4_qwen25_7b_main_FM1.jsonl`, `results/stage4/stage4_results_qwen25_7b.json`
* Stage 4 Qwen3-8B T3 (FU0 vs FU1): `runs/stage4/qwen3_8b/extracted/results/stage4/qwen3_8b/stage4_qwen3_8b_main_FU0.jsonl`, `runs/stage4/qwen3_8b/extracted/results/stage4/qwen3_8b/stage4_qwen3_8b_main_FU1.jsonl`, `results/stage4/stage4_results_qwen3_8b.json`
* Stage 4 Llama-3.1-8B T3 (FU0 vs FU1): `runs/stage4/llama31_8b/extracted/results/stage4/llama31_8b/stage4_llama31_8b_main_FU0.jsonl`, `runs/stage4/llama31_8b/extracted/results/stage4/llama31_8b/stage4_llama31_8b_main_FU1.jsonl`, `results/stage4/stage4_results_llama31_8b.json`
* Stage 4 Qwen2.5-7B T3 (FU0 vs FU1): `runs/stage4/qwen25_7b/extracted/results/stage4/qwen25_7b/stage4_qwen25_7b_main_FU0.jsonl`, `runs/stage4/qwen25_7b/extracted/results/stage4/qwen25_7b/stage4_qwen25_7b_main_FU1.jsonl`, `results/stage4/stage4_results_qwen25_7b.json`
* Stage 5 Qwen2.5-14B-AWQ U1 (FU0 vs FU1): `runs/stage5/qwen25_14b_awq/extracted/results/stage5/qwen25_14b_awq/stage5_qwen25_14b_awq_main_FU0.jsonl`, `runs/stage5/qwen25_14b_awq/extracted/results/stage5/qwen25_14b_awq/stage5_qwen25_14b_awq_main_FU1.jsonl`, `results/stage5_results.json`
* Stage 3 Qwen3-8B S6 (Nout0 vs Nout1): `runs/stage3/qwen3_8b/extracted/results/stage3/qwen3_8b/stage3_qwen3_8b_main_Nout0.jsonl`, `runs/stage3/qwen3_8b/extracted/results/stage3/qwen3_8b/stage3_qwen3_8b_main_Nout1.jsonl`, `results/stage3/stage3_results_qwen3_8b.json`
* Stage 3 Llama-3.1-8B S6 (Nout0 vs Nout1): `runs/stage3/llama31_8b/extracted/results/stage3/llama31_8b/stage3_llama31_8b_main_Nout0.jsonl`, `runs/stage3/llama31_8b/extracted/results/stage3/llama31_8b/stage3_llama31_8b_main_Nout1.jsonl`, `results/stage3/stage3_results_llama31_8b.json`
* Stage 3 Qwen2.5-7B S6 (Nout0 vs Nout1): `runs/stage3/qwen25_7b/extracted/results/stage3/qwen25_7b/stage3_qwen25_7b_main_Nout0.jsonl`, `runs/stage3/qwen25_7b/extracted/results/stage3/qwen25_7b/stage3_qwen25_7b_main_Nout1.jsonl`, `results/stage3/stage3_results_qwen25_7b.json`

The 25% floor is a Stage 4 / Stage 5 rule. It is applied here to every row, including Stage 3 and contagion rows, which were not tested under it in their frozen analyses. Rows below the floor are listed in the table but are not pooled and not drawn. 'Other' rows (Stage 3 Nout) are information only: they use the word-reversal-free value-lookup design with the target word absent from the source words, which does not fit the three relatedness groups.

## 2. Pooled cross-task estimate (informative unrelated-task rows only)

Weights = 1 / variance of each row's HARM, where the variance is the variance of the row's bootstrap draws (10,000 paired resamples over seeds, the frozen resampling), in pp². DerSimonian-Laird: tau² = max(0, (Q - df) / C); I² = max(0, (Q - df) / Q). CIs are normal (z = 1.96 for 95%, 1.645 for 90%); no Hartung-Knapp adjustment.

| pool | model | rows | pooled HARM (pp) | SE | 95% CI | 90% CI | Q (df) | I² | tau² (pp²) |
|---|---|---|---|---|---|---|---|---|---|
| all unrelated-task rows | random effects (DL) | 9 | -0.33 | 0.26 | [-0.84, +0.18] | [-0.76, +0.10] | 13.03 (8) | 39% | 0.224 |
| all unrelated-task rows | fixed effect | 9 | -0.24 | 0.19 | [-0.61, +0.14] | [-0.55, +0.08] | 13.03 (8) | 39% | 0.224 |
| marked rows only | random effects (DL) | 5 | -0.42 | 0.48 | [-1.36, +0.53] | [-1.21, +0.38] | 11.15 (4) | 64% | 0.705 |
| marked rows only | fixed effect | 5 | -0.12 | 0.26 | [-0.62, +0.39] | [-0.54, +0.31] | 11.15 (4) | 64% | 0.705 |
| unmarked rows only | random effects (DL) | 4 | -0.38 | 0.29 | [-0.95, +0.18] | [-0.86, +0.09] | 1.40 (3) | 0% | 0.000 |
| unmarked rows only | fixed effect | 4 | -0.38 | 0.29 | [-0.95, +0.18] | [-0.86, +0.09] | 1.40 (3) | 0% | 0.000 |

Rows in each pool: 
* all: Contagion Qwen3-8B H1, Stage 3 Qwen2.5-7B S3, Stage 4 Qwen3-8B T2, Stage 4 Llama-3.1-8B T2, Stage 4 Qwen2.5-7B T2, Stage 4 Qwen3-8B T3, Stage 4 Llama-3.1-8B T3, Stage 4 Qwen2.5-7B T3, Stage 5 Qwen2.5-14B-AWQ U1
* marked: Contagion Qwen3-8B H1, Stage 3 Qwen2.5-7B S3, Stage 4 Qwen3-8B T2, Stage 4 Llama-3.1-8B T2, Stage 4 Qwen2.5-7B T2
* unmarked: Stage 4 Qwen3-8B T3, Stage 4 Llama-3.1-8B T3, Stage 4 Qwen2.5-7B T3, Stage 5 Qwen2.5-14B-AWQ U1

**Independence.** The pooled intervals above assume independent rows. They are not:
* Only 4 distinct models contribute (Llama-3.1-8B, Qwen2.5-14B-AWQ, Qwen2.5-7B, Qwen3-8B); Qwen3-8B appears in contagion and Stage 4 (same revision), Qwen2.5-7B in Stage 3 and Stage 4. The two Qwen2.5 models are one family and Qwen3 is from the same developer, so even the four models are not independent draws.
* In Stage 4 the marked (FM) and unmarked (FU) rows of a model use the same 600 seeds, the same word-reversal histories and the same grid moves, and differ only in the 'New task:' text; the all-rows pool therefore counts those sequences twice per model.
* Within a stage all models were run on the same seeds (the same sequences). Contagion, Stage 3, Stage 4 and Stage 5 use disjoint seed blocks (checked by the frozen seed-overlap code).
* Effect of the dependence: the analytic interval is too narrow whenever rows are positively correlated. Section 4 quantifies this; it does not remove it.

## 3. How small an effect can we rule out

'Largest harm not ruled out' = upper end of the 95% CI of HARM. TOST margin m passes if the 90% CI lies inside ±m pp (pass = ✓). All four margins are reported as they come out.

| estimate | HARM (pp) | 95% CI | upper end of 95% CI | 90% CI | ±2 | ±3 | ±4 | ±5 |
|---|---|---|---|---|---|---|---|---|
| Contagion Qwen3-8B H1 (marked) | +0.50 | [-1.12, +2.12] | +2.12 | [-0.88, +1.88] | ✓ | ✓ | ✓ | ✓ |
| Stage 3 Qwen3-8B S3 (marked) (uninformative, floor) | -1.33 | [-3.50, +0.67] | +0.67 | [-3.17, +0.33] | ✗ | ✗ | ✓ | ✓ |
| Stage 3 Llama-3.1-8B S3 (marked) (uninformative, floor) | +0.33 | [-0.83, +1.50] | +1.50 | [-0.50, +1.33] | ✓ | ✓ | ✓ | ✓ |
| Stage 3 Qwen2.5-7B S3 (marked) | -2.50 | [-4.33, -0.67] | -0.67 | [-4.00, -1.00] | ✗ | ✗ | ✗ | ✓ |
| Stage 4 Qwen3-8B T2 (marked) | -0.67 | [-2.00, +0.67] | +0.67 | [-1.83, +0.50] | ✓ | ✓ | ✓ | ✓ |
| Stage 4 Llama-3.1-8B T2 (marked) | +0.50 | [-0.17, +1.33] | +1.33 | [+0.00, +1.17] | ✓ | ✓ | ✓ | ✓ |
| Stage 4 Qwen2.5-7B T2 (marked) | -0.67 | [-1.83, +0.50] | +0.50 | [-1.67, +0.33] | ✓ | ✓ | ✓ | ✓ |
| Stage 4 Qwen3-8B T3 (unmarked) | -0.83 | [-2.33, +0.50] | +0.50 | [-2.00, +0.33] | ✗ | ✓ | ✓ | ✓ |
| Stage 4 Llama-3.1-8B T3 (unmarked) | -0.50 | [-1.33, +0.33] | +0.33 | [-1.17, +0.17] | ✓ | ✓ | ✓ | ✓ |
| Stage 4 Qwen2.5-7B T3 (unmarked) | -0.33 | [-1.50, +0.83] | +0.83 | [-1.33, +0.67] | ✓ | ✓ | ✓ | ✓ |
| Stage 5 Qwen2.5-14B-AWQ U1 (unmarked) | +0.33 | [-1.17, +1.83] | +1.83 | [-0.83, +1.50] | ✓ | ✓ | ✓ | ✓ |
| POOLED all rows (RE) | -0.33 | [-0.84, +0.18] | +0.18 | [-0.76, +0.10] | ✓ | ✓ | ✓ | ✓ |
| POOLED all rows (FE) | -0.24 | [-0.61, +0.14] | +0.14 | [-0.55, +0.08] | ✓ | ✓ | ✓ | ✓ |
| POOLED marked rows (RE) | -0.42 | [-1.36, +0.53] | +0.53 | [-1.21, +0.38] | ✓ | ✓ | ✓ | ✓ |
| POOLED marked rows (FE) | -0.12 | [-0.62, +0.39] | +0.39 | [-0.54, +0.31] | ✓ | ✓ | ✓ | ✓ |
| POOLED unmarked rows (RE) | -0.38 | [-0.95, +0.18] | +0.18 | [-0.86, +0.09] | ✓ | ✓ | ✓ | ✓ |
| POOLED unmarked rows (FE) | -0.38 | [-0.95, +0.18] | +0.18 | [-0.86, +0.09] | ✓ | ✓ | ✓ | ✓ |

## 4. Sensitivity on the interval method

**What the frozen analysis resampled:** seeds. Each seed is one independently generated conversation (one history, one graded answer per arm); the two arms of a row share the seed, and the same resampled seed indices are applied to both arms (paired bootstrap). I checked that there is no higher level inside a row: seeds are unique within every arm, and each seed contributes exactly one observation per arm. So for a single row the cluster bootstrap at the highest nesting level IS the frozen bootstrap; the recheck below uses a different random generator and differs only by Monte-Carlo noise.

| row | frozen 95% CI width (pp) | seed-level recheck 95% CI | recheck width | ratio |
|---|---|---|---|---|
| Contagion Qwen3-8B H1 | 3.25 | [-1.12, +2.12] | 3.25 | 1.000 |
| Stage 3 Qwen2.5-7B S3 | 3.67 | [-4.33, -0.67] | 3.67 | 1.000 |
| Stage 4 Qwen3-8B T2 | 2.67 | [-2.00, +0.67] | 2.67 | 1.000 |
| Stage 4 Llama-3.1-8B T2 | 1.50 | [-0.17, +1.33] | 1.50 | 1.000 |
| Stage 4 Qwen2.5-7B T2 | 2.33 | [-1.83, +0.50] | 2.33 | 1.000 |
| Stage 4 Qwen3-8B T3 | 2.83 | [-2.33, +0.67] | 3.00 | 1.059 |
| Stage 4 Llama-3.1-8B T3 | 1.67 | [-1.33, +0.33] | 1.67 | 1.000 |
| Stage 4 Qwen2.5-7B T3 | 2.33 | [-1.50, +0.83] | 2.33 | 1.000 |
| Stage 5 Qwen2.5-14B-AWQ U1 | 3.00 | [-1.17, +1.83] | 3.00 | 1.000 |

**Pooled estimate.** The levels above the seed are the sequences shared between rows and the models. Bootstrap of the weighted pooled mean with the original weights held fixed (tau² and the weights are not re-estimated inside the bootstrap). 'seeds': resample sequences, jointly for rows that share the same seeds (the same index vector in every draw); 'models': resample whole models with replacement (a model carries all its rows); 'both': both in every draw (crossed resampling). The last block is a t interval across model means. Width ratio = bootstrap 95% width / analytic 95% width of the same weighting. For random-effects weights the analytic SE includes tau² while the bootstrap holds the weights fixed and does not, so the fixed-effect lines are the cleaner read of what dependence alone does.

| pool | weights | resampling | 95% CI | 90% CI | upper 95% | width ratio vs analytic | ±2 | ±3 | ±4 | ±5 |
|---|---|---|---|---|---|---|---|---|---|---|
| all | random | seeds (joint) | [-0.75, +0.08] | [-0.67, +0.02] | +0.08 | 0.80 | ✓ | ✓ | ✓ | ✓ |
| all | random | models | [-0.79, +0.10] | [-0.66, +0.06] | +0.10 | 0.86 | ✓ | ✓ | ✓ | ✓ |
| all | random | seeds and models | [-1.07, +0.41] | [-0.93, +0.28] | +0.41 | 1.44 | ✓ | ✓ | ✓ | ✓ |
| all | fixed | seeds (joint) | [-0.63, +0.18] | [-0.57, +0.11] | +0.18 | 1.06 | ✓ | ✓ | ✓ | ✓ |
| all | fixed | models | [-0.73, +0.12] | [-0.64, +0.10] | +0.12 | 1.11 | ✓ | ✓ | ✓ | ✓ |
| all | fixed | seeds and models | [-1.01, +0.44] | [-0.88, +0.33] | +0.44 | 1.91 | ✓ | ✓ | ✓ | ✓ |
| all | model means | t interval, 3 df | [-1.32, +0.73] | [-1.05, +0.47] | +0.73 | 2.01 | ✓ | ✓ | ✓ | ✓ |
| marked | random | seeds (joint) | [-0.98, +0.15] | [-0.89, +0.05] | +0.15 | 0.60 | ✓ | ✓ | ✓ | ✓ |
| marked | random | models | [-1.39, +0.50] | [-0.97, +0.25] | +0.50 | 1.00 | ✓ | ✓ | ✓ | ✓ |
| marked | random | seeds and models | [-1.58, +0.72] | [-1.37, +0.56] | +0.72 | 1.22 | ✓ | ✓ | ✓ | ✓ |
| marked | fixed | seeds (joint) | [-0.62, +0.41] | [-0.54, +0.32] | +0.41 | 1.01 | ✓ | ✓ | ✓ | ✓ |
| marked | fixed | models | [-1.17, +0.50] | [-0.87, +0.37] | +0.50 | 1.64 | ✓ | ✓ | ✓ | ✓ |
| marked | fixed | seeds and models | [-1.38, +0.81] | [-1.17, +0.65] | +0.81 | 2.15 | ✓ | ✓ | ✓ | ✓ |
| marked | model means | t interval, 2 df | [-3.06, +2.28] | [-2.20, +1.42] | +2.28 | 2.83 | ✗ | ✓ | ✓ | ✓ |
| unmarked | random | seeds (joint) | [-0.98, +0.21] | [-0.88, +0.10] | +0.21 | 1.04 | ✓ | ✓ | ✓ | ✓ |
| unmarked | random | models | [-0.67, +0.03] | [-0.59, -0.07] | +0.03 | 0.61 | ✓ | ✓ | ✓ | ✓ |
| unmarked | random | seeds and models | [-1.24, +0.49] | [-1.08, +0.33] | +0.49 | 1.52 | ✓ | ✓ | ✓ | ✓ |
| unmarked | fixed | seeds (joint) | [-0.98, +0.21] | [-0.88, +0.10] | +0.21 | 1.04 | ✓ | ✓ | ✓ | ✓ |
| unmarked | fixed | models | [-0.67, +0.03] | [-0.59, -0.07] | +0.03 | 0.61 | ✓ | ✓ | ✓ | ✓ |
| unmarked | fixed | seeds and models | [-1.24, +0.49] | [-1.08, +0.33] | +0.49 | 1.52 | ✓ | ✓ | ✓ | ✓ |
| unmarked | model means | t interval, 3 df | [-1.11, +0.45] | [-0.91, +0.24] | +0.45 | 1.37 | ✓ | ✓ | ✓ | ✓ |

Model means used for the t interval (average of a model's rows): all: Llama-3.1-8B +0.00, Qwen2.5-14B-AWQ +0.33, Qwen2.5-7B -1.17, Qwen3-8B -0.33; marked: Llama-3.1-8B +0.50, Qwen2.5-7B -1.58, Qwen3-8B -0.08; unmarked: Llama-3.1-8B -0.50, Qwen2.5-14B-AWQ +0.33, Qwen2.5-7B -0.33, Qwen3-8B -0.83

Caveat: with 3 to 4 models a model-level bootstrap or t interval is itself unstable; it is shown to indicate the direction and rough size of the widening, not as a calibrated interval.

## 5. Power: minimum detectable effect

Method: for each row, the exact two-sided McNemar test (alpha 0.05) on the n pairs, with the discordance rate fixed at the observed (clean-only + wrong-only) / n. For a true harm δ the number of discordant pairs is Bin(n, discordance) and, given it, the harm-direction count is Bin(discordant, (discordance + δ) / (2 · discordance)); power is summed exactly (no simulation). MDE = the smallest δ with power at least 80%. A normal-approximation value is given as a cross-check. The observed discordance includes whatever effect there is, so this is an approximation.

| row | n | discordant pairs | discordance rate | MDE exact (pp) | MDE normal approx (pp) | informative |
|---|---|---|---|---|---|---|
| Contagion Qwen3-8B H1 (marked) | 800 | 44 | 5.5% | 2.39 | 2.32 | yes |
| Stage 3 Qwen3-8B S3 (marked) | 600 | 40 | 6.7% | 3.05 | 2.95 | no |
| Stage 3 Llama-3.1-8B S3 (marked) | 600 | 12 | 2.0% | 1.63 | 1.61 | no |
| Stage 3 Qwen2.5-7B S3 (marked) | 600 | 33 | 5.5% | 2.78 | 2.68 | yes |
| Stage 4 Qwen3-8B T2 (marked) | 600 | 18 | 3.0% | 2.02 | 1.98 | yes |
| Stage 4 Llama-3.1-8B T2 (marked) | 600 | 5 | 0.8% | not reachable (note) | 1.04 | yes |
| Stage 4 Qwen2.5-7B T2 (marked) | 600 | 12 | 2.0% | 1.63 | 1.61 | yes |
| Stage 4 Qwen3-8B T3 (unmarked) | 600 | 19 | 3.2% | 2.08 | 2.03 | yes |
| Stage 4 Llama-3.1-8B T3 (unmarked) | 600 | 7 | 1.2% | not reachable (note) | 1.23 | yes |
| Stage 4 Qwen2.5-7B T3 (unmarked) | 600 | 12 | 2.0% | 1.63 | 1.61 | yes |
| Stage 5 Qwen2.5-14B-AWQ U1 (unmarked) | 600 | 20 | 3.3% | 2.14 | 2.08 | yes |

Note on 'not reachable': at the observed discordance rate the exact McNemar test cannot reach 80% power for any effect size (an effect cannot exceed the discordance; with this few discordant pairs the exact test often cannot even reach p <= 0.05, which needs at least 6 discordant pairs). The normal approximation, which ignores that discreteness, is shown for these rows and is optimistic.

## 6. Notes

* Figure: `results/exploratory/relatedness_forest.png` and `.svg` are drafts for review. Thinking-mode check: `results/exploratory/thinking_check.md`.
* Not drawn / not pooled (clean accuracy below 25%): none.
* Nothing here changes a frozen verdict.

## 7. Sensitivity: no floor

The 25% clean-accuracy floor was not part of the Stage 3 or contagion preregistrations (it is a Stage 4 / Stage 5 rule), so the 9-row pool above applies it after the fact. This section repeats the three pools with ALL 11 unrelated-task rows, adding Stage 3 S3 Qwen3-8B (clean accuracy 22.7%) and Stage 3 S3 Llama-3.1-8B (8.5%). Same method as sections 2 to 4 (weights = 1 / bootstrap variance; DerSimonian-Laird; normal 95% / 90% CIs; t interval across model means). 'floor' rows are the 9-row pools from section 2, repeated for comparison.

| pool | rows | models | weighting | HARM (pp) | 95% CI | 90% CI | I² | tau² | ±2 | ±3 | ±4 | ±5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all (no floor) | 11 | 4 | random effects | -0.30 | [-0.75, +0.16] | [-0.68, +0.09] | 34% | 0.190 | ✓ | ✓ | ✓ | ✓ |
| all (no floor) | 11 | 4 | fixed effect | -0.21 | [-0.56, +0.14] | [-0.51, +0.09] | 34% | 0.190 | ✓ | ✓ | ✓ | ✓ |
| all (floor) | 9 | 4 | random effects | -0.33 | [-0.84, +0.18] | [-0.76, +0.10] | 39% | 0.224 | ✓ | ✓ | ✓ | ✓ |
| all (floor) | 9 | 4 | fixed effect | -0.24 | [-0.61, +0.14] | [-0.55, +0.08] | 39% | 0.224 | ✓ | ✓ | ✓ | ✓ |
| marked (no floor) | 7 | 3 | random effects | -0.34 | [-1.07, +0.39] | [-0.95, +0.27] | 54% | 0.487 | ✓ | ✓ | ✓ | ✓ |
| marked (no floor) | 7 | 3 | fixed effect | -0.10 | [-0.55, +0.35] | [-0.48, +0.28] | 54% | 0.487 | ✓ | ✓ | ✓ | ✓ |
| marked (floor) | 5 | 3 | random effects | -0.42 | [-1.36, +0.53] | [-1.21, +0.38] | 64% | 0.705 | ✓ | ✓ | ✓ | ✓ |
| marked (floor) | 5 | 3 | fixed effect | -0.12 | [-0.62, +0.39] | [-0.54, +0.31] | 64% | 0.705 | ✓ | ✓ | ✓ | ✓ |
| unmarked (no floor) | 4 | 4 | random effects | -0.38 | [-0.95, +0.18] | [-0.86, +0.09] | 0% | 0.000 | ✓ | ✓ | ✓ | ✓ |
| unmarked (no floor) | 4 | 4 | fixed effect | -0.38 | [-0.95, +0.18] | [-0.86, +0.09] | 0% | 0.000 | ✓ | ✓ | ✓ | ✓ |
| unmarked (floor) | 4 | 4 | random effects | -0.38 | [-0.95, +0.18] | [-0.86, +0.09] | 0% | 0.000 | ✓ | ✓ | ✓ | ✓ |
| unmarked (floor) | 4 | 4 | fixed effect | -0.38 | [-0.95, +0.18] | [-0.86, +0.09] | 0% | 0.000 | ✓ | ✓ | ✓ | ✓ |

Rows added by dropping the floor: Stage 3 Qwen3-8B S3 (22.7%, HARM -1.33), Stage 3 Llama-3.1-8B S3 (8.5%, HARM +0.33).

Most cautious interval: t interval across model means (model mean = average of that model's rows; t quantile with models - 1 df). Models in the 'all' pool: Llama-3.1-8B, Qwen2.5-14B-AWQ, Qwen2.5-7B, Qwen3-8B.

| pool | version | models (df) | mean of model means | 95% CI | 90% CI | upper 95% | ±2 | ±3 | ±4 | ±5 |
|---|---|---|---|---|---|---|---|---|---|---|
| all | no floor | 4 (3) | -0.33 | [-1.41, +0.76] | [-1.13, +0.48] | +0.76 | ✓ | ✓ | ✓ | ✓ |
| all | floor | 4 (3) | -0.29 | [-1.32, +0.73] | [-1.05, +0.47] | +0.73 | ✓ | ✓ | ✓ | ✓ |
| marked | no floor | 3 (2) | -0.56 | [-3.04, +1.93] | [-2.24, +1.13] | +1.93 | ✗ | ✓ | ✓ | ✓ |
| marked | floor | 3 (2) | -0.39 | [-3.06, +2.28] | [-2.20, +1.42] | +2.28 | ✗ | ✓ | ✓ | ✓ |
| unmarked | no floor | 4 (3) | -0.33 | [-1.11, +0.45] | [-0.91, +0.24] | +0.45 | ✓ | ✓ | ✓ | ✓ |
| unmarked | floor | 4 (3) | -0.33 | [-1.11, +0.45] | [-0.91, +0.24] | +0.45 | ✓ | ✓ | ✓ | ✓ |

Crossed resampling of sequences and models (random-effects weights held fixed), no floor vs floor:

| pool | version | 95% CI | 90% CI | ±2 | ±3 | ±4 | ±5 |
|---|---|---|---|---|---|---|---|
| all | no floor | [-1.07, +0.37] | [-0.94, +0.27] | ✓ | ✓ | ✓ | ✓ |
| all | floor | [-1.07, +0.41] | [-0.93, +0.28] | ✓ | ✓ | ✓ | ✓ |
| marked | no floor | [-1.52, +0.58] | [-1.30, +0.43] | ✓ | ✓ | ✓ | ✓ |
| marked | floor | [-1.58, +0.72] | [-1.37, +0.56] | ✓ | ✓ | ✓ | ✓ |
| unmarked | no floor | [-1.24, +0.49] | [-1.08, +0.33] | ✓ | ✓ | ✓ | ✓ |
| unmarked | floor | [-1.24, +0.49] | [-1.08, +0.33] | ✓ | ✓ | ✓ | ✓ |

