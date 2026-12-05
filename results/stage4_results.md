# Stage 4 results (grid walk)

Frozen analysis run as written (`analysis/analyze_stage4.py`, `analysis/combine_stage4.py`), tag `stage4-freeze-v1`, COMMON_ID `88841d0b0eefa3a30fd19e4d7cab4a7bb1d096eca3598694ece0f09cbb809d15`. `frozen_check()` problems: none. Integrity problems reported by the per-model analysis (history rebuild, re-parse, re-grade, pilot and gate re-derivation): none.

## Identity and integrity

| | qwen3_8b | llama31_8b | qwen25_7b |
|---|---|---|---|
| 1 stage 4 run (test, COMMON_ID, BUILD_ID) | PASS | PASS | PASS |
| 1b the frozen notebook carries the same ids | PASS | PASS | PASS |
| 1c embedded code/data in the output == repo files | PASS | PASS | PASS |
| 2 model id and revision pin | PASS | PASS | PASS |
| 2b vLLM 0.26.0, GPU T4 x2 | PASS | PASS | PASS |
| 2c greedy, fp16, engine kwargs, max_model_len | PASS | PASS | PASS |
| 3 pilot: selection re-derived from the pilot files; status | PASS | PASS | PASS |
| 4 sanity gate did not stop the run | PASS | PASS | PASS |
| 5 every file passes its .sha256 sidecar (and the manifest checksums) | PASS | PASS | PASS |
| 5b arm sizes W 400, FM / FU 600 | PASS | PASS | PASS |
| 5c no duplicate seeds; main seeds = the frozen 815M lists; pilot seeds only in the 816M block | PASS | PASS | PASS |
| 6 think-tag count 0 (main + pilot outputs) | PASS | PASS | PASS |
| 6b render gates passed | PASS | PASS | PASS |
| run.log exit code 0 | PASS | PASS | PASS |
| BUILD_ID | `ac5c99047809207e` | `0504084345c89e35` | `59616b41d4a97511` |
| chosen (K, L), R | (2, 100), 40 | (2, 100), 40 | (2, 100), 40 |
| skipped settings (A12) | W none; F none | W none; F none | W none; F none |
| status | complete | complete | complete |
| resume events | 0 | 0 | 0 |
| raw_output.zip SHA-256 | `8778435f802a94d4…` (2426217 B) | `b26faf96695f7937…` (2415900 B) | `2fc2be00bbceab49…` (2423447 B) |

Log note (llama31_8b): a torch distributed `recvBytes` traceback is printed after `DONE stage 4`, during shutdown; the run exited with code 0.

Pilot and sanity gate parse-failure rate per pilot arm: qwen3_8b: pilotR40_FM0 0.00%, pilotWK2_L100_W0 0.00%; llama31_8b: pilotR40_FM0 0.00%, pilotWK2_L100_W0 0.00%; qwen25_7b: pilotR40_FM0 0.00%, pilotWK2_L100_W0 0.00%. The gate did not stop any run.

## Accuracy (G1, %)

| model | W0 | W1 | W3 | FM0 | FM1 | FU0 | FU1 |
|---|---|---|---|---|---|---|---|
| qwen3_8b (n = 400/600) | 55.2 | 47.5 | 50.0 | 45.0 | 45.7 | 45.5 | 46.3 |
| llama31_8b (n = 400/600) | 48.2 | 33.2 | 38.8 | 41.2 | 40.7 | 41.2 | 41.7 |
| qwen25_7b (n = 400/600) | 44.8 | 33.0 | 39.2 | 30.3 | 31.0 | 28.2 | 28.5 |

G2 (%): qwen3_8b: W0 55.2, W1 0.5, W3 50.0, FM0 45.0, FM1 45.7, FU0 45.5, FU1 46.3; llama31_8b: W0 48.2, W1 2.2, W3 38.8, FM0 41.2, FM1 40.7, FU0 41.2, FU1 41.7; qwen25_7b: W0 44.8, W1 2.5, W3 39.2, FM0 30.3, FM1 31.0, FU0 28.2, FU1 28.5.

## Claims per model (paired bootstrap, 10,000 resamples; exact McNemar)

| model | claim | estimate (pp) | CI | McNemar p | baseline arm % | verdict |
|---|---|---|---|---|---|---|
| qwen3_8b | T0 W0 − W1 | +7.8 | [+2.8, +12.8] (95%) | 0.003529 | W0 55.2 | FAIL |
| qwen3_8b | T1 W0 − W3 | +5.2 | [+1.5, +9.2] (95%) | 0.01114 | W0 55.2 | gated (T0 failed) [raw: pass] |
| qwen3_8b | T1b W3 − W1 | +2.5 | [-1.2, +6.2] (90%) | 0.3374 | W0 55.2 | gated (T0 failed) [raw: fail] |
| qwen3_8b | T2 FM0 − FM1 | -0.7 | [-1.8, +0.5] (90%) | 0.4807 | FM0 45.0 | PASS |
| qwen3_8b | T3 FU0 − FU1 | -0.8 | [-2.0, +0.3] (90%) | 0.3593 | FU0 45.5 | PASS |
| llama31_8b | T0 W0 − W1 | +15.0 | [+10.2, +19.8] (95%) | 1.71e-09 | W0 48.2 | PASS |
| llama31_8b | T1 W0 − W3 | +9.5 | [+6.2, +13.0] (95%) | 6.974e-08 | W0 48.2 | PASS |
| llama31_8b | T1b W3 − W1 | +5.5 | [+2.0, +9.0] (90%) | 0.01277 | W0 48.2 | FAIL |
| llama31_8b | T2 FM0 − FM1 | +0.5 | [+0.0, +1.2] (90%) | 0.375 | FM0 41.2 | PASS |
| llama31_8b | T3 FU0 − FU1 | -0.5 | [-1.2, +0.2] (90%) | 0.4531 | FU0 41.2 | PASS |
| qwen25_7b | T0 W0 − W1 | +11.8 | [+7.0, +16.5] (95%) | 2.484e-06 | W0 44.8 | PASS |
| qwen25_7b | T1 W0 − W3 | +5.5 | [+2.0, +9.2] (95%) | 0.003185 | W0 44.8 | PASS |
| qwen25_7b | T1b W3 − W1 | +6.2 | [+2.8, +9.8] (90%) | 0.005871 | W0 44.8 | FAIL |
| qwen25_7b | T2 FM0 − FM1 | -0.7 | [-1.7, +0.3] (90%) | 0.3877 | FM0 30.3 | PASS |
| qwen25_7b | T3 FU0 − FU1 | -0.3 | [-1.3, +0.7] (90%) | 0.7744 | FU0 28.2 | PASS |

## Frozen combined verdict (`analysis/combine_stage4.py`, verbatim)

```
Stage 4 combined claims (pre-registration section 6)

T0: PER-MODEL  [Self-conditioning exists on the grid walk (gate): W0 - W1] (passes in 2 of 3 informative models; fails in ['qwen3_8b'])
T1: GENERAL  [Clean recent positions do not remove the drop: W0 - W3] (passes in all 2 models where it was testable and informative (non-Qwen among them: ['llama31_8b']))
T1b: PER-MODEL  [...and barely reduce it (secondary): W3 - W1 within +-5 pp] (passes in 0 of 2 informative models; fails in ['llama31_8b', 'qwen25_7b'])
T2: GENERAL  [Far contagion is null, with a marker: FM0 - FM1 within +-5 pp] (passes in all 3 models where it was testable and informative (non-Qwen among them: ['llama31_8b']))
T3: GENERAL  [Far contagion is null, without a marker: FU0 - FU1 within +-5 pp] (passes in all 3 models where it was testable and informative (non-Qwen among them: ['llama31_8b']))


Per-model results:

qwen3_8b (qwen3), K = 2, L = 100, R = 40: T0 gate FAILED; baseline G1 %: W0 55.2, FM0 45.0, FU0 45.5
  T0: FAIL  +7.8 pp [+2.8, +12.8]
  T1: UNINFORMATIVE (T0 gate failed: reported, no claim)  +5.2 pp [+1.5, +9.2]
  T1b: UNINFORMATIVE (T0 gate failed: reported, no claim)  +2.5 pp [-1.2, +6.2]
  T2: PASS  -0.7 pp [-1.8, +0.5]
  T3: PASS  -0.8 pp [-2.0, +0.3]
  marker interaction (FU0 - FU1) - (FM0 - FM1): -0.2 pp [-2.0, +1.7]; FU0 - FM0: +0.5 pp [-1.3, +2.3]
  W1 copy fingerprint: 3.8% of 210 errors vs offset-matched null 3.6% (excess +0.2 pp)
llama31_8b (llama), K = 2, L = 100, R = 40: T0 gate passed; baseline G1 %: W0 48.2, FM0 41.2, FU0 41.2
  T0: PASS  +15.0 pp [+10.2, +19.8]
  T1: PASS  +9.5 pp [+6.2, +13.0]
  T1b: FAIL  +5.5 pp [+2.0, +9.0]
  T2: PASS  +0.5 pp [+0.0, +1.2]
  T3: PASS  -0.5 pp [-1.2, +0.2]
  marker interaction (FU0 - FU1) - (FM0 - FM1): -1.0 pp [-2.0, +0.0]; FU0 - FM0: +0.0 pp [-1.2, +1.2]
  W1 copy fingerprint: 4.1% of 267 errors vs offset-matched null 3.4% (excess +0.7 pp)
qwen25_7b (qwen25), K = 2, L = 100, R = 40: T0 gate passed; baseline G1 %: W0 44.8, FM0 30.3, FU0 28.2
  T0: PASS  +11.8 pp [+7.0, +16.5]
  T1: PASS  +5.5 pp [+2.0, +9.2]
  T1b: FAIL  +6.2 pp [+2.8, +9.8]
  T2: PASS  -0.7 pp [-1.7, +0.3]
  T3: PASS  -0.3 pp [-1.3, +0.7]
  marker interaction (FU0 - FU1) - (FM0 - FM1): +0.3 pp [-1.2, +1.8]; FU0 - FM0: -2.2 pp [-3.7, -0.7]
  W1 copy fingerprint: 3.7% of 268 errors vs offset-matched null 3.1% (excess +0.6 pp)
```

Non-Qwen requirement (at least 2 completed models including at least 1 non-Qwen): MET; completed ['qwen3_8b', 'llama31_8b', 'qwen25_7b'], non-Qwen completed ['llama31_8b']; replaced none.
Stop-rule line (T0 failed in every model): not triggered, so no such line is printed.

## Reported only (no pass bar)

| model | marker interaction (FU0−FU1)−(FM0−FM1), pp [95% CI] | FU0 − FM0, pp [95% CI], McNemar p | W1 copy fingerprint: observed [95% CI] / null mean (2.5–97.5) / excess | W1 errors |
|---|---|---|---|---|
| qwen3_8b | -0.2 [-2.0, +1.7] | +0.5 [-1.3, +2.3], 0.7111 | 3.8% [1.4, 6.6] / 3.6% (1.4–6.2) / +0.2 pp | 210 |
| llama31_8b | -1.0 [-2.0, +0.0] | +0.0 [-1.2, +1.2], 1 | 4.1% [1.9, 6.6] / 3.4% (1.5–5.2) / +0.7 pp | 267 |
| qwen25_7b | +0.3 [-1.2, +1.8] | -2.2 [-3.7, -0.7], 0.007197 | 3.7% [1.6, 6.1] / 3.1% (1.1–5.2) / +0.6 pp | 268 |

Share of G1 errors that are corruption-like (one coordinate, |deviation| ≤ 5): qwen3_8b: W0 77.1%, W1 70.0%, W3 71.5%; llama31_8b: W0 67.1%, W1 65.2%, W3 66.9%; qwen25_7b: W0 69.2%, W1 62.7%, W3 66.3%.

### A9: five-category breakdown of G1-wrong answers

| model | arm | G1-wrong | (a) G2-correct | (b) no move applied | (c) copy fingerprint | (d) other parse-valid | (e) parse failure | (c) null mean (2.5–97.5) | (c) excess |
|---|---|---|---|---|---|---|---|---|---|
| qwen3_8b | W0 | 179 | 0 (0.0%) | 4 (2.2%) | 0 (0.0%) | 175 (97.8%) | 0 (0.0%) | 0.0% (0.0–0.0) | +0.0 pp |
| qwen3_8b | W1 | 210 | 2 (1.0%) | 9 (4.3%) | 7 (3.3%) | 192 (91.4%) | 0 (0.0%) | 3.3% (1.0–5.7) | -0.0 pp |
| qwen3_8b | W3 | 200 | 0 (0.0%) | 7 (3.5%) | 4 (2.0%) | 189 (94.5%) | 0 (0.0%) | 3.5% (1.5–6.0) | -1.5 pp |
| llama31_8b | W0 | 207 | 0 (0.0%) | 5 (2.4%) | 0 (0.0%) | 202 (97.6%) | 0 (0.0%) | 0.0% (0.0–0.0) | +0.0 pp |
| llama31_8b | W1 | 267 | 9 (3.4%) | 2 (0.7%) | 11 (4.1%) | 245 (91.8%) | 0 (0.0%) | 3.1% (1.5–5.2) | +1.0 pp |
| llama31_8b | W3 | 245 | 0 (0.0%) | 2 (0.8%) | 10 (4.1%) | 233 (95.1%) | 0 (0.0%) | 3.4% (1.2–5.7) | +0.7 pp |
| qwen25_7b | W0 | 221 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 221 (100.0%) | 0 (0.0%) | 0.0% (0.0–0.0) | +0.0 pp |
| qwen25_7b | W1 | 268 | 10 (3.7%) | 0 (0.0%) | 10 (3.7%) | 248 (92.5%) | 0 (0.0%) | 3.0% (1.1–5.2) | +0.7 pp |
| qwen25_7b | W3 | 243 | 0 (0.0%) | 0 (0.0%) | 8 (3.3%) | 235 (96.7%) | 0 (0.0%) | 3.3% (1.2–5.8) | -0.1 pp |

### Parse failures and think tags

| model | W0 | W1 | W3 | FM0 | FM1 | FU0 | FU1 | think tags |
|---|---|---|---|---|---|---|---|---|
| qwen3_8b | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0 |
| llama31_8b | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0 |
| qwen25_7b | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0 |

Error-offset shapes and token counts per arm are in the per-model files `results/stage4/stage4_results_<model>.md` / `.json`.
