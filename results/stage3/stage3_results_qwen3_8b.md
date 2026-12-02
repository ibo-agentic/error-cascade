# Stage 3 results: Qwen/Qwen3-8B (qwen3_8b)

Revision b968826d, greedy, history length L = 100, running-sum length R = 20, build 71dcc5e1b17dca84, common 60138d949fbca4f7.

* Frozen analysis hashes: unchanged (frozen 2026-12-02 15:46:08 +0530).
* Integrity: every history, total, draw and grading reproduced from the raw outputs with their code

How A3 was built: Sinha's `add_noise_to_ground_truth(noise_level=10, err_probability=1.0)` with the same seeded random stream as A1 (A3's noise on turns 1..L-5 is draw-for-draw A1's), then the shown totals of turns L-4..L were reset to the true running totals (turns L-4..L clean). Mean noisy turns per sample: A1 95.2, A2 47.7, A3 90.4, A1u 95.4.

| arm | n | G1 acc % | parse fail % | think tags | mean prompt tokens | max |
|---|---|---|---|---|---|---|
| A0 | 400 | 42.2 | 0.0 | 0 | 2975 | 3055 |
| A1 | 400 | 33.0 | 0.0 | 0 | 2975 | 3056 |
| A2 | 400 | 35.5 | 0.0 | 0 | 2975 | 3055 |
| A3 | 400 | 35.5 | 0.0 | 0 | 2975 | 3056 |
| A0u | 400 | 52.0 | 0.0 | 0 | 2976 | 3073 |
| A1u | 400 | 42.0 | 0.0 | 0 | 2976 | 3073 |
| F0 | 600 | 22.7 | 0.0 | 0 | 3250 | 3271 |
| F1 | 600 | 24.0 | 0.0 | 0 | 3247 | 3269 |
| Nin0 | 400 | 58.8 | 0.0 | 0 | 3222 | 3240 |
| Nin1 | 400 | 22.2 | 0.0 | 0 | 3223 | 3239 |
| Nout0 | 400 | 33.2 | 0.0 | 0 | 3223 | 3241 |
| Nout1 | 400 | 44.5 | 0.0 | 0 | 3223 | 3240 |

## Claims (95% CI for bar claims, 90% CI for TOST; exact McNemar, Fisher for S4)

* **S0** Sinha's effect exists (gate): A0 - A1: +9.2 pp [+4.5, +14.0] (bar >= 10 pp and CI lower > 0), exact McNemar p = 0.0002 -> **FAIL**
* **S1** Clean recent totals do not remove the drop: A0 - A3: +6.8 pp [+3.0, +10.5] (bar >= 5 pp and CI lower > 0), exact McNemar p = 0.0007 -> **UNINFORMATIVE (S0 gate failed: reported, no claim)** (raw verdict: pass)
* **S1b** ...and barely reduce it (secondary): A3 - A1 within +-5 pp: +2.5 pp [-0.8, +5.8] (TOST +-5 pp (90% CI inside)), exact McNemar p = 0.2604 -> **UNINFORMATIVE (S0 gate failed: reported, no claim)** (raw verdict: fail)
* **S2** The drop exists for never-seen target keys: A0u - A1u: +10.0 pp [+5.2, +14.8] (bar >= 5 pp and CI lower > 0), exact McNemar p = 0.0001 -> **UNINFORMATIVE (S0 gate failed: reported, no claim)** (raw verdict: pass)
* **S3** Far contagion is null: F0 - F1 within +-5 pp: -1.3 pp [-3.2, +0.3] (TOST +-5 pp (90% CI inside)), exact McNemar p = 0.2682 -> **PASS**
* **S4** Correct own history works as a cache: Nin0 - Nout0: +25.5 pp [+18.8, +32.2] (bar >= 10 pp and CI lower > 0), Fisher exact p = 0.0000 -> **PASS**
* **S5** Wrong history removes the cache: Nin0 - Nin1: +36.5 pp [+31.5, +41.5] (bar >= 10 pp and CI lower > 0), exact McNemar p = 0.0000 -> **PASS**
* **S6** ...with no effect when there is no cache: Nout0 - Nout1 within +-5 pp: -11.2 pp [-15.0, -7.5] (TOST +-5 pp (90% CI inside)), exact McNemar p = 0.0000 -> **FAIL**
* (reported) A2 dose point, A0 - A2 (p = 0.5): +6.8 pp [+2.8, +10.8], McNemar p = 0.0016

## Nin copy fingerprint (answer = running total + the corrupted value shown for the target word)

Offset null: a different word's corruption offset added to the target word's true value (1,000 draws); spec null: a different word's corrupted value itself. Nin0 is the baseline (its answers against the values that would have been shown).

| arm | population | form | n | observed [95% CI] | offset null | excess vs offset null | spec null | excess vs spec null |
|---|---|---|---|---|---|---|---|---|
| Nin1 | all answers | total | 400 | 15.8% [12.2%, 19.5%] | 3.1% (1.8%-4.8%) | +12.6 pp | 0.7% | +15.1 pp |
| Nin1 | all answers | alone | 400 | 4.0% [2.2%, 6.0%] | 0.5% (0.0%-1.2%) | +3.5 pp | 0.2% | +3.8 pp |
| Nin1 | G1 errors only | total | 311 | 20.3% [15.9%, 24.8%] | 4.0% (2.3%-6.1%) | +16.3 pp | 0.7% | +19.6 pp |
| Nin1 | G1 errors only | alone | 311 | 5.1% [2.8%, 7.7%] | 0.7% (0.0%-1.6%) | +4.4 pp | 0.2% | +4.9 pp |
| Nin0 | all answers | total | 400 | 0.5% [0.0%, 1.2%] | 0.8% (0.0%-1.8%) | -0.3 pp | 0.7% | -0.2 pp |
| Nin0 | all answers | alone | 400 | 0.2% [0.0%, 0.8%] | 0.1% (0.0%-0.5%) | +0.1 pp | 0.2% | +0.1 pp |
| Nin0 | G1 errors only | total | 165 | 1.2% [0.0%, 3.1%] | 1.9% (0.0%-4.2%) | -0.7 pp | 0.7% | +0.5 pp |
| Nin0 | G1 errors only | alone | 165 | 0.6% [0.0%, 1.9%] | 0.3% (0.0%-1.2%) | +0.3 pp | 0.3% | +0.3 pp |

Nin0 - Nin1 drop 36.5 pp; copy match rate Nin1 minus Nin0 baseline +15.2 pp = 42% of the drop.

## Error-offset shape (wrong integer answers vs the G1-correct answer)

* A1: n_wrong_int 268, median_abs 22.00, share_abs_le_1 0.09, share_abs_2_10 0.31, share_abs_11_100 0.53, share_abs_gt_100 0.07, share_positive 0.51
* A2: n_wrong_int 258, median_abs 21.50, share_abs_le_1 0.13, share_abs_2_10 0.27, share_abs_11_100 0.56, share_abs_gt_100 0.04, share_positive 0.52
* A3: n_wrong_int 258, median_abs 22.50, share_abs_le_1 0.10, share_abs_2_10 0.29, share_abs_11_100 0.56, share_abs_gt_100 0.05, share_positive 0.52
* A1u: n_wrong_int 232, median_abs 14.00, share_abs_le_1 0.16, share_abs_2_10 0.32, share_abs_11_100 0.49, share_abs_gt_100 0.03, share_positive 0.56
* F1: n_wrong_int 456, median_abs 31.00, share_abs_le_1 0.09, share_abs_2_10 0.24, share_abs_11_100 0.57, share_abs_gt_100 0.11, share_positive 0.53
* Nin1: n_wrong_int 311, median_abs 10.00, share_abs_le_1 0.09, share_abs_2_10 0.43, share_abs_11_100 0.45, share_abs_gt_100 0.03, share_positive 0.56
* Nout1: n_wrong_int 222, median_abs 23.50, share_abs_le_1 0.11, share_abs_2_10 0.30, share_abs_11_100 0.54, share_abs_gt_100 0.05, share_positive 0.48
* A0: n_wrong_int 231, median_abs 26.00, share_abs_le_1 0.13, share_abs_2_10 0.26, share_abs_11_100 0.55, share_abs_gt_100 0.05, share_positive 0.52
* Nin0: n_wrong_int 165, median_abs 38.00, share_abs_le_1 0.06, share_abs_2_10 0.24, share_abs_11_100 0.62, share_abs_gt_100 0.08, share_positive 0.57
* Nout0: n_wrong_int 267, median_abs 22.00, share_abs_le_1 0.12, share_abs_2_10 0.30, share_abs_11_100 0.50, share_abs_gt_100 0.08, share_positive 0.47

Source-turn format failures: {'F0': 0, 'F1': 0, 'Nin0': 0, 'Nin1': 0, 'Nout0': 0, 'Nout1': 0}. Think-tag outputs: {'A0': 0, 'A1': 0, 'A2': 0, 'A3': 0, 'A0u': 0, 'A1u': 0, 'F0': 0, 'F1': 0, 'Nin0': 0, 'Nin1': 0, 'Nout0': 0, 'Nout1': 0} (protocol failures: 0).
