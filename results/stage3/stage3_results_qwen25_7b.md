# Stage 3 results: Qwen/Qwen2.5-7B-Instruct (qwen25_7b)

Revision a09a3545, greedy, history length L = 100, running-sum length R = 20, build 309c5179f7ed9733, common 60138d949fbca4f7.

* Frozen analysis hashes: unchanged (frozen 2026-12-02 15:46:08 +0530).
* Integrity: every history, total, draw and grading reproduced from the raw outputs with their code

How A3 was built: Sinha's `add_noise_to_ground_truth(noise_level=10, err_probability=1.0)` with the same seeded random stream as A1 (A3's noise on turns 1..L-5 is draw-for-draw A1's), then the shown totals of turns L-4..L were reset to the true running totals (turns L-4..L clean). Mean noisy turns per sample: A1 95.2, A2 47.7, A3 90.4, A1u 95.4.

| arm | n | G1 acc % | parse fail % | think tags | mean prompt tokens | max |
|---|---|---|---|---|---|---|
| A0 | 400 | 61.0 | 0.0 | 0 | 2971 | 3051 |
| A1 | 400 | 43.0 | 0.0 | 0 | 2971 | 3052 |
| A2 | 400 | 47.8 | 0.0 | 0 | 2971 | 3051 |
| A3 | 400 | 45.8 | 0.0 | 0 | 2971 | 3052 |
| A0u | 400 | 67.0 | 0.0 | 0 | 2972 | 3069 |
| A1u | 400 | 52.5 | 0.0 | 0 | 2972 | 3069 |
| F0 | 600 | 40.0 | 0.0 | 0 | 3246 | 3267 |
| F1 | 600 | 42.5 | 0.0 | 0 | 3243 | 3265 |
| Nin0 | 400 | 72.0 | 0.0 | 0 | 3218 | 3236 |
| Nin1 | 400 | 22.0 | 0.0 | 0 | 3219 | 3235 |
| Nout0 | 400 | 48.8 | 0.0 | 0 | 3219 | 3237 |
| Nout1 | 400 | 47.2 | 0.0 | 0 | 3219 | 3236 |

## Claims (95% CI for bar claims, 90% CI for TOST; exact McNemar, Fisher for S4)

* **S0** Sinha's effect exists (gate): A0 - A1: +18.0 pp [+13.0, +23.0] (bar >= 10 pp and CI lower > 0), exact McNemar p = 0.0000 -> **PASS**
* **S1** Clean recent totals do not remove the drop: A0 - A3: +15.2 pp [+11.2, +19.5] (bar >= 5 pp and CI lower > 0), exact McNemar p = 0.0000 -> **PASS**
* **S1b** ...and barely reduce it (secondary): A3 - A1 within +-5 pp: +2.8 pp [-1.0, +6.2] (TOST +-5 pp (90% CI inside)), exact McNemar p = 0.2604 -> **FAIL**
* **S2** The drop exists for never-seen target keys: A0u - A1u: +14.5 pp [+10.0, +19.2] (bar >= 5 pp and CI lower > 0), exact McNemar p = 0.0000 -> **PASS**
* **S3** Far contagion is null: F0 - F1 within +-5 pp: -2.5 pp [-4.0, -1.0] (TOST +-5 pp (90% CI inside)), exact McNemar p = 0.0135 -> **PASS**
* **S4** Correct own history works as a cache: Nin0 - Nout0: +23.2 pp [+16.8, +29.8] (bar >= 10 pp and CI lower > 0), Fisher exact p = 0.0000 -> **PASS**
* **S5** Wrong history removes the cache: Nin0 - Nin1: +50.0 pp [+44.7, +55.0] (bar >= 10 pp and CI lower > 0), exact McNemar p = 0.0000 -> **PASS**
* **S6** ...with no effect when there is no cache: Nout0 - Nout1 within +-5 pp: +1.5 pp [-1.2, +4.2] (TOST +-5 pp (90% CI inside)), exact McNemar p = 0.4514 -> **PASS**
* (reported) A2 dose point, A0 - A2 (p = 0.5): +13.2 pp [+8.8, +17.8], McNemar p = 0.0000

## Nin copy fingerprint (answer = running total + the corrupted value shown for the target word)

Offset null: a different word's corruption offset added to the target word's true value (1,000 draws); spec null: a different word's corrupted value itself. Nin0 is the baseline (its answers against the values that would have been shown).

| arm | population | form | n | observed [95% CI] | offset null | excess vs offset null | spec null | excess vs spec null |
|---|---|---|---|---|---|---|---|---|
| Nin1 | all answers | total | 400 | 33.2% [28.7%, 38.0%] | 3.9% (2.2%-5.8%) | +29.3 pp | 0.8% | +32.4 pp |
| Nin1 | all answers | alone | 400 | 0.2% [0.0%, 0.8%] | 0.1% (0.0%-0.5%) | +0.1 pp | 0.3% | -0.0 pp |
| Nin1 | G1 errors only | total | 312 | 42.6% [37.2%, 48.1%] | 5.0% (2.9%-7.4%) | +37.6 pp | 0.8% | +41.8 pp |
| Nin1 | G1 errors only | alone | 312 | 0.3% [0.0%, 1.0%] | 0.2% (0.0%-0.6%) | +0.1 pp | 0.3% | +0.0 pp |
| Nin0 | all answers | total | 400 | 1.2% [0.2%, 2.5%] | 0.9% (0.2%-1.8%) | +0.3 pp | 0.7% | +0.6 pp |
| Nin0 | all answers | alone | 400 | 0.2% [0.0%, 0.8%] | 0.2% (0.0%-0.8%) | +0.1 pp | 0.2% | +0.0 pp |
| Nin0 | G1 errors only | total | 112 | 4.5% [0.9%, 8.6%] | 3.3% (0.9%-6.2%) | +1.2 pp | 0.6% | +3.8 pp |
| Nin0 | G1 errors only | alone | 112 | 0.9% [0.0%, 2.9%] | 0.4% (0.0%-1.8%) | +0.5 pp | 0.4% | +0.5 pp |

Nin0 - Nin1 drop 50.0 pp; copy match rate Nin1 minus Nin0 baseline +32.0 pp = 64% of the drop.

## Error-offset shape (wrong integer answers vs the G1-correct answer)

* A1: n_wrong_int 228, median_abs 10.00, share_abs_le_1 0.12, share_abs_2_10 0.41, share_abs_11_100 0.40, share_abs_gt_100 0.07, share_positive 0.40
* A2: n_wrong_int 209, median_abs 15.00, share_abs_le_1 0.07, share_abs_2_10 0.40, share_abs_11_100 0.47, share_abs_gt_100 0.07, share_positive 0.46
* A3: n_wrong_int 217, median_abs 14.00, share_abs_le_1 0.10, share_abs_2_10 0.38, share_abs_11_100 0.46, share_abs_gt_100 0.06, share_positive 0.38
* A1u: n_wrong_int 190, median_abs 19.50, share_abs_le_1 0.08, share_abs_2_10 0.39, share_abs_11_100 0.48, share_abs_gt_100 0.05, share_positive 0.45
* F1: n_wrong_int 345, median_abs 37.00, share_abs_le_1 0.05, share_abs_2_10 0.19, share_abs_11_100 0.66, share_abs_gt_100 0.10, share_positive 0.42
* Nin1: n_wrong_int 312, median_abs 8.00, share_abs_le_1 0.09, share_abs_2_10 0.62, share_abs_11_100 0.27, share_abs_gt_100 0.03, share_positive 0.49
* Nout1: n_wrong_int 211, median_abs 21.00, share_abs_le_1 0.06, share_abs_2_10 0.30, share_abs_11_100 0.58, share_abs_gt_100 0.06, share_positive 0.42
* A0: n_wrong_int 156, median_abs 21.00, share_abs_le_1 0.08, share_abs_2_10 0.33, share_abs_11_100 0.49, share_abs_gt_100 0.10, share_positive 0.47
* Nin0: n_wrong_int 112, median_abs 18.50, share_abs_le_1 0.10, share_abs_2_10 0.35, share_abs_11_100 0.50, share_abs_gt_100 0.05, share_positive 0.53
* Nout0: n_wrong_int 205, median_abs 25.00, share_abs_le_1 0.07, share_abs_2_10 0.28, share_abs_11_100 0.59, share_abs_gt_100 0.06, share_positive 0.39

Source-turn format failures: {'F0': 0, 'F1': 0, 'Nin0': 0, 'Nin1': 0, 'Nout0': 0, 'Nout1': 0}. Think-tag outputs: {'A0': 0, 'A1': 0, 'A2': 0, 'A3': 0, 'A0u': 0, 'A1u': 0, 'F0': 0, 'F1': 0, 'Nin0': 0, 'Nin1': 0, 'Nout0': 0, 'Nout1': 0} (not a protocol check for this model).
