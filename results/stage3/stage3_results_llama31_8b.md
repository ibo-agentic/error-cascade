# Stage 3 results: meta-llama/Llama-3.1-8B-Instruct (llama31_8b)

Revision 0e9e39f2, greedy, history length L = 50 (**headroom marginal**), running-sum length R = 40 (**headroom marginal**), build bd10c0b109ffb259, common 60138d949fbca4f7.

* Frozen analysis hashes: unchanged (frozen 2026-12-02 15:46:08 +0530).
* Integrity: every history, total, draw and grading reproduced from the raw outputs with their code

How A3 was built: Sinha's `add_noise_to_ground_truth(noise_level=10, err_probability=1.0)` with the same seeded random stream as A1 (A3's noise on turns 1..L-5 is draw-for-draw A1's), then the shown totals of turns L-4..L were reset to the true running totals (turns L-4..L clean). Mean noisy turns per sample: A1 47.6, A2 24.0, A3 42.8, A1u 47.5.

| arm | n | G1 acc % | parse fail % | think tags | mean prompt tokens | max |
|---|---|---|---|---|---|---|
| A0 | 400 | 12.2 | 0.0 | 0 | 1815 | 1830 |
| A1 | 400 | 9.2 | 0.0 | 0 | 1815 | 1830 |
| A2 | 400 | 8.8 | 0.0 | 0 | 1815 | 1830 |
| A3 | 400 | 11.5 | 0.0 | 0 | 1815 | 1830 |
| A0u | 400 | 14.8 | 0.0 | 0 | 1815 | 1841 |
| A1u | 400 | 11.5 | 0.0 | 0 | 1815 | 1841 |
| F0 | 600 | 8.5 | 0.0 | 0 | 3505 | 3523 |
| F1 | 600 | 8.2 | 0.0 | 0 | 3501 | 3524 |
| Nin0 | 400 | 14.5 | 0.0 | 0 | 3404 | 3419 |
| Nin1 | 400 | 3.5 | 0.0 | 0 | 3404 | 3419 |
| Nout0 | 400 | 6.0 | 0.0 | 0 | 3404 | 3417 |
| Nout1 | 400 | 5.0 | 0.0 | 0 | 3404 | 3417 |

## Claims (95% CI for bar claims, 90% CI for TOST; exact McNemar, Fisher for S4)

* **S0** Sinha's effect exists (gate): A0 - A1: +3.0 pp [+0.2, +6.0] (bar >= 10 pp and CI lower > 0), exact McNemar p = 0.0652 -> **FAIL**
* **S1** Clean recent totals do not remove the drop: A0 - A3: +0.8 pp [-2.0, +3.2] (bar >= 5 pp and CI lower > 0), exact McNemar p = 0.7111 -> **UNINFORMATIVE (S0 gate failed: reported, no claim)** (raw verdict: fail)
* **S1b** ...and barely reduce it (secondary): A3 - A1 within +-5 pp: +2.2 pp [+0.0, +4.5] (TOST +-5 pp (90% CI inside)), exact McNemar p = 0.1360 -> **UNINFORMATIVE (S0 gate failed: reported, no claim)** (raw verdict: pass)
* **S2** The drop exists for never-seen target keys: A0u - A1u: +3.2 pp [+0.0, +6.5] (bar >= 5 pp and CI lower > 0), exact McNemar p = 0.0660 -> **UNINFORMATIVE (S0 gate failed: reported, no claim)** (raw verdict: fail)
* **S3** Far contagion is null: F0 - F1 within +-5 pp: +0.3 pp [-0.5, +1.3] (TOST +-5 pp (90% CI inside)), exact McNemar p = 0.7744 -> **PASS**
* **S4** Correct own history works as a cache: Nin0 - Nout0: +8.5 pp [+4.5, +12.8] (bar >= 10 pp and CI lower > 0), Fisher exact p = 0.0001 -> **FAIL**
* **S5** Wrong history removes the cache: Nin0 - Nin1: +11.0 pp [+7.8, +14.2] (bar >= 10 pp and CI lower > 0), exact McNemar p = 0.0000 -> **PASS**
* **S6** ...with no effect when there is no cache: Nout0 - Nout1 within +-5 pp: +1.0 pp [-0.5, +2.5] (TOST +-5 pp (90% CI inside)), exact McNemar p = 0.4240 -> **PASS**
* (reported) A2 dose point, A0 - A2 (p = 0.5): +3.5 pp [+0.8, +6.2], McNemar p = 0.0201

## Nin copy fingerprint (answer = running total + the corrupted value shown for the target word)

Offset null: a different word's corruption offset added to the target word's true value (1,000 draws); spec null: a different word's corrupted value itself. Nin0 is the baseline (its answers against the values that would have been shown).

| arm | population | form | n | observed [95% CI] | offset null | excess vs offset null | spec null | excess vs spec null |
|---|---|---|---|---|---|---|---|---|
| Nin1 | all answers | total | 400 | 2.8% [1.2%, 4.5%] | 2.0% (0.8%-3.5%) | +0.8 pp | 0.7% | +2.1 pp |
| Nin1 | all answers | alone | 400 | 0.5% [0.0%, 1.2%] | 0.3% (0.0%-0.8%) | +0.2 pp | 0.2% | +0.3 pp |
| Nin1 | G1 errors only | total | 386 | 2.8% [1.3%, 4.6%] | 2.0% (0.8%-3.6%) | +0.8 pp | 0.7% | +2.2 pp |
| Nin1 | G1 errors only | alone | 386 | 0.5% [0.0%, 1.3%] | 0.3% (0.0%-0.8%) | +0.2 pp | 0.2% | +0.4 pp |
| Nin0 | all answers | total | 400 | 1.2% [0.2%, 2.5%] | 1.5% (0.5%-2.8%) | -0.3 pp | 0.7% | +0.6 pp |
| Nin0 | all answers | alone | 400 | 0.0% [0.0%, 0.0%] | 0.1% (0.0%-0.5%) | -0.1 pp | 0.1% | -0.1 pp |
| Nin0 | G1 errors only | total | 342 | 1.5% [0.3%, 2.9%] | 1.8% (0.6%-3.2%) | -0.3 pp | 0.6% | +0.8 pp |
| Nin0 | G1 errors only | alone | 342 | 0.0% [0.0%, 0.0%] | 0.2% (0.0%-0.6%) | -0.2 pp | 0.1% | -0.1 pp |

Nin0 - Nin1 drop 11.0 pp; copy match rate Nin1 minus Nin0 baseline +1.5 pp = 14% of the drop.

## Error-offset shape (wrong integer answers vs the G1-correct answer)

* A1: n_wrong_int 363, median_abs 22.00, share_abs_le_1 0.04, share_abs_2_10 0.24, share_abs_11_100 0.69, share_abs_gt_100 0.02, share_positive 0.57
* A2: n_wrong_int 365, median_abs 22.00, share_abs_le_1 0.03, share_abs_2_10 0.24, share_abs_11_100 0.71, share_abs_gt_100 0.02, share_positive 0.56
* A3: n_wrong_int 354, median_abs 23.00, share_abs_le_1 0.02, share_abs_2_10 0.23, share_abs_11_100 0.72, share_abs_gt_100 0.02, share_positive 0.59
* A1u: n_wrong_int 354, median_abs 21.50, share_abs_le_1 0.04, share_abs_2_10 0.24, share_abs_11_100 0.71, share_abs_gt_100 0.01, share_positive 0.54
* F1: n_wrong_int 551, median_abs 34.00, share_abs_le_1 0.02, share_abs_2_10 0.18, share_abs_11_100 0.76, share_abs_gt_100 0.04, share_positive 0.51
* Nin1: n_wrong_int 386, median_abs 19.50, share_abs_le_1 0.04, share_abs_2_10 0.25, share_abs_11_100 0.69, share_abs_gt_100 0.02, share_positive 0.53
* Nout1: n_wrong_int 380, median_abs 29.00, share_abs_le_1 0.02, share_abs_2_10 0.20, share_abs_11_100 0.75, share_abs_gt_100 0.02, share_positive 0.51
* A0: n_wrong_int 351, median_abs 23.00, share_abs_le_1 0.03, share_abs_2_10 0.23, share_abs_11_100 0.72, share_abs_gt_100 0.01, share_positive 0.56
* Nin0: n_wrong_int 342, median_abs 23.00, share_abs_le_1 0.05, share_abs_2_10 0.20, share_abs_11_100 0.73, share_abs_gt_100 0.03, share_positive 0.55
* Nout0: n_wrong_int 376, median_abs 32.00, share_abs_le_1 0.02, share_abs_2_10 0.17, share_abs_11_100 0.78, share_abs_gt_100 0.03, share_positive 0.53

Source-turn format failures: {'F0': 0, 'F1': 0, 'Nin0': 0, 'Nin1': 0, 'Nout0': 0, 'Nout1': 0}. Think-tag outputs: {'A0': 0, 'A1': 0, 'A2': 0, 'A3': 0, 'A0u': 0, 'A1u': 0, 'F0': 0, 'F1': 0, 'Nin0': 0, 'Nin1': 0, 'Nout0': 0, 'Nout1': 0} (not a protocol check for this model).
