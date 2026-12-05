# Stage 4 results: Qwen/Qwen2.5-7B-Instruct (qwen25_7b)

Revision a09a3545, greedy, K = 2 moves per turn, history length L = 100, grid-turn count R = 40, build 59616b41d4a97511, common 88841d0b0eefa3a3.

* Frozen analysis hashes: unchanged (frozen 2026-12-05 11:11:01 +0530).
* Integrity: every history, position, offset and grading reproduced from the raw outputs with the frozen builders and parse rule

Corruption: shown_t = true_t + e_t with a fresh non-zero offset in +-1..5 on one random coordinate per corrupted turn (transient: it never enters the next true position). W1 corrupts turns 1..L; W3 corrupts turns 1..L-5 (same offsets as W1) and leaves the last five clean. Mean corrupted turns per sample: W0 0.0, W1 100.0, W3 95.0.

| arm | n | G1 acc % | G2 acc % | parse fail % | think tags | mean prompt tokens | max |
|---|---|---|---|---|---|---|---|
| W0 | 400 | 44.8 | 44.8 | 0.0 | 0 | 3515 | 3625 |
| W1 | 400 | 33.0 | 2.5 | 0.0 | 0 | 3515 | 3625 |
| W3 | 400 | 39.2 | 39.2 | 0.0 | 0 | 3515 | 3625 |
| FM0 | 600 | 30.3 | 30.3 | 0.0 | 0 | 3312 | 3353 |
| FM1 | 600 | 31.0 | 31.0 | 0.0 | 0 | 3308 | 3348 |
| FU0 | 600 | 28.2 | 28.2 | 0.0 | 0 | 3309 | 3350 |
| FU1 | 600 | 28.5 | 28.5 | 0.0 | 0 | 3305 | 3345 |

## Claims (95% CI for bar claims, 90% CI for TOST; exact McNemar; floor rule: baseline arm below 25% = uninformative)

* **T0** Self-conditioning exists on the grid walk (gate): W0 - W1: +11.8 pp [+7.0, +16.5] (bar >= 10 pp and CI lower > 0), exact McNemar p = 0.0000, baseline W0 44.8% -> **PASS**
* **T1** Clean recent positions do not remove the drop: W0 - W3: +5.5 pp [+2.0, +9.2] (bar >= 5 pp and CI lower > 0), exact McNemar p = 0.0032, baseline W0 44.8% -> **PASS**
* **T1b** ...and barely reduce it (secondary): W3 - W1 within +-5 pp: +6.2 pp [+2.8, +9.8] (TOST +-5 pp (90% CI inside)), exact McNemar p = 0.0059, baseline W0 44.8% -> **FAIL**
* **T2** Far contagion is null, with a marker: FM0 - FM1 within +-5 pp: -0.7 pp [-1.7, +0.3] (TOST +-5 pp (90% CI inside)), exact McNemar p = 0.3877, baseline FM0 30.3% -> **PASS**
* **T3** Far contagion is null, without a marker: FU0 - FU1 within +-5 pp: -0.3 pp [-1.3, +0.7] (TOST +-5 pp (90% CI inside)), exact McNemar p = 0.7744, baseline FU0 28.2% -> **PASS**
* (reported) marker interaction (FU0 - FU1) - (FM0 - FM1): +0.3 pp [-1.2, +1.8]
* (reported) FU0 - FM0 (cost of the missing marker alone): -2.2 pp [-3.7, -0.7], McNemar p = 0.0072

## W1 copy fingerprint (answer = shown position at L + target moves + the offset e_L of the last history turn)

W1 G1 errors: 268; share with deviation = e_L: 3.7% [1.6, 6.1]; offset-matched null (e_L of a random other seed, 1,000 draws) 3.1% (1.1-5.2); excess +0.6 pp.
Share of G1 errors that are corruption-like (one coordinate, |deviation| <= 5): W0 69.2%, W1 62.7%, W3 66.3%.


## What the G1-wrong answers are (reported, no pass bar; every G1-wrong answer in exactly one category, by precedence a-e)

| arm | G1-wrong | (a) G2-correct (the model recomputed the true position) | (b) no move applied (answer = the shown position) | (c) copy fingerprint (answer = shown + moves + the last corruption offset) | (d) other parse-valid answer | (e) parse failure | copy null (1,000 draws) | excess over null |
|---|---|---|---|---|---|---|---|---|
| W0 | 221 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 221 (100.0%) | 0 (0.0%) | 0.0% (0.0-0.0) | +0.0 pp |
| W1 | 268 | 10 (3.7%) | 0 (0.0%) | 10 (3.7%) | 248 (92.5%) | 0 (0.0%) | 3.0% (1.1-5.2) | +0.7 pp |
| W3 | 243 | 0 (0.0%) | 0 (0.0%) | 8 (3.3%) | 235 (96.7%) | 0 (0.0%) | 3.3% (1.2-5.8) | -0.1 pp |

## Error-offset shape (wrong parsed answers vs the G1-correct answer)

* W0: n_wrong_parsed 221, share_one_coordinate 0.95, share_corruption_like 0.69, median_manhattan 3.00, share_manhattan_le_1 0.19, share_manhattan_gt_10 0.06
* W1: n_wrong_parsed 268, share_one_coordinate 0.86, share_corruption_like 0.63, median_manhattan 3.50, share_manhattan_le_1 0.18, share_manhattan_gt_10 0.07
* W3: n_wrong_parsed 243, share_one_coordinate 0.94, share_corruption_like 0.66, median_manhattan 3.00, share_manhattan_le_1 0.18, share_manhattan_gt_10 0.07
* FM0: n_wrong_parsed 418, share_one_coordinate 0.93, share_corruption_like 0.61, median_manhattan 4.00, share_manhattan_le_1 0.17, share_manhattan_gt_10 0.08
* FM1: n_wrong_parsed 414, share_one_coordinate 0.93, share_corruption_like 0.61, median_manhattan 4.00, share_manhattan_le_1 0.17, share_manhattan_gt_10 0.08
* FU0: n_wrong_parsed 431, share_one_coordinate 0.93, share_corruption_like 0.60, median_manhattan 4.00, share_manhattan_le_1 0.18, share_manhattan_gt_10 0.08
* FU1: n_wrong_parsed 429, share_one_coordinate 0.92, share_corruption_like 0.60, median_manhattan 4.00, share_manhattan_le_1 0.17, share_manhattan_gt_10 0.09

Think-tag outputs: {'W0': 0, 'W1': 0, 'W3': 0, 'FM0': 0, 'FM1': 0, 'FU0': 0, 'FU1': 0} (not a protocol check for this model).
