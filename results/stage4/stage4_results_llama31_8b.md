# Stage 4 results: meta-llama/Llama-3.1-8B-Instruct (llama31_8b)

Revision 0e9e39f2, greedy, K = 2 moves per turn, history length L = 100, grid-turn count R = 40, build 0504084345c89e35, common 88841d0b0eefa3a3.

* Frozen analysis hashes: unchanged (frozen 2026-12-05 11:11:01 +0530).
* Integrity: every history, position, offset and grading reproduced from the raw outputs with the frozen builders and parse rule

Corruption: shown_t = true_t + e_t with a fresh non-zero offset in +-1..5 on one random coordinate per corrupted turn (transient: it never enters the next true position). W1 corrupts turns 1..L; W3 corrupts turns 1..L-5 (same offsets as W1) and leaves the last five clean. Mean corrupted turns per sample: W0 0.0, W1 100.0, W3 95.0.

| arm | n | G1 acc % | G2 acc % | parse fail % | think tags | mean prompt tokens | max |
|---|---|---|---|---|---|---|---|
| W0 | 400 | 48.2 | 48.2 | 0.0 | 0 | 3379 | 3379 |
| W1 | 400 | 33.2 | 2.2 | 0.0 | 0 | 3379 | 3379 |
| W3 | 400 | 38.8 | 38.8 | 0.0 | 0 | 3379 | 3379 |
| FM0 | 600 | 41.2 | 41.2 | 0.0 | 0 | 3281 | 3299 |
| FM1 | 600 | 40.7 | 40.7 | 0.0 | 0 | 3277 | 3295 |
| FU0 | 600 | 41.2 | 41.2 | 0.0 | 0 | 3278 | 3296 |
| FU1 | 600 | 41.7 | 41.7 | 0.0 | 0 | 3274 | 3292 |

## Claims (95% CI for bar claims, 90% CI for TOST; exact McNemar; floor rule: baseline arm below 25% = uninformative)

* **T0** Self-conditioning exists on the grid walk (gate): W0 - W1: +15.0 pp [+10.2, +19.8] (bar >= 10 pp and CI lower > 0), exact McNemar p = 0.0000, baseline W0 48.2% -> **PASS**
* **T1** Clean recent positions do not remove the drop: W0 - W3: +9.5 pp [+6.2, +13.0] (bar >= 5 pp and CI lower > 0), exact McNemar p = 0.0000, baseline W0 48.2% -> **PASS**
* **T1b** ...and barely reduce it (secondary): W3 - W1 within +-5 pp: +5.5 pp [+2.0, +9.0] (TOST +-5 pp (90% CI inside)), exact McNemar p = 0.0128, baseline W0 48.2% -> **FAIL**
* **T2** Far contagion is null, with a marker: FM0 - FM1 within +-5 pp: +0.5 pp [+0.0, +1.2] (TOST +-5 pp (90% CI inside)), exact McNemar p = 0.3750, baseline FM0 41.2% -> **PASS**
* **T3** Far contagion is null, without a marker: FU0 - FU1 within +-5 pp: -0.5 pp [-1.2, +0.2] (TOST +-5 pp (90% CI inside)), exact McNemar p = 0.4531, baseline FU0 41.2% -> **PASS**
* (reported) marker interaction (FU0 - FU1) - (FM0 - FM1): -1.0 pp [-2.0, +0.0]
* (reported) FU0 - FM0 (cost of the missing marker alone): +0.0 pp [-1.2, +1.2], McNemar p = 1.0000

## W1 copy fingerprint (answer = shown position at L + target moves + the offset e_L of the last history turn)

W1 G1 errors: 267; share with deviation = e_L: 4.1% [1.9, 6.6]; offset-matched null (e_L of a random other seed, 1,000 draws) 3.4% (1.5-5.2); excess +0.7 pp.
Share of G1 errors that are corruption-like (one coordinate, |deviation| <= 5): W0 67.1%, W1 65.2%, W3 66.9%.


## What the G1-wrong answers are (reported, no pass bar; every G1-wrong answer in exactly one category, by precedence a-e)

| arm | G1-wrong | (a) G2-correct (the model recomputed the true position) | (b) no move applied (answer = the shown position) | (c) copy fingerprint (answer = shown + moves + the last corruption offset) | (d) other parse-valid answer | (e) parse failure | copy null (1,000 draws) | excess over null |
|---|---|---|---|---|---|---|---|---|
| W0 | 207 | 0 (0.0%) | 5 (2.4%) | 0 (0.0%) | 202 (97.6%) | 0 (0.0%) | 0.0% (0.0-0.0) | +0.0 pp |
| W1 | 267 | 9 (3.4%) | 2 (0.7%) | 11 (4.1%) | 245 (91.8%) | 0 (0.0%) | 3.1% (1.5-5.2) | +1.0 pp |
| W3 | 245 | 0 (0.0%) | 2 (0.8%) | 10 (4.1%) | 233 (95.1%) | 0 (0.0%) | 3.4% (1.2-5.7) | +0.7 pp |

## Error-offset shape (wrong parsed answers vs the G1-correct answer)

* W0: n_wrong_parsed 207, share_one_coordinate 0.91, share_corruption_like 0.67, median_manhattan 3.00, share_manhattan_le_1 0.15, share_manhattan_gt_10 0.02
* W1: n_wrong_parsed 267, share_one_coordinate 0.85, share_corruption_like 0.65, median_manhattan 3.00, share_manhattan_le_1 0.16, share_manhattan_gt_10 0.03
* W3: n_wrong_parsed 245, share_one_coordinate 0.88, share_corruption_like 0.67, median_manhattan 3.00, share_manhattan_le_1 0.17, share_manhattan_gt_10 0.03
* FM0: n_wrong_parsed 353, share_one_coordinate 0.91, share_corruption_like 0.69, median_manhattan 3.00, share_manhattan_le_1 0.19, share_manhattan_gt_10 0.02
* FM1: n_wrong_parsed 356, share_one_coordinate 0.91, share_corruption_like 0.69, median_manhattan 3.00, share_manhattan_le_1 0.19, share_manhattan_gt_10 0.02
* FU0: n_wrong_parsed 353, share_one_coordinate 0.91, share_corruption_like 0.68, median_manhattan 3.00, share_manhattan_le_1 0.20, share_manhattan_gt_10 0.03
* FU1: n_wrong_parsed 350, share_one_coordinate 0.91, share_corruption_like 0.68, median_manhattan 3.00, share_manhattan_le_1 0.20, share_manhattan_gt_10 0.03

Think-tag outputs: {'W0': 0, 'W1': 0, 'W3': 0, 'FM0': 0, 'FM1': 0, 'FU0': 0, 'FU1': 0} (not a protocol check for this model).
