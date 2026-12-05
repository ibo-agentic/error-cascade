# Stage 4 results: Qwen/Qwen3-8B (qwen3_8b)

Revision b968826d, greedy, K = 2 moves per turn, history length L = 100, grid-turn count R = 40, build ac5c99047809207e, common 88841d0b0eefa3a3.

* Frozen analysis hashes: unchanged (frozen 2026-12-05 11:11:01 +0530).
* Integrity: every history, position, offset and grading reproduced from the raw outputs with the frozen builders and parse rule

Corruption: shown_t = true_t + e_t with a fresh non-zero offset in +-1..5 on one random coordinate per corrupted turn (transient: it never enters the next true position). W1 corrupts turns 1..L; W3 corrupts turns 1..L-5 (same offsets as W1) and leaves the last five clean. Mean corrupted turns per sample: W0 0.0, W1 100.0, W3 95.0.

| arm | n | G1 acc % | G2 acc % | parse fail % | think tags | mean prompt tokens | max |
|---|---|---|---|---|---|---|---|
| W0 | 400 | 55.2 | 55.2 | 0.0 | 0 | 3519 | 3629 |
| W1 | 400 | 47.5 | 0.5 | 0.0 | 0 | 3519 | 3629 |
| W3 | 400 | 50.0 | 50.0 | 0.0 | 0 | 3519 | 3629 |
| FM0 | 600 | 45.0 | 45.0 | 0.0 | 0 | 3316 | 3357 |
| FM1 | 600 | 45.7 | 45.7 | 0.0 | 0 | 3312 | 3352 |
| FU0 | 600 | 45.5 | 45.5 | 0.0 | 0 | 3313 | 3354 |
| FU1 | 600 | 46.3 | 46.3 | 0.0 | 0 | 3309 | 3349 |

## Claims (95% CI for bar claims, 90% CI for TOST; exact McNemar; floor rule: baseline arm below 25% = uninformative)

* **T0** Self-conditioning exists on the grid walk (gate): W0 - W1: +7.8 pp [+2.8, +12.8] (bar >= 10 pp and CI lower > 0), exact McNemar p = 0.0035, baseline W0 55.2% -> **FAIL**
* **T1** Clean recent positions do not remove the drop: W0 - W3: +5.2 pp [+1.5, +9.2] (bar >= 5 pp and CI lower > 0), exact McNemar p = 0.0111, baseline W0 55.2% -> **UNINFORMATIVE (T0 gate failed: reported, no claim)** (raw verdict: pass)
* **T1b** ...and barely reduce it (secondary): W3 - W1 within +-5 pp: +2.5 pp [-1.2, +6.2] (TOST +-5 pp (90% CI inside)), exact McNemar p = 0.3374, baseline W0 55.2% -> **UNINFORMATIVE (T0 gate failed: reported, no claim)** (raw verdict: fail)
* **T2** Far contagion is null, with a marker: FM0 - FM1 within +-5 pp: -0.7 pp [-1.8, +0.5] (TOST +-5 pp (90% CI inside)), exact McNemar p = 0.4807, baseline FM0 45.0% -> **PASS**
* **T3** Far contagion is null, without a marker: FU0 - FU1 within +-5 pp: -0.8 pp [-2.0, +0.3] (TOST +-5 pp (90% CI inside)), exact McNemar p = 0.3593, baseline FU0 45.5% -> **PASS**
* (reported) marker interaction (FU0 - FU1) - (FM0 - FM1): -0.2 pp [-2.0, +1.7]
* (reported) FU0 - FM0 (cost of the missing marker alone): +0.5 pp [-1.3, +2.3], McNemar p = 0.7111

## W1 copy fingerprint (answer = shown position at L + target moves + the offset e_L of the last history turn)

W1 G1 errors: 210; share with deviation = e_L: 3.8% [1.4, 6.6]; offset-matched null (e_L of a random other seed, 1,000 draws) 3.6% (1.4-6.2); excess +0.2 pp.
Share of G1 errors that are corruption-like (one coordinate, |deviation| <= 5): W0 77.1%, W1 70.0%, W3 71.5%.


## What the G1-wrong answers are (reported, no pass bar; every G1-wrong answer in exactly one category, by precedence a-e)

| arm | G1-wrong | (a) G2-correct (the model recomputed the true position) | (b) no move applied (answer = the shown position) | (c) copy fingerprint (answer = shown + moves + the last corruption offset) | (d) other parse-valid answer | (e) parse failure | copy null (1,000 draws) | excess over null |
|---|---|---|---|---|---|---|---|---|
| W0 | 179 | 0 (0.0%) | 4 (2.2%) | 0 (0.0%) | 175 (97.8%) | 0 (0.0%) | 0.0% (0.0-0.0) | +0.0 pp |
| W1 | 210 | 2 (1.0%) | 9 (4.3%) | 7 (3.3%) | 192 (91.4%) | 0 (0.0%) | 3.3% (1.0-5.7) | -0.0 pp |
| W3 | 200 | 0 (0.0%) | 7 (3.5%) | 4 (2.0%) | 189 (94.5%) | 0 (0.0%) | 3.5% (1.5-6.0) | -1.5 pp |

## Error-offset shape (wrong parsed answers vs the G1-correct answer)

* W0: n_wrong_parsed 179, share_one_coordinate 0.95, share_corruption_like 0.77, median_manhattan 2.00, share_manhattan_le_1 0.23, share_manhattan_gt_10 0.04
* W1: n_wrong_parsed 210, share_one_coordinate 0.89, share_corruption_like 0.70, median_manhattan 3.00, share_manhattan_le_1 0.16, share_manhattan_gt_10 0.05
* W3: n_wrong_parsed 200, share_one_coordinate 0.93, share_corruption_like 0.71, median_manhattan 3.00, share_manhattan_le_1 0.20, share_manhattan_gt_10 0.04
* FM0: n_wrong_parsed 330, share_one_coordinate 0.96, share_corruption_like 0.70, median_manhattan 3.00, share_manhattan_le_1 0.21, share_manhattan_gt_10 0.05
* FM1: n_wrong_parsed 326, share_one_coordinate 0.95, share_corruption_like 0.70, median_manhattan 3.00, share_manhattan_le_1 0.21, share_manhattan_gt_10 0.05
* FU0: n_wrong_parsed 327, share_one_coordinate 0.95, share_corruption_like 0.70, median_manhattan 3.00, share_manhattan_le_1 0.20, share_manhattan_gt_10 0.05
* FU1: n_wrong_parsed 322, share_one_coordinate 0.95, share_corruption_like 0.70, median_manhattan 3.00, share_manhattan_le_1 0.21, share_manhattan_gt_10 0.05

Think-tag outputs: {'W0': 0, 'W1': 0, 'W3': 0, 'FM0': 0, 'FM1': 0, 'FU0': 0, 'FU1': 0} (protocol failures: 0).
