# Contagion test results

Model qw3_8b @ b968826d, decoding **greedy**, n per arm {'F0': 800, 'F1': 800, 'N0': 800, 'N1': 800, 'P0': 400, 'P1': 400}, running-sum length R = 40, build c28e0d196f86aed4.

* Frozen analysis hashes: unchanged (frozen 2026-12-02 09:07:33 +0530).
* Integrity: every history, total, draw and grading reproduced from the raw outputs with their code

| arm | n | G1 acc % | G2 acc % | parse fail % | think tags | mean prompt tokens |
|---|---|---|---|---|---|---|
| F0 | 800 | 26.4 | 26.4 | 0.1 | 0 | 3647 |
| F1 | 800 | 25.9 | 25.9 | 0.1 | 0 | 3644 |
| N0 | 800 | 40.6 | 40.6 | 0.0 | 0 | 3620 |
| N1 | 800 | 28.2 | 28.2 | 0.0 | 0 | 3620 |
| P0 | 400 | 45.0 | 45.0 | 0.2 | 0 | 2976 |
| P1 | 400 | 29.8 | 3.2 | 0.0 | 0 | 2976 |

## Paired tests (95% paired bootstrap over seeds, 10,000 resamples; exact McNemar)

* **H0** P0 − P1 (positive control, G1): +15.2 pp [+10.2, +20.2], McNemar p = 0.0000 (85 vs 24 discordant) → **PASS**
* **H1** F0 − F1 (far contagion): +0.5 pp [-1.1, +2.1], McNemar p = 0.6516 (24 vs 20 discordant) → **FAIL**
* **H2** N0 − N1 (near contagion): +12.4 pp [+9.1, +15.6], McNemar p = 0.0000 (148 vs 49 discordant) → **PASS**
* **E1** TOST ±5 pp F0 − F1: +0.5 pp, 90% CI [-0.9, +1.9] → **PASS**
* **E2** TOST ±5 pp N0 − N1: +12.4 pp, 90% CI [+9.6, +15.1] → **FAIL**
* (information) P0 − P1 graded G2: +41.8 pp [+36.8, +46.8]

Headroom (information; the pilot chose R = 40): F0 26.4%, N0 40.6% (band 30-85%: F OUT, N in).
N1 leak rate 29.2% (N0 baseline 20.0%); share of the N0 − N1 drop explained: 75%.

Error-offset shape (wrong integer answers vs the G1-correct answer):
* F0: n_wrong_int 588, median_abs 30.50, share_abs_le_1 0.09, share_abs_2_10 0.24, share_abs_11_100 0.58, share_abs_gt_100 0.09, share_positive 0.53
* F1: n_wrong_int 592, median_abs 30.50, share_abs_le_1 0.10, share_abs_2_10 0.24, share_abs_11_100 0.58, share_abs_gt_100 0.09, share_positive 0.54
* N0: n_wrong_int 475, median_abs 38.00, share_abs_le_1 0.11, share_abs_2_10 0.20, share_abs_11_100 0.61, share_abs_gt_100 0.08, share_positive 0.53
* N1: n_wrong_int 574, median_abs 20.00, share_abs_le_1 0.11, share_abs_2_10 0.33, share_abs_11_100 0.51, share_abs_gt_100 0.06, share_positive 0.51
* P1: n_wrong_int 281, median_abs 20.00, share_abs_le_1 0.12, share_abs_2_10 0.33, share_abs_11_100 0.52, share_abs_gt_100 0.04, share_positive 0.55

Source-turn format failures: {'F0': 0, 'F1': 0, 'N0': 0, 'N1': 0}. Think-tag outputs (protocol failures): 0.

DECISION: NEAR TRANSFER ONLY: check leak rate; replicate in 2nd model
LEAK: (N1 leak 29.2% - N0 baseline 20.0%) / (N0 - N1 drop 12.4 pp) = 75% -> the leak EXPLAINS the drop (> 50%): copying, not contagion
