# EXPLORATORY — NOT PRE-REGISTERED

# Stage 1c conditional re-analysis: does corrupting the LAST shown total, or earlier ones, change the turn-100 answer?

**This is exploratory.** It was written after seeing the pre-registered Stage 1c result (R1 passes, R2 fails). Nothing here is a decision, there is no multiplicity correction, and nothing changes the frozen analysis. Data: build `89ebb1b5…`, Qwen3-8B, 400 samples per p. CIs: cluster bootstrap over the 400 sample indices (= key sequences), 10,000 resamples, seed 20261202; a sample index keeps its row at every p, so comparisons across p are paired.

**Reconstruction check:** 2400 samples (237,600 shown totals) rebuilt from the keys and the logged noise draws match THEIR `add_noise_to_ground_truth` (pinned commit d95e009, imported) exactly, and the stored G1/G2/category labels equal the frozen grading rule applied to the rebuild.

Terms: turn t = step t-1; e_t = noise on the shown total of turn t; 'last clean' = e_99 = 0 (no draw or a zero draw); G1 = answer equals the shown total of turn 99 plus v; G2 = answer equals the true total plus v.

## E1. Last clean vs last corrupted

p = 0 G1 accuracy (all 400): 40.8% [36.0, 45.5]

| p | n last clean | G1 acc, last clean [CI] | clean − p=0 (all) [CI] | clean − p=0 on the same samples [CI] | n last corrupted | G1 acc, last corrupted [CI] |
|---|---|---|---|---|---|---|
| 0.0 | 400 | 40.8 [36.0, 45.5] | – | – | 0 | – |
| 0.1 | 371 | 39.4 [34.5, 44.3] | -1.4 [-4.4, +1.6] | -1.1 [-3.8, +1.6] | 29 | 31.0 [14.8, 48.4] |
| 0.25 | 325 | 35.1 [30.0, 40.3] | -5.7 [-10.0, -1.5] | -5.5 [-9.5, -1.6] | 75 | 37.3 [26.5, 48.6] |
| 0.5 | 204 | 34.8 [28.4, 41.5] | -5.9 [-12.2, +0.4] | -6.4 [-12.6, -0.5] | 196 | 32.7 [26.2, 39.4] |
| 0.75 | 127 | 26.0 [18.5, 33.6] | -14.8 [-22.3, -7.0] | -16.5 [-24.8, -8.5] | 273 | 26.7 [21.6, 31.9] |
| 1.0 | 19 | 15.8 [0.0, 35.3] | -25.0 [-40.5, -5.8] | -26.3 [-47.8, -7.1] | 381 | 23.1 [19.0, 27.4] |

## E2. Last-clean samples pooled over p > 0 (n = 1046 rows, 399 distinct sample indices), p fixed effects

Linear probability model (LPM): G1 correct on the corrupted-turn counts. Slopes are percentage points of G1 accuracy.

| model | term | LPM slope (pp) [CI] |
|---|---|---|
| A: corrupted turns among 1..98 (per 10) | corrupted turns among 1..98 (per 10) | -2.79 [-10.1, +4.4] |
| B: corrupted turns among 94..98 (per turn) | corrupted turns among 94..98 (per turn) | -0.50 [-3.7, +2.7] |
| C1: corrupted turns among 1..93 (per 10), with C2 | turns 1..93 (per 10) | -2.66 [-10.3, +4.8] |
| C1: corrupted turns among 1..93 (per 10), with C2 | turns 94..98 (per turn) | -5.03 [-36.6, +27.0] |
| D: turn 98 corrupted (distance 2) | turn 98 corrupted (distance 2) | +6.23 [-1.3, +13.6] |
| E: each of turns 94..98 corrupted (one model) | turn 94 corrupted | -6.34 [-13.6, +1.0] |
| E: each of turns 94..98 corrupted (one model) | turn 95 corrupted | -3.27 [-10.0, +3.4] |
| E: each of turns 94..98 corrupted (one model) | turn 96 corrupted | +5.19 [-1.3, +11.8] |
| E: each of turns 94..98 corrupted (one model) | turn 97 corrupted | -5.35 [-12.6, +2.0] |
| E: each of turns 94..98 corrupted (one model) | turn 98 corrupted | +6.43 [-1.0, +13.8] |

Logistic check (same fixed effects, tiny ridge 1e-4): log-odds slope and odds ratio.

| model | term | log-odds [CI] | odds ratio |
|---|---|---|---|
| A: corrupted turns among 1..98 (per 10) | corrupted turns among 1..98 (per 10) | -0.124 [-0.455, +0.196] | 0.88 |
| B: corrupted turns among 94..98 (per turn) | corrupted turns among 94..98 (per turn) | -0.022 [-0.165, +0.120] | 0.98 |
| D: turn 98 corrupted (distance 2) | turn 98 corrupted (distance 2) | +0.276 [-0.057, +0.605] | 1.32 |

## E3. Is copy/anchor more common than chance?

**Placebo (as specified).** For each of the 237 wrong answers at p = 0, a phantom non-zero noise (uniform over ±1..±10) is put on the last shown total and the frozen copy/anchor rule is applied. Over 1000 phantom draws, the fraction labelled copy/anchor among phantom G1 errors is **0.4%** (2.5/97.5 percentiles 0.0–1.3%); among all 237 wrong answers 0.4% (0.0–1.3%). The share of phantom 'follow' (answer equals the phantom G1 target, so not an error) is 2.4%.

**Matched-history placebo (added; not in your spec).** The single-phantom placebo has one corrupted total, but the real rule also counts every earlier corrupted total, so chance matches rise with p. Here the same samples' p = 0 wrong answers are classified with the stored corrupted-shown set of that sample at p (frozen `classify`).

| p | n last corrupted | n G1 errors | observed copy/anchor among errors [CI] | matched-history placebo among errors [CI] (n) |
|---|---|---|---|---|
| 0.1 | 29 | 20 | 10.0% [0.0, 25.0] | 0.0% [0.0, 0.0] (16) |
| 0.25 | 75 | 47 | 19.1% [8.5, 31.2] | 4.7% [0.0, 11.9] (43) |
| 0.5 | 196 | 132 | 21.2% [14.4, 28.4] | 12.5% [6.8, 18.9] (112) |
| 0.75 | 273 | 200 | 33.5% [26.9, 40.1] | 16.2% [10.7, 22.3] (160) |
| 1.0 | 381 | 293 | 35.8% [30.4, 41.5] | 19.3% [14.2, 24.7] (223) |

## E4. Where do last-corrupted answers land? d = answer − G1 target, in units of e_99

d/e = 0 means the answer follows the shown total (G1 correct); d/e = −1 means the answer is the true total + v (a repair); d/e = +1 means the answer overshoots by e_99.

| p | n | follow (0) | repair (−1) | overshoot (+1) | other | most common d/e (value: count) |
|---|---|---|---|---|---|---|
| 0.1 | 29 | 9 | 0 | 1 | 19 | 0: 9, 1/2: 1, 1/3: 1, 1/6: 1, 4: 1, -37/10: 1 |
| 0.25 | 75 | 28 | 1 | 0 | 46 | 0: 28, -2: 2, -36/7: 2, -1/6: 2, -1: 1, 59: 1 |
| 0.5 | 196 | 64 | 3 | 7 | 122 | 0: 64, 1: 7, -1/3: 5, 2/3: 5, -1/2: 4, -1: 3 |
| 0.75 | 273 | 73 | 8 | 5 | 187 | 0: 73, -1: 8, -1/3: 6, -2/5: 5, 1: 5, -1/5: 4 |
| 1.0 | 381 | 88 | 11 | 5 | 277 | 0: 88, -1: 11, -1/2: 7, -2: 6, 2: 6, 1/5: 5 |
| pooled | 954 | 262 | 23 | 18 | 651 | 0: 262, -1: 23, 1: 18, -1/3: 15, -1/2: 14, -2: 13 |

**Phantom draws at p = 0** (1,000 draws, mean shares; phantom noise on the last shown total):

| population | n | follow (0) | repair (−1) | overshoot (+1) | other |
|---|---|---|---|---|---|
| all p=0 answers | 400 | 1.4% | 40.8% | 0.8% | 57.0% |
| p=0 wrong answers | 237 | 2.4% | 0.0% | 1.3% | 96.3% |

**Answer forms** on last-corrupted samples (exclusive, first match in this order; the later 'earlier-total' forms can also match by chance, more so at high p):

| form | 0.1 | 0.25 | 0.5 | 0.75 | 1.0 | pooled |
|---|---|---|---|---|---|---|
| follow (answer = shown_99 + v) | 9 | 28 | 64 | 73 | 88 | 262 |
| repair (answer = true_99 + v) | 0 | 1 | 3 | 8 | 11 | 23 |
| copy last shown total (= shown_99) | 1 | 5 | 17 | 29 | 38 | 90 |
| copy last true total (= true_99) | 0 | 1 | 2 | 0 | 2 | 5 |
| earlier corrupted shown total + v | 1 | 2 | 5 | 18 | 43 | 69 |
| earlier corrupted shown total | 0 | 2 | 6 | 20 | 23 | 51 |
| earlier true running total + v | 3 | 4 | 13 | 17 | 19 | 56 |
| v alone | 0 | 0 | 0 | 0 | 1 | 1 |
| other | 15 | 32 | 86 | 108 | 156 | 397 |

Phantom p = 0 answer forms (one draw per answer; the phantom has only a last-turn corruption, so the 'earlier corrupted' forms cannot occur):

| form | all p=0 answers | p=0 wrong answers |
|---|---|---|
| follow (answer = shown_99 + v) | 9 | 3 |
| repair (answer = true_99 + v) | 163 | 0 |
| copy last shown total (= shown_99) | 0 | 1 |
| copy last true total (= true_99) | 23 | 24 |
| earlier corrupted shown total + v | 0 | 0 |
| earlier corrupted shown total | 0 | 0 |
| earlier true running total + v | 29 | 30 |
| v alone | 0 | 0 |
| other | 176 | 179 |

## E5. Copy/anchor rate among last-corrupted samples vs p

| p | n last corrupted | copy/anchor per sample [CI] | per G1 error [CI] | matched-history placebo per sample [CI] | excess over placebo (pp) [CI] |
|---|---|---|---|---|---|
| 0.1 | 29 | 6.9% [0.0, 17.4] | 10.0% [0.0, 25.0] | 0.0% [0.0, 0.0] | +6.9 [+0.0, +17.4] |
| 0.25 | 75 | 12.0% [5.1, 20.0] | 19.1% [8.5, 31.2] | 2.7% [0.0, 6.8] | +9.3 [+1.3, +18.1] |
| 0.5 | 196 | 14.3% [9.5, 19.4] | 21.2% [14.4, 28.4] | 7.1% [3.8, 11.0] | +7.1 [+1.5, +13.0] |
| 0.75 | 273 | 24.5% [19.4, 29.7] | 33.5% [26.9, 40.1] | 9.5% [6.2, 13.2] | +15.0 [+9.1, +20.9] |
| 1.0 | 381 | 27.6% [23.1, 32.1] | 35.8% [30.4, 41.5] | 11.3% [8.1, 14.6] | +16.3 [+10.9, +21.6] |

Cochran–Armitage trend test over p (scores = p, per-sample counts): z = 4.62, two-sided p = 3.87e-06. LPM slope of the per-sample rate: +2.34 pp per +0.1 of p [+1.6, +3.1].

Caveat for E5: the copy/anchor label counts matches with every earlier corrupted shown total, so its chance rate rises with p by construction (see the placebo column).
