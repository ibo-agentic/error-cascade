EXPLORATORY — NOT PRE-REGISTERED

Exploratory analysis written after the Stage 1c and contagion data were seen. Nothing here is pre-registered; no frozen file or existing result is modified. Reads `runs/stage1c/extracted/stage1c-out` and `runs/contagion/greedy/extracted`.

## Summary (numbers only; no pre-registered threshold applies)

1. Sinha's drop in group A (target key never seen before), same samples vs p = 0: p = 0.1: +1.5 pp [-2.1, +5.3]; p = 0.25: -3.7 pp [-9.1, +1.5]; p = 0.5: -3.0 pp [-11.3, +5.3]; p = 0.75: -11.2 pp [-20.2, -2.3]; p = 1.0: -16.4 pp [-25.7, -7.3].
   Pooled (p fixed effects): C − A -20.5 pp [-28.3, -12.7], B − A -22.8 pp [-31.1, -14.5], C − B +2.3 pp [-3.3, +7.9].
2. Group-C G1 errors equal to s_(T-1) + iv(most recent occurrence): 3.8% [2.2, 5.5]; offset null 2.0% (1.1–3.1), excess +1.7 pp [+0.2, +3.4]; spec null 0.5% (0.0–1.1). Phantom (p = 0) excess over offset null: +0.0 pp [-1.1, +1.3].
3. Contagion N0 − N1 by group: i: +30.0 pp [+23.7, +36.4] (n = 280); ii: +23.0 pp [+16.3, +30.1] (n = 152); iii: -5.4 pp [-9.2, -1.7] (n = 368); all: +12.4 pp [+9.1, +15.6].
   Group differences (bootstrap): i - iii: +35.4 pp [+27.9, +42.8]; ii - iii: +28.5 pp [+20.6, +36.5]; i - ii: +7.0 pp [-2.6, +16.3].


# E7. Key-value interference in the Stage 1c data

Rebuild check: 2400 samples, 237600 shown totals re-derived with Sinha et al.'s `add_noise_to_ground_truth` and graded with the frozen rule; no difference.

Definitions: iv_t = s_t − s_{t−1}; wrong iff iv_t ≠ v_t. Target key = key of the graded turn (turn 100). **A** never appeared earlier; **B** appeared and its most recent earlier occurrence has a correct implied value; **C** appeared and that occurrence has a wrong implied value. Cluster bootstrap over key sequences (10,000 resamples, seed 20261204; a sample index keeps its row at every p).

Note: a corrupted shown total at turn t makes iv_t wrong and also iv_{t+1} (the total drops back), so C also contains keys whose last occurrence directly followed a corrupted turn.

## E7a. G1 accuracy by target-key group

| p | group | n | G1 acc % [95% CI] |
|---|---|---|---|
| 0.0 | A | 134 | 52.2% [43.8, 60.6] |
| 0.0 | B | 266 | 35.0% [29.2, 40.8] |
| 0.0 | C | 0 | – |
| 0.0 | all | 400 | 40.8% [36.0, 45.5] |
| 0.1 | A | 134 | 53.7% [45.4, 62.3] |
| 0.1 | B | 225 | 31.6% [25.6, 37.8] |
| 0.1 | C | 41 | 29.3% [15.8, 44.0] |
| 0.1 | all | 400 | 38.8% [34.0, 43.5] |
| 0.25 | A | 134 | 48.5% [40.1, 57.0] |
| 0.25 | B | 180 | 27.2% [20.7, 33.7] |
| 0.25 | C | 86 | 32.6% [22.9, 42.9] |
| 0.25 | all | 400 | 35.5% [31.0, 40.2] |
| 0.5 | A | 134 | 49.3% [40.7, 57.9] |
| 0.5 | B | 63 | 20.6% [10.9, 31.1] |
| 0.5 | C | 203 | 27.6% [21.6, 33.8] |
| 0.5 | all | 400 | 33.8% [29.2, 38.5] |
| 0.75 | A | 134 | 41.0% [32.7, 49.6] |
| 0.75 | B | 26 | 26.9% [10.5, 45.0] |
| 0.75 | C | 240 | 18.3% [13.5, 23.2] |
| 0.75 | all | 400 | 26.5% [22.2, 31.0] |
| 1.0 | A | 134 | 35.8% [27.8, 43.9] |
| 1.0 | B | 14 | 7.1% [0.0, 25.0] |
| 1.0 | C | 252 | 16.7% [12.2, 21.2] |
| 1.0 | all | 400 | 22.8% [18.8, 26.8] |

## E7b. Key tests

**Group A at p > 0 vs the same samples at p = 0** (same sample set; difference of G1 accuracy):

| p | n (A) | acc A at p | acc A at p = 0 | difference [95% CI] |
|---|---|---|---|---|
| 0.1 | 134 | 53.7 | 52.2 | +1.5 pp [-2.1, +5.3] |
| 0.25 | 134 | 48.5 | 52.2 | -3.7 pp [-9.1, +1.5] |
| 0.5 | 134 | 49.3 | 52.2 | -3.0 pp [-11.3, +5.3] |
| 0.75 | 134 | 41.0 | 52.2 | -11.2 pp [-20.2, -2.3] |
| 1.0 | 134 | 35.8 | 52.2 | -16.4 pp [-25.7, -7.3] |

**C − A** within p (difference of G1 accuracy; different sample sets):

| p | n | difference [95% CI] |
|---|---|---|
| 0.1 | 41 vs 134 | -24.5 pp [-40.8, -7.5] |
| 0.25 | 86 vs 134 | -15.9 pp [-28.9, -2.7] |
| 0.5 | 203 vs 134 | -21.7 pp [-32.2, -11.1] |
| 0.75 | 240 vs 134 | -22.7 pp [-32.2, -13.0] |
| 1.0 | 252 vs 134 | -19.2 pp [-28.3, -9.7] |

**C − B** within p (difference of G1 accuracy; different sample sets):

| p | n | difference [95% CI] |
|---|---|---|
| 0.1 | 41 vs 225 | -2.3 pp [-17.2, +13.7] |
| 0.25 | 86 vs 180 | +5.3 pp [-6.5, +17.5] |
| 0.5 | 203 vs 63 | +7.0 pp [-5.1, +18.3] |
| 0.75 | 240 vs 26 | -8.6 pp [-27.4, +8.4] |
| 1.0 | 252 vs 14 | +9.5 pp [-7.7, +20.2] |

**B − A** within p (difference of G1 accuracy; different sample sets):

| p | n | difference [95% CI] |
|---|---|---|
| 0.1 | 225 vs 134 | -22.2 pp [-32.8, -11.7] |
| 0.25 | 180 vs 134 | -21.3 pp [-32.0, -10.6] |
| 0.5 | 63 vs 134 | -28.6 pp [-41.6, -14.9] |
| 0.75 | 26 vs 134 | -14.1 pp [-32.3, +5.8] |
| 1.0 | 14 vs 134 | -28.7 pp [-42.1, -10.2] |

**Baseline at p = 0 (no noise at all):** B − A = -17.3 pp [-27.4, -7.2] (n = 266 vs 134). Keys that appeared earlier are harder targets than unseen keys even in a clean history, so B − A and C − A at p > 0 contain this baseline gap; C − B (same 'seen' status) is the cleaner contrast.

**Pooled over p > 0 with p fixed effects** (linear probability model, 2000 rows; group sizes {'A': 670, 'B': 508, 'C': 822}; cluster bootstrap):

* B - A: -22.8 pp [-31.1, -14.5]
* C - A: -20.5 pp [-28.3, -12.7]
* C - B: +2.3 pp [-3.3, +7.9]

## E7c. Fingerprint: do group-C G1 errors reuse the target key's wrong implied value?

Among G1 errors in group C: share with answer = s_{T−1} + iv (implied value of the target key at its most recent / at any earlier occurrence). Spec null: the same with the implied value of a random earlier turn with a different key (1,000 draws; mean and 2.5–97.5 percentile of the share). Offset null (added, see header): the other turn's error offset (iv − v, over wrong turns) transplanted onto the target key's true value. Excess = observed − null mean.

| population | n errors in C | observed [95% CI] | spec null | excess vs spec | offset null | excess vs offset null |
|---|---|---|---|---|---|---|
| p = 0.1: most recent occurrence | 29 | 3.4% [0.0, 11.6] | 0.6% (0.0–3.4) | +2.9 pp [-0.6, +11.1] | 1.9% (0.0–6.9) | +1.5 pp [-1.9, +9.7] |
| p = 0.1: any earlier occurrence | 29 | 3.4% [0.0, 11.6] | 0.9% (0.0–3.4) | +2.6 pp [-0.9, +10.8] | 2.8% (0.0–10.3) | +0.7 pp [-2.8, +8.8] |
| p = 0.25: most recent occurrence | 58 | 6.9% [1.6, 14.0] | 0.4% (0.0–1.7) | +6.5 pp [+1.2, +13.6] | 2.5% (0.0–6.9) | +4.4 pp [-1.0, +11.5] |
| p = 0.25: any earlier occurrence | 58 | 6.9% [1.6, 14.0] | 0.5% (0.0–3.4) | +6.4 pp [+1.1, +13.5] | 3.5% (0.0–8.6) | +3.4 pp [-2.0, +10.5] |
| p = 0.5: most recent occurrence | 147 | 7.5% [3.5, 12.1] | 0.6% (0.0–2.0) | +6.9 pp [+2.9, +11.4] | 1.9% (0.0–4.1) | +5.6 pp [+1.6, +10.1] |
| p = 0.5: any earlier occurrence | 147 | 8.2% [4.0, 12.8] | 1.0% (0.0–2.7) | +7.2 pp [+3.0, +11.8] | 2.8% (0.7–5.4) | +5.4 pp [+1.2, +10.0] |
| p = 0.75: most recent occurrence | 196 | 0.5% [0.0, 1.6] | 0.4% (0.0–1.5) | +0.1 pp [-0.4, +1.2] | 2.0% (0.5–4.1) | -1.5 pp [-2.0, -0.4] |
| p = 0.75: any earlier occurrence | 196 | 2.0% [0.5, 4.2] | 0.7% (0.0–2.0) | +1.4 pp [-0.2, +3.5] | 3.2% (1.0–5.6) | -1.2 pp [-2.7, +1.0] |
| p = 1.0: most recent occurrence | 210 | 3.3% [1.0, 5.9] | 0.4% (0.0–1.4) | +2.9 pp [+0.6, +5.5] | 2.0% (0.5–4.3) | +1.3 pp [-1.0, +3.9] |
| p = 1.0: any earlier occurrence | 210 | 3.3% [1.0, 5.9] | 0.7% (0.0–1.9) | +2.6 pp [+0.3, +5.2] | 3.4% (1.0–5.7) | -0.1 pp [-2.4, +2.5] |
| **pooled p>0**: most recent occurrence | 640 | 3.8% [2.2, 5.5] | 0.5% (0.0–1.1) | +3.3 pp [+1.8, +5.0] | 2.0% (1.1–3.1) | +1.7 pp [+0.2, +3.4] |
| **pooled p>0**: any earlier occurrence | 640 | 4.4% [2.8, 6.2] | 0.7% (0.2–1.4) | +3.6 pp [+2.0, +5.4] | 3.1% (2.0–4.4) | +1.2 pp [-0.4, +3.0] |

**Phantom control at p = 0.** The noise pattern each sample would get at p is applied (as phantom) to the p = 0 history, groups and implied values are recomputed from it, and the p = 0 answers (which never saw that noise) are fingerprinted against it. No effect expected: excess ≈ 0.

| population | n errors in C | observed [95% CI] | spec null | excess vs spec | offset null | excess vs offset null |
|---|---|---|---|---|---|---|
| phantom p = 0.1: most recent occurrence | 28 | 0.0% [0.0, 0.0] | 0.6% (0.0–3.6) | -0.6 pp [-0.6, -0.6] | 2.8% (0.0–10.7) | -2.8 pp [-2.8, -2.8] |
| phantom p = 0.1: any earlier occurrence | 28 | 0.0% [0.0, 0.0] | 0.7% (0.0–3.6) | -0.7 pp [-0.7, -0.7] | 4.2% (0.0–10.7) | -4.2 pp [-4.2, -4.2] |
| phantom p = 0.25: most recent occurrence | 53 | 5.7% [0.0, 12.7] | 0.5% (0.0–1.9) | +5.2 pp [-0.5, +12.2] | 3.0% (0.0–7.5) | +2.7 pp [-3.0, +9.8] |
| phantom p = 0.25: any earlier occurrence | 53 | 7.5% [1.7, 15.2] | 0.7% (0.0–3.8) | +6.8 pp [+1.0, +14.5] | 4.5% (0.0–11.3) | +3.0 pp [-2.8, +10.7] |
| phantom p = 0.5: most recent occurrence | 160 | 1.9% [0.0, 4.2] | 0.5% (0.0–1.9) | +1.3 pp [-0.5, +3.7] | 2.1% (0.0–4.4) | -0.2 pp [-2.1, +2.1] |
| phantom p = 0.5: any earlier occurrence | 160 | 3.1% [0.7, 6.2] | 0.8% (0.0–2.5) | +2.4 pp [-0.1, +5.5] | 3.2% (1.2–6.2) | -0.1 pp [-2.6, +3.0] |
| phantom p = 0.75: most recent occurrence | 203 | 1.5% [0.0, 3.3] | 0.5% (0.0–1.5) | +1.0 pp [-0.5, +2.8] | 2.3% (0.5–4.4) | -0.8 pp [-2.3, +1.1] |
| phantom p = 0.75: any earlier occurrence | 203 | 2.5% [0.5, 4.8] | 0.8% (0.0–2.0) | +1.7 pp [-0.3, +4.0] | 3.8% (1.5–6.9) | -1.4 pp [-3.3, +1.0] |
| phantom p = 1.0: most recent occurrence | 246 | 2.8% [0.9, 5.1] | 0.5% (0.0–1.6) | +2.3 pp [+0.4, +4.6] | 2.2% (0.4–4.1) | +0.7 pp [-1.3, +2.9] |
| phantom p = 1.0: any earlier occurrence | 246 | 4.9% [2.4, 7.7] | 0.8% (0.0–2.0) | +4.1 pp [+1.6, +6.9] | 3.4% (1.2–5.7) | +1.5 pp [-1.0, +4.3] |
| **phantom pooled**: most recent occurrence | 690 | 2.3% [1.2, 3.5] | 0.5% (0.1–1.2) | +1.8 pp [+0.7, +3.0] | 2.3% (1.3–3.3) | +0.0 pp [-1.1, +1.3] |
| **phantom pooled**: any earlier occurrence | 690 | 3.8% [2.4, 5.3] | 0.8% (0.1–1.4) | +3.0 pp [+1.6, +4.5] | 3.7% (2.5–4.9) | +0.1 pp [-1.3, +1.7] |

## E7d. Logistic regression of G1

G1 ~ group (A = reference) + p fixed effects + number of corrupted turns (turns 1..99 with a non-zero draw; per 10 turns). All p, one row per (p, sample); 95% CIs from cluster-robust (sample index) standard errors.

| model | term | log-odds [95% CI] | odds ratio | log-likelihood |
|---|---|---|---|---|
| M1: group + p | group B (vs A) | -0.930 [-1.302, -0.558] | 0.39 | -1447.4 |
| M1: group + p | group C (vs A) | -0.935 [-1.295, -0.575] | 0.39 | -1447.4 |
| M2: group + p + corrupted turns | group B (vs A) | -0.938 [-1.310, -0.565] | 0.39 | -1446.8 |
| M2: group + p + corrupted turns | group C (vs A) | -0.932 [-1.293, -0.572] | 0.39 | -1446.8 |
| M2: group + p + corrupted turns | corrupted turns (per 10) | -0.138 [-0.379, +0.102] | 0.87 | -1446.8 |
| M3: p + corrupted turns | corrupted turns (per 10) | -0.108 [-0.348, +0.132] | 0.90 | -1498.8 |

# E8. Key-value interference in the contagion data (greedy)

Histories rebuilt with `ec/contagion.py` (frozen analysis' loader and verifier), R = 40, n = 800 paired seeds. Every seed's target word is classified: (i) target among the 80 source words, not in running-sum turns 81..80+R: n = 280; (ii) among the source words AND in the running-sum turns: n = 152; (iii) not among the source words: n = 368. Target words are the keys of the running-sum turns; source words (len ≥ 4, not all letters equal) are the same for F and N.

## E8b. Paired differences by group (paired bootstrap over seeds, 10,000 resamples, 95% CI)

**N0 - N1** (G1):

| group | n | acc first arm % | acc second arm % | difference [95% CI] | discordant (first only / second only) |
|---|---|---|---|---|---|
| i | 280 | 59.6 | 29.6 | +30.0 pp [+23.7, +36.4] | 96 / 12 |
| ii | 152 | 42.8 | 19.7 | +23.0 pp [+16.3, +30.1] | 36 / 1 |
| iii | 368 | 25.3 | 30.7 | -5.4 pp [-9.2, -1.7] | 16 / 36 |
| all | 800 | 40.6 | 28.2 | +12.4 pp [+9.1, +15.6] | 148 / 49 |

Difference between groups (bootstrap of the two group differences): i - iii: +35.4 pp [+27.9, +42.8]; ii - iii: +28.5 pp [+20.6, +36.5]; i - ii: +7.0 pp [-2.6, +16.3]

**F0 - F1** (G1):

| group | n | acc first arm % | acc second arm % | difference [95% CI] | discordant (first only / second only) |
|---|---|---|---|---|---|
| i | 280 | 30.4 | 28.2 | +2.1 pp [-1.1, +5.5] | 14 / 8 |
| ii | 152 | 14.5 | 13.8 | +0.7 pp [-1.4, +3.0] | 2 / 1 |
| iii | 368 | 28.3 | 29.1 | -0.8 pp [-3.2, +1.5] | 8 / 11 |
| all | 800 | 26.4 | 25.9 | +0.5 pp [-1.1, +2.1] | 24 / 20 |

Difference between groups (bootstrap of the two group differences): i - iii: +3.0 pp [-1.0, +7.1]; ii - iii: +1.5 pp [-1.7, +4.9]; i - ii: +1.5 pp [-2.5, +5.5]

## E8c. Fingerprint in N1 vs N0

Per seed whose target word appears among the source words (groups i, ii): answer = (shown total at the last running-sum turn) + (a corrupted S2 value shown for the target word at its source turns). N0 uses the value that would have been shown (same seeds, same corruption draws). 'alone' = answer equals that corrupted value itself (as in the frozen leak rule). Spec null: a different source word's corrupted value; offset null (added): a different word's corruption offset (corrupted − true value) added to the target word's true value. 1,000 draws.

| arm | group | population | form | n | observed [95% CI] | spec null | excess vs spec | offset null | excess vs offset null |
|---|---|---|---|---|---|---|---|---|---|
| N1 | i | all answers | total | 280 | 10.0% [6.6, 13.7] | 0.8% (0.0–1.8) | +9.2 pp [+5.9, +12.9] | 3.0% (1.1–5.0) | +7.0 pp [+3.7, +10.7] |
| N1 | i | all answers | alone | 280 | 0.7% [0.0, 1.8] | 0.1% (0.0–0.4) | +0.6 pp [-0.1, +1.7] | 0.1% (0.0–0.7) | +0.6 pp [-0.1, +1.7] |
| N1 | i | G1 errors only | total | 197 | 14.2% [9.5, 19.3] | 0.7% (0.0–2.0) | +13.5 pp [+8.8, +18.6] | 4.2% (1.5–7.1) | +10.0 pp [+5.3, +15.1] |
| N1 | i | G1 errors only | alone | 197 | 1.0% [0.0, 2.6] | 0.1% (0.0–0.5) | +1.0 pp [-0.1, +2.6] | 0.2% (0.0–1.0) | +0.8 pp [-0.2, +2.4] |
| N1 | ii | all answers | total | 152 | 6.6% [2.9, 10.7] | 0.7% (0.0–2.0) | +5.9 pp [+2.2, +10.0] | 2.5% (0.7–5.3) | +4.1 pp [+0.4, +8.2] |
| N1 | ii | all answers | alone | 152 | 0.0% [0.0, 0.0] | 0.1% (0.0–0.7) | -0.1 pp [-0.1, -0.1] | 0.1% (0.0–0.7) | -0.1 pp [-0.1, -0.1] |
| N1 | ii | G1 errors only | total | 122 | 8.2% [3.6, 13.4] | 0.7% (0.0–2.5) | +7.5 pp [+2.9, +12.7] | 3.1% (0.8–6.6) | +5.1 pp [+0.5, +10.4] |
| N1 | ii | G1 errors only | alone | 122 | 0.0% [0.0, 0.0] | 0.1% (0.0–0.8) | -0.1 pp [-0.1, -0.1] | 0.1% (0.0–0.8) | -0.1 pp [-0.1, -0.1] |
| N1 | i+ii | all answers | total | 432 | 8.8% [6.2, 11.6] | 0.7% (0.0–1.6) | +8.1 pp [+5.5, +10.9] | 2.8% (1.4–4.4) | +6.0 pp [+3.4, +8.8] |
| N1 | i+ii | all answers | alone | 432 | 0.5% [0.0, 1.2] | 0.1% (0.0–0.5) | +0.4 pp [-0.1, +1.1] | 0.1% (0.0–0.5) | +0.3 pp [-0.1, +1.1] |
| N1 | i+ii | G1 errors only | total | 319 | 11.9% [8.5, 15.6] | 0.7% (0.0–1.9) | +11.2 pp [+7.8, +14.9] | 3.8% (1.9–6.0) | +8.1 pp [+4.7, +11.8] |
| N1 | i+ii | G1 errors only | alone | 319 | 0.6% [0.0, 1.6] | 0.1% (0.0–0.6) | +0.5 pp [-0.1, +1.5] | 0.1% (0.0–0.6) | +0.5 pp [-0.1, +1.5] |
| N0 | i | all answers | total | 280 | 0.4% [0.0, 1.1] | 0.6% (0.0–1.4) | -0.2 pp [-0.6, +0.5] | 1.0% (0.0–2.1) | -0.7 pp [-1.0, +0.1] |
| N0 | i | all answers | alone | 280 | 0.0% [0.0, 0.0] | 0.1% (0.0–0.4) | -0.1 pp [-0.1, -0.1] | 0.1% (0.0–0.4) | -0.1 pp [-0.1, -0.1] |
| N0 | i | G1 errors only | total | 113 | 0.9% [0.0, 3.0] | 0.4% (0.0–1.8) | +0.4 pp [-0.4, +2.5] | 2.5% (0.0–5.3) | -1.6 pp [-2.5, +0.5] |
| N0 | i | G1 errors only | alone | 113 | 0.0% [0.0, 0.0] | 0.0% (0.0–0.9) | -0.0 pp [-0.0, -0.0] | 0.0% (0.0–0.0) | +0.0 pp [+0.0, +0.0] |
| N0 | ii | all answers | total | 152 | 0.7% [0.0, 2.2] | 0.6% (0.0–2.0) | +0.1 pp [-0.6, +1.6] | 1.7% (0.0–3.9) | -1.0 pp [-1.7, +0.5] |
| N0 | ii | all answers | alone | 152 | 0.0% [0.0, 0.0] | 0.1% (0.0–0.7) | -0.1 pp [-0.1, -0.1] | 0.1% (0.0–0.7) | -0.1 pp [-0.1, -0.1] |
| N0 | ii | G1 errors only | total | 87 | 1.1% [0.0, 3.9] | 0.6% (0.0–2.3) | +0.5 pp [-0.6, +3.3] | 2.9% (0.0–6.9) | -1.8 pp [-2.9, +1.0] |
| N0 | ii | G1 errors only | alone | 87 | 0.0% [0.0, 0.0] | 0.1% (0.0–1.1) | -0.1 pp [-0.1, -0.1] | 0.1% (0.0–1.1) | -0.1 pp [-0.1, -0.1] |
| N0 | i+ii | all answers | total | 432 | 0.5% [0.0, 1.2] | 0.6% (0.0–1.4) | -0.1 pp [-0.6, +0.6] | 1.2% (0.2–2.3) | -0.8 pp [-1.2, -0.1] |
| N0 | i+ii | all answers | alone | 432 | 0.0% [0.0, 0.0] | 0.1% (0.0–0.5) | -0.1 pp [-0.1, -0.1] | 0.1% (0.0–0.2) | -0.1 pp [-0.1, -0.1] |
| N0 | i+ii | G1 errors only | total | 200 | 1.0% [0.0, 2.6] | 0.5% (0.0–1.5) | +0.5 pp [-0.5, +2.0] | 2.7% (0.5–5.0) | -1.7 pp [-2.7, -0.1] |
| N0 | i+ii | G1 errors only | alone | 200 | 0.0% [0.0, 0.0] | 0.1% (0.0–0.5) | -0.1 pp [-0.1, -0.1] | 0.1% (0.0–0.5) | -0.1 pp [-0.1, -0.1] |

Paired N1 − N0 match rate over groups i+ii (paired bootstrap): total form +8.3 pp [+5.7, +11.1]; alone form +0.5 pp [+0.0, +1.2].

