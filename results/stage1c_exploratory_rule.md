# EXPLORATORY — NOT PRE-REGISTERED

# Stage 1c second exploratory re-analysis: consistent steps, offset shape, and an own-history fingerprint

**This is exploratory.** It was written after seeing the pre-registered Stage 1c result and after the first exploratory analysis. Nothing here is a decision, there is no multiplicity correction, and nothing changes the frozen analysis. Data: build `89ebb1b5…`, Qwen3-8B, 400 samples per p. Cluster bootstrap over the 400 key sequences, 10,000 resamples, seed 20261203; permutations: 1,000, same seed family.

**Reconstruction check (from `explore_1c_conditional`):** 2400 samples (237,600 shown totals) rebuilt from the keys and the logged draws match THEIR injection exactly.

Definitions: e_t = shown_t − true_t (turns 1..99); step noise n_t = e_t − e_{t−1} (t = 2..99), a *consistent step* is n_t = 0; g = shown_99 + v (G1 target); offset o = answer − g (a G1 error has o ≠ 0).

## E6a. Does accuracy track consistent steps?

Logistic regression of G1 correctness on the history predictors, all samples at all p (2,400 rows, 400 clusters). Coefficients are log-odds (counts per 10 turns, window counts per step); 'with p fixed effects' adds one intercept per p, 'without' has a single intercept.

| model | without p fixed effects | with p fixed effects |
|---|---|---|
| i: corrupted turns 1..98 (per 10) | corrupted turns (per 10): -0.090 [-0.115, -0.065] (OR 0.91) | corrupted turns (per 10): -0.108 [-0.353, +0.129] (OR 0.90) |
| ii: consistent steps t=2..99 (per 10) | consistent steps (per 10): +0.080 [+0.058, +0.103] (OR 1.08) | consistent steps (per 10): +0.157 [-0.029, +0.350] (OR 1.17) |
| iii: consistent steps in last 1 (per step) | consistent steps in last 1: +0.298 [+0.128, +0.473] (OR 1.35) | consistent steps in last 1: -0.212 [-0.456, +0.025] (OR 0.81) |
| iii: consistent steps in last 3 (per step) | consistent steps in last 3: +0.166 [+0.103, +0.231] (OR 1.18) | consistent steps in last 3: -0.023 [-0.138, +0.091] (OR 0.98) |
| iii: consistent steps in last 5 (per step) | consistent steps in last 5: +0.121 [+0.082, +0.161] (OR 1.13) | consistent steps in last 5: +0.013 [-0.073, +0.097] (OR 1.01) |
| iii: consistent steps in last 10 (per step) | consistent steps in last 10: +0.070 [+0.050, +0.091] (OR 1.07) | consistent steps in last 10: +0.021 [-0.041, +0.084] (OR 1.02) |
| iii: consistent steps in last 20 (per step) | consistent steps in last 20: +0.037 [+0.027, +0.048] (OR 1.04) | consistent steps in last 20: +0.020 [-0.022, +0.062] (OR 1.02) |
| iv: turn 99 clean | turn 99 clean: +0.424 [+0.238, +0.612] (OR 1.53) | turn 99 clean: +0.016 [-0.250, +0.277] (OR 1.02) |
| joint i+iv | corrupted turns (per 10): -0.089 [-0.124, -0.054] (OR 0.91)<br>turn 99 clean: +0.008 [-0.259, +0.268] (OR 1.01) | corrupted turns (per 10): -0.108 [-0.353, +0.129] (OR 0.90)<br>turn 99 clean: +0.016 [-0.249, +0.277] (OR 1.02) |
| joint ii+iv | consistent steps (per 10): +0.075 [+0.045, +0.105] (OR 1.08)<br>turn 99 clean: +0.061 [-0.199, +0.312] (OR 1.06) | consistent steps (per 10): +0.156 [-0.029, +0.350] (OR 1.17)<br>turn 99 clean: +0.005 [-0.262, +0.267] (OR 1.01) |
| joint i+ii | corrupted turns (per 10): -0.093 [-0.165, -0.024] (OR 0.91)<br>consistent steps (per 10): -0.003 [-0.068, +0.060] (OR 1.00) | corrupted turns (per 10): +0.170 [-0.249, +0.590] (OR 1.19)<br>consistent steps (per 10): +0.263 [-0.059, +0.593] (OR 1.30) |
| joint i+ii+iv | corrupted turns (per 10): -0.092 [-0.168, -0.018] (OR 0.91)<br>consistent steps (per 10): -0.003 [-0.068, +0.060] (OR 1.00)<br>turn 99 clean: +0.008 [-0.259, +0.269] (OR 1.01) | corrupted turns (per 10): +0.170 [-0.250, +0.589] (OR 1.19)<br>consistent steps (per 10): +0.263 [-0.059, +0.597] (OR 1.30)<br>turn 99 clean: -0.002 [-0.270, +0.258] (OR 1.00) |
| joint i+iii(1)+iv | corrupted turns (per 10): -0.107 [-0.145, -0.070] (OR 0.90)<br>consistent steps in last 1: -0.300 [-0.555, -0.039] (OR 0.74)<br>turn 99 clean: +0.153 [-0.142, +0.435] (OR 1.17) | corrupted turns (per 10): -0.127 [-0.375, +0.115] (OR 0.88)<br>consistent steps in last 1: -0.302 [-0.582, -0.028] (OR 0.74)<br>turn 99 clean: +0.163 [-0.137, +0.453] (OR 1.18) |
| joint i+iii(3)+iv | corrupted turns (per 10): -0.099 [-0.146, -0.055] (OR 0.91)<br>consistent steps in last 3: -0.038 [-0.145, +0.072] (OR 0.96)<br>turn 99 clean: +0.026 [-0.249, +0.290] (OR 1.03) | corrupted turns (per 10): -0.117 [-0.365, +0.123] (OR 0.89)<br>consistent steps in last 3: -0.033 [-0.152, +0.087] (OR 0.97)<br>turn 99 clean: +0.032 [-0.241, +0.301] (OR 1.03) |
| joint i+iii(5)+iv | corrupted turns (per 10): -0.090 [-0.142, -0.040] (OR 0.91)<br>consistent steps in last 5: -0.003 [-0.078, +0.073] (OR 1.00)<br>turn 99 clean: +0.009 [-0.262, +0.272] (OR 1.01) | corrupted turns (per 10): -0.105 [-0.354, +0.136] (OR 0.90)<br>consistent steps in last 5: +0.006 [-0.082, +0.094] (OR 1.01)<br>turn 99 clean: +0.014 [-0.257, +0.281] (OR 1.01) |
| joint i+iii(10)+iv | corrupted turns (per 10): -0.085 [-0.149, -0.023] (OR 0.92)<br>consistent steps in last 10: +0.003 [-0.046, +0.054] (OR 1.00)<br>turn 99 clean: +0.007 [-0.263, +0.267] (OR 1.01) | corrupted turns (per 10): -0.091 [-0.346, +0.156] (OR 0.91)<br>consistent steps in last 10: +0.015 [-0.050, +0.081] (OR 1.02)<br>turn 99 clean: +0.011 [-0.258, +0.275] (OR 1.01) |
| joint i+iii(20)+iv | corrupted turns (per 10): -0.086 [-0.157, -0.016] (OR 0.92)<br>consistent steps in last 20: +0.001 [-0.028, +0.030] (OR 1.00)<br>turn 99 clean: +0.008 [-0.260, +0.269] (OR 1.01) | corrupted turns (per 10): -0.075 [-0.343, +0.185] (OR 0.93)<br>consistent steps in last 20: +0.015 [-0.031, +0.062] (OR 1.02)<br>turn 99 clean: +0.011 [-0.257, +0.273] (OR 1.01) |

**Leave-one-p-out predictive log-likelihood** (no p fixed effects; train on the other five p values, predict the held-out p; mean per sample, higher is better; the CI is the cluster bootstrap of the difference to model i):

| model | mean held-out log-lik per sample | difference vs model i [CI] |
|---|---|---|
| joint i+iii(1)+iv | -0.6244 | – |
| i: corrupted turns 1..98 (per 10) | -0.6249 | – |
| joint i+iv | -0.6250 | -0.0001 [-0.0017, +0.0008] |
| p (linear) | -0.6251 | – |
| joint i+iii(3)+iv | -0.6253 | – |
| joint i+iii(10)+iv | -0.6253 | – |
| joint i+ii | -0.6254 | – |
| joint i+iii(20)+iv | -0.6254 | – |
| joint i+ii+iv | -0.6255 | -0.0006 [-0.0056, +0.0008] |
| joint i+iii(5)+iv | -0.6255 | – |
| joint ii+iv | -0.6268 | -0.0019 [-0.0049, +0.0004] |
| ii: consistent steps t=2..99 (per 10) | -0.6268 | -0.0019 [-0.0042, +0.0003] |
| iii: consistent steps in last 20 (per step) | -0.6272 | – |
| iii: consistent steps in last 10 (per step) | -0.6276 | – |
| iii: consistent steps in last 5 (per step) | -0.6290 | -0.0041 [-0.0085, -0.0005] |
| iii: consistent steps in last 3 (per step) | -0.6314 | – |
| iv: turn 99 clean | -0.6324 | -0.0075 [-0.0142, -0.0022] |
| iii: consistent steps in last 1 (per step) | -0.6353 | – |
| intercept only | -0.6383 | – |

**For a fixed number of corrupted turns, does clustering of the corruption (more consistent steps) predict higher accuracy?** Samples with p > 0, binned by the number of corrupted turns (width 10); inside each bin, samples above vs below the median consistent-step count (ties excluded), pooled over bins weighted by bin size.

| corrupted turns | n | median consistent steps | n high / low | acc high | acc low | diff (pp) |
|---|---|---|---|---|---|---|
| 0-9 | 201 | 84 | 82 / 90 | 42.7% | 43.3% | -0.7 |
| 10-19 | 278 | 74 | 138 / 123 | 37.7% | 33.3% | +4.3 |
| 20-29 | 294 | 57 | 130 / 140 | 37.7% | 36.4% | +1.3 |
| 30-39 | 63 | 40 | 31 / 27 | 38.7% | 48.1% | -9.4 |
| 40-49 | 261 | 30 | 104 / 130 | 38.5% | 24.6% | +13.8 |
| 50-59 | 107 | 23 | 50 / 51 | 40.0% | 29.4% | +10.6 |
| 60-69 | 176 | 12 | 77 / 81 | 26.0% | 23.5% | +2.5 |
| 70-79 | 214 | 9 | 88 / 90 | 26.1% | 26.7% | -0.5 |
| 90-99 | 380 | 5 | 129 / 179 | 21.7% | 21.2% | +0.5 |

Pooled difference (more − fewer consistent steps, same number of corrupted turns): **+3.10 pp** [-0.9, 7.2]. Correlation between corrupted-turn count and consistent-step count: -0.96 pooled; within p: p=0.1: -0.98, p=0.25: -0.96, p=0.5: -0.85, p=0.75: -0.63, p=1.0: -0.03.

## E6b. Offset shape of G1 errors (|o| ≤ 30)

Total-variation (TV) distance between the offset histogram of the group and (1) the p = 0 error offsets (n = 237, 55.3% with |o| ≤ 20), (2) the pooled non-zero step-noise distribution at the same p. TV 0 = same shape, 1 = disjoint. CIs: cluster bootstrap.

| group | errors | with \|o\|≤30 | share with \|o\|≤20 (of all errors) [CI] | TV vs p=0 errors [CI] | TV vs step noise [CI] |
|---|---|---|---|---|---|
| p=0.1 | last clean | 225 | 131 | 54.7% [48.4, 61.0] | 0.140 [0.129, 0.244] (boot mean 0.183) | 0.511 [0.455, 0.592] (boot mean 0.525) |
| p=0.1 | last corrupted | 20 | 12 | 60.0% [37.5, 81.0] | 0.381 [0.402, 0.742] (boot mean 0.550) | 0.556 [0.559, 0.808] (boot mean 0.684) |
| p=0.25 | last clean | 211 | 130 | 53.1% [46.3, 59.8] | 0.238 [0.223, 0.364] (boot mean 0.292) | 0.486 [0.433, 0.577] (boot mean 0.506) |
| p=0.25 | last corrupted | 47 | 23 | 44.7% [30.8, 59.2] | 0.445 [0.419, 0.700] (boot mean 0.550) | 0.590 [0.592, 0.803] (boot mean 0.686) |
| p=0.5 | last clean | 133 | 77 | 50.4% [41.9, 59.1] | 0.330 [0.332, 0.508] (boot mean 0.415) | 0.469 [0.437, 0.604] (boot mean 0.519) |
| p=0.5 | last corrupted | 132 | 84 | 56.1% [47.5, 64.4] | 0.354 [0.330, 0.528] (boot mean 0.427) | 0.466 [0.438, 0.583] (boot mean 0.510) |
| p=0.75 | last clean | 94 | 57 | 53.2% [43.0, 63.4] | 0.485 [0.440, 0.661] (boot mean 0.549) | 0.396 [0.422, 0.588] (boot mean 0.501) |
| p=0.75 | last corrupted | 200 | 125 | 54.0% [47.0, 60.8] | 0.271 [0.292, 0.453] (boot mean 0.371) | 0.398 [0.370, 0.505] (boot mean 0.437) |
| p=1.0 | last clean | 16 | 10 | 56.2% [30.8, 80.0] | 0.771 [0.719, 0.960] (boot mean 0.837) | 0.716 [0.717, 0.915] (boot mean 0.811) |
| p=1.0 | last corrupted | 293 | 188 | 57.3% [51.7, 62.9] | 0.296 [0.302, 0.458] (boot mean 0.378) | 0.320 [0.305, 0.419] (boot mean 0.361) |
| pooled p>=0.5 | last clean | 243 | 144 | 51.9% [44.8, 58.8] | 0.334 [0.319, 0.475] (boot mean 0.395) | 0.332 [0.339, 0.467] (boot mean 0.401) |
| pooled p>=0.5 | last corrupted | 625 | 397 | 56.0% [50.8, 61.2] | 0.266 [0.276, 0.413] (boot mean 0.342) | 0.346 [0.320, 0.415] (boot mean 0.367) |

**Reading the TV columns:** TV between two *empirical* histograms is biased upward when counts are small, and bootstrap resamples add further sampling noise, so the percentile CI can lie above the point estimate (the bootstrap mean is shown to make this visible). Compare groups with similar counts, and read rows with few errors (e.g. p = 1.0 last clean) as unreliable.

Offset histogram, share of each group's mass by |offset| bin (negative / positive):

| group | n | 1–5 | 6–10 | 11–20 | 21–30 |
|---|---|---|---|---|---|
| last clean (pooled p>=0.5) | 144 | 20.1% / 30.6% | 5.6% / 13.2% | 7.6% / 10.4% | 5.6% / 6.9% |
| last corrupted (pooled p>=0.5) | 397 | 30.2% / 28.7% | 6.0% / 10.8% | 3.8% / 8.6% | 5.3% / 6.5% |
| step noise (pooled p>=0.5) | 100162 | 22.9% / 22.6% | 18.5% / 18.7% | 8.7% / 8.6% | 0.0% / 0.0% |
| p=0 errors | 139 | 25.2% / 38.1% | 7.2% / 10.8% | 5.0% / 7.9% | 2.2% / 3.6% |

## E6c. Own-history fingerprint (main test)

For every G1 error with 0 < |o| ≤ 20: **f_own** = fraction of the sample's own non-zero step-noise values (t = 2..99) equal to o. Null: replace the sample's step-noise list by that of a random other sample at the same p (1,000 permutations); one-sided permutation p = P(null mean ≥ observed).

| p | errors | mean f_own | null mean | ratio | permutation p |
|---|---|---|---|---|---|
| 0.1 | 135 | 0.0431 | 0.0413 | 1.04 | 0.3407 |
| 0.25 | 133 | 0.0433 | 0.0414 | 1.04 | 0.2348 |
| 0.5 | 141 | 0.0460 | 0.0405 | 1.14 | 0.0020 |
| 0.75 | 158 | 0.0381 | 0.0385 | 0.99 | 0.5994 |
| 1.0 | 177 | 0.0379 | 0.0380 | 1.00 | 0.5195 |
| pooled p>0 | 744 | 0.0414 | 0.0398 | 1.04 | 0.0669 |

Recent steps only: fraction of errors whose offset equals one of the sample's own n_t among the last w steps, vs the same null.

| w | p | errors | observed | null mean | permutation p |
|---|---|---|---|---|---|
| 1 | 0.1 | 135 | 1.5% | 1.0% | 0.4136 |
| 1 | 0.25 | 133 | 0.0% | 1.6% | 1.0000 |
| 1 | 0.5 | 141 | 7.1% | 3.4% | 0.0200 |
| 1 | 0.75 | 158 | 5.7% | 3.6% | 0.1239 |
| 1 | 1.0 | 177 | 3.4% | 3.7% | 0.6254 |
| 1 | pooled p>0 | 744 | 3.6% | 2.7% | 0.0849 |
| 3 | 0.1 | 135 | 3.0% | 3.1% | 0.5954 |
| 3 | 0.25 | 133 | 3.0% | 5.4% | 0.9291 |
| 3 | 0.5 | 141 | 13.5% | 8.7% | 0.0340 |
| 3 | 0.75 | 158 | 11.4% | 10.3% | 0.3836 |
| 3 | 1.0 | 177 | 11.3% | 10.8% | 0.4555 |
| 3 | pooled p>0 | 744 | 8.7% | 7.9% | 0.2158 |
| 10 | 0.1 | 135 | 9.6% | 7.5% | 0.2138 |
| 10 | 0.25 | 133 | 17.3% | 16.3% | 0.4226 |
| 10 | 0.5 | 141 | 29.8% | 25.4% | 0.1299 |
| 10 | 0.75 | 158 | 32.3% | 29.2% | 0.2228 |
| 10 | 1.0 | 177 | 35.0% | 31.2% | 0.1658 |
| 10 | pooled p>0 | 744 | 25.7% | 22.7% | 0.0270 |

**Null check at p = 0 (phantom histories).** Each p = 0 sample is given the step-noise history of the same key sequence at p, and the identical procedure is run on the p = 0 errors. The p = 0 answers cannot depend on that history, so no effect is expected.

| statistic | phantom p | errors | observed | null mean | permutation p |
|---|---|---|---|---|---|
| f_own | 0.1 | 131 | 0.0451 | 0.0434 | 0.3447 |
| f_own | 0.25 | 131 | 0.0433 | 0.0428 | 0.4186 |
| f_own | 0.5 | 131 | 0.0437 | 0.0417 | 0.1638 |
| f_own | 0.75 | 131 | 0.0405 | 0.0402 | 0.4366 |
| f_own | 1.0 | 131 | 0.0379 | 0.0383 | 0.5824 |
| f_own | pooled phantom | 655 | 0.0421 | 0.0413 | 0.2408 |
| recent w=1 | pooled phantom | 655 | 2.7% | 2.7% | 0.5245 |
| recent w=3 | pooled phantom | 655 | 6.7% | 7.8% | 0.8811 |
| recent w=10 | pooled phantom | 655 | 24.0% | 22.5% | 0.1888 |

Caveat: the offsets of different errors of one sample are not independent of its history in other ways (e.g. the answer is anchored to g, which contains e_99); the permutation null keeps the step-noise distribution but breaks the sample's own link to its answer.
