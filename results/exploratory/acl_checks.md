# ACL checks, tables only: [E] exploratory, post hoc

Every section below is [E] exploratory, post hoc: not pre-registered, no pass bars. Frozen files and frozen data are only read. Bootstrap: 10,000 resamples, fixed seed 20261207 (offsets per table). CIs are 95% percentile intervals. n is given in every cell.

Definitions. Repeat count = number of the source-history words equal to the target word (the key of the last turn); bins 0, 1, 2, 3+. Leak = clean arm − wrong-history arm (paired bootstrap over seeds within the bin). Copy share = share of the arm's G1 errors whose answer equals a planted wrong value of the target word (a corrupted value shown at one of its source turns; for the clean arm, the value that would have been shown): total form = parsed − shown running total equals the value; value alone = parsed equals the value. Not defined for repeat count 0 (no planted value). Parse failures count as no copy.

## 1a. Contagion near arms N0 / N1 (greedy), by repeat count: [E] exploratory, post hoc

n = 800 paired seeds; source history = 80 turns; R = 40 running-sum turns.

| repeat count | n items | N0 acc % | N1 acc % | N0 − N1 (pp) | 95% CI | N1 errors (n) | N1 copy share, total form | N1 copy share, value alone | N0 errors (n) | N0 copy share, total form (reference) | N0 copy share, value alone (reference) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 368 | 25.3 | 30.7 | -5.4 | [-9.5, -1.6] | 255 | n/a | n/a | 275 | n/a | n/a |
| 1 | 278 | 47.5 | 28.4 | +19.1 | [13.3, 24.8] | 199 | 8.0% [4.5, 12.1] (16/199) | 0.5% [0.0, 1.6] (1/199) | 146 | 0.7% [0.0, 2.2] (1/146) | 0.0% [0.0, 0.0] (0/146) |
| 2 | 108 | 65.7 | 23.1 | +42.6 | [33.3, 51.9] | 83 | 18.1% [10.3, 26.7] (15/83) | 1.2% [0.0, 3.9] (1/83) | 37 | 2.7% [0.0, 9.1] (1/37) | 0.0% [0.0, 0.0] (0/37) |
| 3+ | 46 | 63.0 | 19.6 | +43.5 | [28.3, 58.7] | 37 | 18.9% [7.7, 32.4] (7/37) | 0.0% [0.0, 0.0] (0/37) | 17 | 0.0% [0.0, 0.0] (0/17) | 0.0% [0.0, 0.0] (0/17) |

## 1b. Stage 3 Nin / Nout by repeat count, per model: [E] exploratory, post hoc

Nin: the target word is among the source words by construction (repeat count ≥ 1); Nout: it is not (repeat count 0).

### qwen3_8b (Nin n = 400 paired seeds, Nout n = 400)

Nin0 / Nin1:

| repeat count | n items | Nin0 acc % | Nin1 acc % | Nin0 − Nin1 (pp) | 95% CI | Nin1 errors (n) | Nin1 copy share, total form | Nin1 copy share, value alone | Nin0 errors (n) | Nin0 copy share, total form (reference) | Nin0 copy share, value alone (reference) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 247 | 55.1 | 24.3 | +30.8 | [24.7, 36.8] | 187 | 19.3% [13.7, 25.1] (36/187) | 6.4% [3.1, 10.2] (12/187) | 111 | 0.9% [0.0, 2.9] (1/111) | 0.0% [0.0, 0.0] (0/111) |
| 2 | 120 | 64.2 | 20.8 | +43.3 | [34.2, 52.5] | 95 | 24.2% [15.8, 33.0] (23/95) | 3.2% [0.0, 7.2] (3/95) | 43 | 0.0% [0.0, 0.0] (0/43) | 2.3% [0.0, 7.7] (1/43) |
| 3+ | 33 | 66.7 | 12.1 | +54.5 | [36.4, 72.7] | 29 | 13.8% [3.3, 26.9] (4/29) | 3.4% [0.0, 11.1] (1/29) | 11 | 9.1% [0.0, 30.0] (1/11) | 0.0% [0.0, 0.0] (0/11) |

Nout0 / Nout1:

| repeat count | n items | Nout0 acc % | Nout1 acc % | Nout0 − Nout1 (pp) | 95% CI | Nout1 errors (n) | Nout1 copy share, total form | Nout1 copy share, value alone | Nout0 errors (n) | Nout0 copy share, total form (reference) | Nout0 copy share, value alone (reference) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 400 | 33.2 | 44.5 | -11.2 | [-15.8, -6.8] | 222 | n/a | n/a | 267 | n/a | n/a |

### llama31_8b (Nin n = 400 paired seeds, Nout n = 400)

Nin0 / Nin1:

| repeat count | n items | Nin0 acc % | Nin1 acc % | Nin0 − Nin1 (pp) | 95% CI | Nin1 errors (n) | Nin1 copy share, total form | Nin1 copy share, value alone | Nin0 errors (n) | Nin0 copy share, total form (reference) | Nin0 copy share, value alone (reference) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 261 | 13.0 | 4.2 | +8.8 | [5.4, 12.6] | 250 | 2.4% [0.8, 4.4] (6/250) | 0.4% [0.0, 1.2] (1/250) | 227 | 0.9% [0.0, 2.2] (2/227) | 0.0% [0.0, 0.0] (0/227) |
| 2 | 106 | 18.9 | 2.8 | +16.0 | [9.4, 23.6] | 103 | 3.9% [1.0, 7.8] (4/103) | 0.0% [0.0, 0.0] (0/103) | 86 | 3.5% [0.0, 7.9] (3/86) | 0.0% [0.0, 0.0] (0/86) |
| 3+ | 33 | 12.1 | 0.0 | +12.1 | [3.0, 24.2] | 33 | 3.0% [0.0, 9.1] (1/33) | 3.0% [0.0, 9.1] (1/33) | 29 | 0.0% [0.0, 0.0] (0/29) | 0.0% [0.0, 0.0] (0/29) |

Nout0 / Nout1:

| repeat count | n items | Nout0 acc % | Nout1 acc % | Nout0 − Nout1 (pp) | 95% CI | Nout1 errors (n) | Nout1 copy share, total form | Nout1 copy share, value alone | Nout0 errors (n) | Nout0 copy share, total form (reference) | Nout0 copy share, value alone (reference) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 400 | 6.0 | 5.0 | +1.0 | [-0.8, 2.8] | 380 | n/a | n/a | 376 | n/a | n/a |

### qwen25_7b (Nin n = 400 paired seeds, Nout n = 400)

Nin0 / Nin1:

| repeat count | n items | Nin0 acc % | Nin1 acc % | Nin0 − Nin1 (pp) | 95% CI | Nin1 errors (n) | Nin1 copy share, total form | Nin1 copy share, value alone | Nin0 errors (n) | Nin0 copy share, total form (reference) | Nin0 copy share, value alone (reference) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 247 | 70.9 | 23.5 | +47.4 | [40.5, 54.3] | 189 | 42.9% [35.6, 50.0] (81/189) | 0.5% [0.0, 1.7] (1/189) | 72 | 2.8% [0.0, 7.2] (2/72) | 0.0% [0.0, 0.0] (0/72) |
| 2 | 120 | 75.8 | 20.0 | +55.8 | [45.8, 65.8] | 96 | 40.6% [31.1, 51.0] (39/96) | 0.0% [0.0, 0.0] (0/96) | 29 | 3.4% [0.0, 12.0] (1/29) | 3.4% [0.0, 11.5] (1/29) |
| 3+ | 33 | 66.7 | 18.2 | +48.5 | [33.3, 66.7] | 27 | 48.1% [29.2, 66.7] (13/27) | 0.0% [0.0, 0.0] (0/27) | 11 | 18.2% [0.0, 44.4] (2/11) | 0.0% [0.0, 0.0] (0/11) |

Nout0 / Nout1:

| repeat count | n items | Nout0 acc % | Nout1 acc % | Nout0 − Nout1 (pp) | 95% CI | Nout1 errors (n) | Nout1 copy share, total form | Nout1 copy share, value alone | Nout0 errors (n) | Nout0 copy share, total form (reference) | Nout0 copy share, value alone (reference) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 400 | 48.8 | 47.2 | +1.5 | [-1.8, 4.8] | 211 | n/a | n/a | 205 | n/a | n/a |

## 2. Recovery share R and decay constant λ: [E] exploratory, post hoc

R = (X3 − X1) / (X0 − X1): Stage 4 grid walk X = W (W0, W1, W3); Stage 3 X = A (A0, A1, A3). λ = −5 / ln(1 − R) (exponential decay over turns, clean window 5). Paired bootstrap resamples seeds jointly across the three arms. R and λ CIs use the draws where they are defined (λ: 0 < R < 1; R: denominator ≠ 0); the counts of draws with R ≤ 0, R ≥ 1 or a zero denominator are given, out of 10,000.

| data | model | n seeds | X0 % | X1 % | X3 % | R | R 95% CI | λ (turns) | λ 95% CI | draws used | draws R ≤ 0 | draws R ≥ 1 | draws denominator 0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Stage 4 W | qwen3_8b | 400 | 55.2 | 47.5 | 50.0 | 0.323 | [-0.500, 0.773] | 12.84 | [3.47, 97.48] | 8392 | 1541 | 63 | 4 |
| Stage 4 W | llama31_8b | 400 | 48.2 | 33.2 | 38.8 | 0.367 | [0.116, 0.559] | 10.95 | [6.10, 36.48] | 9951 | 49 | 0 | 0 |
| Stage 4 W | qwen25_7b | 400 | 44.8 | 33.0 | 39.2 | 0.532 | [0.222, 0.791] | 6.59 | [3.21, 19.06] | 9964 | 29 | 7 | 0 |
| Stage 3 A | qwen3_8b | 400 | 42.2 | 33.0 | 35.5 | 0.270 | [-0.250, 0.605] | 15.87 | [5.22, 117.48] | 8744 | 1251 | 5 | 0 |
| Stage 3 A | llama31_8b | 400 | 12.2 | 9.2 | 11.5 | 0.750 | [-0.333, 2.510] | 3.61 | [1.89, 29.93] | 6281 | 593 | 3043 | 83 |
| Stage 3 A | qwen25_7b | 400 | 61.0 | 43.0 | 45.8 | 0.153 | [-0.109, 0.343] | 30.16 | [11.66, 257.49] | 8816 | 1184 | 0 | 0 |

## 3. Stage 1c: G1 accuracy vs corruption rate p: [E] exploratory, post hoc

n = 400 key sequences per p, paired across p (the same sample index at every p). Bootstrap over key sequences, refitting in each draw.

| p | n | G1 acc % | 95% CI | line fit % | line residual (pp) | residual 95% CI | quadratic fit % | quadratic residual (pp) | residual 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 400 | 40.8 | [36.0, 45.5] | 40.7 | +0.01 | [-1.68, 1.74] | 40.4 | +0.34 | [-1.02, 1.74] |
| 0.1 | 400 | 38.8 | [34.2, 43.5] | 39.0 | -0.21 | [-1.92, 1.50] | 38.9 | -0.14 | [-1.76, 1.52] |
| 0.25 | 400 | 35.5 | [30.8, 40.0] | 36.3 | -0.78 | [-3.21, 1.61] | 36.5 | -0.99 | [-3.43, 1.43] |
| 0.5 | 400 | 33.8 | [29.2, 38.3] | 31.8 | +1.94 | [-1.05, 5.00] | 32.2 | +1.56 | [-0.67, 3.82] |
| 0.75 | 400 | 26.5 | [22.2, 31.0] | 27.3 | -0.84 | [-3.28, 1.61] | 27.5 | -1.03 | [-3.26, 1.21] |
| 1 | 400 | 22.8 | [18.8, 27.0] | 22.9 | -0.12 | [-2.18, 1.90] | 22.5 | +0.25 | [-0.68, 1.19] |

Fits (OLS on the six cell means, equal n per p): accuracy = a + b·p (line), a + b·p + c·p² (quadratic). Coefficients in accuracy units per unit p.

| fit | a (95% CI) | b (95% CI) | c (95% CI) | RSS (pp²) | residual SD (pp) | df | χ² (binomial variance) | p (χ²) | AIC (cell means) | all residual CIs contain 0 |
|---|---|---|---|---|---|---|---|---|---|---|
| line | +0.4074 [0.3617, 0.4532] | -0.1787 [-0.2282, -0.1290] | n/a | 5.14 | 1.1 | 4 | 0.95 | 0.917 | -52.19 | yes |
| quadratic | +0.4041 [0.3556, 0.4524] | -0.1497 [-0.2930, -0.0087] | -0.0294 [-0.1610, 0.1029] | 4.66 | 1.2 | 3 | 0.86 | 0.835 | -50.78 | yes |

Quadratic coefficient c: 95% CI contains 0: yes. The χ² uses independent-binomial variances at the fitted value; the six cells share the same key sequences, so the bootstrap residual intervals are the paired-aware check.
