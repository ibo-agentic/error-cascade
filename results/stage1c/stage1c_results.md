# Stage 1c results: Sinha et al. filled-history replication with dual grading

Model qw3_8b @ b968826d, vLLM 0.26.0, {'disable_custom_all_reduce': True, 'enforce_eager': True}, GPU ['Tesla T4', 'Tesla T4'], n = 400 per p, their code d95e009. Build 89ebb1b51b03f399.

* Frozen analysis hashes: unchanged.
* Frozen at 2026-12-01 16:48:20 +0530.
* Integrity: all recorded totals, draws and gradings reproduced from the raw outputs with their code

## Per p (accuracy at turn 100, 95% paired-bootstrap CI)

| p | G1 acc (theirs) % | G2 acc (true total) % | G1 errors | repair | copy/anchor | other | prev total corrupted | draws (zero) | effective error rate % | moved toward injected | format fail | truncated | <think> |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 40.8 [36.0, 45.5] | 40.8 [36.0, 45.5] | 237 | 0 | 0 | 237 | 0 | 0 (0) | 0.0 | n/a | 0 | 0 | 0 |
| 0.1 | 38.8 [34.0, 43.5] | 36.5 [31.8, 41.0] | 245 | 0 | 8 | 237 | 29 | 4075 (194) | 9.7 | 60% of 20 | 0 | 0 | 0 |
| 0.25 | 35.5 [31.0, 40.2] | 28.7 [24.5, 33.2] | 258 | 1 | 22 | 235 | 75 | 9927 (530) | 23.5 | 72% of 47 | 0 | 0 | 0 |
| 0.5 | 33.8 [29.0, 38.2] | 18.5 [14.8, 22.5] | 265 | 3 | 47 | 215 | 196 | 19780 (923) | 47.2 | 67% of 132 | 0 | 0 | 0 |
| 0.75 | 26.5 [22.2, 31.0] | 10.2 [7.2, 13.2] | 294 | 8 | 81 | 205 | 273 | 29863 (1385) | 71.2 | 60% of 200 | 0 | 0 | 0 |
| 1.0 | 22.8 [18.8, 27.0] | 3.5 [1.8, 5.5] | 309 | 11 | 109 | 189 | 381 | 40000 (1931) | 95.2 | 64% of 293 | 0 | 0 | 0 |

## Pre-registered decisions

* **R1 (replication):** G1 drop from p = 0 to p = 1.0 = +18.0 pp [13.0, 23.0] (needs ≥ 10 pp and CI > 0): **PASS**
* **R2 (grading artefact):** G1 drop +18.0 pp vs G2 drop +37.2 pp [32.2, 42.2]; drop_G1 − 1.5 × drop_G2 = -37.9 pp [-43.9, -31.8] (needs CI > 0): **FAIL**
* Share of the G1 drop removed by grading against the true total: -107% [-171, -69]
