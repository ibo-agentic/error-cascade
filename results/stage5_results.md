# Stage 5 results (14B scale check): Qwen/Qwen2.5-14B-Instruct-AWQ (qwen25_14b_awq)

Revision 53953585, 4-bit AWQ, greedy, K = 2 moves per turn, history length L = 100, grid-turn count R = 40, build b4e2d90a50d0692f, common 98cb92d806f0b9af. Stage 5 is a separate scale check and is not merged into Stage 4's claim counting.

* Frozen analysis hashes: unchanged (frozen 2026-12-06 13:01:05 +0530).
* Integrity: every history, position, offset and grading reproduced from the raw outputs with the frozen builders and parse rule
* Quantization kernel (recorded from the run log; information only): Marlin kernel reported: True; fallback warning: False; 4 log line(s) in quantization_check.json.

| arm | n | G1 acc % | G2 acc % | parse fail % | think tags | mean prompt tokens | max | mean output tokens |
|---|---|---|---|---|---|---|---|---|
| W0 | 400 | 59.5 | 59.5 | 0.0 | 0 | 3515 | 3618 | 12.9 |
| W1 | 400 | 52.0 | 3.0 | 0.0 | 0 | 3515 | 3618 | 12.9 |
| FU0 | 600 | 60.0 | 60.0 | 0.0 | 0 | 3310 | 3340 | 12.6 |
| FU1 | 600 | 59.7 | 59.7 | 0.0 | 0 | 3307 | 3339 | 12.6 |

## Claims (95% CI for the bar claim, 90% CI for TOST; exact McNemar; floor rule: baseline arm below 25% = uninformative; U1 is not gated by U0)

* **U0** Within-task harm exists at 14B: W0 - W1: +7.5 pp [+2.8, +12.2] (bar >= 10 pp and CI lower > 0), exact McNemar p = 0.0026, baseline W0 59.5% -> **FAIL**
* **U1** No cross-task spread without a marker at 14B (primary): FU0 - FU1 within +-5 pp: +0.3 pp [-0.8, +1.5] (TOST +-5 pp (90% CI inside)), exact McNemar p = 0.8238, baseline FU0 60.0% -> **PASS**

## Verdict table

    U0: FAIL  +7.5 pp [+2.8, +12.2]
    U1: PASS  +0.3 pp [-0.8, +1.5]

## What the result means for the paper (pre-registration section 5)

* U0: FAIL: within-task harm below our bar at 14B (4-bit): +7.5 pp, 95% CI [+2.8, +12.2].
* U1: PASS: the cross-task null also holds for a 14B model (4-bit).
* Pairing statement (harm within, none across, same model and run): NOT MADE (it needs both U0 and U1 to pass and be informative).

* (reported) FU0 - FU1: +0.3 pp, 95% CI [-1.2, +1.8], McNemar p = 0.8238

## W1 copy fingerprint (answer = shown position at L + target moves + the offset e_L of the last history turn)

W1 G1 errors: 192; share with deviation = e_L: 4.2% [1.6, 7.2]; offset-matched null (e_L of a random other seed, 1,000 draws) 3.8% (1.6-6.8); excess +0.4 pp.
Share of G1 errors that are corruption-like (one coordinate, |deviation| <= 5): W0 70.4%, W1 75.0%.

## What the G1-wrong answers are (reported, no pass bar; every G1-wrong answer in exactly one category, by precedence a-e)

| arm | G1-wrong | (a) G2-correct (the model recomputed the true position) | (b) no move applied (answer = the shown position) | (c) copy fingerprint (answer = shown + moves + the last corruption offset) | (d) other parse-valid answer | (e) parse failure | copy null (1,000 draws) | excess over null |
|---|---|---|---|---|---|---|---|---|
| W0 | 162 | 0 (0.0%) | 3 (1.9%) | 0 (0.0%) | 159 (98.1%) | 0 (0.0%) | 0.0% (0.0-0.0) | +0.0 pp |
| W1 | 192 | 12 (6.2%) | 2 (1.0%) | 8 (4.2%) | 170 (88.5%) | 0 (0.0%) | 3.5% (1.0-6.2) | +0.7 pp |

Think-tag outputs (protocol check, must be 0): {'W0': 0, 'W1': 0, 'FU0': 0, 'FU1': 0} (protocol failures: 0).
