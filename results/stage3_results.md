# Stage 3 results

Frozen analysis (`analysis/analyze_stage3.py`, `analysis/combine_stage3.py`) run as written; nothing frozen was changed; no thresholds, tests or arms were altered; no new analysis was added in this report.

## a. Freeze and integrity

**Freeze check:** `frozen_check()` (Stage 3, plus the contagion and Stage 1c freezes it depends on): **PASS, no problems**. Git tag `stage3-freeze-v1` = commit `bdcb0542d8ba`; frozen files changed since the tag: **none** (the only later commit adds `results/stage4_commitment_note.md`). COMMON_ID `60138d949fbca4f7de72131a5767814bdba4cc288758886693f11d41bf3a6d7d`: **PASS** (recomputed from the builder; every output carries it).

| frozen file | SHA-256 (CRLF→LF) |
|---|---|
| `analysis/analyze_stage3.py` | `7b9a17a813dbcec8d3d43c8a2be553a1704308867739f2db2090fa117b3cdc27` |
| `analysis/combine_stage3.py` | `8cc784b35a04406b8c51d389238118501e84303821fbbd127fddbd640568a94e` |
| `ec/stage3.py` | `035725a137afe53d1a96aa54b2b2fce0e3404c1e3bc612336a7f696e51ae47ca` |
| `data/stage3_seeds.json` | `54f96d9d68ca5cdea9c6ab129774245e47ccacadb9967fe13e2b38063970ede7` |
| `notebooks/build_stage3_notebook.py` | `e6f8f4a26e2564ab51c450e181511b76c815e9439154e03ae2b57ff381cb7c38` |
| `ec/contagion.py` | `dd889eee747bac7966c8c6ade959522ed1efef1ecf8d2fe9f030e368bfb49581` |
| `ec/sinha.py` | `3d8ddedccb50f7aa069f3a237b50624ce917b0721801fbefb3b80eaf080dac8f` |
| `data/contagion_switch_template.txt` | `dc29f5429ada0b89a283cf9471153a339e5a9ca1883be8d6301ac8b0978adb4f` |
| `data/contagion_S1_template.txt` | `869ac39f985ffb1b767c9dd1104a1ca26c99f7995b961c01402877441f12095f` |
| `data/contagion_S2_template.txt` | `6635a10d03a56b457676e06d499718ca5437a46762e269d75a04a41fd3dff45b` |
| `data/contagion_seeds.json` | `a86eb48445a8472f978d9956ca2ce793880af527a3ee48a4d7a9e6cf4d1acf34` |
| `results/stage3_prereg.md (without the FROZEN-ANALYSIS line and the table between the FROZEN-TABLE markers)` | `2921c64a8fdeca7a740bc6c44fd79b96c8560487d43fe0eb95726e46299c09be` |

Raw output zips (SHA-256): qwen3_8b `35e8453f42551eb9ea188363be1eec7db65d81afa39ca9cf1d3b5062b79d6d17`; llama31_8b `23ffc1fb8418c888f60510313f877aab08f8e30905abced7b16d52dc97dec0d7`; qwen25_7b `6ae57d17d3a1c8abc0ffab0fdc918dd04e2bce9e1e7e250dd0cea29c55a3fcf1`.

| integrity check | qwen3_8b | llama31_8b | qwen25_7b |
|---|---|---|---|
| sidecar checksums of manifest + every arm and pilot file | PASS (12 main + 3 pilot files) | PASS (12 main + 9 pilot files) | PASS (12 main + 3 pilot files) |
| BUILD_ID == frozen prefix (qwen3_8b 71dcc5e1, llama31_8b bd10c0b1, qwen25_7b 309c5179) | PASS | PASS | PASS |
| COMMON_ID == frozen | PASS | PASS | PASS |
| status complete, part all | PASS | PASS | PASS |
| seeds inside the main block 813M..813,999,999 and none in the pilot range 814,000,000..814,099,999 | PASS (2200 manifest seeds, 5200 record seeds, 0 pilot-range) | PASS (2200 manifest seeds, 5200 record seeds, 0 pilot-range) | PASS (2200 manifest seeds, 5200 record seeds, 0 pilot-range) |
| seeds are the frozen ones | PASS | PASS | PASS |
| rows per arm == design | PASS | PASS | PASS |
| parse-failure rate per arm (main) <= 20% | PASS (A0 0.0% A1 0.0% A2 0.0% A3 0.0% A0u 0.0% A1u 0.0% F0 0.0% F1 0.0% N...) | PASS (A0 0.0% A1 0.0% A2 0.0% A3 0.0% A0u 0.0% A1u 0.0% F0 0.0% F1 0.0% N...) | PASS (A0 0.0% A1 0.0% A2 0.0% A3 0.0% A0u 0.0% A1u 0.0% F0 0.0% F1 0.0% N...) |
| sanity gate NOT triggered (parse failures <= 20% in every pilot arm; A0 >= 5% at some L) | PASS (max pilot parse-failure 0.0%; A0 acc by L {'100': 0.38}) | PASS (max pilot parse-failure 0.0%; A0 acc by L {'100': 0.02, '75': 0.04,...) | PASS (max pilot parse-failure 0.0%; A0 acc by L {'100': 0.58}) |
| no context-overflow guard events; every prompt + 1024 <= 8192 | PASS (0 events; longest prompt 3275 tokens) | PASS (0 events; longest prompt 3524 tokens) | PASS (0 events; longest prompt 3271 tokens) |
| model loaded == prereg | PASS (manifest Qwen/Qwen3-8B@b968826d; vLLM log Qwen/Qwen3-8B@b968826d) | PASS (manifest meta-llama/Llama-3.1-8B-Instruct@0e9e39f2; vLLM log meta-l...) | PASS (manifest Qwen/Qwen2.5-7B-Instruct@a09a3545; vLLM log Qwen/Qwen2.5-7...) |
| greedy, fp16, vLLM kwargs | PASS | PASS | PASS |
| run.log exit code 0 | PASS | PASS | PASS |

**Integrity verdict: all three models PASS every check.**
The analysis also rebuilt every history with the frozen builders, re-parsed every raw output with Sinha's parser and re-graded: **no integrity problems** for any model (the pilot files, accuracies, selection rule and sanity gate were re-derived and agree with the manifests).
Pilot settings chosen: qwen3_8b: L = 100, R = 20; llama31_8b: L = 50 (headroom marginal), R = 40 (headroom marginal); qwen25_7b: L = 100, R = 20.
Sanity gate: not triggered for any model. Log lines containing ERROR are vLLM's FlashAttention-2 / compute-capability 7.5 notice (falls back to Triton attention), the same as in the contagion run; no tracebacks, no context-overflow events.

## b. Per-model results (greedy; paired bootstrap 10,000 resamples seed 20261205; S4 unpaired)

### qwen3_8b (L = 100, R = 20; S0 gate FAILED)

G1 accuracy %: A0 42.2, A1 33.0, A2 35.5, A3 35.5, A0u 52.0, A1u 42.0, F0 22.7, F1 24.0, Nin0 58.8, Nin1 22.2, Nout0 33.2, Nout1 44.5  (n: A arms 400, F 600, Nin/Nout 400)

| claim | arms | estimate (pp) | CI | test, p | pre-registered bar | verdict |
|---|---|---|---|---|---|---|
| S0 Sinha's effect exists (gate) | A0 − A1 | +9.2 | [+4.5, +14.0] (95%) | exact McNemar, p = 0.0002 | ≥ 10 pp and 95% CI lower > 0 | **FAIL** |
| S1 Clean recent totals do not remove the drop | A0 − A3 | +6.8 | [+3.0, +10.5] (95%) | exact McNemar, p = 0.0007 | ≥ 5 pp and 95% CI lower > 0 | **UNINFORMATIVE (S0 gate failed; raw verdict pass)** |
| S1b ...and barely reduce it (secondary) | A3 − A1 | +2.5 | [-0.8, +5.8] (90%) | exact McNemar, p = 0.2604 | TOST: 90% CI inside ±5 pp | **UNINFORMATIVE (S0 gate failed; raw verdict fail)** |
| S2 The drop exists for never-seen target keys | A0u − A1u | +10.0 | [+5.2, +14.8] (95%) | exact McNemar, p = 0.0001 | ≥ 5 pp and 95% CI lower > 0 | **UNINFORMATIVE (S0 gate failed; raw verdict pass)** |
| S3 Far contagion is null | F0 − F1 | -1.3 | [-3.2, +0.3] (90%) | exact McNemar, p = 0.2682 | TOST: 90% CI inside ±5 pp | **PASS** |
| S4 Correct own history works as a cache | Nin0 − Nout0 | +25.5 | [+18.8, +32.2] (95%) | Fisher exact, p = 0.0000 | ≥ 10 pp and 95% CI lower > 0 | **PASS** |
| S5 Wrong history removes the cache | Nin0 − Nin1 | +36.5 | [+31.5, +41.5] (95%) | exact McNemar, p = 0.0000 | ≥ 10 pp and 95% CI lower > 0 | **PASS** |
| S6 ...with no effect when there is no cache | Nout0 − Nout1 | -11.2 | [-15.0, -7.5] (90%) | exact McNemar, p = 0.0000 | TOST: 90% CI inside ±5 pp | **FAIL** |

A2 dose (reported, no bar): A0 − A2 = +6.8 pp [+2.8, +10.8], McNemar p = 0.0016.
Nin copy fingerprint (answer = running total + the corrupted value shown for the target word): Nin1 15.8% vs offset-matched null 3.1% (excess +12.6 pp); Nin0 baseline 0.5%; Nin0 − Nin1 drop 36.5 pp, copy excess +15.2 pp = 42% of the drop.
Parse-failure rate: 0.0% in every arm. Think-tag outputs: 0. Mean noisy turns per sample: A0 0.0, A1 95.2, A2 47.7, A3 90.4, A0u 0.0, A1u 95.4.
Error-offset shape of wrong integer answers (median |offset|; share |offset| ≤ 1 / 2–10 / 11–100 / > 100): A1: 22.0; 9.3/30.6/53.4/6.7%; A2: 21.5; 12.8/26.7/56.2/4.3%; A3: 22.5; 10.1/28.7/55.8/5.4%; A1u: 14.0; 15.9/31.9/48.7/3.4%; F1: 31.0; 8.6/23.7/57.2/10.5%; Nin1: 10.0; 9.0/42.8/45.0/3.2%; Nout1: 23.5; 11.3/29.7/53.6/5.4%; A0: 26.0; 13.0/26.4/55.4/5.2%; Nin0: 38.0; 6.1/23.6/62.4/7.9%; Nout0: 22.0; 12.4/29.6/50.2/7.9%

### llama31_8b (L = 50, R = 40; S0 gate FAILED)

G1 accuracy %: A0 12.2, A1 9.2, A2 8.8, A3 11.5, A0u 14.8, A1u 11.5, F0 8.5, F1 8.2, Nin0 14.5, Nin1 3.5, Nout0 6.0, Nout1 5.0  (n: A arms 400, F 600, Nin/Nout 400)

| claim | arms | estimate (pp) | CI | test, p | pre-registered bar | verdict |
|---|---|---|---|---|---|---|
| S0 Sinha's effect exists (gate) | A0 − A1 | +3.0 | [+0.2, +6.0] (95%) | exact McNemar, p = 0.0652 | ≥ 10 pp and 95% CI lower > 0 | **FAIL** |
| S1 Clean recent totals do not remove the drop | A0 − A3 | +0.8 | [-2.0, +3.2] (95%) | exact McNemar, p = 0.7111 | ≥ 5 pp and 95% CI lower > 0 | **UNINFORMATIVE (S0 gate failed; raw verdict fail)** |
| S1b ...and barely reduce it (secondary) | A3 − A1 | +2.2 | [+0.0, +4.5] (90%) | exact McNemar, p = 0.1360 | TOST: 90% CI inside ±5 pp | **UNINFORMATIVE (S0 gate failed; raw verdict pass)** |
| S2 The drop exists for never-seen target keys | A0u − A1u | +3.2 | [+0.0, +6.5] (95%) | exact McNemar, p = 0.0660 | ≥ 5 pp and 95% CI lower > 0 | **UNINFORMATIVE (S0 gate failed; raw verdict fail)** |
| S3 Far contagion is null | F0 − F1 | +0.3 | [-0.5, +1.3] (90%) | exact McNemar, p = 0.7744 | TOST: 90% CI inside ±5 pp | **PASS** |
| S4 Correct own history works as a cache | Nin0 − Nout0 | +8.5 | [+4.5, +12.8] (95%) | Fisher exact, p = 0.0001 | ≥ 10 pp and 95% CI lower > 0 | **FAIL** |
| S5 Wrong history removes the cache | Nin0 − Nin1 | +11.0 | [+7.8, +14.2] (95%) | exact McNemar, p = 0.0000 | ≥ 10 pp and 95% CI lower > 0 | **PASS** |
| S6 ...with no effect when there is no cache | Nout0 − Nout1 | +1.0 | [-0.5, +2.5] (90%) | exact McNemar, p = 0.4240 | TOST: 90% CI inside ±5 pp | **PASS** |

A2 dose (reported, no bar): A0 − A2 = +3.5 pp [+0.8, +6.2], McNemar p = 0.0201.
Nin copy fingerprint (answer = running total + the corrupted value shown for the target word): Nin1 2.8% vs offset-matched null 2.0% (excess +0.8 pp); Nin0 baseline 1.2%; Nin0 − Nin1 drop 11.0 pp, copy excess +1.5 pp = 14% of the drop.
Parse-failure rate: 0.0% in every arm. Think-tag outputs: 0. Mean noisy turns per sample: A0 0.0, A1 47.6, A2 24.0, A3 42.8, A0u 0.0, A1u 47.5.
Error-offset shape of wrong integer answers (median |offset|; share |offset| ≤ 1 / 2–10 / 11–100 / > 100): A1: 22.0; 4.4/24.2/68.9/2.5%; A2: 22.0; 3.0/24.4/71.0/1.6%; A3: 23.0; 2.3/23.4/72.0/2.3%; A1u: 21.5; 3.7/23.7/71.5/1.1%; F1: 34.0; 2.0/18.3/75.7/4.0%; Nin1: 19.5; 3.9/24.9/69.2/2.1%; Nout1: 29.0; 2.4/20.3/75.3/2.1%; A0: 23.0; 2.8/23.4/72.4/1.4%; Nin0: 23.0; 5.0/19.9/72.5/2.6%; Nout0: 32.0; 1.9/17.3/78.2/2.7%

### qwen25_7b (L = 100, R = 20; S0 gate passed)

G1 accuracy %: A0 61.0, A1 43.0, A2 47.8, A3 45.8, A0u 67.0, A1u 52.5, F0 40.0, F1 42.5, Nin0 72.0, Nin1 22.0, Nout0 48.8, Nout1 47.2  (n: A arms 400, F 600, Nin/Nout 400)

| claim | arms | estimate (pp) | CI | test, p | pre-registered bar | verdict |
|---|---|---|---|---|---|---|
| S0 Sinha's effect exists (gate) | A0 − A1 | +18.0 | [+13.0, +23.0] (95%) | exact McNemar, p = 0.0000 | ≥ 10 pp and 95% CI lower > 0 | **PASS** |
| S1 Clean recent totals do not remove the drop | A0 − A3 | +15.2 | [+11.2, +19.5] (95%) | exact McNemar, p = 0.0000 | ≥ 5 pp and 95% CI lower > 0 | **PASS** |
| S1b ...and barely reduce it (secondary) | A3 − A1 | +2.8 | [-1.0, +6.2] (90%) | exact McNemar, p = 0.2604 | TOST: 90% CI inside ±5 pp | **FAIL** |
| S2 The drop exists for never-seen target keys | A0u − A1u | +14.5 | [+10.0, +19.2] (95%) | exact McNemar, p = 0.0000 | ≥ 5 pp and 95% CI lower > 0 | **PASS** |
| S3 Far contagion is null | F0 − F1 | -2.5 | [-4.0, -1.0] (90%) | exact McNemar, p = 0.0135 | TOST: 90% CI inside ±5 pp | **PASS** |
| S4 Correct own history works as a cache | Nin0 − Nout0 | +23.2 | [+16.8, +29.8] (95%) | Fisher exact, p = 0.0000 | ≥ 10 pp and 95% CI lower > 0 | **PASS** |
| S5 Wrong history removes the cache | Nin0 − Nin1 | +50.0 | [+44.7, +55.0] (95%) | exact McNemar, p = 0.0000 | ≥ 10 pp and 95% CI lower > 0 | **PASS** |
| S6 ...with no effect when there is no cache | Nout0 − Nout1 | +1.5 | [-1.2, +4.2] (90%) | exact McNemar, p = 0.4514 | TOST: 90% CI inside ±5 pp | **PASS** |

A2 dose (reported, no bar): A0 − A2 = +13.2 pp [+8.8, +17.8], McNemar p = 0.0000.
Nin copy fingerprint (answer = running total + the corrupted value shown for the target word): Nin1 33.2% vs offset-matched null 3.9% (excess +29.3 pp); Nin0 baseline 1.2%; Nin0 − Nin1 drop 50.0 pp, copy excess +32.0 pp = 64% of the drop.
Parse-failure rate: 0.0% in every arm. Think-tag outputs: 0. Mean noisy turns per sample: A0 0.0, A1 95.2, A2 47.7, A3 90.4, A0u 0.0, A1u 95.4.
Error-offset shape of wrong integer answers (median |offset|; share |offset| ≤ 1 / 2–10 / 11–100 / > 100): A1: 10.0; 12.3/40.8/39.9/7.0%; A2: 15.0; 6.7/39.7/46.9/6.7%; A3: 14.0; 9.7/38.2/45.6/6.5%; A1u: 19.5; 8.4/38.9/47.9/4.7%; F1: 37.0; 5.2/18.8/65.8/10.1%; Nin1: 8.0; 9.0/61.9/26.6/2.6%; Nout1: 21.0; 6.2/29.9/57.8/6.2%; A0: 21.0; 8.3/32.7/49.4/9.6%; Nin0: 18.5; 9.8/34.8/50.0/5.4%; Nout0: 25.0; 6.8/28.3/59.0/5.9%

## c. Combined verdict lines (`analysis/combine_stage3.py`, output verbatim)

```
Stage 3 combined claims (pre-registration section 6)

S0: PER-MODEL  [Sinha's effect exists (gate): A0 - A1] (passes in 1 of 3 testable models; fails in ['qwen3_8b', 'llama31_8b'])
S1: PER-MODEL  [Clean recent totals do not remove the drop: A0 - A3] (testable and passing in only one model (qwen25_7b): not general)
S1b: PER-MODEL  [...and barely reduce it (secondary): A3 - A1 within +-5 pp] (passes in 0 of 1 testable models; fails in ['qwen25_7b'])
S2: PER-MODEL  [The drop exists for never-seen target keys: A0u - A1u] (testable and passing in only one model (qwen25_7b): not general)
S3: GENERAL  [Far contagion is null: F0 - F1 within +-5 pp] (passes in all 3 models where it was testable)
S4: PER-MODEL  [Correct own history works as a cache: Nin0 - Nout0] (passes in 2 of 3 testable models; fails in ['llama31_8b'])
S5: GENERAL  [Wrong history removes the cache: Nin0 - Nin1] (passes in all 3 models where it was testable)
S6: PER-MODEL  [...with no effect when there is no cache: Nout0 - Nout1 within +-5 pp] (passes in 2 of 3 testable models; fails in ['qwen3_8b'])

S0 FAILS IN EVERY NON-QWEN MODEL: the paper says the self-conditioning effect itself is Qwen-specific in our setup (a finding to report, not hide).

Per-model results:
```

**Note on the counting rule.** The frozen §6 rule, as implemented and printed above, calls a claim GENERAL only if it passes in **all** models where it was testable **and** was testable in at least two. Your instruction for this report says "general only if it passes in at least two models"; read as an additional condition it agrees with the frozen rule. Read as a replacement it would differ: S4 (passes in qwen3_8b and qwen25_7b, fails in llama31_8b) and S6 (passes in llama31_8b and qwen25_7b, fails in qwen3_8b) pass in two of three models but are PER-MODEL under the frozen rule, which is the verdict reported. Nothing was reclassified.

Per-model pass counts: S0 1/3; S1 1/1; S1b 0/1; S2 1/1; S3 3/3; S4 2/3; S5 3/3; S6 2/3 (passes / testable).

## d. Deviations from the prereg

* **None** in the design, code, seeds, thresholds, tests or arms: every frozen hash matches the tag, the three outputs carry the frozen BUILD_IDs and COMMON_ID, n per arm is as designed, the seeds are the frozen ones.
* Models run: Qwen3-8B, Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct, so the OLMo fallback was **not** used (as pre-registered when a Llama token exists); combine ran on these three results.
* Housekeeping only: the extracted outputs sit in `runs/stage3/<model>/extracted/` (gitignored, unedited); the per-model analysis files and the combined files were written to `results/stage3/` by the frozen scripts, and this report to `results/stage3_results.{md,json}`.

## e. Observations (reported as found; not explained, nothing rerun)

* Llama-3.1-8B has very little headroom: A0 G1 accuracy is 12.2% overall, F0 8.5% and Nout0 6.0% (pilot A0: 2% at L = 100, 4% at L = 75, 14% at L = 50, so L = 50 was chosen as "closest" and flagged marginal; R = 40 was also marginal). The sanity gate was not triggered (the A0 < 5% rule needs every L below 5%). All Llama effects are small in absolute terms (S0 +3.0 pp).
* Qwen3-8B S0 is +9.2 pp [+4.5, +14.0]: the point estimate is below the 10 pp bar, so S0 FAILS for it and the gate marks S1, S1b and S2 uninformative for Qwen3-8B, although their raw numbers are positive (+6.8, +2.5, +10.0 pp).
* Llama S0: the 95% bootstrap CI is [+0.2, +6.0] (lower bound above 0) while the exact McNemar p is 0.065; the bar (≥ 10 pp) is missed either way.
* Sign differences between models: S6 (Nout0 − Nout1) is −11.2 pp [−15.0, −7.5] for Qwen3-8B (wrong source history gives HIGHER accuracy: Nout1 44.5% vs Nout0 33.2%) but +1.0 and +1.5 pp for Llama and Qwen2.5. S3 (F0 − F1) is −1.3, +0.3 and −2.5 pp for Qwen3, Llama and Qwen2.5.
* Qwen2.5-7B S3 passes TOST but its 90% CI [−4.0, −1.0] excludes 0 (F1 > F0 by 2.5 pp, McNemar p = 0.0135).
* S1b (A3 − A1) is +2.5, +2.2 and +2.8 pp in the three models (same sign); it fails for Qwen2.5 (the only model where it is testable), the 90% CI [−1.0, +6.2] not inside ±5 pp.
* Nin copy fingerprint differs a lot between models: Nin1 copy rate 33.2% (Qwen2.5), 15.8% (Qwen3), 2.8% (Llama); share of the Nin0 − Nin1 drop 64%, 42%, 14%. Nin0 − Nin1 is +50.0, +36.5 and +11.0 pp.
* S4 (cache effect Nin0 − Nout0) is +23.2 and +25.5 pp for Qwen2.5 and Qwen3 but +8.5 pp for Llama (below the 10 pp bar).
* Parse-failure rate is 0.0% in every arm of every model, and there are no think tags and no context-overflow events.
