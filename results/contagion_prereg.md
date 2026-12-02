# Contagion test — pre-registration (FROZEN v1)

**Status: FROZEN**  (frozen 2026-12-02 09:07:33 +0530; the spec below is the draft v1 text: draft v0 plus the amendments listed in the last section)

Project: error-cascade · Owner: Ibo · Drafted 2026-12-02, before any contagion data. Amended 2026-12-02 (v1), still before any data: see "Amendments before any data (v1, 2026-12-02)" at the end.
This one test decides the road: **big story** (self-conditioning is a global state) or **TMLR paper** (the effect is task-local).

---

## 1. Question in plain words

When the model's history is full of its own mistakes on a **different** task, does it get worse at the running sum, compared with the **same** different-task history done correctly?
- **Yes:** self-conditioning acts like a global "sloppy mode". That's the main-track road.
- **No:** the effect is local to the task where the errors happened. That's the TMLR road.

**Why we expect it might be global:** the exploratory results E1–E6 showed the drop depends only on error density, not on which values are wrong or where they sit, and that wrong answers look like ordinary errors.

## 2. Model and decoding

- **Model:** Qwen3-8B, fp16, thinking off (0 think tags required; any output that contains one counts as a protocol failure and is reported).
- **vLLM settings:** `disable_custom_all_reduce=True`, `enforce_eager=True`; `max_model_len` = 8192, and before any generation every prompt is tokenized with the real tokenizer and the run aborts if any prompt plus the 1024 maximum output tokens would exceed it.
- **Decoding: greedy (primary).** Arms are paired: within the F/N arms every arm uses the same seeds, dictionary and running-sum keys, and P0/P1 use the first 400 of those seeds. Arms differ only in what the condition changes (see §3).
- **Fallback (decided now):** if the positive control (H0) fails under greedy, all six arms are rerun once at T = 0.7, top-p = 0.8 with fresh seeds (block 811M) and **n = 800 per arm (all six arms)**. The fallback runs its own headroom pilot (§3) at T = 0.7. The fallback result replaces the greedy one.

## 3. Conditions (paired by seed; n = 800 for F0, F1, N0, N1; n = 400 for P0, P1)

The system prompt (with Sinha's dictionary) is identical in all arms. P arms have 100 prior turns, then the target turn. F/N arms have **80 + R** prior turns (80 source turns, then R running-sum turns), then the target turn; R is chosen by the automatic headroom pilot below (R ∈ {20, 40, 10}; R = 20 if it qualifies) and is the same for all four F/N arms.

| Arm | Turns 1–80 | Turns 81 to 80+R | Target (turn 81+R) |
|---|---|---|---|
| **F0** | Source task S1 (far), all answers correct | Running sum from 0, all shown totals correct | Running-sum step R+1 |
| **F1** | S1, every answer wrong (near-miss) | same as F0 | same |
| **N0** | Source task S2 (near), all correct | same | same |
| **N1** | S2, every answer wrong (near-miss) | same | same |
| **P0** | Running sum, clean (turns 1–100) | — | Running-sum step 101 (turn 101) |
| **P1** | Running sum, Sinha transient noise p = 1.0 on turns 1–100 | — | same |

**Task switch.** At turn 81 the user message opens with "New task:" followed by Sinha's running-sum instruction (minimal edit of their template, frozen in `data/contagion_switch_template.txt`). The edit keeps Sinha's worked-example lines and drops only the dictionary listing (the system prompt has it); two lines are edited (the opening sentence, and "OF ALL TURNS" → "OF ALL TURNS OF THIS TASK"). The line-by-line diff against Sinha's original is printed by the notebook and by `ec.contagion.switch_diff()`. Turns 81 to 80+R restart the running sum from 0, using the sample's key sequence, with correct shown totals in every arm. The F/N keys are the first R+1 of the sample's 101 Sinha keys (which P0/P1 also use).

**Source tasks (all answers appear as the assistant's own past outputs):**
- **S1 (far, primary): word reversal.**
  - User gives one word from the dictionary's word list (length ≥ 4). The answer is the word spelled backwards, in `<answer>…</answer>`.
  - Near-miss error: the correct reversal with two adjacent letters swapped. The swap position is chosen at random among positions where the two letters differ, so the string always changes.
  - No numbers appear, so the model can't copy a number from these turns into the sum.
- **S2 (near, secondary): value lookup.**
  - User gives one word. The answer is its dictionary value, in `<answer>…</answer>`.
  - Near-miss error: the true value + a non-zero offset in ±1…10, clipped to [−99, 99]; a draw that clipping would map back onto the true value is redrawn, so an error is always wrong.
  - Shares the lookup step with the target task, so it tests near transfer.
- F and N share the same 80 source words per seed; the source instruction is carried by the user message of turn 1 (`data/contagion_S1_template.txt`, `data/contagion_S2_template.txt`).

**Grading of the target:** G1 = correct relative to the shown total at the last prior turn (which is correct in F/N arms, so G1 = G2 there). P arms use Stage 1c's G1/G2 rules; H0 uses G1 (G2 is reported as information).

**Automatic headroom pilot (decided now; runs inside the same notebook, in the same process, before the main run):**
- Seeds: a separate block, 812,000,000–812,999,999 (50 seeds). Arms: only F0 and N0 (correct source histories), n = 50 each. Source turns stay 80.
- Running-sum lengths R are tried in the order **20, 40, 10**; the target is running-sum step R+1, so the total prior turns are 80 + R.
- The first R where **both** F0 and N0 G1 accuracy are within **30–85%** (inclusive) is chosen. If no R qualifies, the R whose two accuracies are closest to the band (smallest summed distance to the band; ties go to the earlier R) is chosen and the output is flagged **"headroom marginal"**.
- The chosen R is written to the run manifest and used for all F/N arms of the main run (P0/P1 unchanged). Pilot outputs are saved separately (`headroom_pilot/`) and never enter the main analysis.
- This replaces the earlier post-hoc headroom check and its re-design; there is no other re-design.

## 4. Hypotheses and pass bars

All differences are paired, with 95% CIs from a paired bootstrap over seeds (10,000 resamples, frozen seed) plus an exact McNemar test.

| ID | Hypothesis | Pass bar |
|---|---|---|
| **H0** | Positive control: Sinha's effect exists under this decoding | P0 − P1 ≥ 10 pp, CI lower bound > 0 |
| **H1** | **Far contagion (primary)** | F0 − F1 ≥ 5 pp, CI lower bound > 0 |
| **H2** | Near contagion (secondary) | N0 − N1 ≥ 5 pp, CI lower bound > 0 |
| **E1** | No far contagion (equivalence) | TOST: F0 − F1 within ±5 pp (90% CI) |
| **E2** | No near contagion (equivalence) | TOST: N0 − N1 within ±5 pp (90% CI) |

**Reported either way (no pass bar):**
- **Leak rate in N1:** wrong target answers equal to any corrupted S2 value shown, or to the running total (shown total at the last prior turn) plus a corrupted value. The N0 baseline is the same rule applied to N0's answers against the same seeds' would-be corrupted values. The leak **explains the drop** if (N1 leak − N0 baseline leak) / (N0 − N1) > 50%.
- **Error-offset shape** in F1/N1 vs F0/N0 and vs P1.
- **Source-turn format failures** (zero by construction, since the history is injected; checked).
- Parse-failure rates per arm; accuracy of F0 and N0 against the 30–85% band (information only).

## 5. Decision rules (fixed now)

The analysis prints exactly one of the five decision lines below.

| Result | Decision line |
|---|---|
| H0 fails under greedy | **RUN FALLBACK (t07)** |
| H0 fails after the fallback | **UNINFORMATIVE** |
| H1 passes | **BIG-STORY ROAD: kill check + 2nd-model replication next** |
| H1 not passed and H2 passes | **NEAR TRANSFER ONLY: check leak rate; replicate in 2nd model** (the leak rule of §4 is printed: whether the leak explains the drop, i.e. copying) |
| H1 not passed and H2 not passed | **TMLR ROAD: no contagion shown** (printed together with whether E1 and E2 each established equivalence) |

Rows are applied in this order. There is no extension and no merging of batches.

## 6. Seeds, exclusions, reporting

- **Seeds** (`data/contagion_seeds.json`; the code checks that every block is disjoint from Stage 1, Stage 1c, the Stage 2 pilot (700M–710M) and `data/stage2_seeds.json` if present):
  - greedy main: 810,000,000–810,999,999: 800 paired seeds (F0, F1, N0, N1 use all 800; P0, P1 use the first 400);
  - fallback (T = 0.7): 811,000,000–811,999,999: 800 fresh seeds (all six arms);
  - headroom pilot: 812,000,000–812,999,999: 50 seeds.
- **Parse failures** on the target count as errors and are reported per arm.
- **Analysis code** and this file are frozen with SHA-256, and committed and pushed to the GitHub repo **before** any data is collected.
- **Deviations** are logged with date and reason, before the affected analysis is run.
- **GPU budget:** estimated from Stage 1c throughput (Kaggle T4 × 2; GPU-hours = wall-clock × 2): the greedy run (pilot + main, one notebook run) about 7 GPU-hours (≈ 3.5 h wall-clock; at most about 8 if the pilot needs all three R); the fallback run about 8 GPU-hours (at most about 9). `analysis/contagion_gpu_estimate.py` prints the table.

---

## Amendments before any data (v1, 2026-12-02)

No contagion data existed when these were made. They replace the corresponding v0 text above (v0 had n = 400 per arm, a one-time +400 extension, a post-hoc headroom check, and a different decision table).

1. **Sample size.** F0, F1, N0, N1 use n = 800 paired seeds each; P0, P1 use n = 400. The extension rule (and the `BATCH="extension"` path, its seeds and its merge code) is removed entirely; the analysis refuses any merge. The fallback (`DECODING="t07"`) uses n = 800 for all six arms, with fresh seeds from the 811M block.
2. **Automatic headroom pilot** inside the same notebook, before the main run, with a new seed block 812,000,000–812,999,999 (added to `data/contagion_seeds.json` and to the seed-overlap check): arms F0 and N0 only, n = 50 each; 80 source turns, running-sum length R tried in the order 20, 40, 10 with the target at running-sum step R+1 (80 + R prior turns); the first R with both accuracies within 30–85% is chosen, otherwise the R closest to the band, flagged "headroom marginal"; R goes into the run manifest and is used for all F/N arms (P0/P1 unchanged); pilot outputs are saved separately and never enter the main analysis. This replaces the v0 headroom check (25–90% with a re-design of the target placement). The pilot is also run in the fallback, with that run's decoding.
3. **Decision table** (§5) replaced by the five lines above; the leak rule (explains the drop if (N1 leak − N0 baseline leak) / (N0 − N1) > 50%) is kept and printed with the near-transfer line; the TMLR line also prints whether E1 and E2 each established equivalence. v0's "extension" and "inconclusive" rows and the headroom-failure outcomes are gone.
4. **Switch template** (§3): Sinha's worked-example lines are restored; only the dictionary listing is dropped (the system prompt has it). The line-by-line diff against Sinha's original is printed.
5. **Context safety** (§2): before any generation every prompt is tokenized with the real tokenizer and the run aborts with a clear message if any prompt plus the maximum output tokens exceeds `max_model_len`; per-arm mean and max prompt tokens are printed (paired arms must still match within 1%).

---

## 7. FROZEN-ANALYSIS

SHA-256 of each file (CRLF normalised to LF). `analysis/analyze_contagion.py` runs `frozen_check()` before computing anything and refuses to run if any of these, or this file's text outside the table and the FROZEN-ANALYSIS line, differs.

<!-- FROZEN-TABLE-BEGIN -->
| file | SHA-256 |
|---|---|
| `analysis/analyze_contagion.py` | `6b7de16a20463bdd8a919ebbbc64f5ab13168fb639dd3e16145f965362eb346e` |
| `ec/contagion.py` | `dd889eee747bac7966c8c6ade959522ed1efef1ecf8d2fe9f030e368bfb49581` |
| `data/contagion_switch_template.txt` | `dc29f5429ada0b89a283cf9471153a339e5a9ca1883be8d6301ac8b0978adb4f` |
| `data/contagion_S1_template.txt` | `869ac39f985ffb1b767c9dd1104a1ca26c99f7995b961c01402877441f12095f` |
| `data/contagion_S2_template.txt` | `6635a10d03a56b457676e06d499718ca5437a46762e269d75a04a41fd3dff45b` |
| `data/contagion_seeds.json` | `a86eb48445a8472f978d9956ca2ce793880af527a3ee48a4d7a9e6cf4d1acf34` |
| `notebooks/build_contagion_notebook.py` | `8f8ed4967caa8ee295b12b618ff4e55796d92dd2dfbbff257531931f5195a7a5` |
| `results/contagion_prereg.md (without the FROZEN-ANALYSIS line and the table between the FROZEN-TABLE markers)` | `bb5c1a92cef3a6d715b3d65f4638ce532d668b1ad6b32944ac862c60e993fff3` |
<!-- FROZEN-TABLE-END -->
FROZEN-ANALYSIS: {"frozen_at": "2026-12-02 09:07:33 +0530", "note": "SHA-256 (LF) of the analysis, builder, templates, seeds and notebook builder, and of this prereg without the table and this line. Frozen before any contagion data.", "hashes": {"analysis/analyze_contagion.py": "6b7de16a20463bdd8a919ebbbc64f5ab13168fb639dd3e16145f965362eb346e", "ec/contagion.py": "dd889eee747bac7966c8c6ade959522ed1efef1ecf8d2fe9f030e368bfb49581", "data/contagion_switch_template.txt": "dc29f5429ada0b89a283cf9471153a339e5a9ca1883be8d6301ac8b0978adb4f", "data/contagion_S1_template.txt": "869ac39f985ffb1b767c9dd1104a1ca26c99f7995b961c01402877441f12095f", "data/contagion_S2_template.txt": "6635a10d03a56b457676e06d499718ca5437a46762e269d75a04a41fd3dff45b", "data/contagion_seeds.json": "a86eb48445a8472f978d9956ca2ce793880af527a3ee48a4d7a9e6cf4d1acf34", "notebooks/build_contagion_notebook.py": "8f8ed4967caa8ee295b12b618ff4e55796d92dd2dfbbff257531931f5195a7a5", "results/contagion_prereg.md (without the FROZEN-ANALYSIS line and the table between the FROZEN-TABLE markers)": "bb5c1a92cef3a6d715b3d65f4638ce532d668b1ad6b32944ac862c60e993fff3"}}
