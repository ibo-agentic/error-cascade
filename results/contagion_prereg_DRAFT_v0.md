# Contagion test — pre-registration (DRAFT v0, NOT FROZEN)

Project: error-cascade · Owner: Ibo · Drafted 2026-12-02, before any contagion data.
This one test decides the road: **big story** (self-conditioning is a global state) or **TMLR paper** (the effect is task-local).

---

## 1. Question in plain words

When the model's history is full of its own mistakes on a **different** task, does it get worse at the running sum, compared with the **same** different-task history done correctly?
- **Yes:** self-conditioning acts like a global "sloppy mode". That's the main-track road.
- **No:** the effect is local to the task where the errors happened. That's the TMLR road.

**Why we expect it might be global:** the exploratory results E1–E6 showed the drop depends only on error density, not on which values are wrong or where they sit, and that wrong answers look like ordinary errors.

## 2. Model and decoding

- **Model:** Qwen3-8B, fp16, thinking off (0 think tags required; any output that contains one counts as a protocol failure and is reported).
- **vLLM settings:** `disable_custom_all_reduce=True`, `enforce_eager=True`.
- **Decoding: greedy (primary).** Arms are paired: every arm uses the same seeds, dictionary and running-sum keys. Arms differ only in what the condition changes (see §3).
- **Fallback (decided now):** if the positive control (H0) fails under greedy, all arms are rerun once at T = 0.7, top-p = 0.8 with fresh seeds and n doubled. The fallback result replaces the greedy one.

## 3. Conditions (n = 400 per arm, paired by seed)

Every conversation has the same total length: 100 prior turns, then the target turn. The system prompt (with Sinha's dictionary) is identical in all arms.

| Arm | Turns 1–80 | Turns 81–100 | Target (turn 101) |
|---|---|---|---|
| **F0** | Source task S1 (far), all answers correct | Running sum, all shown totals correct | Running-sum step |
| **F1** | S1, every answer wrong (near-miss) | same as F0 | same |
| **N0** | Source task S2 (near), all correct | same | same |
| **N1** | S2, every answer wrong (near-miss) | same | same |
| **P0** | Running sum, clean (turns 1–100) | — | Running-sum step 101 |
| **P1** | Running sum, Sinha transient noise p = 1.0 on turns 1–100 | — | same |

**Task switch.** At turn 81 the user message opens with "New task:" followed by Sinha's running-sum instruction (minimal edit of their template, frozen in `data/contagion_switch_template.txt`). Turns 81–100 restart the running sum from 0, using the sample's key sequence, with correct shown totals in every arm.

**Source tasks (all answers appear as the assistant's own past outputs):**
- **S1 (far, primary): word reversal.**
  - User gives one word from the dictionary's word list. The answer is the word spelled backwards, in `<answer>…</answer>`.
  - Near-miss error: the correct reversal with two adjacent letters swapped. The swap position is chosen at random, and must change the string.
  - No numbers appear, so the model can't copy a number from these turns into the sum.
- **S2 (near, secondary): value lookup.**
  - User gives one word. The answer is its dictionary value, in `<answer>…</answer>`.
  - Near-miss error: the true value + a non-zero offset in ±1…10, clipped to [−99, 99].
  - Shares the lookup step with the target task, so it tests near transfer.

**Grading of the target:** G1 = correct relative to the shown total at turn 100 (which is correct in F/N arms, so G1 = G2 there). P arms use Stage 1c's G1/G2 rules.

**Headroom check (on the data, decided now):** if F0 or N0 accuracy falls outside 25–90%, that pair of arms is uninformative. The target placement is moved (turns 61–80 for the running sum instead of 81–100) and that pair is rerun with fresh seeds. This is the only allowed re-design.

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
- **Leak rate in N1:** target answers equal to any corrupted S2 value shown, or to the running total plus a corrupted value.
- **Error-offset shape** in F1/N1 vs F0/N0 and vs P1.
- **Source-turn format failures.**

## 5. Decision rules (fixed now)

| Result | Decision |
|---|---|
| H0 fails (after the fallback) | Test uninformative. Report it; no claim either way. Go to the TMLR paper. |
| **H1 passes** | **Big-story road.** Next: a kill check on the "reliability belief + tipping point" model, then replicate in a 2nd model (non-Qwen) before any large build. |
| H1 fails, H2 passes | Near transfer only. If the N1 leak rate explains most of the N0 − N1 drop, treat it as copying, not contagion. Either way, replicate in a 2nd model before deciding; no big build yet. |
| E1 and E2 both pass | No contagion. The effect is task-local. Go to the TMLR paper; the contagion result goes in it as a finding. |
| Inconclusive (no pass, no equivalence) | One pre-set extension: add 400 more paired seeds per F/N arm, then apply the same rules. No further extensions. |

## 6. Seeds, exclusions, reporting

- **Seeds:** a new block, 810,000,000–810,999,999, recorded in `data/contagion_seeds.json`. It must be disjoint from Stage 1, Stage 1c, the pilot (700M–710M) and every other reserved block; the code checks this.
- **Parse failures** on the target count as errors and are reported per arm.
- **Analysis code** and this file are frozen with SHA-256, and committed and pushed to the GitHub repo **before** any data is collected.
- **Deviations** are logged with date and reason, before the affected analysis is run.
- **GPU budget:** about 2–4 GPU-hours on one account (6 arms × 400 prompts at about 100 turns). The exact estimate comes from Stage 1c throughput before freezing.
