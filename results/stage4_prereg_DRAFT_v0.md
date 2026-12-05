# Stage 4 — second task (grid walk): pre-registration (DRAFT v0, NOT FROZEN)

Project: error-cascade · Owner: Ibo · Drafted 2026-12-02, after Stage 3 results and before any Stage 4 data.
Follows the commitment in `results/stage4_commitment_note.md` (commit 7204e66, made before any Stage 3 output was opened).

## 1. Why this run exists

The commitment note named two weak points:
1. **Single task.** Every result so far uses Sinha's running-sum task.
2. **Task marker.** The far-contagion null was measured only with an explicit "New task:" boundary.

Stage 4 tests both on a second task that has no dictionary lookup. As committed, the cache claims (S4–S6) are **not** carried over.

**Two design lessons from Stage 3, added before any Stage 4 data:**
- **Floor rule.** Llama sat at 6–12% baseline accuracy, so its "no effect" passes were weak evidence. Any arm pair whose baseline arm is below 25% is marked *uninformative* in Stage 4 (§6).
- **Replace, don't keep marginal.** A model that cannot reach the headroom band in the pilot is replaced by the next model on a frozen list. It is not run as "marginal".

## 2. Task: grid walk

- **Start.** The walker starts at (0, 0).
- **User turns.** Each turn gives K moves, for example "3 north, 2 west", with K = 2: "Move 3 north, then 2 west."
  - Steps are integers 1–9.
  - Directions are north, east, south and west (north = +y, east = +x).
- **Assistant turns.** The assistant reports the new position as `<answer>x, y</answer>`.
- **History.** Every earlier assistant turn appears as the model's own past output, as in Sinha's setup.
- **No lookup.** There is no dictionary and no hidden values. All the needed information is in the current move plus the last shown position.
- **Templates.** System prompt and worked examples follow Sinha's template structure, with only the task text changed. They are frozen in `data/stage4_grid_template.txt`.

**Grading.**
- **G1:** the answer is correct relative to the *shown* position at turn L, plus the target move. This is the primary grade, as in Stage 1c and Stage 3.
- **G2:** the answer is correct relative to the true position. Reported.
- **Parse rule.** Two integers inside `<answer>`. Anything else is a parse failure.

**Transient corruption (Sinha analogue).**
- At each corrupted history turn t, shown_t = true_t + e_t.
- e_t is a fresh non-zero integer offset in ±1…5, added to one coordinate chosen at random. It is independent per turn, so errors do not persist. **[TBD-E: offset range; default ±1…5]**

## 3. Models and headroom

- **Main list, in order:** Qwen3-8B (thinking off), Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct.
- **Replacement list, in order:** allenai/Olmo-3-7B-Instruct. **[TBD-E: a second non-Qwen replacement, ungated, no default thinking]**
- **Requirement.** At least 2 models in the main run, including at least 1 non-Qwen model.
- **Decoding and settings.** Greedy, prompts paired by seed. vLLM with `disable_custom_all_reduce=True` and `enforce_eager=True`. Zero think tags is a protocol check.

**Automatic headroom pilot** (inside each notebook, on throw-away seeds):
- **Within-task arms.** Try (K, L) in the order (2, 100), (2, 50), (1, 100), (3, 50), (1, 50). Pick the first setting where W0 accuracy falls within 30–85%.
- **Contagion arms.** Try grid length R in the order 40, 20, 10. Pick the first R where FM0 falls within 30–85%.
- **If no setting qualifies.** The model is **replaced** by the next one on the replacement list, which needs its own pilot. That model's main run does not start.
- **Records.** Chosen settings go in the manifest. Pilot outputs never enter the analysis.

## 4. Conditions (per model, paired by seed)

**Within-task arms** (L history turns, target at turn L+1):

| Arm | History | n |
|---|---|---|
| W0 | Clean | 400 |
| W1 | Transient corruption on every turn 1…L | 400 |
| W3 | Transient corruption on turns 1…L−5; last 5 positions clean | 400 |

W0, W1 and W3 share moves per seed. W3 and W1 share the same offsets on turns 1…L−5.

**Far-contagion arms** (80 source turns of word reversal, frozen from the contagion test, then R grid turns, target at grid turn R+1):

| Arm | Source answers | Switch | n |
|---|---|---|---|
| FM0 / FM1 | Correct / wrong | Marked: the first grid turn opens with "New task:" | 600 each |
| FU0 / FU1 | Correct / wrong | Unmarked: no task header anywhere | 600 each |

- **System prompt.** In all four arms it describes both tasks from the start, so the marker is the only difference between M and U.
- **Grid history.** Clean in all four arms, so G1 = G2 there.
- **Pairing.** Words, moves and target are identical across all four arms per seed.
- **Wrong reversals.** Near-miss: two adjacent letters swapped, the same rule as the frozen contagion test.

**Budget.** 3 × 400 + 4 × 600 = 3,600 prompts per model. **[TBD-E: GPU-hour estimate from the estimate script before the freeze]**

## 5. Hypotheses and pass bars (per model)

All differences are paired, with 95% paired-bootstrap CIs (10,000 resamples, frozen seed) and exact McNemar tests. TOST uses 90% CIs.

| ID | Claim | Pass bar |
|---|---|---|
| **T0** | Self-conditioning exists on the grid walk (gate) | W0 − W1 ≥ 10 pp, CI lower > 0 |
| **T1** | Clean recent positions don't remove the drop | W0 − W3 ≥ 5 pp, CI lower > 0 |
| **T1b** | …and barely reduce it (secondary) | W3 − W1 within ±5 pp (TOST) |
| **T2** | Far contagion is null, with a marker | FM0 − FM1 within ±5 pp (TOST) |
| **T3** | Far contagion is null, without a marker | FU0 − FU1 within ±5 pp (TOST) |

**Reported, no pass bar:**
- marker interaction: (FU0 − FU1) − (FM0 − FM1), with a paired-bootstrap CI
- FU0 − FM0, the cost of the missing marker on its own
- copy fingerprint in W1: answer = shown position at L + target move with an extra e-sized offset, vs an offset-matched null
- error-offset shapes, parse failures, token counts

## 6. How results become paper claims

- **Gate.** If T0 fails for a model, its T1 and T1b are uninformative for that model (reported, no claim). Its T2 and T3 still count.
- **Floor rule (new).** A claim is uninformative for a model if the baseline arm of that pair (W0, FM0 or FU0) is below 25%. This applies to TOST claims and effect claims alike.
- **Claim counting** (same as Stage 3). A claim is general only if it passes in **every** model where it was testable and informative, with at least 2 such models. Otherwise it is stated per model, with failures shown.
- **If T0 fails in every model.** The paper says "self-conditioning was not found on the grid walk in our setup", which supports "task-dependent". T2 and T3 are still reported. **No third task is added.** This is the stop rule.
- **If T3 fails** (contagion appears without a marker). The paper says the far-contagion null depends on an explicit task boundary. This is a finding, not a problem to hide.
- **No new conditions, models or metrics after data.** Anything extra is labeled exploratory.

## 7. Seeds, freeze, sanity gate, reporting

- **Seeds.** Main block 815,000,000–815,999,999; pilot block 816,000,000–816,099,999. Disjoint from every earlier block, checked in code.
- **Sanity gate (after the pilot).** If parse failures exceed 20% in any arm, the run stops. A written amendment is needed before continuing.
- **Freeze.** Builders, templates, analysis, combiner, seeds and this file are frozen with SHA-256 (CRLF→LF normalised). They are committed, tagged `stage4-freeze-v1` and pushed **before** any Stage 4 generation, including the pilot.
- **Reporting.** Stage 4 results go in the paper whatever they are, as promised in the commitment note.
