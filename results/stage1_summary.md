# error-cascade Stage 1 pilot: summary

## Pre-run amendments (2026-11-29, before any model was run; no data existed)

These amendments replace the corresponding parts of the original design. The original bar text stays visible below for the record.

**A1. Bar 1 is replaced, to remove a length confound.**
* **The confound:** injected errors replace values and add no tokens. So k = 8 histories are as long as clean histories (condition a), while b_pad8 is longer. Comparing k = 8 only with b_pad8 would mix the error effect with a length difference.
* **Bar 1a (main):** the k = 8 self-error condition raises the next-step new-error probability by **at least 5 percentage points over condition a** (clean, the same length). Its 95% paired-bootstrap CI must exclude zero.
* **Bar 1b (disruption control):** the k = 8 self-error condition is **also above b_pad8**, with a 95% paired-bootstrap CI that excludes zero.
* **A model passes Bar 1 only if both 1a and 1b hold. Bar 1 passes if at least 2 of the 4 non-thinking models pass.** A skipped model or condition does not pass.
* b_pad8, b_pad25 and b_pad50 are kept for fitting mu(length).
* **Length check:**
  * Each model's own tokenizer counts the prompt tokens of the k = 8 and condition-a histories for every sample.
  * **The criterion is that the mean prompt length of c_self_k8 is within 1% of a_clean's**, because Bar 1a compares condition means. It is logged during the run and recomputed in the analysis.
  * The per-sample mean and maximum relative differences are reported next to it.
  * If the criterion fails, that is reported next to Bar 1 as a deviation.
* **Why the criterion compares means (decided 2026-11-29, still before any run):**
  * A first version required every *single sample* to be within 1%.
  * A check with the real tokenizers on all 400 full-length histories, using a stand-in self pool with deltas up to ±200, gave a per-sample maximum of 1.96% for Qwen2.5 and 1.10% for Llama. The per-sample means were 0.35% and 0.03%, and the random condition was similar.
  * The cause: Qwen2.5 writes numbers one digit per token, and a persistent error shifts every later total, so totals that gain or lose a digit or a minus sign change length.
* **Decision (2026-11-29, still before any run): keep the average rule.**
  * The length criterion stays as the mean token length of c_self_k8 vs a_clean within 1%. The per-sample mean and maximum differences are still reported.
* **Added analysis-time check** (the run itself is unchanged; this is not part of the bar): the length-gap-only prediction.
  * For each model, take the mu(length) slope fitted on a_clean and b_pad8/25/50 (new-error probability per 1,000 prompt tokens).
  * Multiply it by the observed mean k=8 vs clean token gap, with the gap paired by sample.
  * The result is the new-error difference the length gap alone would produce. It is reported next to the Bar 1a effect, with a 95% CI from the same paired bootstrap (slope and gap resampled together).

**A2. Correction rate.** For each model and condition, the rate of corrections (the model undoes one or more injected errors) is reported as its own metric, with a 95% CI, next to the new-error rate.

**A3. The thinking model uses the same injection as the main models.**
* Qwen3-1.7B's errors are injected the same persistent way as the main models': k injections = k wrong updates. The original design was already persistent; what changes is the error amounts, which previously were paper-style noise in [−10, 10].
* The amounts now come from the **natural error deltas pooled over the four main models' free runs**. This puts its alpha on the same footing as theirs.
* Conditions: c_pooled_k{1,2,4,8}.
* **Limitation:** in the "keep" variant, each history turn shows a short *templated* reasoning trace, not the model's own reasoning.

**A4. The fourth model slot.**
* A config flag (`SLOT4`) decides the fourth non-thinking model. With `SLOT4 = 'auto'`, Llama-3.2-3B-Instruct is used if `HF_TOKEN` is present and its run starts; otherwise **microsoft/Phi-3.5-mini-instruct** (ungated, revision `2fe19245…8b77`) takes its place.
* That keeps 4 non-thinking models. The model used is logged in `slot4.json` and in the run log.
* Foreign errors for the Qwen models come from the fourth model; the fourth model's come from Qwen2.5-3B.
* Phi-3.5's turn ends with `<|end|>`, which appears only in its `generation_config`. So **every model's stop tokens** are now taken from its generation config plus the tokenizer's EOS token, and passed explicitly to both backends.

**A5. Limitation of the self/foreign/random comparison.** In this task the visible history contains only `<answer>N</answer>`, so self, foreign and random errors differ only in the *size* of the wrong values. **Stage 1 cannot meaningfully test self vs foreign errors.** Their alphas are reported as descriptive only.

**A6. Smoke test, and a paired fallback backend.**
* **The smoke test.** The notebook begins with a SMOKE TEST: Qwen2.5-1.5B, conditions a and c_self_k8, 20 samples each, written to a separate `smoke/` folder that is never analysed.
  * Its self errors come from a 20-rollout mini free run. If that run produces no errors, the smoke test uses noise deltas instead, and says so.
  * It prints the backend used (vLLM or transformers), whether paired seeds work (the same seed gives identical output twice, in the same and in reversed batch order), tokens per second, and an estimated full-run time against Kaggle's 12-hour session and 30 GPU-hour weekly limits.
  * The full run is behind a flag (`RUN_FULL`), so the smoke test can run alone in an interactive session.
* **The fallback backend.** If transformers is used instead of vLLM, it now uses its own decoding loop: batched forward passes, with each sample drawn from softmax(logits/T) using **its own `torch.Generator` seeded from the shared sample seed**. Sampling is therefore paired across conditions and does not depend on batch composition.
  * Tests check that the same seed gives the same output twice, at batch size 1 vs 3 and in reversed order.
  * Greedy decoding through this loop matches transformers `generate()`.

## Pre-run amendments A7-A9 (2026-11-29, written after the smoke test and BEFORE the headroom check or any main run)

**A7. Correction rule (replaces the subset rule in D4/A2; analysis code only).**
* **Why:** the smoke test showed the subset rule matched by chance. Applied to clean outputs with the same sample's k = 8 deltas, it labelled 13 of 20 as "corrections" although nothing was injected.
* **New rule:** a **correction is a full reversion only**. The answer equals the true total, with every injected error undone: parsed = true_prev + value. This applies only to conditions with injected errors.
* **Main metric:** new error = neither a correct update nor a full reversion.
* **Sensitivity check:** the strict count, in which a full reversion also counts as a new error.
* **Placebo chance-match rate:** for each condition with injected errors, apply the same rule to the a_clean output of the same sample, using that condition's deltas. This is the fraction of clean answers that would look like a full reversion by chance. It is reported next to the correction rate.
* The run code is unchanged. Its stored `category` / `new_error` fields use the old rule and are recomputed by `analyze.py` from the stored raw values (parsed answer, own and true previous state, probe value, deltas).

**A8. Headroom check and model selection (decided before the check is run).**
* **Why:** Qwen2.5-1.5B at T 0.7 had a 95% clean new-error rate in the smoke test, so a +5 point effect could not be detected.
* **The check** (a notebook section "HEADROOM CHECK", flag `RUN_HEADROOM`) runs on clean histories only. Candidates: Qwen2.5-1.5B, Qwen2.5-3B, Qwen2.5-7B, Phi-3.5-mini and Qwen2.5-14B-Instruct-AWQ (4-bit, revision `539535859b135b0244c91f3e59816150c8056698`, vLLM, 2 GPUs). Each candidate is run at **greedy and at temperature 0.7**:
  * clean new-error rate at the injection measurement point (the probe after 50 clean turns), on 40 samples (main key sets 0-39), with a 95% bootstrap CI;
  * turn-0 lookup accuracy (empty history), 40 samples;
  * free-run step accuracy over 20 rollouts of 50 turns;
  * measured throughput, used to estimate each model's full-run time.
* **Selection rule:**
  * **Decoding:** per model, greedy if its clean new-error rate is lower than at T 0.7 (point estimates). Otherwise T 0.7, including when the two are tied.
  * **Eligibility:** a model is eligible if its clean new-error rate at the chosen decoding is **≤ 40%** (point estimate).
  * The choice uses clean-only data, never injected conditions.
* **Main models:** every eligible model among Qwen2.5-1.5B, 3B, 7B and Phi-3.5.
  * If fewer than 3 of these are eligible, Qwen2.5-14B-AWQ is added if it is eligible.
  * If there are still fewer than 3 main models, the full run is not started and this is reported.
* **Bar 1 still needs at least 2 models passing,** out of however many main models there are (3 to 4).
* **Decoding in the main run:** each main model uses its chosen decoding for the free run (its pool of natural errors) and all main conditions.
  * The two decoding-check conditions (formerly "g_greedy_*") become **g_alt_a_clean / g_alt_c_self_k4**, run at the *other* decoding.
  * The bootstrap is over samples either way. With greedy, the seeds have no effect.
* **Foreign errors:**
  * The Qwen models take the 4th model's deltas (Phi-3.5) if Phi is a main model. Otherwise they take the first other main model's deltas, in the order q3, q7, q15, q14a.
  * Phi takes the first main Qwen model's deltas, in the order q3, q15, q7, q14a.
* **Records:** the decision is written to `headroom_decision.json` (with checksum) and read by the full run.
* The thinking model (optional, D6/A3) is not part of the headroom rule.

**A9. Session split** (flag `SESSION` in the notebook).
* **Session 1:** Phi-3.5, Qwen2.5-3B and Qwen2.5-1.5B, each only if it is a main model. `RUN_THINKING` is False.
* **Session 2:** Qwen2.5-7B (and Qwen2.5-14B-AWQ if it is a main model). Then the thinking model only if quota remains.
* Session 2 resumes from session 1's output (`RESUME_FROM`).

## Pre-run amendment A10 (2026-11-29, written after the first headroom check and BEFORE the headroom re-run or any main run)

**Why.** The first headroom check (vLLM 0.26.0, T4) gave clean new-error rates of 95.0% / 97.5% for Qwen2.5-1.5B (T 0.7 / greedy) and 95.0% / 92.5% for Qwen2.5-3B. The other candidates did not run (TP=2 crash). An audit found no scoring bug (README log entry 8). The paper's own evaluator scores our outputs identically, and a local transformers reference reproduces the Kaggle greedy numbers exactly. Sub-4B models genuinely fail this task, as Sinha et al. Sec. 3.1 report for their smallest models: "all models except Gemma3-4B and Qwen3-4B achieve near-perfect accuracy on the first step". Under A8, fewer than 3 models might therefore be eligible.

**A10.1 New candidates.** Two candidates are added, both run in **non-thinking** mode:

| tag | model | revision | GPUs |
|---|---|---|---|
| qw3_8b | Qwen/Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` | 2 (fp16) |
| qw3_14a | Qwen/Qwen3-14B-AWQ, official, 4-bit AWQ GEMM | `31c69efc29464b6bb0aee1398b5a7b50a99340c3` | 2 |

* **Non-thinking mode.** The prompt is rendered with `enable_thinking=False`. Qwen3's official template then ends the prompt with an empty `<think>\n\n</think>\n\n` block. This empty block is the template's off switch, not thinking content.
* **Render gate.** A prompt passes only if that empty block is the only think tag, and it sits at the very end of the prompt. Rendering with thinking on fails the gate.
* **Output check.** Outputs containing `<think>` or `</think>` are counted for every decoding and printed with a warning in the headroom table.
* **TP=2.** Both models run with tensor parallelism 2, with vLLM's custom all-reduce disabled and an eager fallback.

**A10.2 Selection rule** (replaces the A8 reserve clause; everything else in A8 is unchanged).
* **Candidates checked:** all seven, in this pre-registered order: Qwen2.5-1.5B, Qwen2.5-3B, Qwen2.5-7B, the 4th model (Llama-3.2-3B or Phi-3.5), Qwen2.5-14B-AWQ, Qwen3-8B, Qwen3-14B-AWQ.
* **Decoding:** per model, greedy if its clean new-error rate is strictly lower than at T 0.7, otherwise T 0.7.
* **Eligibility:** clean new-error rate ≤ 40% at the chosen decoding.
* **Main models:** all eligible candidates, capped at 4. If more than 4 are eligible, the 4 are chosen by these criteria, in order:
  * (a) the largest size spread, defined as log(largest / smallest parameter count) in the set;
  * (b) then the lowest total of the estimated full-run hours (a missing estimate counts as infinite);
  * (c) then the pre-registered candidate order.
* **Minimum:** fewer than 3 main models means the full run refuses to start, and we stop to discuss.
* **Bar 1:** unchanged. It must pass in at least 2 main models.
* **Foreign errors:** same rule as A8, extended to the new candidates. Qwen models take the 4th model's deltas if it is a main model; otherwise they take the first other main model in the order q3, q7, q15, q14a, qw3_8b, qw3_14a. The 4th model takes the first main model in the order q3, q15, q7, q14a, qw3_8b, qw3_14a.
* **Sessions:** session 1 runs the main models that use 1 GPU; session 2 runs those that use 2 GPUs, and is resumed if it needs more than 12 h.

**A10.3 Backend parity check.** Run for Qwen2.5-1.5B and Qwen2.5-3B, on the headroom check's 40 turn-0 prompts and 40 clean-probe prompts.
* **Method:** greedy decoding with vLLM and with the transformers backend on Kaggle, on the same token ids.
* **Reported:** raw-output agreement, parsed-answer agreement and accuracy for each backend.
* **Flag:** more than 10% differing **turn-0** outputs is flagged loudly in the headroom table and in `headroom_decision.json`.
  * Clean-probe agreement is reported but not flagged. On roughly 2,000-token prompts, harmless rounding differences change outputs: locally, bf16 against fp16 in the same backend changed 20% of q15 clean outputs at equal accuracy.
  * The flag does not change eligibility.
* **Saved files:** the exact prompts (text and token ids) go to `parity/prompts_<model>.jsonl` for offline comparison (`tools/parity_offline.py`). The headroom check now also saves the raw clean-probe and turn-0 outputs.

## Pre-run amendment A11 (2026-11-29, written after the A10 headroom re-run and BEFORE any full-run data)

**Why.** The A10 decision selected q7 (Qwen2.5-7B, greedy), q14a (Qwen2.5-14B-AWQ, T 0.7) and qw3_14a (Qwen3-14B-AWQ, T 0.7), all on 2 GPUs. Together they need about 12 estimated GPU hours, which does not fit one 12-hour Kaggle session. In the headroom check, the first engine start without eager mode ran out of CUDA memory for every 2-GPU model, and q7 did so after its engine had already started.

**A11.1 Engine settings.**
* Every tensor-parallel (2-GPU) model starts directly with `disable_custom_all_reduce=True` and `enforce_eager=True`, the setting that worked for all four 2-GPU models in the headroom check. There is no other attempt and no transformers fallback in the full run. The full run refuses to start without vLLM.
* The engine signature (backend, vLLM version, engine settings, tensor parallelism, dtype, GPU type) is:
  * written to `engine_<model>.json` on a model's first full-run phase;
  * checked on every later phase, including resumed sessions. A mismatch stops that model;
  * stored in every free-run and injection record.
* If a phase fails, the notebook logs it, writes `failed_<model>_<phase>.json` and runs no further phases of that model in the session.
* Resuming later is allowed only with an identical engine signature. The analysis refuses any model whose records carry more than one engine signature.

**A11.2 `MODELS_ONLY`.** This new notebook flag holds a list of models, which must be a subset of the main models in `headroom_decision.json`; the run refuses otherwise. The full run then executes only those models.

**A11.3 Team split.** The full run is split across three Kaggle accounts with no dependency between them: member A runs q7, member B runs q14a, member C runs qw3_14a.
* **Foreign errors:** the foreign-error deltas no longer come from full-run free runs. They come from the headroom free runs (20 rollouts) in the A10 output, fixed in `data/foreign_pools_a11.json`:
  * q7 takes q14a's pool at T 0.7 (333 deltas);
  * q14a and qw3_14a take q7's greedy pool (375 deltas).
  * The file records the headroom zip's SHA-256 (`e61f5eb6…`), the `headroom_decision.json` SHA-256 (`2c425b8b…`), and each source pool file's SHA-256. The run checks these against the attached headroom output and refuses on a mismatch.
* **Foreign-error results are descriptive only and are not part of any bar.** Bars 1 and 2 use a_clean, b_pad8 and the self-error conditions only.
* **Self errors:** unchanged from the design. Each model's own full-run free run (100+ rollouts at its chosen decoding) supplies its self-error pool.
* **Thinking model:** the optional thinking model (D6/A3) is not run in the team split.

**A11.4 Records per output folder.** Each output folder holds a `run_manifest.json` (with checksum) recording:
* the notebook build ID;
* `MODELS_ONLY` and the models actually run;
* the engine signature per model, the vLLM version and the GPU type;
* the SHA-256 of the `headroom_decision.json` used;
* each model's completion status, and any failures.

**A11.5 Merge, then analysis.**
* `tools/merge_team.py` takes the member output folders and refuses to merge on any of the following:
  * a checksum mismatch;
  * different notebook build IDs or `headroom_decision.json` checksums;
  * a model run in more than one folder, a missing main model, or a folder holding files of a model it did not run;
  * engine settings that differ from A11.1, more than one engine signature within a model, or different vLLM versions or GPU types across folders;
  * incomplete conditions (every condition must have samples 0-399 exactly once);
  * a foreign pool that differs from the fixed file.
* It writes one merged folder with a checksummed `merge_manifest.json`, then runs the full pre-registered analysis.
* `analyze.py` now runs only on a merged folder whose manifest marks it complete and whose files still match the manifest. The notebook no longer runs the analysis.

## Original pre-registered pass bar (written 2026-11-28, before any model was run; Bar 1 superseded by A1)

> - Bar 1: in at least 2 of the 4 non-thinking models, the k=8 self-error condition raises next-step new-error probability by at least 5 percentage points more than the length-matched padding control (condition b), with the 95% CI excluding zero.
> - Bar 2: alpha estimated from k=1,2,4 predicts the k=8 effect within its CI under the linear model, OR a saturating model clearly fits better (report which; both are useful).
>
> If Bar 1 fails, stop and report. Do not start Stage 2.

How the bars are scored (Bar 1 as amended by A1; the design is in README D1-D9 and A1-A6):

**Bar 1**
* Per model (q15, q3, q7 and the fourth model):
  * **1a:** d_a = P(new error | c_self_k8) − P(new error | a_clean) ≥ 5.0 percentage points, and the lower end of its 95% CI > 0.
  * **1b:** d_b = P(new error | c_self_k8) − P(new error | b_pad8), with the lower end of its 95% CI > 0.
* A model passes if 1a AND 1b hold. P is over the 400 probes per condition at temperature 0.7, and the CIs are paired bootstrap over samples (10,000 resamples).
* Bar 1 passes if at least 2 of the 4 models pass.

*Original Bar 1 scoring (2026-11-28, superseded by A1):* "For each of q15, q3, q7 and l3, compute d8 = P(new error | c_self_k8) − P(new error | b_pad8) ... A model passes if d8 ≥ 5.0 percentage points AND the lower end of its 95% paired-bootstrap CI is > 0. Bar 1 passes if at least 2 of the 4 models pass."

**Bar 2** is unchanged and scored for each model that passes Bar 1.
* alpha_124 is the least-squares slope of new_error on k over a_clean (k = 0) and c_self k = 1, 2, 4.
* **Linear branch:** 8·alpha_124 lies inside the 95% CI of P(c_self_k8) − P(a_clean).
* **Saturating branch:** AIC_linear − AIC_saturating ≥ 4, both fitted by binomial maximum likelihood on k = 0, 1, 2, 4, 8.
* A model meets Bar 2 if either branch holds, and we report which. Bar 2 passes if every Bar-1-passing model meets it.

**Stopping rule:** if Bar 1 fails, the project stops and Stage 2 is not started. Bar 2 is then reported for information only.

---

*(Results are added below after the Kaggle run. Nothing below this line was written before the run.)*

## Results (full run, 2026-11-29; merged and analysed 2026-12-01)

**Verdict: Bar 1 FAILS.** No main model passed either 1a or 1b, and Bar 1 needed 2 of 3. Under the pre-registered stopping rule the project stops here and Stage 2 is not started. Bar 2 is reported for information only.

### Data
* **Models and accounts:**
  * q7 (Qwen2.5-7B, greedy): member A;
  * q14a (Qwen2.5-14B-AWQ, T 0.7): member B;
  * qw3_14a (Qwen3-14B-AWQ, non-thinking, T 0.7): member C.
* **Source zips (SHA-256):**
  * `q7 kaggle output.zip`: `d68c84e3…8552`;
  * `qa41 kaggle output.zip` (its run manifest shows q14a): `315e3ecb…80f1`;
  * `qw3_14a kaggle output.zip`: `f6a3f3cc…69ed2`.
  * Unzipped into `runs/team_q7`, `runs/team_q14a` and `runs/team_qw3_14a`.
* **Run manifests:** all three show status complete with no failures; notebook build `1c70c3b2…` (the repo build); vLLM 0.26.0; custom all-reduce off plus eager mode, 2 GPUs, fp16 on 2× Tesla T4; decision `2c425b8b…`.
* **Merge:** `tools/merge_team.py` passed every A11.5 check. The result is 72 data files and 3 × 20 conditions × 400 probes, in `runs/full_merged`. The analysis was then run on the merged folder (`analyze.py runs/full_merged`).
* **Data quality:**
  * All 24,000 probes finished normally except 1 (stopped at the token limit). 4 did not parse (3 in q14a, 1 in qw3_14a). No output contained `<think>`.
  * q14a produced 10 odd continuations, such as stray Chinese tokens or junk after the closing tag. These are probably 4-bit/fp16 artefacts; 7 of the 10 still parsed correctly.
  * **Reproducibility:** on clean probes 0-39, which use the same prompts, seeds and decoding as the A10 headroom check, the full run reproduced the headroom outputs byte for byte in 39/40 cases (q7), 40/40 (q14a) and 40/40 (qw3_14a). This held across different accounts, days and batch sizes.
  * **Headroom vs full-run clean error:** the full-run clean rates are higher than the headroom estimates: q7 38.5% vs 27.5%, q14a 38.2% vs 22.5%, qw3_14a 24.5% vs 20.0%. Since the outputs are identical on the shared samples, this is sampling: samples 0-39 are easier than average. All three are still below the 40% eligibility line, q7 and q14a only just.
  * **Free runs (self-error pools):** q7: 100 rollouts, 2,176 natural deltas (median |d| 38); q14a: 1,692 (median 20); qw3_14a: 1,028 (median 43).
    * Two qw3_14a rollouts locked into writing an equation inside the tags (49 invalid steps each). This affects the free run only, not the probes.

### Bar 1 (A1): percentage points, 95% paired-bootstrap CI

| model | 1a: c_self_k8 − a_clean (need ≥ +5, CI > 0) | 1b: c_self_k8 − b_pad8 (need CI > 0) | passes |
|---|---|---|---|
| q7 | +1.8 [−3.7, +7.3] | −3.2 [−8.7, +2.3] | no |
| q14a | +0.3 [−5.5, +6.0] | −0.8 [−6.8, +5.2] | no |
| qw3_14a | +2.8 [−2.5, +8.0] | +5.3 [−0.3, +10.7] | no |

* **Strict count (A7 sensitivity):** full reversions are 0.0% in both c_self_k8 and a_clean for all three models, so the strict Bar 1a is identical and the conclusion is unchanged.
* **Length check:** the k=8 and clean prompt lengths are within 1% for every model (mean difference 0.10-0.20%).

### Bar 2 (information only, since no model passed Bar 1)
* **alpha_124** (pp per error, from k = 0, 1, 2, 4): q7 −0.49, q14a +0.57, qw3_14a +0.19.
* **Linear model:** 8 × alpha_124 lies inside the observed k=8 CI for q14a and qw3_14a, but not for q7 (it predicts −3.9 against an observed +1.8 [−3.7, +7.3]).
* **Saturating model:** it is never clearly better (AIC_lin − AIC_sat ≈ −2 for all three). The fit runs to its upper bound (κ = 100) and collapses to a straight line, so the comparison is not informative: there is no curve to fit.

### alpha and W_c (A1/D9): pp per injected error, binomial fit over k = 0-8

| model | alpha self | alpha foreign | alpha random | W_c = 1/alpha_self (turns) |
|---|---|---|---|---|
| q7 | +0.3 [−0.3, +0.9] | +0.3 [−0.4, +0.9] | +1.0 [+0.3, +1.7] | 327 [106, ∞] |
| q14a | +0.2 [−0.5, +0.9] | +0.4 [−0.3, +1.1] | +2.0 [+1.3, +2.7] | 457 [111, ∞] |
| qw3_14a | +0.4 [−0.2, +1.1] | +0.3 [−0.4, +0.9] | +0.9 [+0.2, +1.6] | 232 [95, ∞] |

The self-error alpha is indistinguishable from zero in every model. The data rule out more than about +1 pp per visible error, which means W_c is at least about 100 turns.

### Length (mu), recency, decoding
* **mu(length) slope** from a_clean and b_pad8/25/50, in pp per 1,000 extra tokens:
  * q7 +10.7 [+6.2, +15.2], with pad50 − clean = +12.7 pp;
  * q14a +1.9 [−2.6, +6.5];
  * qw3_14a +1.7 [−1.9, +5.3].
  * Plain length hurts q7 clearly. That is why 1b is negative for q7: padding raised its error more than 8 injected errors did.
* **Recency** (4 errors in the last 5 turns minus 4 in the first 10): q7 +1.5 [−4.2, +7.0], q14a +1.3 [−4.0, +6.8], qw3_14a +4.3 [−1.0, +9.3]. No reliable recency effect.
* **Decoding check** (c_self_k4 − a_clean at the other decoding):
  * q7 at T 0.7: +0.5 [−5.0, +6.0] (main decoding −2.5);
  * q14a greedy: +0.5 [−4.7, +5.8] (main +1.3);
  * qw3_14a greedy: +0.0 [−5.3, +5.0] (main +0.3).
  * The null holds at both decodings.

### Self vs foreign vs random (descriptive only, A5 / A11.3)
* Random errors (median |delta| ≈ 565, against 20-43 for self or foreign) are the only kind with an alpha whose CI excludes zero, in all three models.
* q14a: random minus self = +1.8 pp per error [+0.9, +2.6].
* At k = 8, random errors raised the new-error rate by +8.0 (q7), +14.8 (q14a) and +6.3 (qw3_14a) points over clean.
* Self and foreign errors, which are plausible near-miss values, do not.
* Reading, not a test: the models seem to react to implausibly large jumps in their history, not to having erred as such.

### Corrections (A7)
* Full reversions, where the model answers the true total and undoes every injected error, are essentially absent: 0-2.0%, and at most 0.8% in self conditions.
* The placebo chance-match rate is similar, at 0-1.2%, so even these few are consistent with chance.
* The strict count therefore changes no result.

### Plots
* `stage1_plots/p_vs_k.png`: new-error rate against the number of injected errors, by error type, with b_pad8 marked.
* `stage1_plots/mu_vs_length.png`: new-error rate against prompt length for the padding conditions.
* `stage1_plots/recency.png`: the recency contrasts.

The full tables are in `stage1_analysis_tables.md`, and the machine-readable output in `stage1_analysis.json`. Both are copies of `runs/full_merged/results/`.

### What this means
In 7-14B open models on the Sinha et al. running-sum task, plausible earlier errors visible in the history do not measurably raise the chance of a new error at the next step. The data rule out effects larger than about 1 pp per error, and the pre-registered bar needed about 0.6 pp per error. Where errors rise, it is with plain context length (q7) or with implausibly large wrong values, not with how many errors are visible.
