# Stage 1c "sinha-replication": pre-registration

**Written 2026-12-01, before any Stage 1c run code existed and before any Stage 1c data.** Nothing in this file changes after the run, except the "Frozen analysis" line (added once the analysis code was written, before any run) and the results section at the end, which is clearly marked.

## Question

Sinha et al., "The Illusion of Diminishing Returns" (arXiv 2509.09677, ICLR 2026), report self-conditioning. Accuracy at turn 100 falls as more of the history is corrupted. Their grading counts a step as correct only if it equals the **previous total as shown in the history** plus the current key's value, even when that shown total was corrupted. So a model that ignores the corruption and gives the true total is scored as wrong.

**Is part of their self-conditioning curve made of repairs that are scored as errors?**

Our Stage 1, with persistent near-miss errors and update-based scoring, found alpha ≈ 0 in Qwen2.5-7B, Qwen2.5-14B-AWQ and Qwen3-14B-AWQ.

## Step 1: audit (no GPU)

### 1a. Qwen3-14B-AWQ really ran with thinking off in Stage 1
* **Prompt.** The render gate passed with `qwen3_nonthinking_stub_only = true`. That means the rendered prompt ends with the template's empty `<think>\n\n</think>\n\n` block, which is how Qwen3 switches thinking off, and contains no other think tag.
  * In the A10 headroom check: `runs/headroom_a10/.../headroom/meta_qw3_14a.json` (also for the turn-0 prompt).
  * In the full run: `runs/full_merged/meta_qw3_14a.json`, gate `render`.
* **Outputs.** 0 of 13,000 full-run outputs (8,000 probes and 5,000 free-run steps) contain `<think>` or `</think>`. In the headroom check, 0 of 2,160 do.
* **Output length.** Outputs are a median of 10 tokens, at most 19. That leaves no room for hidden reasoning.

### 1b. Their code (github.com/long-horizon-execution/measuring-execution, commit `d95e00975cae702ba99f15ad3bbdf83cb0c2f848`)
* **Files read, with SHA-256:**
  * `src/experiments/dict_sum/dict_sum_util.py`: `71fc67674eed57fc070b7f9f37b02df5c29b0b5f4486bc78a4b35f9866035c2e`;
  * `llm_clients.py`: `f230312e871cb86329934fc16faea25fef28f88cfecd923f16c8d0875baa892b`.
* **License.** The repository has no license file. We therefore do **not** copy their code into ours. At run time, both the notebook and the local analysis fetch the repo at this commit, check these hashes, and import their functions from it.

In plain language:

* **`add_noise_to_ground_truth(noise_level=10, err_probability=p)`** (`dict_sum_util.py`, line 409).
  * It loops over every step and then every sample. For each (step, sample) it draws `random.random()`. If that is below p, it adds `random.randint(-10, 10)` to that step's ground-truth running total.
  * The noise is **transient**. It changes only that one total; the next step's total is the true running sum again (unless that one is noised too). An injected error therefore shows up in the history as two arithmetic breaks: one into the wrong total and one out of it.
  * The noise can be **0**, with probability 1/21. Such a draw counts as an "error" in their probability but changes nothing.
  * They call it only when p > 0, once, before generation. It changes **every** step's total, including the graded step itself (that does not affect step accuracy).
  * Python's `random` is never seeded in their pipeline, so their noise is not reproducible.
* **`fill_history=True`** (`llm_clients.py`, `_process_step_wise_vllm_chat`). The model's own answers are never kept in the history. After each turn, the assistant message is replaced by the ground-truth total, as modified by the noise, in the form `<answer>{total}</answer>`.
* **`target_step=t`.** The model is only called at step index t. For every other step the history gets `<answer>{noisy ground truth}</answer>` directly, with no model call. With `target_step=99`, the model sees 99 filled turns (steps 0-98) and answers turn 100 (step index 99). That single answer is graded.
* **Step accuracy** (`NewDictSumEvaluator._calculate_step_accuracy` with `filled_history=True`).
  * Expected answer = value of the current key + `entries["output"][step-1]`, which is the previous total **as shown in the history, including noise**.
  * A non-integer answer is replaced by −99999, which is always wrong.
  * The answer at step 99 is therefore correct only if it equals shown_total(98) + value(99).
* **Sampling** (their vLLM path).
  * Explicit `SamplingParams(temperature, top_p, min_tokens=2, max_tokens=10000 for non-thinking, stop=[])`.
  * Because the parameters are passed explicitly, the model's own defaults (e.g. Qwen's top-k 20) are not applied.
  * The chat template is applied with `enable_thinking`.
* **Prompt.** The same START_TEMPLATE (non-CoT, K = 1) as our Stage 1, used as the system message; user message = the key; assistant messages = `<answer>N</answer>`.

## Step 2: replication with two gradings

### Design (fixed now)
* **Model:** Qwen/Qwen3-8B @ `b968826d9c46dd6066d109eabc6255188de91218`.
  * fp16, vLLM, tensor parallelism 2, `disable_custom_all_reduce=True`, `enforce_eager=True` (the Stage 1 A11 setting), on Kaggle T4 × 2.
  * Thinking off (`enable_thinking=False`). It is verified exactly as in Stage 1: a render gate (only the empty stub at the end) and a count of `<think>` in the outputs.
* **Task:** their dictionary (`data/dictionary.json`, 100 keys, values −99..97), K = 1, horizon 100 turns.
  * Keys are drawn uniformly with replacement (`random.choices`, seed 20261201).
  * **The same 400 key sequences are used at every p**, so comparisons across p are paired by sample.
* **Injection:** their own `add_noise_to_ground_truth` (imported from their file), with noise_level 10.
  * One evaluator holds all 400 samples per p, as in their pipeline.
  * Python's `random` is seeded with `"stage1c-noise-p{p}"` before the call. This is our only change, made so the run is reproducible.
  * Every draw is logged, including zero draws, by replaying the same seeded random stream in the same order. A test checks that the replay gives exactly the totals their function produces.
* **p ∈ {0, 0.1, 0.25, 0.5, 0.75, 1.0}.** fill_history = True, target_step = 99.
* **Sampling:** temperature 0.7, top-p 0.8, no top-k, min_tokens 2.
  * Per-request seed = f(sample), the same at every p.
  * max_tokens 1024, not their 10,000. Their 10,000 cannot fit in the 8,192-token context with prompts of about 3,000 tokens (measured with the real tokenizer: mean 2,957, max 3,033), and answers are about 10 tokens. Truncations are counted and reported.
  * Stop tokens = the model's EOS list.
* **400 samples per p**, 2,400 model calls in all.
* **Recorded per sample:**
  * key sequence index;
  * the shown and true previous totals (step 98);
  * the noise at step 98 (0 if none or a zero draw);
  * the list of all noise draws (step, value);
  * value(99);
  * raw output, parsed answer, finish reason and token counts.

### Grading (both use their parser: first `<answer>…</answer>`, integer; anything else is wrong)
* **G1 (theirs):** correct if parsed = shown_prev + v. It is computed by running their `NewDictSumEvaluator.evaluate_step(step=99, filled_history=True)` on our outputs, cross-checked against the formula.
* **G2 (true total):** correct if parsed = true_prev + v.
* **Every G1 error is classified as exactly one of:**
  * **repair:** parsed = true_prev + v. This is only possible when the noise at step 98 is not zero.
  * **copy/anchor:** not a repair, and parsed equals a corrupted value shown in the history, or such a value plus v. That is parsed ∈ {W_j, W_j + v}, where W_j is a shown total with nonzero noise at any step j ≤ 98. This includes copying the corrupted previous total without adding.
  * **other:** everything else, including format failures.
* **Descriptive only:** for G1 errors where the step-98 noise d ≠ 0, the share whose deviation from the true target has the same sign as d ("moved toward the injected value").

### Zero-noise draws
* A draw of 0 is not an error. Per p we report:
  * the number of draws (random() < p);
  * the number of zero draws;
  * the effective injected error rate, i.e. nonzero noises / (99 shown turns × 400 samples).
* Samples whose step-98 noise is 0 cannot contain a repair, and G1 = G2 for them. No sample is excluded from R1 or R2.

### Pre-registered decisions
* **Statistics:** accuracies are over all 400 samples per p. CIs are 95% paired-bootstrap intervals over the 400 key sequences (10,000 resamples, seed 20261201).
* **R1 (replication).** drop_G1 = acc_G1(p=0) − acc_G1(p=1.0).
  * R1 passes if drop_G1 ≥ 10 percentage points **and** the 95% CI of drop_G1 excludes 0 (lower end > 0).
  * **If R1 fails: stop and report "could not reproduce".** R2 is then reported for information only.
* **R2 (grading artefact).** drop_G2 = acc_G2(p=0) − acc_G2(p=1.0).
  * R2 passes if the G1 drop is at least 50% larger than the G2 drop. Operationally: the 95% CI of drop_G1 − 1.5 × drop_G2 lies entirely above 0. This form stays defined when drop_G2 is 0 or negative.
  * Reported alongside: the share of the G1 drop that the G2 grading removes, (drop_G1 − drop_G2) / drop_G1, with CI.
* **Always reported, per p:**
  * acc_G1 and acc_G2 with CIs;
  * the repair / copy-anchor / other breakdown of G1 errors (counts and % of samples);
  * zero-draw counts and the effective error rate;
  * the "moved toward" share;
  * format failures, truncations, and outputs containing `<think>`.
* **No other test is run for a decision.** Any additional analysis is labelled exploratory.

## Files
* `ec/sinha.py`: run and grading code.
* `analyze_stage1c.py`: the analysis.
* `kaggle/build_sinha_notebook.py` → `kaggle/sinha_replication_stage1c.ipynb`: the notebook.
* `tests/test_stage1c.py`: tests.
* The run writes `stage1c_p{p}.jsonl` (+ SHA-256 sidecars), `run_manifest_stage1c.json` and `meta_stage1c.json`. The analysis runs locally on the downloaded output folder.

## Frozen analysis
SUPERSEDED-FROZEN-ANALYSIS (superseded on 2026-12-01 16:48 +0530 by the FROZEN-ANALYSIS line below, before any Stage 1c data): {"frozen_at": "2026-12-01 11:08:09 +0530", "note": "SHA-256 of the analysis files (LF line endings) and of this prereg without this line; analyze_stage1c.py warns if any changes. Frozen before any Stage 1c run.", "hashes": {"ec/sinha.py": "8d8d7f48aad9f37d94a1de7da42624f32f9be00885eb09c0a3d4c6b3e706bff2", "analyze_stage1c.py": "137d642538aa84bfb6e2b31e1238088beb59d8b4d8c96c7eae630d06d62ceb00", "results/stage1c_prereg.md (without the FROZEN-ANALYSIS line)": "d240378eb976e3592c54d26648a27b239feec7c33a554a9de7d25319b50e69b3"}}

**Pre-data amendment (2026-12-01 16:48 +0530): their code is verified independently of line endings.**
* **What happened.** Build `a6011aa5` stopped on Kaggle before any generation: `STOP: src/experiments/dict_sum/dict_sum_util.py in /tmp/ec/paper_code does not have the pinned SHA-256`. No Stage 1c data exists.
* **Cause, verified locally.**
  * The pins in section 1b (`71fc6767…`, `f230312e…`) are raw-byte SHA-256 values from a Windows clone with `core.autocrlf = true`, which checks files out with CRLF.
  * Kaggle's Linux clone has LF line endings, so the same commit hashes differently (`dict_sum_util.py` LF: `45e66a97…`).
  * The git blob IDs are the same in both checkouts: `dict_sum_util.py` `73f4cb69ed04e93eb5ce57300be3b78edeb6b7a0`, `llm_clients.py` `bca261097d5b7df6c0b7967ba27e2426ba16369b`.
* **Change (in `ec/sinha.py`; used identically by the Kaggle run and the local analysis).** Their clone is accepted only if:
  * `git rev-parse HEAD` is `d95e00975cae702ba99f15ad3bbdf83cb0c2f848`;
  * `git status --porcelain --untracked-files=no` is empty;
  * each pinned file has the pinned blob ID, both in the commit's tree (`git ls-tree`) and for the file on disk after CRLF→LF (the same as `git hash-object`);
  * secondary check: each pinned file's LF-normalized SHA-256 (`dict_sum_util.py` `45e66a976e99…`, `llm_clients.py` `4d8c053c6ae3…`).
  * Importing their module no longer writes bytecode into the clone.
* **Effect.** These identifiers name the same files as section 1b. The design, injection, grading, decisions and analysis code are unchanged; only how their code is identified changed.
* **Re-freeze.** The analysis is re-frozen below because `ec/sinha.py` (a frozen file) changed. `analyze_stage1c.py` is unchanged.
FROZEN-ANALYSIS: {"frozen_at": "2026-12-01 16:48:20 +0530", "note": "Re-frozen after the pre-data amendment above (paper-code verification by git commit, clean status and blob IDs). SHA-256 of the analysis files (LF line endings) and of this prereg without this line; analyze_stage1c.py warns if any changes. Before any Stage 1c data.", "hashes": {"ec/sinha.py": "3d8ddedccb50f7aa069f3a237b50624ce917b0721801fbefb3b80eaf080dac8f", "analyze_stage1c.py": "137d642538aa84bfb6e2b31e1238088beb59d8b4d8c96c7eae630d06d62ceb00", "results/stage1c_prereg.md (without the FROZEN-ANALYSIS line)": "b8005c868a183c6ae6379886f6afa11127e19096cf450de23a1e8536921ed545"}}
