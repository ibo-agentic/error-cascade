# error-cascade — Stage 1 pilot

Question: **is "errors breed errors" (alpha) clearly measurable in small open models after removing plain length effects?**

Model of interest: P(new error at step t) = mu(context length) + alpha × (number of earlier new errors visible in the context).

The task and the definition of a "new error" are explained in `data/task_notes.md`. The pass bars and how they are scored are at the top of `results/stage1_summary.md`.

This file fixes the design. It was **written 2026-11-28, before any model was run**. Changes after a run go in the log at the end, which is append only.

## D1 Models

All models are pinned to a Hugging Face revision and run in fp16.

| tag | model | revision | GPUs |
|---|---|---|---|
| q15 | Qwen/Qwen2.5-1.5B-Instruct | `989aa798…a306` | 1 |
| q3 | Qwen/Qwen2.5-3B-Instruct | `aa8e7253…04d1` | 1 |
| q7 | Qwen/Qwen2.5-7B-Instruct | `a09a3545…bc28` | 2 (tensor parallel) |
| l3 | meta-llama/Llama-3.2-3B-Instruct | `0cb88a4f…3b95` | 1 |
| q3think (optional) | Qwen/Qwen3-1.7B, thinking on | `70d244cc…ad5e` | 1 |

**Access and precision**
* Llama is gated: the Kaggle run needs an `HF_TOKEN` secret from an account that has accepted Meta's license. Without it, `l3` is skipped and counts as **not passing** Bar 1.
* No model needs 4-bit: 7B in fp16 fits on two T4s.
* Llama's chat template is rendered with a fixed date, `date_string = "26 Jul 2024"`, so the prompt does not change with the run date.

## D2 Prompt and decoding

**Prompt**
* The system message is the paper's non-CoT, one-key-per-turn starting prompt, copied verbatim (`ec/task.py`).
* Each user turn is one key, and each assistant turn in the history is `<answer>N</answer>`.
* Prompts are rendered with each model's own chat template and passed to the backend as token ids. Both backends therefore see identical inputs.

**Decoding**
* Temperature 0.7, with no truncation: top-p 1.0, no top-k, min-p 0, repetition, presence and frequency penalties at their neutral values, and the model's `generation_config` defaults ignored (vLLM `generation_config="vllm"`).
* At least 2 and at most 64 new tokens. A reply that hits 64 tokens without an answer counts as "truncated", which is a format failure.
* The thinking model gets 4096 new tokens.
* **Paired seeds:** each sample uses the same sampling seed in every condition, so differences between conditions are paired.
* **Greedy check:** conditions a and c with k = 4 are also run at temperature 0.

## D3 Histories and conditions

**Shared setup**
* Every history has **50 turns**, then one probe turn: the 51st key, whose reply is scored.
* There are **400 key sequences per model**, the same sequences for every condition and every model. Seed 20261128.

**Error positions**
* For each sample, a fixed random ordering of the 50 turns is drawn. The first k turns in that order are the error positions, so the positions for k = 1, 2, 4 and 8 are nested.
* The self, foreign and random conditions use the same positions; they differ only in the wrong values.

| condition | content |
|---|---|
| **a_clean** | clean history, 0 errors (length baseline) |
| **b_pad8 / b_pad25 / b_pad50** | clean history plus neutral padding (see D5) |
| **c_self_k{1,2,4,8}** | k injected wrong updates; each delta is drawn from **this model's own** natural error deltas (D4) |
| **d_foreign_k{1,2,4,8}** | the same, with deltas from **another model's** natural errors. Foreign source: Qwen models use Llama, and Llama uses q3. Without Llama: q15 and q3 use q7, and q7 uses q15. |
| **e_random_k{1,2,4,8}** | the same positions; each wrong total is a **uniformly random integer in [−999, 999]**, not equal to the correct total |
| **f_self_k4_last5 / f_self_k4_first10** | 4 self errors, all in turns 46-50 or all in turns 1-10 (positions drawn at random within those ranges) |
| **g_greedy_a_clean / g_greedy_c_self_k4** | conditions a and c with k = 4, decoded greedily |

**Injected errors**
* Each injected error is **one wrong update**. Later turns add correctly from the written (wrong) total, so the model's own previous state at the probe is the last written total.
* The probe is correct if the reply equals that state plus the probe key's value (task notes).
* **Format:** for non-thinking models, every history answer has the model's own format, `<answer>N</answer>`, as the paper's history keeps it. So "self", "foreign" and "random" differ only in the size and pattern of the wrong values, not in format.

## D4 Natural error deltas (phase 0, free-running)

* Before injection, each non-thinking model runs **100 free rollouts of 50 turns**, the paper's normal protocol, at temperature 0.7. The key sequences come from seed 20261129.
* Every integer wrong update gives a delta: the reply minus (previous own state + value). These deltas form the model's pool.
* If the pool has fewer than 30 deltas, another 100 rollouts are run, up to 300 in total.
* If the pool still has fewer than 10 deltas, that model's self conditions (and any foreign conditions that use it) are skipped and logged. A skipped condition counts as not passing.
* Self and foreign deltas are drawn uniformly from the pool with a fixed seed. Each sample draws 8 deltas, and smaller k use the first k of them.

## D5 Padding control (condition b)

* **Text:** neutral sentences from a fixed list of 40 (`ec/histories.py`). They contain no digits, no number words and no dictionary keys; a test checks this.
* **Where:** the padding is added to the user message, after a blank line, at the **same 8 positions** as that sample's k = 8 errors.
* **How much:** b_pad*m* adds about the token length of *m* history turns. The target is m × (history tokens of a_clean / 50), measured with each model's own tokenizer, split evenly over the 8 positions and filled sentence by sentence until each position's target is reached. The actual added tokens are recorded per sample.
* **b_pad8 is the length-matched control for Bar 1:** the same 8 positions as the k = 8 errors, with about 8 turns' worth of extra text.
* b_pad25 and b_pad50, together with a_clean, are used to fit mu(context length).

## D6 Thinking model (optional; run last, vLLM only)

* Qwen3-1.7B with thinking on runs in two variants:
  * **strip:** history answers only, as in the paper;
  * **keep:** each history turn holds a short templated reasoning trace, `<think>The value of 'k' is v. The current total is S, so S + (v) = S'.</think>`, followed by the answer. For an injected error, the trace contains the same wrong arithmetic. Qwen3's template drops earlier `<think>` blocks, so the keep variant is rendered as ChatML by hand. A gate checks that this hand rendering equals the template when nothing is kept.
* **Conditions:** a_clean, b_pad8 and c_noise_k{1,2,4,8}, with **200** samples each.
* **Injected errors:** the deltas are paper-style noise, uniform in [−10, 10] excluding 0. The thinking model's own natural error pool would be too expensive to collect.
* **Limitation:** the kept reasoning is templated, not the model's own long reasoning.

## D7 Backend

* The primary backend is vLLM, latest at the time of writing (0.34.0, which installs torch 2.14.0).
* If vLLM cannot start on the T4, the run falls back to transformers `generate` on the **same token ids**. This backend has no prefix cache and uses one seed per batch, so its seeds are not paired.
* The backend used is recorded in `meta_<model>.json` and reported.

## D8 Outputs (all files have SHA-256 sidecars)

* **Phase 0:** `freerun_<m>.jsonl` and `pool_<m>.json`.
* **Phase 1:** one file per condition, `inject_<m>_<condition>.jsonl` (thinking: `inject_q3think_<variant>_<condition>.jsonl`).
* **Run details:** `meta_<m>.json`.
* **Combined:** `results/injection.parquet`, one row per (model, variant, condition, sample).
* **Saving:** every finished file is kept, so a rerun skips it. This makes a stopped run resumable.

## D9 Analysis (fixed now; `analyze.py`)

**Unit and metric**
* The unit is one probe; the outcome is `new_error` (D3, task notes). Corrections are not new errors.
* Sensitivity checks:
  * the strict count, where corrections are new errors;
  * rates of format failures and of corrections, per condition.

**Confidence intervals**
* All CIs are 95% percentile intervals from a **paired bootstrap over the 400 samples**: the same resampled sample ids are used for every condition of a model.
* 10,000 resamples, `numpy.random.default_rng(20261128)`.

**Estimates**
* **alpha** for an error type (self, foreign or random): the least-squares slope of `new_error` on k, using a_clean (k = 0) and that type's k = 1, 2, 4, 8 conditions, all at temperature 0.7.
  * The main alpha is the **self** alpha.
  * Differences between types are reported with paired-bootstrap CIs.
* **alpha_124:** the same slope using only k = 0, 1, 2, 4. This is for Bar 2.
* **Saturating model:** P(k) = mu + A·(1 − exp(−k/kappa)), fitted by binomial maximum likelihood on k = 0, 1, 2, 4, 8. kappa is searched on a log grid from 0.1 to 100.
  * It is compared with the linear model P(k) = mu + alpha·k, also fitted by binomial maximum likelihood.
  * The saturating model **fits clearly better** if AIC_linear − AIC_saturating ≥ 4.
* **Recency:** P(last5) − P(first10). Each is also compared with a_clean.
* **mu(context length):** the least-squares slope of `new_error` on prompt tokens, per 1,000 tokens, using a_clean and b_pad8/25/50.
* **W_c = 1/alpha** (self, main).
  * Its CI is [1/alpha_hi, 1/alpha_lo]; the upper end is ∞ if alpha_lo ≤ 0.
  * It is undefined if alpha ≤ 0.
* **Greedy check:** P(c_k4) − P(a) at temperature 0, compared with the same difference at temperature 0.7.
* **Thinking model:** the noise alpha per variant, and keep − strip, with CIs.

## Files

* `ec/task.py`: the prompt (verbatim), key sampling, parser and error classifier.
* `ec/histories.py`: conditions and history construction.
* `ec/gpu.py`: the GPU run.
* `ec/combine.py`: builds `injection.parquet`.
* `analyze.py`: the analysis.
* `tests/`: tests.
* `kaggle/build_notebook.py` and `kaggle/error_cascade_stage1.ipynb`: the Kaggle notebook and its builder.
* `data/dictionary.json` and `data/task_notes.md`: the paper's dictionary and the task notes.

## Log (append only)

**2026-11-29, entry 1 (pre-run; D1-D9 and the bars in `results/stage1_summary.md` unchanged).**
* **Prompt template.** `start_template` matches the paper's source string exactly. To check this, `src/experiments/dict_sum/exp.py` at commit `d95e009…` was parsed with `ast` and only its string-literal expression was evaluated; none of the paper's code was run.
* **Llama's template** trims trailing whitespace from the system message. Llama therefore sees the paper prompt without its final `"\n\n"`, which is standard behaviour of that template.
  * The render gate accepts this (`system_verbatim_up_to_trailing_whitespace`) and records exactness separately.
  * Qwen2.5 sees the prompt byte for byte.
  * This was checked locally with the cached `unsloth/Llama-3.2-3B-Instruct` tokenizer, used for its chat template only. The gate runs again on Kaggle with Meta's own tokenizer.
* **Prompt length** for a clean 50-turn history plus probe: 1,981 tokens (Qwen2.5) and 1,817 tokens (Llama).
* **Tests (CPU):**
  * `tests/test_core.py`: parser and classifier; that k injected errors are exactly k wrong updates; nested positions and deltas; the recency ranges; the random-value range; and the padding sentences (no digits, number words or dictionary keys; the test caught and removed 7 dictionary words).
  * `tests/test_pipeline.py`: a tiny random Qwen2 model with the real Qwen2.5 tokenizer and the transformers backend, covering the render gate, phase 0, phase 1, skipping on small pools, resume and checksums.
  * `tests/test_analysis.py`: synthetic data with planted effects, checking alpha recovery, Bar 1 and Bar 2 logic, W_c, recency, mu, thinking and plots, plus refusal of a tampered file.
* **Not tested locally:** vLLM, the real models, and the Qwen3 hand-rendered ChatML gate (no Qwen3 tokenizer was downloaded).
* **Not run yet:** no results.

**2026-11-29, entry 2: pre-run amendments A1-A6 (no model run, no data).**
* The full text of the amendments is at the top of `results/stage1_summary.md`, above the original bars, which stay visible there.
* Summary of the amendments:
  * **A1.** Bar 1 becomes 1a (c_self_k8 − a_clean ≥ 5 pp, CI > 0) **and** 1b (c_self_k8 − b_pad8, CI > 0), in at least 2 of 4 models. The k=8 vs clean token-length check must be within 1%; it is logged in the run and recomputed in the analysis.
  * **A2.** The correction rate is reported per model and condition, with a CI.
  * **A3.** The thinking model gets persistent injection with natural deltas pooled over the main models (conditions `c_pooled_k*`), not noise deltas. Its "keep" variant uses templated traces, which is a limitation.
  * **A4.** A `SLOT4` flag: Llama-3.2-3B, or `microsoft/Phi-3.5-mini-instruct` @ `2fe192450127e6a83f7441aef6e3ca586c338b77` when there is no token or access fails. The choice is logged in `slot4.json`.
  * **A5.** Self, foreign and random errors differ only in the size of the wrong values, so their comparison is descriptive only.
  * **A6.** A SMOKE TEST section and a `RUN_FULL` flag in the notebook. The transformers fallback now samples with per-sample `torch.Generator`s, so seeds stay paired.
* **Further changes found while implementing:**
  * **Stop tokens.** Every model's stop tokens are now its `generation_config` eos list plus the tokenizer's EOS token, passed explicitly to vLLM and to the fallback. vLLM runs with `generation_config="vllm"`, which would otherwise drop the model's own stop list. For Phi-3.5 that would have missed `<|end|>`.
  * **Fallback memory.** The fallback loop computes logits only at the last position (`logits_to_keep=1`). Computing them at every position would have needed about 7 GB per batch on the T4.
  * **Free-run defaults.** `freerun()`'s default settings were fixed when the function was defined, so changes to them were ignored. They are now read at call time. The test exposed this; it did not affect the pre-registered values.
* **Tests (all pass):**
  * `test_core`;
  * `test_pipeline`: the fallback's seed pairing (same seed gives the same output twice, regardless of batch size 1 or 3 and of order; different seeds differ), greedy decoding equal to `generate()`, the stop tokens, the 1% length check (max 0.18% on the test histories), pooled injection, the 4th-model foreign source, and the smoke phase;
  * `test_analysis`: Bar 1a/1b, including a model that passes 1a but fails 1b and so does not pass; refusal when both Llama and Phi results are present; correction CIs; pooled thinking conditions.
* **Length check, measured before any run.** With the real tokenizers on all 400 full histories and a stand-in self pool, the k=8 vs clean prompt lengths differ per sample by a mean of 0.35% (Qwen2.5) and 0.03% (Llama tokenizer), but by up to 1.96% and 1.10% at most. The cause is that digit-by-digit number tokenization interacts with persistent errors. The A1 length criterion is therefore the **condition-mean** length within 1%, with the per-sample mean and maximum reported (`results/stage1_summary.md`, A1).

**2026-11-29, entry 3 (pre-run decision; no model run).**
* **Length criterion:** the average rule stays: the mean token length of k=8 vs clean must be within 1%. Per-sample mean and maximum differences are still reported.
* **New analysis-time check** in `analyze.py`; the run is unchanged:
  * per model, multiply the mu(length) slope from a_clean and b_pad8/25/50 by the observed mean k=8 vs clean token gap (paired by sample), with a paired-bootstrap CI;
  * this is the new-error difference the length gap alone would produce. It is shown next to the Bar 1a effect and is not part of the bar.
* Recorded in `results/stage1_summary.md`, A1.

**2026-11-29, entry 4: the first Kaggle smoke attempt failed in about 40 s. No experiment data was produced; the design is unchanged.**
* **Causes:**
  1. Pinning `transformers==5.17.0` together with `vllm==0.34.0` was unresolvable for pip, so nothing was installed. Kaggle has torch 2.11.0+cu130, transformers 5.20.2, Python 3.13 and 2× T4.
  2. The environment check cell imported vLLM without any fallback.
  3. The empty file `ec/__init__.py` produced a `%%writefile` cell with no body, which IPython rejects. All other file cells were complete; this was checked in the .ipynb JSON.
* **Fixes:**
  * **Files.** All project files are now embedded as exact Python string literals (`write_text(..., newline='')`) instead of `%%writefile`, followed by a verify cell. It compares SHA-256 against the repo and raises a clear RuntimeError if a file is missing or different.
  * **Dependencies.** torch and transformers are no longer pinned; Kaggle's preinstalled versions are used.
    * The install cell picks the newest vLLM release on PyPI that pins the preinstalled torch. For torch 2.11.0 these are 0.26.0, 0.25.1 and 0.25.0.
    * It skips vLLM if a pip dry run would replace torch, torchvision, torchaudio, triton or transformers.
    * It then installs vLLM and test-imports it. Every failure is caught.
  * **Backend selection.** The run prints `BACKEND: vllm …` or `BACKEND: transformers (reason: …)`. Without vLLM, it uses the paired-seed transformers backend (A6), and the thinking model is skipped (vLLM only, D6). `ec/gpu.py` also catches any vLLM engine failure and falls back the same way.
* **New test** `tests/test_notebook.py` checks that:
  * the notebook is not stale;
  * no `%%writefile` cell is empty, and all cells parse;
  * every embedded file is byte-identical to the repo, which catches truncation;
  * executing the file and verify cells reproduces the files, and a missing file stops the notebook with a clear message;
  * the install cell never raises, whether the network fails or `TRY_VLLM` is False.

**2026-11-29, entry 5: smoke test on Kaggle (interactive; q15, a_clean and c_self_k8, 20 samples each; not data for analysis).**
* **Source:** `short result before full run results.zip` (SHA-256 `e27ce96e…5b96`), unzipped into `runs/kaggle_smoke/`. All sidecars verify, and all 7 code files are identical to the repo.
* **Backend:** vLLM 0.26.0, using the TRITON_ATTN attention backend (FlashAttention-2 is not available on the T4). Paired seeds work: the same seed gives identical output in the same order (20/20) and reversed order (20/20); different seeds gave 0/20 identical.
* **Throughput:** free run 47,439 prompt tok/s with the prefix cache (1,000 requests); injection 3,506 prompt tok/s (40 requests).
* **Estimated time:** q15 1.5 h, q3 2.8 h, q7 4.3 h, l3 2.9 h (Phi-3.5 is about 3.5 h by the same scaling), thinking about 7.7 h (rough). Total about 19.3 h with l3, about 19.8 h with Phi.
* **Sanity check** (the pipeline works mechanically; these are not results):
  * Parse failures: 0/40.
  * a_clean new-error rate 0.95; c_self_k8 new-error rate 0.70 with corrections 0.30.
  * Free run: 98.5% of steps are wrong updates, and at turn 0, which is a pure dictionary lookup, only 6 of 20 are correct. **Qwen2.5-1.5B at T 0.7 is near the error ceiling.**
* **Problem found in the correction rule (D4/A2):**
  * Matching against any subset of the 8 injected deltas (255 subset sums, median |delta| 49) matches wrong answers by chance.
  * Placebo test: classifying a_clean outputs with the same sample's k=8 deltas labels 13 of 20 as "corrections", although nothing was injected.
  * All 6 real "corrections" were partial subsets (2 or 4 deltas); none was a full reversion.
  * As specified, the main metric would therefore under-count new errors at high k.
  * **No change has been made yet; this needs a decision before the full run.**

**2026-11-29, entry 6: pre-run amendments A7-A9, written before the headroom check and before any main run.** Full text in `results/stage1_summary.md`.
* **A7:** a correction is a full reversion only. The strict count is the sensitivity check. The placebo chance-match rate is reported. This changes analysis code only.
* **A8:** a clean-only headroom check selects the models (eligible if the clean new-error rate is ≤ 40% at the chosen decoding) and each model's decoding (greedy if lower, else T 0.7). Qwen2.5-14B-Instruct-AWQ is added as a reserve.
* **A9:** session split.

**2026-11-29, entry 7: A7-A9 implemented (code written after the amendment text; no model run).**
* **`analyze.py`:**
  * `reclassify()` recomputes the categories with the full-reversion rule (A7). The run-time fields are kept as `*_runtime` and not used.
  * `placebo_rates()` gives the chance-match rate per condition with injected errors.
  * The main models come from `headroom_decision.json` (checksum-verified).
  * The decoding check is now "alt decoding" (`g_alt_*`).
* **`ec/gpu.py`:**
  * a `headroom` phase (clean only: both decodings, 40 probes, 40 turn-0 lookups, 20 free-run rollouts, measured throughput, a full-run time estimate);
  * `--decoding greedy|t07` for the free run and injection;
  * a new model, `q14a` (Qwen2.5-14B-Instruct-AWQ @ `53953585…`, vLLM, 2 GPUs);
  * foreign sources follow the decision file.
* **`ec/selection.py`:** the A8 rule and the printed table.
* **Notebook:**
  * a HEADROOM CHECK section (`RUN_HEADROOM`);
  * the full run needs `headroom_decision.json` and stops with a message if it is missing or fewer than 3 models are eligible;
  * a `SESSION` flag (1, 2 or 'all'); the analysis cell runs only in session 2 or 'all'; `RUN_THINKING` defaults to False.
* **Tests:**
  * selection rule: ties go to T 0.7, exactly 40% is eligible, the 14B reserve is added only when fewer than 3 small models are eligible, and the full run is blocked below 3 main models;
  * A7 placebo case: a planted 10% chance rate is recovered (0.128); full reversion is a correction; a partial reversion is a new error; strict = new error + correction;
  * the decision file sets the Bar 1 model list, and a tampered decision file is refused;
  * greedy main decoding with the alternate-decoding checks at T 0.7;
  * the headroom phase on the tiny model;
  * notebook integrity (8 embedded files).
  * All 5 suites pass.

**2026-11-29, entry 8: first headroom check on Kaggle, scoring audit, TP=2 fix. Data from the check is recorded here; it was not used to change any rule except as described in A10 (entry 9).**
* **Headroom results reported** (vLLM 0.26.0, T4; T 0.7 / greedy):
  * q15: clean new-error 0.950 / 0.975, turn-0 accuracy 0.275 / 0.350, free-run step accuracy 0.015 / 0.010.
  * q3: clean new-error 0.950 / 0.925, turn-0 accuracy 0.050 / 0.050, free-run step accuracy 0.055 / 0.067.
  * q7 (TP=2) crashed during CUDA graph capture: `custom_all_reduce.cuh:455 'invalid argument'`. Phi-3.5 and q14a did not run.
* **Scoring audit: no bug.**
  * Compared against the paper's code at `d95e009`, these all match: K = 1; the START_TEMPLATE as system message with the bare key as user message; the history kept as the answer tag only, or "No Answer"; the parser (first `<answer>` tag, integer); step accuracy measured against the model's own last integer state (step 0 from 0, a NoOp carries the previous state); the expected answer at turn 0 is d[first key].
  * On the 1,000 smoke free-run steps (q15), the paper's `NewDictSumEvaluator` and our scorer agree on every step: step accuracy 0.015, turn-0 accuracy 0.30 (`tests/test_scoring_vs_paper.py`, `tools/rescore_headroom.py`).
  * A local transformers reference on an RTX 4060, run with the run's decoding settings (no repetition penalty), reproduces the Kaggle greedy numbers exactly: q15 turn-0 accuracy 0.350 and clean new-error 0.975; q3 0.050 and 0.925. The dumps are in `results/audit/`.
  * Sinha et al. Sec. 3.1: "all models except Gemma3-4B and Qwen3-4B achieve near-perfect accuracy on the first step". Their smallest models are 4B, and they did not test Qwen2.5.
* **Correction to an intermediate audit result.** A first local reference gave q15 turn-0 accuracy 0.65, which looked like a vLLM/transformers gap. The cause was the audit script itself: `model.generate()` applied the model's `generation_config.json` repetition penalty (1.1 for q15, 1.05 for q3). The run uses none (vLLM `generation_config="vllm"`, and our own transformers loop). With the penalty off, the numbers match Kaggle. The script is fixed.
* **Fixes:**
  * The headroom check now saves the raw clean-probe and turn-0 outputs (`{dec}_clean_*.jsonl`, `{dec}_turn0_*.jsonl`), so every headroom number can be re-scored offline.
  * TP > 1 always runs with `disable_custom_all_reduce=True`. If the engine still fails, the run retries with `enforce_eager=True` in the same process, then in a fresh process (`--vllm-eager`). Each attempt is logged in `meta_<model>.json` (`vllm_attempts`, `backend.engine_kwargs`) and `run.log`.
  * `ec.gpu` defined `--vllm-eager` twice, which would have broken every call. This was found by a local dry run before any Kaggle run and is now covered by a command-line test.

**2026-11-29, entry 9: pre-run amendment A10, written before the headroom re-run (no new data).** Full text in `results/stage1_summary.md`.
* New candidates Qwen3-8B and Qwen3-14B-AWQ, both non-thinking. The render gate allows only the template's empty think stub at the end, and `<think>` in outputs is counted.
* All candidates are checked. Every candidate with ≤ 40% clean new-error at its chosen decoding is eligible.
* Main models are all eligible candidates, capped at 4: largest log size spread first, then the lowest estimated runtime. Fewer than 3 means no full run. Bar 1 still needs 2 main models.
* A backend parity check (vLLM vs transformers, greedy, q15 and q3) is flagged if more than 10% of turn-0 outputs differ.
* **Code:**
  * `ec/selection.py` (rule, cap, `foreign_of`, `parity_compare`, table);
  * `ec/gpu.py` (two new models, non-thinking rendering and gate, think-tag count, `parity` phase, `build_parser`);
  * the notebook (7 candidates, parity section, session split by GPU count);
  * `analyze.py` (new tags);
  * `tools/parity_offline.py`.
* **Tests:**
  * the A10 rule (no reserve clause, cap by spread then runtime, ties, missing estimate);
  * the parity flag (exactly 10% is not flagged; above 10% on turn-0 is);
  * the Qwen3 non-thinking gate with the real tokenizers (thinking-on is refused);
  * the parity phase end to end;
  * the command line.
  * All 5 suites plus `test_scoring_vs_paper` pass.

**2026-11-29, entry 10: headroom re-run (A10) on Kaggle.** Source: `error cascade out.zip` (SHA-256 `e61f5eb6…c964`), unzipped into `runs/headroom_a10/`.
* **Integrity:** all 70 sidecars verify, and all 8 code files are byte-identical to the current repo build. Every step in `run.log` ended with exit code 0, except q7's first attempt (exit code 1, retried). `headroom_decision.json` is present, its checksum is valid, and re-applying the rule reproduces it. Run time was 01:17-02:50 (about 1.5 h), plus the install.
* **Results at the decoding the rule chose:** clean new-error rate (95% CI), turn-0 accuracy, free-run step accuracy:
  * q15 (T 0.7): 95.0% (87.5-100), 27.5%, 1.5%.
  * q3 (greedy): 92.5% (82.5-100), 5.0%, 7.3%.
  * q7 (greedy): 27.5% (15.0-42.5), 82.5%, 61.6%.
  * p35 (greedy): 95.0% (87.5-100), 70.0%, 6.6%.
  * q14a (T 0.7): 22.5% (10.0-35.0), 70.0%, 66.7%.
  * qw3_8b (T 0.7): 60.0% (45.0-75.0), 100%, 43.3%.
  * qw3_14a (T 0.7): 20.0% (7.5-32.5), 100%, 73.1%.
  * Clean-probe format failures were 0% for every model. No output contained `<think>`.
* **A10 decision:** main models are q7 (greedy), q14a (T 0.7) and qw3_14a (T 0.7). The full run is allowed with 3 models, so Bar 1 needs 2 of these 3 to pass. Foreign sources: q7 takes q14a's deltas; q14a and qw3_14a take q7's.
* **Parity:** turn-0 raw agreement between vLLM and transformers was 100% for both q15 and q3, so the flag did not fire. Clean-probe agreement was 97.5% for both, and accuracy was identical on each backend.
* **TP=2:** for all four 2-GPU models, the setting that worked was `disable_custom_all_reduce=True` plus `enforce_eager=True`. The first attempt without eager mode ran out of CUDA memory for every one of them: q7 after the engine had started (during its first prefill), and q14a, qw3_8b and qw3_14a during engine start. The record of q7's failed attempt survives only in `run.log`, because the retry overwrote its meta file.
* **Observation (Qwen3 free run):** one rollout per Qwen3 model wrote an equation inside the answer tags at turn 1 (for example `<answer>-85 + 61 = -24</answer>`). It kept that format for all 49 remaining turns, because the history keeps the tag content verbatim, as the paper does. These 49 steps count as invalid format. Clean probes are not affected.

**2026-11-29, entry 11: pre-run amendment A11 (engine settings, `MODELS_ONLY`, three-account team split, merge-then-analyse), written before any full-run data.** Full text in `results/stage1_summary.md`. Fixed foreign pools are in `data/foreign_pools_a11.json`, built from `runs/headroom_a10`. The team instructions are in `RUNNING_FOR_TEAM.md`.

**2026-11-29, entry 12: A11 implemented (no model run).**
* **`ec/gpu.py`:**
  * every TP=2 model starts only with custom all-reduce off and eager mode; there are no retries and `--vllm-eager` is removed;
  * an engine signature (backend, vLLM version, settings, tensor parallelism, dtype, GPU) is stored in every free-run and injection record, and an engine lock (`engine_<model>.json`) is checked on every full-run phase (exit code 3 on a mismatch);
  * foreign deltas come from `data/foreign_pools_a11.json`, checked against the attached headroom output.
* **`ec/combine.py`:** an `engine` column.
* **`ec/merge.py` + `tools/merge_team.py`:** the merge and its refusals.
* **`analyze.py`:** runs only on a verified complete merge, and refuses mixed engine signatures within a model.
* **Notebook:**
  * build ID (`1c70c3b2…`);
  * `MODELS_ONLY`;
  * `RESUME_FROM = 'auto'` (finds the attached headroom output);
  * team defaults (`RUN_FULL = True`, `RUN_HEADROOM = False`);
  * vLLM required for the full run;
  * a failed phase stops the model and writes `failed_<model>_<phase>_*.json`;
  * `run_manifest.json`;
  * no analysis cell.
* **`RUNNING_FOR_TEAM.md`:** instructions for the three members and the coordinator.
* **Tests (all 6 suites pass):**
  * `test_merge` (new): fake folders from 3 accounts, 11 refusal cases including a different build and non-A11 or mixed engine settings, the good merge, then the full analysis on the merged data, and a refusal after tampering;
  * `test_notebook`: the build ID is reproducible, and the full-run cell runs in a sandbox (`MODELS_ONLY` checks, failure marking, manifest);
  * `test_pipeline`: fixed foreign pools and their refusals, the engine lock, engine signatures in records;
  * `test_analysis`: unmerged or incomplete data refused, mixed engines refused;
  * `test_core`: engine settings and the command line.

**2026-12-01, entry 13: full run merged and analysed. Bar 1 FAILS; the project stops before Stage 2 (pre-registered stopping rule).**
* **Inputs:** the three team zips (A: q7, B: q14a from the file named "qa41", C: qw3_14a), unzipped into `runs/team_*`. Every manifest is complete, with the same build, vLLM 0.26.0, the A11 engine settings, 2× T4 and decision `2c425b8b…`.
* **Merge:** `tools/merge_team.py` passed every check (72 data files, in `runs/full_merged`). `analyze.py` ran on the merged folder unchanged.
* **Results:** Bar 1a/1b pass in none of the 3 models. The self-error alpha is ≈ 0 everywhere (upper CI ≤ 1.1 pp per error). Results, interpretation and plots are in `results/stage1_summary.md` (section "Results").

**2026-12-01, entry 14: Stage 1c "sinha-replication" pre-registered and built (no run yet).**
* **Pre-registration:** `results/stage1c_prereg.md`, written before any run code. It contains:
  * the audit (1a: Stage 1 Qwen3-14B-AWQ ran with thinking off; 1b: their injection and grading in plain language);
  * the design;
  * R1 and R2;
  * the repair / copy-anchor / other rules.
  * The analysis was frozen 2026-12-01 11:08 +0530 (the FROZEN-ANALYSIS line holds the SHA-256 of `ec/sinha.py`, `analyze_stage1c.py` and the prereg body).
* **Their code** (no license) is never copied. `ec.sinha` clones it at `d95e009`, checks the file hashes, and imports their `add_noise_to_ground_truth`, parser and evaluator.
* **Code:**
  * `ec/sinha.py` (run, injection, draw replay, dual grading, classification);
  * `analyze_stage1c.py` (rebuilds the injection with their code, re-grades with their evaluator, R1/R2, report and plot, warns on hash change);
  * `kaggle/build_sinha_notebook.py` → `kaggle/sinha_replication_stage1c.ipynb`;
  * `tests/test_stage1c.py`.
* **Checked locally with the real Qwen3-8B tokenizer:** the render gate passes (only the empty non-thinking stub). Prompts average 2,957 tokens (max 3,033), about 7.1M prompt tokens in all.

**2026-12-01, entry 15: Stage 1c notebook fix (no data; the analysis stays frozen).**
* **Problem:** the first Kaggle attempt failed in 25 s. The vLLM install cell, copied verbatim from Stage 1, uses `re`, which the Stage 1c first cell did not import. The install probe caught `NameError` and the run correctly refused to start without vLLM.
* **Fix:** `re` is imported in the Stage 1c first cell. The new build ID is `97466c04f69556a3…`. The Stage 1 notebook and its build ID `1c70c3b2…` are unchanged.
* **Why the old tests missed it:** they ran the install cell with `re` supplied by the test and with the network failing, so the lines using `re` never ran.
* **New test:** `tests/test_notebook_exec.py`, with the harness in `tests/nb_exec.py`.
  * It executes every cell of both notebooks, in order, in one fresh namespace.
  * Kaggle paths are redirected to a temp folder.
  * PyPI, pip, the vLLM probe and the GPU processes are mocked so that every install path runs.
  * It also covers network and probe failures, a failed run, resume, and the Stage 1 team defaults and `MODELS_ONLY`.
  * It includes a regression case: with `re` removed, the test fails with the same `NameError` seen on Kaggle.
* **Frozen analysis:** the hashes of `ec/sinha.py`, `analyze_stage1c.py` and the prereg body are unchanged (no warning).

**2026-12-01, entry 16: Stage 1c install cell made self-contained (no data; the analysis stays frozen).**
* **Problem:** two more Kaggle attempts failed with `NameError: name 're'`. The entry-15 fix (`re` imported in the first cell, build `97466c04…`) was already on disk.
  * The identical `ec/sinha.py` hash (`82eef095…`) in both logs does not tell builds apart, because that fix changed only the notebook's first cell.
  * The run therefore most likely used an older notebook file. The `BUILD_ID` line is the reliable marker.
* **Fix:** the install cell now starts with its own `import re, json, sys, subprocess`, so it no longer depends on another cell. The new build is `a6011aa5233fbf7d…`.
* **Tests (`tests/test_notebook_exec.py`):**
  * the install cell runs alone in a fresh namespace with only `TRY_VLLM` and `WORK`;
  * a static check refuses any cell that uses a name not defined by it or an earlier cell;
  * the regression case (with `re` removed from both places) still fails with the Kaggle `NameError`.
* **Frozen analysis hashes:** unchanged.

**2026-12-01, entry 17: Stage 1c paper-code verification made line-ending independent (pre-data; re-frozen).**
* **Problem:** build `a6011aa5` stopped on Kaggle before any generation, because `dict_sum_util.py` did not match the pinned SHA-256.
* **Cause, verified:** the pins were raw-byte hashes of a Windows clone (`core.autocrlf = true`, CRLF), while Kaggle checks out LF.
* **Fix in `ec/sinha.py`** (`verify_paper`, used by both `fetch_paper` and `paper_module`, so the run and the local analysis check identically): HEAD = `d95e009`, `git status --porcelain --untracked-files=no` clean, and each file's git blob ID (`73f4cb69…`, `bca26109…`) checked both in the tree and on disk after CRLF→LF. The LF-normalized SHA-256 is a secondary check. Importing their module writes no bytecode into the clone.
* **Test:** genuine LF and CRLF checkouts of the commit both pass and give the same injection. A modified file (even one hidden with assume-unchanged), another commit, or a wrong pin all stop the run.
* **Prereg:** the amendment is recorded in `results/stage1c_prereg.md`. The old frozen line is kept as SUPERSEDED, and the analysis is re-frozen. `analyze_stage1c.py` is unchanged.
