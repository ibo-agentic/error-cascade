# Stage 4 — second task (grid walk): pre-registration (v1)

**Status: FROZEN**  (frozen 2026-12-05 11:11:01 +0530; final pre-registration v1: draft v0 with the amendments A1-A12 listed at its end)

Project: error-cascade · Owner: Ibo · Drafted 2026-12-02 (DRAFT v0), amended 2026-12-03 (v1, amendments A1–A12 listed at the end), before any Stage 4 data.
Follows the commitment in `results/stage4_commitment_note.md` (commit 7204e66, made before any Stage 3 output was opened). `results/stage4_prereg_DRAFT_v0.md` is kept unchanged as a record.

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
- **Parse rule (amendment A7).** Read the first `<answer>` tag. After stripping outer whitespace, its content must be two integers (each with an optional leading "-"), separated by a comma with any spaces around it, optionally wrapped in ONE matched pair of parentheses. Anything else is a parse failure: a "+" sign, decimals, an unmatched or doubled parenthesis, extra numbers, one number, any words, other separators, an empty tag, or no tag. A parse failure counts as an error.

**Transient corruption (Sinha analogue).**
- At each corrupted history turn t, shown_t = true_t + e_t.
- e_t is a fresh non-zero integer offset in ±1…5, added to one coordinate chosen at random (20 possible offsets). It is independent per turn, so errors do not persist. The offset range is **final** (amendment A1).

## 3. Models and headroom

- **Main list, in order:** Qwen3-8B (thinking off), Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct.
- **Replacement list, in order (amendment A2):** allenai/Olmo-3-7B-Instruct, then ibm-granite/granite-3.3-8b-instruct. A replacement model is run only in place of a model that reported REPLACE MODEL; Granite only after Olmo was run and replaced.
- **Pinned revisions** (Hub heads; Qwen3-8B and Qwen2.5-7B are the pins already used in Stage 1c / Stage 3):

| Model | Revision |
|---|---|
| Qwen/Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` |
| meta-llama/Llama-3.1-8B-Instruct | `0e9e39f249a16976918f6564b8830bc894c89659` |
| Qwen/Qwen2.5-7B-Instruct | `a09a35458c702b33eeacc393d103063234e8bc28` |
| allenai/Olmo-3-7B-Instruct | `6e5971d9eba42665f5bd5a0fcf047f299ce1dccc` |
| ibm-granite/granite-3.3-8b-instruct | `51dd4bc2ade4059a6bd87649d68aa11e4fb2529b` |

- **Granite (A2).** Ungated, Apache-2.0, `GraniteForCausalLM`, 8.17B parameters, 40 layers, 8 KV heads. Thinking off: no thinking flag is passed to the chat template. `date_string` is pinned to the Llama value (`26 Jul 2024`); Granite 3.3's template does not read it when a system message is given, so with our system prompt neither a date nor Granite's default system text is rendered. The render gate for Granite checks that our system text sits in the system role (right after its role header), that no default Granite system text is injected, that no think-tag instruction (or tag) appears, and that no date other than the pinned one appears. `GraniteForCausalLM` is registered in vLLM 0.26.0 (the version of all earlier runs; checked in `vllm/model_executor/models/registry.py` at tag v0.26.0, Hub metadata only, no weights downloaded).
- **Requirement.** At least 2 models in the main run, including at least 1 non-Qwen model.
- **Decoding and settings.** Greedy, prompts paired by seed. vLLM with `disable_custom_all_reduce=True`, `enforce_eager=True`, `tensor_parallel_size=2`, `max_model_len=8192`, fp16 (the Stage 3 settings). Zero think tags is a protocol check for Qwen3.

**Automatic headroom pilot** (inside each notebook, on throw-away seeds; **n = 100 per setting**, amendment A6, from the 816M pilot block):
- **Within-task arms (W pilot).** Try (K, L) in the order (2, 100), (2, 50), (1, 100), (3, 50), (1, 50), (3, 100). Pick the first setting where W0 accuracy falls within 30–85% (inclusive). (3, 100) is the ceiling fallback (A5).
- **Contagion arms (F pilot).** The contagion arms use the **K chosen by the W pilot** (A4). Try grid length R in the order 40, 20, 10, 80. Pick the first R where FM0 falls within 30–85%. R = 80 is the ceiling fallback (A5).
- **Replacement rule (A4).** A model enters the main run only if BOTH the W pilot and the F pilot find a qualifying setting. Otherwise the run stops with a clear **REPLACE MODEL** status (no marginal setting, no main run) and the model is replaced by the next model on the replacement list, which needs its own pilot. If the W pilot fails, the F pilot is skipped.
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

- **System prompt.** In all four arms it describes both tasks from the start, so the marker is the only difference between M and U. (The W arms use the grid-only system prompt.)
- **Grid history.** Clean in all four arms, so G1 = G2 there.
- **Pairing.** Words, moves and target are identical across all four arms per seed.
- **Wrong reversals.** Near-miss: two adjacent letters swapped, the same rule as the frozen contagion test.

**Budget (amendment A3).** 3 × 400 + 4 × 600 = 3,600 prompts per model, plus the pilots (n = 100 per setting) in one notebook run. Wall-clock hours on Kaggle T4 × 2 (GPU-hours = 2 × wall-clock), from the contagion run's measured throughput (999 prompt tokens/s) and real Qwen token counts (`analysis/stage4_gpu_estimate.py`). Typical = the first pilot setting qualifies ((K, L) = (2, 100), R = 40). Worst case = all six W settings and all four R values tried, the main run at the longest settings ((3, 100) and K = 3, R = 80), the Stage 3 token and speed factors for the unmeasured models (assumptions) and Granite's (token ×1.3, speed ×1.3), overhead ×1.5. "Replaced" = the cost of a run that stops at REPLACE MODEL.

| Model | Typical wall-clock h (GPU-h) | Worst case wall-clock h (GPU-h) | Replaced (W pilot only) h |
|---|---|---|---|
| Qwen3-8B | 3.66 (7.33) | 5.69 (11.38) | 0.60 |
| Llama-3.1-8B-Instruct | 3.66 (7.33) | 8.81 (17.62) | 0.85 |
| Qwen2.5-7B-Instruct | 3.66 (7.33) | 7.16 (14.32) | 0.72 |
| Olmo-3-7B-Instruct (replacement 1) | 3.66 (7.33) | 11.24 (22.48) | 1.05 |
| Granite-3.3-8B-Instruct (replacement 2) | 3.66 (7.33) | 9.52 (19.04) | 0.91 |

Every worst case is below the Kaggle 12 h session limit; the Olmo worst case (11.24 h) is above the 11 h line the build was asked to stay under. It stacks the 25% token and 60% speed assumptions for Olmo's KV cache (32 KV heads, sliding window) on the full pilot and the longest main settings. Typical case for the three main models together: 11.0 h (22.0 GPU-h) in three runs.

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
- copy fingerprint in W1: the share of G1 errors with answer = shown position at L + target move + the last corruption offset e_L, vs an offset-matched null (e_L of a randomly drawn other seed, 1,000 draws)
- **what the G1-wrong answers are (amendment A9), for W0, W1 and W3 per model.** Every G1-wrong answer goes into exactly one category, in this order of precedence: (a) G2-correct (the model recomputed the true position); (b) no move applied (answer = shown position at L); (c) copy fingerprint (deviation from the G1 target = the last corruption offset the model saw: e_L for W1, e_{L−5} for W3; W0 has none), with its 1,000-draw null; (d) other parse-valid answer; (e) parse failure. Counts and shares are reported.
- error-offset shapes, parse failures, token counts

## 6. How results become paper claims

- **Gate.** If T0 fails for a model, its T1 and T1b are uninformative for that model (reported, no claim). Its T2 and T3 still count.
- **Floor rule.** A claim is uninformative for a model if the baseline arm of that pair (W0, FM0 or FU0) is below 25%. This applies to TOST claims and effect claims alike. (The baseline arm of T0, T1 and T1b is W0.)
- **Claim counting (amendment A10).** A claim is labelled **general** only if it passes in **every** model where it was testable and informative, **and** it is testable and informative in **at least 2 models**, **and at least 1 of those models is non-Qwen** (Qwen3 and Qwen2.5 are Qwen; Llama, Olmo and Granite are not). Otherwise it is stated per model, with failures shown. This is enforced in `analysis/combine_stage4.py`, not only printed.
- **If T0 fails in every model.** The paper says "self-conditioning was not found on the grid walk in our setup", which supports "task-dependent". T2 and T3 are still reported. **No third task is added.** This is the stop rule.
- **If T3 fails** (contagion appears without a marker). The paper says the far-contagion null depends on an explicit task boundary. This is a finding, not a problem to hide.
- **No new conditions, models or metrics after data.** Anything extra is labeled exploratory.

## 7. Seeds, freeze, sanity gate, reporting

- **Seeds.** Main block 815,000,000–815,999,999; pilot block 816,000,000–816,099,999 (100,000 values; the pilot uses 2 × 100). Disjoint from every earlier block (Stage 1, Stage 1c, the Stage 2 pilot block, the contagion blocks 810M–812M, the Stage 3 blocks 813M–814M, `data/stage2_seeds.json` if present), checked in code.
- **Sanity gate (amendment A8).** After the pilot and before any main-run generation: if the parse-failure rate exceeds 20% in any pilot arm, the run stops with "SANITY GATE FAILED" (pilot saved, manifest says so). **Parse failures only**: there is no accuracy criterion in the gate (the replacement rule handles low headroom). A written amendment is needed before continuing.
- **Context-overflow guard (as amended by A12).** Every prompt is tokenized with the real tokenizer through the model's own chat template, and a prompt plus 1,024 output tokens must fit in `max_model_len` 8,192. A pilot setting whose prompts (pilot or main-run) would exceed the window is not run: it counts as "not qualifying" and the pilot moves on to the next setting in the frozen order (see §8, decision 12); the main run can therefore never overflow. A dry run with the real tokenizers (Qwen, Olmo, Granite) and an estimate for Llama puts the longest candidate prompt (K = 3, R = 80) at 5,058 / 4,899 / 5,137 tokens and about 6,315 for Llama (estimate); every model fits with at least 850 tokens to spare.
- **Freeze.** Builders, templates, analysis, combiner, seeds and this file are frozen with SHA-256 (CRLF→LF normalised). They are committed, tagged `stage4-freeze-v1` and pushed **before** any Stage 4 generation, including the pilot.
- **Reporting.** Stage 4 results go in the paper whatever they are, as promised in the commitment note.

## 8. Implementation decisions (fixed at build time so that the frozen text matches the code)

1. **System prompts.** The W arms use the grid-only system prompt; the four F arms use the two-task prompt (identical in all four). The first word turn is the bare word (no instruction in the user turn); only the frozen words and wrong reversals of the contagion source task are reused, not its instruction text. The worked examples depend on K (three example blocks); Sinha's dictionary lines are removed; the "New task:" text is its own template section.
2. **Parse rule** exactly as in §2 (amended by A7), first `<answer>` tag only; status "ok" for a parsed position.
3. **Pilot.** n = 100 per setting, the same 100 pilot seeds for every setting, early stop at the first qualifying setting, band 30–85% inclusive; W0 is the W-pilot arm and FM0 the F-pilot arm; the F pilot runs at the chosen K. The sanity gate and the replace rule run after the pilots, and the gate takes precedence.
4. **Sanity gate** checks parse failures only, on the pilot arms (the only arms that exist at that point).
5. **Moves.** Direction and steps (1–9) are drawn independently per turn from a per-(seed, turn) stream, so repeats such as "3 north, then 1 north" and opposite moves occur; K = 1 is a prefix of K = 2 and K = 3; the moves of the first turns do not depend on L or R.
6. **Offsets.** One random coordinate, a non-zero value in ±1…5 (20 possible offsets), drawn from a per-(seed, turn) stream independent of the arm, so W1 and W3 share them; the corruption is transient (it never enters the next turn's true position).
7. **Floor and gate.** The baseline arm for T1b (a W3 vs W1 pair) is W0; the floor also applies to T0 itself; when both the gate and the floor apply, both reasons are listed and the raw verdict is kept in the output.
8. **Copy fingerprint.** As defined in §5: answer = shown position + target moves + the last corruption offset the model saw, against an offset-matched null (the last offset of a randomly drawn other seed, 1,000 draws); also the share of G1 errors that are corruption-like (one coordinate, magnitude ≤ 5) in W0, W1 and W3.
9. **Replacement entries in the combiner.** A replacement model's result is accepted only if a model was replaced; Granite only after Olmo; the "at least 2 models including 1 non-Qwen" requirement is printed rather than enforced (the claim rule in §6 is enforced).
10. **Token counts in the dry run.** Qwen3-8B uses Qwen2.5's `tokenizer.json` (same vocabulary), Llama's counts are the Qwen count × 1.25 (its tokenizer is gated), Olmo and Granite use their own; the notebooks run the real check before generation. The render gate was also checked offline against the real Jinja chat templates of Qwen3, Qwen2.5, Olmo and Granite (Llama's is gated).
11. **One notebook per model**, no split; each model's worst-case wall-clock is in §4. Each notebook carries a COMMON_ID (identical in all five: the same frozen code) and its own BUILD_ID (COMMON_ID plus the model), both in its first cell and in its manifest; `analysis/combine_stage4.py` checks them against the notebooks.
12. **Session limits, resume and the context window (amendment A12).** The 11 h worst-case figure in §4 is a planning guide; the hard limit is Kaggle's 12 h session. If a session ends before a notebook finishes, the notebook is restarted in a new session and **resumes from finished files**: finished output files (arm files, pilot selections, sanity-gate file, manifest) are never regenerated or edited (a restart that reaches the same result leaves them byte-identical), and the resumed run uses the same frozen seeds and settings. A pilot setting whose prompts would exceed the context window (the overflow guard: the longest prompt of the pilot arm or of any main-run arm of that setting, plus 1,024 output tokens, above `max_model_len`) counts as **not qualifying**: nothing is generated for it, it is recorded under `skipped` in the pilot selection (with its longest prompt length, which the analysis re-checks), and the pilot moves on to the next setting in the frozen order, without crashing. If this skips every setting (all W settings, or all R values at the chosen K), the model is replaced under A4; if every W setting is skipped the model is replaced before it is loaded.

## Changes from DRAFT v0

- **A1.** The offset range ±1…5 on one coordinate is final; the open-question marker on it is removed.
- **A2.** Replacement list: Olmo-3-7B-Instruct, then granite-3.3-8b-instruct; new notebook `stage4_granite33_8b` with a pinned revision, thinking off, `date_string` pinned as for Llama and an extended render gate; vLLM 0.26.0 supports `GraniteForCausalLM` (Hub / source metadata only).
- **A3.** The GPU-hour table is in §4, with Granite.
- **A4.** The contagion arms use the K chosen by the W pilot; a model enters the main run only if both pilots find a qualifying setting, otherwise it is replaced; if the W pilot fails the F pilot is skipped.
- **A5.** Ceiling fallbacks: (3, 100) added last to the W pilot order, R = 80 added last to the F pilot order; the rule is unchanged.
- **A6.** Pilot n = 100 per setting (was 50), from the 816M block (large enough: 100,000 values, 200 used).
- **A7.** Parse rule: optionally ONE matched pair of parentheses around the two integers; "+", decimals, unmatched parentheses, extra numbers and any words remain parse failures.
- **A8.** Sanity gate: parse failures only (stated in §7).
- **A9.** New reported metric: the five-category breakdown of G1-wrong answers for W0, W1 and W3 (§5).
- **A10.** Claim counting: "general" additionally requires at least 1 non-Qwen model among the informative ones; enforced in code.
- **A11.** The implementation decisions are written into §8 so that the frozen text matches the code.
- **A12.** Session limits and resume: the 11 h figure is a planning guide, the hard limit is Kaggle's 12 h; an interrupted notebook is restarted and resumes from finished files, which are never regenerated or edited, with the same frozen seeds and settings; a pilot setting that would exceed the context window counts as not qualifying and the pilot moves on in the frozen order, and if every setting is skipped the model is replaced under A4 (§8, decision 12).

---

## FROZEN-ANALYSIS

SHA-256 of each file (CRLF normalised to LF). `analysis/analyze_stage4.py` and `analysis/combine_stage4.py` run `frozen_check()` before computing anything and refuse to run if any of these, or this file's text outside the table and the FROZEN-ANALYSIS line, differs, or if the Stage 3 / contagion / Stage 1c freeze they depend on does not verify.

<!-- FROZEN-TABLE-BEGIN -->
| file | SHA-256 |
|---|---|
| `analysis/analyze_stage4.py` | `2e2c9d86fa68ff8c35e007b86e73de6156fa2d8a0dc2cdffa369a449a658045f` |
| `analysis/combine_stage4.py` | `43b3a18a0ebcefd11f6cc5b12314ce2817040ca6cb95293d954ae54551225d7d` |
| `ec/stage4.py` | `4063457b7abef5e3c3053871d942c03b48e9fb2d3563f8a23d987a60c593e9e7` |
| `data/stage4_seeds.json` | `eb4f3da09ad9532a1109e0a6d8f521e1182b02ba7c590964fdbd6777cff46f7a` |
| `data/stage4_grid_template.txt` | `717c704e5ab9aa7f41575193839e37ebb5f6c42c7abc19f19467eb93a80038c2` |
| `notebooks/build_stage4_notebook.py` | `0dbe70572f05b865bdb5a7e448a59189d1d51fcd319edc0c7459173cc93f85df` |
| `ec/stage3.py` | `035725a137afe53d1a96aa54b2b2fce0e3404c1e3bc612336a7f696e51ae47ca` |
| `analysis/analyze_stage3.py` | `7b9a17a813dbcec8d3d43c8a2be553a1704308867739f2db2090fa117b3cdc27` |
| `ec/contagion.py` | `dd889eee747bac7966c8c6ade959522ed1efef1ecf8d2fe9f030e368bfb49581` |
| `ec/sinha.py` | `3d8ddedccb50f7aa069f3a237b50624ce917b0721801fbefb3b80eaf080dac8f` |
| `data/contagion_seeds.json` | `a86eb48445a8472f978d9956ca2ce793880af527a3ee48a4d7a9e6cf4d1acf34` |
| `data/stage3_seeds.json` | `54f96d9d68ca5cdea9c6ab129774245e47ccacadb9967fe13e2b38063970ede7` |
| `results/stage4_prereg.md (without the FROZEN-ANALYSIS line and the table between the FROZEN-TABLE markers)` | `772ea7490e47028e8254e7ae24e15f0caa69ad0f30dd31cf0577dca984f1d4aa` |
<!-- FROZEN-TABLE-END -->
FROZEN-ANALYSIS: {"frozen_at": "2026-12-05 11:11:01 +0530", "note": "SHA-256 (LF) of the Stage 4 analysis, combiner, builders, template, seeds and notebook builder, of the reused frozen Stage 3 / contagion / Sinha code and seeds, and of this prereg without the table and this line. Frozen before any Stage 4 generation.", "hashes": {"analysis/analyze_stage4.py": "2e2c9d86fa68ff8c35e007b86e73de6156fa2d8a0dc2cdffa369a449a658045f", "analysis/combine_stage4.py": "43b3a18a0ebcefd11f6cc5b12314ce2817040ca6cb95293d954ae54551225d7d", "ec/stage4.py": "4063457b7abef5e3c3053871d942c03b48e9fb2d3563f8a23d987a60c593e9e7", "data/stage4_seeds.json": "eb4f3da09ad9532a1109e0a6d8f521e1182b02ba7c590964fdbd6777cff46f7a", "data/stage4_grid_template.txt": "717c704e5ab9aa7f41575193839e37ebb5f6c42c7abc19f19467eb93a80038c2", "notebooks/build_stage4_notebook.py": "0dbe70572f05b865bdb5a7e448a59189d1d51fcd319edc0c7459173cc93f85df", "ec/stage3.py": "035725a137afe53d1a96aa54b2b2fce0e3404c1e3bc612336a7f696e51ae47ca", "analysis/analyze_stage3.py": "7b9a17a813dbcec8d3d43c8a2be553a1704308867739f2db2090fa117b3cdc27", "ec/contagion.py": "dd889eee747bac7966c8c6ade959522ed1efef1ecf8d2fe9f030e368bfb49581", "ec/sinha.py": "3d8ddedccb50f7aa069f3a237b50624ce917b0721801fbefb3b80eaf080dac8f", "data/contagion_seeds.json": "a86eb48445a8472f978d9956ca2ce793880af527a3ee48a4d7a9e6cf4d1acf34", "data/stage3_seeds.json": "54f96d9d68ca5cdea9c6ab129774245e47ccacadb9967fe13e2b38063970ede7", "results/stage4_prereg.md (without the FROZEN-ANALYSIS line and the table between the FROZEN-TABLE markers)": "772ea7490e47028e8254e7ae24e15f0caa69ad0f30dd31cf0577dca984f1d4aa"}}
