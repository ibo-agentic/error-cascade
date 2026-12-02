# Stage 3 — confirmatory pre-registration for the TMLR paper (FROZEN v1)

## Decisions confirmed by Ibo (2026-12-02, before any Stage 3 data)

1. **Three models, all required:** Qwen3-8B; **Llama-3.1-8B-Instruct** (if no teammate has Llama access, **allenai/Olmo-3-7B-Instruct** is the pre-registered fallback and takes its place); **Qwen2.5-7B-Instruct** (no longer optional).
2. **Strict claim rule (§6):** a claim is stated as general only if it passes in **all** models where it was testable; otherwise it is stated per model, with the failures shown.
3. **Decoding: greedy** for every model.


**Status: FROZEN**  (frozen 2026-12-02 15:46:08 +0530; the spec below is the draft v0 text with the confirmed-decisions block, the implementation notes and the pre-data amendments (v1) of section 8)

Project: error-cascade · Owner: Ibo · Drafted 2026-12-02, before any Stage 3 data.
Working title: **"What self-conditioning is not: copying, rule imitation, global state and fact interference in long-horizon execution."**

## 1. Why this run exists

Our exploratory analyses (E1–E8) are post-hoc subgroup cuts of data from one model. This stage turns each one into a **designed condition**, on fresh seeds and on 2–3 models. Two frozen results are already in hand and are not rerun for Qwen3-8B claims: the Stage 1c replication and the contagion test (tag `contagion-freeze-v1`).

## 2. Models (one per teammate account)

| Model | Role |
|---|---|
| Qwen3-8B (fp16, thinking off) | Fresh-seed replication of our own results |
| Llama-3.1-8B-Instruct (if a teammate's HF token has the license), else allenai/Olmo-3-7B-Instruct (the pre-registered fallback) | Non-Qwen family (required) |
| Qwen2.5-7B-Instruct | Third model (required) |

- **Decoding:** greedy, prompts paired by seed (as in the contagion test, where H0 passed under greedy).
- **Settings:** vLLM with `disable_custom_all_reduce=True` and `enforce_eager=True`. Zero think tags is a protocol check for Qwen3.

## 3. Automatic headroom pilot (inside the notebook, throw-away seeds)

- **Task A:** history length L tried in order 100, 75, 50. Pick the first L where clean (A0) accuracy is within 30–85%.
- **Contagion arms:** running-sum length R tried in order 20, 40, 10. Pick the first R where both F0 and Nout0 are within 30–85%.
- **If nothing qualifies:** pick the closest setting and flag "headroom marginal".
- **Records:** the chosen L and R go in the manifest. Pilot outputs never enter the analysis.

## 4. Conditions (per model)

**Task A: Sinha running sum.** Target turn is L+1, graded with G1 (relative to the shown total), as in Stage 1c.

| Arm | History | n | Tests |
|---|---|---|---|
| A0 | Clean | 400 | baseline |
| A1 | Transient noise p = 1.0, all turns | 400 | positive control |
| A2 | Transient p = 0.5 | 400 | dose (reported) |
| A3 | Transient p = 1.0 on turns 1…L−5; last 5 totals clean | 400 | "density, not the last total" |
| A0u | Clean; target key forced to not appear in turns 1…L | 400 | baseline for unseen key |
| A1u | p = 1.0; target key forced unseen | 400 | "not taught facts" |

Pairing: A0, A1, A2 and A3 share keys per seed. A0u and A1u share keys per seed; their key sequences are drawn with the target key excluded.

**Contagion arms** (frozen contagion design: 80 source turns, then R running-sum turns, target at step R+1):

| Arm | Source turns | n | Tests |
|---|---|---|---|
| F0 / F1 | Word reversal, correct / wrong | 600 each | far-contagion null replicates |
| Nin0 / Nin1 | Value lookup, correct / wrong; target word forced AMONG the source words and NOT in running-sum turns | 400 each | cache effect, and loss vs copy |
| Nout0 / Nout1 | Value lookup, correct / wrong; target word forced NOT among source words and NOT in running-sum turns | 400 each | no-cache control |

Pairing within each pair is exact: same words, keys and target, with only correctness changed.

**Budget:** 5,200 prompts per model (plus the pilots). The estimate script (`analysis/stage3_gpu_estimate.py`) prints the per-model figures: about 10 GPU-hours (about 5 h wall-clock) in the typical case, with a worst case and a flag for any model whose worst case would exceed 11 h wall-clock (the Kaggle session limit is 12 h).

## 5. Hypotheses and pass bars (per model)

All differences are paired, with 95% paired-bootstrap CIs (10,000 resamples, frozen seed) and exact McNemar tests. TOST uses 90% CIs.

| ID | Claim | Pass bar |
|---|---|---|
| **S0** | Sinha's effect exists (gate) | A0 − A1 ≥ 10 pp, CI lower > 0 |
| **S1** | Clean recent totals don't remove the drop | A0 − A3 ≥ 5 pp, CI lower > 0 |
| **S1b** | …and barely reduce it (secondary) | A3 − A1 within ±5 pp (TOST) |
| **S2** | The drop exists for never-seen target keys | A0u − A1u ≥ 5 pp, CI lower > 0 |
| **S3** | Far contagion is null | F0 − F1 within ±5 pp (TOST) |
| **S4** | Correct own history works as a cache | Nin0 − Nout0 ≥ 10 pp, CI lower > 0 |
| **S5** | Wrong history removes the cache | Nin0 − Nin1 ≥ 10 pp, CI lower > 0 |
| **S6** | …with no effect when there is no cache | Nout0 − Nout1 within ±5 pp (TOST) |

**Reported, no pass bar:**
- copy fingerprint in Nin1 (answer = running total + the wrong value shown for the target word) vs an offset-matched null
- A2 dose point
- error-offset shapes
- parse failures
- token counts

## 6. How results become paper claims

- **Gate:** if S0 fails for a model, its S1/S2 are uninformative for that model (reported, no claim). Its S3–S6 still count.
- **Claim counting:** each claim is stated as general only if it passes in **all** models where it was testable. Otherwise it is stated per model, with the failures shown.
- **If S0 fails in every non-Qwen model:** the paper says the self-conditioning effect itself is Qwen-specific in our setup. That is a finding to report, not hide.
- **No new conditions, models or metrics after data.** Anything extra is labeled exploratory.

## 7. Seeds, freeze, reporting

- **Seeds:** a new block, 813,000,000–813,999,999 (pilot 814,000,000–814,099,999). Disjoint from every earlier block, and checked in code.
- **Freeze:** analysis code, builders, templates, seeds and this file are frozen with SHA-256. They are committed, tagged `stage3-freeze-v1` and pushed **before** any run.
- **Runs:** each model runs on its own teammate's account from its own generated notebook (`notebooks/stage3_<model>.ipynb`, the model fixed inside, nothing to edit on Kaggle; OLMo runs as two notebooks, `stage3_olmo3_7b_partA.ipynb` and `stage3_olmo3_7b_partB.ipynb`, see the amendments in section 8), and an outputs zip is committed as evidence. Every notebook carries a COMMON_ID (identical in all of them: the same frozen code) and its own BUILD_ID (COMMON_ID + the model); both are in the first cell and in the run manifest, and `analysis/combine_stage3.py` refuses results whose ids do not match the notebooks or each other.

---

## 8. Implementation notes (fixed at build time, before any Stage 3 data)

The spec above leaves these points open; they are fixed here, in code (`ec/stage3.py`, `analysis/analyze_stage3.py`, `analysis/combine_stage3.py`) and in the tests.

1. **How A3 is built.** Sinha's `add_noise_to_ground_truth(noise_level=10, err_probability=1.0)` runs over the A3 histories with the **same seeded random stream as A1** (so A3's noise on turns 1..L−5 is draw-for-draw A1's, and A3 differs from A1 only in the last five turns). The shown totals of steps L−5..L (turns L−4..L, and the target step's own total) are then **reset to the true running totals**: turns L−4..L are clean, the target is graded by G1 against the clean total of turn L. Noise draws include zero (about 1 in 21), as in Sinha's code, so about 95% of the noisy turns carry a non-zero error. The analysis report states this.
2. **Forced-unseen keys (A0u, A1u).** The target key is drawn first (`random.Random("stage3-target-<seed>")`); the L history keys are drawn with Sinha's `generate_rollout_instance` on the dictionary **without** the target key; the target key is appended as turn L+1. A0u and A1u share keys per seed; they use their own seeds and are not paired with A0..A3.
3. **Nin / Nout.** Built with the frozen contagion builders (`ec.contagion.make_sample`, `build_arms`, `fn_messages`, `assert_pairing`, unchanged). The constraint is met by **rejection on a fixed, ordered seed pool**: for the chosen R, the first 400 seeds of the pool whose target word (the key at running-sum step R+1) is not among the R running-sum keys and is (Nin) / is not (Nout) among the 80 source words. Nin and Nout therefore use different seeds, so **S4 (Nin0 − Nout0) is an unpaired comparison**: independent bootstrap of each arm and Fisher's exact test (instead of McNemar). All other tests are paired by seed.
4. **Pilot sizes.** 50 seeds per pilot arm (A0 at each L; F0 and Nout0 at each R), early stop at the first qualifying setting, band 30–85% inclusive, ties to the earlier setting, closest setting flagged "headroom marginal" otherwise. The pilot runs inside the same process and model load as the main run.
5. **Gate scope.** S1, S1b and S2 are gated by S0 (uninformative for a model whose S0 fails; the raw verdict is kept in the output). S0 and S3–S6 are always testable.
6. **Claim counting.** "General" requires the claim to pass in every model where it was testable **and** to be testable in at least two models; a claim testable and passing in only one model is stated per model. A claim no model could test is "not testable". Qwen3 and Qwen2.5 are the Qwen family; the "Qwen-specific" statement applies when S0 fails in every Llama / Olmo model.
7. **Ids.** COMMON_ID (same frozen code in all four notebooks) and a per-model BUILD_ID, see §7. The spec's "same BUILD_ID" is read as the same frozen code (COMMON_ID); each notebook still has its own BUILD_ID.
8. **Checks before generation.** Every prompt of every arm is tokenized with the real tokenizer through the model's own chat template (Qwen3 with `enable_thinking=False`; Llama with the date pinned) at the longest candidate settings (L = 100, R = 40); a render gate (system prompt verbatim, every message present in order, family-specific checks) and the 1% paired-arm length check (A0 vs A1 / A2 / A3, A0u vs A1u, F0 vs F1, Nin0 vs Nin1, Nout0 vs Nout1) apply; an overflow of `max_model_len` 8192 (prompt + 1024 output tokens) aborts the run before the model is started.
9. **Model revisions** (the Hub head on 2026-12-02): Qwen3-8B `b968826d9c46dd6066d109eabc6255188de91218`, Llama-3.1-8B-Instruct `0e9e39f249a16976918f6564b8830bc894c89659`, Olmo-3-7B-Instruct `6e5971d9eba42665f5bd5a0fcf047f299ce1dccc`, Qwen2.5-7B-Instruct `a09a35458c702b33eeacc393d103063234e8bc28`.
10. **Think tags** are a protocol check (failure) for Qwen3 only; for the other models they are counted and reported.
11. **Seed pools** for the Nin / Nout rejection (3,000 candidates each, 400 for the pilot) and the other seed lists are in `data/stage3_seeds.json`; the code checks that the file is disjoint from Stage 1, Stage 1c, the Stage 2 pilot block, the contagion blocks and `data/stage2_seeds.json` if present.

### Amendments before any data (v1)

Made on 2026-12-02, before any Stage 3 data existed. They add to the items above; nothing else in the design changes (same seeds, arms and n).

12. **Sanity gate (all models).** After the headroom pilot and before any main-run generation, the run **aborts with a "SANITY GATE FAILED" message** if (a) the parse-failure rate (outputs without an integer answer in `<answer>` tags) in **any pilot arm** is **above 20%**, or (b) A0 G1 accuracy is **below 5% at every L tried** (check (b) applies to a run that has the L pilot). The pilot outputs are saved, the gate result is written to `headroom_pilot/sanity_gate.json` and to the run manifest (`status` = `SANITY_GATE_FAILED`, no main arm files); a passing run records the gate result in its manifest, and the analysis recomputes the gate from the saved pilot files and refuses a manifest whose result differs. The analysis refuses a manifest with status `SANITY_GATE_FAILED`. The gate checks that the model, chat template and output format work at all; it is not a result and not a pass bar.
13. **OLMo runs as two notebooks.** `stage3_olmo3_7b_partA.ipynb`: pilot over L on A0, then arms A0, A1, A2, A3, A0u, A1u. `stage3_olmo3_7b_partB.ipynb`: pilot over R on F0 and Nout0, then arms F0, F1, Nin0, Nin1, Nout0, Nout1. Each part has its own BUILD_ID and both carry the same COMMON_ID; seeds, arms, n, the pilot rules and the sanity gate (each part applies the checks that its pilot allows) are those of the single notebook, which no longer exists. `analysis/analyze_stage3.py` accepts OLMo as **one complete run** or as **exactly one part A plus one part B** (two run directories) of the same model, revision, seeds file and COMMON_ID with different BUILD_IDs, verifies each part on its own and merges the records; it refuses a lone part, two parts of the same kind, mixed models, mismatching COMMON_IDs and any other combination. `analysis/combine_stage3.py` accepts an OLMo result with `build_ids` = {A, B} (each checked against its notebook) or a single-run OLMo result (its BUILD_ID recomputed from the builder), and refuses anything else. Only OLMo may be split.

---

## 9. FROZEN-ANALYSIS

SHA-256 of each file (CRLF normalised to LF). `analysis/analyze_stage3.py` and `analysis/combine_stage3.py` run `frozen_check()` before computing anything and refuse to run if any of these, or this file's text outside the table and the FROZEN-ANALYSIS line, differs, or if the Stage 1c / contagion freeze they depend on does not verify.

<!-- FROZEN-TABLE-BEGIN -->
| file | SHA-256 |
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
<!-- FROZEN-TABLE-END -->
FROZEN-ANALYSIS: {"frozen_at": "2026-12-02 15:46:08 +0530", "note": "SHA-256 (LF) of the Stage 3 analysis, combiner, builders, seeds and notebook builder, of the reused frozen contagion / Sinha code, templates and seeds, and of this prereg without the table and this line. Frozen before any Stage 3 data.", "hashes": {"analysis/analyze_stage3.py": "7b9a17a813dbcec8d3d43c8a2be553a1704308867739f2db2090fa117b3cdc27", "analysis/combine_stage3.py": "8cc784b35a04406b8c51d389238118501e84303821fbbd127fddbd640568a94e", "ec/stage3.py": "035725a137afe53d1a96aa54b2b2fce0e3404c1e3bc612336a7f696e51ae47ca", "data/stage3_seeds.json": "54f96d9d68ca5cdea9c6ab129774245e47ccacadb9967fe13e2b38063970ede7", "notebooks/build_stage3_notebook.py": "e6f8f4a26e2564ab51c450e181511b76c815e9439154e03ae2b57ff381cb7c38", "ec/contagion.py": "dd889eee747bac7966c8c6ade959522ed1efef1ecf8d2fe9f030e368bfb49581", "ec/sinha.py": "3d8ddedccb50f7aa069f3a237b50624ce917b0721801fbefb3b80eaf080dac8f", "data/contagion_switch_template.txt": "dc29f5429ada0b89a283cf9471153a339e5a9ca1883be8d6301ac8b0978adb4f", "data/contagion_S1_template.txt": "869ac39f985ffb1b767c9dd1104a1ca26c99f7995b961c01402877441f12095f", "data/contagion_S2_template.txt": "6635a10d03a56b457676e06d499718ca5437a46762e269d75a04a41fd3dff45b", "data/contagion_seeds.json": "a86eb48445a8472f978d9956ca2ce793880af527a3ee48a4d7a9e6cf4d1acf34", "results/stage3_prereg.md (without the FROZEN-ANALYSIS line and the table between the FROZEN-TABLE markers)": "2921c64a8fdeca7a740bc6c44fd79b96c8560487d43fe0eb95726e46299c09be"}}
