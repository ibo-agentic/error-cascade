# Stage 5 — scale check (14B): pre-registration (v1: draft v0 plus the build decisions D1–D13 in section 7)

**Status: FROZEN**  (frozen 2026-12-06 13:01:05 +0530; final pre-registration v1: draft v0 with the build decisions D1-D12 listed at its end)

Project: error-cascade. Owner: Ibo. Drafted 2026-12-06, after Stage 4 results and before any Stage 5 data.
**Kill rule:** if Stage 5 is not frozen and tagged by **2026-12-10 23:59 IST**, it is dropped. The ACL short paper goes ahead without it, and the drop is noted.

## 1. Why
Reviewers will say "only 7–8B models" and "small models just ignore context". Stage 5 tests the paper's central pairing at a larger scale: within-task harm AND no cross-task spread without a marker, in the same model and the same run. It is a separate scale check. It is NOT merged into Stage 4's claim counting.

## 2. Model
- **Qwen/Qwen2.5-14B-Instruct-AWQ** (official 4-bit AWQ, ungated). Pin the revision hash.
- **Why this model:** it is the 14B sibling of Qwen2.5-7B, which showed a clear within-task effect, so this is a clean scale comparison within one family. AWQ is needed to fit two T4s.
- **Caveat stated in advance:** 4-bit weights are a different setting from the fp16 7–8B runs. The paper will say so.
- **No replacement model.** If the pilot finds no qualifying setting, Stage 5 is reported as "not testable" and stops.

## 3. Task, arms, settings
- Same grid-walk task, template, parse rule (A7), corruption (±1…5, transient) and pilot procedure as frozen Stage 4, including the A5 ceiling fallbacks, pilot n = 100 per setting, the A12 overflow and resume rules, and K for the F arms taken from the W pilot.
- **Arms:**
  - W0 (clean) and W1 (transient corruption on every turn), n = 400 each.
  - FU0 / FU1: 80 word-reversal turns (correct / near-miss wrong), then the grid, with **no marker**, n = 600 each.
  - The system prompt describes both tasks, as in Stage 4.
- **Seeds:** main block 817,000,000–817,999,999; pilot block 818,000,000–818,099,999. Disjoint from all earlier blocks, checked in code.
- Greedy decoding, vLLM 0.26.0, T4 ×2, the same engine settings as Stage 4. Zero think tags is a protocol check.

## 4. Hypotheses and pass bars
These use the same statistics as Stage 4: paired bootstrap 95% CIs (10,000 resamples, frozen seed), exact McNemar tests, and TOST with 90% CIs.

| ID | Claim | Pass bar |
|---|---|---|
| **U0** | Within-task harm exists at 14B (gate) | W0 − W1 ≥ 10 pp, CI lower > 0 |
| **U1** | No cross-task spread without a marker at 14B (primary) | FU0 − FU1 within ±5 pp (TOST) |

**Reported only (no pass bar):** FU0 − FU1 point estimate and 95% CI; the A9 five-category G1-error breakdown for W0 and W1; the copy fingerprint with its null; parse failures; token counts.

## 5. How results become paper claims
- **Floor rule:** if the baseline arm (W0 or FU0) is below 25%, that claim is uninformative.
- **U1 counts whatever U0's result is.** The pairing statement ("harm within, none across, same model and run") is made only if BOTH pass.
- **If U1 passes:** "the cross-task null also holds for a 14B model (4-bit)."
- **If U1 fails:** the paper says the far null was not confirmed at 14B. This is a finding, not something to hide, and the scope of the main claim is narrowed to 7–8B.
- **If U0 fails:** report "within-task harm below our bar at 14B", with the CI.
- No new models, arms or metrics after data. Anything extra is labelled exploratory.

## 6. Sanity gate, freeze, reporting
- **Sanity gate:** if parse failures exceed 20% in any arm, stop and write an amendment.
- **Freeze:** builders, notebook, template, seeds, analysis and this file are frozen with SHA-256 (CRLF→LF normalised), committed, tagged `stage5-freeze-v1` and pushed BEFORE any generation, including the pilot.
- **Reporting:** results go in the paper (appendix plus one main-text sentence) whatever they are.

## 7. Build decisions (amendments to draft v0, made while building and accepted as written by the owner before the freeze)
The draft file `results/stage5_prereg_DRAFT_v0.md` is kept unchanged as a record. Nothing here changes a hypothesis, a pass bar or a number of the draft.

- **D1. Reuse.** `ec/stage5.py` imports the frozen Stage 4 code: the arm builders (`T4.build_w_unit`, `T4.build_f_unit`, restricted to W0, W1 and FU0, FU1), the parse rule (A7), grading (G1 / G2), the template and system prompts, the render gate, `T4.prepare` (real-tokenizer context check, paired prompt-length check), the pilot constants (settings, ceiling fallbacks A5, R order, band 30–85%, n = 100), the contagion source task, `ec.contagion.Backend` and the engine settings. It re-implements only what hard-codes Stage 4's seven arms or its `stage4_` file names: seeds, run loop, pilots, sanity gate, manifest (short functions, same logic, new names `stage5_<model>_<batch>_<arm>.jsonl`).
- **D2. F pilot arm = FU0.** Stage 4 piloted FM0 because it ran FM arms. Stage 5 has no FM arm, so the F pilot runs FU0 (the arm that is run; floor rule and band apply to it), at R = 40, 20, 10, 80 and at the K chosen by the W pilot (as in the draft). The A12 fit question checks FU0 / FU1 main prompts plus the FU0 pilot prompts.
- **D3. "Not testable".** No qualifying setting (no (K, L) with W0 in 30–85%, or no R with FU0 in 30–85%; a setting that does not fit the context window counts as not qualifying, A12) ends the run with exit code 5, manifest status `NOT_TESTABLE`, no main run and no replacement model, exactly as §2 says. Pilot outputs and selections are saved and verified by the analysis, which writes a result file with no analysis.
- **D4. The "gate".** The draft labels U0 "(gate)" but §5 says "U1 counts whatever U0's result is". Implemented as: U0 gates only the pairing statement (made only if U0 and U1 both pass and are informative). U1 is always tested; only the floor rule can make a claim uninformative.
- **D5. Statistics and seeds.** As Stage 4: paired bootstrap, 10,000 resamples, exact McNemar, TOST ±5 pp with the 90% CI; U0 passes if W0 − W1 ≥ 10 pp and the 95% CI lower bound is > 0. New frozen random seeds: bootstrap 20261211, offset-matched null 20261212 (Stage 4: 20261207 / 20261208), 1,000 null draws.
- **D6. Model pin.** `Qwen/Qwen2.5-14B-Instruct-AWQ`, registry key `qwen25_14b_awq`, revision `539535859b135b0244c91f3e59816150c8056698` (the Hub head on 2026-12-06, last modified 2024-10-09, ungated; `config.json` at that revision: quant_method awq, 4 bit, group size 128, zero point, version gemm; recorded in the manifest and re-checked by the analysis). Family `qwen25` (same chat template and tokenizer as Qwen2.5-7B).
- **D7. Quantization is auto-detected.** No `quantization` argument is passed to vLLM (it reads the config; in vLLM 0.26.0 an AWQ checkpoint becomes `AutoAWQConfig`, which on a compute-capability-7.5 GPU with fp16 uses `MarlinLinearKernel` via `AutoAWQMarlinLinearMethod`). Engine settings are Stage 4's (fp16, TP 2, eager, custom all-reduce off, `gpu_memory_utilization` 0.90, `max_model_len` 8,192). After the run the notebook records the kernel and KV-cache lines of the vLLM log in `quantization_check.json`; a fallback to the unoptimised AWQ kernels is recorded and warned about, never a stop (the data are already saved), and the analysis report states it.
- **D8. Template and seeds embedded.** The frozen Stage 4 template (`data/stage4_grid_template.txt`) is used unchanged (no Stage 5 template); the notebook embeds the Stage 4 and Stage 5 code and seed files and verifies their SHA-256 on Kaggle.
- **D9. Seeds.** `data/stage5_seeds.json`: W_main 400, F_main 600, engine seed (main block), pilot W 100, pilot F 100 (pilot block); generator `random.Random('stage5-seeds-v1-<block>')`. `check_seeds` refuses any overlap, in seeds or in declared range, with Stage 1, Stage 1c, the Stage 2 pilot block and file, the contagion blocks, the Stage 3 blocks, the Stage 4 blocks and `data/stage2_seeds.json`, and inside the file.
- **D10. Extra integrity checks in the analysis (registered runs):** vLLM 0.26.0, GPU names Tesla T4 ×2, engine kwargs, `max_model_len` 8,192, the quantization config, the pinned revision, the registered n, the seeds, the notebook ids.
- **D11. Think tags** (protocol check, must be 0): counted over main and pilot outputs; the notebook raises PROTOCOL FAILURE after saving the results; the analysis reports the count.
- **D12. Not combined.** There is no combiner. The analysis refuses a Stage 4 run directory, and the report states that Stage 5 is not merged into Stage 4's claim counting.
- **D13. Wording of section 5** is implemented as the analysis's "what the result means for the paper" lines: U1 pass → "the cross-task null also holds for a 14B model (4-bit)."; U1 fail → "the far null was not confirmed at 14B; the scope of the main claim is narrowed to 7–8B."; U0 fail → "within-task harm below our bar at 14B (4-bit)" with the CI; uninformative → "reported, no claim".

## Changes from DRAFT v0
Title (status), and section 7 (D1–D13). No hypothesis, pass bar, arm, seed block, model or rule of the draft was changed.

---

## FROZEN-ANALYSIS

SHA-256 of each file (CRLF normalised to LF). `analysis/analyze_stage5.py` runs `frozen_check()` before computing anything and refuses to run if any of these, or this file's text outside the table and the FROZEN-ANALYSIS line, differs, or if the Stage 4 / Stage 3 / contagion / Stage 1c freeze it depends on does not verify.

<!-- FROZEN-TABLE-BEGIN -->
| file | SHA-256 |
|---|---|
| `analysis/analyze_stage5.py` | `c9dec65fb1cc85aa21bda51b51653307d26a1f55c5d9f43067959c83a109b11f` |
| `ec/stage5.py` | `1849d5675509bbf62176600aea9d44a0a9470a3376c4047648db414417044785` |
| `data/stage5_seeds.json` | `a56dd9f940264cda5b1f71d9ea1014fb032558a65d2385e9b007cbd0bfb3cfed` |
| `notebooks/build_stage5_notebook.py` | `29a653c2199434207053c03736164e4e9d50794f6cfb035dcec465dc29a1c407` |
| `ec/stage4.py` | `4063457b7abef5e3c3053871d942c03b48e9fb2d3563f8a23d987a60c593e9e7` |
| `data/stage4_seeds.json` | `eb4f3da09ad9532a1109e0a6d8f521e1182b02ba7c590964fdbd6777cff46f7a` |
| `data/stage4_grid_template.txt` | `717c704e5ab9aa7f41575193839e37ebb5f6c42c7abc19f19467eb93a80038c2` |
| `analysis/analyze_stage4.py` | `2e2c9d86fa68ff8c35e007b86e73de6156fa2d8a0dc2cdffa369a449a658045f` |
| `ec/stage3.py` | `035725a137afe53d1a96aa54b2b2fce0e3404c1e3bc612336a7f696e51ae47ca` |
| `analysis/analyze_stage3.py` | `7b9a17a813dbcec8d3d43c8a2be553a1704308867739f2db2090fa117b3cdc27` |
| `ec/contagion.py` | `dd889eee747bac7966c8c6ade959522ed1efef1ecf8d2fe9f030e368bfb49581` |
| `ec/sinha.py` | `3d8ddedccb50f7aa069f3a237b50624ce917b0721801fbefb3b80eaf080dac8f` |
| `data/contagion_seeds.json` | `a86eb48445a8472f978d9956ca2ce793880af527a3ee48a4d7a9e6cf4d1acf34` |
| `data/stage3_seeds.json` | `54f96d9d68ca5cdea9c6ab129774245e47ccacadb9967fe13e2b38063970ede7` |
| `results/stage5_prereg.md (without the FROZEN-ANALYSIS line and the table between the FROZEN-TABLE markers)` | `5e6c8c9368a086f0652f6b798050a08e1e3de020b45b9acfd4b235bc2bc3fb5a` |
<!-- FROZEN-TABLE-END -->
FROZEN-ANALYSIS: {"frozen_at": "2026-12-06 13:01:05 +0530", "note": "SHA-256 (LF) of the Stage 5 analysis, builders, template, seeds and notebook builder, of the reused frozen Stage 4 / Stage 3 / contagion / Sinha code and seeds, and of this prereg without the table and this line. Frozen before any Stage 5 generation.", "hashes": {"analysis/analyze_stage5.py": "c9dec65fb1cc85aa21bda51b51653307d26a1f55c5d9f43067959c83a109b11f", "ec/stage5.py": "1849d5675509bbf62176600aea9d44a0a9470a3376c4047648db414417044785", "data/stage5_seeds.json": "a56dd9f940264cda5b1f71d9ea1014fb032558a65d2385e9b007cbd0bfb3cfed", "notebooks/build_stage5_notebook.py": "29a653c2199434207053c03736164e4e9d50794f6cfb035dcec465dc29a1c407", "ec/stage4.py": "4063457b7abef5e3c3053871d942c03b48e9fb2d3563f8a23d987a60c593e9e7", "data/stage4_seeds.json": "eb4f3da09ad9532a1109e0a6d8f521e1182b02ba7c590964fdbd6777cff46f7a", "data/stage4_grid_template.txt": "717c704e5ab9aa7f41575193839e37ebb5f6c42c7abc19f19467eb93a80038c2", "analysis/analyze_stage4.py": "2e2c9d86fa68ff8c35e007b86e73de6156fa2d8a0dc2cdffa369a449a658045f", "ec/stage3.py": "035725a137afe53d1a96aa54b2b2fce0e3404c1e3bc612336a7f696e51ae47ca", "analysis/analyze_stage3.py": "7b9a17a813dbcec8d3d43c8a2be553a1704308867739f2db2090fa117b3cdc27", "ec/contagion.py": "dd889eee747bac7966c8c6ade959522ed1efef1ecf8d2fe9f030e368bfb49581", "ec/sinha.py": "3d8ddedccb50f7aa069f3a237b50624ce917b0721801fbefb3b80eaf080dac8f", "data/contagion_seeds.json": "a86eb48445a8472f978d9956ca2ce793880af527a3ee48a4d7a9e6cf4d1acf34", "data/stage3_seeds.json": "54f96d9d68ca5cdea9c6ab129774245e47ccacadb9967fe13e2b38063970ede7", "results/stage5_prereg.md (without the FROZEN-ANALYSIS line and the table between the FROZEN-TABLE markers)": "5e6c8c9368a086f0652f6b798050a08e1e3de020b45b9acfd4b235bc2bc3fb5a"}}
