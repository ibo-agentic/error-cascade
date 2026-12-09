# Data check before paper writing: 2026-12-10

Read-only verification pass on `main` @ `81bca4b`. No GPU job, model inference or new experiment was run. All re-runs wrote to a scratch folder outside the repo (`C:\Users\Ibo\AppData\Local\Temp\claude\s\551937317104\scratchpad\`). Nothing was committed or pushed.

## SUMMARY

**Total: 73 checks: 71 PASS, 2 FAIL, 0 CANNOT CHECK.** pytest: 81 passed, 1 failed, 1 collection error; both are the expected ones (section 7.3).

FAIL items and what they change in the paper:

1. **1.2 Unpushed commits.** Local `main` is 2 commits ahead of `origin/main`: `8e97541` and `81bca4b`. These hold all of the pooled-null work, the thinking check, both forest figures and the caption. *Paper impact:* any link or commit hash that points to these exploratory results will not resolve on GitHub until they are pushed. Push before the paper cites them.
2. **5.31 "Recovery with last-5 clean: running sum much lower".** This holds for Qwen2.5-7B only: running sum R = 0.153 vs grid R = 0.532. For Qwen3-8B, running sum R = 0.270 vs grid R = 0.323, which is not much lower, and both CIs include 0 and the T0/S0 gates failed. For Llama-3.1-8B, running sum R = 0.750 (CI [-0.33, 2.51], clean A0 12.2%, below floor). *Paper impact:* restrict the sentence to Qwen2.5-7B, or say "lower for Qwen2.5-7B; not informative for the other two models".

Notes that are not FAILs but should be fixed or kept in mind while writing:

* **Process incident during this check (fixed).** `tools/freeze_contagion.py` and `tools/freeze_stage3.py` have **no `--verify` mode**. Unlike the Stage 4/5 tools they ignore the flag and re-freeze. Running them with `--verify` rewrote the `frozen_at` timestamp and self-hash in `results/contagion_prereg.md` and `results/stage3_prereg.md`. Both files were restored at once with `git checkout --`, and they now match the committed blobs exactly (`205ebd1…`, `947eb10…`). No content other than the timestamp and self-hash had changed. The freezes were then verified read-only through `frozen_check()` (section 2). Suggestion: add a `--verify` guard to those two tools.
* **Rounding convention (3 values).** The stored values are exactly x.x5, and the frozen reports print them with Python's round-half-even, while the expected list uses round-half-up: S0 Qwen3 harm 9.25 (report "+9.2", expected "+9.3"); T0 Llama CI low 10.25 (report "10.2", expected "10.3"); U0 CI high 12.25 (report "12.2", expected "12.3"). The expected accuracies (55.25→55.2, 48.25→48.2, 33.25→33.2) follow half-even, so the expected list mixes both rules. Pick one rule for the paper. The values themselves match exactly.
* **Contagion far-null verdict naming.** In `results/contagion_results.md` H1 (far contagion *exists*) is **FAIL**, and the far-*null* test is **E1 (TOST ±5) PASS**. Cite E1, not H1, as the "PASS".
* **Floor rule scope.** The 25% floor is a Stage 4/5 rule. Stage 3 S3 PASS verdicts for Qwen3 (clean 22.7%) and Llama (clean 8.5%) were frozen without a floor. Under the floor they are uninformative, which is why the 9-row pool drops them.
* **`ec/stage4.py:418`** is `class Renderer(T3.Renderer):`. It does not itself contain `enable_thinking`; it inherits `{"enable_thinking": False}` from `ec/stage3.py:307`, and only Granite overrides `kw`. Cite it as inheritance.
* **MDE range.** "1.6–2.8 pp" is right for the 9 floor-passing rows with a defined exact MDE. Llama T2/T3 have no exact MDE ("not reachable": 5 and 7 discordant pairs; normal approx. 1.04/1.23 pp). The below-floor Qwen3 S3 row is 3.05 pp.
* **"Strict copy share"** is not a term in the repo files. The quoted ranges match the **total-form copy share of the wrong-arm G1 errors, across repeat-count bins 1/2/3+** in `results/exploratory/acl_checks.md`. Define the term in the paper.
* **"A9 W1 copy fingerprint"** has two versions in the reports. The headline fingerprint gives 3.7–4.2% vs null 3.1–3.8%. The A9 category (c) gives 3.3–4.2% vs null 3.0–3.5%; Qwen3 category (c) is 3.3%, equal to its null. Both support "~4% vs ~3–4% null". Say which one the paper uses.

---

## 1. Git state

Commands: `git status`, `git log --oneline -10`, `git branch -vv`, `git rev-list --left-right --count origin/main...main`, `git status --porcelain --ignored`, `git rev-list -n1 <tag>`.

| # | check | verdict | evidence |
|---|---|---|---|
| 1.1 | No uncommitted or untracked files | PASS | `git status`: "nothing to commit, working tree clean". `--ignored` lists only `.venv/`, `__pycache__/` dirs, `runs/paper_code_d95e009/` and `runs/stage{3,4,5}/*/extracted/`. Nothing untracked under results/, results/exploratory/, analysis/exploratory/, tests/. |
| 1.2 | Branch pushed | **FAIL** | `main 81bca4b [origin/main: ahead 2]`; `rev-list --left-right --count origin/main...main` = `0 2`. Unpushed: `8e97541` (pooled_null.py, pooled_null.json/.md, relatedness_forest.png/.svg, thinking_check.md, tests/test_pooled_null.py) and `81bca4b` (pooled_null.py, pooled_null.json/.md, cache_loss_forest.png/.svg, relatedness_forest.png/.svg (new), relatedness_forest_v1.png/.svg, relatedness_forest_caption.md, tests/test_pooled_null.py). origin/main last commit: 2026-12-06. |
| 1.3 | tag contagion-freeze-v1 | PASS | → `a3e1879782e6db5e0730a0e046f7f067f87a98df` (no expected value given) |
| 1.4 | tag stage3-freeze-v1 | PASS | → `bdcb0542d8ba0c28244ee6df46f6596eb7bcd123` (= commit "Stage 3 v1: frozen prereg …", no expected value given) |
| 1.5 | tag stage4-freeze-v1 = a6f9b05 | PASS | → `a6f9b050d2ae8f8d9d51d5f471ab93e03b3e0266` |
| 1.6 | tag stage5-freeze-v1 = c515b98 | PASS | → `c515b984fa3f0e3835902efa89239d54c4988d08` |

`git log --oneline -10`: 81bca4b, 8e97541, b2423a9, c515b98, f089773, e2f05ee, a6f9b05, 022865e, 7204e66, bdcb054. The prereg files are unchanged between each freeze tag and HEAD (`git diff --stat <tag> HEAD -- results/<x>_prereg.md` empty for all four).

## 2. Freeze hashes

Method: (a) each analysis module's own read-only `frozen_check()` (`analyze_stage1c.py`, `analysis/analyze_{contagion,stage3,stage4,stage5}.py`), which recomputes SHA-256 after CRLF→LF and compares with the `FROZEN-ANALYSIS:` JSON line; (b) an independent re-hash of every listed file with `sha256(bytes.replace(b"\r\n", b"\n"))`, plus a check that the md hash table equals the JSON line; (c) `tools/freeze_stage4.py --verify` and `tools/freeze_stage5.py --verify` (real verify-only modes). Script: scratchpad `hashcheck.py`.

| # | freeze | verdict | evidence |
|---|---|---|---|
| 2.1 | Stage 1c (`results/stage1c_prereg.md`, frozen 2026-12-01 16:48:20) | PASS | frozen_check problems = []; 2/2 files re-hash OK; prereg body hash checked by frozen_check |
| 2.2 | Contagion (frozen 2026-12-02 09:07:33) | PASS | problems = []; 7/7 files OK; table (8 rows) == JSON line |
| 2.3 | Stage 3 (frozen 2026-12-02 15:46:08) | PASS | problems = []; 11/11 files OK; table (12 rows) == JSON line |
| 2.4 | Stage 4 (frozen 2026-12-05 11:11:01) | PASS | problems = []; 12/12 files OK; table (13) == line; `freeze_stage4.py --verify`: "clean … 5 notebooks == builder output" |
| 2.5 | Stage 5 (frozen 2026-12-06 13:01:05) | PASS | problems = []; 14/14 files OK; table (15) == line; `freeze_stage5.py --verify`: "clean … 1 notebooks == builder output" |
| 2.6 | Stage 4 COMMON_ID starts 88841d0b | PASS | `COMMON_ID: 88841d0b0eefa3a30fd19e4d7cab4a7bb1d096eca3598694ece0f09cbb809d15` |
| 2.7 | Stage 5 COMMON_ID starts 98cb92d8 | PASS | `COMMON_ID: 98cb92d806f0b9afaece792994dd7118a3eba724d27031ca0f6976650a311cf3` |
| 2.8 | Stage 5 BUILD_ID starts b4e2d90a | PASS | `stage5_qwen25_14b_awq.ipynb BUILD_ID b4e2d90a50d0692f362c26b141bb24f15b14c7a879c41e5bf4f404af3c4f21b0` |
| 2.9 | Raw data: ignored `runs/stage{3,4,5}/*/extracted/` == tracked `raw_output.zip` | PASS | all 7 zips: 361/361 files byte-identical, 0 missing (contagion raw outputs are tracked directly) |

Amendments: every amendment (v1 sections, D1–D12 build decisions, A9) is inside the frozen prereg files, which are covered by the body hash. No separate amendment files exist.

See the incident note in the summary: `freeze_contagion.py` / `freeze_stage3.py` re-freeze when called with `--verify`. Their output was reverted to the committed bytes, and 2.2/2.3 were verified through `frozen_check()` afterwards.

## 3. Frozen-claim reproduction (Step 0)

Script: **`analysis/exploratory/pooled_null.py`**, function `reproduce()` (line 178, "Step 0: reproduction"). `results/exploratory/pooled_null.md:5` says "Step 0 reproduced: all 25 frozen claims…". No separate Step 0 script exists: `grep -i "step 0|frozen claims"` finds only pooled_null.py/.md, README.md:258 (unrelated) and tests/test_scoring_vs_paper.py (unrelated).

Re-run (CPU, ~4 min) through a wrapper (scratchpad `run_pooled.py`) that points `OUT` and the three writer functions (`make_figure_main`, `make_figure_appendix`, `thinking_check`) to the scratchpad. The frozen analyses were re-run on the raw outputs: 8 sources loaded, 0 integrity problems. A before/after SHA-256 snapshot of results/, analysis/, tests/, ec/ showed no change.

| # | check | verdict | evidence |
|---|---|---|---|
| 3.1 | 25 frozen claims reproduce | PASS | `reproduction ok: True checks: 25 mismatches: 0`; **max abs difference 0.0** (HARM, both CI ends, both accuracies) for all 25 |

## 4. Pooled null (exploratory)

Source: re-run output (scratchpad `pooled_out/pooled_null.json`), which is **byte-identical** to `results/exploratory/pooled_null.json`. Paths below are in that JSON. "Cautious" = `cluster.model_t` (t interval across model means).

| # | claim | expected | found | verdict |
|---|---|---|---|---|
| 4.1 | 11-row RE (`sensitivity_no_floor.pools.all.meta.random`) | -0.30 [-0.75, +0.16] | -0.296 [-0.75, +0.16], k = 11, 4 models, I² 33.6% | PASS |
| 4.2 | 11-row cautious | [-1.41, +0.76] | mean -0.33, 95% [-1.41, +0.76] (90% [-1.13, +0.48]) | PASS |
| 4.3 | 11-row passes TOST ±2/±3/±4/±5 | all pass | RE 90% CI [-0.68, +0.09]: margins_pass 2/3/4/5 all True; cautious 90% CI [-1.13, +0.48] also inside ±2 | PASS |
| 4.4 | 9-row floor RE (`pools.all`) | -0.33 [-0.84, +0.18] | -0.331 [-0.84, +0.18], k = 9, I² 38.6% | PASS |
| 4.5 | 9-row cautious | [-1.32, +0.73] | 95% [-1.32, +0.73] | PASS |
| 4.6 | Marked-only (3 models) cautious: fails ±2, passes ±3 | fail ±2 / pass ±3 | floor: 90% [-2.20, +1.42] (2 df), md:188 "✗ ✓ ✓ ✓"; no-floor: 90% [-2.24, +1.13], same pattern | PASS |
| 4.7 | Unmarked 4 rows | -0.38 [-0.95, +0.18], I² 0% | -0.3849 [-0.954, +0.184], I² 0.000 (same with and without floor) | PASS |
| 4.8 | Per-row MDE ~1.6–2.8 pp | 1.6–2.8 | floor rows with an exact MDE: 1.63–2.78 (H1 2.39, Qwen2.5 S3 2.78, T2 2.02/–/1.63, T3 2.08/–/1.63, U1 2.14). Llama T2/T3: exact "not reachable" (normal approx. 1.04/1.23). Below-floor Qwen3 S3 3.05 (pooled_null.md:205-220) | PASS (see note) |
| 4.9 | Re-run outputs == stored | identical | pooled_null.json, pooled_null.md, thinking_check.md, relatedness_forest_caption.md, relatedness_forest.png, cache_loss_forest.png: byte-identical. The two .svg files differ only in `<dc:date>` and matplotlib's random clip-path/marker IDs (0 differing lines after masking those) | PASS |

## 5. Number-by-number table

Sign: HARM = clean − wrong-history accuracy (pp); positive = wrong history hurt. n = paired seeds per arm. Each seed is one generated sequence/item, so items × seeds = n × 1. Distinct-seed counts were checked in every main-arm raw file (n records = n distinct seeds). Exact stored values are in brackets where rounding matters.

| # | claim | expected | found | source file | n | verdict |
|---|---|---|---|---|---|---|
| 5.1 | S0 running sum Qwen3 | +9.3 [4.5, 14.0] | +9.25 [4.5, 14.0]; md prints "+9.2" | results/stage3/stage3_results_qwen3_8b.json / .md (S0) | 400 | PASS (rounding) |
| 5.2 | S0 Llama, clean 12.2% below floor | +3.0, clean 12.2 | +3.00 [0.25, 6.0], A0 12.25% | stage3_results_llama31_8b.md (S0, arm table) | 400 | PASS |
| 5.3 | S0 Qwen2.5-7B | +18.0 [13.0, 23.0] | +18.00 [13.0, 23.006] | stage3_results_qwen25_7b.md | 400 | PASS |
| 5.4 | Grid T0 Qwen3 | +7.8 [2.8, 12.8] | +7.75 [2.75, 12.75] | results/stage4/stage4_results_qwen3_8b.md:22 | 400 | PASS |
| 5.5 | Grid T0 Llama | +15.0 [10.3, 19.8] | +15.00 [10.25, 19.75]; md prints "[+10.2, +19.8]" | stage4_results_llama31_8b.md | 400 | PASS (rounding) |
| 5.6 | Grid T0 Qwen2.5-7B | +11.8 [7.0, 16.5] | +11.75 [7.0, 16.5] | stage4_results_qwen25_7b.md | 400 | PASS |
| 5.7 | Stage 5 U0 14B, FAIL at 10 pp, McNemar p = 0.0026 | +7.5 [2.8, 12.3], FAIL, 0.0026 | +7.50 [2.75, 12.25] (md "[+2.8, +12.2]"); status FAIL; p = 0.002587 (62 vs 32 discordant) | results/stage5_results.json claims.U0; stage5_results.md:18 | 400 | PASS (rounding) |
| 5.8 | Contagion same-task ~15 pp | ~15 | H0 P0 − P1 +15.25 [10.25, 20.25], p = 3.5e-9 (positive control) | results/contagion_results.md:19 | 400 | PASS |
| 5.9 | Stage 1c Qwen3 ~41% → ~23% | ~41 → ~23 | p = 0: 40.75%, p = 1: 22.75% (model qw3_8b, rev b968826d) | results/stage1c/stage1c_results.json per_p; acl_checks.md:89-94 | 400 per p | PASS |
| 5.10 | Stage 4 W0/W1/W3 Qwen3 | 55.2/47.5/50.0 | 55.25/47.5/50.0 | stage4_results_qwen3_8b.md:12-14 | 400 | PASS |
| 5.11 | W0/W1/W3 Llama | 48.2/33.2/38.8 | 48.25/33.25/38.75 | stage4_results_llama31_8b.md | 400 | PASS |
| 5.12 | W0/W1/W3 Qwen2.5 | 44.8/33.0/39.2 | 44.75/33.0/39.25 | stage4_results_qwen25_7b.md | 400 | PASS |
| 5.13 | FM0/FM1/FU0/FU1 Qwen3 | 45.0/45.7/45.5/46.3 | 45.0/45.67/45.5/46.33 | stage4_results_qwen3_8b.md:15-18 | 600 | PASS |
| 5.14 | FM/FU Llama | 41.2/40.7/41.2/41.7 | 41.17/40.67/41.17/41.67 | stage4_results_llama31_8b.md | 600 | PASS |
| 5.15 | FM/FU Qwen2.5 | 30.3/31.0/28.2/28.5 | 30.33/31.0/28.17/28.5 | stage4_results_qwen25_7b.md | 600 | PASS |
| 5.16 | Stage 5 W0/W1/FU0/FU1 | 59.5/52.0/60.0/59.7 | 59.5/52.0/60.0/59.67 | stage5_results.md:11-14 | 400/400/600/600 | PASS |
| 5.17 | Contagion H2 shared-word Qwen3 | +12.4 [9.1, 15.6] | +12.375 [9.125, 15.625], p = 9.5e-13 | contagion_results.md:21 | 800 | PASS |
| 5.18 | Repeat-count dose 0/1/2/3+ | -5.4/+19.1/+42.6/+43.5 | -5.4 [-9.5, -1.6] / +19.1 / +42.6 / +43.5 | results/exploratory/acl_checks.md:13-16 | 368/278/108/46 items (of 800) | PASS |
| 5.19 | Stage 3 S5 cache loss | Qwen3 +36.5, Qwen2.5 +50.0, Llama below floor | +36.5 [31.5, 41.5]; +50.0 [44.74, 55.0]; Llama +11.0 with Nin0 14.5% (< 25%) | stage3_results_*.md (S5) | 400 | PASS |
| 5.20 | Contagion H1 far | +0.5 [-1.1, 2.1] | +0.5 [-1.125, 2.125] | contagion_results.md:20 | 800 | PASS |
| 5.21 | S3 Qwen3 (clean 22.7%) | -1.3 | -1.33 [-3.5, 0.67], F0 22.67% | stage3_results_qwen3_8b.md | 600 | PASS |
| 5.22 | S3 Llama (clean 8.5%) | +0.3 | +0.33 [-0.83, 1.5], F0 8.5% | stage3_results_llama31_8b.md | 600 | PASS |
| 5.23 | S3 Qwen2.5-7B | -2.5 [-4.3, -0.7] | -2.50 [-4.33, -0.67] | stage3_results_qwen25_7b.json (95%); md shows 90% [-4.0, -1.0] | 600 | PASS |
| 5.24 | T2 marked Qwen3/Llama/Qwen2.5 | -0.7/+0.5/-0.7 | -0.67/+0.50/-0.67 | stage4_results_*.md (T2) | 600 | PASS |
| 5.25 | T3 unmarked | -0.8/-0.5/-0.3 | -0.83/-0.50/-0.33 | stage4_results_*.md (T3) | 600 | PASS |
| 5.26 | Stage 5 U1 | +0.3 [-1.2, 1.8] | +0.33 [-1.17, 1.83] (95%); 90% [-0.83, 1.5]; p = 0.824 | stage5_results.json claims.U1; md:32 | 600 | PASS |
| 5.27 | All frozen far-null verdicts PASS | all PASS | contagion **E1** TOST PASS (H1 "FAIL" = existence test failed); S3 PASS ×3; T2 PASS ×3; T3 PASS ×3 (all floor_ok True); U1 PASS (floor_ok True) | contagion_results.md:22; stage3/stage4 json `claims.*.pass`; stage5_results.json | – | PASS (note) |
| 5.28 | Strict copy share, contagion | 8–19% | N1 total-form copy share by repeat bin 1/2/3+: 8.0% (16/199), 18.1% (15/83), 18.9% (7/37) | acl_checks.md:14-16 | – | PASS (term note) |
| 5.29 | Strict copy share, Stage 3 | Qwen3 14–24, Qwen2.5 41–48, Llama 2–4 | Qwen3 19.3/24.2/13.8; Qwen2.5 42.9/40.6/48.1; Llama 2.4/3.9/3.0 | acl_checks.md:28-30, 60-62, 44-46 | – | PASS |
| 5.30 | Recovery R, grid | Llama 0.37, Qwen2.5 0.53 | 0.367 [0.116, 0.559]; 0.532 [0.222, 0.791] | acl_checks.md:77-78 | 400 | PASS |
| 5.31 | Recovery R, running sum "much lower" | much lower | Qwen2.5 0.153 (vs 0.532) yes; Qwen3 0.270 vs grid 0.323 (CIs [-0.25, 0.61] / [-0.50, 0.77]) not much lower; Llama 0.750 [-0.33, 2.51], below floor | acl_checks.md:76, 79-81 | 400 | **FAIL** (holds only for Qwen2.5) |
| 5.32 | Stage 1c slope ~-1.8 pp per +10% | -1.8 | b = -0.1787 [-0.2282, -0.1290] per unit p = -1.79 pp per +0.1 | acl_checks.md:100 | 6 × 400 | PASS |
| 5.33 | A9 W1 copy fingerprint ~4% vs null 3–3.8% | ~4 vs 3–3.8 | headline: Qwen3 3.8 (null 3.6), Llama 4.1 (3.4), Qwen2.5 3.7 (3.1), 14B 4.2 (3.8). A9 cat. (c): 3.3 (3.3), 4.1 (3.1), 3.7 (3.0), 4.2 (3.5) | stage4_results_*.md:32/41; stage5_results.md:36/44 | W1 G1 errors 210/267/268/192 | PASS (note) |
| 5.34 | Qwen3 S6/Nout reversal ~11 pp | ~-11 (helped) | Nout0 − Nout1 = -11.25 [-15.75, -7.0]; Nout0 33.2% < Nout1 44.5%; S6 frozen FAIL | stage3_results_qwen3_8b.md (S6) | 400 | PASS |

## 6. Setup facts

| # | check | verdict | evidence |
|---|---|---|---|
| 6.1 | `ec/contagion.py:574` | PASS | `    assert rd.kw == {"enable_thinking": False}` |
| 6.2 | `ec/stage3.py:307` | PASS | `        self.kw = {"enable_thinking": False} if family == "qwen3" else {"date_string": LLAMA_DATE} if family == "llama" else {}` |
| 6.3 | `ec/stage4.py:418` | PASS (note) | `class Renderer(T3.Renderer):`. It inherits the Stage 3 kw; `__init__` (l. 421-424) overrides only for `granite`. |
| 6.4 | 0 think tags in 13,350 Qwen3 records | PASS | Independent count (substring `<think>`, `</think>`, escaped `\u003cthink`, plus `think_tag` field) over main + headroom_pilot jsonl: contagion 4,200 records in 10 files, Stage 3 Qwen3 5,350 in 15, Stage 4 Qwen3 3,800 in 9 = **13,350, 0 tags**. The `raw` field holds the model output. |
| 6.5 | 0 think tags in 2,200 Qwen2.5-14B records | PASS | Stage 5: 2,200 records in 6 files, 0 tags, 0 think_tag flags |
| 6.6 | vLLM 0.26.0 | PASS | `engine.version = "0.26.0"` in every record of every main arm (contagion, Stage 3 ×3, Stage 4 ×3, Stage 5); Stage 1c manifest `"version": "0.26.0"` |
| 6.7 | Greedy decoding | PASS | `decoding = "greedy"` in every main-arm record (same files) |
| 6.8 | Qwen2.5-14B-Instruct-AWQ rev 539535859b135b0244c91f3e59816150c8056698 | PASS | run_manifest_stage5_qwen25_14b_awq_main.json `"revision": "539535859b13…8056698"`; also ec/gpu.py, ec/stage5.py, results/stage5_prereg.md |
| 6.9 | Bootstrap 10,000 resamples over seeds | PASS | analysis/analyze_contagion.py:19 and analyze_stage3.py:26 `BOOT, BOOT_SEED = 10_000, …`; Stage 4/5 reuse `A3.boot_indices` (analyze_stage4.py:194, analyze_stage5.py:89); stage4_prereg.md:102, stage5_prereg.md:27 "10,000 resamples"; resampling is over seed indices |
| 6.10 | TOST ±5 pp with 90% CIs | PASS | analyze_contagion.py:21/120 and analyze_stage3.py:28/146 `TOST_PP = 5.0`, pass iff 90% CI (5th–95th pct) inside ±5; stage5_prereg.md:56 "TOST ±5 pp with the 90% CI" |
| 6.11 | Floor rule: clean < 25% = uninformative | PASS | analyze_stage4.py:25 and analyze_stage5.py:31 `FLOOR = 0.25` (floor_ok = acc ≥ 0.25); stage4_prereg.md:122. Stage 4/5 only (see summary note). |

## 7. Files and tests

| # | check | verdict | evidence |
|---|---|---|---|
| 7.1 | Files exist and non-empty | PASS | results/exploratory/: pooled_null.md 32,411 B; pooled_null.json 86,640; thinking_check.md 7,121; relatedness_forest.png 204,481; .svg 36,500; relatedness_forest_caption.md 1,648; cache_loss_forest.png 96,370; .svg 20,199; acl_checks.md 9,364; acl_checks.json 26,647. analysis/exploratory/pooled_null.py 66,385; tests/test_pooled_null.py 12,105 |
| 7.2 | relatedness_forest ~6.3 × 4.2 in | PASS | PNG 1890 × 1260 px at 300 dpi (pHYs) = 6.30 × 4.20 in; SVG 453.6 × 302.4 pt = 6.30 × 4.20 in. (cache_loss_forest: 6.30 × 2.60 in; the old relatedness_forest_v1: 12.5 × 10.5 in) |
| 7.3 | pytest: only the 2 expected failures | PASS (note) | `1 failed, 81 passed, 1 error in 539.50s`. (1) `ERROR tests/test_pipeline.py`: `import torch` at tests/test_pipeline.py:12 raises `RuntimeError: function '_has_torch_function' already has a docstring`. Torch is not missing: a broken torch is in the user site-packages (`C:\Users\Ibo\AppData\Roaming\Python\Python314\site-packages\torch`) and gets picked up when pytest runs from the global interpreter; same practical outcome. (2) `FAILED tests/test_analyze_stage5.py::test_end_to_end_and_cli` at tests/test_analyze_stage5.py:205: `assert 'REFUSED' in '2'`. The test expects the CLI to refuse because the prereg is unfrozen, but the prereg is now frozen. No other failure. |

How pytest was run: the project `.venv` has no pytest, so the run used `C:\Python314\python.exe -m pytest` (Python 3.14.2, pytest 9.1.1) with `PYTHONPATH=.venv/Lib/site-packages` (the venv's packages win, numpy 2.5.5), plus `-p no:cacheprovider`, `PYTHONDONTWRITEBYTECODE=1` and `--basetemp` in the scratchpad. The first run without `--continue-on-collection-errors` stopped at the test_pipeline collection error after 15.5 min with no tests run. The second run used `--continue-on-collection-errors`. `git status` afterwards showed only the new `claude/` folder.

The caption (relatedness_forest_caption.md) quotes -0.30 [-0.75, +0.16] and the cautious [-1.41, +0.76]. Both match section 4.
