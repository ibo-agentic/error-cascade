# Stage 4 runbook (for teammates running the Kaggle notebooks)

Not a frozen file. Spec: `results/stage4_prereg.md` (frozen, tag `stage4-freeze-v1`). Each notebook has its model fixed inside; **do not edit anything in it** except, when resuming, the single line `RESUME_FROM = ...` (section 4). Never change `N_SAMPLES` (it must stay `None`), `MAX_MODEL_LEN`, `TP` or any other line. Each notebook prints its BUILD_ID and COMMON_ID in its first cell and writes them into its manifest.

## 1. Kaggle settings (every notebook)
- **Accelerator:** GPU **T4 x2**.
- **Internet:** **On** (the run downloads the model weights, clones Sinha's code at a pinned commit and installs vLLM).
- **Secrets:** **only the Llama notebook needs one**: a secret named `HF_TOKEN` holding a Hugging Face token of an account that has accepted the Llama-3.1 license at https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct, attached to the notebook. Qwen3, Qwen2.5, Olmo and Granite are ungated: no secret. The Llama notebook checks the token in its first cell, before any GPU time is used, and stops with a clear message if it is missing or has no access.
- **How to run:** **Save Version -> Save & Run All (Commit)**. A committed run gets the full 12 h session; an interactive session is shorter and ends sooner. Do not run it interactively cell by cell.
- Expected time: about 3.7 h typical, up to about 6-9 h in the worst case (Olmo up to about 11.3 h): see the table in section 4 of the prereg.

## 2. Which notebook goes to which account
| Notebook | When |
|---|---|
| `notebooks/stage4_qwen3_8b.ipynb` | first round |
| `notebooks/stage4_llama31_8b.ipynb` | first round, on an account whose token has Llama access |
| `notebooks/stage4_qwen25_7b.ipynb` | first round |
| `notebooks/stage4_olmo3_7b.ipynb` | **only if** a first-round model ends with **REPLACE MODEL**, and only when Ibo says so |
| `notebooks/stage4_granite33_8b.ipynb` | **only if** Olmo was run and also ended with REPLACE MODEL (Granite is the second replacement), and only when Ibo says so |

One notebook = one model = one run. Do not run two models in one session.

## 3. When the run finishes
1. Open the log at the end. A good run ends with `OK: sanity gate passed; prompt lengths matched ...` (Qwen3 also `0 think tags`).
2. In the version's **Output** tab, download the whole output (**Download all**: a zip).
3. Save it in the repo as `runs/stage4/<model>/raw_output.zip` (`<model>` = `qwen3_8b`, `llama31_8b`, `qwen25_7b`, `olmo3_7b` or `granite33_8b`) and commit it as evidence (same layout as Stage 3). The data is under `results/stage4/<model>/` inside the zip. Do not unzip into the zip, do not edit, rename or "fix" any file.
4. Tell Ibo. Analysis (`analysis/analyze_stage4.py`) is run by Ibo or on request, from `runs/stage4/<model>/extracted/results/stage4/<model>`.

## 4. If a session ends before the notebook finishes (resume)
The notebook resumes from the finished files of an earlier session. Finished arm files are never regenerated or edited; the resumed run uses the same frozen seeds and settings.

1. Open the version that ended (timeout, crash or manual stop) and look at its **Output** tab. You need `results/stage4/<model>/` with `stage4_*.jsonl` files **and** their `.sha256` files (also `headroom_pilot/` and `pilot_selection_*.json`). **If that version saved no output files, nothing can be resumed**: start the notebook again from the beginning (same frozen seeds). Check this before anything else: whether Kaggle keeps `/kaggle/working` of a run that timed out or failed has to be looked at on that version, it is not guaranteed.
2. Open a **new copy of the same notebook** (same file, same BUILD_ID in the first cell; do not mix notebooks or models) and **Add Input -> Notebook Output** (the earlier version of this notebook). It appears under `/kaggle/input/`. Find the real path by looking at the file browser: it must contain `results/stage4/<model>/stage4_..._main_W0.jsonl` or `headroom_pilot/`.
3. In the first code cell change **only** this line:
   `RESUME_FROM = '/kaggle/input/<name-of-the-attached-output>/results/stage4/<model>'`
4. Save Version -> Save & Run All.
5. **Check the log** (cell "resume"): it prints `resumed ... <file>` for every file it copied, and later `already done` for every arm it skips. If there are **no** `resumed` lines the path is wrong: the cell silently ignores a missing folder and the notebook would regenerate everything. Stop it, fix the path, run again.
6. If the log shows `STOP (engine lock)`, the new session has a different vLLM version or GPU names than the first one (the engine signature must be identical for all of a model's data). **Do not override it**: report to Ibo.
7. At the end the same checks as in section 3 apply (`OK: sanity gate passed ...`), then download and save the **last** version's output as `raw_output.zip`; it contains the files of both sessions.

## 5. If the run stops with an error
- **`SANITY GATE FAILED`** (more than 20% parse failures in a pilot arm): **stop. Do not rerun, do not edit anything.** A rerun resumes from the same finished pilot files and would fail the same way. Download the output (the pilot files and a manifest with status `SANITY_GATE_FAILED` are the evidence), commit it as `raw_output.zip`, and report to Ibo. A written amendment is needed before anything continues.
- **`REPLACE MODEL`** (no pilot setting reached 30-85% accuracy, or every setting would not fit the context window): this is a pre-registered outcome, not an error. **Stop, do not rerun.** Download and commit the output (manifest status `REPLACE_MODEL`), and report to Ibo, who decides whether the next replacement notebook runs.
- **`PROTOCOL FAILURE`** (Qwen3 only: think tags in outputs): the results are saved; download, commit and report. Do not rerun.
- **`STOP: ... Hugging Face token has NO access`** or **no token found** (Llama): no GPU time was used. Fix the secret / accept the license and run again, or tell Ibo if nobody on the team has access.
- **Any other failure** (out of memory, download error, vLLM error): do not edit the notebook. Run it again as a resume (section 4) if the failed version saved files, else from the start, and report the error text to Ibo if it repeats.

## 6. Stage 5 (14B scale check; its own notebook; not part of Stage 4's claim counting)
Spec: `results/stage5_prereg.md` (frozen, tag `stage5-freeze-v1`). Same rules as above (do not edit anything in the notebook except, when resuming, the single line `RESUME_FROM = ...`; never change `N_SAMPLES`, `MAX_MODEL_LEN`, `TP`).
- **Notebook:** `notebooks/stage5_qwen25_14b_awq.ipynb` (Qwen/Qwen2.5-14B-Instruct-AWQ, 4-bit; one notebook = one model = one run). Its first cell prints the BUILD_ID and COMMON_ID.
- **No Hugging Face token and no secret are needed:** the model is ungated.
- **Kaggle settings:** accelerator **GPU T4 x2**, Internet **On**, **Save Version -> Save & Run All (Commit)**. Expected time: about 3.7 h typical, up to about 9 h worst case.
- **If the model fails to LOAD** (an engine, kernel, quantization or out-of-memory error before the pilot has produced any `headroom_pilot` file): **stop. Do not rerun, do not edit anything.** Download the log (the notebook output including `run.log`) and send it to Ibo; a rerun would fail the same way, and a written amendment may be needed.
- **A good run** ends with `OK: sanity gate passed; prompt lengths matched; 0 think tags`. Download the whole output, save it as `runs/stage5/qwen25_14b_awq/raw_output.zip` and tell Ibo (analysis: `analysis/analyze_stage5.py` on `runs/stage5/qwen25_14b_awq/extracted/results/stage5/qwen25_14b_awq`).
- **`NOT TESTABLE`** (no pilot setting reached 30-85%, or none fits the context window): a pre-registered outcome, not an error. **Stop, do not rerun.** Download and report; there is no replacement model.
- **`SANITY GATE FAILED`** and **`PROTOCOL FAILURE`** (think tags): as in section 5. A session that ends before the notebook finishes is resumed as in section 4, with the Stage 5 output folder (`results/stage5/qwen25_14b_awq`).

