# Running the full experiment as a team (3 Kaggle accounts)

The full run is split across three people, one model each. Each person runs **the same notebook** on their own Kaggle account and sends back one folder. The coordinator then merges the three folders and runs the analysis on their own computer.

| member | model | `MODELS_ONLY` | expected run time |
|---|---|---|---|
| A | Qwen2.5-7B-Instruct | `['q7']` | about 2.5 h |
| B | Qwen2.5-14B-Instruct-AWQ | `['q14a']` | about 5 h |
| C | Qwen3-14B-AWQ (thinking off) | `['qw3_14a']` | about 4.6 h |

Add about 10 minutes to each time for installing vLLM and downloading the model. These are estimates from the headroom check; the real time may be somewhat shorter. Each run uses only your own weekly GPU quota (30 h). No member needs anything from another member.

**Run all three in the same few days.** The notebook installs the newest vLLM release that fits Kaggle's current image. If Kaggle updates its image between runs, the vLLM versions can differ, and the merge then refuses to combine the folders (this is on purpose). The log shows the version in the `BACKEND: vllm ...` line.

---

## What the coordinator sends you

1. **The notebook file:** `error_cascade_stage1.ipynb`.
   * Its build ID starts with **`1c70c3b2`**. The first code cell shows it as `BUILD_ID = '1c70c3b2...'`.
   * All three members must use this exact file. Do not edit any cell other than the one setting described below.
2. **Access to the Kaggle dataset** holding the headroom output. The coordinator shares it with your Kaggle username (see the last section).

You do **not** need a Hugging Face token. The Qwen models are public.

## Step by step (for each member)

1. **Open the notebook in Kaggle.**
   * Go to kaggle.com, then **Create**, then **New Notebook**.
   * In the notebook editor choose **File**, then **Import Notebook**, and upload `error_cascade_stage1.ipynb`.
2. **Set the hardware.**
   * In the right-hand panel (**Settings**), set **Accelerator** to **GPU T4 x2**. It must be T4 x2, not P100 and not a single T4.
   * Set **Internet** to **On**. Kaggle asks for a phone-verified account for this.
3. **Attach the headroom output.**
   * In the right-hand panel, click **Add Input** (or **+ Add Data**) and open the **Datasets** tab.
   * Look under **Shared with you** for the dataset the coordinator shared, for example `error-cascade-headroom-a10`, and click **Add** (the **+** button).
   * Kaggle mounts it under `/kaggle/input/...`. The exact folder name doesn't matter: the notebook finds it by itself (`RESUME_FROM = 'auto'`).
4. **Change one line in the first code cell.** Leave everything else as it is.

   **Member A:**
   ```python
   MODELS_ONLY = ['q7']
   ```
   **Member B:**
   ```python
   MODELS_ONLY = ['q14a']
   ```
   **Member C:**
   ```python
   MODELS_ONLY = ['qw3_14a']
   ```
   The other lines of that cell should already read:
   ```python
   RUN_SMOKE = False
   RUN_HEADROOM = False
   RUN_PARITY = False
   RUN_FULL = True
   SESSION = 'all'          # ignored when MODELS_ONLY is set
   SLOT4 = 'auto'
   RESUME_FROM = 'auto'
   RUN_THINKING = False
   TRY_VLLM = True
   ```
5. **Start the run.** Click **Save Version**, choose **Save & Run All (Commit)**, then **Save**. The run continues in the background, so you can close the browser.
6. **Check that it finished.** Open the version (**View Active Events**, or your notebook's **Versions**) and look at the end of the log. You should see:
   ```
   status: {'q7': 'complete'}          (your model's name)
   Download error-cascade-out and send it back. ...
   ```
7. **Download and send back.**
   * In the finished version, open the **Output** tab and download the folder **`error-cascade-out`**. It arrives as a zip.
   * Send the zip to the coordinator, unchanged: don't unzip it, rename files or delete anything. A shared Drive link is fine.
   * Tell the coordinator your member letter (A, B or C).

## Things to look for in the log

* Near the top you should see a line like `resume: copied ... files from /kaggle/input/...`.
  * If you see `no folder with headroom_decision.json under /kaggle/input` instead, the dataset is not attached. Go back to step 3.
* You should see `BACKEND: vllm 0.26.0 {'disable_custom_all_reduce': True, 'enforce_eager': True}`. This is the only allowed engine setting.
* If you see a block of `!!!!` lines with **`STOPPED`**, the run of your model failed. **Do not change any setting and do not just run it again.** Download `error-cascade-out` anyway, send it, and tell the coordinator what the `!!!` message says.
* If the notebook stops at the start with a `RuntimeError`, send the coordinator a screenshot of the message. Possible messages:
  * "needs vLLM": vLLM could not be installed;
  * "MODELS_ONLY ... must be": there is a typo in your model name;
  * "is not the A10 decision": the wrong dataset is attached.

## If the run was interrupted (for example a Kaggle outage)

Ask the coordinator first. The usual fix is to run again with the same notebook and the same settings, with **both** inputs attached: the headroom dataset and the output of your interrupted version. To attach your own output, use **Add Input**, then **Notebooks**, then your notebook. `RESUME_FROM = 'auto'` picks up both, and finished parts are skipped. The notebook refuses to continue if anything about the engine has changed, such as a different vLLM version on Kaggle. That is on purpose: the data of one model must all come from the same setup.

---

## For the coordinator

**Sharing the headroom output.**
* Upload `error cascade out.zip` (SHA-256 `e61f5eb6…c964`) as a **private** Kaggle dataset: **Datasets**, then **New Dataset**, upload the zip, give it a title such as `error-cascade-headroom-a10`, then **Create**. Kaggle unpacks the zip.
* Then open the dataset's **Settings**, go to **Sharing**, and add the three members' usernames with view access.
* The notebook checks that the attached `headroom_decision.json` is the A10 decision (`2c425b8b…`) and that the q7 and q14a headroom pools match `data/foreign_pools_a11.json`. A wrong upload is therefore refused before any GPU time is used.

**Merging and analysing** (on your computer, in the project folder):
1. Unzip the three returned zips into separate folders, for example `runs/full_A/`, `runs/full_B/` and `runs/full_C/`.
2. Run:
   ```
   .venv\Scripts\python tools/merge_team.py runs/full_A/error-cascade-out runs/full_B/error-cascade-out runs/full_C/error-cascade-out --dest runs/full_merged
   ```

The merge refuses, listing every problem, if any of these is true:
* a checksum doesn't match;
* the notebook builds differ, or the `headroom_decision.json` files differ;
* a model was run twice, or is missing;
* a folder contains files of a model it didn't run;
* the engine settings aren't the A11 ones, or differ within a model;
* the vLLM version or GPU type differs between folders;
* a condition is incomplete;
* foreign errors come from outside the fixed pool.

If everything matches, it writes one merged dataset and runs the full pre-registered analysis on it. The results go to `runs/full_merged/results/analysis.md` and `analysis.json`, with plots. `analyze.py` refuses to run on anything that is not a complete merge.
