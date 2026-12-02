# Task notes: the running-sum task of Sinha et al. (2025)

Source: "The Illusion of Diminishing Returns: Measuring Long Horizon Execution in LLMs", arXiv 2509.09677 (v3; ICLR 2026).

**The paper's code and data are public, so we did not rebuild the task from the description; we copied it.**
* Code: github.com/long-horizon-execution/measuring-execution, commit `d95e00975cae702ba99f15ad3bbdf83cb0c2f848`. We read the code but did not run it.
* Data: huggingface.co/datasets/arvindh75/Long-Horizon-Execution, revision `7e4901fbb42b88144a65782052d0c8d87a358edc`, Apache-2.0.

## What the model does

* **The dictionary.** The model sees a fixed dictionary of 100 common five-letter English words, each mapped to a whole number between −99 and 99. For example, `'drive': -45, 'alone': 46, 'adult': 84`.
  * We use the paper's own dictionary file, `data/dictionary.json` (SHA-256 `33d783c3…017e`).
  * Its values actually run from −99 to 97.
* **Each turn.** The user sends one word, the "key". The model must add that word's value to a running total that starts at 0, and reply with the new total inside answer tags, for example `<answer>57</answer>`.
  * The paper calls this turn complexity K = 1.
* **The prompt.** The system message is the paper's prompt, copied word for word in `ec/task.py`. It holds:
  * the instructions;
  * six worked examples with a toy fruit dictionary;
  * the real dictionary, written as a Python dict;
  * the line "IMPORTANT: DO NOT OUTPUT ANY OTHER TEXT OUTSIDE ANSWER TAGS. Do not perform any calculations. Only provide the final running sum OF ALL TURNS in <answer> tags."
* **What the history holds.** Earlier turns stay in the chat as user/assistant pairs. As in the paper's code for non-thinking models, the assistant side keeps only `<answer>N</answer>`. If a reply had no answer tag, the paper stores "No Answer".
* **Key sequences.** Keys are drawn uniformly with replacement, as the paper's generator does (`random.choices`). The paper's file `test.jsonl` holds 100 sequences; we need 400 histories plus separate free-running rollouts. So we draw our own sequences from the same dictionary in the same way, with fixed seeds (20261128 for the injection histories, 20261129 for the free runs).
* **Reading the answer.** We use the paper's parser rule:
  1. Find the first `<answer>…</answer>` in the reply (after removing any `<think>…</think>` block for thinking models).
  2. Read its content as an integer.
  * No tag counts as a "no-op"; a non-integer counts as "invalid format". Both count as errors, as in the paper.

## What a "new error" is (important)

The paper scores two things:
* **"task accuracy"**: is the running total still right?
* **"step accuracy"**: was this one update right, given the model's own previous answer?

**We count new errors, which are wrong updates, not wrong totals.**

* **Definition.** At each step the model's own previous state is the last total written in its history. The update is correct if the new answer equals that previous state plus the value of the current key. Anything else is a new error.
* **Why this matters.** Suppose the model writes 57 instead of 58 at turn 10, then adds every later value correctly. Every later total is then off by 1, but there was only one mistake.
  * Counting wrong totals would count that one mistake again at every later turn.
  * Counting wrong updates counts it exactly once, at turn 10.
  * The effect we want to measure is "an earlier mistake makes the next update more likely to be wrong". That needs the update-based count.
* **Corrections.** One special case is when the model undoes an earlier injected mistake: its answer equals its previous state plus the value, minus one or more of the injected error amounts. This is a correction, not a new error. Under the strict update definition it would be a "wrong update", which would wrongly make errors look contagious. We record corrections separately and report the strict count (corrections counted as errors) as a sensitivity check.
* **How we inject errors.** Our injected errors follow the same rule, and differ from the paper's own injection:
  * **Ours.** An injected error at turn j writes a wrong total (correct update + d, with d ≠ 0), and every later turn adds correctly from that wrong total. So k injected errors are exactly k wrong updates in the visible history.
  * **The paper's.** The code (`add_noise_to_ground_truth`) adds noise in [−10, 10] to single totals, and the next total is correct again. Each injection therefore creates two wrong updates: into the noisy total and out of it. The noise can also be 0.

## What the paper found about self-conditioning (their Section 3.2)

* They replaced the model's history with artificial histories at a chosen error rate and measured accuracy at turn 100. Accuracy fell as the injected error rate rose.
* Their Qwen3 thinking models did not show this. In those runs, earlier thinking traces were removed from the history.
