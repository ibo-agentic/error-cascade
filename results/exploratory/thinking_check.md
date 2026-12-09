# Thinking-mode check [E] exploratory, post hoc

Question: was thinking enabled or disabled in each Qwen3-8B run (contagion, Stage 3, Stage 4) and in the Qwen2.5-14B run (Stage 5)? Evidence is read from code (file:line), from each run's own manifest (render gates recorded at run time) and from the raw outputs (substring counts of `<think>` / `</think>` in every raw output, main and pilot).

How Qwen3 switches thinking off: `enable_thinking=False` makes the chat template end the generation prompt with an empty `<think>\n\n</think>\n\n` stub (`G.NOTHINK_STUB`); the render gate `qwen3_nonthinking_stub_only` checks that the rendered prompt ends with exactly that stub and has exactly one `<think>` and one `</think>`. The model's outputs are then counted separately and must contain none.

## Contagion, Qwen3-8B (greedy), registry key `qw3_8b`

**Result: thinking DISABLED (`enable_thinking=False`).**

| evidence | file:line | text / count |
|---|---|---|
| run-time assertion in the contagion run: the renderer's template arguments are exactly `{"enable_thinking": False}` | `ec/contagion.py:574` | `assert rd.kw == {"enable_thinking": False}` |
| the renderer used for every prompt | `ec/contagion.py:573` | `rd = G.Renderer(tok, MODEL)` |
| renderer rule: key in `QWEN3_NOTHINK` -> `{"enable_thinking": False}` | `ec/gpu.py:95` | `self.kw = ({"date_string": LLAMA_DATE} if tag == "l3" else {"enable_thinking": False} if tag in QWEN3_NOTHINK` |
| `qw3_8b` is in `QWEN3_NOTHINK` | `ec/gpu.py:26` | `QWEN3_NOTHINK = ("qw3_8b", "qw3_14a")   # README A10: Qwen3 with enable_thinking=False (template's empty <think></think> stub)` |
| the render gate recorded in the manifest | `ec/contagion.py:396` | `"qwen3_nonthinking_stub_only": t.endswith(G.NOTHINK_STUB) and t.count("<think>") == 1 and t.count("</think>") == 1}` |
| the stub constant | `ec/gpu.py:27` | `NOTHINK_STUB = "<|im_start|>assistant\n<think>\n\n</think>\n\n"` |
| run-time render gate | `runs/contagion/greedy/extracted/results/contagion/run_manifest_contagion_greedy_main.json:1007` | 10 gates recorded; `qwen3_nonthinking_stub_only` true in 10 of 10 |
| raw outputs | `runs/contagion/greedy/extracted/results/contagion/*.jsonl`, `headroom_pilot/*.jsonl` | 4,200 records in 10 files: `<think>` 0, `</think>` 0, think_tag flags 0 |

## Stage 3, Qwen3-8B

**Result: thinking DISABLED (`enable_thinking=False`).**

| evidence | file:line | text / count |
|---|---|---|
| renderer rule: family `qwen3` -> `{"enable_thinking": False}` | `ec/stage3.py:307` | `self.kw = {"enable_thinking": False} if family == "qwen3" else {"date_string": LLAMA_DATE} if family == "llama" else {}` |
| the renderer used for every prompt | `ec/stage3.py:554` | `rd = Renderer(tok, family)` |
| the render gate recorded in the manifest | `ec/stage3.py:331` | `g["qwen3_nonthinking_stub_only"] = t.endswith(G.NOTHINK_STUB) and t.count("<think>") == 1 and t.count("</think>") == 1` |
| the stub constant | `ec/gpu.py:27` | `NOTHINK_STUB = "<|im_start|>assistant\n<think>\n\n</think>\n\n"` |
| run-time render gate | `runs/stage3/qwen3_8b/extracted/results/stage3/qwen3_8b/run_manifest_stage3_qwen3_8b_main.json:2614` | 15 gates recorded; `qwen3_nonthinking_stub_only` true in 15 of 15 |
| raw outputs | `runs/stage3/qwen3_8b/extracted/results/stage3/qwen3_8b/*.jsonl`, `headroom_pilot/*.jsonl` | 5,350 records in 15 files: `<think>` 0, `</think>` 0, think_tag flags 0 |

## Stage 4, Qwen3-8B

**Result: thinking DISABLED (`enable_thinking=False`).**

| evidence | file:line | text / count |
|---|---|---|
| inherits Stage 3's renderer; only `granite` overrides `kw`, so `qwen3` keeps `{"enable_thinking": False}` | `ec/stage4.py:418` | `class Renderer(T3.Renderer):` |
| the renderer used for every prompt | `ec/stage4.py:639` | `rd = Renderer(tok, family)` |
| Stage 4's gate calls Stage 3's gate (the stub check) | `ec/stage4.py:436` | `g = T3.gate(rd, msgs, system)` |
| the stub constant | `ec/gpu.py:27` | `NOTHINK_STUB = "<|im_start|>assistant\n<think>\n\n</think>\n\n"` |
| run-time render gate | `runs/stage4/qwen3_8b/extracted/results/stage4/qwen3_8b/run_manifest_stage4_qwen3_8b_main.json:1405` | 30 gates recorded; `qwen3_nonthinking_stub_only` true in 30 of 30 |
| raw outputs | `runs/stage4/qwen3_8b/extracted/results/stage4/qwen3_8b/*.jsonl`, `headroom_pilot/*.jsonl` | 3,800 records in 9 files: `<think>` 0, `</think>` 0, think_tag flags 0 |

## Stage 5, Qwen2.5-14B-Instruct-AWQ

**Result: no thinking argument is passed to the template, no `<think>` in any rendered prompt or output (that Qwen2.5 has no thinking mode is not shown from the repo, see the last section).**

| evidence | file:line | text / count |
|---|---|---|
| Stage 5 reuses Stage 4's renderer and gate | `ec/stage5.py:75` | `Renderer, gate = T4.Renderer, T4.gate` |
| the renderer used for every prompt | `ec/stage5.py:339` | `rd = Renderer(tok, family)` |
| family `qwen25` is not `qwen3` or `llama`, so `kw` stays `{}`: NO thinking flag is passed to the template | `ec/stage3.py:307` | `self.kw = {"enable_thinking": False} if family == "qwen3" else {"date_string": LLAMA_DATE} if family == "llama" else {}` |
| the render gate recorded in the manifest for non-Qwen3 families: no `<think>` in the prompt | `ec/stage3.py:333` | `g["no_think_tag_in_prompt"] = "<think>" not in t` |
| run-time render gate | `runs/stage5/qwen25_14b_awq/extracted/results/stage5/qwen25_14b_awq/run_manifest_stage5_qwen25_14b_awq_main.json:1392` | 18 gates recorded; `no_think_tag_in_prompt` true in all 18 of 18 |
| raw outputs | `runs/stage5/qwen25_14b_awq/extracted/results/stage5/qwen25_14b_awq/*.jsonl`, `headroom_pilot/*.jsonl` | 2,200 records in 6 files: `<think>` 0, `</think>` 0, think_tag flags 0 |

## System prompts and templates

A search of `data/*template*.txt` (every task text and the grid template) and `ec/task.py` (the start template and the output parser) for `/no_think`, `/think`, `enable_thinking` and `<think>`: no hit in any prompt template, so no prompt text switches thinking on or off by instruction. Hits in `ec/task.py` (`ec/task.py:58`, `ec/task.py:63`, `ec/task.py:64`) are the output parser, `parse(text, enable_thinking=...)`, which strips a think block from the model's OUTPUT; they are not part of any prompt. The only mechanism that sets thinking is the chat-template argument shown above.

## What is NOT shown from the repo

* That the Qwen2.5 chat template has no thinking branch (Qwen2.5-7B, Qwen2.5-14B) is a property of the model's `tokenizer_config.json` (`chat_template`) on the Hub at the pinned revisions (Qwen2.5-14B-Instruct-AWQ `539535859b135b0244c91f3e59816150c8056698`), which is not stored in the repo. What would show it: print the template from the tokenizer at that revision (no model weights needed). The repo shows that no thinking argument is passed, that the rendered prompts contain no `<think>` (manifest gate) and that the outputs contain none.
* The Qwen3 prompts themselves are not stored in the raw outputs (only the model outputs and builder fields). The stub is shown by the manifest gates recorded at run time, not by a saved prompt string.
