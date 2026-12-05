"""Stage 4 dry run (CPU, no model): builds the prompts of every arm for 3 seeds at every candidate setting, renders them in each model's chat format and counts tokens against the
context limits. Writes results/stage4_dry_run.md. Does not freeze, run or change anything else.
    python tools/stage4_dry_run.py [--tokenizers DIR] [--examples]
Token counts: Qwen3-8B and Qwen2.5-7B share one BPE vocabulary (tokenizer.json of Qwen2.5-7B-Instruct is used for both); OLMo-3 uses its own tokenizer.json; Llama-3.1's tokenizer is gated
and not available offline, so its counts are the Qwen count x 1.25 (the Stage 3 assumption) and are marked ESTIMATE. DIR holds Qwen_Qwen2.5-7B-Instruct.json and allenai_Olmo-3-7B-Instruct.json
(downloaded from the Hub with the `tokenizers` package on the path; neither is stored in the repo). Without a tokenizer file the count falls back to the same character estimate (marked).
--examples prints one full prompt per arm (the history shortened in the middle)."""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ec import sinha as S, stage4 as T  # noqa: E402
from ec.task import load_dictionary  # noqa: E402

NATIVE = {"qwen3_8b": 32768, "llama31_8b": 131072, "qwen25_7b": 32768, "olmo3_7b": 65536, "granite33_8b": 131072}          # native context windows (Qwen3-8B 32,768; Qwen2.5-7B 32,768; Llama-3.1 128k; OLMo-3 65,536)
TOKFILE = {"qwen3_8b": "Qwen_Qwen2.5-7B-Instruct.json", "qwen25_7b": "Qwen_Qwen2.5-7B-Instruct.json", "olmo3_7b": "allenai_Olmo-3-7B-Instruct.json", "llama31_8b": None,
           "granite33_8b": "ibm-granite_granite-3.3-8b-instruct.json"}
FACTOR_ESTIMATE = {"llama31_8b": 1.25}
CHARS_TO_TOKENS = 0.4076
MSG_TOK = 5
N_SEEDS = 3


def render(msgs, family):
    if family == "llama":
        s = "<|begin_of_text|>" + f"<|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n{msgs[0]['content'].strip()}<|eot_id|>"
        s += "".join(f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content'].strip()}<|eot_id|>" for m in msgs[1:])
        return s + "<|start_header_id|>assistant<|end_header_id|>\n\n"
    if family == "granite":
        return "".join(f"<|start_of_role|>{m['role']}<|end_of_role|>{m['content']}<|end_of_text|>\n" for m in msgs) + "<|start_of_role|>assistant<|end_of_role|>"
    s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs) + "<|im_start|>assistant\n"
    return s + ("<think>\n\n</think>\n\n" if family == "qwen3" else "")


def counter(model, tokdir):
    f = TOKFILE[model]
    if f and tokdir and (Path(tokdir) / f).exists():
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(str(Path(tokdir) / f))
        return (lambda text: len(tk.encode(text).ids)), "real tokenizer.json"
    base = TOKFILE["qwen25_7b"]
    if tokdir and (Path(tokdir) / base).exists():
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(str(Path(tokdir) / base))
        k = FACTOR_ESTIMATE.get(model, 1.0)
        return (lambda text: int(len(tk.encode(text).ids) * k)), f"ESTIMATE (Qwen tokenizer x {k})"
    return (lambda text: int(CHARS_TO_TOKENS * len(text) + MSG_TOK * text.count("<|"))), "ESTIMATE (characters x 0.4076)"


def shorten(msgs, keep=3):
    out = list(msgs[:1 + 2 * keep])
    out.append({"role": "...", "content": f"[... {len(msgs) - 2 * (1 + 2 * keep) - 1} messages shortened ...]"})
    return out + list(msgs[-(1 + 2 * keep):])


def jinja_renderer(template_text):
    """apply_chat_template stand-in with the real Jinja chat template (strftime_now and raise_exception as in transformers)."""
    import datetime
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["strftime_now"] = lambda fmt: datetime.datetime.now().strftime(fmt)

    def raise_exception(m):
        raise RuntimeError(m)
    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda v, indent=None: json.dumps(v, indent=indent)
    tpl = env.from_string(template_text)

    class Tok:
        def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False, **kw):
            return tpl.render(messages=msgs, add_generation_prompt=add_generation_prompt, bos_token="", eos_token="", tools=None, documents=None, **kw)
    return Tok()


def template_check(tdir, sets, ws, fs, mod, D):
    """Every arm at every candidate setting, 1 seed, rendered with the model's REAL Jinja chat template and checked with the Stage 4 render gate (ec.stage4.gate)."""
    from ec import stage4 as T4
    tdir = Path(tdir)
    texts = {"qwen3_8b": json.loads((tdir / "qwen3_tokenizer_config.json").read_text(encoding="utf-8"))["chat_template"],
             "qwen25_7b": json.loads((tdir / "qwen25_tokenizer_config.json").read_text(encoding="utf-8"))["chat_template"],
             "olmo3_7b": (tdir / "olmo_template.jinja").read_text(encoding="utf-8"), "granite33_8b": (tdir / "granite_template.jinja").read_text(encoding="utf-8")}
    print("real chat templates, render gate (ec.stage4.gate) on every arm at every candidate setting (Llama's template is gated: not checked here):")
    bad = 0
    for model, text in texts.items():
        family = T4.MODELS[model][2]
        rd = T4.Renderer(jinja_renderer(text), family)
        n = fails = 0
        extra = None
        for (label, arm), msgs in sets.items():
            K = int(label.split("K=")[1].split(",")[0].split(")")[0])
            g = T4.gate(rd, msgs[0], T4.system_of_arm(arm, K))
            n += 1
            if not g["pass"]:
                fails += 1
                extra = {k: v for k, v in g.items() if v is False}
        t = rd.text(sets[next(iter(sets))][0])
        print(f"  {model:13s} family {family:7s} kwargs {rd.kw}: {n - fails}/{n} arm-settings pass" + (f"  FAILED: {extra}" if fails else "") + f"; prompt starts {t[:60]!r} ... ends {t[-40:]!r}")
        if model == "granite33_8b":
            print("    granite checks on a rendered prompt:", {k: v for k, v in T4.gate(rd, sets[next(iter(sets))][0], T4.system_of_arm("W0", 2)).items()})
            print("    (Granite's template does not read date_string when a system message is given: with our system prompt no date and no default Granite system text appear; thinking stays off because no flag is passed)")
        bad += fails
    return 0 if not bad else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizers", default=None)
    ap.add_argument("--examples", action="store_true")
    ap.add_argument("--templates", default=None, help="DIR with the real chat templates (qwen3_tokenizer_config.json, qwen25_tokenizer_config.json, olmo_template.jinja, granite_template.jinja) and jinja2 on the path: "
                                                     "renders the prompts with each model's REAL template and runs the Stage 4 render gate on them")
    a = ap.parse_args(argv)
    mod = S.paper_module(S.fetch_paper(ROOT / "runs" / "paper_code_d95e009"))
    D = load_dictionary()
    doc = T.check_seeds()
    ws, fs = T.unit_seeds(doc, "W", n=N_SEEDS), T.unit_seeds(doc, "F", n=N_SEEDS)
    sets = {}
    for K, L in T.SETTINGS_W:
        for arm, v in T.build_w_unit(ws, K, L).items():
            sets[(f"{arm} (K={K}, L={L})", arm)] = v["msgs"]
    for K, R in ((3, 80), (2, 80), (3, 40), (2, 40), (2, 20), (1, 10)):
        for arm, v in T.build_f_unit(mod, D, fs, K, R).items():
            sets[(f"{arm} (K={K}, R={R})", arm)] = v["msgs"]
    if a.templates:
        return template_check(a.templates, sets, ws, fs, mod, D)
    if a.examples:
        for (label, arm), msgs in sets.items():
            if label.endswith("(K=2, L=100)") or label.endswith("(K=2, R=20)"):
                print(f"\n===== {label} (seed {msgs and ws[0] if arm.startswith('W') else fs[0]}) =====")
                for m in shorten(msgs[0]):
                    print(f"[{m['role']}] {m['content']}")
        return
    lines = ["# Stage 4 dry run (no model)", "", f"Prompts for {N_SEEDS} seeds per arm at every candidate setting, rendered in each model's chat format, tokens counted, against `max_model_len` 8192 (prompt + 1024 output tokens) "
             "and the model's native context window. Generated by `tools/stage4_dry_run.py`.", "", "| model | token count | worst arm and setting | mean tokens | max tokens | max + 1024 | vs 8192 | native window |", "|---|---|---|---|---|---|---|---|"]
    ok_all = True
    for model, (repo, rev, family, role) in T.MODELS.items():
        count, how = counter(model, a.tokenizers)
        worst = (0, None, 0)
        for (label, arm), msgs in sets.items():
            toks = [count(render(m, family if TOKFILE[model] else 'qwen25')) for m in msgs]      # an estimate counts the ChatML rendering (the Qwen vocabulary does not know Llama's special tokens)
            if max(toks) > worst[0]:
                worst = (max(toks), label, sum(toks) / len(toks))
        ok = worst[0] + T.MAX_TOK <= T.MAX_LEN and worst[0] + T.MAX_TOK <= NATIVE[model]
        ok_all &= ok
        lines.append(f"| {model} | {how} | {worst[1]} | {worst[2]:.0f} | {worst[0]} | {worst[0] + T.MAX_TOK} | {'OK' if worst[0] + T.MAX_TOK <= T.MAX_LEN else 'OVERFLOW'} ({T.MAX_LEN - worst[0] - T.MAX_TOK} spare) | {NATIVE[model]} {'OK' if worst[0] + T.MAX_TOK <= NATIVE[model] else 'OVERFLOW'} |")
    lines += ["", "Per arm and setting (Qwen tokenizer count, 3 seeds; mean / max):", "", "| arm and setting | mean | max |", "|---|---|---|"]
    count, how = counter("qwen3_8b", a.tokenizers)
    for (label, arm), msgs in sets.items():
        toks = [count(render(m, "qwen3")) for m in msgs]
        lines.append(f"| {label} | {sum(toks) / len(toks):.0f} | {max(toks)} |")
    lines += ["", f"Result: {'every prompt of every model fits max_model_len 8192 and the native window' if ok_all else 'AT LEAST ONE MODEL OVERFLOWS'}. The run itself re-checks every prompt of every arm with the model's real tokenizer before generating."]
    text = "\n".join(lines) + "\n"
    (ROOT / "results" / "stage4_dry_run.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
