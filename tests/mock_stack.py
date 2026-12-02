"""A tiny MOCK model stack for the Stage 2 pilot tests: fake `vllm`, `transformers`, `huggingface_hub` (+ `.errors`, `.constants`)
and `kaggle_secrets` modules. The mock "model" really reads the rendered prompt (dictionary, history, last key) and answers Task A
(<answer>) or Task B (<A><B>) with a planted accuracy, so the whole pipeline (seeds -> prompts -> generation -> parsing -> grading ->
summary) is exercised without a GPU. The tokenizer maps text to UTF-8 bytes.
  CONFIG["models"][repo] = {"acc": f(turns) -> percent correct, "fail": percent unparseable, "think": bool}   (default: 100 / 0 / False)
  CONFIG["token"]: the HF token the 'Kaggle secret' holds (None: no secret);  CONFIG["token_access"]: repos that token can open.
Used by tests/test_stage2_pilot.py and tests/test_stage2_pilot_notebook.py."""
import ast, re, sys, types
from datetime import datetime, timezone

CONFIG = {"models": {}, "token": None, "token_access": set(), "llm_calls": [], "gen_calls": [], "cache_resets": 0, "hub_calls": [], "crash": set(), "bad_template": set()}


def reset(**kw):
    CONFIG.update({"models": {}, "token": None, "token_access": set(), "llm_calls": [], "gen_calls": [], "cache_resets": 0,
                   "hub_calls": [], "crash": set(), "bad_template": set()})
    CONFIG.update(kw)


def _dt(s):
    return datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)


# (id, created, gated, params in B): a realistic slice of the live Hub listing (2026-12-02) incl. the cases the rules must reject
HUB = [("allenai/Olmo-Hybrid-Instruct-DPO-7B", "2026-02-20", False, 7.43), ("allenai/olmo-3-tokenizer-instruct-release", "2026-02-19", False, 0.0),
       ("allenai/Olmo-Hybrid-Instruct-SFT-7B", "2026-02-19", False, 7.43), ("allenai/Olmo-Hybrid-Think-SFT-7B", "2026-02-28", False, 7.43),
       ("allenai/Olmo-3.1-32B-Instruct", "2025-12-10", False, 32.23), ("allenai/Olmo-3-7B-Instruct", "2025-11-19", False, 7.3),
       ("allenai/Olmo-3-7B-Instruct-DPO", "2025-11-19", False, 7.3), ("allenai/Olmo-3-7B-Instruct-SFT", "2025-11-17", False, 7.3),
       ("allenai/OLMo-2-1124-13B-Instruct", "2024-12-18", False, 13.72), ("allenai/OLMo-2-1124-7B-Instruct-GGUF", "2025-01-06", False, 0.0),
       ("allenai/OlmoEarth-v1_3-Base", "2026-09-04", False, 0.0),
       ("ibm-granite/granite-4.2-8b", "2026-08-07", False, 8.79), ("ibm-granite/granite-4.2-8b-fp8", "2026-08-13", False, 8.79),
       ("ibm-granite/granite-4.2-8b-q4-mlx", "2026-09-01", False, 8.79), ("ibm-granite/granite-switch-4.1-8b", "2026-10-14", False, 8.78),
       ("ibm-granite/granite-4.2-30b", "2026-08-07", False, 29.28), ("ibm-granite/granite-4.1-8b", "2026-04-06", False, 8.79),
       ("ibm-granite/granite-3.3-8b-instruct", "2025-04-09", False, 8.17), ("ibm-granite/granite-3.3-8b-instruct-FP8", "2025-10-16", False, 8.17),
       ("meta-llama/Llama-3.1-8B-Instruct", "2024-07-18", "manual", 8.03), ("Qwen/Qwen3-8B", "2025-04-27", False, 8.19),
       ("Qwen/Qwen2.5-7B-Instruct", "2024-09-16", False, 7.62)]


def hub_module():
    class RepositoryNotFoundError(Exception):
        pass

    class GatedRepoError(RepositoryNotFoundError):
        pass

    def mi(id_, created, gated, p, revision=None):
        return types.SimpleNamespace(id=id_, created_at=_dt(created), gated=gated, sha=revision or ("sha_" + id_.replace("/", "_")),
                                     safetensors={"total": int(p * 1e9)} if p else None)

    class HfApi:
        def list_models(self, author=None, search=None, expand=None, limit=None, token=None, **k):
            CONFIG["hub_calls"].append(("list_models", author, search))
            return [mi(*h) for h in HUB if h[0].startswith(author + "/") and (search or "").lower() in h[0].lower()]

        def model_info(self, repo, revision=None, expand=None, **k):
            CONFIG["hub_calls"].append(("model_info", repo))
            hit = [h for h in HUB if h[0] == repo]
            if not hit:
                raise RepositoryNotFoundError(repo)
            return mi(*hit[0], revision=revision)

        def auth_check(self, repo, token=None, **k):
            CONFIG["hub_calls"].append(("auth_check", repo, bool(token)))
            if token and token == CONFIG["token"] and repo in CONFIG["token_access"]:
                return None
            raise GatedRepoError(repo)

    hub = types.ModuleType("huggingface_hub")
    err = types.ModuleType("huggingface_hub.errors")
    err.GatedRepoError, err.RepositoryNotFoundError = GatedRepoError, RepositoryNotFoundError
    const = types.ModuleType("huggingface_hub.constants")
    const.HF_HUB_CACHE = "/nonexistent-mock-cache"
    hub.HfApi, hub.errors, hub.constants = HfApi, err, const
    return {"huggingface_hub": hub, "huggingface_hub.errors": err, "huggingface_hub.constants": const}


def kaggle_secrets_module():
    class UserSecretsClient:
        def get_secret(self, label):
            if CONFIG["token"] and label == "HF_TOKEN":
                return CONFIG["token"]
            raise RuntimeError(f"secret {label} not found")

    m = types.ModuleType("kaggle_secrets")
    m.UserSecretsClient = UserSecretsClient
    return {"kaggle_secrets": m}


class FakeTok:
    eos_token_id, pad_token_id = 0, 0

    def __init__(self, drop_system=False):
        self.drop_system = drop_system                    # a chat template that swallows the system prompt (render gate must catch it)

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False, **kw):
        if self.drop_system:
            msgs = [m for m in msgs if m["role"] != "system"]
        s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs) + "<|im_start|>assistant\n"
        return s + ("<think>\n\n</think>\n\n" if kw.get("enable_thinking") is False else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(text.encode("utf-8"))}


def transformers_module():
    class AutoTokenizer:
        @staticmethod
        def from_pretrained(repo, revision=None, **k):
            return FakeTok(repo in CONFIG["bad_template"])

    m = types.ModuleType("transformers")
    m.AutoTokenizer = AutoTokenizer
    return {"transformers": m}


def _answer(prompt_text, seed, behaviour):
    """What the mock model says to one rendered prompt."""
    sysm = re.search(r"<\|im_start\|>system\n(.*?)<\|im_end\|>\n<\|im_start\|>user\n", prompt_text, re.S).group(1)
    d = ast.literal_eval(re.search(r"The dictionary to maintain:\n(\{.*\})\nReady", sysm).group(1))
    turns = re.findall(r"<\|im_start\|>(user|assistant)\n(.*?)<\|im_end\|>\n", prompt_text[prompt_text.index("<|im_start|>user"):], re.S)
    key = turns[-1][1]
    asst = [c for r, c in turns if r == "assistant"]
    two = "<A>total_A</A>" in sysm
    pct = seed % 100
    n_turn = len(asst) + 1
    if two:
        pa, pb = ((int(x) for x in re.match(r"<A>(-?\d+)</A><B>(-?\d+)</B>", asst[-1]).groups()) if asst else (0, 0))
        a, b = pa + d[key][0], pb + d[key][1]
    else:
        pa = int(re.match(r"<answer>(-?\d+)</answer>", asst[-1]).group(1)) if asst else 0
        a = pa + d[key]
    fail, acc = behaviour.get("fail", 0), behaviour.get("acc", lambda t: 100)(n_turn)
    if pct < fail:
        text = "I think the answer is probably about " + str(a)
    elif pct < fail + acc:
        text = f"<A>{a}</A><B>{b}</B>" if two else f"<answer>{a}</answer>"
    else:
        text = f"<A>{a + 1}</A><B>{b - 1}</B>" if two else f"<answer>{a + 1}</answer>"
    return ("<think>hmm</think>" if behaviour.get("think") else "") + text


def vllm_modules():
    class SamplingParams:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class LLM:
        def __init__(self, **kw):
            CONFIG["llm_calls"].append(kw)
            if kw["model"] in CONFIG["crash"]:
                raise RuntimeError("CUDA out of memory (mock)")
            self.repo = kw["model"]

        def generate(self, prompts, params, use_tqdm=False):
            b = CONFIG["models"].get(self.repo, {})
            out = []
            for p, sp in zip(prompts, params):
                CONFIG["gen_calls"].append({"model": self.repo, "temperature": sp.temperature, "top_p": sp.top_p, "max_tokens": sp.max_tokens,
                                            "stop": sp.stop_token_ids})
                ids = p["prompt_token_ids"]
                t = _answer(bytes(ids).decode("utf-8"), sp.seed, b) if len(ids) > 200 else "OK"
                out.append(types.SimpleNamespace(outputs=[types.SimpleNamespace(text=t, token_ids=list(t.encode()), finish_reason="stop")]))
            return out

        def reset_prefix_cache(self):
            CONFIG["cache_resets"] += 1
            return True

    v, inp = types.ModuleType("vllm"), types.ModuleType("vllm.inputs")
    v.__version__, v.LLM, v.SamplingParams, v.inputs = "0.26.0", LLM, SamplingParams, inp
    inp.TokensPrompt = lambda prompt_token_ids: {"prompt_token_ids": prompt_token_ids}
    return {"vllm": v, "vllm.inputs": inp}


def all_modules(with_secret=True):
    m = {**hub_module(), **vllm_modules(), **transformers_module()}
    if with_secret:
        m.update(kaggle_secrets_module())
    return m
