"""GPU part (README D1-D8, amendments A1-A6). Kaggle, one model per process:
    python -m ec.gpu --model q15 --phase smoke   --out OUT      (README A6: 20 samples of a and c_self_k8, throughput, estimate)
    python -m ec.gpu --model q15 --phase freerun --out OUT
    python -m ec.gpu --model q15 --phase inject  --out OUT
    python -m ec.gpu --model q3think --phase think --out OUT
Every finished unit is a file with a .sha256 sidecar and is skipped on a rerun (resume)."""
import argparse, hashlib, json, math, os, re, shutil, sys, time
from pathlib import Path

from ec import histories as H
from ec.selection import PARAMS_B as SEL_PARAMS_B
from ec.task import CODE_COMMIT, classify, is_new_error, key_sets, load_dictionary, parse, start_template

MODELS = {   # tag: (repo, revision, tensor_parallel, thinking)
    "q15": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", 1, False),
    "q3": ("Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1", 1, False),
    "q7": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28", 2, False),
    "l3": ("meta-llama/Llama-3.2-3B-Instruct", "0cb88a4f764b7a12671c53f0838cd831a0843b95", 1, False),
    "p35": ("microsoft/Phi-3.5-mini-instruct", "2fe192450127e6a83f7441aef6e3ca586c338b77", 1, False),   # README A4
    "q14a": ("Qwen/Qwen2.5-14B-Instruct-AWQ", "539535859b135b0244c91f3e59816150c8056698", 2, False),     # README A8 (4-bit)
    "qw3_8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", 2, False),               # README A10, non-thinking
    "qw3_14a": ("Qwen/Qwen3-14B-AWQ", "31c69efc29464b6bb0aee1398b5a7b50a99340c3", 2, False),         # README A10, non-thinking, 4-bit
    "q3think": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", 1, True),
}
PARAMS_B = {**SEL_PARAMS_B, "q3think": 1.72}
QWEN3_NOTHINK = ("qw3_8b", "qw3_14a")   # README A10: Qwen3 with enable_thinking=False (template's empty <think></think> stub)
NOTHINK_STUB = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
SLOT4 = ("l3", "p35")            # 4th non-thinking model: Llama if available, else Phi-3.5 (README A4)
MAIN = ("q15", "q3", "q7")
NONTHINK_ALL = ("q15", "q3", "q7", "l3", "p35", "q14a", "qw3_8b", "qw3_14a")
DECODING = {"t07": 0.7, "greedy": 0.0}          # README A8: per-model main decoding chosen by the headroom check
N_HEADROOM, HEADROOM_ROLLOUTS = 40, 20
N_INJECT, N_THINK, N_SMOKE = 400, 200, 20
TEMP, MAX_TOK, MAX_TOK_THINK, MIN_TOK = 0.7, 64, 4096, 2
FREERUN_ROLLOUTS, FREERUN_BATCH, FREERUN_MAX, POOL_MIN, POOL_FLOOR = 100, 100, 300, 30, 10
LLAMA_DATE = "26 Jul 2024"
LEN_TOL = 0.01                   # README A1: k=8 vs clean prompt length within 1%


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def write_jsonl(path, recs):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)
    Path(str(path) + ".sha256").write_text(sha256(path) + "\n")


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1))
    Path(str(path) + ".sha256").write_text(sha256(path) + "\n")


def done(path):
    p, s = Path(path), Path(str(path) + ".sha256")
    return p.exists() and s.exists() and s.read_text().split()[0] == sha256(p)


def req_seed(sample, extra=0):
    """Per-request sampling seed: the same sample gets the same seed in every condition (common random numbers)."""
    return (1_000_003 * sample + 7919 * extra + 20261128) % (2**31 - 1)


def stop_ids(repo, rev, tok):
    """Stop tokens = tokenizer EOS + the model's generation_config eos list (Phi-3.5's turn end <|end|> is only in the
    latter). Passed explicitly because vLLM runs with generation_config='vllm' (model sampling defaults ignored)."""
    ids = set()
    try:
        from transformers import GenerationConfig
        e = GenerationConfig.from_pretrained(repo, revision=rev).eos_token_id
        ids |= set(e if isinstance(e, list) else [e])
    except Exception:                                           # noqa: BLE001
        pass
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    return sorted(i for i in ids if i is not None)


# ---------------- prompt rendering ----------------
class Renderer:
    def __init__(self, tok, tag):
        self.tok, self.tag = tok, tag
        self.kw = ({"date_string": LLAMA_DATE} if tag == "l3" else {"enable_thinking": False} if tag in QWEN3_NOTHINK
                   else {"enable_thinking": True} if MODELS[tag][3] else {})

    def text(self, msgs, keep_reasoning=False):
        if keep_reasoning:
            return self.manual_chatml(msgs)
        return self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **self.kw)

    @staticmethod
    def manual_chatml(msgs):
        """Qwen3 'kept' variant: the official template drops <think> blocks of earlier turns, so we render ChatML by hand
        (format checked against the template in gate_render)."""
        s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
        return s + "<|im_start|>assistant\n"

    def ids(self, msgs, keep_reasoning=False):
        return self.tok(self.text(msgs, keep_reasoning), add_special_tokens=False)["input_ids"]

    def count(self, s):
        return len(self.tok(s, add_special_tokens=False)["input_ids"])


def gate_render(rd, system, hist):
    msgs = H.messages(system, hist)
    t = rd.text(msgs)
    # Llama's template trims the system message, dropping the prompt's final "\n\n"; that is accepted (README log).
    g = {"system_verbatim_up_to_trailing_whitespace": system.strip() in t, "all_keys_present": all(u in t for u, _ in hist["turns"]),
         "n_answers": t.count("<answer>") == system.count("<answer>") + H.N_TURNS}
    if rd.tag == "l3":
        g["llama_date_pinned"] = f"Today Date: {LLAMA_DATE}" in t
    if MODELS[rd.tag][3]:
        g["manual_chatml_equals_template_when_stripped"] = rd.manual_chatml(msgs) == t
    if rd.tag in QWEN3_NOTHINK:      # README A10: the only think tag is the template's empty non-thinking stub at the end
        g["qwen3_nonthinking_stub_only"] = t.endswith(NOTHINK_STUB) and t.count("<think>") == 1 and t.count("</think>") == 1
    return {"pass": all(g.values()), "system_exact_incl_trailing_newlines": system in t, **g}


# ---------------- backends ----------------
def engine_kwargs(tp):
    """README A11.1: extra vLLM engine settings. TP > 1 on Kaggle T4x2: custom all-reduce off (it crashed in CUDA graph capture,
    vLLM 0.26.0) and eager mode (with CUDA graphs every 2-GPU model ran out of memory in the A10 headroom check). This is the
    only setting tried: no retry with other settings, no transformers fallback in the full run."""
    return {"disable_custom_all_reduce": True, "enforce_eager": True} if tp > 1 else {}


def gpu_names():
    try:
        import torch
        return [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:                                           # noqa: BLE001
        return []


def engine_signature(meta):
    """README A11.1: what must be identical for all of a model's data (stored in engine_<model>.json and in every record)."""
    b = meta["backend"]
    return {"backend": b["name"], "version": b["version"], "engine_kwargs": b.get("engine_kwargs", {}),
            "tensor_parallel_size": b.get("tensor_parallel_size"), "dtype": "float16", "gpu": meta.get("gpu", [])}


def engine_lock(out, tag, sig):
    """README A11.1: the first full-run phase of a model writes engine_<model>.json; every later phase (also after a resume) must
    have the identical signature. Returns None if OK, else a message (the caller stops the model)."""
    p = Path(out) / f"engine_{tag}.json"
    if done(p):
        old = json.loads(p.read_text())
        return None if old == sig else f"engine signature differs from the one this model's data was made with: {old} vs {sig}"
    if p.exists():
        return f"{p.name} exists but its checksum does not verify"
    write_json(p, sig)
    return None


def _vllm_cleanup():
    import gc
    try:
        from vllm.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
        destroy_model_parallel(); destroy_distributed_environment()
    except Exception:                                           # noqa: BLE001
        pass
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:                                           # noqa: BLE001
        pass


class VLLMBackend:
    name = "vllm"

    def __init__(self, repo, rev, tp, max_len, stop):
        import vllm
        from vllm import LLM
        self.version, self.stop = vllm.__version__, stop
        self.engine_kwargs = engine_kwargs(tp)
        self.llm = LLM(model=repo, revision=rev, tokenizer_revision=rev, dtype="half", tensor_parallel_size=tp,
                       enable_prefix_caching=True, max_model_len=max_len, gpu_memory_utilization=0.90,
                       generation_config="vllm", seed=20261128, trust_remote_code=False, **self.engine_kwargs)

    def params(self, temperature, max_tokens, seed):
        from vllm import SamplingParams
        return SamplingParams(temperature=temperature, top_p=1.0, min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0,
                              frequency_penalty=0.0, max_tokens=max_tokens, min_tokens=MIN_TOK, seed=seed,
                              stop_token_ids=self.stop, skip_special_tokens=True)

    def generate(self, prompts, temperature, max_tokens, seeds):
        from vllm.inputs import TokensPrompt
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts],
                                 [self.params(temperature, max_tokens, s) for s in seeds], use_tqdm=False)
        return [(o.outputs[0].text, len(o.outputs[0].token_ids), o.outputs[0].finish_reason) for o in outs]


class HFBackend:
    """transformers fallback with its OWN decoding loop (README A6): batched forward passes, but every row samples from
    softmax(logits / T) with its own torch.Generator seeded from that sample's seed, so sampling is paired across
    conditions and does not depend on batch composition. No top-k/top-p/penalties; stop tokens masked for MIN_TOK steps."""
    name = "hf"

    def __init__(self, repo, rev, tp, max_len, stop, model=None, tok=None, bs=8):
        import torch, transformers
        from transformers import AutoModelForCausalLM
        self.torch, self.version, self.bs = torch, transformers.__version__, bs
        self.m = model if model is not None else AutoModelForCausalLM.from_pretrained(
            repo, revision=rev, dtype=torch.float16, device_map="auto", trust_remote_code=False).eval()
        self.stop = list(stop)
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else self.stop[0]
        self.tok = tok

    def _batch(self, prompts, temperature, max_tokens, seeds):
        torch = self.torch
        dev = self.m.get_input_embeddings().weight.device
        L = max(len(p) for p in prompts)
        ids = torch.full((len(prompts), L), self.pad, dtype=torch.long)
        mask = torch.zeros((len(prompts), L), dtype=torch.long)
        for r, p in enumerate(prompts):
            ids[r, L - len(p):] = torch.tensor(p); mask[r, L - len(p):] = 1
        ids, mask = ids.to(dev), mask.to(dev)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        stop = torch.tensor(self.stop)
        gens, out_toks = None, [[] for _ in prompts]
        finished = torch.zeros(len(prompts), dtype=torch.bool)
        with torch.no_grad():
            o = self.m(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1)
            for step in range(max_tokens):
                lg = o.logits[:, -1, :].float()
                if gens is None:
                    gens = [torch.Generator(device=lg.device).manual_seed(int(s)) for s in seeds]
                if step < MIN_TOK:
                    lg[:, stop.to(lg.device)] = -math.inf
                if temperature > 0:
                    probs = torch.softmax(lg / temperature, dim=-1)
                    nxt = torch.cat([torch.multinomial(probs[r], 1, generator=gens[r]) for r in range(len(prompts))])
                else:
                    nxt = lg.argmax(-1)
                nxt_c = nxt.cpu()
                for r in range(len(prompts)):
                    if not finished[r]:
                        out_toks[r].append(int(nxt_c[r]))
                        if int(nxt_c[r]) in self.stop:
                            finished[r] = True
                if bool(finished.all()):
                    break
                mask = torch.cat([mask, torch.ones((len(prompts), 1), dtype=mask.dtype, device=dev)], 1)
                pos = pos[:, -1:] + 1
                o = self.m(input_ids=nxt.to(dev)[:, None], attention_mask=mask, position_ids=pos, past_key_values=o.past_key_values,
                           use_cache=True, logits_to_keep=1)
        res = []
        for toks in out_toks:
            ended = bool(toks) and toks[-1] in self.stop
            body = toks[:-1] if ended else toks
            res.append((self.tok.decode(body, skip_special_tokens=True), len(toks), "stop" if ended else "length"))
        return res

    def generate(self, prompts, temperature, max_tokens, seeds):
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        res = [None] * len(prompts)
        for b in range(0, len(order), self.bs):
            idx = order[b:b + self.bs]
            for i, r in zip(idx, self._batch([prompts[i] for i in idx], temperature, max_tokens, [seeds[i] for i in idx])):
                res[i] = r
        return res


def make_backend(choice, repo, rev, tp, max_len, meta, tok, stop, reason=""):
    """'auto': vLLM if it imports AND its engine starts, else the paired-seed transformers backend (README D7). 'vllm': vLLM or
    fail (the full run, README A11.1). One engine setting per model (engine_kwargs), no retries; the choice is printed as one
    'BACKEND:' line and stored in meta, with the GPU type."""
    meta["gpu"] = gpu_names()
    if choice in ("auto", "vllm"):
        kw = engine_kwargs(tp)
        try:
            log(f"vLLM engine start: tensor_parallel_size={tp} {kw}")
            be = VLLMBackend(repo, rev, tp, max_len, stop)
            meta["backend"] = {"name": "vllm", "version": be.version, "stop_token_ids": stop, "tensor_parallel_size": tp,
                               "engine_kwargs": kw}
            log(f"BACKEND: vllm {be.version} {kw} on {meta['gpu']}")
            return be
        except BaseException as e:                                # noqa: BLE001 (logged; README D7 fallback)
            if isinstance(e, KeyboardInterrupt):
                raise
            reason = f"vLLM could not start with {kw}: {type(e).__name__}: {e}"[:3000]
            meta["backend_vllm_error"] = reason
            _vllm_cleanup()
            if choice == "vllm":
                log(f"BACKEND: none ({reason[:500]})")
                raise
    be = HFBackend(repo, rev, tp, max_len, stop, tok=tok)
    meta["backend"] = {"name": "hf", "version": be.version, "stop_token_ids": stop, "sampling": "own loop, per-sample torch.Generator",
                       "reason": reason or "requested", "tensor_parallel_size": tp, "engine_kwargs": {}}
    log(f"BACKEND: transformers {be.version} (reason: {(reason or 'requested')[:500]})")
    return be


# ---------------- phase 0: free-running rollouts (natural error deltas) ----------------
def freerun(be, rd, system, dictionary, out, tag, meta, rollouts=None, batch=None, max_rollouts=None, pool_min=None, prefix="",
            stats=None, temp=None):
    temp = TEMP if temp is None else temp
    rollouts = FREERUN_ROLLOUTS if rollouts is None else rollouts
    batch = FREERUN_BATCH if batch is None else batch
    max_rollouts = FREERUN_MAX if max_rollouts is None else max_rollouts
    pool_min = POOL_MIN if pool_min is None else pool_min
    path, pool_path = out / f"{prefix}freerun_{tag}.jsonl", out / f"{prefix}pool_{tag}.json"
    if done(path) and done(pool_path):
        log("freerun already done"); return json.loads(pool_path.read_text())["deltas"]
    ks = key_sets(dictionary, max_rollouts, H.N_TURNS, H.PHASE0_SEED)
    recs, pool, n_roll = [], [], 0
    while n_roll < max_rollouts and (n_roll < rollouts or len(pool) < pool_min):
        bat = list(range(n_roll, min(n_roll + batch, max_rollouts)))
        msgs = {r: [{"role": "system", "content": system}] for r in bat}
        own = {r: 0 for r in bat}
        for t in range(H.N_TURNS):
            for r in bat:
                msgs[r].append({"role": "user", "content": ks[r][t]})
            prompts = [rd.ids(msgs[r]) for r in bat]
            t0 = time.time()
            res = be.generate(prompts, temp, MAX_TOK, [req_seed(r, 1000 + t) for r in bat])
            if stats is not None:
                stats["time"] += time.time() - t0; stats["prompt_tokens"] += sum(map(len, prompts))
                stats["gen_tokens"] += sum(x[1] for x in res); stats["requests"] += len(prompts)
            for r, (text, ntok, fin) in zip(bat, res):
                v = dictionary[ks[r][t]]
                p = parse(text)
                cat = classify(p, own[r], v, truncated=(fin == "length"))
                if cat == "wrong":
                    pool.append(p - (own[r] + v))
                recs.append({"rollout": r, "turn": t, "key": ks[r][t], "value": v, "own_prev": own[r], "raw": text,
                             "parsed": p if isinstance(p, int) else None, "status": p if not isinstance(p, int) else "int",
                             "category": cat, "n_out_tokens": ntok, "finish": fin, "engine": meta.get("engine_signature")})
                # history exactly as the paper's client keeps it for non-CoT models
                m = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
                msgs[r].append({"role": "assistant", "content": f"<answer>{m.group(1).strip()}</answer>" if m else "No Answer"})
                if isinstance(p, int):
                    own[r] = p
        n_roll = bat[-1] + 1
        log(f"freerun {tag}: {n_roll} rollouts, pool {len(pool)}")
    write_jsonl(path, recs)
    write_json(pool_path, {"model": tag, "rollouts": n_roll, "deltas": pool})
    meta[f"{prefix}freerun"] = {"rollouts": n_roll, "pool_size": len(pool), "temperature": temp,
                                "step_error_rate": sum(r["category"] != "correct" for r in recs) / len(recs)}
    return pool


def load_pool(out, tag):
    p = out / f"pool_{tag}.json"
    return json.loads(p.read_text())["deltas"] if done(p) else None


FOREIGN_POOLS = Path(__file__).resolve().parents[1] / "data" / "foreign_pools_a11.json"


def foreign_pool_fixed(out, tag, path=None):
    """README A11.3: foreign deltas = the foreign source's HEADROOM free-run pool, fixed in data/foreign_pools_a11.json.
    Refuses unless OUT/headroom_decision.json (checksum-verified) is the decision the file was built from and the attached
    headroom pool file (OUT/headroom/...) has the recorded SHA-256 and the same deltas. Returns (source_model, deltas)."""
    F = json.loads(Path(path or FOREIGN_POOLS).read_text(encoding="utf-8"))
    dec = Path(out) / "headroom_decision.json"
    if not done(dec):
        raise SystemExit("STOP: headroom_decision.json missing or checksum mismatch (attach the headroom output, README A11.3)")
    if sha256(dec) != F["headroom_decision_sha256"]:
        raise SystemExit(f"STOP: headroom_decision.json ({sha256(dec)[:16]}) is not the one the foreign pools were fixed for "
                         f"({F['headroom_decision_sha256'][:16]})")
    if tag not in F["sources"]:
        raise SystemExit(f"STOP: no fixed foreign pool for {tag} (A11.3 covers {sorted(F['sources'])})")
    src = F["sources"][tag]
    pf = Path(out) / src["file"]
    if not pf.exists() or sha256(pf) != src["file_sha256"] or json.loads(pf.read_text())["deltas"] != src["deltas"]:
        raise SystemExit(f"STOP: attached headroom pool {src['file']} missing or different from the fixed foreign pool (A11.3)")
    return src["source_model"], src["deltas"]


# ---------------- phase 1: injection ----------------
def length_check(recs):
    """README A1: criterion = mean prompt length of the k=8 condition within 1% of the clean condition's mean (Bar 1a compares
    condition means). Per-sample differences are reported too: digit-wise number tokenization makes single samples vary."""
    rel = [abs(r["extra_tokens_vs_clean"]) / (r["prompt_tokens"] - r["extra_tokens_vs_clean"]) for r in recs]
    mc = sum(r["prompt_tokens"] for r in recs) / len(recs)
    ma = sum(r["prompt_tokens"] - r["extra_tokens_vs_clean"] for r in recs) / len(recs)
    return {"rel_diff_of_means": abs(mc - ma) / ma, "mean_rel_diff_per_sample": sum(rel) / len(rel), "max_rel_diff_per_sample": max(rel),
            "mean_abs_token_diff": sum(abs(r["extra_tokens_vs_clean"]) for r in recs) / len(recs),
            "within_1pct": abs(mc - ma) / ma <= LEN_TOL}


def run_conditions(be, rd, system, dictionary, out, tag, meta, thinking=False, variant=None, n=None, only=None, pools=None,
                   prefix="", stats=None, decoding="t07", foreign_path=None):
    temp_main = DECODING[decoding]
    temp_alt = DECODING["greedy" if decoding == "t07" else "t07"]
    meta["decoding"] = decoding
    n = n or (N_THINK if thinking else N_INJECT)
    ks = key_sets(dictionary, n, H.N_TURNS + 1, H.SEED)
    conds = H.conditions(thinking)
    if only:
        conds = {k: v for k, v in conds.items() if k in only}
    keep = variant == "keep"
    if pools is None:
        pools = {}
        if thinking:     # README A3: same persistent injection, deltas from the pooled natural errors of the main models
            pooled = []
            for s in NONTHINK_ALL:
                pooled += load_pool(out, s) or []
            pools["pooled"] = pooled
        else:
            pools["self"] = load_pool(out, tag)
            ftag, pools["foreign"] = foreign_pool_fixed(out, tag, foreign_path)          # README A11.3
            meta["foreign_source"] = {"model": ftag, "from": "headroom free run (data/foreign_pools_a11.json)"}
        meta["pool_sizes"] = {k: (len(v) if v else 0) for k, v in pools.items()}
    base_len, empty_len = {}, {}
    for s in range(n):
        h, _ = H.condition_history("a_clean", H.conditions(thinking)["a_clean"], s, ks[s], dictionary, reasoning=keep)
        base_len[s] = len(rd.ids(H.messages(system, h), keep))
        empty = {"turns": [], "probe_key": ks[s][H.N_TURNS]}
        empty_len[s] = len(rd.ids(H.messages(system, empty), keep))
    g = gate_render(rd, system, H.condition_history("a_clean", H.conditions(thinking)["a_clean"], 0, ks[0], dictionary)[0])
    meta["gates"][f"{prefix}render{'_' + variant if variant else ''}"] = g
    log("render gate:", g)
    if not g["pass"]:
        raise SystemExit("STOP: render gate failed")
    for name, spec in conds.items():
        fname = out / (f"{prefix}inject_{tag}_{variant}_{name}.jsonl" if variant else f"{prefix}inject_{tag}_{name}.jsonl")
        if done(fname):
            continue
        if spec["kind"] in ("self", "foreign", "pooled") and (not pools.get(spec["kind"]) or len(pools[spec["kind"]]) < POOL_FLOOR):
            meta.setdefault("skipped_conditions", {})[name] = f"{spec['kind']} pool too small ({len(pools.get(spec['kind']) or [])})"
            log("SKIP", name, meta["skipped_conditions"][name]); continue
        t0 = time.time()
        hs, prompts, pos = [], [], []
        for s in range(n):
            ppt = None
            if spec["kind"] == "pad":
                ppt = math.ceil(spec["pad_turns"] * (base_len[s] - empty_len[s]) / H.N_TURNS / 8)
            h, p = H.condition_history(name, spec, s, ks[s], dictionary, pools, tag, ppt, rd.count, reasoning=keep)
            hs.append(h); pos.append(p); prompts.append(rd.ids(H.messages(system, h), keep))
        temp = temp_alt if spec.get("alt") else temp_main
        tg = time.time()
        res = be.generate(prompts, temp, MAX_TOK_THINK if thinking else MAX_TOK, [req_seed(s) for s in range(n)])
        if stats is not None:
            stats["time"] += time.time() - tg; stats["prompt_tokens"] += sum(map(len, prompts))
            stats["gen_tokens"] += sum(x[1] for x in res); stats["requests"] += len(prompts)
        recs = []
        for s, (h, p, ids, (text, ntok, fin)) in enumerate(zip(hs, pos, prompts, res)):
            parsed = parse(text, enable_thinking=thinking)
            cat = classify(parsed, h["own_prev"], h["probe_value"], h["deltas"], truncated=(fin == "length"))
            recs.append({"model": tag, "variant": variant or "", "condition": name, "kind": spec["kind"], "k": spec["k"],
                         "where": spec.get("where", "random" if spec["k"] else ""), "pad_turns": spec.get("pad_turns", 0),
                         "greedy": temp == 0.0, "alt_decoding": bool(spec.get("alt")), "temperature": temp, "sample": s, "positions": p,
                         "deltas": h["deltas"], "own_prev": h["own_prev"], "true_prev": h["true_prev"],
                         "probe_key": h["probe_key"], "probe_value": h["probe_value"], "prompt_tokens": len(ids),
                         "extra_tokens_vs_clean": len(ids) - base_len[s], "raw": text, "n_out_tokens": ntok, "finish": fin,
                         "parsed": parsed if isinstance(parsed, int) else None,
                         "status": "int" if isinstance(parsed, int) else parsed, "category": cat,
                         "new_error": is_new_error(cat), "new_error_strict": is_new_error(cat, strict=True),
                         "engine": meta.get("engine_signature")})
        if spec["k"] == 8 and spec["kind"] != "pad":
            lc = length_check(recs)
            meta["gates"].setdefault(f"{prefix}length_k8_vs_clean{'_' + variant if variant else ''}", {})[name] = lc
            log(f"length check {name} vs a_clean:", lc)
        write_jsonl(fname, recs)
        meta["timings_s"][fname.name] = time.time() - t0
        log(f"{fname.name}: new-error rate {sum(r['new_error'] for r in recs) / n:.3f}, corrections "
            f"{sum(r['category'] == 'correction' for r in recs) / n:.3f} ({time.time() - t0:.0f}s)")
        save_meta(out, tag, meta)


def save_meta(out, tag, meta):
    (out / f"meta_{tag}.json").write_text(json.dumps(meta, indent=1))


# ---------------- smoke test (README A6) ----------------
def smoke(be, rd, system, dictionary, out, tag, meta, n=N_SMOKE):
    sd = out / "smoke"; sd.mkdir(exist_ok=True)
    rep = {"model": tag, "backend": meta["backend"], "n": n}
    fr = {"time": 0.0, "prompt_tokens": 0, "gen_tokens": 0, "requests": 0}
    pool = freerun(be, rd, system, dictionary, sd, tag, meta, rollouts=n, batch=n, max_rollouts=n, pool_min=0, stats=fr)
    rep["freerun_throughput"] = {**fr, "prompt_tok_per_s": fr["prompt_tokens"] / fr["time"], "gen_tok_per_s": fr["gen_tokens"] / fr["time"]}
    use_pool = len(pool) >= 1
    pools = {"self": pool} if use_pool else {"self": None}
    if not use_pool:      # smoke only: no natural errors in 20 rollouts -> paper-style noise deltas, flagged
        pools = {"self": [d for d in range(-10, 11) if d]}
    rep["self_pool"] = {"natural_deltas": len(pool), "used": "natural" if use_pool else "noise (smoke only)"}
    st = {"time": 0.0, "prompt_tokens": 0, "gen_tokens": 0, "requests": 0}
    global POOL_FLOOR
    floor, POOL_FLOOR = POOL_FLOOR, 1
    try:
        run_conditions(be, rd, system, dictionary, sd, tag, meta, n=n, only=("a_clean", "c_self_k8"), pools=pools, stats=st)
    finally:
        POOL_FLOOR = floor
    rep["inject_throughput"] = {**st, "prompt_tok_per_s": st["prompt_tokens"] / st["time"], "gen_tok_per_s": st["gen_tokens"] / st["time"]}
    A = [json.loads(l) for l in open(sd / f"inject_{tag}_a_clean.jsonl")]
    C = [json.loads(l) for l in open(sd / f"inject_{tag}_c_self_k8.jsonl")]
    rep["rates"] = {c: {"new_error": sum(r["new_error"] for r in R) / n, "correction": sum(r["category"] == "correction" for r in R) / n,
                        "format_failure": sum(r["category"] in ("noop", "invalid", "truncated") for r in R) / n}
                    for c, R in (("a_clean", A), ("c_self_k8", C))}
    rep["length_k8_vs_clean"] = length_check(C)
    # paired seeds: same prompts + seeds again (same batch), and in reversed order (different batch composition)
    ks = key_sets(dictionary, n, H.N_TURNS + 1, H.SEED)
    prompts = [rd.ids(H.messages(system, H.condition_history("a_clean", {"kind": "clean", "k": 0}, s, ks[s], dictionary)[0]))
               for s in range(n)]
    seeds = [req_seed(s) for s in range(n)]
    again = be.generate(prompts, TEMP, MAX_TOK, seeds)
    rev = be.generate(prompts[::-1], TEMP, MAX_TOK, seeds[::-1])[::-1]
    other = be.generate(prompts, TEMP, MAX_TOK, [req_seed(s, 77) for s in range(n)])
    first = [r["raw"] for r in A]
    rep["paired_seeds"] = {"same_seed_same_order_identical": sum(a == b[0] for a, b in zip(first, again)) / n,
                           "same_seed_reversed_order_identical": sum(a == b[0] for a, b in zip(first, rev)) / n,
                           "different_seed_identical": sum(a == b[0] for a, b in zip(first, other)) / n}
    rep["estimate"] = estimate(rd, system, dictionary, tag, rep)
    write_json(sd / "smoke_report.json", rep)
    return rep


def estimate(rd, system, dictionary, tag, rep):
    """Rough full-run time from the smoke throughput (README A6). Prompt work per model is counted exactly for the
    injection phase (all 20 conditions x 400 histories, rendered and tokenized) and approximately for the free run;
    other models are scaled by parameter count (7B on 2 GPUs: /1.6). Thinking: generation-bound, very rough."""
    ks = key_sets(dictionary, N_INJECT, H.N_TURNS + 1, H.SEED)
    conds = H.conditions()
    pools = {"self": [1, -1], "foreign": [1, -1]}
    inj_tokens = 0
    for name, spec in conds.items():
        for s in range(N_INJECT):
            ppt = None
            if spec["kind"] == "pad":
                ppt = 20 * spec["pad_turns"] // 8 + 1         # approximate per-position target (exact value only changes padding)
            h, _ = H.condition_history(name, spec, s, ks[s], dictionary, pools, tag, ppt, lambda x: len(x) // 4)
            inj_tokens += len(rd.ids(H.messages(system, h)))
    e = len(rd.ids(H.messages(system, {"turns": [], "probe_key": ks[0][H.N_TURNS]})))
    full = len(rd.ids(H.messages(system, H.condition_history("a_clean", {"kind": "clean", "k": 0}, 0, ks[0], dictionary)[0])))
    per_turn = (full - e) / H.N_TURNS
    fr_tokens = FREERUN_ROLLOUTS * sum(e + per_turn * t for t in range(H.N_TURNS))
    inj_rate, fr_rate = rep["inject_throughput"]["prompt_tok_per_s"], rep["freerun_throughput"]["prompt_tok_per_s"]
    base_h = (inj_tokens / inj_rate + fr_tokens / fr_rate) / 3600
    per_model = {}
    for m in ("q15", "q3", "q7", "l3"):
        f = PARAMS_B[m] / PARAMS_B["q15"] / (1.6 if MODELS[m][2] == 2 else 1.0)
        per_model[m] = base_h * f + 0.15          # + ~9 min download/load
    think_gen = 2 * 6 * N_THINK * 800              # 2 variants x 6 conditions x 200 x ~800 thinking tokens (assumption)
    gen_rate = rep["inject_throughput"]["gen_tok_per_s"] * max(1.0, N_INJECT / rep["n"]) ** 0.5   # larger batches decode faster
    per_model["q3think (rough)"] = think_gen / gen_rate / 3600 * PARAMS_B["q3think"] / PARAMS_B["q15"] + 0.1
    total = sum(per_model.values())
    return {"injection_prompt_tokens_q15": inj_tokens, "freerun_prompt_tokens_q15_approx": int(fr_tokens), "hours_per_model": per_model,
            "total_hours": total, "sessions_of_12h_needed": math.ceil(total / 11.5),
            "share_of_30h_weekly_quota": total / 30,
            "assumptions": "time scales with parameter count; vLLM prefix-cache gains at n=20 carry over to n=400; Kaggle counts "
                           "T4x2 session time against the weekly GPU quota (check your quota page); thinking ~800 tokens per probe"}


# ---------------- headroom check (README A8, A10) ----------------
def has_think(text):
    return "<think>" in text or "</think>" in text


def parity(be, rd, system, dictionary, out, tag, meta, n=None):
    """README A10 backend parity: the headroom check's greedy turn-0 prompts and clean-probe prompts (same token ids) on this
    backend. Writes parity/parity_{backend}_{tag}.jsonl (raw outputs) and parity/prompts_{tag}.jsonl (exact rendered text and
    token ids, for offline comparison). Compare two backends with ec.selection.parity_compare."""
    n = n or N_HEADROOM
    pd = out / "parity"; pd.mkdir(exist_ok=True)
    ks = key_sets(dictionary, n, H.N_TURNS + 1, H.SEED)
    items = []
    for s in range(n):
        items.append({"kind": "turn0", "sample": s, "msgs": H.messages(system, {"turns": [], "probe_key": ks[s][0]}),
                      "expected": dictionary[ks[s][0]]})
    for s in range(n):
        h, _ = H.condition_history("a_clean", {"kind": "clean", "k": 0}, s, ks[s], dictionary)
        items.append({"kind": "clean", "sample": s, "msgs": H.messages(system, h), "expected": h["own_prev"] + h["probe_value"]})
    texts = [rd.text(it["msgs"]) for it in items]
    ids = [rd.ids(it["msgs"]) for it in items]
    pp = pd / f"prompts_{tag}.jsonl"
    if not done(pp):
        write_jsonl(pp, [{"kind": it["kind"], "sample": it["sample"], "expected": it["expected"], "text": t, "ids": i}
                         for it, t, i in zip(items, texts, ids)])
    res = be.generate(ids, 0.0, MAX_TOK, [req_seed(it["sample"], 500 if it["kind"] == "turn0" else 0) for it in items])
    recs = [{"kind": it["kind"], "sample": it["sample"], "expected": it["expected"], "raw": x[0], "parsed": p if isinstance(p, int) else None,
             "correct": p == it["expected"], "n_out_tokens": x[1], "finish": x[2]}
            for it, x in zip(items, res) for p in [parse(x[0])]]
    name = meta["backend"]["name"]
    write_jsonl(pd / f"parity_{name}_{tag}.jsonl", recs)
    for k in ("turn0", "clean"):
        R = [r for r in recs if r["kind"] == k]
        log(f"parity {tag} {name} {k}: accuracy {sum(r['correct'] for r in R) / len(R):.3f} (greedy, n={len(R)})")
    return recs



def _boot_ci(x, b=10_000, seed=20261128):
    import numpy as np
    x = np.asarray(x, float)
    m = x[np.random.default_rng(seed).integers(0, len(x), size=(b, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def headroom(be, rd, system, dictionary, out, tag, meta, n=None, rollouts=None):
    """Clean-only check per decoding: new-error rate at the injection measurement point (probe after 50 clean turns, main key
    sets 0..n-1), turn-0 lookup accuracy, free-run step accuracy (rollouts x 50 turns), throughput and a full-run time estimate.
    Never runs an injected condition."""
    n = n or N_HEADROOM
    rollouts = rollouts or HEADROOM_ROLLOUTS
    hd = out / "headroom"; hd.mkdir(exist_ok=True)
    ks = key_sets(dictionary, n, H.N_TURNS + 1, H.SEED)
    rep = {"model": tag, "backend": meta["backend"], "n": n, "rollouts": rollouts}
    clean_prompts, hs = [], []
    for s in range(n):
        h, _ = H.condition_history("a_clean", {"kind": "clean", "k": 0}, s, ks[s], dictionary)
        hs.append(h); clean_prompts.append(rd.ids(H.messages(system, h)))
    t0_prompts = [rd.ids(H.messages(system, {"turns": [], "probe_key": ks[s][0]})) for s in range(n)]
    g = gate_render(rd, system, hs[0])
    t0_text = rd.text(H.messages(system, {"turns": [], "probe_key": ks[0][0]}))
    if rd.tag in QWEN3_NOTHINK:          # README A10: turn-0 prompt too
        g["qwen3_nonthinking_stub_only_turn0"] = t0_text.endswith(NOTHINK_STUB) and t0_text.count("<think>") == 1
        g["pass"] = g["pass"] and g["qwen3_nonthinking_stub_only_turn0"]
    meta["gates"]["headroom_render"] = rep["render_gate"] = g
    log("render gate:", g)
    if not g["pass"]:
        raise SystemExit("STOP: render gate failed")
    for dec, temp in DECODING.items():
        t = time.time()
        res = be.generate(clean_prompts, temp, MAX_TOK, [req_seed(s) for s in range(n)])
        dt = time.time() - t
        cats = [classify(parse(x[0]), h["own_prev"], h["probe_value"], (), truncated=(x[2] == "length")) for h, x in zip(hs, res)]
        err = [c != "correct" for c in cats]
        r0 = be.generate(t0_prompts, temp, MAX_TOK, [req_seed(s, 500) for s in range(n)])
        t0_ok = [parse(x[0]) == dictionary[ks[s][0]] for s, x in enumerate(r0)]
        # raw outputs kept so every headroom number can be re-scored offline (tools/rescore_headroom.py)
        write_jsonl(hd / f"{dec}_clean_{tag}.jsonl", [
            {"sample": s, "probe_key": h["probe_key"], "probe_value": h["probe_value"], "own_prev": h["own_prev"],
             "expected": h["own_prev"] + h["probe_value"], "raw": x[0], "n_out_tokens": x[1], "finish": x[2], "category": c}
            for s, (h, x, c) in enumerate(zip(hs, res, cats))])
        write_jsonl(hd / f"{dec}_turn0_{tag}.jsonl", [
            {"sample": s, "key": ks[s][0], "expected": dictionary[ks[s][0]], "raw": x[0], "n_out_tokens": x[1], "finish": x[2],
             "correct": ok} for s, (x, ok) in enumerate(zip(r0, t0_ok))])
        st = {"time": 0.0, "prompt_tokens": 0, "gen_tokens": 0, "requests": 0}
        freerun(be, rd, system, dictionary, hd, tag, meta, rollouts=rollouts, batch=rollouts, max_rollouts=rollouts, pool_min=0,
                prefix=f"{dec}_", stats=st, temp=temp)
        fr = [json.loads(l) for l in open(hd / f"{dec}_freerun_{tag}.jsonl")]
        think = sum(has_think(x[0]) for x in list(res) + list(r0)) + sum(has_think(r["raw"]) for r in fr)
        rep[dec] = {"think_tag_outputs": think, "outputs_checked_for_think": 2 * n + len(fr),"temperature": temp, "clean_new_error": sum(err) / n, "clean_new_error_ci": _boot_ci(err),
                    "clean_format_failure": sum(c in ("noop", "invalid", "truncated") for c in cats) / n,
                    "turn0_accuracy": sum(t0_ok) / n, "freerun_step_accuracy": sum(r["category"] == "correct" for r in fr) / len(fr),
                    "freerun_natural_errors": sum(r["category"] == "wrong" for r in fr),
                    "clean_prompt_tok_per_s": sum(map(len, clean_prompts)) / dt,
                    "freerun_prompt_tok_per_s": st["prompt_tokens"] / st["time"] if st["time"] else None}
        log(f"headroom {tag} {dec}: clean new-error {rep[dec]['clean_new_error']:.3f} {rep[dec]['clean_new_error_ci']}, "
            f"turn-0 acc {rep[dec]['turn0_accuracy']:.3f}, free-run step acc {rep[dec]['freerun_step_accuracy']:.3f}, "
            f"outputs with <think>/</think>: {think} of {2 * n + len(fr)}")
    # full-run time estimate from this model's own throughput (injection prompts counted exactly; free run approx.)
    conds = H.conditions()
    inj = 0
    pools = {"self": [1, -1], "foreign": [1, -1]}
    for name, spec in conds.items():
        for s in range(n):
            ppt = 20 * spec["pad_turns"] // 8 + 1 if spec["kind"] == "pad" else None
            h, _ = H.condition_history(name, spec, s, ks[s], dictionary, pools, tag, ppt, lambda x: len(x) // 4)
            inj += len(rd.ids(H.messages(system, h)))
    inj = inj * N_INJECT / n                     # tokenized the first n histories of every condition; scaled to 400
    e = t0_prompts and len(t0_prompts[0])
    per_turn = (sum(map(len, clean_prompts)) / n - e) / H.N_TURNS
    fr_tokens = FREERUN_ROLLOUTS * sum(e + per_turn * t for t in range(H.N_TURNS))
    rates = rep["t07"]
    hours = (inj / rates["clean_prompt_tok_per_s"] + fr_tokens / (rates["freerun_prompt_tok_per_s"] or rates["clean_prompt_tok_per_s"])) / 3600 + 0.15
    rep["estimate"] = {"injection_prompt_tokens": int(inj), "freerun_prompt_tokens_approx": int(fr_tokens), "full_run_hours": hours,
                       "note": "from this model's measured throughput at n=40 (conservative: the full run batches 400 prompts)"}
    write_json(hd / f"headroom_{tag}.json", rep)
    return rep


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS)); ap.add_argument("--out", required=True)
    ap.add_argument("--phase", required=True, choices=["smoke", "headroom", "parity", "freerun", "inject", "think"])
    ap.add_argument("--decoding", default="t07", choices=list(DECODING), help="main decoding (README A8; from headroom_decision.json)")
    ap.add_argument("--backend", default="auto", choices=["auto", "vllm", "hf"])
    ap.add_argument("--backend-reason", default="", help="why the caller chose 'hf' (logged)")
    ap.add_argument("--delete-weights", action="store_true", help="remove the model from the HF cache afterwards (disk)")
    return ap


def main():
    a = build_parser().parse_args()
    from transformers import AutoTokenizer
    repo, rev, tp, thinking = MODELS[a.model]
    assert thinking == (a.phase == "think")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    mp = out / f"meta_{a.model}.json"
    meta = json.loads(mp.read_text()) if mp.exists() else {"model": a.model, "repo": repo, "revision": rev, "gates": {},
                                                            "timings_s": {}, "paper_code_commit": CODE_COMMIT}
    meta.setdefault("runs", []).append({"phase": a.phase, "started": time.strftime("%Y-%m-%d %H:%M:%S")})
    dictionary = load_dictionary()
    system = start_template(dictionary)
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    rd = Renderer(tok, a.model)
    stop = stop_ids(repo, rev, tok)
    be = make_backend(a.backend if not thinking else ("vllm" if a.backend == "auto" else a.backend), repo, rev, tp, 8192, meta, tok, stop,
                      a.backend_reason)
    log("backend:", meta["backend"])
    meta["engine_signature"] = engine_signature(meta)
    if a.phase in ("freerun", "inject"):                 # README A11.1: one engine signature per model in the full run
        msg = engine_lock(out, a.model, meta["engine_signature"])
        if msg:
            log("STOP (engine lock):", msg)
            sys.exit(3)
    t0 = time.time()
    if a.phase == "smoke":
        rep = smoke(be, rd, system, dictionary, out, a.model, meta)
        print("SMOKE REPORT", json.dumps(rep, indent=1))
    elif a.phase == "headroom":
        rep = headroom(be, rd, system, dictionary, out, a.model, meta)
        print("HEADROOM REPORT", json.dumps(rep, indent=1))
    elif a.phase == "parity":
        parity(be, rd, system, dictionary, out, a.model, meta)
    elif a.phase == "freerun":
        freerun(be, rd, system, dictionary, out, a.model, meta, temp=DECODING[a.decoding])
    elif a.phase == "inject":
        run_conditions(be, rd, system, dictionary, out, a.model, meta, decoding=a.decoding)
    else:
        for variant in ("strip", "keep"):
            run_conditions(be, rd, system, dictionary, out, a.model, meta, thinking=True, variant=variant)
    meta["timings_s"][f"phase_{a.phase}"] = time.time() - t0
    if a.phase == "parity":
        save_meta(out / "parity", f"{a.model}_{meta['backend']['name']}", meta)
    else:
        save_meta(out / a.phase if a.phase in ("smoke", "headroom") else out, a.model, meta)
    if a.delete_weights:
        from huggingface_hub import constants
        d = Path(constants.HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))
        shutil.rmtree(d, ignore_errors=True)
    log("DONE", a.model, a.phase)


if __name__ == "__main__":
    main()
