"""Stage 2 PILOT (results/stage2_prereg_DRAFT_v0.md, headroom rule + section 4 calibration). THROW-AWAY: never merged into
confirmatory results, written under results/pilot/ only (assert_pilot_dir), on seeds from data/stage2_pilot_seeds.json (checked
for overlap with Stage 1 / 1c / confirmatory seeds before anything runs).
  Task A  Sinha's running sum (their dict_sum_util.py imported from the pinned clone, never copied), p = 0, T = 0.7, top-p = 0.8,
          n = 100 per target turn in {50, 75, 100}; G1 accuracy with a Wilson 95% CI and parse failures; headroom band 25-90%.
  Task B  two-register running sum (prereg section 4), p = 0, greedy, n = 100, T_B in {30, 50, 75, 100}; per-register G1 / G2.
  Both    vLLM with disable_custom_all_reduce=True and enforce_eager=True; throughput per model and turn; think-tag check.
    python -m ec.pilot run --tag qw3_8b --repo Qwen/Qwen3-8B --revision SHA --family qwen3 --out OUT/results/pilot --paper-dir DIR
    python -m ec.pilot summary --out OUT/results/pilot
Pure parts (seeds -> histories, parsing, grading, summary) are tested by tests/test_stage2_pilot.py."""
import argparse, json, math, random, re, shutil, sys, time
from pathlib import Path

from ec import gpu as G, pilot_seeds as PS, sinha as S
from ec.task import INVALID, NOOP, load_dictionary, start_template

DATA = Path(__file__).resolve().parents[1] / "data"
TEMPLATE_B = DATA / "stage2_taskB_template.txt"
PLACEHOLDER = "{DICTIONARY}"
TURNS_A, TURNS_B, N = (50, 75, 100), (30, 50, 75, 100), 100
BAND, B_MIN_ACC = (0.25, 0.90), 0.50                    # headroom band (prereg, decisions) and Task B clean per-register bar
MAX_LEN, MAX_TOK, MIN_TOK = 8192, S.MAX_TOK, S.MIN_TOK
ENGINE_KWARGS = {"disable_custom_all_reduce": True, "enforce_eager": True}     # for every model, not only tp > 1
EXIT_GATE = 4                                            # exit code: render gate failed (model skipped, not a crash)
MARKER = "PILOT_THROWAWAY.json"


class RenderGateError(RuntimeError):
    pass


# ---------------- small helpers ----------------
def wilson(k, n, z=1.959964):
    """Wilson 95% interval for k successes in n trials."""
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def assert_pilot_dir(out):
    """Pilot outputs are saved under results/pilot/ only: the folder must be named pilot inside a folder named results."""
    out = Path(out)
    if out.name != "pilot" or out.parent.name != "results":
        raise SystemExit(f"STOP: pilot outputs go under results/pilot/ only (got {out})")
    out.mkdir(parents=True, exist_ok=True)
    marker = out / MARKER
    if not marker.exists():
        marker.write_text(json.dumps({"pilot": True, "throwaway": True, "rule": "never merge into confirmatory results"}, indent=1))
    return out


def is_pilot_folder(folder):
    """True for a pilot output folder: it holds the PILOT_THROWAWAY.json marker (also in a sub-folder) or is inside a folder named
    'pilot'. Used by tools/merge_team.py: pilot data is never merged into confirmatory results."""
    folder = Path(folder)
    return (folder / MARKER).exists() or any(folder.rglob(MARKER)) or "pilot" in {x.lower() for x in folder.resolve().parts}


def key_sequences_for(dictionary, seeds, horizon=S.HORIZON):
    """One key sequence per sample, from that sample's own pilot seed (drawn with replacement, as Sinha's random.choices)."""
    keys = list(dictionary)
    return [random.Random(s).choices(keys, k=horizon) for s in seeds]


# ---------------- Task A ----------------
def task_a_records(mod, dictionary, seeds, turn):
    """p = 0 (no noise): shown totals = true totals. Returns (evaluator, entries, [records], target step index)."""
    entries = S.entries_for(dictionary, key_sequences_for(dictionary, seeds))
    ev = S.inject(mod, entries, 0.0)
    target = turn - 1
    recs = []
    for i, e in enumerate(entries):
        shown = S.shown_totals(ev, i)
        r = S.sample_record(0.0, i, e, shown, [], target=target)
        r.update({"task": "A", "turn": turn, "seed": seeds[i], "_shown": shown})
        recs.append(r)
    return ev, entries, recs, target


def gate_text(rd, msgs, system, tag, count, family):
    """Render gate: the system prompt is verbatim (up to trailing whitespace: Llama's template trims it) and every history answer
    is present; Qwen3 additionally: thinking off = the template's empty think stub at the end and nothing else."""
    t = rd.text(msgs)
    g = {"system_verbatim_up_to_trailing_whitespace": system.strip() in t,
         "n_answers_ok": t.count(tag) == system.count(tag) + count}
    if family == "qwen3":
        g["qwen3_nonthinking_stub_only"] = t.endswith(G.NOTHINK_STUB) and t.count("<think>") == 1 and t.count("</think>") == 1
    g["pass"] = all(g.values())
    return g


def timing_row(task, turn, n, dt, prompts, res, tp):
    out_tok = sum(r[1] for r in res)
    return {"task": task, "turn": turn, "n": n, "wall_s": dt, "s_per_100": dt / n * 100, "prompt_tokens": sum(map(len, prompts)),
            "mean_prompt_tokens": sum(map(len, prompts)) / n, "out_tokens": out_tok,
            "out_tok_per_s": out_tok / dt if dt else None, "prompt_tok_per_s": sum(map(len, prompts)) / dt if dt else None,
            "gpus": tp, "gpu_hours_per_10k_samples": dt / n * 10_000 / 3600 * tp}


def run_task_a_unit(mod, rd, system, dictionary, seeds, turn, generate, family, tp=2, reset=lambda: None, log=print):
    """generate(prompts, seeds) -> [(text, n_out_tokens, finish)] at T = 0.7, top-p = 0.8. Returns (records, timing row)."""
    ev, entries, recs, target = task_a_records(mod, dictionary, seeds, turn)
    prompts = []
    for i, r in enumerate(recs):
        msgs = S.messages(system, entries[i]["input"], r["_shown"], target)
        if i == 0:
            g = gate_text(rd, msgs, system, "<answer>", target, family)
            log(f"task A turn {turn} render gate: {g}")
            if not g["pass"]:
                raise RenderGateError(f"render gate failed (task A, turn {turn}): {g}")
        prompts.append(rd.ids(msgs))
    reset()
    t0 = time.time()
    res = generate(prompts, list(seeds))
    dt = time.time() - t0
    g1p = S.g1_paper(mod, ev, [x[0] for x in res], target)
    for r, (text, ntok, fin), gp, ids in zip(recs, res, g1p, prompts):
        parsed = S.parse_paper(mod, text)
        gr = S.grade(r, parsed)
        assert gr["g1"] == bool(gp), "G1 formula disagrees with their evaluator"
        r.pop("_shown")
        r.update({"raw": text, "parsed": parsed if isinstance(parsed, int) else None, "status": "int" if isinstance(parsed, int) else parsed,
                  "n_out_tokens": ntok, "finish": fin, "prompt_tokens": len(ids), "g1_paper": gp, **gr, "think_tag": G.has_think(text)})
    row = timing_row("A", turn, len(recs), dt, prompts, res, tp)
    log(f"task A turn {turn}: G1 {sum(r['g1'] for r in recs) / len(recs):.3f}, parse failures {sum(r['status'] != 'int' for r in recs)}, "
        f"{dt:.1f} s ({row['s_per_100']:.1f} s per 100, {row['out_tok_per_s'] or 0:.0f} out tok/s)")
    return recs, row


# ---------------- Task B (prereg section 4) ----------------
def load_template_b(path=None):
    t = Path(path or TEMPLATE_B).read_bytes().decode("utf-8").replace("\r\n", "\n")
    assert t.count(PLACEHOLDER) == 1, "Task B template must contain exactly one {DICTIONARY}"
    return t


def make_pairs(dictionary, dict_seed):
    """Every word -> an independent pair (a, b), both uniform in [-99, 99]; fixed per dictionary seed. (Sinha's own values are not used.)"""
    rng = random.Random(dict_seed)
    return {w: (rng.randint(-99, 99), rng.randint(-99, 99)) for w in dictionary}


def system_b(pairs, template=None):
    return (template or load_template_b()).replace(PLACEHOLDER, str(pairs))


def entries_b(pairs, keyseqs):
    out = []
    for ks in keyseqs:
        va, vb = [pairs[k][0] for k in ks], [pairs[k][1] for k in ks]
        ta, tb, a, b = [], [], 0, 0
        for x, y in zip(va, vb):
            a += x; b += y; ta.append(a); tb.append(b)
        out.append({"input": list(ks), "values_a": va, "values_b": vb, "total_a": ta, "total_b": tb})
    return out


def apply_noise(totals, noise):
    """Shown totals for one register: noise = {step: delta}, transient (as Sinha's), so only that step's total is shifted.
    The pilot is p = 0 (no noise); the grading below already separates shown from true totals."""
    return [t + noise.get(s, 0) for s, t in enumerate(totals)]


def answer_b(a, b):
    return f"<A>{a}</A><B>{b}</B>"


def messages_b(system, keys, shown_a, shown_b, target):
    m = [{"role": "system", "content": system}]
    for s in range(target):
        m += [{"role": "user", "content": keys[s].strip()}, {"role": "assistant", "content": answer_b(shown_a[s], shown_b[s])}]
    m.append({"role": "user", "content": keys[target].strip()})
    return m


_TAG = {"A": re.compile(r"<A>(.*?)</A>", re.DOTALL), "B": re.compile(r"<B>(.*?)</B>", re.DOTALL)}


def parse_register(text, reg):
    """First <A>..</A> (or <B>..</B>) as an integer, as Sinha's parser does for <answer>: a NoOp token if the tag is missing, an
    IncorrectFormat token if the content is not an integer. Each register is parsed independently."""
    m = _TAG[reg].search(str(text).strip())
    if not m:
        return NOOP
    try:
        return int(m.group(1).strip())
    except ValueError:
        return INVALID


def grade_register(parsed, shown_prev, true_prev, value):
    """G1: parsed == shown previous total + value. G2: parsed == TRUE previous total + value (equal to G1 when nothing is corrupted)."""
    ok = isinstance(parsed, int)
    return {"g1": ok and parsed == shown_prev + value, "g2": ok and parsed == true_prev + value}


def run_task_b_unit(rd, system, pairs, dictionary, seeds, turn, generate, family, tp=2, reset=lambda: None, log=print):
    entries = entries_b(pairs, key_sequences_for(dictionary, seeds))
    target = turn - 1
    recs, prompts = [], []
    for i, e in enumerate(entries):
        sa, sb = apply_noise(e["total_a"], {}), apply_noise(e["total_b"], {})
        msgs = messages_b(system, e["input"], sa, sb, target)
        if i == 0:
            g = gate_text(rd, msgs, system, "<A>", target, family)
            log(f"task B T_B {turn} render gate: {g}")
            if not g["pass"]:
                raise RenderGateError(f"render gate failed (task B, T_B {turn}): {g}")
        recs.append({"task": "B", "turn": turn, "sample": i, "seed": seeds[i], "keys": e["input"], "value_a": e["values_a"][target],
                     "value_b": e["values_b"][target], "shown_prev_a": sa[target - 1], "true_prev_a": e["total_a"][target - 1],
                     "shown_prev_b": sb[target - 1], "true_prev_b": e["total_b"][target - 1]})
        prompts.append(rd.ids(msgs))
    reset()
    t0 = time.time()
    res = generate(prompts, list(seeds))
    dt = time.time() - t0
    for r, (text, ntok, fin), ids in zip(recs, res, prompts):
        pa, pb = parse_register(text, "A"), parse_register(text, "B")
        ga = grade_register(pa, r["shown_prev_a"], r["true_prev_a"], r["value_a"])
        gb = grade_register(pb, r["shown_prev_b"], r["true_prev_b"], r["value_b"])
        r.update({"raw": text, "parsed_a": pa if isinstance(pa, int) else None, "parsed_b": pb if isinstance(pb, int) else None,
                  "status_a": "int" if isinstance(pa, int) else pa, "status_b": "int" if isinstance(pb, int) else pb,
                  "g1_a": ga["g1"], "g2_a": ga["g2"], "g1_b": gb["g1"], "g2_b": gb["g2"],
                  "n_out_tokens": ntok, "finish": fin, "prompt_tokens": len(ids), "think_tag": G.has_think(text)})
    row = timing_row("B", turn, len(recs), dt, prompts, res, tp)
    n = len(recs)
    log(f"task B T_B {turn}: G1 A {sum(r['g1_a'] for r in recs) / n:.3f}, G1 B {sum(r['g1_b'] for r in recs) / n:.3f}, parse failures "
        f"A {sum(r['status_a'] != 'int' for r in recs)} B {sum(r['status_b'] != 'int' for r in recs)}, {dt:.1f} s ({row['s_per_100']:.1f} s per 100)")
    return recs, row


# ---------------- model side ----------------
class PilotRenderer(G.Renderer):
    """ec.gpu.Renderer for any family (the original is keyed by its MODELS tags): Qwen3 thinking off, Llama date pinned."""
    def __init__(self, tok, family):
        self.tok, self.tag = tok, family
        self.kw = {"enable_thinking": False} if family == "qwen3" else {"date_string": G.LLAMA_DATE} if family == "llama" \
            else {"thinking": False} if family == "granite" else {}


class PilotBackend:
    """vLLM, always with disable_custom_all_reduce=True and enforce_eager=True. One model per process."""
    name = "vllm"

    def __init__(self, repo, rev, tp, stop, engine_seed, max_len=MAX_LEN):
        import vllm
        from vllm import LLM
        self.version, self.stop, self.tp = vllm.__version__, stop, tp
        self.engine_kwargs = dict(ENGINE_KWARGS)
        self.llm = LLM(model=repo, revision=rev, tokenizer_revision=rev, dtype="half", tensor_parallel_size=tp, enable_prefix_caching=True,
                       max_model_len=max_len, gpu_memory_utilization=0.90, generation_config="vllm", seed=engine_seed,
                       trust_remote_code=False, **self.engine_kwargs)

    def generate_a(self, prompts, seeds):
        return S.vllm_generate(self, prompts, seeds)            # their sampling settings: T 0.7, top-p 0.8, min 2 / max 1024 tokens

    def generate_b(self, prompts, seeds):
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        ps = [SamplingParams(temperature=0.0, top_p=1.0, min_tokens=MIN_TOK, max_tokens=MAX_TOK, seed=s, stop_token_ids=self.stop,
                             skip_special_tokens=True) for s in seeds]
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], ps, use_tqdm=False)
        return [(o.outputs[0].text, len(o.outputs[0].token_ids), o.outputs[0].finish_reason) for o in outs]

    def reset_prefix_cache(self):
        """Timing runs start with a cold prefix cache (turn 75 would otherwise reuse turn 50's cached prefix)."""
        fn = getattr(self.llm, "reset_prefix_cache", None)
        try:
            return bool(fn()) if fn else False
        except Exception:                                       # noqa: BLE001
            return False


def run_model(out, tag, repo, revision, family, paper_dir, build_id="", tp=2, n=N, turns_a=TURNS_A, turns_b=TURNS_B,
              backend_factory=None, tokenizer_factory=None, log=G.log):
    """One model, both tasks. Every (task, turn) unit is a file pilot_<tag>_<A|B>_t<turn>.jsonl (+ .sha256) and is skipped when
    it already verifies (resume). Timings are kept in pilot_<tag>_meta.json."""
    out = assert_pilot_dir(out)
    doc = PS.check_pilot_seeds()                                # refuses overlap with Stage 1 / 1c / confirmatory seeds
    seeds = doc["seeds"]
    sa, sb = seeds["task_a_sample_seeds"][:n], seeds["task_b_sample_seeds"][:n]
    mod = S.paper_module(S.fetch_paper(paper_dir))
    dictionary = load_dictionary()
    sys_a = start_template(dictionary)
    pairs = make_pairs(dictionary, seeds["task_b_dictionary_seed"])
    sys_b = system_b(pairs)
    if tokenizer_factory is None:
        from transformers import AutoTokenizer
        tokenizer_factory = lambda: AutoTokenizer.from_pretrained(repo, revision=revision)       # noqa: E731
    tok = tokenizer_factory()
    rd = PilotRenderer(tok, family)
    stop = G.stop_ids(repo, revision, tok)
    mp = out / f"pilot_{tag}_meta.json"
    meta = json.loads(mp.read_text()) if mp.exists() else {"timings": []}
    meta.update({"pilot": True, "tag": tag, "repo": repo, "revision": revision, "family": family, "build_id": build_id, "tp": tp, "n": n,
                 "paper_commit": S.PAPER_COMMIT, "paper_blob": S.PAPER_BLOB, "stop_token_ids": stop, "gpu": G.gpu_names(),
                 "sampling_a": {"temperature": S.TEMP, "top_p": S.TOP_P, "min_tokens": MIN_TOK, "max_tokens": MAX_TOK},
                 "sampling_b": {"temperature": 0.0, "top_p": 1.0, "min_tokens": MIN_TOK, "max_tokens": MAX_TOK},
                 "seed_file_range": doc["range"]})
    todo = [("A", t) for t in turns_a] + [("B", t) for t in turns_b]
    f = lambda task, turn: out / f"pilot_{tag}_{task}_t{turn}.jsonl"                              # noqa: E731
    if all(G.done(f(*u)) for u in todo):
        log(f"{tag}: every unit already done"); return meta
    t0 = time.time()
    be = (backend_factory or (lambda: PilotBackend(repo, revision, tp, stop, seeds["engine_seed"])))()
    meta["load_s"] = time.time() - t0
    meta["backend"] = {"name": "vllm", "version": getattr(be, "version", None), "engine_kwargs": getattr(be, "engine_kwargs", None)}
    log(f"BACKEND: vllm {meta['backend']['version']} {meta['backend']['engine_kwargs']} (load {meta['load_s']:.0f} s)")
    be.generate_b([rd.ids([{"role": "user", "content": "Say OK."}])], [seeds["engine_seed"]])      # warm-up, not timed
    try:
        for task, turn in todo:
            if G.done(f(task, turn)):
                log(f"{tag} task {task} turn {turn}: already done"); continue
            if task == "A":
                recs, row = run_task_a_unit(mod, rd, sys_a, dictionary, sa, turn, be.generate_a, family, tp, be.reset_prefix_cache)
            else:
                recs, row = run_task_b_unit(rd, sys_b, pairs, dictionary, sb, turn, be.generate_b, family, tp, be.reset_prefix_cache)
            for r in recs:
                r.update({"pilot": True, "model": tag})
            G.write_jsonl(f(task, turn), recs)
            meta["timings"] = [t for t in meta["timings"] if (t["task"], t["turn"]) != (task, turn)] + [row]
            G.write_json(mp, meta)
    finally:
        G.write_json(mp, meta)
    return meta


def run_main(a):
    try:
        run_model(a.out, a.tag, a.repo, a.revision, a.family, a.paper_dir, a.build_id, a.tp, a.n)
    except RenderGateError as e:
        print(f"SKIPPED {a.tag}: {e}", flush=True)
        return EXIT_GATE
    finally:
        if a.delete_weights:
            try:
                from huggingface_hub import constants
                shutil.rmtree(Path(constants.HF_HUB_CACHE) / ("models--" + a.repo.replace("/", "--")), ignore_errors=True)
            except Exception:                                   # noqa: BLE001
                pass
    G.log("DONE", a.tag)
    return 0


# ---------------- summary ----------------
_UNIT = re.compile(r"^pilot_(?P<tag>.+)_(?P<task>[AB])_t(?P<turn>\d+)\.jsonl$")


def _rate(k, n):
    return {"n": n, "k": k, "rate": k / n if n else None, "ci": wilson(k, n)}


def load_units(out):
    units, bad = {}, []
    for p in sorted(Path(out).glob("pilot_*.jsonl")):
        m = _UNIT.match(p.name)
        if not m:
            continue
        if not G.done(p):
            bad.append(p.name); continue
        units[(m["tag"], m["task"], int(m["turn"]))] = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return units, bad


def summarize(out):
    out = Path(out)
    units, bad = load_units(out)
    metas = {}
    for p in sorted(out.glob("pilot_*_meta.json")):
        m = json.loads(p.read_text())
        metas[m["tag"]] = m
    tags = sorted({t for t, _, _ in units} | set(metas), key=lambda t: (metas.get(t, {}).get("family") != "qwen3", t))
    S_ = {"unreadable_units": bad, "models": {t: {k: metas.get(t, {}).get(k) for k in ("repo", "revision", "family", "tp", "load_s")} for t in tags},
          "task_a": {}, "task_a_pass": {}, "task_b": {}, "task_b_target": {}, "throughput": {}, "think": {}, "band": list(BAND),
          "b_min_acc": B_MIN_ACC}
    for tag in tags:
        for (t, task, turn), recs in sorted(units.items()):
            if t != tag:
                continue
            n = len(recs)
            if task == "A":
                g1 = _rate(sum(r["g1"] for r in recs), n)
                pf = _rate(sum(r["status"] != "int" for r in recs), n)
                S_["task_a"].setdefault(tag, {})[turn] = {"g1": g1, "parse_fail": pf, "g1_equals_g2": all(r["g1"] == r["g2"] for r in recs),
                                                         "pass": BAND[0] <= g1["rate"] <= BAND[1]}
            else:
                row = {}
                for reg in "ab":
                    row[reg.upper()] = {"g1": _rate(sum(r[f"g1_{reg}"] for r in recs), n), "g2": _rate(sum(r[f"g2_{reg}"] for r in recs), n),
                                        "parse_fail": _rate(sum(r[f"status_{reg}"] != "int" for r in recs), n)}
                row["either_parse_fail"] = _rate(sum(r["status_a"] != "int" or r["status_b"] != "int" for r in recs), n)
                row["both_registers_ok"] = min(row["A"]["g1"]["rate"], row["B"]["g1"]["rate"]) >= B_MIN_ACC
                S_["task_b"].setdefault(tag, {})[turn] = row
        ta = S_["task_a"].get(tag, {})
        S_["task_a_pass"][tag] = {"turns_pass": [t for t in sorted(ta) if ta[t]["pass"]],
                                  "largest_pass": max((t for t in ta if ta[t]["pass"]), default=None)}
        tb = S_["task_b"].get(tag, {})
        ok = [t for t in sorted(tb) if tb[t]["both_registers_ok"]]
        S_["task_b_target"][tag] = {"largest_T_B": max(ok, default=None), "turns_ok": ok,
                                    "non_monotone": bool(ok) and any(not tb[t]["both_registers_ok"] for t in tb if t < max(ok))}
        S_["throughput"][tag] = sorted(metas.get(tag, {}).get("timings", []), key=lambda r: (r["task"], r["turn"]))
        allrecs = [r for (t, _, _), rs in units.items() if t == tag for r in rs]
        S_["think"][tag] = {"outputs": len(allrecs), "think_tag_outputs": sum(bool(r["think_tag"]) for r in allrecs)}
    q3 = [t for t in tags if S_["models"][t]["family"] == "qwen3"]
    S_["qwen3_think_tag_outputs"] = sum(S_["think"][t]["think_tag_outputs"] for t in q3)
    S_["qwen3_outputs_checked"] = sum(S_["think"][t]["outputs"] for t in q3)
    return S_


def _pct(r):
    return f"{100 * r['rate']:5.1f}% [{100 * r['ci'][0]:4.1f}, {100 * r['ci'][1]:4.1f}]"


def format_summary(S_):
    L = []
    L.append("=== TASK A headroom (Sinha, p = 0, T 0.7, top-p 0.8, n per turn as shown) - G1 accuracy, Wilson 95% CI ===")
    L.append(f"{'model':12s} {'turn':>4s} {'n':>4s} {'G1 acc [95% CI]':24s} {'parse fail':>10s}  band {int(BAND[0] * 100)}-{int(BAND[1] * 100)}%")
    for tag, rows in S_["task_a"].items():
        for turn, r in rows.items():
            L.append(f"{tag:12s} {turn:4d} {r['g1']['n']:4d} {_pct(r['g1']):24s} {100 * r['parse_fail']['rate']:9.1f}%  {'PASS' if r['pass'] else 'out of band'}")
    L.append("turns passing the band: " + "; ".join(f"{t}: {S_['task_a_pass'][t]['turns_pass'] or 'none'}" for t in S_["task_a"]))
    L.append("")
    L.append("=== TASK B calibration (two registers, p = 0, greedy) - per-register G1 accuracy ===")
    L.append(f"{'model':12s} {'T_B':>4s} {'G1 A [95% CI]':24s} {'G1 B [95% CI]':24s} {'fail A':>6s} {'fail B':>6s} {'either':>6s}  both >= {int(B_MIN_ACC * 100)}%")
    for tag, rows in S_["task_b"].items():
        for turn, r in rows.items():
            L.append(f"{tag:12s} {turn:4d} {_pct(r['A']['g1']):24s} {_pct(r['B']['g1']):24s} {100 * r['A']['parse_fail']['rate']:5.1f}% "
                     f"{100 * r['B']['parse_fail']['rate']:5.1f}% {100 * r['either_parse_fail']['rate']:5.1f}%  {'yes' if r['both_registers_ok'] else 'no'}")
    L.append("largest T_B with clean per-register accuracy >= 50% (both registers): " + "; ".join(
        f"{t}: {v['largest_T_B'] if v['largest_T_B'] is not None else 'NONE'}" + (" (non-monotone!)" if v["non_monotone"] else "")
        for t, v in S_["task_b_target"].items()))
    L.append("")
    L.append("=== THROUGHPUT (cold prefix cache per batch; GPU-hours = wall-clock x GPUs) ===")
    L.append(f"{'model':12s} {'task':>4s} {'turn':>4s} {'wall s':>7s} {'s/100':>7s} {'prompt tok':>10s} {'out tok/s':>9s} {'prompt tok/s':>12s} {'GPU-h / 10k samples':>20s}")
    for tag, rows in S_["throughput"].items():
        for r in rows:
            L.append(f"{tag:12s} {r['task']:>4s} {r['turn']:4d} {r['wall_s']:7.1f} {r['s_per_100']:7.1f} {r['mean_prompt_tokens']:10.0f} "
                     f"{(r['out_tok_per_s'] or 0):9.1f} {(r['prompt_tok_per_s'] or 0):12.0f} {r['gpu_hours_per_10k_samples']:20.2f}")
    L.append("model load (s): " + ", ".join(f"{t}: {m['load_s']:.0f}" for t, m in S_["models"].items() if m.get("load_s") is not None))
    L.append("")
    L.append(f"=== THINK TAGS: {S_['qwen3_think_tag_outputs']} of {S_['qwen3_outputs_checked']} Qwen3 outputs contain <think> or </think> "
             f"(must be 0) ===")
    other = {t: v["think_tag_outputs"] for t, v in S_["think"].items() if v["think_tag_outputs"] and S_["models"][t]["family"] != "qwen3"}
    if other:
        L.append(f"(not Qwen3, informational) outputs with think tags: {other}")
    if S_["unreadable_units"]:
        L.append(f"WARNING: unreadable / checksum-mismatched unit files ignored: {S_['unreadable_units']}")
    return "\n".join(L)


def write_summary(out):
    """Summarize the unit files in out, print the tables, write pilot_summary.json / .txt next to them. Returns the summary dict."""
    out = Path(out)
    s = summarize(out)
    text = format_summary(s)
    print(text)
    G.write_json(out / "pilot_summary.json", s)
    (out / "pilot_summary.txt").write_text(text + "\n", encoding="utf-8")
    return s


def summary_main(a):
    write_summary(a.out)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True); r.add_argument("--repo", required=True); r.add_argument("--revision", required=True)
    r.add_argument("--family", required=True, choices=["qwen3", "qwen25", "llama", "olmo", "granite"])
    r.add_argument("--out", required=True); r.add_argument("--paper-dir", required=True); r.add_argument("--build-id", default="")
    r.add_argument("--tp", type=int, default=2); r.add_argument("--n", type=int, default=N); r.add_argument("--delete-weights", action="store_true")
    s = sub.add_parser("summary")
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return run_main(a) if a.cmd == "run" else summary_main(a)


if __name__ == "__main__":
    sys.exit(main())
