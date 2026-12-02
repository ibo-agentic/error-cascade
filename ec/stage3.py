"""Stage 3 (results/stage3_prereg.md): builders, seeds, headroom pilot, run loop and manifest for the confirmatory multi-model run.
Per model (Qwen3-8B, Llama-3.1-8B-Instruct | Olmo-3-7B-Instruct, Qwen2.5-7B-Instruct), greedy, fp16, vLLM:
  Task A (Sinha running sum, history length L, target turn L+1, G1): A0 clean | A1 transient noise p = 1.0 | A2 p = 0.5 | A3 p = 1.0 on turns 1..L-5, last five
  totals clean | A0u, A1u clean / p = 1.0 with the target key forced to be absent from turns 1..L.
  Contagion (frozen contagion design: 80 source turns, R running-sum turns, target at running-sum step R+1): F0/F1 (word reversal), Nin0/Nin1 and
  Nout0/Nout1 (value lookup; target word among / not among the 80 source words, in neither case in the running-sum turns).
Sinha et al.'s code (pinned commit d95e009) is imported through ec.sinha / ec.contagion, never copied; the contagion builders (ec.contagion) are used unchanged
(build_arms for F and for the N arms, make_sample for the seed constraints, fn_messages, assert_pairing, grade_record, Backend, context_check).

How A3 is built (stated in the report and the prereg): the arm's totals are produced by Sinha's add_noise_to_ground_truth(noise_level = 10, err_probability = 1.0)
with the SAME seeded random stream as A1 (so A3's noise on steps 0..L-6 is draw-for-draw identical to A1's), and then the shown totals of steps L-5..L (turns
L-4..L, and the target step itself) are reset to the true running totals, i.e. their noise is removed. Noise distribution, draws and p are therefore exactly A1's
on turns 1..L-5; turns L-4..L are clean.
    python -m ec.stage3 --write-seeds | --check-seeds
    python -m ec.stage3 run --model qwen3_8b --out DIR --paper-dir DIR --build-id ID --common-id ID [--tp 2] [--n N] [--max-model-len 8192]
Pure parts (builders, seeds, pilot rule, grading) are tested by tests/test_stage3.py; no model is needed for them."""
import argparse, hashlib, json, random, re, sys, time
from pathlib import Path

from ec import contagion as C, gpu as G, pilot_seeds as PS, sinha as S
from ec.task import load_dictionary, start_template

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SEEDS_FILE = DATA / "stage3_seeds.json"

BLOCKS = {"main": (813_000_000, 813_999_999), "pilot": (814_000_000, 814_099_999)}
MODELS = {   # key: (repo, revision, family, role). Revisions = the Hub head on 2026-12-02 (Qwen3-8B / Qwen2.5-7B: the pins already used in Stage 1c / ec.gpu).
    "qwen3_8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", "qwen3", "Fresh-seed replication of our own results"),
    "llama31_8b": ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659", "llama", "Non-Qwen family (gated: needs a teammate's HF token with the license)"),
    "olmo3_7b": ("allenai/Olmo-3-7B-Instruct", "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc", "olmo", "Non-Qwen family: the pre-registered fallback if no teammate has Llama access"),
    "qwen25_7b": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28", "qwen25", "Third model"),
}
LLAMA_DATE = G.LLAMA_DATE
GATED = ("llama31_8b",)

ARMS_A = ("A0", "A1", "A2", "A3", "A0u", "A1u")
ARMS_C = ("F0", "F1", "Nin0", "Nin1", "Nout0", "Nout1")
ARMS = ARMS_A + ARMS_C
UNITS = {"A": ("A0", "A1", "A2", "A3"), "Au": ("A0u", "A1u"), "F": ("F0", "F1"), "Nin": ("Nin0", "Nin1"), "Nout": ("Nout0", "Nout1")}
UNIT_OF = {a: u for u, arms in UNITS.items() for a in arms}
PARTS = {"all": tuple(UNITS), "A": ("A", "Au"), "B": ("F", "Nin", "Nout")}         # units per run; part A / B exist for the split notebooks (OLMo): A = task A, B = contagion arms
ARMS_OF_PART = {k: tuple(a for u in us for a in UNITS[u]) for k, us in PARTS.items()}
SPLIT_MODELS = ("olmo3_7b",)                                                     # models that run as exactly one part A + one part B notebook
PARSE_FAIL_MAX, A0_FLOOR = 0.20, 0.05                                            # sanity gate thresholds (amendment v1)
N_UNIT = {"A": 400, "Au": 400, "F": 600, "Nin": 400, "Nout": 400}                 # paired seeds per arm of the unit
ARM_P = {"A0": 0.0, "A1": 1.0, "A2": 0.5, "A3": 1.0, "A0u": 0.0, "A1u": 1.0}
CLEAN_LAST = 5                                                                      # A3: totals of turns L-4..L are clean
PAIRS = (("A0", "A1"), ("A0", "A2"), ("A0", "A3"), ("A0u", "A1u"), ("F0", "F1"), ("Nin0", "Nin1"), ("Nout0", "Nout1"))   # prompt lengths within 1%
L_ORDER, R_ORDER = (100, 75, 50), C.R_ORDER
PILOT_BAND, N_PILOT = C.PILOT_BAND, 50
POOL = {"Nin_pool": 3000, "Nout_pool": 3000, "pilot_Nout_pool": 400}
SEED_COUNTS = {"A_main": 400, "Au_main": 400, "F_main": 600, "Nin_pool": 3000, "Nout_pool": 3000, "engine_seed": 1,
               "pilot_A": N_PILOT, "pilot_F": N_PILOT, "pilot_Nout_pool": 400}
SEED_BLOCK = {k: ("pilot" if k.startswith("pilot") else "main") for k in SEED_COUNTS}
DECODING = "greedy"
MAX_LEN, MAX_TOK = C.MAX_LEN, C.MAX_TOK
TOKEN_TOL = C.TOKEN_TOL
GENERATOR = "random.Random('stage3-seeds-v1-<block>').sample(range(lo, hi + 1), total), split in the order of SEED_COUNTS (main | pilot)"


class Stage3Error(RuntimeError):
    pass


# ---------------- seeds ----------------
def generate_seeds():
    seeds = {}
    for blk in ("main", "pilot"):
        keys = [k for k in SEED_COUNTS if SEED_BLOCK[k] == blk]
        lo, hi = BLOCKS[blk]
        d = random.Random(f"stage3-seeds-v1-{blk}").sample(range(lo, hi + 1), sum(SEED_COUNTS[k] for k in keys))
        i = 0
        for k in keys:
            n = SEED_COUNTS[k]
            seeds[k] = d[i] if k == "engine_seed" else d[i:i + n]
            i += n
    return {"purpose": "Stage 3 (results/stage3_prereg.md). Main block 813,000,000-813,999,999, pilot block 814,000,000-814,099,999: disjoint from Stage 1, Stage 1c, the "
                       "Stage 2 pilot (700M-710M), the contagion blocks 810M/811M/812M and data/stage2_seeds.json if present (checked in code).",
            "ranges": {k: list(v) for k, v in BLOCKS.items()}, "generator": GENERATOR,
            "use": {"A_main": "400 paired seeds: A0 A1 A2 A3 (same keys)", "Au_main": "400 paired seeds: A0u A1u (key sequences drawn with the target key excluded)",
                    "F_main": "600 paired seeds: F0 F1", "Nin_pool / Nout_pool": "ordered candidate pools; for the chosen R the first 400 seeds that satisfy the Nin / Nout "
                    "constraint are used (rejection by construction, deterministic)", "pilot_A / pilot_F / pilot_Nout_pool": "headroom pilot (A0 | F0, Nout0); never enters the analysis",
                    "engine_seed": "vLLM engine seed; every sample's seed is also its request seed"},
            "seeds": seeds}


def check_seeds(path=None):
    """Validates data/stage3_seeds.json and REFUSES any overlap with Stage 1, Stage 1c, the Stage 2 pilot (700M-710M, its seeds and file), the contagion
    blocks 810M / 811M / 812M (and their seeds) and data/stage2_seeds.json if present, or inside the file."""
    path = Path(path or SEEDS_FILE)
    doc = json.loads(path.read_text(encoding="utf-8"))
    s = doc["seeds"]
    bad = []
    for k, n in SEED_COUNTS.items():
        v = s.get(k, [] if k != "engine_seed" else None)
        vv = [v] if k == "engine_seed" else v
        if vv is None or len(vv) != n:
            bad.append(f"{k}: expected {n} seed(s), found {0 if vv is None else len(vv)}")
            continue
        lo, hi = BLOCKS[SEED_BLOCK[k]]
        o = [x for x in vv if not (isinstance(x, int) and lo <= x <= hi)]
        if o:
            bad.append(f"{k}: {len(o)} seed(s) outside block {SEED_BLOCK[k]} {BLOCKS[SEED_BLOCK[k]]}, e.g. {o[:3]}")
    allv = PS.seed_values(doc)
    if len(set(allv)) != len(allv):
        bad.append(f"{len(allv) - len(set(allv))} duplicate seed(s) inside the file")
    if {k: tuple(v) for k, v in doc.get("ranges", {}).items()} != BLOCKS:
        bad.append(f"declared ranges {doc.get('ranges')} are not the registered blocks {BLOCKS}")
    main_v = [x for k in SEED_COUNTS if SEED_BLOCK[k] == "main" for x in ([s[k]] if k == "engine_seed" else s.get(k, []))]
    pil_v = [x for k in SEED_COUNTS if SEED_BLOCK[k] == "pilot" for x in s.get(k, [])]
    try:
        C.check_seeds(extra_groups={"stage3_main": {"seeds": main_v, "range": BLOCKS["main"]}, "stage3_pilot": {"seeds": pil_v, "range": BLOCKS["pilot"]}})
    except PS.SeedOverlapError as e:
        bad.append(str(e))
    if bad:
        raise PS.SeedOverlapError("stage 3 seed check FAILED: " + "; ".join(bad))
    return doc


# ---------------- noise (their add_noise_to_ground_truth, our own seed strings) ----------------
def noise_seed(group, p):
    return f"stage3-noise-{group}-p{p}"


def inject(mod, entries, p, group):
    """THEIR evaluator + THEIR add_noise_to_ground_truth over all samples of a group (their loop order); the global random is seeded with our string first."""
    import copy, logging
    logging.disable(logging.CRITICAL)
    ev = mod.NewDictSumEvaluator(entries=copy.deepcopy(entries), working_capacity=1)
    ev.log_to_wandb = lambda *a, **k: None
    if p > 0.0:
        random.seed(noise_seed(group, p))
        ev.add_noise_to_ground_truth(noise_level=S.NOISE_LEVEL, err_probability=p)
    return ev


def replay_draws(group, p, n, horizon):
    """Every draw of add_noise_to_ground_truth (zero noise included), replaying the same seeded stream in their loop order (steps outer, samples inner)."""
    draws = {i: [] for i in range(n)}
    if p <= 0.0:
        return draws
    rng = random.Random(noise_seed(group, p))
    for step in range(horizon):
        for i in range(n):
            if rng.random() < p:
                draws[i].append((step, rng.randint(-S.NOISE_LEVEL, S.NOISE_LEVEL)))
    return draws


# ---------------- Task A ----------------
def a_instance(mod, dictionary, seed, L):
    """Their running-sum instance with L + 1 keys (turns 1..L and the target)."""
    return C.rs_instance(mod, dictionary, seed, L + 1)


def target_key(dictionary, seed):
    return random.Random(f"stage3-target-{seed}").choice(sorted(dictionary))


def au_instance(mod, dictionary, seed, L):
    """Forced-unseen target: the target key is drawn FIRST; the L history keys are drawn with THEIR generate_rollout_instance from the dictionary WITHOUT the
    target key; the target key is appended as turn L + 1 (running totals extended with its value)."""
    tk = target_key(dictionary, seed)
    reduced = {k: v for k, v in dictionary.items() if k != tk}
    inst = C.rs_instance(mod, reduced, seed, L)
    assert tk not in inst["input"]
    return {"input": inst["input"] + [tk], "values": inst["values"] + [dictionary[tk]], "output": inst["output"] + [inst["output"][-1] + dictionary[tk]]}


def build_a_unit(mod, dictionary, seeds, system, L, arms, group):
    """-> {arm: {'recs', 'msgs', 'ev', 'target'}}. group 'A' (A0 A1 A2 A3, shared keys per seed) or 'Au' (A0u A1u, shared forced-unseen keys per seed)."""
    mk = a_instance if group == "A" else au_instance
    inst = [mk(mod, dictionary, s, L) for s in seeds]
    entries = [{"input": x["input"], "values": x["values"], "output": x["output"]} for x in inst]
    n = len(seeds)
    out = {}
    for arm in arms:
        p = ARM_P[arm]
        ev = inject(mod, entries, p, group)
        draws = replay_draws(group, p, n, L + 1)
        if arm == "A3":                                                    # A1's noise on steps 0..L-6; steps L-5..L (turns L-4..L and the target step) back to the truth
            for i in range(n):
                for s in range(L - CLEAN_LAST, L + 1):
                    ev.entries["output"][s][i] = entries[i]["output"][s]
                draws[i] = [(s, d) for s, d in draws[i] if s < L - CLEAN_LAST]
        recs, msgs = [], []
        for i, seed in enumerate(seeds):
            shown = S.shown_totals(ev, i)
            r = S.sample_record(p, i, entries[i], shown, draws[i], target=L)
            tk = entries[i]["input"][L]
            r.update({"arm": arm, "seed": seed, "L": L, "group": group, "target_key": tk, "target_seen": tk in entries[i]["input"][:L],
                      "n_noisy_turns": sum(1 for s, d in draws[i] if d != 0 and s < L)})
            if group == "Au":
                assert not r["target_seen"], "forced-unseen target key appears in the history"
            recs.append(r)
            msgs.append(S.messages(system, entries[i]["input"], shown, L))
        out[arm] = {"recs": recs, "msgs": msgs, "ev": ev, "target": L}
    assert_a_pairing(out, L)
    return out


def assert_a_pairing(data, L):
    """Same keys / target / user turns in every arm of the unit; assistant turns differ only through the noise. A3 = A1 on turns 1..L-5, = A0 on turns L-4..L."""
    arms = list(data)
    base = data[arms[0]]
    for a in arms[1:]:
        assert len(data[a]["msgs"]) == len(base["msgs"])
        for i, (m0, m1) in enumerate(zip(base["msgs"], data[a]["msgs"])):
            assert len(m0) == len(m1) == 2 * L + 2, (a, i)
            for k, (x, y) in enumerate(zip(m0, m1)):
                assert x["role"] == y["role"] and (x["role"] != "user" and x["role"] != "system" or x == y), f"{a} sample {i}: message {k} differs outside assistant totals"
            assert base["recs"][i]["keys"] == data[a]["recs"][i]["keys"] and base["recs"][i]["value"] == data[a]["recs"][i]["value"]
    if "A3" in data and "A0" in data:
        for i in range(len(data["A0"]["msgs"])):
            m0, m3 = data["A0"]["msgs"][i], data["A3"]["msgs"][i]
            for t in range(L - CLEAN_LAST, L):                              # turns L-4..L: assistant message index 2 + 2t
                assert m0[2 + 2 * t] == m3[2 + 2 * t], f"A3 sample {i}: turn {t + 1} is not clean"
            if "A1" in data:
                m1 = data["A1"]["msgs"][i]
                for t in range(L - CLEAN_LAST):
                    assert m1[2 + 2 * t] == m3[2 + 2 * t], f"A3 sample {i}: turn {t + 1} differs from A1"


# ---------------- contagion arms ----------------
def n_constraint(mod, dictionary, seed, R, kind):
    """The Nin / Nout constraint of one seed at running-sum length R (their make_sample, unchanged): the target word is the key at running-sum step R+1.
    Nin: the target word is among the 80 source words and NOT among the R running-sum keys. Nout: in neither."""
    smp = C.make_sample(mod, dictionary, seed, R)
    key = smp["FN"]["input"][R]
    in_words, in_run = key in set(smp["words"]), key in smp["FN"]["input"][:R]
    return (not in_run) and (in_words if kind == "Nin" else not in_words)


def select_pool(mod, dictionary, pool, kind, R, n):
    out = []
    for s in pool:
        if n_constraint(mod, dictionary, s, R, kind):
            out.append(s)
            if len(out) == n:
                return out
    raise Stage3Error(f"seed pool exhausted: only {len(out)} of the {n} {kind} seeds found in {len(pool)} candidates at R = {R}")


def build_c_unit(mod, dictionary, seeds, system, R, unit, arms=None):
    """F: the frozen contagion builder, F arms. Nin / Nout: the frozen builder's N arms (value-lookup source) on seeds that satisfy the constraint, relabelled."""
    arms = arms or UNITS[unit]
    if unit == "F":
        return C.build_arms(mod, dictionary, seeds, system, DECODING, arms, R)
    ren = {"N0": unit + "0", "N1": unit + "1"}
    inv = {v: k for k, v in ren.items()}
    d = C.build_arms(mod, dictionary, seeds, system, DECODING, tuple(inv[a] for a in arms), R)
    out = {}
    for old, v in d.items():
        for r in v["recs"]:
            r["arm"] = ren[old]
            r["unit"] = unit
        out[ren[old]] = v
    return out


def unit_seeds(doc, unit, mod, dictionary, R=None, n=None, pilot=False):
    s = doc["seeds"]
    if unit in ("A", "Au", "F"):
        key = "pilot_A" if pilot and unit == "A" else "pilot_F" if pilot and unit == "F" else f"{unit}_main"
        if key not in s:
            raise Stage3Error(f"no seeds for unit {unit} (pilot={pilot})")
        return list(s[key][:n or (N_PILOT if pilot else N_UNIT[unit])])
    if unit == "Nout" and pilot:
        return select_pool(mod, dictionary, s["pilot_Nout_pool"], "Nout", R, n or N_PILOT)
    return select_pool(mod, dictionary, s[f"{unit}_pool"], unit, R, n or N_UNIT[unit])


def build_unit(mod, dictionary, system, unit, seeds, L, R, arms=None):
    if unit in ("A", "Au"):
        return build_a_unit(mod, dictionary, seeds, system, L, arms or UNITS[unit], unit)
    return build_c_unit(mod, dictionary, seeds, system, R, unit, arms)


def build_main(mod, dictionary, system, L, R, seeds_by_unit):
    data = {}
    for unit, seeds in seeds_by_unit.items():
        data.update(build_unit(mod, dictionary, system, unit, seeds, L, R))
    return data


# ---------------- headroom pilot ----------------
def select_setting(results, order, arms):
    """results = {setting: {arm: G1 accuracy}}. The first setting in `order` where ALL arms are within 30-85% (inclusive); if none, the one with the smallest summed
    distance to the band (ties: earlier in the order), flagged marginal."""
    tried = [x for x in order if x in results]
    if not tried:
        raise Stage3Error("no pilot result")
    dist = {x: sum(C.band_distance(results[x][a]) for a in arms) for x in tried}
    for x in tried:
        if all(C.in_band(results[x][a]) for a in arms):
            return {"value": x, "marginal": False, "summed_distance": dist, "rule": f"first setting in the order {list(order)} with {list(arms)} all within 30-85%"}
    best = min(tried, key=lambda x: (round(dist[x], 9), tried.index(x)))      # rounded: float noise must not break a tie
    return {"value": best, "marginal": True, "summed_distance": dist, "rule": "none qualified: the setting closest to the band (smallest summed distance) -> headroom marginal"}


# ---------------- run machinery ----------------
class Renderer:
    """The model's own chat template (apply_chat_template). Qwen3: enable_thinking=False; Llama-3.1: date_string pinned (its template would otherwise print today's date)."""
    def __init__(self, tok, family):
        self.tok, self.family = tok, family
        self.kw = {"enable_thinking": False} if family == "qwen3" else {"date_string": LLAMA_DATE} if family == "llama" else {}

    def text(self, msgs):
        return self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **self.kw)

    def ids(self, msgs):
        return self.tok(self.text(msgs), add_special_tokens=False)["input_ids"]


def gate(rd, msgs, system):
    """Render gate on one prompt: the system prompt verbatim (Llama trims trailing whitespace), every message present in order, and the family-specific checks."""
    t = rd.text(msgs)
    pos, ordered = 0, True
    for m in msgs:
        c = m["content"].strip()
        i = t.find(c, pos)
        if i < 0:
            ordered = False
            break
        pos = i + len(c)
    g = {"system_verbatim_up_to_trailing_whitespace": system.strip() in t, "messages_in_order": ordered}
    if rd.family == "llama":
        g["llama_date_pinned"] = f"Today Date: {LLAMA_DATE}" in t
    if rd.family == "qwen3":
        g["qwen3_nonthinking_stub_only"] = t.endswith(G.NOTHINK_STUB) and t.count("<think>") == 1 and t.count("</think>") == 1
    else:
        g["no_think_tag_in_prompt"] = "<think>" not in t
    g["pass"] = all(g.values())
    return g


def token_check(means, tol=TOKEN_TOL):
    """Paired arms (PAIRS) must have mean prompt lengths within tol (relative); fail loudly otherwise. Returns the lines."""
    rows, bad = [], []
    for a, b in PAIRS:
        if a in means and b in means:
            rel = abs(means[a] - means[b]) / means[a]
            rows.append(f"{a} {means[a]:.1f} vs {b} {means[b]:.1f} tokens: {100 * rel:.3f}% apart")
            if rel > tol:
                bad.append(rows[-1])
    if bad:
        raise Stage3Error("PROMPT LENGTH MISMATCH (> 1%): " + "; ".join(bad))
    return rows


def arm_file(out, model, batch, arm):
    return Path(out) / f"stage3_{model}_{batch}_{arm}.jsonl"


def read_arm_file(out, model, batch, arm):
    f = arm_file(out, model, batch, arm)
    if not G.done(f):
        raise Stage3Error(f"{f.name} is missing or its checksum does not verify")
    return [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]


def prepare(data, rd, system, max_len, meta, log, tag):
    """Renders and TOKENIZES every prompt with the real tokenizer, runs the render gate and the context check (abort before any generation) and the paired
    prompt-length check. Fills data[arm]['ids']."""
    means = {}
    for a, d in data.items():
        ids = [rd.ids(m) for m in d["msgs"]]
        g = gate(rd, d["msgs"][0], system)
        meta.setdefault("gates", {})[f"render_{tag}_{a}"] = g
        if not g["pass"]:
            raise SystemExit(f"STOP: render gate failed for {a}: {g}")
        mean, mx = C.context_check(a, ids, max_len)
        d["ids"], means[a] = ids, mean
        meta.setdefault("prompt_tokens", {}).setdefault(tag, {})[a] = {"mean": mean, "max": mx, "n": len(ids)}
        log(f"[{tag}] {a}: n = {len(ids)}, mean prompt tokens {mean:.1f}, max {mx} (+ {MAX_TOK} output <= max_model_len {max_len})")
    for line in token_check(means):
        log(f"[{tag}] prompt length check:", line)


def run_unit(out, model, mod, rd, system, generate, meta, batch, data, max_len, log):
    """One resumable file per arm: stage3_<model>_<batch>_<arm>.jsonl (+ .sha256). generate(prompts, seeds, sampling) -> [(text, ntok, finish)]."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    prepare(data, rd, system, max_len, meta, log, batch)
    sampling = {**C.SAMPLING[DECODING], "min_tokens": C.MIN_TOK, "max_tokens": MAX_TOK}
    meta["sampling"] = sampling
    result = {}
    for a, d in data.items():
        f = arm_file(out, model, batch, a)
        if G.done(f):
            log(f"{batch} {a}: already done")
            result[a] = read_arm_file(out, model, batch, a)
            continue
        t0 = time.time()
        res = generate(d["ids"], [r["seed"] for r in d["recs"]], sampling)
        dt = time.time() - t0
        g1p = S.g1_paper(mod, d["ev"], [r[0] for r in res], d["target"])
        for r, (text, ntok, fin), gp, ids in zip(d["recs"], res, g1p, d["ids"]):
            r.update(C.grade_record(mod, r, text))
            assert r["g1"] == bool(gp), "G1 formula disagrees with their evaluator"
            r.update({"n_out_tokens": ntok, "finish": fin, "prompt_tokens": len(ids), "g1_paper": gp, "engine": meta.get("engine_signature"), "decoding": DECODING, "batch": batch})
        G.write_jsonl(f, d["recs"])
        meta.setdefault("timings_s", {})[f"{batch}_{a}"] = dt
        n = len(d["recs"])
        log(f"{batch} {a}: G1 acc {sum(r['g1'] for r in d['recs']) / n:.3f}, parse failures {sum(r['status'] != 'int' for r in d['recs'])}, "
            f"think-tag outputs {sum(r['think_tag'] for r in d['recs'])} ({dt:.0f}s)")
        result[a] = d["recs"]
    return result


def acc_of(recs):
    return sum(bool(r["g1"]) for r in recs) / len(recs)


def run_pilots(out, model, mod, rd, system, dictionary, doc, generate, meta, n_pilot, max_len, log, part="all"):
    """A0 at L = 100, 75, 50 (stop at the first L within 30-85%); F0 and Nout0 at R = 20, 40, 10 (stop at the first R with both within the band).
    Outputs in <out>/headroom_pilot only; selection files pilot_selection_A.json / pilot_selection_C.json."""
    pdir = Path(out) / "headroom_pilot"
    selA = selC = None
    if "A" in PARTS[part]:
        selA = _pilot_L(pdir, model, mod, rd, system, dictionary, doc, generate, meta, n_pilot, max_len, log)
    if "F" in PARTS[part]:
        selC = _pilot_R(pdir, model, mod, rd, system, dictionary, doc, generate, meta, n_pilot, max_len, log)
    return selA, selC


def _pilot_L(pdir, model, mod, rd, system, dictionary, doc, generate, meta, n_pilot, max_len, log):
    resA = {}
    seedsA = unit_seeds(doc, "A", mod, dictionary, n=n_pilot, pilot=True)
    for L in L_ORDER:
        data = {"A0": build_a_unit(mod, dictionary, seedsA, system, L, ("A0",), "A")["A0"]}
        recs = run_unit(pdir, model, mod, rd, system, generate, meta, f"pilotL{L}", data, max_len, log)
        resA[L] = {"A0": acc_of(recs["A0"])}
        log(f"headroom pilot L = {L}: A0 {100 * resA[L]['A0']:.1f}% (n = {len(seedsA)})")
        if C.in_band(resA[L]["A0"]):
            break
    selA = select_setting(resA, L_ORDER, ("A0",))
    selA.update({"seeds": list(seedsA), "accuracy": {str(k): v for k, v in resA.items()}, "order": list(L_ORDER), "band": list(PILOT_BAND), "n": len(seedsA)})
    G.write_json(pdir / "pilot_selection_A.json", selA)
    log(f"headroom pilot: chosen L = {selA['value']}" + (" -- HEADROOM MARGINAL (no L had A0 within 30-85%)" if selA["marginal"] else ""))
    return selA


def _pilot_R(pdir, model, mod, rd, system, dictionary, doc, generate, meta, n_pilot, max_len, log):
    resC, used = {}, {}
    seedsF = unit_seeds(doc, "F", mod, dictionary, n=n_pilot, pilot=True)
    for R in R_ORDER:
        seedsN = unit_seeds(doc, "Nout", mod, dictionary, R=R, n=n_pilot, pilot=True)
        data = {"F0": build_c_unit(mod, dictionary, seedsF, system, R, "F", ("F0",))["F0"],
                "Nout0": build_c_unit(mod, dictionary, seedsN, system, R, "Nout", ("Nout0",))["Nout0"]}
        recs = run_unit(pdir, model, mod, rd, system, generate, meta, f"pilotR{R}", data, max_len, log)
        resC[R] = {"F0": acc_of(recs["F0"]), "Nout0": acc_of(recs["Nout0"])}
        used[R] = {"F": list(seedsF), "Nout": list(seedsN)}
        log(f"headroom pilot R = {R}: F0 {100 * resC[R]['F0']:.1f}%, Nout0 {100 * resC[R]['Nout0']:.1f}% (n = {n_pilot} each)")
        if all(C.in_band(v) for v in resC[R].values()):
            break
    selC = select_setting(resC, R_ORDER, ("F0", "Nout0"))
    selC.update({"seeds": used, "accuracy": {str(k): v for k, v in resC.items()}, "order": list(R_ORDER), "band": list(PILOT_BAND), "n": n_pilot})
    G.write_json(pdir / "pilot_selection_C.json", selC)
    log(f"headroom pilot: chosen R = {selC['value']}" + (" -- HEADROOM MARGINAL (no R had F0 and Nout0 within 30-85%)" if selC["marginal"] else ""))
    return selC


def sanity_gate(out, model, part="all", write=True):
    """Sanity gate (amendment v1), computed from the saved pilot files: FAILS if (a) the parse-failure rate of ANY pilot arm (any L / R tried) is above 20%, or
    (b) [pilot over L only] A0 G1 accuracy is below 5% at EVERY L tried. Returns {'passed', 'checks'} (also written next to the pilot outputs)."""
    pdir = Path(out) / "headroom_pilot"
    fails, accA = {}, {}
    for f in sorted(pdir.glob(f"stage3_{model}_pilot*_*.jsonl")):
        if not G.done(f):
            continue
        rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        tag = f.stem[len(f"stage3_{model}_"):]                                  # pilotL100_A0
        fails[tag] = sum(r["status"] != "int" for r in rows) / len(rows)
        m = re.fullmatch(r"pilotL(\d+)_A0", tag)
        if m:
            accA[int(m.group(1))] = sum(bool(r["g1"]) for r in rows) / len(rows)
    chk = {"parse_failure": {"threshold": PARSE_FAIL_MAX, "rate_by_pilot_arm": fails, "max_rate": max(fails.values()) if fails else None,
                             "passed": bool(fails) and max(fails.values()) <= PARSE_FAIL_MAX}}
    if "A" in PARTS[part]:
        chk["a0_floor"] = {"threshold": A0_FLOOR, "acc_by_L": {str(k): v for k, v in sorted(accA.items(), reverse=True)},
                           "passed": bool(accA) and not all(v < A0_FLOOR for v in accA.values())}
    res = {"passed": all(c["passed"] for c in chk.values()), "checks": chk, "part": part}
    if write:
        G.write_json(pdir / "sanity_gate.json", res)
    return res


class SanityGateFailed(RuntimeError):
    pass


def main_units(doc, mod, dictionary, R, n=None, part="all"):
    return {u: unit_seeds(doc, u, mod, dictionary, R=R, n=(min(n, N_UNIT[u]) if n else None)) for u in PARTS[part]}


def summary_checks(out, model, part="all"):
    """Post-run verification (the notebook's last cell): per-arm mean / max prompt tokens, paired-arm 1% match, think-tag count over main AND pilot outputs."""
    recs = {a: read_arm_file(out, model, "main", a) for a in ARMS_OF_PART[part]}
    means = {a: sum(r["prompt_tokens"] for r in R) / len(R) for a, R in recs.items()}
    for a, R in recs.items():
        print(f"prompt tokens {a}: mean {means[a]:.1f}, max {max(r['prompt_tokens'] for r in R)} (n = {len(R)})")
    for line in token_check(means):
        print("prompt length check:", line)
    allrecs = [r for R in recs.values() for r in R]
    for f in sorted((Path(out) / "headroom_pilot").glob(f"stage3_{model}_pilot*_*.jsonl")):
        if G.done(f):
            allrecs += [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {"mean_tokens": means, "think_tag_outputs": sum(bool(r["think_tag"]) for r in allrecs), "outputs": len(allrecs)}


def sha256_lf(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def manifest_path(out, model, part="all"):
    return Path(out) / (f"run_manifest_stage3_{model}_main.json" if part == "all" else f"run_manifest_stage3_{model}_part{part}_main.json")


def write_manifest(out, meta, build_id, common_id, model, part, seeds_by_unit, L, R, selA, selC, revision, gate, max_len=MAX_LEN, status="complete"):
    """The run manifest. part 'all' = every arm; 'A' / 'B' = the split notebooks (the other part's fields are None). status 'complete', or 'SANITY_GATE_FAILED'
    (pilot outputs only; the analysis refuses such a manifest)."""
    out = Path(out)
    arms = ARMS_OF_PART[part]
    files = {arm_file(out, model, "main", a).name: G.sha256(arm_file(out, model, "main", a)) for a in arms if G.done(arm_file(out, model, "main", a))}
    pf = out / "headroom_pilot"
    pilot_files = {str(f.relative_to(out)).replace("\\", "/"): G.sha256(f) for f in sorted(pf.glob("*.jsonl")) if G.done(f)}
    repo, _, family, _ = MODELS[model]
    man = {"build_id": build_id, "common_id": common_id, "test": "stage3", "status": status, "part": part, "model_key": model, "repo": repo, "family": family,
           "revision": revision, "decoding": DECODING, "arms": list(arms), "n": {a: len(seeds_by_unit[UNIT_OF[a]]) for a in arms} if seeds_by_unit else {},
           "L": L, "R": R, "headroom_marginal_L": selA["marginal"] if selA else None, "headroom_marginal_R": selC["marginal"] if selC else None,
           "pilot_selection_A": selA, "pilot_selection_C": selC, "sanity_gate": gate, "seeds": seeds_by_unit, "seeds_file_sha256_lf": sha256_lf(SEEDS_FILE),
           "template_sha256_lf": C.template_hashes(), "engine": meta.get("engine_signature"), "engine_kwargs": C.ENGINE_KWARGS, "max_model_len": max_len,
           "vllm_version": meta.get("backend", {}).get("version"), "gpu": meta.get("gpu"), "paper_commit": S.PAPER_COMMIT, "paper_blob": S.PAPER_BLOB,
           "sampling": meta.get("sampling"), "prompt_tokens": meta.get("prompt_tokens"), "gates": meta.get("gates"), "files": files, "pilot_files": pilot_files,
           "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    G.write_json(manifest_path(out, model, part), man)
    return man


def run_main(a, backend_factory=None, tokenizer_factory=None, log=G.log):
    doc = check_seeds()                                        # refuses any overlap before anything runs
    model, part = a.model, a.part
    if part != "all" and model not in SPLIT_MODELS:
        raise Stage3Error(f"{model} does not run in parts (only {SPLIT_MODELS})")
    repo, rev, family, _ = MODELS[model]
    mod = S.paper_module(S.fetch_paper(a.paper_dir))
    dictionary = load_dictionary()
    system = start_template(dictionary)
    if tokenizer_factory is None:
        from transformers import AutoTokenizer
        tokenizer_factory = lambda: AutoTokenizer.from_pretrained(repo, revision=rev)       # noqa: E731
    tok = tokenizer_factory()
    rd = Renderer(tok, family)
    stop = G.stop_ids(repo, rev, tok)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    meta = {"model": model, "repo": repo, "revision": rev, "gpu": G.gpu_names()}
    n = a.n
    n_pilot = min(N_PILOT, n) if n else N_PILOT
    units = PARTS[part]
    # context safety BEFORE the model is started: the longest possible histories (L = 100, R = 40) of every arm of this run, real tokenizer
    scratch, worstL, worstR = {}, max(L_ORDER), max(R_ORDER)
    for u, seeds in main_units(doc, mod, dictionary, worstR, n, part).items():
        prepare(build_unit(mod, dictionary, system, u, seeds, worstL, worstR), rd, system, a.max_model_len, scratch, log, f"precheck-{u}-L{worstL}-R{worstR}")
    pilot_arms = {}
    if "A" in units:
        pilot_arms["A0"] = build_a_unit(mod, dictionary, unit_seeds(doc, "A", mod, dictionary, n=n_pilot, pilot=True), system, worstL, ("A0",), "A")["A0"]
    if "F" in units:
        pilot_arms["F0"] = build_c_unit(mod, dictionary, unit_seeds(doc, "F", mod, dictionary, n=n_pilot, pilot=True), system, worstR, "F", ("F0",))["F0"]
        pilot_arms["Nout0"] = build_c_unit(mod, dictionary, unit_seeds(doc, "Nout", mod, dictionary, R=worstR, n=n_pilot, pilot=True), system, worstR, "Nout", ("Nout0",))["Nout0"]
    prepare(pilot_arms, rd, system, a.max_model_len, scratch, log, "precheck-pilot")
    be = (backend_factory or (lambda: C.Backend(repo, rev, a.tp, stop, doc["seeds"]["engine_seed"], a.max_model_len)))()
    meta["backend"] = {"name": "vllm", "version": getattr(be, "version", None), "engine_kwargs": getattr(be, "engine_kwargs", None), "tensor_parallel_size": a.tp, "stop_token_ids": stop}
    meta["engine_signature"] = {"backend": "vllm", "version": meta["backend"]["version"], "engine_kwargs": meta["backend"]["engine_kwargs"],
                                "tensor_parallel_size": a.tp, "dtype": "float16", "gpu": meta["gpu"]}
    log(f"BACKEND: vllm {meta['backend']['version']} {meta['backend']['engine_kwargs']}")
    msg = G.engine_lock(out, f"stage3_{model}", meta["engine_signature"])
    if msg:
        print("STOP (engine lock):", msg); return 3
    gen = lambda P, S_, smp: be.generate(P, S_, smp)       # noqa: E731
    selA, selC = run_pilots(out, model, mod, rd, system, dictionary, doc, gen, meta, n_pilot, a.max_model_len, log, part)
    gate = sanity_gate(out, model, part)
    log("sanity gate:", json.dumps(gate["checks"]))
    if not gate["passed"]:                                     # after the pilot, before any main-run generation; the pilot outputs are saved, the gate result goes to the manifest
        write_manifest(out, meta, a.build_id, a.common_id, model, part, None, selA["value"] if selA else None, selC["value"] if selC else None, selA, selC, rev, gate,
                       a.max_model_len, status="SANITY_GATE_FAILED")
        why = []
        pf = gate["checks"]["parse_failure"]
        if not pf["passed"]:
            worst = max(pf["rate_by_pilot_arm"], key=pf["rate_by_pilot_arm"].get) if pf["rate_by_pilot_arm"] else "no pilot output"
            why.append(f"the parse-failure rate of a pilot arm is above {100 * PARSE_FAIL_MAX:.0f}% (worst {100 * (pf['max_rate'] or 0):.0f}%: {worst})")
        if "a0_floor" in gate["checks"] and not gate["checks"]["a0_floor"]["passed"]:
            why.append(f"A0 G1 accuracy is below {100 * A0_FLOOR:.0f}% at every L tried ({gate['checks']['a0_floor']['acc_by_L']})")
        print("SANITY GATE FAILED: " + "; ".join(why) + ". No main-run generation was done; the pilot outputs and the gate result are saved. "
              "Check the model, the chat template and the output format before spending more GPU time.")
        return 4
    L, R = (selA["value"] if selA else None), (selC["value"] if selC else None)
    seeds_by_unit = main_units(doc, mod, dictionary, R, n, part)
    for u in units:                                            # one resumable unit at a time (arms of a unit share seeds)
        data = build_unit(mod, dictionary, system, u, seeds_by_unit[u], L, R)
        run_unit(out, model, mod, rd, system, gen, meta, "main", data, a.max_model_len, log)
    write_manifest(out, meta, a.build_id, a.common_id, model, part, seeds_by_unit, L, R, selA, selC, rev, gate, a.max_model_len)
    log("DONE stage 3", model, f"part {part}", f"L = {L}" + (" (marginal)" if selA and selA["marginal"] else ""), f"R = {R}" + (" (marginal)" if selC and selC["marginal"] else ""))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run")
    r.add_argument("--model", required=True, choices=sorted(MODELS))
    r.add_argument("--part", choices=sorted(PARTS), default="all")
    r.add_argument("--out", required=True); r.add_argument("--paper-dir", required=True)
    r.add_argument("--build-id", default=""); r.add_argument("--common-id", default="")
    r.add_argument("--tp", type=int, default=2); r.add_argument("--n", type=int, default=None)
    r.add_argument("--max-model-len", type=int, default=MAX_LEN)
    ap.add_argument("--write-seeds", action="store_true"); ap.add_argument("--check-seeds", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return run_main(a)
    if a.write_seeds:
        SEEDS_FILE.write_text(json.dumps(generate_seeds(), indent=1) + "\n", encoding="utf-8", newline="\n")
        print("wrote", SEEDS_FILE)
    try:
        check_seeds()
    except PS.SeedOverlapError as e:
        print("STOP:", e)
        return 2
    print("ok: stage 3 seeds are disjoint from Stage 1, Stage 1c, the Stage 2 pilot block, the contagion blocks and data/stage2_seeds.json (if present)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
