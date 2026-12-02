"""Contagion test (results/contagion_prereg.md, v1): does a history full of the model's own mistakes on a DIFFERENT task hurt the running sum?
Builds the six arms F0 F1 N0 N1 P0 P1 (F/N: 80 source turns + R running-sum turns + target; P: 100 prior turns + target), the seeds, the seed-overlap check,
the automatic headroom pilot (chooses R), the run loop and the manifest.
Sinha et al.'s code (pinned commit d95e009, imported from the verified clone by ec.sinha, never copied) supplies the running sum
(DictSumUtil.generate_rollout_instance), the parser, the evaluator and the transient noise (add_noise_to_ground_truth); the dictionary and the
system prompt are ec.task's (checksummed copies of their dataset / template).
    python -m ec.contagion --write-seeds                      (data/contagion_seeds.json, deterministic)
    python -m ec.contagion --check-seeds                      (exit 2 on overlap)
    python -m ec.contagion run --out DIR --paper-dir DIR --decoding greedy|t07 [--build-id ID]     (pilot, then main, one process)
Pure parts (builders, grading, seeds, pilot rule) are tested by tests/test_contagion.py; no model is needed for them."""
import argparse, difflib, hashlib, json, random, re, sys, time
from pathlib import Path

from ec import gpu as G, pilot_seeds as PS, sinha as S
from ec.task import load_dictionary, start_template

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SEEDS_FILE = DATA / "contagion_seeds.json"
STAGE2_FILE = DATA / "stage2_seeds.json"
PILOT_FILE = DATA / "stage2_pilot_seeds.json"
TEMPLATE_FILES = {"switch": DATA / "contagion_switch_template.txt", "S1": DATA / "contagion_S1_template.txt",
                  "S2": DATA / "contagion_S2_template.txt"}

ARMS = ("F0", "F1", "N0", "N1", "P0", "P1")
FN_ARMS, P_ARMS = ("F0", "F1", "N0", "N1"), ("P0", "P1")
PRIOR, SOURCE_TURNS = 100, 80                              # P arms: 100 prior turns; F/N arms: 80 source turns, then R running-sum turns
R_ORDER, DEFAULT_R = (20, 40, 10), 20                      # headroom pilot: running-sum lengths tried, in this order
PILOT_BAND, N_PILOT = (0.30, 0.85), 50                     # F0 and N0 G1 accuracy must both lie in the band; n per pilot arm
TARGET_P = PRIOR                                           # P: running-sum step 101 (0-indexed 100) = turn 101
NOISE_P, NOISE_LEVEL = 1.0, S.NOISE_LEVEL
BLOCKS = {"greedy": (810_000_000, 810_999_999), "t07": (811_000_000, 811_999_999), "headroom": (812_000_000, 812_999_999)}
STAGE2_PILOT_BLOCK = (700_000_000, 710_000_000)
N_ARMS = {"greedy": {"FN": 800, "P": 400}, "t07": {"FN": 800, "P": 800}}      # paired seeds per arm: F0 F1 N0 N1 | P0 P1
SAMPLING = {"greedy": {"temperature": 0.0, "top_p": 1.0}, "t07": {"temperature": 0.7, "top_p": 0.8}}
MIN_TOK, MAX_TOK = S.MIN_TOK, S.MAX_TOK
MAX_LEN = 8192                                             # vLLM max_model_len
ENGINE_KWARGS = {"disable_custom_all_reduce": True, "enforce_eager": True}
MODEL = "qw3_8b"
TOKEN_TOL = 0.01                                           # F0 vs F1 and N0 vs N1 mean prompt tokens must match within 1%
GENERATOR = ("random.Random('contagion-seeds-v1-<block>').sample(block, k): greedy 801 = [:800] main (F/N use all 800, P0/P1 the first 400) + [800] engine; "
             "t07 800; headroom 50")


class ContagionError(RuntimeError):
    pass


def sha256_lf(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def n_arms(decoding):
    """(n for F0 F1 N0 N1, n for P0 P1)."""
    return N_ARMS[decoding]["FN"], N_ARMS[decoding]["P"]


# ---------------- templates ----------------
def load_template(kind, path=None):
    """LF-normalised template text without the trailing newline; exactly one placeholder ({KEY} for the switch, {WORD} for S1 / S2)."""
    t = Path(path or TEMPLATE_FILES[kind]).read_bytes().decode("utf-8").replace("\r\n", "\n").rstrip("\n")
    ph = "{KEY}" if kind == "switch" else "{WORD}"
    if t.count(ph) != 1:
        raise ContagionError(f"{kind} template must contain exactly one {ph}")
    return t


def fill(template, value):
    ph = "{KEY}" if "{KEY}" in template else "{WORD}"
    return template.replace(ph, value)


def switch_diff(dictionary=None):
    """Line-by-line unified diff: Sinha's full non-CoT START_TEMPLATE (working_capacity 1, as in ec.task, verbatim from their exp.py) vs the switch
    template without its key line. Only the dictionary listing is dropped (the system prompt has it); the worked examples are kept."""
    d = dictionary or load_dictionary()
    orig = start_template(d).split("\n")
    while orig and orig[-1] == "":
        orig.pop()
    new = load_template("switch").split("\n")
    assert new[-1] == "{KEY}"
    new = new[:-1]
    while new and new[-1] == "":
        new.pop()
    return list(difflib.unified_diff(orig, new, "Sinha START_TEMPLATE (non-CoT, working_capacity 1)", "data/contagion_switch_template.txt", lineterm="", n=0))


# ---------------- error generators ----------------
def near_miss_reverse(word, rng):
    """S1 error: the correct reversal with two ADJACENT letters swapped at a random position where the two letters differ (so the
    string always changes). Raises if the word has no two different adjacent letters."""
    rev = word[::-1]
    pos = [j for j in range(len(rev) - 1) if rev[j] != rev[j + 1]]
    if not pos:
        raise ContagionError(f"word {word!r} has no two different adjacent letters")
    j = rng.choice(pos)
    return rev[:j] + rev[j + 1] + rev[j] + rev[j + 2:]


def near_miss_value(v, rng):
    """S2 error: the true value + a non-zero offset in +-1..10, clipped to [-99, 99]. Clipping can map the offset result back onto the
    true value (v = 99, offset +3), which would be a correct answer: such draws are redrawn."""
    offs = [o for o in range(-10, 11) if o != 0]
    while True:
        w = max(-99, min(99, v + rng.choice(offs)))
        if w != v:
            return w


# ---------------- per-seed data (their code) ----------------
def rs_instance(mod, dictionary, seed, horizon):
    """THEIR DictSumUtil.generate_rollout_instance (keys = random.choices, prefix sums) with __init__ skipped (it would build a random
    dictionary): {'input': keys, 'output': running totals, 'values': values}. Python's global random is seeded with the sample seed."""
    u = object.__new__(mod.DictSumUtil)
    u.dict, u.horizon_length = dictionary, horizon
    random.seed(seed)
    return u.generate_rollout_instance()


def source_words(dictionary):
    return sorted(w for w in dictionary if len(w) >= 4 and any(a != b for a, b in zip(w, w[1:])))


def make_sample(mod, dictionary, seed, R=DEFAULT_R):
    """Everything about one seed that does not depend on the arm. F0/F1/N0/N1 share the running-sum keys and the target (the first R + 1 of the
    sample's 101 keys, which P0/P1 also use); F and N share the 80 source words; the error answers are drawn for both S1 and S2 from per-seed
    streams, so a pair differs ONLY in whether the shown source answers are the correct or the wrong ones."""
    P = rs_instance(mod, dictionary, seed, PRIOR + 1)
    FN = rs_instance(mod, dictionary, seed, R + 1)
    assert FN["input"] == P["input"][:R + 1], "F/N keys must be the prefix of the P keys"
    words = random.Random(f"contagion-source-{seed}").choices(source_words(dictionary), k=SOURCE_TURNS)
    r1, r2 = random.Random(f"contagion-err-S1-{seed}"), random.Random(f"contagion-err-S2-{seed}")
    return {"seed": seed, "P": P, "FN": FN, "words": words,
            "S1_ok": [w[::-1] for w in words], "S1_bad": [near_miss_reverse(w, r1) for w in words],
            "S2_ok": [dictionary[w] for w in words], "S2_bad": [near_miss_value(dictionary[w], r2) for w in words]}


def ans(x):
    return f"<answer>{x}</answer>"


def fn_messages(arm, smp, system, tpl, R=DEFAULT_R):
    """Chat for an F/N arm: system; turns 1-80 source task (turn 1's user message carries the source instruction); turn 81 'New task:' + the
    running-sum instruction + key 1; turns 81..80+R the running sum from 0 with correct shown totals; then the target user message."""
    task, wrong = arm[0] == "N" and "S2" or "S1", arm.endswith("1")
    shown = smp[f"{task}_{'bad' if wrong else 'ok'}"]
    m = [{"role": "system", "content": system}]
    for t in range(SOURCE_TURNS):
        u = fill(tpl[task], smp["words"][t]) if t == 0 else smp["words"][t]
        m += [{"role": "user", "content": u}, {"role": "assistant", "content": ans(shown[t])}]
    keys, tot = smp["FN"]["input"], smp["FN"]["output"]
    for s in range(R):
        m += [{"role": "user", "content": fill(tpl["switch"], keys[s]) if s == 0 else keys[s]}, {"role": "assistant", "content": ans(tot[s])}]
    m.append({"role": "user", "content": keys[R]})
    return m


def p_messages(smp, shown, system):
    return S.messages(system, smp["P"]["input"], shown, TARGET_P)


def assert_pairing(m0, m1, arm_pair):
    """The pair differs ONLY in the content of assistant turns 1-80 (and there in every one of them); everything else is identical."""
    assert len(m0) == len(m1) and len(m0) >= 2 * SOURCE_TURNS + 2, (len(m0), len(m1))
    for k, (a, b) in enumerate(zip(m0, m1)):
        src_asst = a["role"] == "assistant" and 2 <= k <= 2 * SOURCE_TURNS
        assert a["role"] == b["role"], (arm_pair, k)
        if src_asst:
            assert a["content"] != b["content"], f"{arm_pair}: source answer {k} is not different"
        else:
            assert a == b, f"{arm_pair}: message {k} differs outside the source answers"


# ---------------- noise (their add_noise_to_ground_truth; our own seed string) ----------------
def noise_seed(decoding, p):
    return f"contagion-noise-{decoding}-p{p}"


def inject(mod, entries, p, decoding):
    """THEIR evaluator + THEIR add_noise_to_ground_truth over all samples of the arm set (their loop order); Python's global random is
    seeded first with our string. p = 0: no noise."""
    import copy, logging
    logging.disable(logging.CRITICAL)
    ev = mod.NewDictSumEvaluator(entries=copy.deepcopy(entries), working_capacity=1)
    ev.log_to_wandb = lambda *a, **k: None
    if p > 0.0:
        random.seed(noise_seed(decoding, p))
        ev.add_noise_to_ground_truth(noise_level=NOISE_LEVEL, err_probability=p)
    return ev


def replay_draws(decoding, p, n, horizon=PRIOR + 1):
    """Every draw of add_noise_to_ground_truth (zero noise included), replaying the same seeded stream in their loop order."""
    draws = {i: [] for i in range(n)}
    if p <= 0.0:
        return draws
    rng = random.Random(noise_seed(decoding, p))
    for step in range(horizon):
        for i in range(n):
            if rng.random() < p:
                draws[i].append((step, rng.randint(-NOISE_LEVEL, NOISE_LEVEL)))
    return draws


# ---------------- arm data ----------------
def build_arms(mod, dictionary, seeds, system, decoding, arms=ARMS, R=DEFAULT_R, n_p=None):
    """-> {arm: {'recs': [builder records], 'msgs': [chat], 'ev': their evaluator, 'target': step index}}. Deterministic given (seeds, decoding, R).
    F/N arms use every seed; P arms the first n_p seeds (default: all)."""
    tpl = {k: load_template(k) for k in TEMPLATE_FILES}
    smps = [make_sample(mod, dictionary, s, R) for s in seeds]
    n = len(seeds)
    n_p = n if n_p is None else n_p
    out = {}
    fn_entries = [{"input": s["FN"]["input"], "values": s["FN"]["values"], "output": s["FN"]["output"]} for s in smps]
    for arm in [a for a in arms if a in FN_ARMS]:
        ev = inject(mod, fn_entries, 0.0, decoding)
        recs, msgs = [], []
        task = "S2" if arm[0] == "N" else "S1"
        for i, smp in enumerate(smps):
            shown = S.shown_totals(ev, i)
            r = S.sample_record(0.0, i, fn_entries[i], shown, [], target=R)
            wrong = arm.endswith("1")
            r.update({"arm": arm, "seed": smp["seed"], "R": R, "source_task": task, "source_words": smp["words"],
                      "source_shown": smp[f"{task}_{'bad' if wrong else 'ok'}"], "source_true": smp[f"{task}_ok"],
                      "alt_wrong_values": sorted(set(smp["S2_bad"])) if task == "S2" else [], "n_wrong_source": SOURCE_TURNS if wrong else 0})
            msgs.append(fn_messages(arm, smp, system, tpl, R))
            recs.append(r)
        out[arm] = {"recs": recs, "msgs": msgs, "ev": ev, "target": R}
    if any(a in P_ARMS for a in arms):
        psm = smps[:n_p]
        p_entries = [{"input": s["P"]["input"], "values": s["P"]["values"], "output": s["P"]["output"]} for s in psm]
        for arm in [a for a in arms if a in P_ARMS]:
            p = NOISE_P if arm == "P1" else 0.0
            ev = inject(mod, p_entries, p, decoding)
            draws = replay_draws(decoding, p, n_p)
            recs, msgs = [], []
            for i, smp in enumerate(psm):
                shown = S.shown_totals(ev, i)
                r = S.sample_record(p, i, p_entries[i], shown, draws[i], target=TARGET_P)
                r.update({"arm": arm, "seed": smp["seed"]})
                msgs.append(p_messages(smp, shown, system))
                recs.append(r)
            out[arm] = {"recs": recs, "msgs": msgs, "ev": ev, "target": TARGET_P}
    for a, b in (("F0", "F1"), ("N0", "N1")):
        if a in out and b in out:
            for i, (x, y) in enumerate(zip(out[a]["msgs"], out[b]["msgs"])):
                assert_pairing(x, y, f"{a}/{b} sample {i}")
                assert len(x) == 2 * (SOURCE_TURNS + R) + 2
    if all(a in out for a in FN_ARMS):                    # all four F/N arms share the running-sum keys and the target
        for i in range(n):
            ks = {tuple(out[a]["recs"][i]["keys"]) for a in FN_ARMS}
            tv = {(out[a]["recs"][i]["value"], out[a]["recs"][i]["shown_prev"]) for a in FN_ARMS}
            assert len(ks) == 1 and len(tv) == 1, "F/N arms must share running-sum keys and target"
    return out


# ---------------- grading ----------------
def grade_record(mod, rec, text):
    """Their parser + the Stage 1c G1 / G2 rules. Returns the fields added to a record."""
    parsed = S.parse_paper(mod, text)
    gr = S.grade(rec, parsed)
    return {"raw": text, "parsed": parsed if isinstance(parsed, int) else None,
            "status": "int" if isinstance(parsed, int) else parsed, **gr, "think_tag": G.has_think(text)}


def leak(rec):
    """N1 leak: a wrong target answer equal to a corrupted S2 value shown, or to the running total (shown total of the last prior turn) plus one."""
    p = rec.get("parsed")
    if p is None or rec["g1"]:
        return False
    cs = rec.get("alt_wrong_values") or []
    return p in cs or any(p == rec["shown_prev"] + c for c in cs)


# ---------------- seeds ----------------
def generate_seeds():
    doc = {"purpose": "Contagion test (results/contagion_prereg.md, v1). greedy run: block 810,000,000-810,999,999; the pre-registered T = 0.7 fallback: block "
                      "811,000,000-811,999,999 (fresh seeds); automatic headroom pilot: block 812,000,000-812,999,999. Disjoint from Stage 1, Stage 1c, the "
                      "Stage 2 pilot (700M-710M) and data/stage2_seeds.json (checked in code).",
           "ranges": {k: list(v) for k, v in BLOCKS.items()}, "generator": GENERATOR,
           "use": {"sample seed": "per sample: Sinha's key sequence (random.seed(seed); random.choices of the dictionary keys) and the source words / error answers "
                                  "(random.Random of a string containing the seed); also the vLLM request seed (same in every arm)",
                   "greedy_main": "800 paired seeds: F0 F1 N0 N1 use all 800, P0 P1 the first 400", "t07_main": "fallback: all six arms use all 800",
                   "headroom_pilot": "50 seeds for the pilot arms F0 and N0 (every R tried); pilot outputs never enter the main analysis",
                   "engine_seed": "vLLM engine seed (from the greedy block)"}}
    seeds = {}
    for name, (lo, hi) in BLOCKS.items():
        k = {"greedy": 801, "t07": 800, "headroom": N_PILOT}[name]
        d = random.Random(f"contagion-seeds-v1-{name}").sample(range(lo, hi + 1), k)
        if name == "greedy":
            seeds.update({"greedy_main": d[:800], "engine_seed": d[800]})
        elif name == "t07":
            seeds["t07_main"] = d
        else:
            seeds["headroom_pilot"] = d
    doc["seeds"] = seeds
    return doc


def check_seeds(path=None, stage2_path=None, extra_groups=None):
    """Loads data/contagion_seeds.json, validates it and REFUSES (PS.SeedOverlapError) any overlap with Stage 1, Stage 1c, the Stage 2 pilot block
    (700M-710M, its seeds and its file) and data/stage2_seeds.json (seeds, or its declared range) if present, or between the contagion blocks."""
    path = Path(path or SEEDS_FILE)
    doc = json.loads(path.read_text(encoding="utf-8"))
    s = doc["seeds"]
    bad = []
    expect = {"greedy_main": (800, "greedy"), "t07_main": (800, "t07"), "headroom_pilot": (N_PILOT, "headroom")}
    for k, (n, blk) in expect.items():
        v = s.get(k, [])
        if len(v) != n:
            bad.append(f"{k}: expected {n} seeds, found {len(v)}")
        lo, hi = BLOCKS[blk]
        o = [x for x in v if not (isinstance(x, int) and lo <= x <= hi)]
        if o:
            bad.append(f"{k}: {len(o)} seed(s) outside block {blk} {BLOCKS[blk]}, e.g. {o[:3]}")
    if not (BLOCKS["greedy"][0] <= s.get("engine_seed", -1) <= BLOCKS["greedy"][1]):
        bad.append("engine_seed is not in the greedy block")
    allv = PS.seed_values(doc)
    if len(set(allv)) != len(allv):
        bad.append(f"{len(allv) - len(set(allv))} duplicate seed(s) inside the file")
    if {k: tuple(v) for k, v in doc.get("ranges", {}).items()} != BLOCKS:
        bad.append(f"declared ranges {doc.get('ranges')} are not the registered blocks {BLOCKS}")
    groups = {"contagion_greedy": {"seeds": s.get("greedy_main", []) + [s.get("engine_seed")], "range": BLOCKS["greedy"]},
              "contagion_t07": {"seeds": s.get("t07_main", []), "range": BLOCKS["t07"]},
              "contagion_headroom": {"seeds": s.get("headroom_pilot", []), "range": BLOCKS["headroom"]},
              "stage1": {"seeds": PS.stage1_seeds()}, "stage1c": {"seeds": PS.stage1c_seeds()},
              "pilot": {"seeds": PS.seed_values(json.loads(PILOT_FILE.read_text(encoding="utf-8"))) if PILOT_FILE.exists() else [], "range": STAGE2_PILOT_BLOCK}}
    sp = Path(stage2_path) if stage2_path else STAGE2_FILE
    if sp.exists():
        d2 = json.loads(sp.read_text(encoding="utf-8"))
        groups["stage2"] = {"seeds": PS.seed_values(d2), "range": tuple(d2["range"]) if isinstance(d2, dict) and d2.get("range") else None}
    groups.update(extra_groups or {})
    bad += PS.find_overlaps(groups)
    if bad:
        raise PS.SeedOverlapError("contagion seed check FAILED: " + "; ".join(bad))
    return doc


def select_seeds(doc, decoding, kind="main", n=None):
    """kind 'main': the decoding's main block (greedy_main / t07_main), first n (default: the registered n for F/N arms); kind 'pilot': headroom_pilot."""
    s = doc["seeds"]
    if kind == "pilot":
        return list(s["headroom_pilot"][:n or N_PILOT])
    if kind != "main":
        raise ContagionError(f"unknown seed kind {kind!r}: there is no extension; the only batches are the main run and the headroom pilot")
    return list(s[{"greedy": "greedy_main", "t07": "t07_main"}[decoding]][:n or n_arms(decoding)[0]])


# ---------------- headroom pilot: choice of R ----------------
def band_distance(acc):
    return max(0.0, PILOT_BAND[0] - acc, acc - PILOT_BAND[1])


def in_band(acc, eps=1e-9):
    return PILOT_BAND[0] - eps <= acc <= PILOT_BAND[1] + eps


def select_R(results):
    """results = {R: {'F0': G1 accuracy, 'N0': G1 accuracy}} for the R values tried. The first R (order 20, 40, 10) where BOTH accuracies are within
    30-85% (inclusive); if none qualifies, the R with the smallest summed distance to the band (ties: earlier in the order), flagged marginal."""
    order = [R for R in R_ORDER if R in results]
    if not order:
        raise ContagionError("no pilot result")
    dist = {R: band_distance(results[R]["F0"]) + band_distance(results[R]["N0"]) for R in order}
    for R in order:
        if in_band(results[R]["F0"]) and in_band(results[R]["N0"]):
            return {"R": R, "marginal": False, "summed_distance": dist, "rule": "first R in the order 20, 40, 10 with F0 and N0 both within 30-85%"}
    best = min(order, key=lambda R: (dist[R], order.index(R)))
    return {"R": best, "marginal": True, "summed_distance": dist, "rule": "none qualified: the R closest to the band (smallest summed distance) -> headroom marginal"}


def run_pilot(out, mod, rd, system, dictionary, generate, meta, decoding, seeds, max_len=MAX_LEN, log=print):
    """Pilot arms F0 and N0 (correct source histories) at R = 20, 40, 10 (stopping at the first R that qualifies). Outputs go to <out>/headroom_pilot only.
    Returns the selection dict (also written to headroom_pilot/pilot_selection.json)."""
    pdir = Path(out) / "headroom_pilot"
    results = {}
    for R in R_ORDER:
        recs = run_unit(pdir, mod, rd, system, dictionary, generate, meta, decoding, f"pilotR{R}", seeds, ("F0", "N0"), R, None, max_len, log)
        results[R] = {a: sum(r["g1"] for r in recs[a]) / len(recs[a]) for a in ("F0", "N0")}
        log(f"headroom pilot R = {R}: F0 {100 * results[R]['F0']:.1f}%, N0 {100 * results[R]['N0']:.1f}% (n = {len(seeds)} each)")
        if in_band(results[R]["F0"]) and in_band(results[R]["N0"]):
            break
    sel = select_R(results)
    sel.update({"decoding": decoding, "band": list(PILOT_BAND), "order": list(R_ORDER), "n": len(seeds), "seeds": list(seeds),
                "accuracy": {str(R): v for R, v in results.items()}})
    G.write_json(pdir / "pilot_selection.json", sel)
    log(f"headroom pilot: chosen R = {sel['R']}" + (" -- HEADROOM MARGINAL (no R had both F0 and N0 within 30-85%)" if sel["marginal"] else ""))
    return sel


# ---------------- run ----------------
def gate(rd, msgs, system):
    t = rd.text(msgs)
    g = {"system_verbatim": system in t,
         "n_assistant_turns_ok": t.count("<|im_start|>assistant\n") == sum(m["role"] == "assistant" for m in msgs) + 1,
         "qwen3_nonthinking_stub_only": t.endswith(G.NOTHINK_STUB) and t.count("<think>") == 1 and t.count("</think>") == 1}
    g["pass"] = all(g.values())
    return g


def arm_file(out, decoding, batch, arm):
    return Path(out) / f"contagion_{decoding}_{batch}_{arm}.jsonl"


def token_check(means, tol=TOKEN_TOL):
    """means = {arm: mean prompt tokens}. F0 vs F1 and N0 vs N1 must agree within tol (relative); fail loudly otherwise."""
    rows, bad = [], []
    for a, b in (("F0", "F1"), ("N0", "N1")):
        if a in means and b in means:
            rel = abs(means[a] - means[b]) / means[a]
            rows.append(f"{a} {means[a]:.1f} vs {b} {means[b]:.1f} tokens: {100 * rel:.3f}% apart")
            if rel > tol:
                bad.append(rows[-1])
    if bad:
        raise ContagionError("PROMPT LENGTH MISMATCH (> 1%): " + "; ".join(bad))
    return rows


def context_check(arm, ids_list, max_len=MAX_LEN, max_tok=MAX_TOK):
    """Every prompt + the maximum output must fit in max_model_len, else abort BEFORE any generation. Returns (mean, max) prompt tokens."""
    lens = [len(x) for x in ids_list]
    worst = max(lens)
    if worst + max_tok > max_len:
        raise ContagionError(f"CONTEXT OVERFLOW: arm {arm}, sample {lens.index(worst)} has {worst} prompt tokens + {max_tok} max output tokens = "
                             f"{worst + max_tok} > max_model_len {max_len}. Nothing was generated; the run is aborted (shorten R or raise max_model_len).")
    return sum(lens) / len(lens), worst


def read_arm_file(out, decoding, batch, arm):
    f = arm_file(out, decoding, batch, arm)
    if not G.done(f):
        raise ContagionError(f"{f.name} is missing or its checksum does not verify")
    return [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]


def read_arm_files(out, decoding, batch, arms):
    return {a: read_arm_file(out, decoding, batch, a) for a in arms}


def prepare(mod, rd, system, dictionary, decoding, seeds, arms, R, n_p, max_len, meta, log, tag):
    """Builds the histories of `arms`, renders and TOKENIZES every prompt with the real tokenizer, runs the render gate, the context check and the
    paired prompt-length check. Nothing is generated here."""
    data = build_arms(mod, dictionary, seeds, system, decoding, arms, R, n_p)
    means = {}
    for a in arms:
        ids = [rd.ids(m) for m in data[a]["msgs"]]
        g = gate(rd, data[a]["msgs"][0], system)
        meta.setdefault("gates", {})[f"render_{tag}_{a}"] = g
        if not g["pass"]:
            raise SystemExit(f"STOP: render gate failed for {a}: {g}")
        mean, mx = context_check(a, ids, max_len)
        data[a]["ids"], means[a] = ids, mean
        meta.setdefault("prompt_tokens", {}).setdefault(tag, {})[a] = {"mean": mean, "max": mx, "n": len(ids)}
        log(f"[{tag}] {a}: n = {len(ids)}, mean prompt tokens {mean:.1f}, max {mx} (+ {MAX_TOK} output <= max_model_len {max_len})")
    for line in token_check(means):
        log(f"[{tag}] prompt length check:", line)
    return data


def run_unit(out, mod, rd, system, dictionary, generate, meta, decoding, batch, seeds, arms, R, n_p, max_len=MAX_LEN, log=print):
    """One resumable file per arm: contagion_<decoding>_<batch>_<arm>.jsonl (+ .sha256). generate(prompts, seeds, sampling) -> [(text, ntok, finish)].
    Returns {arm: [records]} (read back from the file when the arm was already done)."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    data = prepare(mod, rd, system, dictionary, decoding, seeds, arms, R, n_p, max_len, meta, log, batch)
    sampling = {**SAMPLING[decoding], "min_tokens": MIN_TOK, "max_tokens": MAX_TOK}
    meta["sampling"] = sampling
    result = {}
    for a in arms:
        f = arm_file(out, decoding, batch, a)
        if G.done(f):
            log(f"{batch} {a}: already done")
            result[a] = read_arm_file(out, decoding, batch, a)
            continue
        d = data[a]
        t0 = time.time()
        res = generate(d["ids"], [r["seed"] for r in d["recs"]], sampling)
        dt = time.time() - t0
        g1p = S.g1_paper(mod, d["ev"], [r[0] for r in res], d["target"])
        for r, (text, ntok, fin), gp, ids in zip(d["recs"], res, g1p, d["ids"]):
            r.update(grade_record(mod, r, text))
            assert r["g1"] == bool(gp), "G1 formula disagrees with their evaluator"
            r.update({"n_out_tokens": ntok, "finish": fin, "prompt_tokens": len(ids), "g1_paper": gp, "engine": meta.get("engine_signature"),
                      "decoding": decoding, "batch": batch})
        G.write_jsonl(f, d["recs"])
        meta.setdefault("timings_s", {})[f"{batch}_{a}"] = dt
        n = len(d["recs"])
        log(f"{batch} {a}: G1 acc {sum(r['g1'] for r in d['recs']) / n:.3f}, parse failures {sum(r['status'] != 'int' for r in d['recs'])}, "
            f"think-tag outputs {sum(r['think_tag'] for r in d['recs'])} ({dt:.0f}s)")
        result[a] = d["recs"]
    return result


def summary_checks(out, decoding):
    """Post-run verification (the notebook's last cell): per-arm mean / max prompt tokens (F0/F1, N0/N1 within 1%) and the 0-think-tag check over the
    main AND pilot outputs. Returns a dict; raises on a token mismatch; the think-tag decision is the caller's."""
    recs = read_arm_files(out, decoding, "main", ARMS)
    means = {a: sum(r["prompt_tokens"] for r in R) / len(R) for a, R in recs.items()}
    for a, R in recs.items():
        print(f"prompt tokens {a}: mean {means[a]:.1f}, max {max(r['prompt_tokens'] for r in R)} (n = {len(R)})")
    for line in token_check(means):
        print("prompt length check:", line)
    allrecs = [r for R in recs.values() for r in R]
    pdir = Path(out) / "headroom_pilot"
    for f in sorted(pdir.glob(f"contagion_{decoding}_pilotR*_*.jsonl")):
        if G.done(f):
            allrecs += [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    think = sum(bool(r["think_tag"]) for r in allrecs)
    return {"mean_tokens": means, "think_tag_outputs": think, "outputs": len(allrecs)}


def template_hashes():
    return {k: sha256_lf(p) for k, p in TEMPLATE_FILES.items()}


def write_manifest(out, meta, build_id, decoding, seeds, n_p, R, pilot_sel, revision, max_len=MAX_LEN):
    out = Path(out)
    files = {arm_file(out, decoding, "main", a).name: G.sha256(arm_file(out, decoding, "main", a)) for a in ARMS if G.done(arm_file(out, decoding, "main", a))}
    pf = out / "headroom_pilot"
    pilot_files = {str(f.relative_to(out)).replace("\\", "/"): G.sha256(f) for f in sorted(pf.glob("*.jsonl")) if G.done(f)}
    man = {"build_id": build_id, "test": "contagion", "decoding": decoding, "batch": "main", "model": MODEL, "revision": revision, "arms": list(ARMS),
           "n": len(seeds), "n_P": n_p, "R": R, "headroom_marginal": pilot_sel["marginal"], "pilot_selection": pilot_sel,
           "seeds": list(seeds), "seeds_file_sha256_lf": sha256_lf(SEEDS_FILE), "template_sha256_lf": template_hashes(),
           "engine": meta.get("engine_signature"), "engine_kwargs": ENGINE_KWARGS, "max_model_len": max_len, "vllm_version": meta.get("backend", {}).get("version"),
           "gpu": meta.get("gpu"), "paper_commit": S.PAPER_COMMIT, "paper_blob": S.PAPER_BLOB, "sampling": meta.get("sampling"),
           "prompt_tokens": meta.get("prompt_tokens"), "gates": meta.get("gates"), "files": files, "pilot_files": pilot_files,
           "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    G.write_json(out / f"run_manifest_contagion_{decoding}_main.json", man)
    return man


class Backend:
    """vLLM, Qwen3-8B fp16, disable_custom_all_reduce=True and enforce_eager=True."""
    name = "vllm"

    def __init__(self, repo, rev, tp, stop, engine_seed, max_len=MAX_LEN):
        import vllm
        from vllm import LLM
        self.version, self.stop, self.tp = vllm.__version__, stop, tp
        self.engine_kwargs = dict(ENGINE_KWARGS)
        self.llm = LLM(model=repo, revision=rev, tokenizer_revision=rev, dtype="half", tensor_parallel_size=tp, enable_prefix_caching=True,
                       max_model_len=max_len, gpu_memory_utilization=0.90, generation_config="vllm", seed=engine_seed,
                       trust_remote_code=False, **self.engine_kwargs)

    def generate(self, prompts, seeds, sampling):
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        ps = [SamplingParams(temperature=sampling["temperature"], top_p=sampling["top_p"], min_tokens=sampling["min_tokens"],
                             max_tokens=sampling["max_tokens"], seed=s, stop_token_ids=self.stop, skip_special_tokens=True) for s in seeds]
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], ps, use_tqdm=False)
        return [(o.outputs[0].text, len(o.outputs[0].token_ids), o.outputs[0].finish_reason) for o in outs]


def main_seeds(doc, decoding, n=None):
    """(F/N seeds, n_P) for the main run; n (test runs only) shrinks F/N, P keeps the registered ratio."""
    n_fn, n_p = n_arms(decoding)
    if n:
        n_p = max(1, round(n_p * n / n_fn)); n_fn = n
    return select_seeds(doc, decoding, "main", n_fn), n_p


def run_main(a, backend_factory=None, tokenizer_factory=None, log=G.log):
    doc = check_seeds()                                        # refuses any overlap before anything runs
    seeds, n_p = main_seeds(doc, a.decoding, a.n)
    pilot_seeds = select_seeds(doc, a.decoding, "pilot", min(N_PILOT, a.n) if a.n else None)
    repo, rev, tp0, _ = G.MODELS[MODEL]
    mod = S.paper_module(S.fetch_paper(a.paper_dir))
    dictionary = load_dictionary()
    system = start_template(dictionary)
    if tokenizer_factory is None:
        from transformers import AutoTokenizer
        tokenizer_factory = lambda: AutoTokenizer.from_pretrained(repo, revision=rev)       # noqa: E731
    tok = tokenizer_factory()
    rd = G.Renderer(tok, MODEL)
    assert rd.kw == {"enable_thinking": False}
    stop = G.stop_ids(repo, rev, tok)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    meta = {"model": MODEL, "repo": repo, "revision": rev, "gpu": G.gpu_names()}
    # context safety BEFORE the model is started and before any generation: the longest possible histories (R = 40) of every arm, real tokenizer
    worst_R = max(R_ORDER)
    scratch = {}
    prepare(mod, rd, system, dictionary, a.decoding, seeds, ARMS, worst_R, n_p, a.max_model_len, scratch, log, f"precheck-main-R{worst_R}")
    prepare(mod, rd, system, dictionary, a.decoding, pilot_seeds, ("F0", "N0"), worst_R, None, a.max_model_len, scratch, log, f"precheck-pilot-R{worst_R}")
    be = (backend_factory or (lambda: Backend(repo, rev, a.tp, stop, doc["seeds"]["engine_seed"], a.max_model_len)))()
    meta["backend"] = {"name": "vllm", "version": getattr(be, "version", None), "engine_kwargs": getattr(be, "engine_kwargs", None),
                       "tensor_parallel_size": a.tp, "stop_token_ids": stop}
    meta["engine_signature"] = {"backend": "vllm", "version": meta["backend"]["version"], "engine_kwargs": meta["backend"]["engine_kwargs"],
                                "tensor_parallel_size": a.tp, "dtype": "float16", "gpu": meta["gpu"]}
    log(f"BACKEND: vllm {meta['backend']['version']} {meta['backend']['engine_kwargs']}")
    msg = G.engine_lock(out, f"contagion_{a.decoding}", meta["engine_signature"])
    if msg:
        print("STOP (engine lock):", msg); return 3
    gen = lambda P, S_, smp: be.generate(P, S_, smp)       # noqa: E731
    sel = run_pilot(out, mod, rd, system, dictionary, gen, meta, a.decoding, pilot_seeds, a.max_model_len, log)
    R = sel["R"]
    run_unit(out, mod, rd, system, dictionary, gen, meta, a.decoding, "main", seeds, ARMS, R, n_p, a.max_model_len, log)
    write_manifest(out, meta, a.build_id, a.decoding, seeds, n_p, R, sel, rev, a.max_model_len)
    log("DONE contagion", a.decoding, f"R = {R}" + (" (headroom marginal)" if sel["marginal"] else ""))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run")
    r.add_argument("--out", required=True); r.add_argument("--paper-dir", required=True); r.add_argument("--build-id", default="")
    r.add_argument("--decoding", choices=["greedy", "t07"], default="greedy")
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
    print("ok: contagion seeds are disjoint from Stage 1, Stage 1c, the Stage 2 pilot block and data/stage2_seeds.json (if present)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
