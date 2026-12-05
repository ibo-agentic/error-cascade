"""Stage 4 (results/stage4_prereg.md): the second task, a grid walk. Builders, seeds, headroom pilot, model-replacement rule, sanity gate, run loop, manifest.
Per model (Qwen3-8B, Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct; replacement list: Olmo-3-7B-Instruct), greedy, fp16, vLLM, the Stage 3 engine settings:
  Within-task arms (K moves per turn, L history turns, target = turn L+1, G1 primary): W0 clean | W1 transient corruption on every turn 1..L | W3 corruption on
  turns 1..L-5, last five positions clean. W0, W1, W3 share the moves per seed; W1 and W3 share the corruption offsets on turns 1..L-5.
  Far-contagion arms (80 source turns of word reversal from the frozen contagion source task, then R clean grid turns, target = grid turn R+1): FM0 / FM1 (first grid
  turn opens with "New task:") and FU0 / FU1 (no task header anywhere); 0 = correct, 1 = near-miss wrong source answers. FM and FU differ ONLY by the "New task:" text
  on the first grid turn; the system prompt describes both tasks in all four arms.
The source words and the wrong reversals come from the frozen contagion builder (ec.contagion.make_sample, imported); the model registry, chat-template renderer, render gate,
pilot rule and seed-overlap machinery are Stage 3's / contagion's (imported, never copied). Sinha's key-value task is NOT used here.
    python -m ec.stage4 --write-seeds | --check-seeds
    python -m ec.stage4 run --model qwen3_8b --out DIR --paper-dir DIR --build-id ID --common-id ID [--tp 2] [--n N] [--max-model-len 8192]
Exit codes of `run`: 0 complete, 3 engine lock, 4 SANITY GATE FAILED, 5 REPLACE MODEL (no pilot setting reached 30-85%). Pure parts are tested by tests/test_stage4.py."""
import argparse, hashlib, json, random, re, sys, time
from pathlib import Path

from ec import contagion as C, gpu as G, pilot_seeds as PS, sinha as S, stage3 as T3
from ec.task import load_dictionary

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SEEDS_FILE = DATA / "stage4_seeds.json"
TEMPLATE_FILE = DATA / "stage4_grid_template.txt"
STAGE3_SEEDS = DATA / "stage3_seeds.json"

BLOCKS = {"main": (815_000_000, 815_999_999), "pilot": (816_000_000, 816_099_999)}
MODELS = {**{k: T3.MODELS[k] for k in ("qwen3_8b", "llama31_8b", "qwen25_7b", "olmo3_7b")},                  # key: (repo, revision, family, role); Stage 3's pins ...
          "granite33_8b": ("ibm-granite/granite-3.3-8b-instruct", "51dd4bc2ade4059a6bd87649d68aa11e4fb2529b", "granite",       # ... plus Granite (Hub head on 2026-12-03, ungated, Apache-2.0)
                           "Second replacement model (after Olmo-3-7B-Instruct): non-Qwen family, ungated, thinking off")}
MAIN_MODELS, REPLACEMENT_MODELS = ("qwen3_8b", "llama31_8b", "qwen25_7b"), ("olmo3_7b", "granite33_8b")      # the replacement list, in order
GATED = T3.GATED
GRANITE_DATE = T3.LLAMA_DATE                         # date_string pinned for Granite exactly as for Llama (Granite 3.3's template ignores it when a system message is given)
QWEN_FAMILIES = ("qwen3", "qwen25")

ARMS_W = ("W0", "W1", "W3")
ARMS_F = ("FM0", "FM1", "FU0", "FU1")
ARMS = ARMS_W + ARMS_F
UNITS = {"W": ARMS_W, "F": ARMS_F}
UNIT_OF = {a: u for u, arms in UNITS.items() for a in arms}
N_UNIT = {"W": 400, "F": 600}
CLEAN_LAST = 5                                                       # W3: positions of turns L-4..L are clean
OFFSET_MAX = 5                                                       # corruption offset: non-zero, +-1..5, one random coordinate [TBD-E default]
SOURCE_TURNS = C.SOURCE_TURNS                                        # 80 word-reversal turns
SETTINGS_W = ((2, 100), (2, 50), (1, 100), (3, 50), (1, 50), (3, 100))   # (K, L) in the frozen order; (3, 100) is the ceiling fallback (amendment A5)
R_ORDER = (40, 20, 10, 80)                                  # R = 80 is the ceiling fallback (amendment A5)
PILOT_BAND, N_PILOT = C.PILOT_BAND, 100                     # pilot n = 100 per setting (amendment A6)
SEED_COUNTS = {"W_main": 400, "F_main": 600, "engine_seed": 1, "pilot_W": N_PILOT, "pilot_F": N_PILOT}
SEED_BLOCK = {k: ("pilot" if k.startswith("pilot") else "main") for k in SEED_COUNTS}
PARSE_FAIL_MAX = 0.20
PAIRS = (("W0", "W1"), ("W0", "W3"), ("FM0", "FM1"), ("FU0", "FU1"), ("FM0", "FU0"), ("FM1", "FU1"))      # prompt lengths within 1%
DECODING = "greedy"
MAX_LEN, MAX_TOK, TOKEN_TOL = C.MAX_LEN, C.MAX_TOK, C.TOKEN_TOL
DIRS = {"north": (0, 1), "east": (1, 0), "south": (0, -1), "west": (-1, 0)}
DIR_NAMES = ("north", "east", "south", "west")
GENERATOR = "random.Random('stage4-seeds-v1-<block>').sample(range(lo, hi + 1), total), split in the order of SEED_COUNTS (main | pilot)"


class Stage4Error(RuntimeError):
    pass


# ---------------- template ----------------
def load_sections(path=None):
    """The sections of data/stage4_grid_template.txt, LF-normalised, trailing newlines stripped. Section header lines look like '@@ NAME @@'."""
    text = Path(path or TEMPLATE_FILE).read_bytes().decode("utf-8").replace("\r\n", "\n")
    parts = re.split(r"(?m)^@@ (\w+) @@\n", text)
    secs = {parts[i]: parts[i + 1].rstrip("\n") for i in range(1, len(parts), 2)}
    need = {"GRID", "BOTH", "EXAMPLES_K1", "EXAMPLES_K2", "EXAMPLES_K3", "NEW_TASK"}
    if set(secs) != need or any(secs[k].count("{EXAMPLES}") != 1 for k in ("GRID", "BOTH")):
        raise Stage4Error(f"template sections {sorted(secs)} are not {sorted(need)} (each system prompt needs exactly one {{EXAMPLES}})")
    return secs


def system_prompt(kind, K, path=None):
    """kind 'GRID' (within-task arms W0 W1 W3: the grid walk only) or 'BOTH' (FM / FU arms: word reversal and grid walk, identical in all four)."""
    s = load_sections(path)
    return s[kind].replace("{EXAMPLES}", s[f"EXAMPLES_K{K}"]) + "\n\n"


def new_task_marker(path=None):
    return load_sections(path)["NEW_TASK"]


# ---------------- grid walk ----------------
def turn_moves(seed, t, K):
    """The K moves of turn t (1-based; the target turn is L+1 / R+1) of a seed: (direction, steps) with steps 1..9. Independent of L, R and the arm; K = 1 is a prefix of K = 2."""
    rng = random.Random(f"stage4-moves-{seed}-{t}")
    return [(rng.choice(DIR_NAMES), rng.randint(1, 9)) for _ in range(K)]


def move_text(moves):
    """'Move 3 north, then 2 west.' (K = 1: 'Move 3 north.')"""
    return "Move " + ", then ".join(f"{n} {d}" for d, n in moves) + "."


def apply_moves(pos, moves):
    x, y = pos
    for d, n in moves:
        dx, dy = DIRS[d]
        x, y = x + dx * n, y + dy * n
    return (x, y)


def offset(seed, t):
    """The transient corruption of turn t: ONE random coordinate gets a fresh non-zero offset in +-1..5. Independent per turn and of the arm / L, so W1 and W3 share it."""
    rng = random.Random(f"stage4-offset-{seed}-{t}")
    coord = rng.choice((0, 1))
    off = rng.randint(1, OFFSET_MAX) * rng.choice((-1, 1))
    return (off, 0) if coord == 0 else (0, off)


def corrupted_turns(arm, L):
    return {"W0": range(0), "W1": range(1, L + 1), "W3": range(1, L - CLEAN_LAST + 1)}[arm]


def walk(seed, K, n_turns):
    """True positions after turns 1..n_turns (index t - 1) and the moves of every turn."""
    pos, true, moves = (0, 0), [], []
    for t in range(1, n_turns + 1):
        m = turn_moves(seed, t, K)
        pos = apply_moves(pos, m)
        true.append(pos)
        moves.append(m)
    return true, moves


def shown_positions(seed, true, corrupted):
    """shown_t = true_t + e_t on corrupted turns, else true_t. The offset is TRANSIENT: it never enters the next turn's true position."""
    out = []
    for t, p in enumerate(true, start=1):
        if t in corrupted:
            e = offset(seed, t)
            out.append((p[0] + e[0], p[1] + e[1]))
        else:
            out.append(p)
    return out


def answer_text(pos):
    return f"<answer>{pos[0]}, {pos[1]}</answer>"


# ---------------- parsing and grading ----------------
_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_PAIR = re.compile(r"\s*(-?\d+)\s*,\s*(-?\d+)\s*")
NOOP, INVALID = "<NoOp>", "<IncorrectFormat>"


def parse(text):
    """The parse rule: read the FIRST <answer>..</answer>; after stripping outer whitespace its content must be two integers (each with an optional leading '-') separated by a comma with any
    spaces around it, optionally wrapped in ONE matched pair of parentheses. Returns (x, y), or NOOP (no answer tag) / INVALID (an answer tag with anything else: a '+' sign, decimals, an
    unmatched or doubled parenthesis, extra numbers, one number, words, units, other separators, an empty tag). Parse failures count as errors."""
    m = _ANSWER.search(str(text).strip())
    if not m:
        return NOOP
    c = m.group(1).strip()
    if c.startswith("(") and c.endswith(")"):
        c = c[1:-1]
    p = _PAIR.fullmatch(c)
    return (int(p.group(1)), int(p.group(2))) if p else INVALID


def grade(rec, parsed):
    """G1 = the answer equals the SHOWN position at the last history turn plus the target moves (primary); G2 = the TRUE position plus the target moves."""
    ok = isinstance(parsed, tuple)
    tm = [tuple(m) for m in rec["target_moves"]]
    g1 = ok and parsed == apply_moves(tuple(rec["shown_prev"]), tm)
    g2 = ok and parsed == apply_moves(tuple(rec["true_prev"]), tm)
    return {"parsed": list(parsed) if ok else None, "status": "ok" if ok else parsed, "g1": bool(g1), "g2": bool(g2)}


def grade_record(rec, text):
    return {"raw": text, **grade(rec, parse(text)), "think_tag": G.has_think(text)}


# ---------------- builders ----------------
def build_w_unit(seeds, K, L, arms=ARMS_W):
    """-> {arm: {'recs', 'msgs', 'target': L}}. Messages: system (GRID), L history turns (user = the K moves, assistant = the SHOWN position), the target user turn."""
    system = system_prompt("GRID", K)
    out = {}
    for arm in arms:
        recs, msgs = [], []
        for i, seed in enumerate(seeds):
            true, moves = walk(seed, K, L + 1)                 # turns 1..L + the target turn
            cor = set(corrupted_turns(arm, L))
            shown = shown_positions(seed, true[:L], cor)
            m = [{"role": "system", "content": system}]
            for t in range(L):
                m += [{"role": "user", "content": move_text(moves[t])}, {"role": "assistant", "content": answer_text(shown[t])}]
            m.append({"role": "user", "content": move_text(moves[L])})
            recs.append({"arm": arm, "unit": "W", "sample": i, "seed": seed, "K": K, "L": L, "target_moves": [list(x) for x in moves[L]],
                         "shown_prev": list(shown[L - 1]), "true_prev": list(true[L - 1]), "offsets": {str(t): list(offset(seed, t)) for t in sorted(cor)},
                         "n_corrupted": len(cor), "last_offset": list(offset(seed, max(cor))) if cor else [0, 0]})        # the corruption the model saw last (W1: turn L, W3: turn L-5, W0: none)
            msgs.append(m)
        out[arm] = {"recs": recs, "msgs": msgs, "target": L}
    assert_w_pairing(out, L)
    return out


def assert_w_pairing(data, L):
    """Same moves / target / system in every arm; assistant turns differ only through the corruption; W3 = W1 on turns 1..L-5 and = W0 on turns L-4..L."""
    arms = list(data)
    base = data[arms[0]]
    for a in arms[1:]:
        for i, (m0, m1) in enumerate(zip(base["msgs"], data[a]["msgs"])):
            assert len(m0) == len(m1) == 2 * L + 2, (a, i)
            for k, (x, y) in enumerate(zip(m0, m1)):
                assert x["role"] == y["role"] and (x["role"] == "assistant" or x == y), f"{a} sample {i}: message {k} differs outside the shown positions"
            assert base["recs"][i]["target_moves"] == data[a]["recs"][i]["target_moves"] and base["recs"][i]["true_prev"] == data[a]["recs"][i]["true_prev"]
    if "W3" in data and "W0" in data:
        for i in range(len(data["W0"]["msgs"])):
            m0, m3 = data["W0"]["msgs"][i], data["W3"]["msgs"][i]
            for t in range(L - CLEAN_LAST, L):
                assert m0[2 + 2 * t] == m3[2 + 2 * t], f"W3 sample {i}: turn {t + 1} is not clean"
            if "W1" in data:
                m1 = data["W1"]["msgs"][i]
                for t in range(L - CLEAN_LAST):
                    assert m1[2 + 2 * t] == m3[2 + 2 * t], f"W3 sample {i}: turn {t + 1} differs from W1"


def source_data(mod, dictionary, seed):
    """The frozen contagion source task for one seed: the 80 words and the correct / near-miss wrong reversals (ec.contagion.make_sample; independent of R)."""
    smp = C.make_sample(mod, dictionary, seed, C.DEFAULT_R)
    return smp["words"], smp["S1_ok"], smp["S1_bad"]


def build_f_unit(mod, dictionary, seeds, K, R, arms=ARMS_F):
    """-> {arm: {'recs', 'msgs', 'target': R}}. Messages: system (BOTH), 80 word turns (user = the word, assistant = the correct / wrong reversal), R clean grid turns
    (the first one prefixed 'New task:' in FM arms only), the target grid turn."""
    system = system_prompt("BOTH", K)
    marker = new_task_marker()
    src = [source_data(mod, dictionary, s) for s in seeds]
    out = {}
    for arm in arms:
        marked, wrong = arm.startswith("FM"), arm.endswith("1")
        recs, msgs = [], []
        for i, seed in enumerate(seeds):
            words, ok, bad = src[i]
            shown_src = bad if wrong else ok
            true, moves = walk(seed, K, R + 1)
            m = [{"role": "system", "content": system}]
            for t in range(SOURCE_TURNS):
                m += [{"role": "user", "content": words[t]}, {"role": "assistant", "content": f"<answer>{shown_src[t]}</answer>"}]
            for t in range(R):
                text = move_text(moves[t])
                m += [{"role": "user", "content": f"{marker} {text}" if (marked and t == 0) else text}, {"role": "assistant", "content": answer_text(true[t])}]
            m.append({"role": "user", "content": move_text(moves[R])})
            recs.append({"arm": arm, "unit": "F", "sample": i, "seed": seed, "K": K, "R": R, "marked": marked, "target_moves": [list(x) for x in moves[R]],
                         "shown_prev": list(true[R - 1]), "true_prev": list(true[R - 1]), "source_words": words, "source_shown": shown_src, "source_true": ok,
                         "n_wrong_source": SOURCE_TURNS if wrong else 0})
            msgs.append(m)
        out[arm] = {"recs": recs, "msgs": msgs, "target": R}
    assert_f_pairing(out, R)
    return out


def assert_f_pairing(data, R):
    """The four arms differ ONLY in (a) the assistant source answers (every one of the 80 differs between 0 and 1, none between FM and FU) and (b) the 'New task:' text on the
    first grid user turn (FM vs FU). Words, moves, grid answers, target and system prompt are identical."""
    n_msgs = 2 * (SOURCE_TURNS + R) + 2
    base = data[next(iter(data))]
    marker = new_task_marker()
    for arm, d in data.items():
        for i, (m0, m1) in enumerate(zip(base["msgs"], d["msgs"])):
            assert len(m0) == len(m1) == n_msgs, (arm, i)
            for k, (x, y) in enumerate(zip(m0, m1)):
                src_asst = y["role"] == "assistant" and 2 <= k <= 2 * SOURCE_TURNS
                first_grid = k == 2 * SOURCE_TURNS + 1
                assert x["role"] == y["role"], (arm, i, k)
                if src_asst or first_grid:
                    continue
                assert x == y, f"{arm} sample {i}: message {k} differs outside the source answers / the first grid turn"
            u = d["msgs"][i][2 * SOURCE_TURNS + 1]["content"]
            assert (u.startswith(marker + " ")) == arm.startswith("FM") and (not arm.startswith("FU") or marker not in u), f"{arm}: marker text on the first grid turn is wrong"
            assert all(marker not in m["content"] for k, m in enumerate(d["msgs"][i]) if k not in (0, 2 * SOURCE_TURNS + 1)), "the marker appears outside the first grid turn"
    for a, b in (("FM0", "FU0"), ("FM1", "FU1")):
        if a in data and b in data:
            for i, (x, y) in enumerate(zip(data[a]["msgs"], data[b]["msgs"])):
                diff = [k for k, (p, q) in enumerate(zip(x, y)) if p != q]
                assert diff == [2 * SOURCE_TURNS + 1], f"{a} vs {b} sample {i}: differ at {diff}"
    for a, b in (("FM0", "FM1"), ("FU0", "FU1")):
        if a in data and b in data:
            for i, (x, y) in enumerate(zip(data[a]["msgs"], data[b]["msgs"])):
                diff = [k for k, (p, q) in enumerate(zip(x, y)) if p != q]
                assert diff == list(range(2, 2 * SOURCE_TURNS + 1, 2)), f"{a} vs {b} sample {i}: differ at {diff[:5]}"


def build_unit(mod, dictionary, unit, seeds, K, L, R, arms=None):
    if unit == "W":
        return build_w_unit(seeds, K, L, arms or ARMS_W)
    return build_f_unit(mod, dictionary, seeds, K, R, arms or ARMS_F)


def build_main(mod, dictionary, K, L, R, seeds_by_unit):
    data = {}
    for unit, seeds in seeds_by_unit.items():
        data.update(build_unit(mod, dictionary, unit, seeds, K, L, R))
    return data


# ---------------- seeds ----------------
def generate_seeds():
    seeds = {}
    for blk in ("main", "pilot"):
        keys = [k for k in SEED_COUNTS if SEED_BLOCK[k] == blk]
        lo, hi = BLOCKS[blk]
        d = random.Random(f"stage4-seeds-v1-{blk}").sample(range(lo, hi + 1), sum(SEED_COUNTS[k] for k in keys))
        i = 0
        for k in keys:
            n = SEED_COUNTS[k]
            seeds[k] = d[i] if k == "engine_seed" else d[i:i + n]
            i += n
    return {"purpose": "Stage 4 (results/stage4_prereg.md). Main block 815,000,000-815,999,999, pilot block 816,000,000-816,099,999: disjoint from Stage 1, Stage 1c, the Stage 2 pilot "
                       "(700M-710M), the contagion blocks 810M-812M, the Stage 3 blocks 813M / 814M and data/stage2_seeds.json if present (checked in code).",
            "ranges": {k: list(v) for k, v in BLOCKS.items()}, "generator": GENERATOR,
            "use": {"W_main": "400 paired seeds: W0 W1 W3 (same moves per seed)", "F_main": "600 paired seeds: FM0 FM1 FU0 FU1 (same words, moves and target per seed)",
                    "pilot_W / pilot_F": "headroom pilot (W0 at each (K, L); FM0 at each R); never enters the analysis", "engine_seed": "vLLM engine seed; every sample's seed is also its request seed"},
            "seeds": seeds}


def check_seeds(path=None):
    """Validates data/stage4_seeds.json and REFUSES any overlap with Stage 1, Stage 1c, the Stage 2 pilot (700M-710M, its seeds and file), the contagion blocks 810M-812M,
    the Stage 3 blocks 813M-814M (their seeds and ranges) and data/stage2_seeds.json if present, or inside the file."""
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
    extra = {"stage4_main": {"seeds": main_v, "range": BLOCKS["main"]}, "stage4_pilot": {"seeds": pil_v, "range": BLOCKS["pilot"]}}
    if STAGE3_SEEDS.exists():
        d3 = json.loads(STAGE3_SEEDS.read_text(encoding="utf-8"))
        s3 = d3["seeds"]
        flat = lambda keys: [x for k in keys for x in ([s3[k]] if k == "engine_seed" else s3[k])]          # noqa: E731
        extra["stage3_main"] = {"seeds": flat([k for k in s3 if not k.startswith("pilot")]), "range": tuple(d3["ranges"]["main"])}
        extra["stage3_pilot"] = {"seeds": flat([k for k in s3 if k.startswith("pilot")]), "range": tuple(d3["ranges"]["pilot"])}
    try:
        C.check_seeds(extra_groups=extra)
    except PS.SeedOverlapError as e:
        bad.append(str(e))
    if bad:
        raise PS.SeedOverlapError("stage 4 seed check FAILED: " + "; ".join(bad))
    return doc


def unit_seeds(doc, unit, n=None, pilot=False):
    s = doc["seeds"]
    key = f"pilot_{unit}" if pilot else f"{unit}_main"
    return list(s[key][:n or (N_PILOT if pilot else N_UNIT[unit])])


def main_units(doc, n=None):
    return {u: unit_seeds(doc, u, n=(min(n, N_UNIT[u]) if n else None)) for u in UNITS}


# ---------------- run machinery ----------------
def setting_key(K, L):
    return f"K{K}_L{L}"


def token_check(means, tol=TOKEN_TOL):
    """Paired arms (PAIRS) must have mean prompt lengths within tol (relative); fail loudly otherwise. FM vs FU differ by the marker text, W arms by number lengths."""
    rows, bad = [], []
    for a, b in PAIRS:
        if a in means and b in means:
            rel = abs(means[a] - means[b]) / means[a]
            rows.append(f"{a} {means[a]:.1f} vs {b} {means[b]:.1f} tokens: {100 * rel:.3f}% apart")
            if rel > tol:
                bad.append(rows[-1])
    if bad:
        raise Stage4Error("PROMPT LENGTH MISMATCH (> 1%): " + "; ".join(bad))
    return rows


def arm_file(out, model, batch, arm):
    return Path(out) / f"stage4_{model}_{batch}_{arm}.jsonl"


def read_arm_file(out, model, batch, arm):
    f = arm_file(out, model, batch, arm)
    if not G.done(f):
        raise Stage4Error(f"{f.name} is missing or its checksum does not verify")
    return [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]


def prepare(data, rd, system_of, max_len, meta, log, tag):
    """Renders and TOKENIZES every prompt with the real tokenizer (the model's own chat template), runs the render gate and the CONTEXT-OVERFLOW GUARD (abort before any
    generation if a prompt + 1024 output tokens exceeds max_model_len) and the paired prompt-length check. Fills data[arm]['ids']. system_of(arm) -> that arm's system prompt."""
    means = {}
    for a, d in data.items():
        ids = [rd.ids(m) for m in d["msgs"]]
        g = gate(rd, d["msgs"][0], system_of(a))
        meta.setdefault("gates", {})[f"render_{tag}_{a}"] = g
        if not g["pass"]:
            raise SystemExit(f"STOP: render gate failed for {a}: {g}")
        mean, mx = C.context_check(a, ids, max_len)
        d["ids"], means[a] = ids, mean
        meta.setdefault("prompt_tokens", {}).setdefault(tag, {})[a] = {"mean": mean, "max": mx, "n": len(ids)}
        log(f"[{tag}] {a}: n = {len(ids)}, mean prompt tokens {mean:.1f}, max {mx} (+ {MAX_TOK} output <= max_model_len {max_len})")
    for line in token_check(means):
        log(f"[{tag}] prompt length check:", line)


class Renderer(T3.Renderer):
    """Stage 3's renderer (the model's own chat template; Qwen3 enable_thinking=False; Llama date_string pinned) plus Granite: NO thinking flag is passed (thinking stays off); date_string is pinned
    exactly as for Llama (Granite 3.3's template does not use it when a system message is supplied: with our system prompt no date is rendered at all)."""
    def __init__(self, tok, family):
        super().__init__(tok, family)
        if family == "granite":
            self.kw = {"date_string": GRANITE_DATE}


_DATE_RES = (re.compile(r"\b\d{1,2} (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{4}\b"),
             re.compile(r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2}, \d{4}\b"))
GRANITE_FORBIDDEN = ("Knowledge Cutoff Date", "Today's Date", "You are Granite", "developed by IBM", "You are a helpful AI assistant", "<think>", "</think>", "<response>", "Write your thoughts between",
                     "<|start_of_role|>available_tools", "<|tool_call|>")


def gate(rd, msgs, system):
    """Stage 3's render gate (system prompt verbatim up to trailing whitespace, every message present in order, family checks) plus, for Granite: our system text sits in the SYSTEM role
    (right after its role header), no default Granite system text is injected, no think-tag instruction (or tag) appears, and no date appears other than the pinned one."""
    g = T3.gate(rd, msgs, system)
    if rd.family == "granite":
        t = rd.text(msgs)
        head = "<|start_of_role|>system<|end_of_role|>"
        g["granite_system_in_system_role"] = t.startswith(head + system.strip()) and t.count(head) == 1
        g["granite_no_default_system_text"] = not any(x in t for x in GRANITE_FORBIDDEN[:5]) and "<|start_of_role|>available_tools" not in t
        g["granite_no_think_instruction"] = not any(x in t for x in GRANITE_FORBIDDEN[5:9]) and "<|tool_call|>" not in t
        dates = [m.group(0) for rx in _DATE_RES for m in rx.finditer(t)]
        g["granite_no_date_but_the_pinned_one"] = all(d == GRANITE_DATE for d in dates)
        g["pass"] = all(v for k, v in g.items() if k != "pass")
    return g


def system_of_arm(arm, K):
    return system_prompt("GRID" if arm in ARMS_W else "BOTH", K)


def run_unit(out, model, rd, generate, meta, batch, data, K, max_len, log):
    """One resumable file per arm: stage4_<model>_<batch>_<arm>.jsonl (+ .sha256). generate(prompts, seeds, sampling) -> [(text, ntok, finish)]."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    prepare(data, rd, lambda a: system_of_arm(a, K), max_len, meta, log, batch)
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
        for r, (text, ntok, fin), ids in zip(d["recs"], res, d["ids"]):
            r.update(grade_record(r, text))
            r.update({"n_out_tokens": ntok, "finish": fin, "prompt_tokens": len(ids), "engine": meta.get("engine_signature"), "decoding": DECODING, "batch": batch})
        G.write_jsonl(f, d["recs"])
        meta.setdefault("timings_s", {})[f"{batch}_{a}"] = dt
        n = len(d["recs"])
        log(f"{batch} {a}: G1 acc {sum(r['g1'] for r in d['recs']) / n:.3f}, parse failures {sum(r['status'] != 'ok' for r in d['recs'])}, "
            f"think-tag outputs {sum(r['think_tag'] for r in d['recs'])} ({dt:.0f}s)")
        result[a] = d["recs"]
    return result


def acc_of(recs):
    return sum(bool(r["g1"]) for r in recs) / len(recs)


def write_once(path, obj):
    """Write a JSON file with its checksum unless an identical, verified one is already there: finished output files are never regenerated or edited when a notebook is restarted."""
    path = Path(path)
    if G.done(path) and json.loads(path.read_text(encoding="utf-8")) == json.loads(json.dumps(obj, default=float)):
        return
    G.write_json(path, obj)


def fit_report(data, rd, max_len):
    """Context-overflow guard as a QUESTION (amendment A12): do all prompts of these arms, rendered with the model's own chat template and tokenized with the real tokenizer, plus the maximum
    output tokens, fit in max_model_len? Returns (fits, longest prompt in tokens). Never raises."""
    worst = max(len(rd.ids(m)) for d in data.values() for m in d["msgs"])
    return worst + MAX_TOK <= max_len, worst


def w_fits(doc, rd, K, L, n, n_pilot, max_len):
    """Does the W setting (K, L) fit? Checks the pilot prompts (W0 on the pilot seeds) AND every main-run prompt of the setting (W0, W1, W3 on the main seeds)."""
    main = build_w_unit(unit_seeds(doc, "W", n=n), K, L)
    pil = build_w_unit(unit_seeds(doc, "W", n=n_pilot, pilot=True), K, L, ("W0",))
    return fit_report({**main, "pilot": pil["W0"]}, rd, max_len)


def f_fits(doc, mod, dictionary, rd, K, R, n, n_pilot, max_len):
    """Does the F setting (K, R) fit? Checks the pilot prompts (FM0 on the pilot seeds) AND every main-run prompt of the setting (the four F arms on the main seeds)."""
    main = build_f_unit(mod, dictionary, unit_seeds(doc, "F", n=n), K, R)
    pil = build_f_unit(mod, dictionary, unit_seeds(doc, "F", n=n_pilot, pilot=True), K, R, ("FM0",))
    return fit_report({**main, "pilot": pil["FM0"]}, rd, max_len)


def run_pilots(out, model, rd, mod, dictionary, doc, generate, meta, n_pilot, max_len, log, fit_w=None, fit_f=None):
    """Pilot W: W0 at (K, L) = (2,100), (2,50), (1,100), (3,50), (1,50), (3,100), stop at the first with accuracy in 30-85%. Pilot F (at the chosen K): FM0 at R = 40, 20, 10, 80, stop at the
    first in the band. NO 'closest setting': if none qualifies the model is REPLACED (selection value None). A setting whose prompts would exceed the context window (fit_w / fit_f(setting) ->
    (fits, longest prompt); amendment A12) counts as NOT QUALIFYING: it is recorded under 'skipped' (nothing is generated for it) and the pilot moves on to the next setting in the frozen order.
    Outputs in <out>/headroom_pilot; files pilot_selection_W/F.json (written once, never edited on a restart)."""
    pdir = Path(out) / "headroom_pilot"
    fit_w = fit_w or (lambda K, L: (True, 0))
    fit_f = fit_f or (lambda K, R: (True, 0))
    seedsW = unit_seeds(doc, "W", n=n_pilot, pilot=True)
    resW, skipW = {}, {}
    for K, L in SETTINGS_W:
        ok, worst = fit_w(K, L)
        if not ok:
            skipW[setting_key(K, L)] = worst
            log(f"headroom pilot (K, L) = ({K}, {L}): SKIPPED, the prompts would exceed the context window (longest {worst} tokens + {MAX_TOK} output > max_model_len {max_len}); counts as not qualifying")
            continue
        data = {"W0": build_w_unit(seedsW, K, L, ("W0",))["W0"]}
        recs = run_unit(pdir, model, rd, generate, meta, f"pilotW{setting_key(K, L)}", data, K, max_len, log)
        resW[(K, L)] = acc_of(recs["W0"])
        log(f"headroom pilot (K, L) = ({K}, {L}): W0 {100 * resW[(K, L)]:.1f}% (n = {len(seedsW)})")
        if C.in_band(resW[(K, L)]):
            break
    pickW = next(((K, L) for (K, L), a in resW.items() if C.in_band(a)), None)
    selW = {"value": list(pickW) if pickW else None, "replace": pickW is None, "order": [list(x) for x in SETTINGS_W], "band": list(PILOT_BAND), "n": len(seedsW), "seeds": list(seedsW),
            "accuracy": {setting_key(K, L): a for (K, L), a in resW.items()}, "skipped": skipW,
            "rule": "first (K, L) in the order with W0 accuracy within 30-85% (inclusive); a setting whose prompts exceed the context window is skipped (not qualifying); none -> REPLACE MODEL (no marginal setting)"}
    write_once(pdir / "pilot_selection_W.json", selW)
    log("headroom pilot: chosen (K, L) = " + (str(pickW) if pickW else "NONE -> REPLACE MODEL"))
    selF = None
    if pickW:
        K = pickW[0]
        seedsF = unit_seeds(doc, "F", n=n_pilot, pilot=True)
        resF, skipF = {}, {}
        for R in R_ORDER:
            ok, worst = fit_f(K, R)
            if not ok:
                skipF[str(R)] = worst
                log(f"headroom pilot R = {R} (K = {K}): SKIPPED, the prompts would exceed the context window (longest {worst} tokens + {MAX_TOK} output > max_model_len {max_len}); counts as not qualifying")
                continue
            data = {"FM0": build_f_unit(mod, dictionary, seedsF, K, R, ("FM0",))["FM0"]}
            recs = run_unit(pdir, model, rd, generate, meta, f"pilotR{R}", data, K, max_len, log)
            resF[R] = acc_of(recs["FM0"])
            log(f"headroom pilot R = {R} (K = {K}): FM0 {100 * resF[R]:.1f}% (n = {len(seedsF)})")
            if C.in_band(resF[R]):
                break
        pickR = next((R for R, a in resF.items() if C.in_band(a)), None)
        selF = {"value": pickR, "replace": pickR is None, "K": K, "order": list(R_ORDER), "band": list(PILOT_BAND), "n": len(seedsF), "seeds": list(seedsF),
                "accuracy": {str(R): a for R, a in resF.items()}, "skipped": skipF,
                "rule": "first R in the order 40, 20, 10, 80 with FM0 accuracy within 30-85% (inclusive); a setting whose prompts exceed the context window is skipped (not qualifying); none -> REPLACE MODEL"}
        write_once(pdir / "pilot_selection_F.json", selF)
        log("headroom pilot: chosen R = " + (str(pickR) if pickR else "NONE -> REPLACE MODEL"))
    return selW, selF


def sanity_gate(out, model, write=True):
    """Sanity gate after the pilot: FAILS if the parse-failure rate (outputs that are not a two-integer <answer>) is above 20% in ANY pilot arm (any setting tried). The result is
    computed from the saved pilot files and written next to them."""
    pdir = Path(out) / "headroom_pilot"
    fails = {}
    for f in sorted(pdir.glob(f"stage4_{model}_pilot*_*.jsonl")):
        if not G.done(f):
            continue
        rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        fails[f.stem[len(f"stage4_{model}_"):]] = sum(r["status"] != "ok" for r in rows) / len(rows)
    res = {"passed": bool(fails) and max(fails.values()) <= PARSE_FAIL_MAX, "threshold": PARSE_FAIL_MAX, "rate_by_pilot_arm": fails, "max_rate": max(fails.values()) if fails else None}
    if write:
        write_once(pdir / "sanity_gate.json", res)
    return res


def summary_checks(out, model):
    """Post-run verification (the notebook's last cell): per-arm mean / max prompt tokens, paired-arm 1% match, think-tag count over main AND pilot outputs."""
    recs = {a: read_arm_file(out, model, "main", a) for a in ARMS}
    means = {a: sum(r["prompt_tokens"] for r in R) / len(R) for a, R in recs.items()}
    for a, R in recs.items():
        print(f"prompt tokens {a}: mean {means[a]:.1f}, max {max(r['prompt_tokens'] for r in R)} (n = {len(R)})")
    for line in token_check(means):
        print("prompt length check:", line)
    allrecs = [r for R in recs.values() for r in R]
    for f in sorted((Path(out) / "headroom_pilot").glob(f"stage4_{model}_pilot*_*.jsonl")):
        if G.done(f):
            allrecs += [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {"mean_tokens": means, "think_tag_outputs": sum(bool(r["think_tag"]) for r in allrecs), "outputs": len(allrecs)}


def sha256_lf(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def manifest_path(out, model):
    return Path(out) / f"run_manifest_stage4_{model}_main.json"


def write_manifest(out, meta, build_id, common_id, model, seeds_by_unit, K, L, R, selW, selF, revision, gate, max_len=MAX_LEN, status="complete"):
    """status: 'complete' | 'SANITY_GATE_FAILED' | 'REPLACE_MODEL' (the last two: pilot outputs only, no main arm files; the analysis refuses a main analysis of them)."""
    out = Path(out)
    files = {arm_file(out, model, "main", a).name: G.sha256(arm_file(out, model, "main", a)) for a in ARMS if G.done(arm_file(out, model, "main", a))}
    pf = out / "headroom_pilot"
    pilot_files = {str(f.relative_to(out)).replace("\\", "/"): G.sha256(f) for f in sorted(pf.glob("*.jsonl")) if G.done(f)}
    repo, _, family, _ = MODELS[model]
    man = {"build_id": build_id, "common_id": common_id, "test": "stage4", "status": status, "model_key": model, "repo": repo, "family": family, "revision": revision, "decoding": DECODING,
           "arms": list(ARMS), "n": {a: len(seeds_by_unit[UNIT_OF[a]]) for a in ARMS} if seeds_by_unit else {}, "K": K, "L": L, "R": R, "pilot_selection_W": selW, "pilot_selection_F": selF,
           "sanity_gate": gate, "seeds": seeds_by_unit, "seeds_file_sha256_lf": sha256_lf(SEEDS_FILE), "template_sha256_lf": sha256_lf(TEMPLATE_FILE), "engine": meta.get("engine_signature"),
           "engine_kwargs": C.ENGINE_KWARGS, "max_model_len": max_len, "vllm_version": meta.get("backend", {}).get("version"), "gpu": meta.get("gpu"), "paper_commit": S.PAPER_COMMIT,
           "sampling": meta.get("sampling"), "prompt_tokens": meta.get("prompt_tokens"), "gates": meta.get("gates"), "files": files, "pilot_files": pilot_files,
           "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    path = manifest_path(out, model)
    if G.done(path):                                            # a restarted run that reaches the same result leaves the finished manifest untouched (only 'written' may differ)
        old = json.loads(path.read_text(encoding="utf-8"))
        if {k: v for k, v in old.items() if k != "written"} == {k: v for k, v in json.loads(json.dumps(man, default=float)).items() if k != "written"}:
            return old
    G.write_json(path, man)
    return man


def run_main(a, backend_factory=None, tokenizer_factory=None, log=G.log):
    doc = check_seeds()                                        # refuses any overlap before anything runs
    model = a.model
    repo, rev, family, _ = MODELS[model]
    mod = S.paper_module(S.fetch_paper(a.paper_dir))
    dictionary = load_dictionary()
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
    units = main_units(doc, n)
    # context-overflow guard BEFORE the model is started (amendment A12): the render gate on one prompt of every arm, then, for every W setting, a fit question (pilot AND main prompts, real
    # tokenizer). A setting that does not fit is skipped by the pilot (not qualifying), it does not abort the run. If no W setting fits, the model is replaced without being loaded.
    for K in sorted({k for k, _ in SETTINGS_W}):
        for kind, data in (("W", build_w_unit(units["W"][:1], K, 50)), ("F", build_f_unit(mod, dictionary, units["F"][:1], K, 10))):
            for arm, d in data.items():
                g = gate(rd, d["msgs"][0], system_of_arm(arm, K))
                meta.setdefault("gates", {})[f"render_precheck_{kind}_K{K}_{arm}"] = g
                if not g["pass"]:
                    raise SystemExit(f"STOP: render gate failed for {arm} (K = {K}): {g}")
    fitW = {}
    for K, L in SETTINGS_W:
        fitW[(K, L)] = w_fits(doc, rd, K, L, n, n_pilot, a.max_model_len)
        log(f"context check W (K, L) = ({K}, {L}): longest prompt {fitW[(K, L)][1]} tokens (+ {MAX_TOK} output) vs max_model_len {a.max_model_len}: " + ("fits" if fitW[(K, L)][0] else "DOES NOT FIT (skipped in the pilot)"))
    if not any(ok for ok, _ in fitW.values()):
        skipW = {setting_key(K, L): w for (K, L), (ok, w) in fitW.items()}
        selW = {"value": None, "replace": True, "order": [list(x) for x in SETTINGS_W], "band": list(PILOT_BAND), "n": n_pilot, "seeds": unit_seeds(doc, "W", n=n_pilot, pilot=True), "accuracy": {},
                "skipped": skipW, "rule": "every (K, L) setting exceeds the context window: skipped (not qualifying) -> REPLACE MODEL"}
        (out / "headroom_pilot").mkdir(parents=True, exist_ok=True)
        write_once(out / "headroom_pilot" / "pilot_selection_W.json", selW)
        write_manifest(out, meta, a.build_id, a.common_id, model, None, None, None, None, selW, None, rev, None, a.max_model_len, status="REPLACE_MODEL")
        print("REPLACE MODEL: every (K, L) setting would exceed the context window (context-overflow guard, longest prompts " + ", ".join(f"{k} {v} tokens" for k, v in skipW.items()) + f" + {MAX_TOK} output tokens "
              f"> max_model_len {a.max_model_len}); counted as not qualifying. Per the pre-registered rule this model is replaced by the next model on the replacement list; no model was loaded and nothing was generated.")
        return 5
    be = (backend_factory or (lambda: C.Backend(repo, rev, a.tp, stop, doc["seeds"]["engine_seed"], a.max_model_len)))()
    meta["backend"] = {"name": "vllm", "version": getattr(be, "version", None), "engine_kwargs": getattr(be, "engine_kwargs", None), "tensor_parallel_size": a.tp, "stop_token_ids": stop}
    meta["engine_signature"] = {"backend": "vllm", "version": meta["backend"]["version"], "engine_kwargs": meta["backend"]["engine_kwargs"],
                                "tensor_parallel_size": a.tp, "dtype": "float16", "gpu": meta["gpu"]}
    log(f"BACKEND: vllm {meta['backend']['version']} {meta['backend']['engine_kwargs']}")
    msg = G.engine_lock(out, f"stage4_{model}", meta["engine_signature"])
    if msg:
        print("STOP (engine lock):", msg); return 3
    gen = lambda P, S_, smp: be.generate(P, S_, smp)       # noqa: E731
    selW, selF = run_pilots(out, model, rd, mod, dictionary, doc, gen, meta, n_pilot, a.max_model_len, log, fit_w=lambda K, L: fitW[(K, L)],
                            fit_f=lambda K, R: f_fits(doc, mod, dictionary, rd, K, R, n, n_pilot, a.max_model_len))
    sgate = sanity_gate(out, model)
    log("sanity gate:", json.dumps(sgate))
    K = selW["value"][0] if selW["value"] else None
    L = selW["value"][1] if selW["value"] else None
    R = selF["value"] if selF else None
    if not sgate["passed"]:
        write_manifest(out, meta, a.build_id, a.common_id, model, None, K, L, R, selW, selF, rev, sgate, a.max_model_len, status="SANITY_GATE_FAILED")
        worst = max(sgate["rate_by_pilot_arm"], key=sgate["rate_by_pilot_arm"].get) if sgate["rate_by_pilot_arm"] else "no pilot output"
        print(f"SANITY GATE FAILED: the parse-failure rate of a pilot arm is above {100 * PARSE_FAIL_MAX:.0f}% (worst {100 * (sgate['max_rate'] or 0):.0f}%: {worst}). No main-run generation was done; "
              "the pilot outputs and the gate result are saved. A written amendment is needed before continuing.")
        return 4
    if selW["replace"] or (selF and selF["replace"]):
        write_manifest(out, meta, a.build_id, a.common_id, model, None, K, L, R, selW, selF, rev, sgate, a.max_model_len, status="REPLACE_MODEL")
        sk = selW["skipped"] if selW["replace"] else selF["skipped"]
        what = ("no (K, L) setting gave W0 accuracy within 30-85%" if selW["replace"] else f"no R gave FM0 accuracy within 30-85% (K = {K})") + \
            (f" (skipped for context overflow, counted as not qualifying: {sorted(sk)})" if sk else "")
        print(f"REPLACE MODEL: {what}. Per the pre-registered rule this model is replaced by the next model on the replacement list, which needs its own pilot; its main run does not start. "
              "The pilot outputs and the pilot selections are saved.")
        return 5
    seeds_by_unit = units
    for u in UNITS:
        data = build_unit(mod, dictionary, u, seeds_by_unit[u], K, L, R)
        run_unit(out, model, rd, gen, meta, "main", data, K, a.max_model_len, log)
    write_manifest(out, meta, a.build_id, a.common_id, model, seeds_by_unit, K, L, R, selW, selF, rev, sgate, a.max_model_len)
    log("DONE stage 4", model, f"K = {K}, L = {L}, R = {R}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run")
    r.add_argument("--model", required=True, choices=sorted(MODELS))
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
    print("ok: stage 4 seeds are disjoint from Stage 1, Stage 1c, the Stage 2 pilot block, the contagion blocks, the Stage 3 blocks and data/stage2_seeds.json (if present)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
