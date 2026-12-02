"""Controlled histories for the injection experiment (README D3-D6). Pure Python; no model.
A history is 50 turns (user = key, assistant = "<answer>state</answer>") followed by a probe turn (user = key 51).
An injected error is ONE wrong update: at turn j the written state is (previous written state + value + delta), delta != 0,
and every later turn is a correct update from the written (now wrong) state. So k injected errors = exactly k wrong
updates, and the model's own previous state at the probe is the last written state."""
import random

from ec.task import answer

N_TURNS = 50
SEED = 20261128            # injection key sets, positions, deltas
PHASE0_SEED = 20261129     # free-run key sets (disjoint draw)
KS = (1, 2, 4, 8)
RANDOM_RANGE = (-999, 999)  # condition e: written state drawn uniformly here (!= correct state)
NOISE_RANGE = (-10, 10)     # paper-style noise (add_noise_to_ground_truth), 0 excluded; no longer used by any condition (A3)

# Neutral padding (README D5): no digits, no number words, no dictionary keys, no task words. Checked in tests.
PAD_SENTENCES = [
    "The garden path was quiet in the early evening light.",
    "A small boat drifted slowly along the calm river.",
    "Several birds gathered on the old wooden fence.",
    "The library smelled of paper and polished wood.",
    "Rain tapped gently against the kitchen window.",
    "A soft wind moved through the tall grass on the hill.",
    "The baker opened the shop before the street was busy.",
    "Clouds drifted slowly over the distant mountains.",
    "The cat slept on a warm patch of sunlight.",
    "Warm rolls cooled on a rack near the open door.",
    "The museum hall was filled with quiet visitors.",
    "A narrow lane led down to the harbour wall.",
    "Leaves rustled as the children walked through the park.",
    "The lighthouse stood on a rocky point over the sea.",
    "Steam rose from a cup of tea on the table.",
    "The market stalls were covered with bright fabric.",
    "A gentle hum came from the bees in the orchard.",
    "The train moved steadily through green fields.",
    "Snow covered the roofs of the sleeping village.",
    "The painter mixed blue and white on a wooden palette.",
    "Waves rolled softly onto the sandy shore.",
    "The hallway was silent in the sleeping house.",
    "A farmer walked his dog along the muddy track.",
    "The scent of pine filled the cool forest air.",
    "Lanterns glowed along the edge of the garden pond.",
    "The old bridge crossed a shallow, quiet stream.",
    "A traveller rested on a bench beside the road.",
    "The kettle whistled while the soup simmered.",
    "Ivy climbed slowly up the stone wall of the cottage.",
    "The meadow was dotted with yellow and purple flowers.",
    "A fox crossed the meadow just before dusk.",
    "The workshop was full of sawdust and tools.",
    "Gulls circled over the fishing boats in the bay.",
    "The candle flickered as the door swung open.",
    "Morning fog lifted from the valley floor.",
    "The gardener trimmed the hedges along the lane.",
    "A quiet street curved past the bakery and the school.",
    "The orchestra tuned their instruments before the concert.",
    "Pebbles glistened at the bottom of the brook.",
    "The owl called softly from the dark woods.",
]


def turn_values(keys, dictionary):
    return [dictionary[k] for k in keys]


def positions(sample_id, seed=SEED):
    """Nested random turn positions (0-based, 0..49): the first k of a fixed permutation are the k error positions."""
    return random.Random(f"{seed}-pos-{sample_id}").sample(range(N_TURNS), N_TURNS)


def recency_positions(sample_id, where, k=4, seed=SEED):
    lo, hi = {"last5": (N_TURNS - 5, N_TURNS), "first10": (0, 10)}[where]
    return sorted(random.Random(f"{seed}-rec-{where}-{sample_id}").sample(range(lo, hi), k))


def draw_deltas(kind, sample_id, n, pool=None, model_tag="", seed=SEED, states=None):
    """n nonzero deltas for one sample. kind: 'pool' (self/foreign: uniform from a model's natural error deltas),
    'noise' (uniform nonzero in NOISE_RANGE). 'random' is handled in build() because it depends on the state."""
    rng = random.Random(f"{seed}-delta-{kind}-{model_tag}-{sample_id}")
    if kind == "pool":
        assert pool, "empty delta pool"
        return [rng.choice(pool) for _ in range(n)]
    if kind == "noise":
        return [rng.choice([d for d in range(NOISE_RANGE[0], NOISE_RANGE[1] + 1) if d != 0]) for _ in range(n)]
    raise ValueError(kind)


def build(keys, dictionary, err_pos=(), deltas=(), random_states_seed=None, pad=None, reasoning=False):
    """keys: N_TURNS + 1 keys (last = probe). err_pos: 0-based turns with an injected wrong update; deltas: their deltas
    (same order) or None when random_states_seed is given (condition e: written state uniform in RANDOM_RANGE, != correct).
    pad: {turn: text} appended to that turn's user message after a blank line. reasoning: write a templated reasoning trace
    in each assistant turn (thinking model, 'kept' variant).
    Returns dict: turns [(user, assistant)], probe_key, probe_value, own_prev, true_prev, deltas (as applied)."""
    vals = turn_values(keys, dictionary)
    err = dict(zip(err_pos, deltas)) if random_states_seed is None else {p: None for p in err_pos}
    rng = random.Random(random_states_seed) if random_states_seed is not None else None
    own, true, applied, turns = 0, 0, [], []
    for t in range(N_TURNS):
        k, v = keys[t], vals[t]
        correct = own + v
        if t in err:
            d = err[t]
            if d is None:                                  # random wrong number
                w = correct
                while w == correct:
                    w = rng.randint(*RANDOM_RANGE)
                d = w - correct
            assert d != 0
            written = correct + d
            applied.append(d)
        else:
            written = correct
        user = k if not (pad and t in pad) else f"{k}\n\n{pad[t]}"
        if reasoning:
            asst = (f"<think>\nThe value of '{k}' is {v}. The current total is {own}, so {own} + ({v}) = {written}.\n</think>\n\n"
                    + answer(written))
        else:
            asst = answer(written)
        turns.append((user, asst))
        own, true = written, true + v
    assert own - true == sum(applied)
    return {"turns": turns, "probe_key": keys[N_TURNS], "probe_value": vals[N_TURNS], "own_prev": own, "true_prev": true,
            "deltas": applied}


def messages(system, hist, strip_reasoning=True):
    """Chat messages for a history + probe (README D2: system = paper START_TEMPLATE)."""
    m = [{"role": "system", "content": system}]
    for u, a in hist["turns"]:
        m += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    m.append({"role": "user", "content": hist["probe_key"]})
    return m


def padding_text(sample_id, turn, n_tokens, count_tokens, seed=SEED):
    """Neutral sentences (random order, seeded) until the text has at least n_tokens tokens under count_tokens."""
    rng = random.Random(f"{seed}-pad-{sample_id}-{turn}")
    out = []
    while not out or count_tokens(" ".join(out)) < n_tokens:
        out.append(rng.choice(PAD_SENTENCES))
    return " ".join(out)


# ---- condition catalogue (README D3) ----
def conditions(thinking=False):
    """name -> spec. kind: clean | pad | self | foreign | random | noise; k; where (positions); greedy."""
    if thinking:
        c = {"a_clean": dict(kind="clean", k=0), "b_pad8": dict(kind="pad", k=0, pad_turns=8)}
        for k in KS:
            c[f"c_pooled_k{k}"] = dict(kind="pooled", k=k)      # README A3: persistent, natural deltas pooled over main models
        return c
    c = {"a_clean": dict(kind="clean", k=0)}
    for m in (8, 25, 50):
        c[f"b_pad{m}"] = dict(kind="pad", k=0, pad_turns=m)
    for kind, letter in (("self", "c"), ("foreign", "d"), ("random", "e")):
        for k in KS:
            c[f"{letter}_{kind}_k{k}"] = dict(kind=kind, k=k)
    c["f_self_k4_last5"] = dict(kind="self", k=4, where="last5")
    c["f_self_k4_first10"] = dict(kind="self", k=4, where="first10")
    c["g_greedy_a_clean"] = dict(kind="clean", k=0, greedy=True)
    c["g_greedy_c_self_k4"] = dict(kind="self", k=4, greedy=True)
    return c


def condition_history(name, spec, sample_id, keys, dictionary, pools=None, model_tag="", pad_tokens_per_turn=None,
                      count_tokens=None, reasoning=False):
    """Build the history for one (condition, sample). pools: {'self': [...], 'foreign': [...]}.
    pad_tokens_per_turn: per padded position token target (condition b), computed by the caller from the clean history."""
    kind, k = spec["kind"], spec["k"]
    if spec.get("where"):
        pos = recency_positions(sample_id, spec["where"], k)
    else:
        pos = positions(sample_id)[:k]
    if kind == "clean":
        return build(keys, dictionary, reasoning=reasoning), []
    if kind == "pad":
        ppos = sorted(positions(sample_id)[:8])                  # the same 8 positions as the k=8 conditions
        pad = {t: padding_text(sample_id, t, pad_tokens_per_turn, count_tokens) for t in ppos}
        return build(keys, dictionary, pad=pad, reasoning=reasoning), ppos
    if kind in ("self", "foreign", "pooled"):
        # deltas are drawn for the 8 nested positions so that smaller k use a prefix of the same draw
        tag = f"{model_tag}-{kind}" + (f"-{spec['where']}" if spec.get("where") else "")
        d = draw_deltas("pool", sample_id, 8, pools[kind], tag)[:k]
        return build(keys, dictionary, pos, d, reasoning=reasoning), pos
    if kind == "noise":
        d = draw_deltas("noise", sample_id, 8, model_tag=model_tag)[:k]
        return build(keys, dictionary, pos, d, reasoning=reasoning), pos
    if kind == "random":
        return build(keys, dictionary, pos, None, random_states_seed=f"{SEED}-rand-{sample_id}-k{k}", reasoning=reasoning), pos
    raise ValueError(kind)
