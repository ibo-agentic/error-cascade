"""Stage 2 PILOT seeds (results/stage2_prereg_DRAFT_v0.md, section 0): a seed range that does not overlap Stage 1, Stage 1c or
any future confirmatory seeds, written to data/stage2_pilot_seeds.json, plus the check that REFUSES any overlap.
    python -m ec.pilot_seeds --write          (re-creates data/stage2_pilot_seeds.json; deterministic)
    python -m ec.pilot_seeds --check          (exit code 2 on overlap)
The same check is meant for the confirmatory analysis code: check_pilot_seeds(confirm_path=...) (data/stage2_seeds.json).
Pure Python, no model."""
import argparse, json, random, sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
PILOT_FILE = DATA / "stage2_pilot_seeds.json"
CONFIRM_FILE = DATA / "stage2_seeds.json"             # the future confirmatory seed lists (prereg section 0)

PILOT_RANGE = (700_000_000, 709_999_999)              # every pilot seed lies in here (and below 2**31 - 1: vLLM / torch seeds)
CONFIRM_RESERVED = (800_000_000, 2_000_000_000)       # confirmatory seeds are to be drawn from here; the pilot never touches it
N_A, N_B = 100, 100
GENERATOR = "random.Random('stage2-pilot-seeds-v1').sample(range(lo, hi + 1), 202), split in order: A | B | dictionary | engine"


class SeedOverlapError(RuntimeError):
    pass


# ---------------- seeds used by earlier stages (computed from the code that used them) ----------------
def stage1_seeds():
    """Every integer seed Stage 1 used: key / position / delta seed, free-run seed, the bootstrap seed and every per-request
    sampling seed ec.gpu.req_seed can have produced (samples x the 'extra' offsets used by the free run, headroom, parity)."""
    from ec import gpu as G, histories as H
    s = {H.SEED, H.PHASE0_SEED, 20261128}                     # 20261128: analyze.py bootstrap + vLLM engine seed in ec.gpu
    extras = {0, 77, 500} | {1000 + t for t in range(H.N_TURNS + 1)}
    for sample in range(max(G.N_INJECT, G.FREERUN_MAX) + 100):
        for e in extras:
            s.add(G.req_seed(sample, e))
    return s


def stage1c_seeds():
    """Every integer seed Stage 1c used: key seed, bootstrap seed, per-request sampling seeds. (Its noise seeds are strings.)"""
    from ec import sinha as S
    return {S.KEY_SEED, S.BOOT_SEED} | {S.req_seed(i) for i in range(S.N + 100)}


# ---------------- reading seed files ----------------
def flatten_ints(obj):
    """All integers (not bools) in a nested JSON value."""
    if isinstance(obj, bool):
        return []
    if isinstance(obj, int):
        return [obj]
    if isinstance(obj, dict):
        return [x for v in obj.values() for x in flatten_ints(v)]
    if isinstance(obj, (list, tuple)):
        return [x for v in obj for x in flatten_ints(v)]
    return []


def seed_values(doc):
    """The seeds of a seed file: everything under 'seeds' if present, else every integer in the document."""
    return flatten_ints(doc["seeds"] if isinstance(doc, dict) and "seeds" in doc else doc)


# ---------------- the overlap check ----------------
def _in(x, rng):
    return rng is not None and rng[0] <= x <= rng[1]


def find_overlaps(groups):
    """groups = {name: {"seeds": iterable of ints, "range": (lo, hi) or None}}. Returns a list of human-readable overlaps between
    any two groups: a shared seed, a seed of one inside the range of the other, or two intersecting ranges."""
    names, problems = list(groups), []
    S = {n: set(groups[n].get("seeds", ())) for n in names}
    R = {n: (tuple(groups[n]["range"]) if groups[n].get("range") else None) for n in names}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = sorted(S[a] & S[b])
            if shared:
                problems.append(f"{a} and {b} share {len(shared)} seed(s), e.g. {shared[:3]}")
            ina = sorted(x for x in S[a] if _in(x, R[b]))
            if ina:
                problems.append(f"{len(ina)} {a} seed(s) lie inside the range of {b} {R[b]}, e.g. {ina[:3]}")
            inb = sorted(x for x in S[b] if _in(x, R[a]))
            if inb:
                problems.append(f"{len(inb)} {b} seed(s) lie inside the range of {a} {R[a]}, e.g. {inb[:3]}")
            if R[a] and R[b] and R[a][0] <= R[b][1] and R[b][0] <= R[a][1]:
                problems.append(f"the ranges of {a} {R[a]} and {b} {R[b]} intersect")
    return problems


def check_pilot_seeds(path=None, confirm_path=None, extra_groups=None):
    """Loads the pilot seed file, validates it (integers, all inside its declared range, all distinct, the declared range is the
    one reserved for the pilot) and REFUSES (SeedOverlapError) if the pilot seeds or range overlap Stage 1, Stage 1c, the reserved
    confirmatory range, the confirmatory seed file (if it exists) or any `extra_groups`. Returns the loaded document."""
    path = Path(path or PILOT_FILE)
    doc = json.loads(path.read_text(encoding="utf-8"))
    seeds = seed_values(doc)
    rng = tuple(doc["range"])
    bad = []
    if rng != PILOT_RANGE:
        bad.append(f"declared range {rng} is not the pilot range {PILOT_RANGE}")
    if len(set(seeds)) != len(seeds):
        bad.append(f"{len(seeds) - len(set(seeds))} duplicate pilot seed(s) inside the file")
    out = [x for x in seeds if not _in(x, rng)]
    if out:
        bad.append(f"{len(out)} pilot seed(s) outside the declared range, e.g. {out[:3]}")
    s = doc["seeds"]
    if (len(s["task_a_sample_seeds"]), len(s["task_b_sample_seeds"])) != (N_A, N_B):
        bad.append("expected 100 task A and 100 task B sample seeds")
    groups = {"pilot": {"seeds": seeds, "range": rng},
              "stage1": {"seeds": stage1_seeds()}, "stage1c": {"seeds": stage1c_seeds()},
              "confirmatory": {"seeds": (), "range": CONFIRM_RESERVED}}      # the reserved range stands for the confirmatory seeds
    cp = Path(confirm_path) if confirm_path else CONFIRM_FILE
    if cp.exists():
        cdoc = json.loads(cp.read_text(encoding="utf-8"))
        groups["confirmatory"]["seeds"] = seed_values(cdoc)
    groups.update(extra_groups or {})
    bad += find_overlaps(groups)
    if bad:
        raise SeedOverlapError("pilot seed check FAILED: " + "; ".join(bad))
    return doc


def generate():
    rng = random.Random("stage2-pilot-seeds-v1")
    d = rng.sample(range(PILOT_RANGE[0], PILOT_RANGE[1] + 1), N_A + N_B + 2)
    return {"purpose": "Stage 2 PILOT (throw-away). Never merged into confirmatory results; outputs live under results/pilot/ only.",
            "range": list(PILOT_RANGE), "confirmatory_reserved_range": list(CONFIRM_RESERVED), "generator": GENERATOR,
            "use": {"task_a_sample_seeds": "per sample i: key sequence = random.Random(seed).choices(dictionary keys, k=100) AND the vLLM "
                                           "request seed (T = 0.7), the same in every model and turn (common random numbers)",
                    "task_b_sample_seeds": "per sample i: key sequence (as above); greedy decoding, the seed is only passed along",
                    "task_b_dictionary_seed": "draws every word's pair (a, b), both uniform in [-99, 99], independently",
                    "engine_seed": "vLLM engine seed"},
            "seeds": {"task_a_sample_seeds": d[:N_A], "task_b_sample_seeds": d[N_A:N_A + N_B],
                      "task_b_dictionary_seed": d[N_A + N_B], "engine_seed": d[N_A + N_B + 1]}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true"); ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.write:
        PILOT_FILE.write_text(json.dumps(generate(), indent=1) + "\n", encoding="utf-8", newline="\n")
        print("wrote", PILOT_FILE)
    try:
        check_pilot_seeds()
    except SeedOverlapError as e:
        print("STOP:", e)
        return 2
    print("ok: pilot seeds are disjoint from Stage 1, Stage 1c, the reserved confirmatory range and data/stage2_seeds.json (if present)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
