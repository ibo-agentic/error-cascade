"""Stage 5 (results/stage5_prereg.md): the 14B scale check, Qwen/Qwen2.5-14B-Instruct-AWQ (4-bit AWQ), greedy, vLLM, T4 x2, ONE model, no replacement model.
The task, template, parse rule (A7), corruption, pilot band / fallbacks / n, the A12 overflow and resume rules, the model registry's chat-template renderer, the render gate and the contagion source
task are Stage 4's and are IMPORTED from ec/stage4.py (never copied or edited): the arm builders (T4.build_w_unit / T4.build_f_unit), T4.parse / T4.grade_record, T4.prepare, T4.gate,
T4.Renderer, T4.write_once, the constants. This file holds only what differs: only the arms
    W0 (clean) and W1 (transient corruption on every turn 1..L), n = 400 each, and
    FU0 / FU1 (80 word-reversal turns, correct / near-miss wrong, then R clean grid turns, NO marker), n = 600 each,
the model pin, the Stage 5 seed blocks (main 817,000,000-817,999,999; pilot 818,000,000-818,099,999) with their overlap check against every earlier block, and the run loop, pilots, sanity gate
and manifest for those four arms. The F pilot arm is FU0 (the arm that is actually run; Stage 4 piloted FM0 because it ran FM arms). Files are named stage5_<model>_<batch>_<arm>.jsonl.
If the pilot finds no qualifying setting (W or F; a setting that does not fit the context window counts as not qualifying), the run stops with NOT TESTABLE (manifest status NOT_TESTABLE).
    python -m ec.stage5 --write-seeds | --check-seeds
    python -m ec.stage5 run --model qwen25_14b_awq --out DIR --paper-dir DIR --build-id ID --common-id ID [--tp 2] [--n N] [--max-model-len 8192]
Exit codes of `run`: 0 complete, 3 engine lock, 4 SANITY GATE FAILED, 5 NOT TESTABLE. Pure parts are tested by tests/test_stage5.py."""
import argparse, json, random, sys, time
from pathlib import Path

from ec import contagion as C, gpu as G, pilot_seeds as PS, sinha as S, stage4 as T4
from ec.task import load_dictionary

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SEEDS_FILE = DATA / "stage5_seeds.json"
STAGE3_SEEDS, STAGE4_SEEDS = DATA / "stage3_seeds.json", DATA / "stage4_seeds.json"
TEMPLATE_FILE = T4.TEMPLATE_FILE                                    # the frozen Stage 4 template, unchanged

BLOCKS = {"main": (817_000_000, 817_999_999), "pilot": (818_000_000, 818_099_999)}
MODEL_KEY = "qwen25_14b_awq"
MODELS = {MODEL_KEY: ("Qwen/Qwen2.5-14B-Instruct-AWQ", "539535859b135b0244c91f3e59816150c8056698", "qwen25",
                      "14B sibling of Qwen2.5-7B, official 4-bit AWQ (Hub head on 2026-12-06, ungated, Apache-2.0): the scale check")}
QUANT_CONFIG = {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True, "version": "gemm"}       # config.json at the pinned revision (read 2026-12-06)
GATED = ()
QWEN_FAMILIES = T4.QWEN_FAMILIES

ARMS_W, ARMS_F = ("W0", "W1"), ("FU0", "FU1")
ARMS = ARMS_W + ARMS_F
UNITS = {"W": ARMS_W, "F": ARMS_F}
UNIT_OF = {a: u for u, arms in UNITS.items() for a in arms}
N_UNIT = dict(T4.N_UNIT)                                            # W 400, F 600 (as in Stage 4)
SETTINGS_W, R_ORDER = T4.SETTINGS_W, T4.R_ORDER                     # (K, L) and R candidates in the frozen Stage 4 order, incl. the A5 ceiling fallbacks
PILOT_BAND, N_PILOT = T4.PILOT_BAND, T4.N_PILOT
SEED_COUNTS, SEED_BLOCK = dict(T4.SEED_COUNTS), dict(T4.SEED_BLOCK)
PARSE_FAIL_MAX = T4.PARSE_FAIL_MAX
PAIRS = (("W0", "W1"), ("FU0", "FU1"))                              # prompt lengths within 1%
DECODING = "greedy"
MAX_LEN, MAX_TOK = T4.MAX_LEN, T4.MAX_TOK
GENERATOR = "random.Random('stage5-seeds-v1-<block>').sample(range(lo, hi + 1), total), split in the order of SEED_COUNTS (main | pilot)"


class Stage5Error(RuntimeError):
    pass


# ---------------- builders: Stage 4's, restricted to the Stage 5 arms ----------------
def build_w_unit(seeds, K, L, arms=ARMS_W):
    return T4.build_w_unit(seeds, K, L, arms)


def build_f_unit(mod, dictionary, seeds, K, R, arms=ARMS_F):
    return T4.build_f_unit(mod, dictionary, seeds, K, R, arms)


def build_unit(mod, dictionary, unit, seeds, K, L, R, arms=None):
    return build_w_unit(seeds, K, L, arms or ARMS_W) if unit == "W" else build_f_unit(mod, dictionary, seeds, K, R, arms or ARMS_F)


def build_main(mod, dictionary, K, L, R, seeds_by_unit):
    data = {}
    for unit, seeds in seeds_by_unit.items():
        data.update(build_unit(mod, dictionary, unit, seeds, K, L, R))
    return data


system_of_arm = T4.system_of_arm                                     # GRID for the W arms, BOTH (word reversal + grid walk) for the F arms
grade_record, parse, apply_moves = T4.grade_record, T4.parse, T4.apply_moves
setting_key, acc_of, write_once, sha256_lf = T4.setting_key, T4.acc_of, T4.write_once, T4.sha256_lf
Renderer, gate = T4.Renderer, T4.gate


# ---------------- seeds ----------------
def generate_seeds():
    seeds = {}
    for blk in ("main", "pilot"):
        keys = [k for k in SEED_COUNTS if SEED_BLOCK[k] == blk]
        lo, hi = BLOCKS[blk]
        d = random.Random(f"stage5-seeds-v1-{blk}").sample(range(lo, hi + 1), sum(SEED_COUNTS[k] for k in keys))
        i = 0
        for k in keys:
            n = SEED_COUNTS[k]
            seeds[k] = d[i] if k == "engine_seed" else d[i:i + n]
            i += n
    return {"purpose": "Stage 5 (results/stage5_prereg.md), the 14B scale check. Main block 817,000,000-817,999,999, pilot block 818,000,000-818,099,999: disjoint from Stage 1, Stage 1c, the "
                       "Stage 2 pilot (700M-710M), the contagion blocks 810M-812M, the Stage 3 blocks 813M / 814M, the Stage 4 blocks 815M / 816M and data/stage2_seeds.json if present (checked in code).",
            "ranges": {k: list(v) for k, v in BLOCKS.items()}, "generator": GENERATOR,
            "use": {"W_main": "400 paired seeds: W0 W1 (same moves per seed)", "F_main": "600 paired seeds: FU0 FU1 (same words, moves and target per seed)",
                    "pilot_W / pilot_F": "headroom pilot (W0 at each (K, L); FU0 at each R); never enters the analysis", "engine_seed": "vLLM engine seed; every sample's seed is also its request seed"},
            "seeds": seeds}


def _flat(s, keys):
    return [x for k in keys for x in ([s[k]] if k == "engine_seed" else s[k])]


def earlier_groups():
    """The Stage 3 and Stage 4 seed groups (seeds and declared ranges) that Stage 5 must not overlap; Stage 1, Stage 1c, the Stage 2 pilot, stage2_seeds.json and the contagion blocks are checked by
    ec.contagion.check_seeds, which this is passed to."""
    extra = {}
    for name, path in (("stage3", STAGE3_SEEDS), ("stage4", STAGE4_SEEDS)):
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            s = d["seeds"]
            extra[f"{name}_main"] = {"seeds": _flat(s, [k for k in s if not k.startswith("pilot")]), "range": tuple(d["ranges"]["main"])}
            extra[f"{name}_pilot"] = {"seeds": _flat(s, [k for k in s if k.startswith("pilot")]), "range": tuple(d["ranges"]["pilot"])}
    return extra


def check_seeds(path=None):
    """Validates data/stage5_seeds.json and REFUSES (PS.SeedOverlapError) any overlap, in seeds or in declared range, with Stage 1, Stage 1c, the Stage 2 pilot (700M-710M, its seeds and file), the contagion
    blocks 810M-812M, the Stage 3 blocks 813M-814M, the Stage 4 blocks 815M-816M and data/stage2_seeds.json if present, or inside the file."""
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
    main_v = _flat({k: s.get(k, []) if k != "engine_seed" else s.get(k) for k in SEED_COUNTS}, [k for k in SEED_COUNTS if SEED_BLOCK[k] == "main"]) if all(k in s for k in SEED_COUNTS) else []
    pil_v = _flat(s, [k for k in SEED_COUNTS if SEED_BLOCK[k] == "pilot"]) if all(k in s for k in SEED_COUNTS) else []
    extra = {"stage5_main": {"seeds": main_v, "range": BLOCKS["main"]}, "stage5_pilot": {"seeds": pil_v, "range": BLOCKS["pilot"]}, **earlier_groups()}
    try:
        C.check_seeds(extra_groups=extra)
    except PS.SeedOverlapError as e:
        bad.append(str(e))
    if bad:
        raise PS.SeedOverlapError("stage 5 seed check FAILED: " + "; ".join(bad))
    return doc


unit_seeds = T4.unit_seeds                                           # same file structure (W_main / F_main / pilot_W / pilot_F)


def main_units(doc, n=None):
    return {u: unit_seeds(doc, u, n=(min(n, N_UNIT[u]) if n else None)) for u in UNITS}


# ---------------- run machinery ----------------
def arm_file(out, model, batch, arm):
    return Path(out) / f"stage5_{model}_{batch}_{arm}.jsonl"


def read_arm_file(out, model, batch, arm):
    f = arm_file(out, model, batch, arm)
    if not G.done(f):
        raise Stage5Error(f"{f.name} is missing or its checksum does not verify")
    return [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]


def run_unit(out, model, rd, generate, meta, batch, data, K, max_len, log):
    """One resumable file per arm: stage5_<model>_<batch>_<arm>.jsonl (+ .sha256). A finished, checksum-verified file is read, never regenerated. generate(prompts, seeds, sampling) -> [(text, ntok, finish)]."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    T4.prepare(data, rd, lambda a: system_of_arm(a, K), max_len, meta, log, batch)          # render gate, real-tokenizer context check, paired prompt-length check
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


def w_fits(doc, rd, K, L, n, n_pilot, max_len):
    """Does the W setting (K, L) fit? The pilot prompts (W0 on the pilot seeds) AND every main-run prompt (W0, W1 on the main seeds)."""
    main = build_w_unit(unit_seeds(doc, "W", n=n), K, L)
    pil = build_w_unit(unit_seeds(doc, "W", n=n_pilot, pilot=True), K, L, ("W0",))
    return T4.fit_report({**main, "pilot": pil["W0"]}, rd, max_len)


def f_fits(doc, mod, dictionary, rd, K, R, n, n_pilot, max_len):
    """Does the F setting (K, R) fit? The pilot prompts (FU0 on the pilot seeds) AND every main-run prompt (FU0, FU1 on the main seeds)."""
    main = build_f_unit(mod, dictionary, unit_seeds(doc, "F", n=n), K, R)
    pil = build_f_unit(mod, dictionary, unit_seeds(doc, "F", n=n_pilot, pilot=True), K, R, ("FU0",))
    return T4.fit_report({**main, "pilot": pil["FU0"]}, rd, max_len)


def run_pilots(out, model, rd, mod, dictionary, doc, generate, meta, n_pilot, max_len, log, fit_w=None, fit_f=None):
    """Stage 4's pilot rule. Pilot W: W0 at (K, L) = (2,100), (2,50), (1,100), (3,50), (1,50), (3,100), stop at the first with accuracy in 30-85%. Pilot F (at the chosen K): FU0 at R = 40, 20, 10, 80,
    stop at the first in the band. NO closest setting: if none qualifies the result is NOT TESTABLE (selection value None). A setting whose prompts would exceed the context window (fit_w / fit_f(setting) ->
    (fits, longest prompt); A12) counts as NOT QUALIFYING: it is recorded under 'skipped' (nothing is generated for it) and the pilot moves on. Outputs in <out>/headroom_pilot; pilot_selection_W/F.json are
    written once and never edited on a restart."""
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
            "rule": "first (K, L) in the order with W0 accuracy within 30-85% (inclusive); a setting whose prompts exceed the context window is skipped (not qualifying); none -> NOT TESTABLE (no marginal setting)"}
    write_once(pdir / "pilot_selection_W.json", selW)
    log("headroom pilot: chosen (K, L) = " + (str(pickW) if pickW else "NONE -> NOT TESTABLE"))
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
            data = {"FU0": build_f_unit(mod, dictionary, seedsF, K, R, ("FU0",))["FU0"]}
            recs = run_unit(pdir, model, rd, generate, meta, f"pilotR{R}", data, K, max_len, log)
            resF[R] = acc_of(recs["FU0"])
            log(f"headroom pilot R = {R} (K = {K}): FU0 {100 * resF[R]:.1f}% (n = {len(seedsF)})")
            if C.in_band(resF[R]):
                break
        pickR = next((R for R, a in resF.items() if C.in_band(a)), None)
        selF = {"value": pickR, "replace": pickR is None, "K": K, "order": list(R_ORDER), "band": list(PILOT_BAND), "n": len(seedsF), "seeds": list(seedsF),
                "accuracy": {str(R): a for R, a in resF.items()}, "skipped": skipF,
                "rule": "first R in the order 40, 20, 10, 80 with FU0 accuracy within 30-85% (inclusive); a setting whose prompts exceed the context window is skipped (not qualifying); none -> NOT TESTABLE"}
        write_once(pdir / "pilot_selection_F.json", selF)
        log("headroom pilot: chosen R = " + (str(pickR) if pickR else "NONE -> NOT TESTABLE"))
    return selW, selF


def sanity_gate(out, model, write=True):
    """After the pilot: FAILS if the parse-failure rate (outputs that are not a two-integer <answer>) is above 20% in ANY pilot arm (any setting tried). Computed from the saved pilot files."""
    pdir = Path(out) / "headroom_pilot"
    fails = {}
    for f in sorted(pdir.glob(f"stage5_{model}_pilot*_*.jsonl")):
        if not G.done(f):
            continue
        rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        fails[f.stem[len(f"stage5_{model}_"):]] = sum(r["status"] != "ok" for r in rows) / len(rows)
    res = {"passed": bool(fails) and max(fails.values()) <= PARSE_FAIL_MAX, "threshold": PARSE_FAIL_MAX, "rate_by_pilot_arm": fails, "max_rate": max(fails.values()) if fails else None}
    if write:
        write_once(pdir / "sanity_gate.json", res)
    return res


def summary_checks(out, model):
    """Post-run verification (the notebook's cell): per-arm mean / max prompt tokens, paired-arm 1% match, think-tag count over main AND pilot outputs."""
    recs = {a: read_arm_file(out, model, "main", a) for a in ARMS}
    means = {a: sum(r["prompt_tokens"] for r in R) / len(R) for a, R in recs.items()}
    for a, R in recs.items():
        print(f"prompt tokens {a}: mean {means[a]:.1f}, max {max(r['prompt_tokens'] for r in R)} (n = {len(R)})")
    for a, b in PAIRS:
        rel = abs(means[a] - means[b]) / means[a]
        print(f"prompt length check: {a} {means[a]:.1f} vs {b} {means[b]:.1f} tokens: {100 * rel:.3f}% apart")
        if rel > C.TOKEN_TOL:
            raise Stage5Error(f"PROMPT LENGTH MISMATCH (> 1%): {a} vs {b}")
    allrecs = [r for R in recs.values() for r in R]
    for f in sorted((Path(out) / "headroom_pilot").glob(f"stage5_{model}_pilot*_*.jsonl")):
        if G.done(f):
            allrecs += [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {"mean_tokens": means, "think_tag_outputs": sum(bool(r["think_tag"]) for r in allrecs), "outputs": len(allrecs)}


def manifest_path(out, model):
    return Path(out) / f"run_manifest_stage5_{model}_main.json"


def write_manifest(out, meta, build_id, common_id, model, seeds_by_unit, K, L, R, selW, selF, revision, gate_res, max_len=MAX_LEN, status="complete"):
    """status: 'complete' | 'SANITY_GATE_FAILED' | 'NOT_TESTABLE' (the last two: pilot outputs only, no main arm files; the analysis refuses a main analysis of them)."""
    out = Path(out)
    files = {arm_file(out, model, "main", a).name: G.sha256(arm_file(out, model, "main", a)) for a in ARMS if G.done(arm_file(out, model, "main", a))}
    pf = out / "headroom_pilot"
    pilot_files = {str(f.relative_to(out)).replace("\\", "/"): G.sha256(f) for f in sorted(pf.glob("*.jsonl")) if G.done(f)}
    repo, _, family, _ = MODELS[model]
    man = {"build_id": build_id, "common_id": common_id, "test": "stage5", "status": status, "model_key": model, "repo": repo, "family": family, "revision": revision, "decoding": DECODING,
           "quantization_config": QUANT_CONFIG, "arms": list(ARMS), "n": {a: len(seeds_by_unit[UNIT_OF[a]]) for a in ARMS} if seeds_by_unit else {}, "K": K, "L": L, "R": R,
           "pilot_selection_W": selW, "pilot_selection_F": selF, "sanity_gate": gate_res, "seeds": seeds_by_unit, "seeds_file_sha256_lf": sha256_lf(SEEDS_FILE),
           "template_sha256_lf": sha256_lf(TEMPLATE_FILE), "engine": meta.get("engine_signature"), "engine_kwargs": C.ENGINE_KWARGS, "max_model_len": max_len,
           "vllm_version": meta.get("backend", {}).get("version"), "gpu": meta.get("gpu"), "paper_commit": S.PAPER_COMMIT, "sampling": meta.get("sampling"), "prompt_tokens": meta.get("prompt_tokens"),
           "gates": meta.get("gates"), "files": files, "pilot_files": pilot_files, "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    path = manifest_path(out, model)
    if G.done(path):                                            # a restarted run that reaches the same result leaves the finished manifest untouched (only 'written' may differ)
        old = json.loads(path.read_text(encoding="utf-8"))
        if {k: v for k, v in old.items() if k != "written"} == {k: v for k, v in json.loads(json.dumps(man, default=float)).items() if k != "written"}:
            return old
    G.write_json(path, man)
    return man


def not_testable(out, meta, a, model, rev, selW, selF, sgate, K, L, R, why):
    write_manifest(out, meta, a.build_id, a.common_id, model, None, K, L, R, selW, selF, rev, sgate, a.max_model_len, status="NOT_TESTABLE")
    print(f"NOT TESTABLE: {why}. Per the pre-registration there is no replacement model: Stage 5 is reported as 'not testable' and stops. The pilot outputs and the pilot selections are saved.")
    return 5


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
    # render gate on one prompt of every arm at every candidate K, then, for every W setting, a fit question (pilot AND main prompts, real tokenizer) BEFORE the model is started (A12)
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
                "skipped": skipW, "rule": "every (K, L) setting exceeds the context window: skipped (not qualifying) -> NOT TESTABLE"}
        (out / "headroom_pilot").mkdir(parents=True, exist_ok=True)
        write_once(out / "headroom_pilot" / "pilot_selection_W.json", selW)
        return not_testable(out, meta, a, model, rev, selW, None, None, None, None, None,
                            "every (K, L) setting would exceed the context window (context-overflow guard, longest prompts " + ", ".join(f"{k} {v} tokens" for k, v in skipW.items()) +
                            f" + {MAX_TOK} output tokens > max_model_len {a.max_model_len}); counted as not qualifying; no model was loaded and nothing was generated")
    be = (backend_factory or (lambda: C.Backend(repo, rev, a.tp, stop, doc["seeds"]["engine_seed"], a.max_model_len)))()
    meta["backend"] = {"name": "vllm", "version": getattr(be, "version", None), "engine_kwargs": getattr(be, "engine_kwargs", None), "tensor_parallel_size": a.tp, "stop_token_ids": stop}
    meta["engine_signature"] = {"backend": "vllm", "version": meta["backend"]["version"], "engine_kwargs": meta["backend"]["engine_kwargs"], "tensor_parallel_size": a.tp, "dtype": "float16",
                                "quantization": "awq (4-bit, auto-detected from the model config by vLLM)", "gpu": meta["gpu"]}
    log(f"BACKEND: vllm {meta['backend']['version']} {meta['backend']['engine_kwargs']} quantization {QUANT_CONFIG}")
    msg = G.engine_lock(out, f"stage5_{model}", meta["engine_signature"])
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
        sk = selW["skipped"] if selW["replace"] else selF["skipped"]
        what = ("no (K, L) setting gave W0 accuracy within 30-85%" if selW["replace"] else f"no R gave FU0 accuracy within 30-85% (K = {K})") + \
            (f" (skipped for context overflow, counted as not qualifying: {sorted(sk)})" if sk else "")
        return not_testable(out, meta, a, model, rev, selW, selF, sgate, K, L, R, what)
    for u in UNITS:
        data = build_unit(mod, dictionary, u, units[u], K, L, R)
        run_unit(out, model, rd, gen, meta, "main", data, K, a.max_model_len, log)
    write_manifest(out, meta, a.build_id, a.common_id, model, units, K, L, R, selW, selF, rev, sgate, a.max_model_len)
    log("DONE stage 5", model, f"K = {K}, L = {L}, R = {R}")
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
    print("ok: stage 5 seeds are disjoint from Stage 1, Stage 1c, the Stage 2 pilot block, the contagion blocks, the Stage 3 and Stage 4 blocks and data/stage2_seeds.json (if present)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
