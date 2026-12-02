"""Stage 1c "sinha-replication" (results/stage1c_prereg.md): faithful filled-history injection with THEIR code, dual grading.
Their repository has no license, so their code is never copied here: fetch_paper() clones it at the pinned commit, the commit, a clean
checkout and the files' git blob IDs (line-ending independent) are checked, and their dict_sum_util.py is imported from that clone (numpy only).
    python -m ec.sinha --out OUT --paper-dir DIR [--build-id ID]          (Kaggle, vLLM, T4 x2)
Pure parts (history, draws, grading, classification) are used by analyze_stage1c.py and tests/test_stage1c.py."""
import argparse, copy, hashlib, importlib.util, json, logging, random, subprocess, sys, time
from pathlib import Path

PAPER_URL = "https://github.com/long-horizon-execution/measuring-execution.git"
PAPER_COMMIT = "d95e00975cae702ba99f15ad3bbdf83cb0c2f848"
# Line-ending-independent pins (prereg amendment 2026-12-01): git blob IDs of the files at PAPER_COMMIT (= `git ls-tree`, and
# = `git hash-object` of the LF-normalized file), plus SHA-256 of the LF-normalized content as a secondary check. The earlier pins
# were raw-byte SHA-256 of a Windows (core.autocrlf, CRLF) checkout and failed on Kaggle's Linux (LF) checkout.
PAPER_BLOB = {"src/experiments/dict_sum/dict_sum_util.py": "73f4cb69ed04e93eb5ce57300be3b78edeb6b7a0",
              "llm_clients.py": "bca261097d5b7df6c0b7967ba27e2426ba16369b"}
PAPER_SHA_LF = {"src/experiments/dict_sum/dict_sum_util.py": "45e66a976e995280b278c39444037d2635f95a5c78473ee810da706039ad3bda",
                "llm_clients.py": "4d8c053c6ae3af75c8a9411e677d9d523d7f7653ab708f47dbcbb2209c7135fa"}
MODEL = "qw3_8b"                      # Qwen/Qwen3-8B @ b968826d..., non-thinking (ec.gpu.MODELS)
P_VALUES = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
N, HORIZON, TARGET = 400, 100, 99
KEY_SEED = 20261201
NOISE_LEVEL = 10
TEMP, TOP_P, MIN_TOK, MAX_TOK = 0.7, 0.8, 2, 1024
BOOT, BOOT_SEED = 10_000, 20261201


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------- their code ----------------
def lf(b):
    return b.replace(b"\r\n", b"\n")


def git_blob_id(content):
    """git's blob ID of LF content (what `git hash-object` gives for the normalized file, and `git ls-tree` lists)."""
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


def _git(dest, *args):
    r = subprocess.run(["git", "-C", str(dest), *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"STOP: git {' '.join(args)} failed in {dest}: {r.stderr.strip()[-300:]}")
    return r.stdout.strip()


def verify_paper(dest):
    """Line-ending-independent check of their clone (same on Windows CRLF and Linux LF checkouts): HEAD is PAPER_COMMIT, no
    tracked file is modified, and every pinned file has the pinned git blob ID (in the commit's tree AND for the file on disk,
    after CRLF->LF) and the pinned LF-normalized SHA-256. Returns a record of what was checked."""
    dest = Path(dest)
    head = _git(dest, "rev-parse", "HEAD")
    if head != PAPER_COMMIT:
        raise SystemExit(f"STOP: {dest} is at {head[:12]}, not the pinned commit {PAPER_COMMIT[:12]}")
    dirty = _git(dest, "status", "--porcelain", "--untracked-files=no")
    if dirty:
        raise SystemExit(f"STOP: tracked files in {dest} are modified: {dirty[:300]}")
    for f, blob in PAPER_BLOB.items():
        tree = _git(dest, "ls-tree", "HEAD", f).split()
        content = lf((dest / f).read_bytes())
        if len(tree) < 3 or tree[2] != blob:
            raise SystemExit(f"STOP: {f} at {PAPER_COMMIT[:7]} is not the pinned blob ({tree[2] if len(tree) > 2 else 'missing'} != {blob})")
        if git_blob_id(content) != blob:
            raise SystemExit(f"STOP: {f} in {dest} does not match the pinned blob {blob[:12]} (file modified)")
        if hashlib.sha256(content).hexdigest() != PAPER_SHA_LF[f]:
            raise SystemExit(f"STOP: {f} in {dest} does not have the pinned LF-normalized SHA-256")
    return {"head": head, "blobs": dict(PAPER_BLOB), "sha256_lf": dict(PAPER_SHA_LF)}


def fetch_paper(dest):
    """Clone their repo at PAPER_COMMIT into dest (if missing), check it out, and verify it (verify_paper). Returns dest."""
    dest = Path(dest)
    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", PAPER_URL, str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "-q", PAPER_COMMIT], check=True)
    verify_paper(dest)
    return dest


def paper_module(paper_dir):
    """Their dict_sum_util.py, imported from the verified clone (standalone module: numpy only). No bytecode is written into
    their clone, so it stays exactly the checkout."""
    rel = "src/experiments/dict_sum/dict_sum_util.py"
    f = Path(paper_dir) / rel
    if git_blob_id(lf(f.read_bytes())) != PAPER_BLOB[rel] or hashlib.sha256(lf(f.read_bytes())).hexdigest() != PAPER_SHA_LF[rel]:
        raise SystemExit(f"STOP: {f} is not the pinned file")
    logging.disable(logging.WARNING)              # their parser logs a warning per unparseable chunk
    spec = importlib.util.spec_from_file_location("paper_dict_sum_util", f)
    mod = importlib.util.module_from_spec(spec)
    dwb, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = dwb
    return mod


# ---------------- task data ----------------
def key_sequences(dictionary, n=N, horizon=HORIZON, seed=KEY_SEED):
    rng = random.Random(seed)
    keys = list(dictionary)
    return [rng.choices(keys, k=horizon) for _ in range(n)]


def entries_for(dictionary, keyseqs):
    """Their ground-truth format: per sample input keys, values, running totals."""
    out = []
    for ks in keyseqs:
        vals = [dictionary[k] for k in ks]
        tot, cs = 0, []
        for v in vals:
            tot += v; cs.append(tot)
        out.append({"input": list(ks), "values": vals, "output": cs})
    return out


def noise_seed(p):
    return f"stage1c-noise-p{p}"


def inject(mod, entries, p):
    """THEIR evaluator + THEIR add_noise_to_ground_truth (one evaluator for all samples, as in their pipeline). Python's global
    random is seeded first (our only change). Returns the evaluator; its entries['output'][step][i] are the shown totals."""
    logging.disable(logging.CRITICAL)
    ev = mod.NewDictSumEvaluator(entries=copy.deepcopy(entries), working_capacity=1)
    ev.log_to_wandb = lambda *a, **k: None
    if p > 0.0:                                   # their pipeline calls it only when incorrect_probability > 0
        random.seed(noise_seed(p))
        ev.add_noise_to_ground_truth(noise_level=NOISE_LEVEL, err_probability=p)
    return ev


def replay_draws(p, n, horizon=HORIZON):
    """Every draw their add_noise_to_ground_truth makes, INCLUDING zero noise, by replaying the same seeded random stream in the
    same loop order (step-major, then sample). Returns {sample: [(step, noise), ...]}."""
    draws = {i: [] for i in range(n)}
    if p <= 0.0:
        return draws
    rng = random.Random(noise_seed(p))
    for step in range(horizon):
        for i in range(n):
            if rng.random() < p:
                draws[i].append((step, rng.randint(-NOISE_LEVEL, NOISE_LEVEL)))
    return draws


def shown_totals(ev, i):
    return [int(ev.entries["output"][s][i]) for s in range(len(ev.entries["output"]))]


def messages(system, keys, shown, target=TARGET):
    """Their filled-history chat (target_step branch): system = START_TEMPLATE; per step before the target: user = key,
    assistant = <answer>{shown total}</answer>; then user = key at the target step."""
    m = [{"role": "system", "content": system}]
    for s in range(target):
        m += [{"role": "user", "content": keys[s].strip()}, {"role": "assistant", "content": f"<answer>{shown[s]}</answer>"}]
    m.append({"role": "user", "content": keys[target].strip()})
    return m


def sample_record(p, i, entry, shown, draws_i, target=TARGET):
    noise = {s: d for s, d in draws_i}
    true = entry["output"]
    assert all(shown[s] == true[s] + noise.get(s, 0) for s in range(len(true))), "replayed draws != their injected totals"
    return {"p": p, "sample": i, "keys": entry["input"], "value": entry["values"][target],
            "shown_prev": shown[target - 1], "true_prev": true[target - 1], "noise_prev": noise.get(target - 1, 0),
            "draws": [[s, d] for s, d in draws_i],
            "corrupted_shown": sorted({shown[s] for s, d in draws_i if d != 0 and s < target})}


# ---------------- grading ----------------
def parse_paper(mod, text):
    """THEIR parser for one answer (first <answer>..</answer>, integer, else a NoOp / IncorrectFormat token)."""
    # their evaluator parses the per-step outputs joined by '\x1f' (so no fallback split on '|'). '\x1f' counts as whitespace
    # for str.strip(), so a dummy second chunk keeps the delimiter inside the string; only the first chunk is used.
    r = mod.DictSumOutputParser().parse(str(text).strip() + mod.DictSumOutputParser.STEP_DELIMITER + "-")
    return r[0] if r else mod.DictSumOutputParser.NOOP_TOKEN


def classify(parsed, shown_prev, true_prev, v, corrupted_shown):
    """G1 outcome: 'correct' (= shown_prev + v), or a G1 error classified as 'repair' (= true_prev + v), 'copy_anchor' (equals a
    corrupted shown total W_j or W_j + v), or 'other' (incl. format failures)."""
    if not isinstance(parsed, int):
        return "other"
    if parsed == shown_prev + v:
        return "correct"
    if parsed == true_prev + v:
        return "repair"
    if any(parsed in (w, w + v) for w in corrupted_shown):
        return "copy_anchor"
    return "other"


def grade(rec, parsed):
    g1 = isinstance(parsed, int) and parsed == rec["shown_prev"] + rec["value"]
    g2 = isinstance(parsed, int) and parsed == rec["true_prev"] + rec["value"]
    cat = classify(parsed, rec["shown_prev"], rec["true_prev"], rec["value"], rec["corrupted_shown"])
    toward = None
    if not g1 and rec["noise_prev"] != 0 and isinstance(parsed, int):
        dev = parsed - (rec["true_prev"] + rec["value"])
        toward = dev != 0 and (dev > 0) == (rec["noise_prev"] > 0)
    return {"g1": g1, "g2": g2, "category": cat, "toward_injected": toward}


def g1_paper(mod, ev, raws, target=TARGET):
    """G1 by THEIR evaluator: evaluate_step(step=target, filled_history=True) on the raw outputs. Returns per-sample 0/1."""
    # as in their pipeline, an empty (stripped) response is recorded as "No Answer" before the outputs are joined
    ev.evaluate_step("\x1f".join(str(r).strip() or "No Answer" for r in raws), target, filled_history=True)
    return [int(x) for x in ev.step_correctness_per_step[target]]


# ---------------- run (Kaggle) ----------------
def render_gate(rd, msgs, system):
    from ec.gpu import NOTHINK_STUB
    t = rd.text(msgs)
    g = {"system_verbatim": system in t, "n_answers_ok": t.count("<answer>") == system.count("<answer>") + TARGET,
         "qwen3_nonthinking_stub_only": t.endswith(NOTHINK_STUB) and t.count("<think>") == 1 and t.count("</think>") == 1}
    g["pass"] = all(g.values())
    return g


def vllm_generate(be, prompts, seeds):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    ps = [SamplingParams(temperature=TEMP, top_p=TOP_P, min_tokens=MIN_TOK, max_tokens=MAX_TOK, seed=s, stop_token_ids=be.stop,
                         skip_special_tokens=True) for s in seeds]
    outs = be.llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], ps, use_tqdm=False)
    return [(o.outputs[0].text, len(o.outputs[0].token_ids), o.outputs[0].finish_reason) for o in outs]


def req_seed(i):
    return (1_000_003 * i + 20261201) % (2**31 - 1)


def run(out, mod, rd, system, dictionary, generate, meta, n=N, p_values=P_VALUES, log=print):
    """One file per p (resumable): stage1c_p{p}.jsonl with every sample's record + raw output + both gradings."""
    from ec.gpu import done, write_jsonl
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    ks = key_sequences(dictionary, n)
    entries = entries_for(dictionary, ks)
    for p in p_values:
        f = out / f"stage1c_p{p}.jsonl"
        if done(f):
            log(f"p={p}: already done"); continue
        ev = inject(mod, entries, p)
        draws = replay_draws(p, n)
        recs, prompts = [], []
        for i in range(n):
            shown = shown_totals(ev, i)
            recs.append(sample_record(p, i, entries[i], shown, draws[i]))
            msgs = messages(system, entries[i]["input"], shown)
            if i == 0:
                g = render_gate(rd, msgs, system)
                meta.setdefault("gates", {})[f"render_p{p}"] = g
                log(f"p={p} render gate: {g}")
                if not g["pass"]:
                    raise SystemExit("STOP: render gate failed (thinking must be off, prompt verbatim)")
            prompts.append(rd.ids(msgs))
        t0 = time.time()
        res = generate(prompts, [req_seed(i) for i in range(n)])
        dt = time.time() - t0
        g1p = g1_paper(mod, ev, [r[0] for r in res])
        for r, (text, ntok, fin), gp, ids in zip(recs, res, g1p, prompts):
            parsed = parse_paper(mod, text)
            gr = grade(r, parsed)
            assert gr["g1"] == bool(gp), "G1 formula disagrees with their evaluator"
            r.update({"raw": text, "parsed": parsed if isinstance(parsed, int) else None,
                      "status": "int" if isinstance(parsed, int) else parsed, "n_out_tokens": ntok, "finish": fin,
                      "prompt_tokens": len(ids), "g1_paper": gp, **gr, "engine": meta.get("engine_signature"),
                      "think_tag": "<think>" in text or "</think>" in text})
        write_jsonl(f, recs)
        meta.setdefault("timings_s", {})[f"p{p}"] = dt
        meta.setdefault("prompt_tokens", {})[f"p{p}"] = sum(map(len, prompts))
        log(f"p={p}: G1 acc {sum(r['g1'] for r in recs) / n:.3f}, G2 acc {sum(r['g2'] for r in recs) / n:.3f}, "
            f"repairs {sum(r['category'] == 'repair' for r in recs)}, think-tag outputs {sum(r['think_tag'] for r in recs)} ({dt:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--paper-dir", required=True); ap.add_argument("--build-id", default="")
    ap.add_argument("--n", type=int, default=N)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from ec import gpu as G
    from ec.task import load_dictionary, start_template
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    mod = paper_module(fetch_paper(a.paper_dir))
    repo, rev, tp, _ = G.MODELS[MODEL]
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    rd = G.Renderer(tok, MODEL)
    assert rd.kw == {"enable_thinking": False}
    stop = G.stop_ids(repo, rev, tok)
    meta = {"stage": "1c", "model": MODEL, "repo": repo, "revision": rev, "paper_commit": PAPER_COMMIT, "paper_blob": PAPER_BLOB,
            "paper_sha256_lf": PAPER_SHA_LF, "sampling": {"temperature": TEMP, "top_p": TOP_P, "min_tokens": MIN_TOK, "max_tokens": MAX_TOK, "top_k": None},
            "n": a.n, "p_values": P_VALUES}
    be = G.make_backend("vllm", repo, rev, tp, 8192, meta, tok, stop)
    meta["engine_signature"] = G.engine_signature(meta)
    msg = G.engine_lock(out, "stage1c_" + MODEL, meta["engine_signature"])
    if msg:
        print("STOP (engine lock):", msg); sys.exit(3)
    dictionary = load_dictionary()
    run(out, mod, rd, start_template(dictionary), dictionary, lambda P, S: vllm_generate(be, P, S), meta, n=a.n, log=G.log)
    write_manifest(out, meta, a.build_id, a.n, rev)
    G.log("DONE stage 1c")


def write_manifest(out, meta, build_id, n, revision):
    from ec.gpu import write_json
    out = Path(out)
    (out / "meta_stage1c.json").write_text(json.dumps(meta, indent=1, default=str))
    man = {"build_id": build_id, "stage": "1c", "model": MODEL, "revision": revision, "engine": meta["engine_signature"],
           "vllm_version": meta["backend"]["version"], "gpu": meta.get("gpu"), "paper_commit": PAPER_COMMIT, "paper_blob": PAPER_BLOB,
           "paper_sha256_lf": PAPER_SHA_LF, "n": n, "p_values": list(P_VALUES), "files": {f.name: sha(f) for f in sorted(out.glob("stage1c_p*.jsonl"))},
           "sampling": meta.get("sampling"), "gates": meta.get("gates"), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    write_json(out / "run_manifest_stage1c.json", man)
    return man


if __name__ == "__main__":
    main()
