"""README A11.5: merge of three team members' full-run outputs (FAKE folders, no model), then the analysis on the merged data.
Refusals checked one at a time: different notebook build, engine settings other than A11.1, mixed engine signatures within a
model, a model run twice, a missing model, a tampered file, an incomplete condition, foreign deltas outside the fixed pool, a
file of a model the folder did not run, a non-empty destination, the analysis on an unmerged member folder.
Run: python tests/test_merge.py"""
import hashlib, json, shutil, subprocess, sys, tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ec import histories as H  # noqa: E402
from ec.combine import COLS  # noqa: E402
from ec.merge import MergeError, merge  # noqa: E402

MAIN = ["q7", "q14a", "qw3_14a"]
DECISION = {"main_models": MAIN, "decoding": {"q7": "greedy", "q14a": "t07", "qw3_14a": "t07"}, "full_run_allowed": True}
FOREIGN = {"q7": ("q14a", [5, -9, 31]), "q14a": ("q7", [2, -4, 17]), "qw3_14a": ("q7", [2, -4, 17])}
ENG = {"backend": "vllm", "version": "0.26.0", "engine_kwargs": {"disable_custom_all_reduce": True, "enforce_eager": True},
       "tensor_parallel_size": 2, "dtype": "float16", "gpu": ["Tesla T4", "Tesla T4"]}
ALPHA = {"q7": 0.03, "q14a": 0.02, "qw3_14a": 0.0}           # planted self-error effect per injected error
V, TRUE = -45, 100


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def wj(p, obj, side=True):
    Path(p).write_text(json.dumps(obj, indent=1, sort_keys=True), encoding="utf-8")
    if side:
        Path(str(p) + ".sha256").write_text(sha(p) + "\n")


def wl(p, recs):
    Path(p).write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    Path(str(p) + ".sha256").write_text(sha(p) + "\n")


def inject_recs(m, cname, spec, rng, engine):
    k = spec["k"] if spec["kind"] not in ("pad", "clean") else 0
    pool = FOREIGN[m][1] if spec["kind"] == "foreign" else [7]
    out = []
    for s in range(400):
        deltas = [pool[(s + i) % len(pool)] for i in range(k)]
        own = TRUE + sum(deltas)
        p = 0.10 + (ALPHA[m] * k if spec["kind"] == "self" else 0.0)
        parsed = own + V + 3 if rng.random() < p else own + V
        out.append({c: None for c in COLS} | {
            "model": m, "variant": "", "condition": cname, "kind": spec["kind"], "k": spec["k"], "where": spec.get("where", ""),
            "pad_turns": spec.get("pad_turns", 0), "greedy": False, "temperature": 0.7 if not spec.get("alt") else 0.0, "sample": s,
            "positions": [], "deltas": deltas, "own_prev": own, "true_prev": TRUE, "probe_key": "drive", "probe_value": V,
            "prompt_tokens": 2000 + (60 * spec.get("pad_turns", 0) if spec["kind"] == "pad" else 0) + int(rng.integers(-20, 20)),
            "extra_tokens_vs_clean": 60 * spec.get("pad_turns", 0) if spec["kind"] == "pad" else 0, "raw": f"<answer>{parsed}</answer>",
            "n_out_tokens": 5, "finish": "stop", "parsed": parsed, "status": "int", "category": "runtime-ignored",
            "new_error": False, "new_error_strict": False, "engine": engine})
    return out


def member(folder, models, build="build-1", engine=ENG, decision=DECISION):
    folder = Path(folder); folder.mkdir(parents=True)
    rng = np.random.default_rng(len(models[0]))
    wj(folder / "headroom_decision.json", decision)
    for m in models:
        wj(folder / f"engine_{m}.json", engine)
        wl(folder / f"freerun_{m}.jsonl", [{"rollout": 0, "turn": t, "category": "correct", "engine": engine} for t in range(50)])
        wj(folder / f"pool_{m}.json", {"model": m, "deltas": [7, 7, 7]})
        wj(folder / f"meta_{m}.json", {"model": m, "foreign_source": {"model": FOREIGN[m][0]}}, side=False)
        for c, spec in H.conditions().items():
            wl(folder / f"inject_{m}_{c}.jsonl", inject_recs(m, c, spec, rng, engine))
    wj(folder / "run_manifest.json", {"build_id": build, "models_only": models, "models_run": models, "main_models": MAIN,
                                      "decision_sha256": sha(folder / "headroom_decision.json"), "engines": {m: engine for m in models},
                                      "vllm_version": engine["version"], "gpu": "['Tesla T4', 'Tesla T4']",
                                      "status": {m: "complete" for m in models}, "failures": []})
    return folder


def fixed_file(tmp, decision_folder):
    f = Path(tmp) / "foreign_pools.json"
    f.write_text(json.dumps({"headroom_decision_sha256": sha(Path(decision_folder) / "headroom_decision.json"),
                             "sources": {m: {"source_model": s, "deltas": d} for m, (s, d) in FOREIGN.items()}}))
    return f


def refused(folders, dest, fx, needle):
    try:
        merge(folders, dest, fx)
    except MergeError as e:
        assert needle in str(e), (needle, str(e)[:600])
        return
    raise AssertionError(f"merge should have been refused ({needle})")


with tempfile.TemporaryDirectory() as tmp:
    T = Path(tmp)
    good = [member(T / "A", ["q7"]), member(T / "B", ["q14a"]), member(T / "C", ["qw3_14a"])]
    fx = fixed_file(tmp, good[0])

    # ---- the analysis refuses an unmerged member folder ----
    r = subprocess.run([sys.executable, str(ROOT / "analyze.py"), str(good[0]), "--results", str(T / "r0")], capture_output=True, text=True)
    assert r.returncode != 0 and "merged complete data" in r.stdout + r.stderr
    print("ok  analysis refuses a single member's (unmerged) folder")

    # ---- refusals, one problem at a time ----
    def variant(name, models, **kw):
        return member(T / name, models, **kw)
    refused([good[0], variant("B_build", ["q14a"], build="build-2"), good[2]], T / "d1", fx, "different build_id")
    bad_eng = {**ENG, "engine_kwargs": {"disable_custom_all_reduce": True}}
    refused([good[0], good[1], variant("C_eng", ["qw3_14a"], engine=bad_eng)], T / "d2", fx, "differ from A11.1")
    mix = variant("C_mix", ["qw3_14a"])
    f = mix / "inject_qw3_14a_c_self_k8.jsonl"
    recs = [json.loads(l) for l in open(f)]
    wl(f, [r | {"engine": bad_eng} if r["sample"] % 2 else r for r in recs])
    refused([good[0], good[1], mix], T / "d3", fx, "mixed settings")
    refused([good[0], good[1], variant("C_dup", ["q14a"])], T / "d4", fx, "duplicate")
    refused([good[0], good[1]], T / "d5", fx, "!= main models")
    tam = variant("A_tam", ["q7"])
    (tam / "inject_q7_a_clean.jsonl").write_text((tam / "inject_q7_a_clean.jsonl").read_text()[:-200])
    refused([tam, good[1], good[2]], T / "d6", fx, "checksum mismatch")
    inc = variant("A_inc", ["q7"])
    for x in inc.glob("inject_q7_b_pad25.jsonl*"):
        x.unlink()
    refused([inc, good[1], good[2]], T / "d7", fx, "inject_q7_b_pad25.jsonl missing")
    fo = variant("A_for", ["q7"])
    f = fo / "inject_q7_d_foreign_k4.jsonl"
    wl(f, [r | {"deltas": [999] * 4} for r in map(json.loads, open(f))])
    refused([fo, good[1], good[2]], T / "d8", fx, "foreign deltas outside the fixed A11.3 pool")
    ext = variant("A_ext", ["q7"])
    shutil.copy(good[1] / "inject_q14a_a_clean.jsonl", ext / "inject_q14a_a_clean.jsonl")
    shutil.copy(good[1] / "inject_q14a_a_clean.jsonl.sha256", ext / "inject_q14a_a_clean.jsonl.sha256")
    refused([ext, good[1], good[2]], T / "d9", fx, "which this folder did not run")
    fail = variant("C_fail", ["qw3_14a"])
    R = json.loads((fail / "run_manifest.json").read_text()); R["status"]["qw3_14a"] = "failed in inject"
    wj(fail / "run_manifest.json", R)
    refused([good[0], good[1], fail], T / "d10", fx, "status is 'failed in inject'")
    (T / "full").mkdir(); (T / "full" / "x").write_text("x")
    refused(good, T / "full", fx, "is not empty")
    assert not (T / "d1").exists() or not any((T / "d1").iterdir())             # nothing written on refusal
    print("ok  merge refused: other build, non-A11 engine, mixed engine, duplicate, missing model, tampered file, incomplete "
          "condition, foreign deltas outside pool, foreign model file, failed status, non-empty destination")

    # ---- the good merge, then the full analysis on the merged data ----
    M = merge(good, T / "merged", fx)
    assert M["complete"] and M["models"] == MAIN and M["build_id"] == "build-1" and len(M["files"]) == 3 * (len(H.conditions()) + 4)
    r = subprocess.run([sys.executable, str(ROOT / "analyze.py"), str(T / "merged"), "--results", str(T / "res")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    A = json.loads((T / "res" / "analysis.json").read_text())
    assert A["bar1"]["models"] == MAIN and A["merge"]["build_id"] == "build-1"
    for m in MAIN:
        Rm = A["results"][m]
        assert {"pass_1a", "pass_1b", "length_gap_predicted_effect", "length_check_k8"} <= set(Rm["bar1"])
        assert "ci" in Rm["alpha"]["self"] and "W_c" in Rm and "bar2" in Rm
        assert "p_placebo_correction" in Rm["conditions"]["c_self_k8"] and "ci_correction" in Rm["conditions"]["c_self_k8"]
    lo, hi = A["results"]["q7"]["alpha"]["self"]["ci"]
    assert lo <= 0.03 <= hi
    md = (T / "res" / "analysis.md").read_text(encoding="utf-8")
    assert "Bar 1" in md and "Bar 2" in md and "placebo chance match" in md and "length gap alone predicts" in md
    print("ok  merge of 3 accounts -> one dataset; analysis on merged data: Bars 1a/1b + 2, alpha CIs, W_c, corrections + placebo, length gap")
    # tampering with the merged data afterwards -> the analysis refuses
    (T / "merged" / "inject_q7_a_clean.jsonl").write_text("{}\n")
    r = subprocess.run([sys.executable, str(ROOT / "analyze.py"), str(T / "merged"), "--results", str(T / "res2")], capture_output=True, text=True)
    assert r.returncode != 0 and "checksum mismatch vs merge manifest" in r.stdout + r.stderr
    print("ok  merged data altered after the merge -> analysis refused")
print("all merge tests passed")
