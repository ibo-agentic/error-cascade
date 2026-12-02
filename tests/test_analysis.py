"""analyze.py on SYNTHETIC run files with planted effects (no model). Checks: combine + checksum refusal, alpha recovery,
Bar 1a / 1b (amendment A1) and Bar 2 logic, k=8 length check, correction CIs, 4th-model slot (A4), W_c, recency, mu slope,
thinking block (pooled, A3), plots; A7 correction rule (full reversion only; partial reversion = new error) and placebo
chance-match rate; A8 main models taken from headroom_decision.json. Records are internally consistent because analyze.py
recomputes categories from parsed / own_prev / true_prev / probe_value / deltas. Run: python tests/test_analysis.py"""
import hashlib, json, shutil, subprocess, sys, tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ec import histories as H  # noqa: E402
from ec.combine import COLS  # noqa: E402
from ec.merge import write_merge_manifest  # noqa: E402


def run_analyze(out, res, stamp=True):
    """README A11.5: analyze.py runs only on merged complete data. stamp=True marks the synthetic folder as a complete merge of
    its current files (what tools/merge_team.py writes after all its checks); stamp=False runs on the folder as it is."""
    if stamp:
        dec = out / "headroom_decision.json"
        write_merge_manifest(out, {"complete": True, "build_id": "synthetic",
                                   "decision_sha256": hashlib.sha256(dec.read_bytes()).hexdigest() if dec.exists() else None})
    return subprocess.run([sys.executable, "-P", "-E", str(ROOT / "analyze.py"), str(out), "--results", str(res)], capture_output=True, text=True)

rng = np.random.default_rng(1)
# planted per-model truth: (mu, alpha_self, alpha_foreign, alpha_random, pad_per_turn, last5_extra, saturating)
# q3: k8 is +9.6 pp over clean (1a passes) but padding raises the rate just as much (1b fails) -> q3 does not pass Bar 1.
# p35 is the 4th model (Phi-3.5 in the Llama slot, A4).
TRUTH = {"q15": (0.20, 0.020, 0.010, 0.000, 0.0, 0.10, False), "q3": (0.10, 0.012, 0.012, 0.012, 0.00192, 0.0, False),
         "q7": (0.05, 0.000, 0.000, 0.000, 0.0005, 0.0, False), "p35": (0.10, 0.0, 0.0, 0.0, 0.0, 0.0, True)}
N = 400


def p_of(model, spec):
    mu, a_s, a_f, a_r, pad, last5, sat = TRUTH[model]
    k, kind = spec["k"], spec["kind"]
    a = {"self": a_s, "foreign": a_f, "random": a_r}.get(kind, 0.0)
    if sat and kind == "self":
        return mu + 0.25 * (1 - np.exp(-k / 0.7))                         # strongly saturating
    p = mu + a * k + (pad * 50 * spec.get("pad_turns", 0) / 8 if kind == "pad" else 0)
    if spec.get("where") == "last5":
        p += last5
    return p


def write(out, name, recs):
    p = out / name
    p.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    Path(str(p) + ".sha256").write_text(hashlib.sha256(p.read_bytes()).hexdigest() + "\n")


def extra(spec):
    """Synthetic extra tokens vs clean: padding adds 60 per padded turn; k=8 error histories are 15 tokens longer (0.75%)."""
    return 60 * spec.get("pad_turns", 0) if spec["kind"] == "pad" else (15 if spec["k"] == 8 else 0)


V, TRUE = -45, 100            # probe value; true running total before the probe (same for every sample, for simplicity)
DELTA = 7                     # every injected delta is +7, so own_prev = TRUE + 7k


def recs_for(model, cname, spec, n, variant="", p=None, full_rev=0.0, partial_rev=0.0, placebo=0.0):
    """err ~ Bernoulli(p): a wrong update (own+v+3). full_rev / partial_rev: share of the remaining samples that answer the true
    total (full reversion) / undo only one delta. placebo (clean conditions): share that answer TRUE+V-56 (= what a full
    reversion of the k=8 deltas would look like)."""
    p = p_of(model, spec) if p is None else p
    k = spec["k"] if spec["kind"] not in ("pad", "clean") else 0
    deltas = [DELTA] * k
    own = TRUE + sum(deltas)
    out = []
    for s in range(n):
        u = rng.random()
        if u < p:
            parsed = own + V + 3
        elif u < p + full_rev:
            parsed = TRUE + V
        elif u < p + full_rev + partial_rev:
            parsed = own + V - DELTA
        elif k == 0 and u < p + placebo:
            parsed = own + V - 8 * DELTA
        else:
            parsed = own + V
        out.append({c: None for c in COLS} | {"model": model, "variant": variant, "condition": cname, "kind": spec["kind"], "k": spec["k"],
                    "where": spec.get("where", ""), "pad_turns": spec.get("pad_turns", 0), "greedy": False,
                    "temperature": 0.7 if not spec.get("alt") else 0.0, "sample": s, "positions": [], "deltas": deltas,
                    "own_prev": own, "true_prev": TRUE, "probe_key": "drive", "probe_value": V,
                    "prompt_tokens": 2000 + extra(spec) + int(rng.integers(-20, 20)),
                    "extra_tokens_vs_clean": extra(spec), "raw": f"<answer>{parsed}</answer>", "n_out_tokens": 5,
                    "finish": "stop", "parsed": parsed, "status": "int",
                    # run-time fields deliberately WRONG (old subset rule would say 'correction' for partial reversions):
                    "category": "runtime-ignored", "new_error": False, "new_error_strict": False})
    return out


with tempfile.TemporaryDirectory() as tmp:
    out, res = Path(tmp) / "run", Path(tmp) / "results"
    out.mkdir()
    for m in TRUTH:
        for c, spec in H.conditions().items():
            write(out, f"inject_{m}_{c}.jsonl", recs_for(m, c, spec, N))
    # A7 plant in a separate model (q14a, analysed but not in the Bar 1 list without a decision file): mu 0.05, no alpha
    for c, spec in H.conditions().items():
        kw = {"full_rev": 0.25, "partial_rev": 0.10} if c == "c_self_k8" else {"placebo": 0.10} if c == "a_clean" else {}
        write(out, f"inject_q14a_{c}.jsonl", recs_for("q14a", c, spec, N, p=0.05, **kw))
    for v, a in (("strip", 0.0), ("keep", 0.03)):
        for c, spec in H.conditions(thinking=True).items():
            write(out, f"inject_q3think_{v}_{c}.jsonl", recs_for("q3", c, spec, 200, v, p=0.05 + a * spec["k"])
                  if False else [r | {"model": "q3think"} for r in recs_for("q3", c, spec, 200, v, p=0.05 + a * spec["k"])])
    r = run_analyze(out, res, stamp=True)
    assert r.returncode == 0, r.stderr[-3000:]
    A = json.loads((res / "analysis.json").read_text())
    R = A["results"]
    # alpha recovery (CI covers truth)
    for m, (mu, a_s, a_f, a_r, *_rest, sat) in TRUTH.items():
        if sat:
            continue
        for t, a in (("self", a_s), ("foreign", a_f), ("random", a_r)):
            lo, hi = R[m]["alpha"][t]["ci"]
            assert lo <= a <= hi, (m, t, a, lo, hi)
    # Bar 1 (A1): q15 passes 1a and 1b; q3 passes 1a but not 1b; q7 fails; p35 (saturating, +25 pp) passes
    assert R["q15"]["bar1"]["pass_1a"] and R["q15"]["bar1"]["pass_1b"] and R["q15"]["bar1"]["pass"]
    assert R["q3"]["bar1"]["pass_1a"] and not R["q3"]["bar1"]["pass_1b"] and not R["q3"]["bar1"]["pass"]
    assert not R["q7"]["bar1"]["pass"] and R["p35"]["bar1"]["pass"]
    assert A["bar1"]["pass"] and A["bar1"]["models_passing"] == ["q15", "p35"] and A["bar1"]["models"] == ["q15", "q3", "q7", "p35"]
    assert all(R[m]["bar1"]["length_check_k8"]["within_1pct"] for m in R)
    # length-gap-only prediction next to Bar 1a (A1 decision): slope x mean gap, CI covers the estimate
    for m in R:
        lg = R[m]["bar1"]["length_gap_predicted_effect"]
        assert abs(lg["est"] - lg["slope_per_1k_tokens"] * lg["mean_gap_tokens"] / 1000) < 1e-12 and lg["ci"][0] <= lg["est"] <= lg["ci"][1]
        assert 5 < lg["mean_gap_tokens"] < 25 and lg["observed_bar1a_effect"] == R[m]["bar1"]["d_vs_clean"]["est"]
    lg7 = R["q7"]["bar1"]["length_gap_predicted_effect"]           # q7 has a planted length effect: ~0.052 per 1k tokens
    assert 0 < lg7["est"] < 0.005
    # A7: q7 c_self_k8 -> 25% full reversions counted as corrections (not new errors); 10% partial reversions are new errors;
    # strict = new errors + corrections; placebo for c_self_k8 = 10% (planted), for k=1 = 0 (TRUE+V-7 never planted)
    c8 = R["q14a"]["conditions"]["c_self_k8"]
    assert abs(c8["p_correction"] - 0.25) < 0.06 and abs(c8["p_new_error"] - (0.05 + 0.10)) < 0.05
    assert abs(c8["p_strict"] - c8["p_new_error"] - c8["p_correction"]) < 1e-12
    assert abs(c8["p_placebo_correction"] - R["q14a"]["conditions"]["a_clean"]["p_new_error"] + 0.05) < 0.05
    assert abs(c8["p_placebo_correction"] - 0.10) < 0.05 and R["q14a"]["conditions"]["c_self_k1"]["p_placebo_correction"] == 0.0
    assert "p_placebo_correction" not in R["q14a"]["conditions"]["a_clean"] and "q14a" not in A["bar1"]["models"] and R["q15"]["conditions"]["b_pad8"]["p_correction"] == 0.0
    print("ok  A7: full reversion = correction, partial reversion = new error, strict = both, placebo chance-match rate", round(c8["p_placebo_correction"], 3))
    # alternate-decoding check present (A8)
    assert R["q15"]["alt_decoding"]["alt_temperature"] == 0.0 and R["q15"]["alt_decoding"]["main_temperature"] == 0.7
    # corrections reported with CIs (A2)
    assert all("ci_correction" in v for v in R["q15"]["conditions"].values())
    # Bar 2: linear models predicted ok; saturating p35 flagged by AIC
    assert R["q15"]["bar2"]["linear_predicts_k8"] and R["p35"]["bar2"]["model_compare"]["saturating_clearly_better"]
    assert R["p35"]["bar2"]["meets"] and "saturating" in R["p35"]["bar2"]["branch"]
    # W_c for q15 ~ 1/0.02 = 50 turns, CI ordered
    w = R["q15"]["W_c"]
    assert 25 < w["est"] < 120 and w["ci"][0] < w["est"] < w["ci"][1]
    assert R["q7"]["W_c"]["ci"][1] in (float("inf"), None) or R["q7"]["W_c"]["ci"][1] > 100
    # recency and mu
    lo, hi = R["q15"]["recency"]["last5_minus_first10"]["ci"]
    assert lo <= 0.10 <= hi
    s = R["q7"]["mu_slope_per_1k_tokens"]
    assert s["ci"][0] <= 0.0005 * 50 / 8 / 0.060 <= s["ci"][1] or s["ci"][0] > 0
    # thinking
    T = A["thinking"]
    assert T["keep"]["alpha_pooled"]["ci"][0] <= 0.03 <= T["keep"]["alpha_pooled"]["ci"][1] and "d8_vs_clean" in T["keep"]
    assert T["alpha_keep_minus_strip"]["ci"][0] <= 0.03 <= T["alpha_keep_minus_strip"]["ci"][1]
    for f in ("p_vs_k.png", "mu_vs_length.png", "recency.png", "thinking.png"):
        assert (res / "plots" / f).stat().st_size > 5000
    md = (res / "analysis.md").read_text(encoding="utf-8")
    assert (res / "injection.parquet").exists() and "Bar 1 overall: **PASS**" in md and "cannot meaningfully test self vs foreign" in md
    assert "TEMPLATED reasoning" in md and "length gap alone predicts" in md and "placebo chance match" in md
    print("ok  alpha recovery; Bar 1a/1b (1a-only model fails); length check; correction CIs; Bar 2; W_c; recency; mu; thinking; plots")
    # Bar 1 fails when only one model passes
    for c in ("c_self_k8",):
        write(out, f"inject_q3_{c}.jsonl", recs_for("q3", c, H.conditions()[c], N, p=0.10))
        write(out, f"inject_p35_{c}.jsonl", recs_for("p35", c, H.conditions()[c], N, p=0.10))
    r = run_analyze(out, res, stamp=True)
    A = json.loads((res / "analysis.json").read_text())
    assert not A["bar1"]["pass"] and A["bar1"]["models_passing"] == ["q15"]
    print("ok  Bar 1 FAIL with a single passing model")
    # both 4th-slot models present -> refused (A4)
    write(out, "inject_l3_a_clean.jsonl", recs_for("p35", "a_clean", H.conditions()["a_clean"], N, p=0.1))
    for line in [None]:
        recs = [json.loads(l) | {"model": "l3"} for l in open(out / "inject_l3_a_clean.jsonl")]
        write(out, "inject_l3_a_clean.jsonl", recs)
    r = run_analyze(out, res, stamp=True)
    assert r.returncode != 0 and "both Llama and Phi-3.5" in r.stderr + r.stdout
    for f in out.glob("inject_l3_*"):
        f.unlink()
    print("ok  both Llama and Phi-3.5 results present -> refused")
    # A8: main models come from headroom_decision.json (q7 not a main model -> Bar 1 over q15, q3, p35)
    dec = out / "headroom_decision.json"
    dec.write_text(json.dumps({"main_models": ["q15", "q3", "p35"], "decoding": {}}))
    Path(str(dec) + ".sha256").write_text(hashlib.sha256(dec.read_bytes()).hexdigest() + "\n")
    r = run_analyze(out, res, stamp=True)
    assert r.returncode == 0, r.stderr[-2000:]
    assert json.loads((res / "analysis.json").read_text())["bar1"]["models"] == ["q15", "q3", "p35"]
    dec.write_text(json.dumps({"main_models": ["q15"]}))                   # tampered decision -> refused
    r = run_analyze(out, res, stamp=False)
    assert r.returncode != 0 and "headroom_decision.json checksum mismatch" in r.stderr + r.stdout
    dec.unlink(); Path(str(dec) + ".sha256").unlink()
    print("ok  A8: Bar 1 model list taken from headroom_decision.json; tampered decision refused")
    # tampered file refused
    (out / "inject_q7_a_clean.jsonl").write_text("{}\n")
    r = run_analyze(out, res, stamp=False)
    assert r.returncode != 0 and "checksum mismatch" in r.stderr + r.stdout
    print("ok  tampered run file refused")
    # README A11.5: no merge manifest -> refused; manifest not marking the data complete -> refused
    write(out, "inject_q7_a_clean.jsonl", recs_for("q7", "a_clean", H.conditions()["a_clean"], N))
    (out / "merge_manifest.json").unlink()
    r = run_analyze(out, res, stamp=False)
    assert r.returncode != 0 and "merged complete data" in r.stderr + r.stdout
    write_merge_manifest(out, {"complete": False})
    r = run_analyze(out, res, stamp=False)
    assert r.returncode != 0 and "does not mark the data complete" in r.stderr + r.stdout
    # README A11.1: two engine signatures within one model -> refused
    e1 = {"backend": "vllm", "version": "0.26.0", "engine_kwargs": {"disable_custom_all_reduce": True, "enforce_eager": True}}
    e2 = {**e1, "engine_kwargs": {"disable_custom_all_reduce": True}}
    recs = recs_for("q7", "a_clean", H.conditions()["a_clean"], N)
    write(out, "inject_q7_a_clean.jsonl", [r | {"engine": e1 if r["sample"] < 200 else e2} for r in recs])
    r = run_analyze(out, res)
    assert r.returncode != 0 and "mixed engine settings within a model" in r.stderr + r.stdout
    for f in sorted(out.glob("inject_q7_*.jsonl")):                # every q7 record with the same signature -> accepted
        write(out, f.name, [json.loads(l) | {"engine": e1} for l in open(f, encoding="utf-8")])
    r = run_analyze(out, res)
    assert r.returncode == 0, r.stderr[-2000:]
    print("ok  A11: analysis refuses unmerged / incomplete data and mixed engine signatures within a model")
print("all analysis tests passed")
