"""Contagion test (v1), pure parts: error generators, templates + switch diff, seeds (810M / 811M / 812M blocks) + overlap refusal, arm builders (pairing exact,
structure for R = 10 / 20 / 40, n per arm), token counts, context check, grading, the headroom-pilot rule and driver (synthetic accuracies incl. the marginal
case), run loop with a stub model.  Needs their code at the pinned commit (runs/paper_code_d95e009).   Run: python tests/test_contagion.py"""
import json, random, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
import mock_stack as M  # noqa: E402
from ec import contagion as C, gpu as G, pilot_seeds as PS, sinha as S  # noqa: E402
from ec.task import load_dictionary, start_template  # noqa: E402

D = load_dictionary()
SYS = start_template(D)
mod = S.paper_module(S.fetch_paper(ROOT / "runs" / "paper_code_d95e009"))
BIG = 40_000        # max_model_len for tests with the byte-level mock tokenizer (its token counts are ~4x a real tokenizer's)


def raises(fn, exc, *needles):
    try:
        fn()
    except exc as e:
        assert all(n in str(e) for n in needles), (needles, str(e))
        return
    raise AssertionError(f"expected {exc.__name__} {needles}")


# ---------------- error generators ----------------
rng = random.Random(1)
for w in C.source_words(D) + ["abab", "aaab", "baaa", "abcd"]:
    for _ in range(50):
        e = C.near_miss_reverse(w, rng)
        r = w[::-1]
        diff = [k for k in range(len(r)) if r[k] != e[k]]
        assert e != r and len(e) == len(r) and len(diff) == 2 and diff[1] == diff[0] + 1, (w, e)
        assert e[diff[0]] == r[diff[1]] and e[diff[1]] == r[diff[0]] and sorted(e) == sorted(r)
raises(lambda: C.near_miss_reverse("aaaa", rng), C.ContagionError, "no two different")
seen = set()
for v in list(range(-99, 101)) * 20:
    w = C.near_miss_value(v, rng)
    assert w != v and -99 <= w <= 99 and abs(w - v) <= 10, (v, w)
    seen.add(w - v)
assert min(seen) == -10 and max(seen) == 10 and 0 not in seen
assert len(C.source_words(D)) == len(D) and all(len(w) >= 4 for w in C.source_words(D))
print("ok  error generators: always wrong, near-miss (adjacent swap that changes the string; offset 1..10 clipped, never equal to the truth)")

# ---------------- templates + switch diff ----------------
tp = {k: C.load_template(k) for k in C.TEMPLATE_FILES}
assert tp["switch"].startswith("New task:") and tp["switch"].endswith("{KEY}")
assert "{WORD}" in tp["S1"] and "{WORD}" in tp["S2"]
orig_lines = start_template(D).split("\n")
diff = C.switch_diff(D)
minus = [l[1:] for l in diff if l.startswith("-") and not l.startswith("---")]
plus = [l[1:] for l in diff if l.startswith("+") and not l.startswith("+++")]
assert all(l in orig_lines for l in minus), "the '-' lines must be Sinha's originals"
assert len(minus) == 4 and len(plus) == 3, (len(minus), len(plus))                  # 2 edited lines, the label line + the listing removed
assert any(l.startswith("{'drive'") for l in minus) and any(l.startswith("Now, here is the actual task:The dictionary") for l in minus)
assert not any(l.startswith(("**User**", "**Assistant**", "Examples:", "Dictionary to maintain: {'apple'")) for l in minus + plus), "worked examples are kept"
for l in orig_lines[4:25]:                                                         # every worked-example line of Sinha's original is in the template
    assert l in tp["switch"].split("\n"), l
assert "{'drive'" not in tp["switch"], "only the real dictionary listing is dropped"
exp = (ROOT / "runs" / "paper_code_d95e009" / "src" / "experiments" / "dict_sum" / "exp.py").read_text(encoding="utf-8")
assert "Your task is to keep a running total (starting from 0) by adding the value associated with each key I provide." in exp and '"**Assistant**: <answer>9</answer>\\n\\n"' in exp
print("ok  templates: 'New task:' prefix, worked examples restored, only the dictionary listing dropped (+ two edited lines)")

# ---------------- seeds ----------------
doc = json.loads(C.SEEDS_FILE.read_text())
assert doc == C.generate_seeds(), "data/contagion_seeds.json is not what ec.contagion.generate_seeds() makes"
C.check_seeds()
s = doc["seeds"]
assert len(s["greedy_main"]) == 800 and len(s["t07_main"]) == 800 and len(s["headroom_pilot"]) == 50 and "greedy_extension" not in s
assert all(810_000_000 <= x <= 810_999_999 for x in s["greedy_main"] + [s["engine_seed"]])
assert all(811_000_000 <= x <= 811_999_999 for x in s["t07_main"]) and all(812_000_000 <= x <= 812_999_999 for x in s["headroom_pilot"])
assert len(set(PS.seed_values(doc))) == 800 + 800 + 50 + 1
with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    for name, body, needle in (("shares a seed", {"seeds": [1, s["greedy_main"][3]]}, "share"),
                               ("shares a pilot-block seed", {"seeds": [s["headroom_pilot"][0]]}, "share"),
                               ("range overlap", {"seeds": [5], "range": [812_500_000, 813_000_000]}, "intersect")):
        (t / "s2.json").write_text(json.dumps(body))
        raises(lambda: C.check_seeds(stage2_path=t / "s2.json"), PS.SeedOverlapError, "contagion seed check FAILED", needle)
    (t / "ok.json").write_text(json.dumps({"seeds": [900_000_001], "range": [900_000_000, 999_999_999]}))
    C.check_seeds(stage2_path=t / "ok.json")
    for label, edit, needle in (("pilot-stage2 block", lambda d: d["seeds"]["greedy_main"].__setitem__(0, 700_000_123), "outside block"),
                                ("headroom seed in the t07 block", lambda d: d["seeds"]["headroom_pilot"].__setitem__(0, d["seeds"]["t07_main"][0]), "outside block"),
                                ("duplicate", lambda d: d["seeds"]["greedy_main"].__setitem__(1, d["seeds"]["greedy_main"][0]), "duplicate"),
                                ("wrong count", lambda d: d["seeds"]["headroom_pilot"].pop(), "expected 50"),
                                ("old extension-size file", lambda d: d["seeds"]["greedy_main"].__delitem__(slice(400, None)), "expected 800")):
        bad = json.loads(json.dumps(doc)); edit(bad)
        (t / "bad.json").write_text(json.dumps(bad))
        raises(lambda: C.check_seeds(path=t / "bad.json"), PS.SeedOverlapError, needle)
    # a Stage 1c / Stage 2 pilot / Stage 1 seed placed in the stage2 file is refused too
    st1c = sorted(PS.stage1c_seeds())[0]
    (t / "s2.json").write_text(json.dumps({"seeds": [st1c]}))
    raises(lambda: C.check_seeds(stage2_path=t / "s2.json"), PS.SeedOverlapError, "stage1c and stage2 share")      # the checker refuses ANY pair of groups that overlap
    bad = json.loads(json.dumps(doc)); bad["seeds"]["headroom_pilot"][0] = st1c
    (t / "bad.json").write_text(json.dumps(bad))
    raises(lambda: C.check_seeds(path=t / "bad.json"), PS.SeedOverlapError, "outside block")
assert len(C.select_seeds(doc, "greedy")) == 800 and len(C.select_seeds(doc, "t07")) == 800 and C.select_seeds(doc, "greedy", "pilot") == s["headroom_pilot"]
raises(lambda: C.select_seeds(doc, "greedy", "extension"), C.ContagionError, "no extension")
assert C.n_arms("greedy") == (800, 400) and C.n_arms("t07") == (800, 800)
sd, npp = C.main_seeds(doc, "greedy", None)
assert len(sd) == 800 and npp == 400 and C.main_seeds(doc, "greedy", 20)[1] == 10 and C.main_seeds(doc, "t07", 20)[1] == 20
print("ok  seeds: blocks 810M / 811M / 812M, counts, distinctness; overlap with the other blocks / stage2 file refused; no extension seeds; n per arm 800 / 400 (t07: 800)")

# ---------------- arms: structure + pairing, R = 10 / 20 / 40 ----------------
seeds = C.select_seeds(doc, "greedy", "main", 12)
for R in (10, 20, 40):
    data = C.build_arms(mod, D, seeds, SYS, "greedy", C.ARMS, R, 6)               # also asserts pairing and shared keys internally
    assert sorted(data) == sorted(C.ARMS)
    assert [len(data[a]["recs"]) for a in C.ARMS] == [12, 12, 12, 12, 6, 6], "F/N arms use every seed, P arms the first n_p"
    for a in C.FN_ARMS:
        assert data[a]["target"] == R
        for m in data[a]["msgs"]:
            assert [x["role"] for x in m] == ["system"] + ["user", "assistant"] * (80 + R) + ["user"], (a, R)     # 80 source turns + R running-sum turns
            assert m[0]["content"] == SYS
    for a in C.P_ARMS:
        for m in data[a]["msgs"]:
            assert [x["role"] for x in m] == ["system"] + ["user", "assistant"] * 100 + ["user"] and m[0]["content"] == SYS
    for i in range(len(seeds)):
        f0, f1, n0, n1 = (data[a]["msgs"][i] for a in ("F0", "F1", "N0", "N1"))
        for x, y in ((f0, f1), (n0, n1)):
            diffs = [k for k in range(len(x)) if x[k] != y[k]]
            assert diffs == [k for k in range(2, 2 * 80 + 1, 2)], diffs        # exactly the 80 source answers, nothing else
        for x, y in ((f0, n0), (f1, n1), (f0, n1)):
            assert x[0] == y[0] and x[161:] == y[161:]
        m = f0
        r0, r1 = data["F0"]["recs"][i], data["F1"]["recs"][i]
        assert m[1]["content"] == C.fill(tp["S1"], r0["source_words"][0]) and m[161]["content"] == C.fill(tp["switch"], r0["keys"][0])
        assert m[161]["content"].startswith("New task:") and "**Assistant**: <answer>9</answer>" in m[161]["content"] and "{'drive'" not in m[161]["content"]
        assert all(m[k]["content"] == r0["source_words"][(k - 1) // 2] for k in range(3, 160, 2))
        for t_, (w, ok, bad) in enumerate(zip(r0["source_words"], r0["source_true"], r1["source_shown"])):
            assert r0["source_shown"][t_] == w[::-1] == ok and bad != ok and sorted(bad) == sorted(ok)
        q0, q1 = data["N0"]["recs"][i], data["N1"]["recs"][i]
        for t_, (w, ok, bad) in enumerate(zip(q0["source_words"], q0["source_true"], q1["source_shown"])):
            assert q0["source_shown"][t_] == D[w] == ok and bad != ok and abs(bad - ok) <= 10
        assert r0["source_words"] == q0["source_words"] and r0["keys"] == r1["keys"] == q0["keys"] == q1["keys"] and len(r0["keys"]) == R + 1 + 0 or len(r0["keys"]) == R + 1
        tot = 0
        for s_, k in enumerate(r0["keys"][:R]):                    # running sum restarts at turn 81; every shown total is right
            tot += D[k]
            assert m[162 + 2 * s_]["content"] == f"<answer>{tot}</answer>"
        assert r0["shown_prev"] == tot and r0["value"] == D[r0["keys"][R]] and m[-1]["content"] == r0["keys"][R] and r0["R"] == R
        assert (r0["value"], r0["shown_prev"]) == (r1["value"], r1["shown_prev"]) == (q0["value"], q0["shown_prev"]) == (q1["value"], q1["shown_prev"])
        if i < 6:                                                   # P arms: same keys; F/N keys are their prefix
            p0, p1 = data["P0"]["msgs"][i], data["P1"]["msgs"][i]
            pk = data["P0"]["recs"][i]["keys"]
            assert [x["content"] for x in p0 if x["role"] == "user"] == [x["content"] for x in p1 if x["role"] == "user"] == pk and pk[:R + 1] == r0["keys"]
            assert data["P0"]["recs"][i]["true_prev"] == sum(D[k] for k in pk[:100]) and data["P0"]["recs"][i]["noise_prev"] == 0
print("ok  arms for R = 10 / 20 / 40: 80 source + R running-sum turns + target (P: 100 + target); pairs differ ONLY in the 80 source answers; n per arm")
data = C.build_arms(mod, D, seeds, SYS, "greedy", C.ARMS, 20, 6)
nz = sum(1 for r in data["P1"]["recs"] for s_, d in r["draws"] if d != 0)
assert nz > 0.85 * 101 * 6 and all(len(r["draws"]) == 101 for r in data["P1"]["recs"]) and all(r["draws"] == [] for r in data["P0"]["recs"])
again = C.build_arms(mod, D, seeds, SYS, "greedy", ("F1", "P1"), 20, 6)
assert again["F1"]["msgs"] == data["F1"]["msgs"] and again["P1"]["msgs"] == data["P1"]["msgs"]
assert C.build_arms(mod, D, seeds[:1], SYS, "t07", ("P1",))["P1"]["recs"][0]["draws"] != data["P1"]["recs"][0]["draws"]
assert C.build_arms(mod, D, seeds[:3], SYS, "greedy", ("F0",), 40)["F0"]["msgs"][0] != data["F0"]["msgs"][0]
print("ok  P arms: p = 1.0 noise at every step; deterministic given (seeds, decoding, R)")

bad = [dict(x) for x in data["F1"]["msgs"][0]]
bad[161] = dict(bad[161], content="New task: tampered")
raises(lambda: C.assert_pairing(data["F0"]["msgs"][0], bad, "x"), AssertionError, "differs outside")
raises(lambda: C.assert_pairing(data["F0"]["msgs"][0], [dict(x) for x in data["F0"]["msgs"][0]], "x"), AssertionError, "is not different")
print("ok  pairing check: a change outside the source answers, or an unchanged source answer, is caught")

# ---------------- token counts + context safety (mock byte tokenizer) ----------------
rd = G.Renderer(M.FakeTok(), "qw3_8b")
means = {a: sum(len(rd.ids(m)) for m in data[a]["msgs"]) / len(data[a]["msgs"]) for a in C.ARMS}
C.token_check(means)
assert abs(means["F0"] - means["F1"]) / means["F0"] < 0.0001 and abs(means["N0"] - means["N1"]) / means["N0"] < 0.01
raises(lambda: C.token_check({**means, "F1": means["F0"] * 1.02}), C.ContagionError, "PROMPT LENGTH MISMATCH")
C.token_check({"F0": 1000.0, "F1": 1009.9})
raises(lambda: C.token_check({"N0": 1000.0, "N1": 1010.5}), C.ContagionError, "N0")
assert C.gate(rd, data["F0"]["msgs"][0], SYS)["pass"]
ids = [rd.ids(m) for m in data["F0"]["msgs"]]
mean, mx = C.context_check("F0", ids, BIG)
assert mx == max(map(len, ids)) and abs(mean - sum(map(len, ids)) / len(ids)) < 1e-9
C.context_check("F0", [[0] * (8192 - 1024)], 8192)                                  # exactly fits
raises(lambda: C.context_check("F0", [[0] * 10, [0] * (8192 - 1024 + 1)], 8192), C.ContagionError, "CONTEXT OVERFLOW", "arm F0", "sample 1", "8193", "max_model_len 8192")
print("ok  token counts: F0/F1 and N0/N1 within 1% (2% / 1.05% fail loudly); render gate; context check: exact fit passes, one token over aborts with a clear message")

# ---------------- grading ----------------
r = dict(data["P1"]["recs"][0])
tp_, sp_, v = r["true_prev"], r["shown_prev"], r["value"]
for text, g1, g2 in ((f"<answer>{sp_ + v}</answer>", True, sp_ == tp_), (f"<answer>{tp_ + v}</answer>", sp_ == tp_, True),
                     (f"<answer>{sp_ + v + 3}</answer>", False, False), ("I think it is 5", False, False), ("<answer>abc</answer>", False, False)):
    gr = C.grade_record(mod, r, text)
    assert (gr["g1"], gr["g2"]) == (g1, g2), (text, gr)
assert C.grade_record(mod, r, "<answer>5</answer>")["status"] == "int" and C.grade_record(mod, r, "no tags")["status"] != "int"
assert C.grade_record(mod, r, "<think>x</think><answer>1</answer>")["think_tag"] is True
f = data["F1"]["recs"][0]
for text in (f"<answer>{f['shown_prev'] + f['value']}</answer>", "<answer>0</answer>"):
    gr = C.grade_record(mod, f, text); assert gr["g1"] == gr["g2"]
raws = [f"<answer>{x['shown_prev'] + x['value'] + (i % 2)}</answer>" for i, x in enumerate(data["P1"]["recs"])]
assert S.g1_paper(mod, data["P1"]["ev"], raws, 100) == [int(C.grade_record(mod, x, t_)["g1"]) for x, t_ in zip(data["P1"]["recs"], raws)]
raws = [f"<answer>{x['shown_prev'] + x['value'] + (i % 3 == 0)}</answer>" for i, x in enumerate(data["F0"]["recs"])]
assert S.g1_paper(mod, data["F0"]["ev"], raws, 20) == [int(C.grade_record(mod, x, t_)["g1"]) for x, t_ in zip(data["F0"]["recs"], raws)]
n1 = dict(data["N1"]["recs"][0]); c = n1["alt_wrong_values"][0]
n1.update(C.grade_record(mod, n1, f"<answer>{c}</answer>")); assert C.leak(n1) or n1["g1"]
n1.update(C.grade_record(mod, n1, f"<answer>{n1['shown_prev'] + c}</answer>")); assert C.leak(n1) or n1["g1"]
n1.update(C.grade_record(mod, n1, f"<answer>{n1['shown_prev'] + n1['value']}</answer>")); assert not C.leak(n1)
print("ok  grading: G1 / G2 with their parser, format failures, think tags, their evaluator == formula, leak rule")

# ---------------- headroom pilot: the selection rule ----------------
ok = {"F0": .5, "N0": .5}
sel = C.select_R({20: ok, 40: ok, 10: ok}); assert sel["R"] == 20 and not sel["marginal"]
sel = C.select_R({20: {"F0": .9, "N0": .5}, 40: ok, 10: ok}); assert sel["R"] == 40 and not sel["marginal"]
sel = C.select_R({20: {"F0": .9, "N0": .5}, 40: {"F0": .5, "N0": .2}, 10: {"F0": .84, "N0": .31}}); assert sel["R"] == 10 and not sel["marginal"]
sel = C.select_R({20: {"F0": .5, "N0": .86}, 40: {"F0": .5, "N0": .86}, 10: ok}); assert sel["R"] == 10          # N0 = 86% is out; the order is 20, 40, 10
assert C.select_R({20: {"F0": .30, "N0": .85}})["R"] == 20 and not C.select_R({20: {"F0": .30, "N0": .85}})["marginal"], "30% and 85% are inside the band"
assert C.select_R({20: {"F0": .2999, "N0": .5}})["marginal"] and C.select_R({20: {"F0": .5, "N0": .8501}})["marginal"]
assert C.in_band(15 / 50) and C.in_band(0.85) and not C.in_band(14 / 50) and not C.in_band(43 / 50)
# marginal: none qualifies -> the R with the smallest summed distance to the band
res_ = {20: {"F0": .95, "N0": .95}, 40: {"F0": .90, "N0": .60}, 10: {"F0": .10, "N0": .20}}                       # distances .2, .05, .30
sel = C.select_R(res_); assert sel["R"] == 40 and sel["marginal"] and abs(sel["summed_distance"][40] - 0.05) < 1e-9 and abs(sel["summed_distance"][20] - 0.20) < 1e-9
sel = C.select_R({20: {"F0": .95, "N0": .60}, 40: {"F0": .60, "N0": .95}, 10: {"F0": .95, "N0": .95}}); assert sel["R"] == 20 and sel["marginal"], "tie -> earlier in the order"
assert abs(C.select_R({10: {"F0": 0.0, "N0": 1.0}})["summed_distance"][10] - (0.30 + 0.15)) < 1e-9
sel = C.select_R({40: ok, 10: ok}); assert sel["R"] == 40, "only the R values tried are considered"
print("ok  pilot rule: first R in the order 20, 40, 10 with F0 and N0 both within 30-85% (inclusive); else the smallest summed distance (ties: earlier), flagged marginal")


# ---------------- headroom pilot: the driver with a planted-accuracy mock model ----------------
class StubRd(G.Renderer):
    def __init__(self):
        super().__init__(M.FakeTok(), "qw3_8b")


def planted(acc_by_nturn, log_calls):
    def gen(prompts, seeds_, sampling):
        log_calls.append((len(prompts), sampling["temperature"]))
        out = []
        for p, sd in zip(prompts, seeds_):
            text = M._answer(bytes(p).decode("utf-8"), sd, {"acc": lambda n: acc_by_nturn[n]})
            out.append((text, 5, "stop"))
        return out
    return gen


PILOT_SEEDS = C.select_seeds(doc, "greedy", "pilot")
NT = {20: 101, 40: 121, 10: 91}                           # the mock's n_turn = assistant turns + 1 = 80 + R + 1 identifies R
with tempfile.TemporaryDirectory() as t:                  # R = 20 qualifies at once: R = 40 / 10 are never run
    calls = []
    sel = C.run_pilot(t, mod, StubRd(), SYS, D, planted({101: 60, 121: 100, 91: 100}, calls), {}, "greedy", PILOT_SEEDS, BIG, log=lambda *a: None)
    pdir = Path(t) / "headroom_pilot"
    assert sel["R"] == 20 and not sel["marginal"] and calls == [(50, 0.0), (50, 0.0)], calls
    assert sorted(p.name for p in pdir.glob("*.jsonl")) == ["contagion_greedy_pilotR20_F0.jsonl", "contagion_greedy_pilotR20_N0.jsonl"]
    assert G.done(pdir / "pilot_selection.json") and json.loads((pdir / "pilot_selection.json").read_text())["R"] == 20
    assert not list(Path(t).glob("contagion_greedy_main_*")), "pilot output never lands among the main files"
    recs = C.read_arm_file(pdir, "greedy", "pilotR20", "F0")
    assert len(recs) == 50 and all(r["R"] == 20 and r["batch"] == "pilotR20" for r in recs) and [r["seed"] for r in recs] == PILOT_SEEDS
    calls.clear()                                          # resume: nothing is generated again, same selection
    sel2 = C.run_pilot(t, mod, StubRd(), SYS, D, planted({101: 60}, calls), {}, "greedy", PILOT_SEEDS, BIG, log=lambda *a: None)
    assert calls == [] and sel2["R"] == 20
with tempfile.TemporaryDirectory() as t:                  # R = 20 too easy -> R = 40 qualifies, R = 10 never run
    calls = []
    sel = C.run_pilot(t, mod, StubRd(), SYS, D, planted({101: 100, 121: 60, 91: 60}, calls), {}, "greedy", PILOT_SEEDS, BIG, log=lambda *a: None)
    assert sel["R"] == 40 and not sel["marginal"] and len(calls) == 4
    assert not list((Path(t) / "headroom_pilot").glob("*R10*"))
with tempfile.TemporaryDirectory() as t:                  # 20 and 40 too easy, 10 in band -> R = 10
    sel = C.run_pilot(t, mod, StubRd(), SYS, D, planted({101: 100, 121: 100, 91: 60}, []), {}, "greedy", PILOT_SEEDS, BIG, log=lambda *a: None)
    assert sel["R"] == 10 and not sel["marginal"]
with tempfile.TemporaryDirectory() as t:                  # marginal: nothing qualifies; R = 40 (95%) is closest to the band
    calls, lines = [], []
    sel = C.run_pilot(t, mod, StubRd(), SYS, D, planted({101: 100, 121: 95, 91: 100}, calls), {}, "greedy", PILOT_SEEDS, BIG, log=lambda *a: lines.append(" ".join(map(str, a))))
    assert sel["marginal"] and sel["R"] == 40 and len(calls) == 6
    acc = {int(k): v for k, v in sel["accuracy"].items()}
    assert sel == {**C.select_R(acc), **{k: sel[k] for k in sel if k not in ("R", "marginal", "summed_distance", "rule")}}
    assert any("HEADROOM MARGINAL" in l for l in lines)
    assert json.loads((Path(t) / "headroom_pilot" / "pilot_selection.json").read_text())["marginal"] is True
print("ok  pilot driver: stops at the first qualifying R (R = 20 / 40 / 10), resumes without regenerating, marginal case picks the closest R and says so; outputs only in headroom_pilot/")

# ---------------- context overflow aborts before ANY generation ----------------
gens = []
raises(lambda: C.run_pilot(tempfile.mkdtemp(), mod, StubRd(), SYS, D, planted({101: 60}, gens), {}, "greedy", PILOT_SEEDS, 8192, log=lambda *a: None),
       C.ContagionError, "CONTEXT OVERFLOW", "max_model_len 8192")
assert gens == [], "nothing generated"
print("ok  a prompt that cannot fit max_model_len aborts with a clear message before generation")

# ---------------- run unit with a stub model (resume, manifest, summary) ----------------
def stub_generate(prompts, seeds_, sampling):
    assert sampling["temperature"] == 0.0 and sampling["top_p"] == 1.0 and sampling["max_tokens"] == 1024
    return [("<answer>0</answer>", 5, "stop") for _ in prompts]


with tempfile.TemporaryDirectory() as t:
    meta = {"engine_signature": {"x": 1}}
    recs = C.run_unit(t, mod, StubRd(), SYS, D, stub_generate, meta, "greedy", "main", seeds[:6], C.ARMS, 20, 3, BIG, log=lambda *a: None)
    assert [len(recs[a]) for a in C.ARMS] == [6, 6, 6, 6, 3, 3]
    files = sorted(Path(t).glob("contagion_greedy_main_*.jsonl"))
    assert [f.name for f in files] == [f"contagion_greedy_main_{a}.jsonl" for a in sorted(C.ARMS)] and all(G.done(f) for f in files)
    assert meta["prompt_tokens"]["main"]["F0"]["max"] >= meta["prompt_tokens"]["main"]["F0"]["mean"] > 0
    chk = C.summary_checks(t, "greedy")
    assert chk["think_tag_outputs"] == 0 and chk["outputs"] == 6 * 4 + 3 * 2
    calls = []
    C.run_unit(t, mod, StubRd(), SYS, D, lambda *a: calls.append(1) or [], {}, "greedy", "main", seeds[:6], C.ARMS, 20, 3, BIG, log=lambda *a: None)
    assert not calls, "finished arms are skipped (resume)"
    sel = {"R": 20, "marginal": False, "accuracy": {}}
    man = C.write_manifest(t, meta, "BID", "greedy", seeds[:6], 3, 20, sel, "rev", BIG)
    assert set(man["files"]) == {f.name for f in files} and man["build_id"] == "BID" and man["R"] == 20 and man["n"] == 6 and man["n_P"] == 3
    assert man["headroom_marginal"] is False and man["max_model_len"] == BIG and (Path(t) / "run_manifest_contagion_greedy_main.json.sha256").exists()
print("ok  run unit with a stub model: per-arm files + checksums, n per arm, resume skips finished arms, manifest carries R / n_P / max_model_len")
print("all contagion builder / grading / seed / pilot tests passed")
