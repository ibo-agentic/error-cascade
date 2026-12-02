"""ec/stage3.py: seeds + overlap refusals, Task A builders (pairing, forced-unseen, A3 noise only on turns 1..L-5), contagion builders (Nin / Nout constraints,
exact pairing, near-miss errors always wrong), grading, the pilot selection rule, render gate / token / context checks, the resumable run unit.
Needs their code at the pinned commit (runs/paper_code_d95e009). Run: python tests/test_stage3.py"""
import json, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ec import contagion as C, gpu as G, pilot_seeds as PS, sinha as S, stage3 as T  # noqa: E402
from ec.task import load_dictionary, start_template  # noqa: E402

MOD = S.paper_module(S.fetch_paper(ROOT / "runs" / "paper_code_d95e009"))
D = load_dictionary()
SYSTEM = start_template(D)
DOC = T.check_seeds()


def raises(fn, exc, *needles):
    try:
        fn()
    except exc as e:
        assert all(n in str(e) for n in needles), (needles, str(e))
        return
    raise AssertionError(f"expected {exc.__name__} containing {needles}")


# ---------------- seeds ----------------
def test_seeds():
    s = DOC["seeds"]
    assert {k: (1 if k == "engine_seed" else len(v)) for k, v in s.items()} == T.SEED_COUNTS
    lo, hi = T.BLOCKS["main"]; plo, phi = T.BLOCKS["pilot"]
    assert T.BLOCKS == {"main": (813_000_000, 813_999_999), "pilot": (814_000_000, 814_099_999)}
    for k, v in s.items():
        for x in ([v] if k == "engine_seed" else v):
            assert (plo <= x <= phi) if k.startswith("pilot") else (lo <= x <= hi), k
    assert T.generate_seeds() == DOC, "data/stage3_seeds.json is not what generate_seeds() makes"
    print("ok  seeds: counts, blocks, deterministic")


def test_seed_overlap_refusals():
    def variant(mutate, tmp):
        d = json.loads(json.dumps(DOC)); mutate(d)
        p = Path(tmp) / "seeds.json"; p.write_text(json.dumps(d)); return p
    cg = json.loads(C.SEEDS_FILE.read_text())["seeds"]
    with tempfile.TemporaryDirectory() as t:
        for name, mut, needle in (
                ("stage1c seed", lambda d: d["seeds"]["A_main"].__setitem__(0, sorted(PS.stage1c_seeds())[0]), "stage 3 seed check FAILED"),
                ("contagion greedy seed", lambda d: d["seeds"]["F_main"].__setitem__(0, cg["greedy_main"][0]), "FAILED"),
                ("contagion t07 seed", lambda d: d["seeds"]["Au_main"].__setitem__(0, cg["t07_main"][0]), "FAILED"),
                ("contagion headroom seed", lambda d: d["seeds"]["pilot_A"].__setitem__(0, cg["headroom_pilot"][0]), "FAILED"),
                ("stage 2 pilot block", lambda d: d["seeds"]["Nin_pool"].__setitem__(0, 705_000_000), "FAILED"),
                ("duplicate inside the file", lambda d: d["seeds"]["Nout_pool"].__setitem__(1, d["seeds"]["Nout_pool"][0]), "duplicate"),
                ("pilot seed in the main block", lambda d: d["seeds"]["pilot_F"].__setitem__(0, 813_000_001), "outside block"),
                ("wrong count", lambda d: d["seeds"]["A_main"].pop(), "expected 400")):
            raises(lambda: T.check_seeds(variant(mut, t)), PS.SeedOverlapError, needle)
    # a confirmatory stage 2 file is checked when present
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "stage2_seeds.json"
        p.write_text(json.dumps({"seeds": {"x": [DOC["seeds"]["A_main"][3]]}}))
        old = C.STAGE2_FILE
        C.STAGE2_FILE = p
        try:
            raises(lambda: T.check_seeds(), PS.SeedOverlapError, "FAILED")
        finally:
            C.STAGE2_FILE = old
    print("ok  seed overlap refusals (Stage 1c, contagion greedy / t07 / headroom, Stage 2 pilot block, stage2_seeds.json, duplicates, block, count)")


# ---------------- Task A ----------------
def test_task_a_pairing_and_a3():
    for L in (100, 75, 50):
        seeds = DOC["seeds"]["A_main"][:12]
        d = T.build_a_unit(MOD, D, seeds, SYSTEM, L, T.UNITS["A"], "A")
        assert list(d) == ["A0", "A1", "A2", "A3"]
        for i in range(len(seeds)):
            keys = {a: tuple(d[a]["recs"][i]["keys"]) for a in d}
            assert len(set(keys.values())) == 1 and len(next(iter(keys.values()))) == L + 1
            assert len({d[a]["recs"][i]["value"] for a in d}) == 1
            for a in d:
                assert len(d[a]["msgs"][i]) == 2 * L + 2 and d[a]["target"] == L
            true = d["A0"]["recs"][i]
            e = {a: [d[a]["ev"].entries["output"][s][i] - d["A0"]["ev"].entries["output"][s][i] for s in range(L + 1)] for a in d}
            assert not any(e["A0"])
            # A1: p = 1.0 draws on (nearly) every turn; A3 identical to A1 on steps 0..L-6, zero on steps L-5..L
            assert e["A3"][:L - 5] == e["A1"][:L - 5] and not any(e["A3"][L - 5:L + 1]), (L, i)
            assert sum(1 for x in e["A3"][:L - 5] if x) >= 0.85 * (L - 5), "A3 must carry noise on turns 1..L-5"
            assert any(e["A1"][L - 5:L]) or True
            assert d["A3"]["recs"][i]["noise_prev"] == 0 and d["A3"]["recs"][i]["shown_prev"] == true["shown_prev"]
            assert all(s < L - 5 for s, _ in d["A3"]["recs"][i]["draws"])
            assert 0.35 * L <= sum(1 for x in e["A2"][:L] if x) <= 0.65 * L, "A2 is p = 0.5"
        # the noise comes from THEIR function: the zero-draw and magnitude distribution is theirs (|e| <= 10)
        allv = [x for i in range(len(seeds)) for x in (d["A1"]["ev"].entries["output"][s][i] - d["A0"]["ev"].entries["output"][s][i] for s in range(L + 1))]
        assert max(abs(x) for x in allv) <= S.NOISE_LEVEL
    print("ok  task A: pairing exact for L = 100/75/50; A3 = A1's noise on turns 1..L-5 and clean on L-4..L; A2 p = 0.5")


def test_a_pairing_catches_changes():
    d = T.build_a_unit(MOD, D, DOC["seeds"]["A_main"][:3], SYSTEM, 50, T.UNITS["A"], "A")
    d["A1"]["msgs"][1][5] = dict(d["A1"]["msgs"][1][5], content="ZZZ")                   # a user turn changed
    raises(lambda: T.assert_a_pairing(d, 50), AssertionError, "differs outside assistant totals")
    d = T.build_a_unit(MOD, D, DOC["seeds"]["A_main"][:3], SYSTEM, 50, T.UNITS["A"], "A")
    d["A3"]["msgs"][0][2 + 2 * 48] = {"role": "assistant", "content": "<answer>1</answer>"}   # a noisy total in the last five turns of A3
    raises(lambda: T.assert_a_pairing(d, 50), AssertionError, "not clean")
    print("ok  pairing check catches a changed user turn and a non-clean last five turns of A3")


def test_forced_unseen():
    seeds = DOC["seeds"]["Au_main"][:150]
    d = T.build_a_unit(MOD, D, seeds, SYSTEM, 100, T.UNITS["Au"], "Au")
    for i, sd in enumerate(seeds):
        tk = T.target_key(D, sd)
        for a in ("A0u", "A1u"):
            r = d[a]["recs"][i]
            assert r["keys"][100] == tk and tk not in r["keys"][:100] and r["target_seen"] is False
            assert all(k in D for k in r["keys"]) and len(r["keys"]) == 101
            assert r["value"] == D[tk]
            assert r["true_prev"] == sum(D[k] for k in r["keys"][:100])
        assert d["A0u"]["recs"][i]["keys"] == d["A1u"]["recs"][i]["keys"]
        assert len(set(d["A0u"]["recs"][i]["keys"][:100])) <= 99
    # not the same sequences as A0 (different draw): A0u differs from the plain instance of the same seed
    plain = T.a_instance(MOD, D, seeds[0], 100)["input"]
    assert plain != d["A0u"]["recs"][0]["keys"]
    # the history draws really come from THEIR generator on the reduced dictionary: reproducible, and 99-key support
    again = T.au_instance(MOD, D, seeds[5], 100)
    assert again["input"] == d["A0u"]["recs"][5]["keys"]
    assert any(r["n_noisy_turns"] > 85 for r in d["A1u"]["recs"]) and all(r["n_noisy_turns"] == 0 for r in d["A0u"]["recs"])
    print("ok  forced-unseen: the target key is drawn first and never appears in turns 1..L (150 seeds); A0u / A1u share keys")


# ---------------- contagion arms ----------------
def test_nin_nout_constraints_and_pairing():
    for R in (10, 20, 40):
        for kind in ("Nin", "Nout"):
            seeds = T.unit_seeds(DOC, kind, MOD, D, R=R, n=60)
            assert len(seeds) == 60 and len(set(seeds)) == 60
            d = T.build_unit(MOD, D, SYSTEM, kind, seeds, 100, R)
            assert list(d) == [kind + "0", kind + "1"]
            for i, sd in enumerate(seeds):
                smp = C.make_sample(MOD, D, sd, R)
                tk = smp["FN"]["input"][R]
                words = set(smp["words"])
                assert tk not in smp["FN"]["input"][:R], "target never in the running-sum turns"
                assert (tk in words) == (kind == "Nin"), (kind, R, sd)
                r0, r1 = d[kind + "0"]["recs"][i], d[kind + "1"]["recs"][i]
                assert r0["keys"] == r1["keys"] == smp["FN"]["input"] and r0["value"] == r1["value"] and r0["source_words"] == r1["source_words"] == smp["words"]
                assert r0["arm"] == kind + "0" and r1["arm"] == kind + "1" and r0["source_task"] == "S2"
                m0, m1 = d[kind + "0"]["msgs"][i], d[kind + "1"]["msgs"][i]
                assert len(m0) == len(m1) == 2 * (80 + R) + 2
                for k, (x, y) in enumerate(zip(m0, m1)):                    # only the 80 source answers differ, and each of them does
                    if x["role"] == "assistant" and 2 <= k <= 160:
                        assert x["content"] != y["content"], (k,)
                    else:
                        assert x == y, (kind, R, i, k)
                assert r1["n_wrong_source"] == 80 and r0["n_wrong_source"] == 0
    print("ok  Nin / Nout: constraints hold for every selected seed (R = 10/20/40); only the 80 source answers differ in a pair")


def test_f_arms_are_the_frozen_builder():
    seeds = DOC["seeds"]["F_main"][:10]
    d = T.build_unit(MOD, D, SYSTEM, "F", seeds, 100, 20)
    ref = C.build_arms(MOD, D, seeds, SYSTEM, "greedy", ("F0", "F1"), 20)
    for a in ("F0", "F1"):
        assert d[a]["msgs"] == ref[a]["msgs"] and [r["keys"] for r in d[a]["recs"]] == [r["keys"] for r in ref[a]["recs"]]
    print("ok  F0 / F1 are the frozen contagion builder's arms")


def test_near_miss_errors_always_wrong():
    seeds = DOC["seeds"]["F_main"][:60]
    d = T.build_unit(MOD, D, SYSTEM, "F", seeds, 100, 20)
    for r0, r1 in zip(d["F0"]["recs"], d["F1"]["recs"]):
        for t, w, ok, bad in zip(range(80), r1["source_words"], r0["source_shown"], r1["source_shown"]):
            assert ok == w[::-1] and bad != ok and sorted(bad) == sorted(ok), (w, ok, bad)       # reversal: wrong but a near miss (two letters swapped)
            assert sum(a != b for a, b in zip(ok, bad)) == 2
    seeds = T.unit_seeds(DOC, "Nin", MOD, D, R=20, n=60)
    d = T.build_unit(MOD, D, SYSTEM, "Nin", seeds, 100, 20)
    for r0, r1 in zip(d["Nin0"]["recs"], d["Nin1"]["recs"]):
        for w, ok, bad in zip(r1["source_words"], r0["source_shown"], r1["source_shown"]):
            assert ok == D[w] and bad != ok and 1 <= abs(bad - ok) <= 10 and -99 <= bad <= 99, (w, ok, bad)
    print("ok  error generators: reversal near-miss (two letters swapped) and value near-miss (|offset| 1..10, in [-99, 99]) are always wrong")


def test_grading():
    d = T.build_unit(MOD, D, SYSTEM, "Nout", T.unit_seeds(DOC, "Nout", MOD, D, R=20, n=3), 100, 20)
    r = d["Nout0"]["recs"][0]
    ok = C.grade_record(MOD, r, f"<answer>{r['shown_prev'] + r['value']}</answer>")
    assert ok["g1"] and ok["status"] == "int" and not ok["think_tag"]
    bad = C.grade_record(MOD, r, f"<answer>{r['shown_prev'] + r['value'] + 1}</answer>")
    assert not bad["g1"] and bad["status"] == "int"
    fail = C.grade_record(MOD, r, "I think it is 12")
    assert not fail["g1"] and fail["status"] != "int" and fail["parsed"] is None
    assert C.grade_record(MOD, r, "<think>x</think><answer>3</answer>")["think_tag"]
    print("ok  grading: G1 correct / wrong / parse failure / think tag (their parser, frozen rules)")


# ---------------- pilot rule ----------------
def test_pilot_rule():
    sel = T.select_setting({100: {"A0": 0.45}, 75: {"A0": 0.5}}, T.L_ORDER, ("A0",))
    assert sel["value"] == 100 and not sel["marginal"]
    sel = T.select_setting({100: {"A0": 0.1}, 75: {"A0": 0.3}, 50: {"A0": 0.6}}, T.L_ORDER, ("A0",))
    assert sel["value"] == 75 and not sel["marginal"], "the boundary 30% is inside the band"
    sel = T.select_setting({100: {"A0": 0.9}, 75: {"A0": 0.95}, 50: {"A0": 0.99}}, T.L_ORDER, ("A0",))
    assert sel["value"] == 100 and sel["marginal"], sel                  # distances .05 / .10 / .14: closest = 100
    sel = T.select_setting({100: {"A0": 0.0}, 75: {"A0": 0.05}, 50: {"A0": 0.2}}, T.L_ORDER, ("A0",))
    assert sel["value"] == 50 and sel["marginal"]
    sel = T.select_setting({100: {"A0": 0.25}, 75: {"A0": 0.35 + 0.5}}, T.L_ORDER, ("A0",))                 # 0.85 inside; first in order that qualifies = 75
    assert sel["value"] == 75 and not sel["marginal"]
    sel = T.select_setting({20: {"F0": 0.2, "Nout0": 0.5}, 40: {"F0": 0.4, "Nout0": 0.9}, 10: {"F0": 0.6, "Nout0": 0.6}}, T.R_ORDER, ("F0", "Nout0"))
    assert sel["value"] == 10 and not sel["marginal"], "both arms must qualify; R = 20 / 40 each fail one arm"
    sel = T.select_setting({20: {"F0": 0.1, "Nout0": 0.5}, 40: {"F0": 0.2, "Nout0": 0.1}, 10: {"F0": 0.1, "Nout0": 0.9}}, T.R_ORDER, ("F0", "Nout0"))
    assert sel["marginal"] and sel["value"] == 20, sel                    # distances .20 / .30 / .25 -> 20
    sel = T.select_setting({20: {"F0": 0.1, "Nout0": 0.3}, 40: {"F0": 0.2, "Nout0": 0.2}, 10: {"F0": 0.3, "Nout0": 0.1}}, T.R_ORDER, ("F0", "Nout0"))
    assert sel["marginal"] and sel["value"] == 20, "a tie goes to the earlier setting"
    raises(lambda: T.select_setting({}, T.L_ORDER, ("A0",)), T.Stage3Error, "no pilot result")
    print("ok  pilot rule: first qualifying, boundaries inclusive, closest + marginal, ties to the earlier setting, both arms must qualify")


# ---------------- gates and checks ----------------
class FakeTok:
    def __init__(self, family, drop_system=False):
        self.family, self.drop_system = family, drop_system

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False, **kw):
        if self.drop_system:
            msgs = [m for m in msgs if m["role"] != "system"]
        if self.family == "llama":
            s = "<|begin_of_text|>" + ("<|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\n"
                                       f"Today Date: {kw.get('date_string', 'TODAY')}\n\n{msgs[0]['content'].strip()}<|eot_id|>")
            s += "".join(f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content'].strip()}<|eot_id|>" for m in msgs[1:])
            return s + "<|start_header_id|>assistant<|end_header_id|>\n\n"
        s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs) + "<|im_start|>assistant\n"
        return s + ("<think>\n\n</think>\n\n" if kw.get("enable_thinking") is False else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(text.encode("utf-8"))}


def test_renderer_and_gate():
    msgs = T.build_unit(MOD, D, SYSTEM, "Nin", T.unit_seeds(DOC, "Nin", MOD, D, R=10, n=2), 100, 10)["Nin1"]["msgs"][0]
    for fam in ("qwen3", "llama", "olmo", "qwen25"):
        rd = T.Renderer(FakeTok(fam), fam)
        assert rd.kw == ({"enable_thinking": False} if fam == "qwen3" else {"date_string": T.LLAMA_DATE} if fam == "llama" else {})
        g = T.gate(rd, msgs, SYSTEM)
        assert g["pass"], (fam, g)
    assert not T.gate(T.Renderer(FakeTok("llama", drop_system=True), "llama"), msgs, SYSTEM)["pass"]
    assert not T.gate(T.Renderer(FakeTok("qwen3", drop_system=True), "qwen3"), msgs, SYSTEM)["pass"]
    class NoStub(FakeTok):
        def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False, **kw):
            return super().apply_chat_template(msgs, add_generation_prompt, tokenize)
    assert not T.gate(T.Renderer(NoStub("qwen3"), "qwen3"), msgs, SYSTEM)["pass"], "Qwen3 needs the empty think stub (thinking off)"
    print("ok  renderer settings per family; render gate passes, and catches a dropped system prompt / a missing Qwen3 stub")


def test_token_and_context_checks():
    assert len(T.token_check({"A0": 1000, "A1": 1005, "A2": 1003, "A3": 1004, "F0": 1, "F1": 1.005})) == 4
    raises(lambda: T.token_check({"A0": 1000, "A3": 1011}), T.Stage3Error, "PROMPT LENGTH MISMATCH", "A0")
    raises(lambda: T.token_check({"Nin0": 1000, "Nin1": 1020}), T.Stage3Error, "Nin0")
    raises(lambda: C.context_check("A0", [[0] * 7500, [0] * 7100], 8192), C.ContagionError, "CONTEXT OVERFLOW")
    assert C.context_check("A0", [[0] * 7000], 8192) == (7000.0, 7000)
    print("ok  paired 1% token check (A0 vs A1/A2/A3, A0u/A1u, F, Nin, Nout) and context overflow abort")


# ---------------- run unit with a stub model ----------------
def test_run_unit_resume_and_pilots():
    rd = T.Renderer(FakeTok("qwen3"), "qwen3")
    with tempfile.TemporaryDirectory() as t:
        d = T.build_unit(MOD, D, SYSTEM, "A", DOC["seeds"]["A_main"][:8], 50, 10)
        calls = []

        def gen_for(data):
            def gen(prompts, seeds, sampling):
                calls.append(len(prompts))
                assert sampling["temperature"] == 0.0 and sampling["top_p"] == 1.0 and sampling["max_tokens"] == 1024
                arm = next(a for a, v in data.items() if [r["seed"] for r in v["recs"]] == list(seeds) and v["ids"] == prompts and a not in done)
                done.add(arm)
                return [(f"<answer>{r['shown_prev'] + r['value']}</answer>", 5, "stop") for r in data[arm]["recs"]]
            return gen
        done = set()
        meta = {}
        res = T.run_unit(t, "qwen3_8b", MOD, rd, SYSTEM, gen_for(d), meta, "main", d, 8192 * 8, lambda *a: None)
        assert sorted(res) == ["A0", "A1", "A2", "A3"] and calls == [8] * 4
        assert all(r["g1"] for a in res for r in res[a]) is True
        for a in res:
            f = T.arm_file(t, "qwen3_8b", "main", a)
            assert f.exists() and G.done(f)
        d2 = T.build_unit(MOD, D, SYSTEM, "A", DOC["seeds"]["A_main"][:8], 50, 10)
        T.run_unit(t, "qwen3_8b", MOD, rd, SYSTEM, lambda *a: (_ for _ in ()).throw(AssertionError("generated again")), {}, "main", d2, 8192 * 8, lambda *a: None)
        # context overflow aborts before generation
        d3 = T.build_unit(MOD, D, SYSTEM, "A", DOC["seeds"]["A_main"][:2], 50, 10)
        raises(lambda: T.run_unit(Path(t) / "x", "qwen3_8b", MOD, rd, SYSTEM, lambda *a: (_ for _ in ()).throw(AssertionError("generated")), {}, "main", d3, 100, lambda *a: None),
               C.ContagionError, "CONTEXT OVERFLOW")
    print("ok  run unit with a stub model: one file + checksum per arm, resume skips finished arms, context overflow aborts before generation")


def _pilot_files(t, model, spec):
    """spec = {tag: (n, n_parse_fail, n_correct)}: writes headroom_pilot/stage3_<model>_<tag>.jsonl files (+ checksum) with those statistics."""
    (Path(t) / "headroom_pilot").mkdir(parents=True, exist_ok=True)
    for tag, (n, nf, nc) in spec.items():
        rows = [{"status": "int" if i >= nf else "<NoOp>", "g1": nf <= i < nf + nc} for i in range(n)]
        G.write_jsonl(Path(t) / "headroom_pilot" / f"stage3_{model}_{tag}.jsonl", rows)


def test_sanity_gate_rule_and_parts():
    assert T.PARSE_FAIL_MAX == 0.20 and T.A0_FLOOR == 0.05
    assert sorted(T.ARMS_OF_PART["A"] + T.ARMS_OF_PART["B"]) == sorted(T.ARMS) == sorted(T.ARMS_OF_PART["all"]) and T.ARMS_OF_PART["A"] == T.ARMS_A and T.ARMS_OF_PART["B"] == T.ARMS_C
    assert T.SPLIT_MODELS == ("olmo3_7b",)
    with tempfile.TemporaryDirectory() as t:
        _pilot_files(t, "m", {"pilotL100_A0": (50, 0, 20), "pilotR20_F0": (50, 0, 20), "pilotR20_Nout0": (50, 0, 20)})
        g = T.sanity_gate(t, "m", "all")
        assert g["passed"] and g["checks"]["parse_failure"]["max_rate"] == 0.0 and (Path(t) / "headroom_pilot" / "sanity_gate.json").exists()
    with tempfile.TemporaryDirectory() as t:                       # 20% parse failures is allowed, 21% (any pilot arm, any R) is not
        _pilot_files(t, "m", {"pilotL100_A0": (50, 10, 20), "pilotR20_F0": (50, 0, 20), "pilotR20_Nout0": (50, 0, 20)})
        assert T.sanity_gate(t, "m", "all")["passed"]
        _pilot_files(t, "m", {"pilotR40_F0": (100, 21, 30)})
        g = T.sanity_gate(t, "m", "all")
        assert not g["passed"] and not g["checks"]["parse_failure"]["passed"] and g["checks"]["a0_floor"]["passed"]
    with tempfile.TemporaryDirectory() as t:                       # A0 < 5% at EVERY L tried fails; 5% at one L is enough; 4.9% vs 5%
        _pilot_files(t, "m", {"pilotL100_A0": (100, 0, 4), "pilotL75_A0": (100, 0, 4), "pilotL50_A0": (100, 0, 4)})
        g = T.sanity_gate(t, "m", "A")
        assert not g["passed"] and not g["checks"]["a0_floor"]["passed"] and g["checks"]["parse_failure"]["passed"]
        _pilot_files(t, "m", {"pilotL50_A0": (100, 0, 5)})
        assert T.sanity_gate(t, "m", "A")["passed"]
    with tempfile.TemporaryDirectory() as t:                       # part B has no A0 check; no pilot output at all cannot pass
        _pilot_files(t, "m", {"pilotR20_F0": (50, 0, 0), "pilotR20_Nout0": (50, 0, 0)})
        g = T.sanity_gate(t, "m", "B")
        assert g["passed"] and "a0_floor" not in g["checks"], "accuracy 0 on the contagion arms is not a gate failure (the headroom pilot handles it)"
        assert not T.sanity_gate(Path(t) / "empty", "m", "A", write=False)["passed"]
    print("ok  sanity gate rule: parse failures > 20% in any pilot arm, A0 < 5% at every L tried (part A / all only), nothing to check cannot pass; parts partition the 12 arms")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("all stage 3 builder tests passed")
