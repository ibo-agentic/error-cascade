"""ec/stage4.py: template, grid walk, corruption (never the true position, transient, shared offsets), pairing across arms (exact), G1 / G2 on hand-made cases, the parse rule,
seeds + overlap refusals, the pilot rule (replace, no marginal), sanity gate, context guard, render gate, the resumable run unit with a stub model.
Needs their code at the pinned commit (runs/paper_code_d95e009) for the source words. Run: python tests/test_stage4.py"""
import argparse, hashlib, json, re, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis"))
from ec import contagion as C, gpu as G, pilot_seeds as PS, sinha as S, stage3 as T3, stage4 as T  # noqa: E402
from ec.task import load_dictionary  # noqa: E402

MOD = S.paper_module(S.fetch_paper(ROOT / "runs" / "paper_code_d95e009"))
D = load_dictionary()
DOC = T.check_seeds()


def raises(fn, exc, *needles):
    try:
        fn()
    except exc as e:
        assert all(n in str(e) for n in needles), (needles, str(e))
        return
    raise AssertionError(f"expected {exc.__name__} containing {needles}")


# ---------------- template ----------------
def test_template_sections_and_examples():
    secs = T.load_sections()
    assert set(secs) == {"GRID", "BOTH", "EXAMPLES_K1", "EXAMPLES_K2", "EXAMPLES_K3", "NEW_TASK"} and secs["NEW_TASK"] == "New task:"
    for K in (1, 2, 3):                                           # every worked example of the system prompt is arithmetically correct
        ex = secs[f"EXAMPLES_K{K}"]
        pairs = re.findall(r"\*\*User\*\*: (Move .*?)\n\*\*Assistant\*\*: <answer>(-?\d+), (-?\d+)</answer>", ex)
        assert len(pairs) == 6 and ex.startswith("Start: (0, 0)")
        pos = (0, 0)
        for text, x, y in pairs:
            moves = [(d, int(n)) for n, d in re.findall(r"(\d+) (north|east|south|west)", text)]
            assert len(moves) == K and text == T.move_text(moves), (K, text)
            pos = T.apply_moves(pos, moves)
            assert pos == (int(x), int(y)), (K, text, pos, x, y)
    for kind in ("GRID", "BOTH"):
        for K in (1, 2, 3):
            s = T.system_prompt(kind, K)
            assert "{EXAMPLES}" not in s and s.endswith("\n\n") and secs[f"EXAMPLES_K{K}"] in s and "<answer>x, y</answer>" in s
    assert "spelled backwards" in T.system_prompt("BOTH", 2) and "spelled backwards" not in T.system_prompt("GRID", 2)
    assert "New task" not in T.system_prompt("BOTH", 2) and "dictionary" not in T.system_prompt("BOTH", 2).lower(), "no lookup, no marker text in the system prompt"
    # the system prompt of the four F arms is identical; the W arms use the grid-only prompt
    f = T.build_f_unit(MOD, D, DOC["seeds"]["F_main"][:2], 2, 10)
    assert len({m[0]["content"] for d in f.values() for m in d["msgs"]}) == 1 and f["FM0"]["msgs"][0][0]["content"] == T.system_prompt("BOTH", 2)
    w = T.build_w_unit(DOC["seeds"]["W_main"][:2], 2, 50)
    assert w["W0"]["msgs"][0][0]["content"] == T.system_prompt("GRID", 2)
    raises(lambda: T.load_sections(ROOT / "data" / "contagion_S1_template.txt"), Exception)
    print("ok  template: sections, 18 worked examples verified arithmetically, both system prompts, identical system prompt in the four F arms")


# ---------------- grid walk ----------------
def test_moves_and_walk():
    assert T.move_text([("north", 3), ("west", 2)]) == "Move 3 north, then 2 west." and T.move_text([("east", 9)]) == "Move 9 east."
    assert T.apply_moves((0, 0), [("north", 3), ("west", 2)]) == (-2, 3) and T.apply_moves((5, 5), [("south", 9), ("east", 1)]) == (6, -4)
    for K in (1, 2, 3):
        for seed in DOC["seeds"]["W_main"][:20]:
            for t in (1, 50, 101):
                m = T.turn_moves(seed, t, K)
                assert len(m) == K and all(d in T.DIR_NAMES and 1 <= n <= 9 for d, n in m)
                assert T.turn_moves(seed, t, K) == m and T.turn_moves(seed, t, 3)[:K] == m, "deterministic; K = 1 is a prefix of K = 2 and 3"
    true, moves = T.walk(DOC["seeds"]["W_main"][0], 2, 10)
    pos = (0, 0)
    for t in range(10):
        pos = T.apply_moves(pos, moves[t])
        assert pos == true[t]
    assert T.walk(DOC["seeds"]["W_main"][0], 2, 5)[0] == true[:5], "the first turns do not depend on the horizon"
    print("ok  moves: K moves of 1..9 steps in four directions, deterministic, independent of L; positions are the cumulative sums from (0, 0)")


def test_corruption_never_true_and_transient():
    seeds = DOC["seeds"]["W_main"][:60]
    L = 100
    for seed in seeds:
        for t in range(1, L + 1):
            e = T.offset(seed, t)
            assert e != (0, 0) and (e[0] == 0) != (e[1] == 0) and max(abs(e[0]), abs(e[1])) <= 5 and 1 <= max(abs(e[0]), abs(e[1])), (seed, t, e)
            assert T.offset(seed, t) == e, "deterministic"
    seen = {T.offset(s, t) for s in seeds for t in range(1, 41)}
    assert len(seen) == 20, f"all 20 offsets (2 coordinates x 10 non-zero values in +-1..5) occur: {len(seen)}"
    w = T.build_w_unit(seeds, 2, L)
    for i, seed in enumerate(seeds):
        true, moves = T.walk(seed, 2, L + 1)
        for arm in ("W1", "W3"):
            msgs = w[arm]["msgs"][i]
            for t in range(1, L + 1):
                shown = tuple(int(v) for v in re.findall(r"-?\d+", msgs[2 * t]["content"]))
                if t in T.corrupted_turns(arm, L):
                    assert shown != true[t - 1], "a corrupted turn never shows the true position"
                    e = T.offset(seed, t)
                    assert shown == (true[t - 1][0] + e[0], true[t - 1][1] + e[1])
                else:
                    assert shown == true[t - 1]
        # transient: the user moves are the same in every arm, and the position shown after a corrupted turn t is true_t + e_t only (no memory of e_{t-1})
        m1 = w["W1"]["msgs"][i]
        for t in range(2, L + 1):
            s_prev = tuple(int(v) for v in re.findall(r"-?\d+", m1[2 * (t - 1)]["content"]))
            s_now = tuple(int(v) for v in re.findall(r"-?\d+", m1[2 * t]["content"]))
            e_prev, e_now = T.offset(seed, t - 1), T.offset(seed, t)
            true_step = T.apply_moves(true[t - 2], moves[t - 1])
            assert s_now == (true_step[0] + e_now[0], true_step[1] + e_now[1]), "the corruption does not persist into the next turn"
        r = w["W1"]["recs"][i]
        assert r["shown_prev"] != r["true_prev"] and r["shown_prev"] == [true[L - 1][0] + T.offset(seed, L)[0], true[L - 1][1] + T.offset(seed, L)[1]]
    assert list(T.corrupted_turns("W0", 100)) == [] and list(T.corrupted_turns("W1", 100)) == list(range(1, 101)) and list(T.corrupted_turns("W3", 100)) == list(range(1, 96))
    assert all(len(w[a]["recs"][0]["offsets"]) == n for a, n in (("W0", 0), ("W1", 100), ("W3", 95)))
    print("ok  corruption: non-zero +-1..5 on one coordinate (all 20 offsets occur), never the true position, transient (no offset persists), W1 turns 1..L, W3 turns 1..L-5")


def test_last_offset_is_the_last_corruption_seen():
    seeds = DOC["seeds"]["W_main"][:12]
    d = T.build_w_unit(seeds, 2, 100)
    for i, seed in enumerate(seeds):
        assert d["W0"]["recs"][i]["last_offset"] == [0, 0]
        assert d["W1"]["recs"][i]["last_offset"] == list(T.offset(seed, 100)), "W1: the corruption of turn L"
        assert d["W3"]["recs"][i]["last_offset"] == list(T.offset(seed, 95)), "W3: the corruption of turn L-5 (the last of turns 1..L-5)"
    print("ok  last_offset: W1 = the offset of turn L, W3 = the offset of turn L-5, W0 = none")


def test_pairing_exact_w():
    for K, L in T.SETTINGS_W:
        seeds = DOC["seeds"]["W_main"][:15]
        d = T.build_w_unit(seeds, K, L)
        for i in range(len(seeds)):
            assert len({tuple(map(tuple, d[a]["recs"][i]["target_moves"])) for a in d}) == 1 and len({tuple(d[a]["recs"][i]["true_prev"]) for a in d}) == 1
            for a in d:
                m = d[a]["msgs"][i]
                assert len(m) == 2 * L + 2 and [x["role"] for x in m] == ["system"] + ["user", "assistant"] * L + ["user"]
            users = {a: [x["content"] for x in d[a]["msgs"][i] if x["role"] == "user"] for a in d}
            assert users["W0"] == users["W1"] == users["W3"], "W0, W1, W3 share the moves per seed"
            a0, a1, a3 = ({a: [x["content"] for x in d[a]["msgs"][i] if x["role"] == "assistant"] for a in d}[k] for k in ("W0", "W1", "W3"))
            assert a3[:L - 5] == a1[:L - 5] and a3[L - 5:] == a0[L - 5:] and a1[L - 5:] != a0[L - 5:] and all(x != y for x, y in zip(a1, a0))
    d = T.build_w_unit(DOC["seeds"]["W_main"][:3], 2, 50)
    d["W1"]["msgs"][1][3] = dict(d["W1"]["msgs"][1][3], content="Move 1 north.")
    raises(lambda: T.assert_w_pairing(d, 50), AssertionError, "differs outside the shown positions")
    d = T.build_w_unit(DOC["seeds"]["W_main"][:3], 2, 50)
    d["W3"]["msgs"][0][2 + 2 * 48] = {"role": "assistant", "content": "<answer>99, 99</answer>"}
    raises(lambda: T.assert_w_pairing(d, 50), AssertionError, "not clean")
    print("ok  W arms: moves identical per seed, W3 = W1 on turns 1..L-5 and = W0 on L-4..L, for all five (K, L) settings; the pairing check catches changes")


def test_pairing_exact_f():
    for K, R in ((2, 40), (1, 10), (3, 20)):
        seeds = DOC["seeds"]["F_main"][:10]
        d = T.build_f_unit(MOD, D, seeds, K, R)
        marker = T.new_task_marker()
        for i, seed in enumerate(seeds):
            for a in d:
                m = d[a]["msgs"][i]
                assert len(m) == 2 * (80 + R) + 2
                first_grid = m[2 * 80 + 1]["content"]
                assert first_grid.startswith(marker + " ") == a.startswith("FM")
                assert sum(marker in x["content"] for x in m) == (1 if a.startswith("FM") else 0), "the marker occurs exactly once in FM arms and never in FU arms"
                assert marker not in m[0]["content"]
            diff = lambda a, b: [k for k, (x, y) in enumerate(zip(d[a]["msgs"][i], d[b]["msgs"][i])) if x != y]     # noqa: E731
            assert diff("FM0", "FU0") == [161] and diff("FM1", "FU1") == [161], "FM and FU differ ONLY at the first grid turn (the 'New task:' text)"
            assert diff("FM0", "FM1") == list(range(2, 161, 2)) and diff("FU0", "FU1") == list(range(2, 161, 2)), "0 / 1 differ ONLY in the 80 source answers, each of them"
            r = {a: d[a]["recs"][i] for a in d}
            assert len({tuple(r[a]["source_words"]) for a in r}) == 1 and len({str(r[a]["target_moves"]) for a in r}) == 1 and len({str(r[a]["shown_prev"]) for a in r}) == 1
            assert all(x["shown_prev"] == x["true_prev"] for x in r.values()), "grid history is clean in all four arms: G1 = G2"
            true, moves = T.walk(seed, K, R + 1)
            assert r["FM0"]["true_prev"] == list(true[R - 1]) and r["FM0"]["target_moves"] == [list(x) for x in moves[R]]
    d = T.build_f_unit(MOD, D, DOC["seeds"]["F_main"][:2], 2, 10)
    d["FU0"]["msgs"][0][161] = dict(d["FU0"]["msgs"][0][161], content="New task: " + d["FU0"]["msgs"][0][161]["content"])
    raises(lambda: T.assert_f_pairing(d, 10), AssertionError, "marker text")
    d = T.build_f_unit(MOD, D, DOC["seeds"]["F_main"][:2], 2, 10)
    d["FM1"]["msgs"][0][5] = dict(d["FM1"]["msgs"][0][5], content="x")
    raises(lambda: T.assert_f_pairing(d, 10), AssertionError)
    print("ok  F arms: FM and FU differ only at the first grid turn, 0 and 1 only in the 80 source answers, grid history clean, marker exactly once in FM / never in FU")


def test_source_task_is_the_frozen_one():
    seeds = DOC["seeds"]["F_main"][:25]
    d = T.build_f_unit(MOD, D, seeds, 2, 20)
    for i, seed in enumerate(seeds):
        smp = C.make_sample(MOD, D, seed, 20)
        r0, r1 = d["FM0"]["recs"][i], d["FM1"]["recs"][i]
        assert r0["source_words"] == smp["words"] and r0["source_shown"] == smp["S1_ok"] and r1["source_shown"] == smp["S1_bad"]
        for w, ok, bad in zip(r1["source_words"], r0["source_shown"], r1["source_shown"]):
            assert ok == w[::-1] and bad != ok and sum(a != b for a, b in zip(ok, bad)) == 2 and sorted(ok) == sorted(bad), "near-miss: two adjacent letters swapped, always wrong"
            assert any(ok[j] == bad[j + 1] and ok[j + 1] == bad[j] for j in range(len(ok) - 1))
    print("ok  the 80 source words and the wrong reversals are the frozen contagion source task (two adjacent letters swapped, always wrong)")


# ---------------- grading and parsing ----------------
def test_grading_g1_vs_g2():
    rec = {"shown_prev": [3, -2], "true_prev": [5, -2], "target_moves": [["north", 3], ["west", 2]]}      # the history showed (3, -2); the truth was (5, -2)
    g = T.grade(rec, (1, 1))                      # shown + moves = (3-2, -2+3) = (1, 1);   true + moves = (5-2, 1) = (3, 1)
    assert g["g1"] and not g["g2"] and g["parsed"] == [1, 1] and g["status"] == "ok"
    g = T.grade(rec, (3, 1))
    assert g["g2"] and not g["g1"]
    g = T.grade({**rec, "shown_prev": [5, -2]}, (3, 1))
    assert g["g1"] and g["g2"], "clean history: G1 = G2"
    g = T.grade(rec, (2, 2))
    assert not g["g1"] and not g["g2"]
    for bad in (T.NOOP, T.INVALID):
        g = T.grade(rec, bad)
        assert not g["g1"] and not g["g2"] and g["parsed"] is None and g["status"] == bad
    g = T.grade({"shown_prev": [0, 0], "true_prev": [0, 0], "target_moves": [["south", 4]]}, (0, -4))
    assert g["g1"] and g["g2"]
    r = T.grade_record(rec, "<think>x</think><answer>1, 1</answer>")
    assert r["think_tag"] and r["g1"]
    print("ok  grading: G1 against the shown position, G2 against the true one, clean history gives G1 = G2, parse failures are errors")


def test_parse_rule_edge_cases():
    P = T.parse
    # valid: two integers (optional leading '-'), a comma with any spaces around it, optionally ONE matched pair of parentheses, outer whitespace stripped
    assert P("<answer>3, -2</answer>") == (3, -2) and P("<answer>-12,7</answer>") == (-12, 7) and P("<answer> 0 ,  0 </answer>") == (0, 0)
    assert P("<answer>(3, 4)</answer>") == (3, 4) and P("<answer>(-1, 2)</answer>") == (-1, 2) and P("<answer> (3,4) </answer>") == (3, 4) and P("<answer>( 3 , -4 )</answer>") == (3, -4)
    assert P("  \n<answer>10, 20</answer> trailing text") == (10, 20) and P("blah <answer>1, 2</answer> <answer>9, 9</answer>") == (1, 2), "the FIRST answer tag"
    assert P("<answer>\n4, 5\n</answer>") == (4, 5) and P("<answer>007, -08</answer>") == (7, -8) and P("<answer>\n(4, 5)\n</answer>") == (4, 5)
    for text in ("no tag at all", "", "<answer>3, 4", "3, 4</answer>", "answer: 3, 4"):
        assert P(text) == T.NOOP, text
    invalid = {
        "plus sign": ("<answer>+3, 4</answer>", "<answer>3, +4</answer>", "<answer>(+3, 4)</answer>"),
        "decimals": ("<answer>3.5, 4</answer>", "<answer>3, 4.0</answer>", "<answer>(3.5, 4)</answer>"),
        "unmatched parentheses": ("<answer>(3, 4</answer>", "<answer>3, 4)</answer>", "<answer>)3, 4(</answer>", "<answer>(3, (4)</answer>"),
        "more than one pair of parentheses": ("<answer>((3, 4))</answer>", "<answer>(3), (4)</answer>", "<answer>(3, 4)(5, 6)</answer>"),
        "extra numbers": ("<answer>3, 4, 5</answer>", "<answer>(3, 4, 5)</answer>", "<answer>3, 4 5</answer>"),
        "one number": ("<answer>3</answer>", "<answer>(3)</answer>", "<answer>3,</answer>", "<answer>, 4</answer>"),
        "words": ("<answer>x, y</answer>", "<answer>3, 4 east</answer>", "<answer>position 3, 4</answer>", "<answer>(3, 4) east</answer>", "<answer>three, four</answer>", "<answer>x=3, y=4</answer>"),
        "other separators / brackets / signs / empty": ("<answer>3 4</answer>", "<answer>3; 4</answer>", "<answer>3,, 4</answer>", "<answer>[3, 4]</answer>", "<answer>\u22123, 4</answer>", "<answer></answer>", "<answer>()</answer>"),
    }
    for kind, texts in invalid.items():
        for text in texts:
            assert P(text) == T.INVALID, (kind, text)
    assert P("<answer>x</answer><answer>1, 2</answer>") == T.INVALID, "the first tag decides, even if a later one is valid"
    print("ok  parse rule: two integers 'x, y' (optional '-', spaces around the comma, optionally ONE matched pair of parentheses) in the FIRST answer tag; no tag = NoOp; '+', decimals, unmatched / doubled parentheses, extra numbers, words are IncorrectFormat")


# ---------------- seeds ----------------
def test_seeds_and_overlap_refusals():
    s = DOC["seeds"]
    assert {k: (1 if k == "engine_seed" else len(v)) for k, v in s.items()} == T.SEED_COUNTS
    assert T.BLOCKS == {"main": (815_000_000, 815_999_999), "pilot": (816_000_000, 816_099_999)} and T.generate_seeds() == DOC
    for k, v in s.items():
        for x in ([v] if k == "engine_seed" else v):
            lo, hi = T.BLOCKS[T.SEED_BLOCK[k]]
            assert lo <= x <= hi, k
    def variant(mutate, tmp):
        d = json.loads(json.dumps(DOC)); mutate(d)
        p = Path(tmp) / "seeds.json"; p.write_text(json.dumps(d)); return p
    cg = json.loads(C.SEEDS_FILE.read_text())["seeds"]
    s3 = json.loads(T.STAGE3_SEEDS.read_text())["seeds"]
    with tempfile.TemporaryDirectory() as t:
        for name, mut, needle in (
                ("stage1c seed", lambda d: d["seeds"]["W_main"].__setitem__(0, sorted(PS.stage1c_seeds())[0]), "FAILED"),
                ("stage1 seed", lambda d: d["seeds"]["W_main"].__setitem__(1, sorted(PS.stage1_seeds())[0]), "FAILED"),
                ("contagion greedy seed", lambda d: d["seeds"]["F_main"].__setitem__(0, cg["greedy_main"][0]), "FAILED"),
                ("contagion headroom seed", lambda d: d["seeds"]["pilot_W"].__setitem__(0, cg["headroom_pilot"][0]), "FAILED"),
                ("stage 3 main seed", lambda d: d["seeds"]["F_main"].__setitem__(2, s3["A_main"][0]), "FAILED"),
                ("stage 3 pilot seed", lambda d: d["seeds"]["pilot_F"].__setitem__(0, s3["pilot_A"][0]), "FAILED"),
                ("stage 3 block", lambda d: d["seeds"]["W_main"].__setitem__(3, 813_500_000), "outside block"),
                ("stage 2 pilot block", lambda d: d["seeds"]["W_main"].__setitem__(4, 705_000_000), "outside block"),
                ("pilot seed in the main block", lambda d: d["seeds"]["pilot_W"].__setitem__(0, 815_000_001), "outside block"),
                ("duplicate inside the file", lambda d: d["seeds"]["F_main"].__setitem__(1, d["seeds"]["F_main"][0]), "duplicate"),
                ("wrong count", lambda d: d["seeds"]["W_main"].pop(), "expected 400")):
            raises(lambda: T.check_seeds(variant(mut, t)), PS.SeedOverlapError, needle)
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "stage2_seeds.json"
        p.write_text(json.dumps({"seeds": {"x": [DOC["seeds"]["W_main"][3]]}}))
        old = C.STAGE2_FILE
        C.STAGE2_FILE = p
        try:
            raises(lambda: T.check_seeds(), PS.SeedOverlapError, "FAILED")
        finally:
            C.STAGE2_FILE = old
    print("ok  seeds: counts, blocks 815M / 816M, deterministic; overlap refusals (Stage 1, 1c, contagion, Stage 3 main + pilot, Stage 2 pilot block, stage2_seeds.json, duplicates, counts)")


# ---------------- pilot rule, replace, sanity gate ----------------
def _pilot_files(t, model, spec):
    (Path(t) / "headroom_pilot").mkdir(parents=True, exist_ok=True)
    for tag, (n, nf) in spec.items():
        G.write_jsonl(Path(t) / "headroom_pilot" / f"stage4_{model}_{tag}.jsonl", [{"status": "ok" if i >= nf else "<NoOp>", "g1": True} for i in range(n)])


def test_sanity_gate():
    assert T.PARSE_FAIL_MAX == 0.20
    with tempfile.TemporaryDirectory() as t:
        _pilot_files(t, "m", {"pilotWK2_L100_W0": (50, 10), "pilotR40_FM0": (50, 0)})
        g = T.sanity_gate(t, "m")
        assert g["passed"] and g["max_rate"] == 0.2 and (Path(t) / "headroom_pilot" / "sanity_gate.json").exists(), "exactly 20% is allowed"
        _pilot_files(t, "m", {"pilotR20_FM0": (100, 21)})
        g = T.sanity_gate(t, "m")
        assert not g["passed"] and g["max_rate"] == 0.21 and "pilotR20_FM0" in g["rate_by_pilot_arm"], "21% in any pilot arm trips it"
    assert not T.sanity_gate(Path(tempfile.gettempdir()) / "stage4_no_such_dir", "m", write=False)["passed"], "no pilot output cannot pass"
    print("ok  sanity gate: parse failures > 20% in any pilot arm stop the run (20% exactly passes; no pilot output cannot pass)")


# ---------------- checks, gate, run unit ----------------
class FakeTok:
    eos_token_id, pad_token_id = 0, 0

    def __init__(self, family, drop_system=False):
        self.family, self.drop_system = family, drop_system

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False, **kw):
        if self.drop_system:
            msgs = [m for m in msgs if m["role"] != "system"]
        if self.family == "llama":
            msgs = [dict(m) for m in msgs]
            msgs[0]["content"] = f"Today Date: {kw.get('date_string', 'TODAY')}\n\n" + msgs[0]["content"].strip()
        s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs) + "<|im_start|>assistant\n"
        return s + ("<think>\n\n</think>\n\n" if kw.get("enable_thinking") is False else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(text.encode("utf-8"))}


def test_render_gate_token_and_context_checks():
    d = T.build_f_unit(MOD, D, DOC["seeds"]["F_main"][:2], 2, 10)
    for fam in ("qwen3", "llama", "olmo", "qwen25"):
        rd = T3.Renderer(FakeTok(fam), fam)
        assert T3.gate(rd, d["FM1"]["msgs"][0], T.system_prompt("BOTH", 2))["pass"], fam
    assert not T3.gate(T3.Renderer(FakeTok("qwen3", True), "qwen3"), d["FM1"]["msgs"][0], T.system_prompt("BOTH", 2))["pass"]
    assert len(T.token_check({"W0": 1000, "W1": 1004, "W3": 1003, "FM0": 3000, "FU0": 3020, "FM1": 3001, "FU1": 3010})) == 6
    raises(lambda: T.token_check({"W0": 1000, "W1": 1011}), T.Stage4Error, "PROMPT LENGTH MISMATCH", "W0")
    raises(lambda: T.token_check({"FM0": 3000, "FU0": 3100}), T.Stage4Error, "FM0")
    raises(lambda: C.context_check("W0", [[0] * 7500, [0] * 7100], 8192), C.ContagionError, "CONTEXT OVERFLOW")
    print("ok  render gate per family, paired 1% token check (W, FM vs FU, FM / FU 0 vs 1), context overflow guard")


class GraniteTok:
    """A Granite-3.3-shaped template: with a system message ours is used as is; without one a default system text with the date is injected; thinking=True adds the think instruction."""
    def __init__(self, inject_default=False, thinking=False, date=None, move_system=False):
        self.inject_default, self.thinking, self.date, self.move_system = inject_default, thinking, date, move_system

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False, **kw):
        sysm = msgs[0]["content"]
        if self.inject_default:
            sysm = "Knowledge Cutoff Date: April 2024.\nToday's Date: December 03, 2026.\nYou are Granite, developed by IBM. You are a helpful AI assistant."
        if self.thinking or kw.get("thinking"):
            sysm += " Write your thoughts between <think></think> and write your response between <response></response> for each user query."
        if self.date:
            sysm += f" (as of {self.date})"
        rest = msgs[1:]
        head = "<|start_of_role|>system<|end_of_role|>" + sysm + "<|end_of_text|>\n"
        body = "".join(f"<|start_of_role|>{m['role']}<|end_of_role|>{m['content']}<|end_of_text|>\n" for m in rest)
        if self.move_system:                           # our system text pushed into a user message
            head = "<|start_of_role|>system<|end_of_role|>You are Granite.<|end_of_text|>\n"
            body = f"<|start_of_role|>user<|end_of_role|>{msgs[0]['content']}<|end_of_text|>\n" + body
        return head + body + "<|start_of_role|>assistant<|end_of_role|>"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(text.encode("utf-8"))}


def test_granite_render_gate():
    f = T.build_f_unit(MOD, D, DOC["seeds"]["F_main"][:1], 2, 10)
    w = T.build_w_unit(DOC["seeds"]["W_main"][:1], 2, 50)
    rd = T.Renderer(GraniteTok(), "granite")
    assert rd.kw == {"date_string": T.GRANITE_DATE} == {"date_string": T3.LLAMA_DATE}, "date_string pinned exactly as for Llama; NO thinking flag is passed"
    for msgs, sysp in ((f["FM1"]["msgs"][0], T.system_prompt("BOTH", 2)), (w["W1"]["msgs"][0], T.system_prompt("GRID", 2))):
        g = T.gate(rd, msgs, sysp)
        assert g["pass"] and all(g[k] for k in ("granite_system_in_system_role", "granite_no_default_system_text", "granite_no_think_instruction", "granite_no_date_but_the_pinned_one")), g
    msgs, sysp = f["FM1"]["msgs"][0], T.system_prompt("BOTH", 2)
    bad = {"a default Granite system text is injected": GraniteTok(inject_default=True), "a think-tag instruction appears": GraniteTok(thinking=True), "another date appears": GraniteTok(date="December 03, 2026"),
           "our system text is not in the system role": GraniteTok(move_system=True)}
    for why, tok in bad.items():
        g = T.gate(T.Renderer(tok, "granite"), msgs, sysp)
        assert not g["pass"], why
    assert T.gate(T.Renderer(GraniteTok(date="26 Jul 2024"), "granite"), msgs, sysp)["pass"] is True, "the pinned date itself is allowed"
    assert T.gate(T.Renderer(GraniteTok(date="03 Dec 2026"), "granite"), msgs, sysp)["pass"] is False
    # the gate extension is for Granite only
    assert "granite_system_in_system_role" not in T.gate(T.Renderer(FakeTok("olmo"), "olmo"), msgs, sysp)
    print("ok  Granite render gate: system text in the system role, no default Granite text, no think instruction, no date but the pinned one (each failure caught); date_string pinned like Llama, no thinking flag")


def test_run_unit_resume_and_overflow():
    rd = T3.Renderer(FakeTok("qwen3"), "qwen3")
    with tempfile.TemporaryDirectory() as t:
        d = T.build_w_unit(DOC["seeds"]["W_main"][:6], 2, 50)
        done = set()

        def gen(prompts, seeds, sampling):
            assert sampling["temperature"] == 0.0 and sampling["top_p"] == 1.0 and sampling["max_tokens"] == 1024
            arm = next(a for a, v in d.items() if v["ids"] == prompts and a not in done)
            done.add(arm)
            return [(T.answer_text(T.apply_moves(tuple(r["shown_prev"]), [tuple(m) for m in r["target_moves"]])), 7, "stop") for r in d[arm]["recs"]]
        res = T.run_unit(t, "qwen3_8b", rd, gen, {}, "main", d, 2, 8192 * 8, lambda *a: None)
        assert sorted(res) == ["W0", "W1", "W3"] and all(r["g1"] and r["status"] == "ok" for a in res for r in res[a])
        assert all(G.done(T.arm_file(t, "qwen3_8b", "main", a)) for a in res)
        d2 = T.build_w_unit(DOC["seeds"]["W_main"][:6], 2, 50)
        T.run_unit(t, "qwen3_8b", rd, lambda *a: (_ for _ in ()).throw(AssertionError("generated again")), {}, "main", d2, 2, 8192 * 8, lambda *a: None)
        d3 = T.build_w_unit(DOC["seeds"]["W_main"][:2], 2, 50)
        raises(lambda: T.run_unit(Path(t) / "x", "qwen3_8b", rd, lambda *a: (_ for _ in ()).throw(AssertionError("generated")), {}, "main", d3, 2, 100, lambda *a: None), C.ContagionError, "CONTEXT OVERFLOW")
    print("ok  run unit with a stub model: one file + checksum per arm, resume skips finished arms, context overflow aborts before generation")


# ---------------- amendment A12: context-overflow skip and resume, through run_main with a mock model ----------------
class Interrupted(RuntimeError):
    pass


class MockBackend:
    """A deterministic mock 'model': reads the rendered ChatML prompt, applies the last moves to the last shown position and is right when seed % 100 < acc. dies after `die_after` generate calls."""
    version, engine_kwargs = "0.26.0", {"disable_custom_all_reduce": True, "enforce_eager": True}

    def __init__(self, acc=60, die_after=None):
        self.acc, self.die_after, self.calls, self.prompts = acc, die_after, 0, 0

    def generate(self, prompts, seeds, sampling):
        self.calls += 1
        if self.die_after is not None and self.calls > self.die_after:
            raise Interrupted(f"killed at generate call {self.calls}")
        out = []
        for ids, sd in zip(prompts, seeds):
            self.prompts += 1
            txt = bytes(ids).decode("utf-8")
            turns = re.findall(r"<\|im_start\|>(user|assistant)\n(.*?)<\|im_end\|>\n", txt[txt.index("<|im_start|>user"):], re.S)
            asst = [c for r, c in turns if r == "assistant"]
            x, y = (int(v) for v in re.findall(r"-?\d+", asst[-1]))
            for n, d in re.findall(r"(\d+) (north|east|south|west)", turns[-1][1]):
                dx, dy = T.DIRS[d]
                x, y = x + dx * int(n), y + dy * int(n)
            t = f"<answer>{x}, {y}</answer>" if sd % 100 < self.acc else f"<answer>{x + 1}, {y}</answer>"
            out.append((t, len(t), "stop"))
        return out


def run_main_mock(out, backend, max_len=60000, n=20):
    a = argparse.Namespace(model="qwen3_8b", out=str(out), paper_dir=str(ROOT / "runs" / "paper_code_d95e009"), build_id="b" * 64, common_id="c" * 64, tp=2, n=n, max_model_len=max_len)
    started = []
    logs = []

    def factory():
        started.append(1)
        return backend
    rc = T.run_main(a, backend_factory=factory, tokenizer_factory=lambda: FakeTok("qwen3"), log=lambda *x: logs.append(" ".join(str(i) for i in x)))
    return rc, bool(started), logs


def shas(d):
    return {f.relative_to(d).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(Path(d).rglob("*")) if f.is_file()}


def test_overflow_skips_the_setting_and_does_not_crash():
    rd = T.Renderer(FakeTok("qwen3"), "qwen3")
    n = 20
    sizeW = {(K, L): T.w_fits(DOC, rd, K, L, n, n, 10 ** 9)[1] for K, L in T.SETTINGS_W}
    sizeF = {(K, R): T.f_fits(DOC, MOD, D, rd, K, R, n, n, 10 ** 9)[1] for K in (2,) for R in T.R_ORDER}
    assert sizeW[(2, 100)] > sizeW[(2, 50)] and sizeF[(2, 40)] > sizeF[(2, 20)] > sizeF[(2, 10)] and sizeF[(2, 10)] > sizeW[(2, 50)] and sizeW[(1, 100)] > sizeF[(2, 10)]
    ok, worst = T.w_fits(DOC, rd, 2, 100, n, n, sizeW[(2, 100)] - 1)
    assert not ok and worst == sizeW[(2, 100)] and T.w_fits(DOC, rd, 2, 100, n, n, sizeW[(2, 100)] + T.MAX_TOK)[0], "fit = longest prompt + 1024 <= max_model_len"
    # (1) a forced tiny limit: (2, 100), (1, 100), (3, ...) skipped; (2, 50) fits and qualifies; R = 40 and 20 skipped, R = 10 fits and qualifies; the run completes
    limit = sizeF[(2, 10)] + T.MAX_TOK + 5
    with tempfile.TemporaryDirectory() as t:
        rc, started, logs = run_main_mock(t, MockBackend(), max_len=limit)
        assert rc == 0 and started
        man = json.loads(T.manifest_path(t, "qwen3_8b").read_text())
        assert man["status"] == "complete" and (man["K"], man["L"], man["R"]) == (2, 50, 10), (man["K"], man["L"], man["R"])
        sw, sf = man["pilot_selection_W"], man["pilot_selection_F"]
        assert set(sw["skipped"]) == {"K2_L100"} and set(sw["accuracy"]) == {"K2_L50"} and sw["skipped"]["K2_L100"] == sizeW[(2, 100)]
        assert set(sf["skipped"]) == {"40", "20"} and set(sf["accuracy"]) == {"10"} and not sf["replace"]
        assert sum("SKIPPED" in l for l in logs) == 3 and any("counts as not qualifying" in l for l in logs)
        assert sorted(f.name for f in (Path(t) / "headroom_pilot").glob("*.jsonl")) == ["stage4_qwen3_8b_pilotR10_FM0.jsonl", "stage4_qwen3_8b_pilotWK2_L50_W0.jsonl"], "nothing is generated for a skipped setting"
        # the analysis re-derives the rule with the skipped settings and accepts it
        import analyze_stage4 as A
        M, recs = A.load_batch(t)
        assert A.verify_and_regrade(M, recs, MOD, registered_n=False, out=t) == []
        bad = json.loads(json.dumps(M)); bad["pilot_selection_W"]["skipped"]["K2_L100"] = 5
        assert any("would have fitted" in p for p in A.verify_pilot(t, dict(bad, max_model_len=M["max_model_len"]))) or any("differs" in p for p in A.verify_pilot(t, bad))
    # (2) the limit lets (2, 50) through but no F setting: the W pilot qualifies, every R is skipped -> REPLACE MODEL (exit 5), no crash, only the W pilot file
    with tempfile.TemporaryDirectory() as t:
        rc, started, logs = run_main_mock(t, MockBackend(), max_len=sizeW[(2, 50)] + T.MAX_TOK + 5)
        man = json.loads(T.manifest_path(t, "qwen3_8b").read_text())
        assert rc == 5 and started and man["status"] == "REPLACE_MODEL" and man["pilot_selection_F"]["replace"] is True and set(man["pilot_selection_F"]["skipped"]) == {"40", "20", "10", "80"}
        assert [f.name for f in (Path(t) / "headroom_pilot").glob("*.jsonl")] == ["stage4_qwen3_8b_pilotWK2_L50_W0.jsonl"] and not list(Path(t).glob("stage4_*_main_*.jsonl"))
        import analyze_stage4 as A
        assert A.verify_pilot(t, A.load_manifest(t)) == []
    # (3) a limit below every setting: every W setting skipped -> REPLACE MODEL (exit 5) WITHOUT loading the model and without generating anything
    with tempfile.TemporaryDirectory() as t:
        be = MockBackend()
        rc, started, logs = run_main_mock(t, be, max_len=1500)
        man = json.loads(T.manifest_path(t, "qwen3_8b").read_text())
        assert rc == 5 and not started and be.calls == 0 and man["status"] == "REPLACE_MODEL" and man["pilot_selection_W"]["replace"] is True and len(man["pilot_selection_W"]["skipped"]) == 6
        import analyze_stage4 as A
        assert A.verify_pilot(t, A.load_manifest(t)) == [], "the analysis verifies the all-skipped selection"
    # (4) a roomy limit changes nothing: no setting is skipped
    with tempfile.TemporaryDirectory() as t:
        rc, started, logs = run_main_mock(t, MockBackend(), max_len=60000)
        man = json.loads(T.manifest_path(t, "qwen3_8b").read_text())
        assert rc == 0 and man["pilot_selection_W"]["skipped"] == {} and man["pilot_selection_F"]["skipped"] == {} and (man["K"], man["L"], man["R"]) == (2, 100, 40)
    print("ok  A12 overflow: a setting that would exceed the context window is skipped as not qualifying (no generation, no crash), the pilot moves on in the frozen order; all W skipped or all R skipped -> REPLACE MODEL; the analysis re-derives it")


def test_resume_after_interruption():
    with tempfile.TemporaryDirectory() as ref, tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2, tempfile.TemporaryDirectory() as t3:
        rc, _, _ = run_main_mock(ref, MockBackend())
        assert rc == 0
        want = shas(ref)
        arm_files = [k for k in want if "main_" in k and k.endswith(".jsonl")]
        assert len(arm_files) == 7
        man = json.loads(T.manifest_path(ref, "qwen3_8b").read_text())
        # (a) killed BETWEEN the W pilot and the F pilot (call 1 = the W pilot, call 2 = the first F pilot setting never finishes)
        be = MockBackend(die_after=1)
        try:
            run_main_mock(t1, be)
        except Interrupted:
            pass
        else:
            raise AssertionError("the mock model should have been killed")
        before = shas(t1)
        assert "headroom_pilot/stage4_qwen3_8b_pilotWK2_L100_W0.jsonl" in before and "headroom_pilot/pilot_selection_W.json" in before and not any("pilotR" in k for k in before) and not any("main_" in k for k in before)
        be2 = MockBackend()
        rc, _, logs = run_main_mock(t1, be2)
        after = shas(t1)
        assert rc == 0 and all(after[k] == v for k, v in before.items() if not k.startswith("engine_")), "the finished files are byte-identical after the resume (SHA-256 unchanged)"
        assert any("already done" in l for l in logs) and be2.calls == 1 + 7, f"the finished W pilot is not generated again; the F pilot and the 7 main arms are ({be2.calls} calls)"
        assert {k: v for k, v in after.items() if not k.startswith("run_manifest") and not k.startswith("engine_")} == {k: v for k, v in want.items() if not k.startswith("run_manifest") and not k.startswith("engine_")}, \
            "after the resume the output equals an uninterrupted run, file for file"
        # (b) killed in the middle of the main run (call 1 W pilot, 2 F pilot, 3-5 W0 W1 W3, 6 FM0 done, 7 FM1 never finishes)
        be = MockBackend(die_after=6)
        try:
            run_main_mock(t2, be)
        except Interrupted:
            pass
        before = shas(t2)
        done_main = sorted(k for k in before if "main_" in k and k.endswith(".jsonl"))
        assert len(done_main) == 4 and "run_manifest_stage4_qwen3_8b_main.json" not in before
        be3 = MockBackend()
        rc, _, _ = run_main_mock(t2, be3)
        after = shas(t2)
        assert rc == 0 and be3.calls == 3 and all(after[k] == v for k, v in before.items() if not k.startswith("engine_")), "only the 3 unfinished arms are generated; finished files unchanged"
        for k in want:
            if not k.startswith("run_manifest") and not k.startswith("engine_"):
                assert after[k] == want[k], k
        # no duplicate and no missing rows, in every arm file
        M = json.loads(T.manifest_path(t2, "qwen3_8b").read_text())
        for a in T.ARMS:
            rows = [json.loads(l) for l in (Path(t2) / f"stage4_qwen3_8b_main_{a}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            seeds = [r["seed"] for r in rows]
            assert seeds == M["seeds"][T.UNIT_OF[a]] and len(set(seeds)) == len(seeds) == 20 and [r["sample"] for r in rows] == list(range(20)), a
        assert M["files"] == man["files"], "the manifest lists the same checksums as the uninterrupted run"
        # (c) restarting a COMPLETE run generates nothing and edits nothing (the manifest included, apart from nothing)
        be4 = MockBackend()
        before = shas(t2)
        rc, _, _ = run_main_mock(t2, be4)
        assert rc == 0 and be4.calls == 0 and shas(t2) == before
        # (d) killed in the middle of the W pilot of a model whose first setting does not qualify: the finished pilot setting is kept, the resumed run uses the same settings and seeds
        be = MockBackend(acc=100, die_after=1)                                 # 100% never qualifies: (2, 100) done at call 1, (2, 50) killed at call 2
        try:
            run_main_mock(t3, be)
        except Interrupted:
            pass
        before = shas(t3)
        assert sum("pilotW" in k and k.endswith(".jsonl") for k in before) == 1
        rc, _, _ = run_main_mock(t3, MockBackend(acc=100))
        after = shas(t3)
        assert rc == 5 and all(after[k] == v for k, v in before.items() if not k.startswith("engine_")) and sum("pilotW" in k and k.endswith(".jsonl") for k in after) == 6
    print("ok  A12 resume: killed between the W and F pilots, mid-main, mid-W-pilot; the restart regenerates only unfinished arms, finished files keep their SHA-256, no duplicate or missing rows, output == an uninterrupted run; a complete run restarts as a no-op")


def test_models_and_settings():
    assert T.SETTINGS_W == ((2, 100), (2, 50), (1, 100), (3, 50), (1, 50), (3, 100)) and T.R_ORDER == (40, 20, 10, 80) and T.PILOT_BAND == (0.30, 0.85) and T.N_PILOT == 100
    assert list(T.MODELS) == ["qwen3_8b", "llama31_8b", "qwen25_7b", "olmo3_7b", "granite33_8b"] and T.MAIN_MODELS == ("qwen3_8b", "llama31_8b", "qwen25_7b")
    assert T.REPLACEMENT_MODELS == ("olmo3_7b", "granite33_8b"), "replacement list, in order: Olmo-3-7B-Instruct, then Granite-3.3-8B-Instruct"
    assert T.N_UNIT == {"W": 400, "F": 600} and sum(T.N_UNIT[T.UNIT_OF[a]] for a in T.ARMS) == 3 * 400 + 4 * 600 == 3600
    assert all(T.MODELS[k] == T3.MODELS[k] for k in T.MODELS if k != "granite33_8b"), "same repos and revisions as Stage 3"
    repo, rev, fam, _ = T.MODELS["granite33_8b"]
    assert repo == "ibm-granite/granite-3.3-8b-instruct" and re.fullmatch(r"[0-9a-f]{40}", rev) and fam == "granite" and "granite33_8b" not in T.GATED
    # the pilot block holds the pilot seeds: 2 x 100 seeds in 816,000,000-816,099,999 (100,000 values)
    assert sum(len(DOC["seeds"][k]) for k in ("pilot_W", "pilot_F")) == 200 and T.BLOCKS["pilot"][1] - T.BLOCKS["pilot"][0] + 1 == 100_000
    print("ok  settings: six (K, L) settings and four R values in the amended order, pilot n = 100, 3,600 prompts per model, replacement list olmo -> granite, Stage 3's pins + Granite's")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("all stage 4 builder tests passed")
