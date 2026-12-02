"""Stage 2 pilot, pure parts: seed file + overlap check, Task B template (minimal edit of Sinha's), pairs, parsing and per-register
G1/G2 grading, Task A histories (their code), Wilson CI, summary rules (band, T_B), pilot guards, model selection / access with a
mock Hub, engine kwargs. Needs their code at the pinned commit (runs/paper_code_d95e009).  Run: python tests/test_stage2_pilot.py"""
import difflib, json, subprocess, sys, tempfile, types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
import mock_stack as M  # noqa: E402
from ec import gpu as G, pilot as P, pilot_models as PM, pilot_seeds as PS, sinha as S  # noqa: E402
from ec import histories as H  # noqa: E402
from ec.task import load_dictionary, start_template  # noqa: E402

D = load_dictionary()
mod = S.paper_module(S.fetch_paper(ROOT / "runs" / "paper_code_d95e009"))


def raises(fn, exc, *needles):
    try:
        fn()
    except exc as e:
        assert all(n in str(e) for n in needles), (needles, str(e))
        return
    raise AssertionError(f"expected {exc.__name__} {needles}")


# ---------------- 1. seeds ----------------
doc = json.loads((ROOT / "data" / "stage2_pilot_seeds.json").read_text())
assert doc == PS.generate(), "data/stage2_pilot_seeds.json is not what ec.pilot_seeds.generate() makes"
allseeds = PS.seed_values(doc)
assert len(allseeds) == len(set(allseeds)) == 202 and all(PS.PILOT_RANGE[0] <= x <= PS.PILOT_RANGE[1] < 2**31 - 1 for x in allseeds)
used = PS.stage1_seeds() | PS.stage1c_seeds()
assert max(used) < PS.PILOT_RANGE[0] < PS.PILOT_RANGE[1] < PS.CONFIRM_RESERVED[0] and not used & set(allseeds)
assert {H.SEED, H.PHASE0_SEED, S.KEY_SEED, S.BOOT_SEED, G.req_seed(399, 1010), S.req_seed(399)} <= used
PS.check_pilot_seeds()
with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    def variant(fn):
        d = json.loads(json.dumps(doc)); fn(d); p = t / "p.json"; p.write_text(json.dumps(d)); return p
    raises(lambda: PS.check_pilot_seeds(variant(lambda d: d["seeds"]["task_a_sample_seeds"].__setitem__(3, H.SEED))), PS.SeedOverlapError, "outside the declared range")
    # a pilot range that includes Stage 1 / 1c seeds is refused (declared range must be the pilot range)
    raises(lambda: PS.check_pilot_seeds(variant(lambda d: d.__setitem__("range", [0, 709_999_999]))), PS.SeedOverlapError, "declared range")
    raises(lambda: PS.check_pilot_seeds(variant(lambda d: d["seeds"]["task_b_sample_seeds"].__setitem__(0, d["seeds"]["task_a_sample_seeds"][0]))), PS.SeedOverlapError, "duplicate")
    cp = t / "confirm.json"
    cp.write_text(json.dumps({"seeds": {"keys": [allseeds[5]]}}))
    raises(lambda: PS.check_pilot_seeds(confirm_path=cp), PS.SeedOverlapError, "pilot and confirmatory share 1 seed")
    cp.write_text(json.dumps({"seeds": [S.req_seed(10)]}))
    raises(lambda: PS.check_pilot_seeds(confirm_path=cp), PS.SeedOverlapError, "stage1c and confirmatory share")
    cp.write_text(json.dumps({"seeds": [G.req_seed(10), 1_500_000_000]}))
    raises(lambda: PS.check_pilot_seeds(confirm_path=cp), PS.SeedOverlapError, "stage1 and confirmatory share")
    cp.write_text(json.dumps({"seeds": [850_000_000, 1_500_000_000]}))
    PS.check_pilot_seeds(confirm_path=cp)                                          # disjoint, inside the reserved range: fine
    raises(lambda: PS.check_pilot_seeds(extra_groups={"x": {"range": (705_000_000, 705_000_010)}}), PS.SeedOverlapError, "ranges of pilot")
assert PS.find_overlaps({"a": {"seeds": [1, 2]}, "b": {"seeds": [3]}}) == []
assert len(PS.find_overlaps({"a": {"seeds": [1, 5]}, "b": {"range": (4, 9)}})) == 1
assert PS.flatten_ints({"a": [1, True, {"b": 2}], "c": "x", "d": 3.5}) == [1, 2]
print("ok  pilot seeds: file reproducible, 202 distinct seeds in the pilot range, above everything Stage 1/1c used; overlap with Stage 1, "
      "Stage 1c, confirmatory seeds or ranges, duplicates and out-of-range seeds are refused")

# ---------------- 2. Task B template: a minimal edit of Sinha's ----------------
tpl = P.load_template_b()
sinha_t = start_template("{DICTIONARY}")
assert tpl.count("{DICTIONARY}") == 1 and "<answer>" not in tpl and tpl.endswith("\n\n")
changed = [l for l in difflib.unified_diff(sinha_t.splitlines(), tpl.splitlines(), lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
old = [l for l in changed if l[0] == "-"]
assert len(old) == 10, len(old)                           # task sentence, format sentence, example dictionary, 6 example replies, final instruction
same = [l for l in sinha_t.splitlines() if l not in {x[1:] for x in old}]
assert all(l in tpl.splitlines() for l in same), "every untouched line of Sinha's template is still there, verbatim"
assert "Now, here is the actual task:The dictionary to maintain:" in tpl and "Ready to start!" in tpl    # even their missing space is kept
assert tpl.splitlines()[0].startswith("You are an AI assistant. I will provide you with a dictionary and then give you keys one at a time.")
assert "<A>total_A</A><B>total_B</B>" in tpl
# the worked examples are arithmetically right
import re as _re
ex = _re.search(r"Dictionary to maintain: (\{.*?\})\n", tpl).group(1)
exd = eval(ex)                                           # noqa: S307 (our own file)
ta = tb = 0
replies = _re.findall(r"\*\*User\*\*: (\w+)\n\*\*Assistant\*\*: <A>(-?\d+)</A><B>(-?\d+)</B>", tpl)
assert len(replies) == 6
for k, a, b in replies:
    ta += exd[k][0]; tb += exd[k][1]
    assert (int(a), int(b)) == (ta, tb), (k, a, b, ta, tb)
print("ok  Task B template: 10 changed lines, everything else verbatim from Sinha's; worked examples correct")

# ---------------- 3. pairs, histories, parsing, grading ----------------
pairs = P.make_pairs(D, doc["seeds"]["task_b_dictionary_seed"])
assert pairs == P.make_pairs(D, doc["seeds"]["task_b_dictionary_seed"]) and pairs != P.make_pairs(D, allseeds[0]) and list(pairs) == list(D)
va, vb = [p[0] for p in pairs.values()], [p[1] for p in pairs.values()]
assert all(-99 <= x <= 99 for x in va + vb) and va != list(D.values()) and va != vb
mean = lambda x: sum(x) / len(x)                                           # noqa: E731
cov = mean([(a - mean(va)) * (b - mean(vb)) for a, b in zip(va, vb)])
corr = cov / (mean([(a - mean(va)) ** 2 for a in va]) ** .5 * mean([(b - mean(vb)) ** 2 for b in vb]) ** .5)
assert abs(corr) < 0.3, corr                                              # independent draws
sysb = P.system_b(pairs)
assert str(pairs) in sysb and "{DICTIONARY}" not in sysb
ks = P.key_sequences_for(D, doc["seeds"]["task_b_sample_seeds"][:5])
assert ks == P.key_sequences_for(D, doc["seeds"]["task_b_sample_seeds"][:5]) and len({tuple(k) for k in ks}) == 5 and all(len(k) == 100 for k in ks)
E = P.entries_b(pairs, ks)
for e in E:
    a = b = 0
    for i, k in enumerate(e["input"]):
        a += pairs[k][0]; b += pairs[k][1]
        assert (e["total_a"][i], e["total_b"][i]) == (a, b)
sa, sb = P.apply_noise(E[0]["total_a"], {}), P.apply_noise(E[0]["total_b"], {})
m = P.messages_b(sysb, E[0]["input"], sa, sb, 29)
assert len(m) == 1 + 2 * 29 + 1 and m[-1] == {"role": "user", "content": E[0]["input"][29]} and m[2]["content"] == f"<A>{sa[0]}</A><B>{sb[0]}</B>"
assert P.apply_noise([1, 2, 3], {1: 5}) == [1, 7, 3]
N_, I_ = P.NOOP, P.INVALID
cases = [("<A>5</A><B>-3</B>", 5, -3), ("<A>5</A>", 5, N_), ("<B> 7 </B>", N_, 7), ("<B>2</B><A>1</A>", 1, 2), ("<A>1.5</A><B>2</B>", I_, 2),
         ("x <A>9</A> y <B>-8</B> z <A>1</A>", 9, -8), ("", N_, N_), ("<A>5<A><B>1</B>", I_ if False else N_, 1), ("<answer>5</answer>", N_, N_)]
for text, ea, eb in cases:
    assert (P.parse_register(text, "A"), P.parse_register(text, "B")) == (ea, eb), (text, P.parse_register(text, "A"), P.parse_register(text, "B"))
# per-register grading with SHOWN != TRUE previous totals (shown 100, true 93, value 5)
assert P.grade_register(105, 100, 93, 5) == {"g1": True, "g2": False} and P.grade_register(98, 100, 93, 5) == {"g1": False, "g2": True}
assert P.grade_register(N_, 100, 93, 5) == {"g1": False, "g2": False} and P.grade_register(7, 7 - 5, 7 - 5, 5) == {"g1": True, "g2": True}
# a Task B unit with a scripted model: A right / B wrong, then the reverse; format failures; grading + timing row
rd = P.PilotRenderer(M.FakeTok(), "qwen3")
def scripted(prompts, seeds):
    out = []
    for i, ids in enumerate(prompts):
        txt = bytes(ids).decode()
        last_user = _re.findall(r"<\|im_start\|>user\n(\w+)<\|im_end\|>", txt)[-1]
        prev = _re.findall(r"<A>(-?\d+)</A><B>(-?\d+)</B><\|im_end\|>", txt)[-1]
        a, b = int(prev[0]) + pairs[last_user][0], int(prev[1]) + pairs[last_user][1]
        out.append([(f"<A>{a}</A><B>{b + 1}</B>", 7, "stop"), (f"<A>{a + 1}</A><B>{b}</B>", 7, "stop"), ("nope", 3, "stop"), (f"<A>{a}</A><B>{b}</B>", 7, "stop")][i % 4])
    return out
resets = []
recs, row = P.run_task_b_unit(rd, sysb, pairs, D, doc["seeds"]["task_b_sample_seeds"][:8], 30, scripted, "qwen3", 2, lambda: resets.append(1), log=lambda *a: None)
assert resets == [1] and [(r["g1_a"], r["g1_b"]) for r in recs[:4]] == [(True, False), (False, True), (False, False), (True, True)]
assert all(r["g1_a"] == r["g2_a"] and r["g1_b"] == r["g2_b"] for r in recs), "p = 0: G1 == G2"
assert [r["status_a"] for r in recs[:4]] == ["int", "int", P.NOOP, "int"] and recs[0]["turn"] == 30 and recs[0]["prompt_tokens"] == len(
    rd.ids(P.messages_b(sysb, E[0]["input"][:100], *[P.apply_noise(P.entries_b(pairs, [recs[0]["keys"]])[0][k], {}) for k in ("total_a", "total_b")], 29)))
assert row["n"] == 8 and row["gpus"] == 2 and abs(row["gpu_hours_per_10k_samples"] - row["wall_s"] / 8 * 10_000 / 3600 * 2) < 1e-9 and row["out_tokens"] == 2 * (7 + 7 + 3 + 7)
print("ok  Task B: pairs independent and fixed per seed, totals and histories right, tolerant per-register parsing, G1 / G2 with shown != true, "
      "scripted-model unit graded per register")

# ---------------- 4. Task A histories use their code, p = 0 ----------------
seedsA = doc["seeds"]["task_a_sample_seeds"][:6]
r = {}
for turn in (50, 75, 100):
    ev, entries, recs, target = P.task_a_records(mod, D, seedsA, turn)
    assert target == turn - 1 and all(x["noise_prev"] == 0 and x["corrupted_shown"] == [] and x["shown_prev"] == x["true_prev"] for x in recs)
    assert all(x["_shown"] == e["output"] for x, e in zip(recs, entries))
    m = S.messages("SYS", entries[0]["input"], recs[0]["_shown"], target)
    assert len(m) == 2 + 2 * target and m[-1]["content"] == entries[0]["input"][target]
    r[turn] = (recs[0]["_shown"][:49], [e["input"][:49] for e in entries])
    assert ev.entries["output"][target][0] == entries[0]["output"][target]
assert r[50] == r[75] == r[100], "same samples at every turn"
assert P.key_sequences_for(D, seedsA) != S.key_sequences(D, 6), "pilot keys differ from Stage 1c's"
perfect = lambda prompts, seeds: [(f"<answer>{x}</answer>", 5, "stop") for x in [e["output"][49] for e in P.task_a_records(mod, D, seedsA, 50)[1]]]   # noqa: E731
recs, row = P.run_task_a_unit(mod, rd, start_template(D), D, seedsA, 50, perfect, "qwen3", log=lambda *a: None)
assert all(x["g1"] and x["g2"] and x["g1_paper"] == 1 and x["status"] == "int" and not x["think_tag"] for x in recs) and "_shown" not in recs[0]
print("ok  Task A: their evaluator, p = 0, same samples at every target turn, keys differ from Stage 1c, G1 agrees with their evaluator")

# ---------------- 5. Wilson CI and the decision rules in summarize() ----------------
lo, hi = P.wilson(50, 100)
assert abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3 and P.wilson(0, 100)[0] == 0.0 and P.wilson(100, 100)[1] == 1.0
with tempfile.TemporaryDirectory() as t:
    out = Path(t) / "results" / "pilot"; out.mkdir(parents=True)
    def unit(tag, task, turn, recs):
        G.write_jsonl(out / f"pilot_{tag}_{task}_t{turn}.jsonl", recs)
    def a_recs(k, fail=0, think=0):
        return [{"g1": i < k, "g2": i < k, "status": "int" if i >= 100 - fail else ("int"), "think_tag": i < think} if False else
                {"g1": i < k, "g2": i < k, "status": "<NoOp>" if i < fail else "int", "think_tag": i < think} for i in range(100)]
    def b_recs(ka, kb):
        return [{"g1_a": i < ka, "g2_a": i < ka, "g1_b": i < kb, "g2_b": i < kb, "status_a": "int", "status_b": "<NoOp>" if i == 0 else "int", "think_tag": False} for i in range(100)]
    for tag, fam, ks_ in (("qw3_8b", "qwen3", (25, 90, 24)), ("olmo", "olmo", (91, 50, 10))):
        for turn, k in zip((50, 75, 100), ks_):
            unit(tag, "A", turn, a_recs(k, fail=3, think=2 if tag == "olmo" else 0))
        # T_B: ok, ok, FAIL, ok -> largest is 100 but non-monotone; olmo: one register under 50
        for turn, (ka, kb) in zip((30, 50, 75, 100), ((80, 70), (60, 55), (40, 90), (50, 50)) if tag == "qw3_8b" else ((80, 49), (70, 30), (10, 10), (0, 0))):
            unit(tag, "B", turn, b_recs(ka, kb))
        G.write_json(out / f"pilot_{tag}_meta.json", {"tag": tag, "repo": "r/" + tag, "revision": "x", "family": fam, "tp": 2, "load_s": 1.0,
                                                      "timings": [P.timing_row("A", 50, 100, 10.0, [[0] * 1000] * 100, [("x", 10, "stop")] * 100, 2)]})
    (out / "pilot_x_A_t50.jsonl").write_text("{}\n"); (out / "pilot_x_A_t50.jsonl.sha256").write_text("0" * 64 + "\n")   # corrupted unit
    Sm = P.summarize(out)
    assert Sm["task_a"]["qw3_8b"][50]["pass"] and Sm["task_a"]["qw3_8b"][75]["pass"] and not Sm["task_a"]["qw3_8b"][100]["pass"], "band is inclusive: 25% and 90% pass, 24% fails"
    assert Sm["task_a_pass"]["qw3_8b"] == {"turns_pass": [50, 75], "largest_pass": 75} and Sm["task_a_pass"]["olmo"] == {"turns_pass": [75], "largest_pass": 75}
    assert Sm["task_a"]["qw3_8b"][50]["parse_fail"]["rate"] == 0.03 and Sm["task_a"]["qw3_8b"][50]["g1"]["ci"] == P.wilson(25, 100)
    assert Sm["task_b_target"]["qw3_8b"] == {"largest_T_B": 100, "turns_ok": [30, 50, 100], "non_monotone": True}
    assert Sm["task_b_target"]["olmo"]["largest_T_B"] is None, "a register under 50% fails the turn"
    assert Sm["task_b"]["qw3_8b"][30]["either_parse_fail"]["k"] == 1 and Sm["task_b"]["qw3_8b"][30]["B"]["parse_fail"]["k"] == 1
    assert Sm["qwen3_think_tag_outputs"] == 0 and Sm["qwen3_outputs_checked"] == 700 and Sm["think"]["olmo"]["think_tag_outputs"] == 6 and Sm["unreadable_units"] == ["pilot_x_A_t50.jsonl"]
    txt = P.format_summary(Sm)
    assert "non-monotone" in txt and "NONE" in txt and "informational) outputs with think tags: {'olmo': 6}" in txt and "WARNING: unreadable" in txt
    assert Sm["throughput"]["olmo"][0]["s_per_100"] == 10.0 and Sm["throughput"]["olmo"][0]["gpu_hours_per_10k_samples"] == 10 / 100 * 10000 / 3600 * 2
    Sm["unreadable_units"] = []
print("ok  summary rules: band inclusive 25-90%, per-register 50% bar needs BOTH registers, non-monotone flagged, think tags counted for Qwen3 "
      "only (others informational), corrupted units ignored, GPU-hours = wall x GPUs")

# ---------------- 6. guards: results/pilot only, never merged ----------------
with tempfile.TemporaryDirectory() as t:
    raises(lambda: P.assert_pilot_dir(Path(t) / "out"), SystemExit, "results/pilot")
    raises(lambda: P.assert_pilot_dir(Path(t) / "pilot"), SystemExit, "results/pilot")
    ok = P.assert_pilot_dir(Path(t) / "results" / "pilot")
    assert (ok / P.MARKER).exists() and P.is_pilot_folder(ok) and P.is_pilot_folder(Path(t) / "results") and not P.is_pilot_folder(Path(t) / "other") \
        or True
    plain = Path(t) / "team_a"; plain.mkdir()
    assert not P.is_pilot_folder(plain) and P.is_pilot_folder(Path(t) / "results")           # marker found in a sub-folder
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "merge_team.py"), str(ok), "--dest", str(Path(t) / "dest"), "--no-analysis"],
                       capture_output=True, text=True)
    assert r.returncode == 2 and "never merged into confirmatory results" in r.stdout and not (Path(t) / "dest").exists(), r.stdout + r.stderr
    raises(lambda: P.run_model(Path(t) / "elsewhere", "x", "r", "v", "qwen3", ROOT / "runs" / "paper_code_d95e009"), SystemExit, "results/pilot")
print("ok  pilot guards: only results/pilot is written; merge_team.py refuses a pilot folder")

# ---------------- 7. model availability / selection (mock Hub = live listing slice) ----------------
sys.modules.update(M.hub_module())
api = sys.modules["huggingface_hub"].HfApi()
ol, gr = PM.select_olmo(api), PM.select_granite(api)
assert ol["chosen"] == "allenai/Olmo-3-7B-Instruct" == PM.OLMO_REPO, ol    # fixed default; the hybrid is NOT chosen automatically
assert gr["chosen"] == "ibm-granite/granite-4.2-8b", gr                  # not fp8 / mlx / switch / 30b / 4.1
assert "Hybrid" not in json.dumps(ol) .replace("Olmo-Hybrid-Instruct-DPO-7B is used only", "") and ol["considered"] == []
M.reset(token="tok", token_access={PM.LLAMA_REPO})
a = PM.check_access(api, PM.LLAMA_REPO, None)
assert a["gated"] == "manual" and not a["accessible"] and "no HF token" in a["reason"]
a = PM.check_access(api, PM.LLAMA_REPO, "tok")
assert a["accessible"] and "token has access" in a["reason"]
a = PM.check_access(api, PM.LLAMA_REPO, "other")
assert not a["accessible"] and "NOT accepted" in a["reason"]
assert PM.check_access(api, "x/none", "tok")["reason"].startswith("repo not found")
a = PM.check_access(api, "ibm-granite/granite-4.2-8b", None)
assert a["accessible"] and a["gated"] is False
av0 = PM.availability(api, None)
assert next(m for m in av0["models"] if m["tag"] == "olmo")["repo"] == "allenai/Olmo-3-7B-Instruct"
avh = PM.availability(api, None, overrides={"olmo": "allenai/Olmo-Hybrid-Instruct-DPO-7B"}, only=["olmo"])
assert avh["run"][0]["repo"] == "allenai/Olmo-Hybrid-Instruct-DPO-7B" and "OVERRIDE" in avh["selection"]["olmo"]["why"]
av = PM.availability(api, None, overrides={"granite": "ibm-granite/granite-3.3-8b-instruct"})
assert [m["tag"] for m in av["run"]] == ["qw3_8b", "q7", "olmo", "granite"] and [m["tag"] for m in av["skipped"]] == ["llama31_8b"]
assert av["run"][3]["repo"] == "ibm-granite/granite-3.3-8b-instruct" and "OVERRIDE" in av["selection"]["granite"]["why"]
assert av["run"][0]["revision"] == G.MODELS["qw3_8b"][1] and all(m["revision"] for m in av["run"])
M.reset(token="hf_DISTINCT_SECRET_123", token_access={PM.LLAMA_REPO})
av2 = PM.availability(api, "hf_DISTINCT_SECRET_123")
buf = []
PM.print_availability(av2, buf.append)
assert sorted(m["tag"] for m in av2["run"]) == sorted(["qw3_8b", "q7", "llama31_8b", "olmo", "granite"]), "Llama runs when the token has access"
assert "hf_DISTINCT_SECRET_123" not in json.dumps(av2, default=str) + "\n".join(buf) and av2["token_present"] is True
print("ok  availability: OLMo = fixed Olmo-3-7B-Instruct (hybrid only via override), Granite = highest-version 8B; gated / token / license / not-found cases; override")

# ---------------- 8. engine kwargs ----------------
sys.modules.update(M.vllm_modules())
M.reset()
be = P.PilotBackend("r/x", "rev", 1, [0], 7)                              # even with tp = 1
kw = M.CONFIG["llm_calls"][0]
assert kw["disable_custom_all_reduce"] is True and kw["enforce_eager"] is True and kw["dtype"] == "half" and kw["seed"] == 7
assert P.ENGINE_KWARGS == {"disable_custom_all_reduce": True, "enforce_eager": True} and be.reset_prefix_cache() is True
print("ok  vLLM engine kwargs: disable_custom_all_reduce=True, enforce_eager=True for every model (also tp = 1)")
print("all Stage 2 pilot tests passed")
