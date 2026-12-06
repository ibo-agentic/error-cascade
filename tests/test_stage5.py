"""ec/stage5.py: the model pin and registry, the Stage 5 builders (= Stage 4's, restricted to W0 W1 FU0 FU1; no marker anywhere), seeds + overlap refusals against EVERY earlier block, the pilot rule
(fallbacks, FU0 as the F pilot arm, K for F from the W pilot, NOT TESTABLE with no marginal setting), the sanity gate, the context-overflow skip (A12), resume after interruption (A12) and the
freeze tool, all through ec.stage5.run_main with a MOCK model (a deterministic 'model' that reads the rendered prompt). Needs their code at the pinned commit (runs/paper_code_d95e009).
Run: python tests/test_stage5.py"""
import argparse, hashlib, json, re, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis")); sys.path.insert(0, str(ROOT / "tools")); sys.path.insert(0, str(ROOT / "notebooks"))
from ec import contagion as C, gpu as G, pilot_seeds as PS, sinha as S, stage3 as T3, stage4 as T4, stage5 as T  # noqa: E402
from ec.task import load_dictionary  # noqa: E402

MOD = S.paper_module(S.fetch_paper(ROOT / "runs" / "paper_code_d95e009"))
D = load_dictionary()
DOC = T.check_seeds()
BIGLEN = 60000                    # the mock tokenizer is byte-level (about 4x a real tokenizer)


def raises(fn, exc, *needles):
    try:
        fn()
    except exc as e:
        assert all(n in str(e) for n in needles), (needles, str(e))
        return
    raise AssertionError(f"expected {exc.__name__} containing {needles}")


class FakeTok:
    eos_token_id, pad_token_id = 0, 0

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False, **kw):
        return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs) + "<|im_start|>assistant\n"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(text.encode("utf-8"))}


class Interrupted(RuntimeError):
    pass


class MockBackend:
    """A deterministic mock 'model': reads the rendered ChatML prompt, applies the last moves to the last shown position and is right when seed % 100 < acc (acc may be a function of (kind, K,
    number of turns shown)). `garbage` makes every answer unparseable. Dies after `die_after` generate calls."""
    version, engine_kwargs = "0.26.0", {"disable_custom_all_reduce": True, "enforce_eager": True}

    def __init__(self, acc=60, die_after=None, garbage=False):
        self.acc, self.die_after, self.garbage, self.calls, self.prompts = acc, die_after, garbage, 0, 0

    def generate(self, prompts, seeds, sampling):
        self.calls += 1
        if self.die_after is not None and self.calls > self.die_after:
            raise Interrupted(f"killed at generate call {self.calls}")
        out = []
        for ids, sd in zip(prompts, seeds):
            self.prompts += 1
            txt = bytes(ids).decode("utf-8")
            sysm = re.search(r"<\|im_start\|>system\n(.*?)<\|im_end\|>\n<\|im_start\|>user\n", txt, re.S).group(1)
            turns = re.findall(r"<\|im_start\|>(user|assistant)\n(.*?)<\|im_end\|>\n", txt[txt.index("<|im_start|>user"):], re.S)
            asst = [c for r, c in turns if r == "assistant"]
            x, y = (int(v) for v in re.findall(r"-?\d+", asst[-1]))
            moves = re.findall(r"(\d+) (north|east|south|west)", turns[-1][1])
            for n, d in moves:
                dx, dy = T4.DIRS[d]
                x, y = x + dx * int(n), y + dy * int(n)
            acc = self.acc("F" if "spelled backwards" in sysm else "W", len(moves), len(asst) + 1) if callable(self.acc) else self.acc
            t = "I really do not know." if self.garbage else (f"<answer>{x}, {y}</answer>" if sd % 100 < acc else f"<answer>{x + 1}, {y}</answer>")
            out.append((t, len(t), "stop"))
        return out


def run_main_mock(out, backend, max_len=BIGLEN, n=20):
    a = argparse.Namespace(model=T.MODEL_KEY, out=str(out), paper_dir=str(ROOT / "runs" / "paper_code_d95e009"), build_id="b" * 64, common_id="c" * 64, tp=2, n=n, max_model_len=max_len)
    started, logs = [], []

    def factory():
        started.append(1)
        return backend
    rc = T.run_main(a, backend_factory=factory, tokenizer_factory=lambda: FakeTok(), log=lambda *x: logs.append(" ".join(str(i) for i in x)))
    return rc, bool(started), logs


def shas(d):
    return {f.relative_to(d).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(Path(d).rglob("*")) if f.is_file()}


def manifest(t):
    return json.loads(T.manifest_path(t, T.MODEL_KEY).read_text())


# ---------------- registry, constants ----------------
def test_registry_and_constants():
    assert list(T.MODELS) == [T.MODEL_KEY] == ["qwen25_14b_awq"] and T.GATED == ()
    repo, rev, fam, _ = T.MODELS[T.MODEL_KEY]
    assert repo == "Qwen/Qwen2.5-14B-Instruct-AWQ" and re.fullmatch(r"[0-9a-f]{40}", rev) and rev == "539535859b135b0244c91f3e59816150c8056698" and fam == "qwen25"
    assert T.QUANT_CONFIG == {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True, "version": "gemm"}
    assert T.ARMS == ("W0", "W1", "FU0", "FU1") and T.UNIT_OF == {"W0": "W", "W1": "W", "FU0": "F", "FU1": "F"} and T.N_UNIT == {"W": 400, "F": 600}
    assert sum(T.N_UNIT[T.UNIT_OF[a]] for a in T.ARMS) == 2 * 400 + 2 * 600 == 2000
    assert T.SETTINGS_W is T4.SETTINGS_W and T.R_ORDER is T4.R_ORDER and T.PILOT_BAND == (0.30, 0.85) and T.N_PILOT == 100 and T.PARSE_FAIL_MAX == 0.20, "pilot rules are Stage 4's, imported"
    assert T.BLOCKS == {"main": (817_000_000, 817_999_999), "pilot": (818_000_000, 818_099_999)} and T.TEMPLATE_FILE == T4.TEMPLATE_FILE
    assert T.system_of_arm("W1", 2) == T4.system_prompt("GRID", 2) and T.system_of_arm("FU0", 2) == T4.system_prompt("BOTH", 2) and T.grade_record is T4.grade_record and T.parse is T4.parse
    assert T.MAX_LEN == 8192 and T.PAIRS == (("W0", "W1"), ("FU0", "FU1"))
    print("ok  registry: one model with its pinned revision, the AWQ config, arms W0 W1 FU0 FU1 (2,000 main prompts), Stage 4's pilot rules / parse rule / system prompts imported, not copied")


# ---------------- builders ----------------
def test_builders_are_stage4s():
    seeds = DOC["seeds"]["W_main"][:5]
    w5, w4 = T.build_w_unit(seeds, 2, 100), T4.build_w_unit(seeds, 2, 100)
    assert list(w5) == ["W0", "W1"]
    for a in ("W0", "W1"):
        assert w5[a]["msgs"] == w4[a]["msgs"] and w5[a]["recs"] == w4[a]["recs"], f"{a}: Stage 5 = Stage 4's builder output"
    fs = DOC["seeds"]["F_main"][:5]
    f5, f4 = T.build_f_unit(MOD, D, fs, 2, 40), T4.build_f_unit(MOD, D, fs, 2, 40)
    assert list(f5) == ["FU0", "FU1"]
    for a in ("FU0", "FU1"):
        assert f5[a]["msgs"] == f4[a]["msgs"] and f5[a]["recs"] == f4[a]["recs"], f"{a}: Stage 5 = Stage 4's builder output"
    for a, d in f5.items():
        assert all("New task" not in m["content"] for ms in d["msgs"] for m in ms), "no marker anywhere in the FU arms"
        assert d["msgs"][0][0]["content"] == T4.system_prompt("BOTH", 2) and all(len(r["source_words"]) == 80 for r in d["recs"])
    diff = [k for k, (p, q) in enumerate(zip(f5["FU0"]["msgs"][0], f5["FU1"]["msgs"][0])) if p != q]
    assert diff == list(range(2, 161, 2)), "FU0 vs FU1 differ only in the 80 assistant source answers"
    assert all(r["n_wrong_source"] == (80 if a == "FU1" else 0) for a, d in f5.items() for r in d["recs"])
    assert [r["n_corrupted"] for r in w5["W0"]["recs"]] == [0] * 5 and [r["n_corrupted"] for r in w5["W1"]["recs"]] == [100] * 5, "W1 corrupts every turn 1..L, W0 none"
    big = T.build_main(MOD, D, 2, 100, 40, {"W": seeds, "F": fs})
    assert sorted(big) == ["FU0", "FU1", "W0", "W1"]
    print("ok  builders: W0 / W1 / FU0 / FU1 equal Stage 4's builder output for the same seeds, no marker text, FU0/FU1 differ only in the 80 source answers, W1 corrupts all L turns")


# ---------------- seeds ----------------
def test_seeds_and_overlap_refusals():
    s = DOC["seeds"]
    assert [len(s[k]) for k in ("W_main", "F_main", "pilot_W", "pilot_F")] == [400, 600, 100, 100] and isinstance(s["engine_seed"], int)
    lo, hi = T.BLOCKS["main"]
    assert all(lo <= x <= hi for x in s["W_main"] + s["F_main"] + [s["engine_seed"]]) and all(T.BLOCKS["pilot"][0] <= x <= T.BLOCKS["pilot"][1] for x in s["pilot_W"] + s["pilot_F"])
    assert json.loads(json.dumps(T.generate_seeds())) == json.loads(T.SEEDS_FILE.read_text(encoding="utf-8")), "the committed seeds file is exactly what generate_seeds makes"
    earlier = {"stage4 main": json.loads(T4.SEEDS_FILE.read_text())["seeds"]["W_main"][0], "stage4 pilot": json.loads(T4.SEEDS_FILE.read_text())["seeds"]["pilot_W"][0],
               "stage3": next(v for k, v in json.loads(T.STAGE3_SEEDS.read_text())["seeds"].items() if isinstance(v, list))[0],
               "contagion": json.loads((ROOT / "data" / "contagion_seeds.json").read_text())["seeds"]["greedy_main"][0], "stage1c": sorted(PS.stage1c_seeds())[0], "stage1": sorted(PS.stage1_seeds())[0]}
    with tempfile.TemporaryDirectory() as t:
        for name, x in earlier.items():
            d = json.loads(json.dumps(DOC))
            d["seeds"]["W_main"][0] = x
            p = Path(t) / f"{name.replace(' ', '_')}.json"
            p.write_text(json.dumps(d))
            raises(lambda: T.check_seeds(p), PS.SeedOverlapError, "stage 5 seed check FAILED")
        d = json.loads(json.dumps(DOC)); d["seeds"]["pilot_W"][0] = d["seeds"]["W_main"][0]
        (Path(t) / "pm.json").write_text(json.dumps(d)); raises(lambda: T.check_seeds(Path(t) / "pm.json"), PS.SeedOverlapError, "outside block")
        d = json.loads(json.dumps(DOC)); d["seeds"]["W_main"][1] = d["seeds"]["W_main"][0]
        (Path(t) / "dup.json").write_text(json.dumps(d)); raises(lambda: T.check_seeds(Path(t) / "dup.json"), PS.SeedOverlapError, "duplicate")
        d = json.loads(json.dumps(DOC)); d["seeds"]["F_main"] = d["seeds"]["F_main"][:-1]
        (Path(t) / "short.json").write_text(json.dumps(d)); raises(lambda: T.check_seeds(Path(t) / "short.json"), PS.SeedOverlapError, "expected 600")
        d = json.loads(json.dumps(DOC)); d["ranges"]["main"] = [817_000_000, 818_999_999]
        (Path(t) / "rng.json").write_text(json.dumps(d)); raises(lambda: T.check_seeds(Path(t) / "rng.json"), PS.SeedOverlapError, "registered blocks")
        d = json.loads(json.dumps(DOC)); d["seeds"]["engine_seed"] = 815_000_001
        (Path(t) / "eng.json").write_text(json.dumps(d)); raises(lambda: T.check_seeds(Path(t) / "eng.json"), PS.SeedOverlapError)
    assert T.main(["--check-seeds"]) == 0
    print("ok  seeds: 400 / 600 / 100 / 100 + engine seed in the Stage 5 blocks; overlap with Stage 1, Stage 1c, contagion, Stage 3, Stage 4 (main and pilot), duplicates, wrong block, wrong count, wrong range, engine seed outside all refused")


# ---------------- run through run_main with the mock model ----------------
def test_full_run_and_files():
    with tempfile.TemporaryDirectory() as t:
        be = MockBackend()
        rc, started, logs = run_main_mock(t, be)
        assert rc == 0 and started
        m = manifest(t)
        assert m["status"] == "complete" and m["test"] == "stage5" and m["model_key"] == T.MODEL_KEY and m["quantization_config"] == T.QUANT_CONFIG and (m["K"], m["L"], m["R"]) == (2, 100, 40)
        assert m["arms"] == ["W0", "W1", "FU0", "FU1"] and m["n"] == {"W0": 20, "W1": 20, "FU0": 20, "FU1": 20} and m["engine_kwargs"] == {"disable_custom_all_reduce": True, "enforce_eager": True}
        assert m["engine"]["quantization"].startswith("awq") and m["engine"]["tensor_parallel_size"] == 2 and m["sampling"]["temperature"] == 0.0 and m["max_model_len"] == BIGLEN
        assert sorted(p.name for p in Path(t).glob("stage5_*_main_*.jsonl")) == [f"stage5_{T.MODEL_KEY}_main_{a}.jsonl" for a in sorted(T.ARMS)], "Stage 5 file names"
        assert sorted(p.name for p in (Path(t) / "headroom_pilot").glob("*.jsonl")) == [f"stage5_{T.MODEL_KEY}_pilotR40_FU0.jsonl", f"stage5_{T.MODEL_KEY}_pilotWK2_L100_W0.jsonl"], "the F pilot arm is FU0"
        assert m["pilot_selection_F"]["K"] == 2 and m["pilot_selection_F"]["rule"].count("FU0") == 1 and be.calls == 2 + 4
        assert all(G.done(Path(t) / n) for n in m["files"]) and set(m["files"]) == {f"stage5_{T.MODEL_KEY}_main_{a}.jsonl" for a in T.ARMS}
        assert all(v["pass"] for v in m["gates"].values()) and len(m["gates"]) >= 6, "render gates passed (precheck at every K, then per batch)"
        assert any("context check W (K, L) = (3, 100)" in l for l in logs) and any("prompt length check: W0" in l for l in logs) and any("prompt length check: FU0" in l for l in logs)
        rows = [json.loads(l) for l in (Path(t) / f"stage5_{T.MODEL_KEY}_main_FU1.jsonl").read_text(encoding="utf-8").splitlines()]
        assert all(r["status"] == "ok" and r["think_tag"] is False and r["decoding"] == "greedy" for r in rows) and [r["seed"] for r in rows] == m["seeds"]["F"]
        import analyze_stage5 as A
        Mf, recs = A.load_batch(t)
        assert A.verify_and_regrade(Mf, recs, MOD, registered_n=False, out=t) == []
        assert any("registered n" in p for p in A.verify_and_regrade(Mf, recs, MOD, registered_n=True, out=t))
        assert T.summary_checks(t, T.MODEL_KEY)["think_tag_outputs"] == 0
    print("ok  full run (mock model): pilot (2, 100) / R = 40 with FU0, four arm files + checksums + manifest, quantization config and engine signature recorded, analysis verifies and re-grades")


def test_pilot_fallbacks_and_not_testable():
    beh = lambda f: (lambda kind, K, n: f(kind, K, n))                                  # noqa: E731
    # (3, 50) is the first qualifying W setting; R = 40 and 40 not in band -> 20 (the F pilot runs at K = 3: the K of the W pilot)
    with tempfile.TemporaryDirectory() as t:
        rc, _, _ = run_main_mock(t, MockBackend(acc=beh(lambda kind, K, n: {("W", 2, 101): 5, ("W", 2, 51): 5, ("W", 1, 101): 5, ("W", 3, 51): 60, ("F", 3, 121): 5, ("F", 3, 101): 60}[(kind, K, n)]
                                                           if kind == "W" or (kind, K, n) in {("F", 3, 121), ("F", 3, 101)} else 60)))
        m = manifest(t)
        assert rc == 0 and (m["K"], m["L"], m["R"]) == (3, 50, 20) and m["pilot_selection_F"]["K"] == 3, "the F pilot runs at the K chosen by the W pilot"
        assert sorted(p.name[len(f"stage5_{T.MODEL_KEY}_"):] for p in (Path(t) / "headroom_pilot").glob("*.jsonl")) == sorted(["pilotWK2_L100_W0.jsonl", "pilotWK2_L50_W0.jsonl", "pilotWK1_L100_W0.jsonl", "pilotWK3_L50_W0.jsonl",
                                                                                                          "pilotR40_FU0.jsonl", "pilotR20_FU0.jsonl"])
    # the ceiling fallbacks (A5): only (3, 100) and only R = 80 qualify
    with tempfile.TemporaryDirectory() as t:
        rc, _, _ = run_main_mock(t, MockBackend(acc=lambda kind, K, n: 60 if (kind == "W" and (K, n) == (3, 101)) or (kind == "F" and n == 161) else 100))
        m = manifest(t)
        assert rc == 0 and (m["K"], m["L"], m["R"]) == (3, 100, 80) and len(list((Path(t) / "headroom_pilot").glob("*_W0.jsonl"))) == 6 and len(list((Path(t) / "headroom_pilot").glob("*_FU0.jsonl"))) == 4
    # no W setting qualifies: NOT TESTABLE (no marginal setting, no replacement), all six tried, no F pilot, no main files
    with tempfile.TemporaryDirectory() as t:
        rc, started, _ = run_main_mock(t, MockBackend(acc=100))
        m = manifest(t)
        assert rc == 5 and started and m["status"] == "NOT_TESTABLE" and m["files"] == {} and not list(Path(t).glob("stage5_*_main_*.jsonl")) and len(m["pilot_files"]) == 6
        assert m["pilot_selection_W"]["replace"] is True and m["pilot_selection_W"]["value"] is None and m["pilot_selection_F"] is None and m["K"] is None
        import analyze_stage5 as A
        raises(lambda: A.load_batch(t), SystemExit, "NOT TESTABLE")
        assert A.verify_pilot(t, m) == []
    # W qualifies, no R qualifies: NOT TESTABLE after all four R values
    with tempfile.TemporaryDirectory() as t:
        rc, _, _ = run_main_mock(t, MockBackend(acc=lambda kind, K, n: 60 if kind == "W" else 100))
        m = manifest(t)
        assert rc == 5 and m["status"] == "NOT_TESTABLE" and (m["K"], m["L"]) == (2, 100) and m["R"] is None and m["pilot_selection_F"]["replace"] is True and len(m["pilot_files"]) == 5
        import analyze_stage5 as A
        assert A.verify_pilot(t, m) == []
    print("ok  pilot: fallbacks in the frozen order (K of the F pilot = the W pilot's), ceiling fallbacks (3, 100) / R = 80, NOT TESTABLE when no W setting or no R qualifies (no marginal setting, no main run, analysis refuses)")


def test_sanity_gate():
    with tempfile.TemporaryDirectory() as t:
        rc, started, _ = run_main_mock(t, MockBackend(garbage=True))
        m = manifest(t)
        assert rc == 4 and m["status"] == "SANITY_GATE_FAILED" and m["sanity_gate"]["passed"] is False and m["files"] == {} and not list(Path(t).glob("stage5_*_main_*.jsonl"))
        assert json.loads((Path(t) / "headroom_pilot" / "sanity_gate.json").read_text()) == m["sanity_gate"]
        import analyze_stage5 as A
        raises(lambda: A.load_batch(t), SystemExit, "SANITY GATE FAILED")
    with tempfile.TemporaryDirectory() as t:
        for name, rate, ok in (("a", 20, True), ("b", 21, False)):
            d = Path(t) / "headroom_pilot"; d.mkdir(exist_ok=True)
            rows = [{"status": "ok" if i >= rate else "<NoOp>", "seed": i} for i in range(100)]
            G.write_jsonl(d / f"stage5_m_pilotR{ord(name)}_FU0.jsonl", rows)
            assert T.sanity_gate(t, "m")["passed"] is ok, "exactly 20% passes, 21% in any pilot arm fails"
    assert not T.sanity_gate(Path(tempfile.gettempdir()) / "stage5_no_such_dir", "m", write=False)["passed"]
    print("ok  sanity gate: garbage output stops the run before any main arm (manifest says so, analysis refuses); 20% passes, 21% in any pilot arm fails, no pilot output cannot pass")


def test_overflow_skip_and_not_testable_before_model_start():
    rd = T.Renderer(FakeTok(), "qwen25")
    n = 20
    sizeW = {(K, L): T.w_fits(DOC, rd, K, L, n, n, 10 ** 9)[1] for K, L in T.SETTINGS_W}
    sizeF = {R: T.f_fits(DOC, MOD, D, rd, 2, R, n, n, 10 ** 9)[1] for R in T.R_ORDER}
    ok, worst = T.w_fits(DOC, rd, 2, 100, n, n, sizeW[(2, 100)] - 1)
    assert not ok and worst == sizeW[(2, 100)] and T.w_fits(DOC, rd, 2, 100, n, n, sizeW[(2, 100)] + T.MAX_TOK)[0], "fit = longest prompt + 1024 <= max_model_len"
    assert sizeF[40] > sizeF[20] > sizeF[10] and sizeF[10] > sizeW[(2, 50)] and sizeW[(1, 100)] > sizeF[10]
    limit = sizeF[10] + T.MAX_TOK + 5                                                   # (2, 100) and R = 40, 20 do not fit; (2, 50) and R = 10 do
    with tempfile.TemporaryDirectory() as t:
        rc, started, logs = run_main_mock(t, MockBackend(), max_len=limit)
        m = manifest(t)
        sw, sf = m["pilot_selection_W"], m["pilot_selection_F"]
        assert rc == 0 and started and m["status"] == "complete" and (m["K"], m["L"], m["R"]) == (2, 50, 10)
        assert set(sw["skipped"]) == {"K2_L100"} and sw["skipped"]["K2_L100"] == sizeW[(2, 100)] and set(sw["accuracy"]) == {"K2_L50"} and set(sf["skipped"]) == {"40", "20"} and set(sf["accuracy"]) == {"10"}
        assert sum("SKIPPED" in l for l in logs) == 3 and sorted(p.name for p in (Path(t) / "headroom_pilot").glob("*.jsonl")) == [f"stage5_{T.MODEL_KEY}_pilotR10_FU0.jsonl", f"stage5_{T.MODEL_KEY}_pilotWK2_L50_W0.jsonl"]
        import analyze_stage5 as A
        Mf, recs = A.load_batch(t)
        assert A.verify_and_regrade(Mf, recs, MOD, registered_n=False, out=t) == [], "the analysis re-derives the skips and accepts them"
        forged = json.loads(json.dumps(Mf)); forged["pilot_selection_W"]["skipped"]["K2_L100"] = 100
        assert A.verify_pilot(t, forged), "a manifest whose skipped record differs from the saved pilot selection is caught"
    # every setting overflows: NOT TESTABLE before the model is loaded, nothing generated
    with tempfile.TemporaryDirectory() as t:
        rc, started, logs = run_main_mock(t, MockBackend(), max_len=sizeW[(1, 50)] // 2)
        m = manifest(t)
        assert rc == 5 and not started and m["status"] == "NOT_TESTABLE" and len(m["pilot_selection_W"]["skipped"]) == 6 and m["pilot_selection_W"]["accuracy"] == {} and not list(Path(t).glob("*.jsonl"))
        assert not list((Path(t) / "headroom_pilot").glob("*.jsonl")), "the model was never loaded and nothing was generated"
    print("ok  A12 overflow: a setting that does not fit is skipped (recorded with its longest prompt, analysis re-checks it), the pilot moves on; if every W setting overflows the result is NOT TESTABLE before the model starts")


def test_resume_after_interruption():
    with tempfile.TemporaryDirectory() as ref, tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2, tempfile.TemporaryDirectory() as t3:
        rc, _, _ = run_main_mock(ref, MockBackend())
        assert rc == 0
        want = shas(ref)
        skip = lambda k: k.startswith("run_manifest") or k.startswith("engine_")        # noqa: E731
        man = manifest(ref)
        # (a) killed after the W pilot (call 1 done, call 2 = the F pilot never finishes)
        try:
            run_main_mock(t1, MockBackend(die_after=1))
        except Interrupted:
            pass
        else:
            raise AssertionError("the mock model should have been killed")
        before = shas(t1)
        assert f"headroom_pilot/stage5_{T.MODEL_KEY}_pilotWK2_L100_W0.jsonl" in before and "headroom_pilot/pilot_selection_W.json" in before and not any("pilotR" in k or "main_" in k for k in before)
        be2 = MockBackend()
        rc, _, logs = run_main_mock(t1, be2)
        after = shas(t1)
        assert rc == 0 and all(after[k] == v for k, v in before.items() if not k.startswith("engine_")), "the finished files are byte-identical after the resume (SHA-256 unchanged)"
        assert any("already done" in l for l in logs) and be2.calls == 1 + 4, f"the finished W pilot is not generated again; the F pilot and the 4 main arms are ({be2.calls} calls)"
        assert {k: v for k, v in after.items() if not skip(k)} == {k: v for k, v in want.items() if not skip(k)}, "after the resume the output equals an uninterrupted run, file for file"
        # (b) killed in the middle of the main run (calls 1-2 pilots, 3 W0, 4 W1, 5 FU0 done, 6 FU1 never finishes)
        try:
            run_main_mock(t2, MockBackend(die_after=5))
        except Interrupted:
            pass
        before = shas(t2)
        assert len([k for k in before if "main_" in k and k.endswith(".jsonl")]) == 3 and f"run_manifest_stage5_{T.MODEL_KEY}_main.json" not in before
        be3 = MockBackend()
        rc, _, _ = run_main_mock(t2, be3)
        after = shas(t2)
        assert rc == 0 and be3.calls == 1 and all(after[k] == v for k, v in before.items() if not k.startswith("engine_")), "only the unfinished arm is generated; finished files unchanged"
        for k in want:
            if not skip(k):
                assert after[k] == want[k], k
        M = manifest(t2)
        for a in T.ARMS:
            rows = [json.loads(l) for l in (Path(t2) / f"stage5_{T.MODEL_KEY}_main_{a}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            seeds = [r["seed"] for r in rows]
            assert seeds == M["seeds"][T.UNIT_OF[a]] and len(set(seeds)) == len(seeds) == 20 and [r["sample"] for r in rows] == list(range(20)), a
        assert M["files"] == man["files"]
        # (c) restarting a COMPLETE run generates nothing and edits nothing, the manifest included
        before = shas(t2)
        be4 = MockBackend()
        rc, _, _ = run_main_mock(t2, be4)
        assert rc == 0 and be4.calls == 0 and shas(t2) == before
        # (d) a model whose first W setting does not qualify, killed in the W pilot: the finished setting is kept, the restart uses the same settings and seeds
        try:
            run_main_mock(t3, MockBackend(acc=100, die_after=1))
        except Interrupted:
            pass
        before = shas(t3)
        assert sum("pilotW" in k and k.endswith(".jsonl") for k in before) == 1
        rc, _, _ = run_main_mock(t3, MockBackend(acc=100))
        after = shas(t3)
        assert rc == 5 and all(after[k] == v for k, v in before.items() if not k.startswith("engine_")) and sum("pilotW" in k and k.endswith(".jsonl") for k in after) == 6
        # (e) a restart with a DIFFERENT engine signature is refused (engine lock), exit 3
        be5 = MockBackend()
        be5.version = "0.99.0"
        rc, _, _ = run_main_mock(t1, be5)
        assert rc == 3, "an engine signature that differs from the one the data was made with stops the run"
    print("ok  A12 resume: killed after the W pilot and mid-main, the restart regenerates only unfinished arms, finished files keep their SHA-256, no duplicate or missing rows, output == an uninterrupted run; "
          "a complete run restarts as a no-op; a killed non-qualifying pilot resumes with the same settings; a changed engine is refused")


def test_freeze_tool_refuses_tbd_and_has_verify():
    import freeze_stage5 as F
    src = (ROOT / "tools" / "freeze_stage5.py").read_text(encoding="utf-8")
    assert "[TBD" in src and "--verify" in src and "stage5-freeze-v1" in src and F.STATUS == "**Status: FROZEN**" and F.PREREG == ROOT / "results" / "stage5_prereg.md"
    orig = F.PREREG
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "stage5_prereg.md"
        p.write_text("# Stage 5 test\n\nProject: error-cascade\n\nSomething [TBD-X] open.\n", encoding="utf-8")
        F.PREREG = p
        try:
            raises(lambda: F.base_text(), SystemExit, "REFUSED", "[TBD-X")
            p.write_text("# Stage 5 test\n\nProject: error-cascade\n\nAll decided.\n", encoding="utf-8")
            assert F.base_text().startswith("# Stage 5")
        finally:
            F.PREREG = orig
    print("ok  freeze tool: refuses a prereg with [TBD markers, has --verify, status / tag wording (the tool itself was not run)")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("all stage 5 tests passed")
