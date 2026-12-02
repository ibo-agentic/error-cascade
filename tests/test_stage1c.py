"""Stage 1c (results/stage1c_prereg.md): dual grading, repair / copy-anchor / other classification on hand-made cases; their
injection used faithfully (replayed draws incl. zeros reproduce their totals; transient noise; filled-history chat); an
end-to-end run with a FAKE model (two planted behaviours) analysed by analyze_stage1c.py with the pre-registered R1 / R2;
frozen-hash check; the notebook. Needs their code (cloned at the pinned commit into runs/paper_code_d95e009; network once).
Run: python tests/test_stage1c.py"""
import hashlib, importlib.util, json, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ec import sinha as S  # noqa: E402
from ec.gpu import NOTHINK_STUB  # noqa: E402
from ec.task import load_dictionary, start_template  # noqa: E402

D = load_dictionary()
mod = S.paper_module(S.fetch_paper(ROOT / "runs" / "paper_code_d95e009"))

# ---- 1. hand-made grading cases: shown_prev 100 (true 93, noise +7), value v = 5; corrupted shown totals {100, 40} ----
rec = {"shown_prev": 100, "true_prev": 93, "value": 5, "noise_prev": 7, "corrupted_shown": [40, 100]}
cases = [(105, True, False, "correct", None),            # their target (shown + v): G1 right, G2 wrong
         (98, False, True, "repair", False),             # true + v: a repair, scored as an error by G1
         (100, False, False, "copy_anchor", True),       # copied the corrupted previous total without adding
         (45, False, False, "copy_anchor", False),       # an earlier corrupted total (40) + v
         (40, False, False, "copy_anchor", False),       # an earlier corrupted total copied
         (101, False, False, "other", True),             # moved toward the injected value, but no exact match
         (90, False, False, "other", False),
         (mod.DictSumOutputParser.NOOP_TOKEN, False, False, "other", None)]
for parsed, g1, g2, cat, toward in cases:
    g = S.grade(rec, parsed)
    assert (g["g1"], g["g2"], g["category"], g["toward_injected"]) == (g1, g2, cat, toward), (parsed, g)
clean = {"shown_prev": 93, "true_prev": 93, "value": 5, "noise_prev": 0, "corrupted_shown": []}
assert S.grade(clean, 98) == {"g1": True, "g2": True, "category": "correct", "toward_injected": None}
assert S.grade(clean, 99)["category"] == "other" and S.grade(clean, 99)["toward_injected"] is None   # no repair possible
# their parser: first tag, integer, '|' inside an answer does not split it
assert S.parse_paper(mod, "<answer>12</answer><answer>3</answer>") == 12 and S.parse_paper(mod, "<answer> -7 </answer>") == -7
assert S.parse_paper(mod, "12") == mod.DictSumOutputParser.NOOP_TOKEN and S.parse_paper(mod, "<answer>1.5</answer>") == mod.DictSumOutputParser.INVALID_FORMAT_TOKEN
assert S.parse_paper(mod, "<answer>8</answer>|x") == 8 and S.parse_paper(mod, "") == mod.DictSumOutputParser.NOOP_TOKEN
print("ok  dual grading (G1 vs shown, G2 vs true) and repair / copy-anchor / other on hand-made cases; their parser")

# ---- 2. their injection, used faithfully ----
ks = S.key_sequences(D, 40)
E = S.entries_for(D, ks)
for p in (0.0, 0.25, 1.0):
    ev = S.inject(mod, E, p)
    dr = S.replay_draws(p, 40)
    for i in range(40):
        shown = S.shown_totals(ev, i)
        r = S.sample_record(p, i, E[i], shown, dr[i])               # asserts shown == true + replayed noise at every step
        noisy = {s for s, d in dr[i] if d != 0}
        assert all((shown[s] != E[i]["output"][s]) == (s in noisy) for s in range(S.HORIZON))
        for s in range(1, S.HORIZON):                               # transient: the next total is the true total again
            if s not in noisy:
                assert shown[s] == E[i]["output"][s]
        if p == 0.0:
            assert not dr[i] and shown == E[i]["output"] and r["corrupted_shown"] == [] and r["noise_prev"] == 0
    G1 = S.g1_paper(mod, ev, [f"<answer>{S.shown_totals(ev, i)[98] + E[i]['values'][99]}</answer>" for i in range(40)])
    assert G1 == [1] * 40                                           # their evaluator: shown previous total + value
    G1b = S.g1_paper(mod, S.inject(mod, E, p), [f"<answer>{E[i]['output'][99]}</answer>" for i in range(40)])
    assert G1b == [int(S.shown_totals(ev, i)[98] == E[i]["output"][98]) for i in range(40)]  # the TRUE total fails when corrupted
dr1 = S.replay_draws(1.0, 400)
draws = [d for v in dr1.values() for _, d in v]
assert len(draws) == 100 * 400 and 1500 < sum(d == 0 for d in draws) < 2300 and set(draws) <= set(range(-10, 11))   # ~1/21 zeros
msgs = S.messages("SYS", ks[0], list(range(100)))
assert len(msgs) == 1 + 2 * 99 + 1 and msgs[2] == {"role": "assistant", "content": "<answer>0</answer>"}
assert msgs[-1] == {"role": "user", "content": ks[0][99]} and msgs[-2]["content"] == "<answer>98</answer>"
assert S.key_sequences(D, 5) == S.key_sequences(D, 400)[:5]        # same key sequences at every p and any n prefix
print("ok  their add_noise_to_ground_truth: replayed draws (incl. ~1/21 zero draws) reproduce it; transient; their G1 grading; chat")


# ---- 3. end to end with a fake model and the real analysis ----
class FakeRD:
    """Renders like ChatML ending with the non-thinking stub; ids encode (shown_prev, true_prev, value) for the fake model."""
    def text(self, msgs):
        return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs) + NOTHINK_STUB

    def ids(self, msgs):
        users = [m["content"] for m in msgs if m["role"] == "user"]
        shown = int(msgs[-2]["content"][8:-9])
        return [shown, sum(D[k] for k in users[:-1]), D[users[-1]]] + [0] * 2000


def fake_model(kind):
    def gen(prompts, seeds):
        out = []
        for (shown, true, v, *_), s in zip(prompts, seeds):
            u = s % 10
            if kind == "repairer":            # ignores corruption: answers the true total 70% when the shown total is wrong
                a = true + v if (shown != true and u < 7) else shown if (shown != true and u < 8) else shown + v
            else:                             # follows the shown total always (no self-conditioning, no repairs)
                a = shown + v
            if s % 25 == 0:
                a += 1                        # a few ordinary slips
            out.append((f"<answer>{a}</answer>", 6, "stop"))
        return out
    return gen


sig = {"backend": "vllm", "version": "0.26.0", "engine_kwargs": {"disable_custom_all_reduce": True, "enforce_eager": True},
       "tensor_parallel_size": 2, "dtype": "float16", "gpu": ["Tesla T4", "Tesla T4"]}
system = start_template(D)
with tempfile.TemporaryDirectory() as tmp:
    for kind, r1, r2 in (("repairer", True, True), ("follower", False, False)):
        out = Path(tmp) / kind
        meta = {"engine_signature": sig, "backend": {"version": "0.26.0"}, "gpu": sig["gpu"], "sampling": {"temperature": 0.7}}
        S.run(out, mod, FakeRD(), system, D, fake_model(kind), meta, n=120, log=lambda *a: None)
        S.write_manifest(out, meta, "test-build", 120, "b968826d")
        before = (out / "stage1c_p0.5.jsonl").stat().st_mtime_ns
        S.run(out, mod, FakeRD(), system, D, fake_model(kind), meta, n=120, log=lambda *a: None)          # resume: skipped
        assert (out / "stage1c_p0.5.jsonl").stat().st_mtime_ns == before and meta["gates"]["render_p1.0"]["pass"]
        res = Path(tmp) / f"res_{kind}"
        r = subprocess.run([sys.executable, str(ROOT / "analyze_stage1c.py"), str(out), "--paper-dir", str(ROOT / "runs" / "paper_code_d95e009"),
                            "--results", str(res)], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        J = json.loads((res / "stage1c_results.json").read_text())
        assert J["R1"]["pass"] == r1 and J["R2"]["pass"] == r2 and not J["problems"], (kind, J["R1"], J["R2"])
        P = J["per_p"]
        assert P["0.0"]["breakdown_counts"]["repair"] == 0 and P["0.0"]["acc_g1"] == P["0.0"]["acc_g2"]
        if kind == "repairer":
            assert P["1.0"]["breakdown_counts"]["repair"] > 60 and P["1.0"]["breakdown_counts"]["copy_anchor"] > 0
            assert P["1.0"]["acc_g2"] > P["1.0"]["acc_g1"] + 0.4 and J["R2"]["share_of_g1_drop_removed_by_g2"] > 0.6
        else:
            assert all(v["breakdown_counts"]["repair"] == 0 for v in P.values()) and "could not reproduce" in (res / "stage1c_results.md").read_text(encoding="utf-8")
        assert P["1.0"]["zero_draws"] > 0 and P["1.0"]["draws"] == 100 * 120 and (res / "stage1c_accuracy_and_breakdown.png").stat().st_size > 5000
    # tampering with a result file -> refused
    f = Path(tmp) / "repairer" / "stage1c_p1.0.jsonl"
    f.write_text(f.read_text().replace('"raw": "<answer>', '"raw": "<answer>1', 1))
    r = subprocess.run([sys.executable, str(ROOT / "analyze_stage1c.py"), str(Path(tmp) / "repairer"), "--paper-dir",
                        str(ROOT / "runs" / "paper_code_d95e009"), "--results", str(Path(tmp) / "res_t")], capture_output=True, text=True)
    assert r.returncode != 0 and "checksum mismatch" in r.stdout + r.stderr
print("ok  end to end (fake model): 'repairer' -> R1 and R2 pass, repairs counted; 'follower' -> R1 fails ('could not reproduce'); "
      "resume skips finished p; tampered output refused")

# ---- 4. frozen analysis check ----
spec = importlib.util.spec_from_file_location("a1c", ROOT / "analyze_stage1c.py")
A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)
txt = A.PREREG.read_text(encoding="utf-8")
cur = A.current_hashes()
good = "\n".join(l if not l.startswith("FROZEN-ANALYSIS:") else "FROZEN-ANALYSIS: " + json.dumps({"frozen_at": "x", "hashes": cur})
                 for l in txt.split("\n"))
assert A.frozen_check(good)[1] == [] and A.prereg_body_sha(good) == A.prereg_body_sha(txt)
bad = good.replace(cur["ec/sinha.py"], "0" * 64)
assert any("ec/sinha.py changed" in w for w in A.frozen_check(bad)[1])
frozen, warns = A.frozen_check()
print("ok  frozen-hash check (match -> no warning, changed file -> warning); prereg currently:", "frozen, unchanged" if frozen and not warns else warns)

# ---- 5. notebook ----
spec = importlib.util.spec_from_file_location("bs", ROOT / "kaggle" / "build_sinha_notebook.py")
BS = importlib.util.module_from_spec(spec); spec.loader.exec_module(BS)
nb = json.loads((ROOT / "kaggle" / "sinha_replication_stage1c.ipynb").read_text(encoding="utf-8"))
assert nb == BS.nb, "notebook on disk is stale: run kaggle/build_sinha_notebook.py"
import ast  # noqa: E402
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
for c in cells:
    ast.parse(c)
for name in BS.FILES:
    lit = next(ast.literal_eval(n.args[0]) for c in cells for n in ast.walk(ast.parse(c))
               if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "write_text" and isinstance(n.func.value, ast.BinOp)
               and getattr(n.func.value.right, "value", None) == name)
    assert hashlib.sha256(lit.encode()).hexdigest() == hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), name
cfg = cells[0]
assert "RUN_STAGE1C = True" in cfg and "N_SAMPLES = 400" in cfg and f"BUILD_ID = {BS.BUILD_ID!r}" in cfg
alltxt = "".join(cells)                                              # their code is not embedded (no license)
assert "def add_noise_to_ground_truth" not in alltxt and "class NewDictSumEvaluator" not in alltxt and "def _calculate_step_accuracy" not in alltxt
assert any("# ---- optional vLLM install" in c and c.startswith("import re, json, sys, subprocess") for c in cells) and "--build-id" in cells[-1]
print("ok  notebook: not stale, cells parse, embedded files byte-identical, build ID, their code not embedded")
# ---- 6. their code is verified identically on a CRLF (Windows) and an LF (Linux / Kaggle) checkout of d95e009 ----
SRC = ROOT / "runs" / "paper_code_d95e009"
REL = "src/experiments/dict_sum/dict_sum_util.py"


def checkout(dest, autocrlf):
    subprocess.run(["git", "-c", f"core.autocrlf={autocrlf}", "clone", "-q", "--no-checkout", str(SRC), str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "config", "core.autocrlf", autocrlf], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "-q", S.PAPER_COMMIT], check=True)
    return dest


def must_stop(fn, needle):
    try:
        fn()
    except SystemExit as e:
        assert needle in str(e), (needle, str(e))
        return
    raise AssertionError(f"expected STOP containing {needle!r}")


with tempfile.TemporaryDirectory() as tmp:
    lf_dir, crlf_dir = checkout(Path(tmp) / "lf", "false"), checkout(Path(tmp) / "crlf", "true")
    b_lf, b_crlf = (lf_dir / REL).read_bytes(), (crlf_dir / REL).read_bytes()
    assert b"\r\n" not in b_lf and b"\r\n" in b_crlf and S.lf(b_crlf) == b_lf      # genuinely different bytes on disk
    assert hashlib.sha256(b_lf).hexdigest() != hashlib.sha256(b_crlf).hexdigest()  # (why the old raw-byte pin failed on Kaggle)
    for d in (lf_dir, crlf_dir):
        rec = S.verify_paper(d)
        assert rec["head"] == S.PAPER_COMMIT and rec["blobs"] == S.PAPER_BLOB
        S.fetch_paper(d)                                                         # the run / analysis entry point
        m = S.paper_module(d)
        assert hasattr(m, "NewDictSumEvaluator") and not list(d.rglob("__pycache__"))   # import leaves the checkout untouched
        assert S.verify_paper(d)["head"] == S.PAPER_COMMIT
    # same injection from both checkouts
    E5 = S.entries_for(D, S.key_sequences(D, 5))
    t_lf = [S.shown_totals(S.inject(S.paper_module(lf_dir), E5, 0.5), i) for i in range(5)]
    t_crlf = [S.shown_totals(S.inject(S.paper_module(crlf_dir), E5, 0.5), i) for i in range(5)]
    assert t_lf == t_crlf
    # a genuinely modified file fails (in either checkout), via the clean-status check and the blob check
    for d, nl in ((lf_dir, b"\n"), (crlf_dir, b"\r\n")):
        orig = (d / REL).read_bytes()
        (d / REL).write_bytes(orig.replace(b"noise = random.randint(-1 * noise_level, noise_level)", b"noise = random.randint(0, noise_level)"))
        assert (d / REL).read_bytes() != orig
        must_stop(lambda: S.verify_paper(d), "tracked files in")
        must_stop(lambda: S.paper_module(d), "is not the pinned file")
        (d / REL).write_bytes(orig)
        S.verify_paper(d)                                                        # restored -> passes again
    # a modified file that git does not see as modified (assume-unchanged) is still caught by the blob ID of the file on disk
    subprocess.run(["git", "-C", str(lf_dir), "update-index", "--assume-unchanged", REL], check=True)
    (lf_dir / REL).write_bytes(b_lf + b"# extra\n")
    must_stop(lambda: S.verify_paper(lf_dir), "does not match the pinned blob")
    (lf_dir / REL).write_bytes(b_lf)
    # another commit fails
    parent = subprocess.run(["git", "-C", str(lf_dir), "rev-parse", "HEAD~1"], capture_output=True, text=True).stdout.strip()
    if parent:
        subprocess.run(["git", "-C", str(lf_dir), "update-index", "--no-assume-unchanged", REL], check=True)
        subprocess.run(["git", "-C", str(lf_dir), "checkout", "-q", parent], check=True)
        must_stop(lambda: S.verify_paper(lf_dir), "not the pinned commit")
    # a wrong pin fails (the check really compares)
    saved = dict(S.PAPER_BLOB)
    S.PAPER_BLOB[REL] = "0" * 40
    try:
        must_stop(lambda: S.verify_paper(crlf_dir), "is not the pinned blob")
    finally:
        S.PAPER_BLOB.clear(); S.PAPER_BLOB.update(saved)
print("ok  their code: LF and CRLF checkouts of d95e009 both verify (commit, clean status, blob IDs, LF SHA-256) and give the same "
      "injection; a modified file (also if git is told to ignore it), another commit or a wrong pin -> STOP; import writes no bytecode")
print("all stage 1c tests passed")
