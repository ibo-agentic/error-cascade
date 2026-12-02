"""analysis/explore_keyvalue.py on SYNTHETIC data with known mechanisms (no model, no real data). Run: python tests/test_explore_keyvalue.py
 - a model that reuses the target key's wrong implied value must be detected (excess over both nulls > 0, CI above 0, phantom control ~0);
 - a model that degrades by corrupted-turn density only must NOT be detected (offset-null excess CI contains 0; C - A pooled CI contains 0)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis"))
import explore_keyvalue as K  # noqa: E402

NOISE = 10
PS = (0.0, 0.25, 0.5, 1.0)
WORDS = [f"w{i}" for i in range(100)]
RNG0 = np.random.default_rng(7)
DICT = {w: int(RNG0.integers(-99, 100)) for w in WORDS}


def synth(model, N=500, seed=1, reuse_prob=0.6):
    """Per-p data dicts in the shape of explore_1c_conditional.build. Keys: 100 random words (99 history + target). Noise: each turn corrupted with prob p
    (non-zero uniform +-1..10, transient: shown total = true total + e_t). Answers by `model`."""
    rng = np.random.default_rng(seed)
    keys = [[WORDS[j] for j in rng.integers(0, 100, 100)] for _ in range(N)]
    vals = np.array([[DICT[k] for k in ks] for ks in keys])
    TR = np.cumsum(vals[:, :99], axis=1)
    v = vals[:, 99]
    base = {}
    out = {}
    for p in PS:
        E = np.zeros((N, 99), int)
        if p > 0:
            hit = rng.random((N, 99)) < p
            e = rng.integers(1, NOISE + 1, (N, 99)) * rng.choice([-1, 1], (N, 99))
            E = np.where(hit, e, 0)
        SH = TR + E
        d = {"N": N, "E": E, "TR": TR, "SH": SH, "v": v, "keys": keys}
        P = K.prepare({**d, "ans": np.zeros(N, int), "g1": np.zeros(N, bool)}, DICT)
        ans = np.empty(N, int)
        for i in range(N):
            tgt = SH[i, 98] + v[i]
            ans[i] = model(rng, p, P, i, tgt)
        d["ans"] = ans
        d["g1"] = ans == SH[:, 98] + v
        out[p] = d
    return out


def garbage(rng, tgt):
    return tgt + int(rng.integers(1, 11)) * int(rng.choice([-1, 1]))


def density_model(rng, p, P, i, tgt):                       # accuracy depends on p only; errors are small random offsets
    return tgt if rng.random() < 0.85 - 0.5 * p else garbage(rng, tgt)


def reuse_model(rng, p, P, i, tgt):                         # as density, but in group C half of the time answers with the target key's last (wrong) implied value
    if P["group"][i] == "C" and rng.random() < 0.5:
        return int(P["SH"][i, 98] + P["IV"][i, P["occ"][i][-1]])
    return density_model(rng, p, P, i, tgt)


def run(model, seed, N=500):
    data = synth(model, N=N, seed=seed)
    return K.run_e7(data, DICT, B_=300, n_null=200), data


def test_groups_and_implied_values():
    d = synth(density_model, N=60, seed=3)[0.5]
    P = K.prepare(d, DICT)
    for i in range(60):
        pos = P["occ"][i]
        assert list(pos) == [t for t in range(99) if d["keys"][i][t] == d["keys"][i][99]]
        if len(pos) == 0:
            assert P["group"][i] == "A"
        else:
            t = pos[-1]
            iv = d["SH"][i, t] - (d["SH"][i, t - 1] if t else 0)
            wrong = iv != DICT[d["keys"][i][t]]
            assert P["group"][i] == ("C" if wrong else "B"), (i, t, iv)
            assert wrong == (d["E"][i, t] != (d["E"][i, t - 1] if t else 0))      # implied value wrong iff the noise changes between consecutive turns
    z = K.prepare(synth(density_model, N=60, seed=3)[0.0], DICT)
    assert not (z["group"] == "C").any(), "no corrupted turns at p = 0 => no group C"
    print("ok groups")


def test_reuse_is_detected():
    R, _ = run(reuse_model, 11)
    c = R["c"]["real_pooled"]
    for form in ("recent", "any"):
        assert c[form]["observed"][0] > 0.3, c[form]
        for kind in ("spec", "off"):
            lo = c[form][f"excess_{kind}"][1][0]
            assert lo > 0.15, (form, kind, c[form][f"excess_{kind}"])
    ph = R["c"]["phantom_pooled"]
    assert abs(ph["recent"]["excess_off"][0]) < 0.08 and ph["recent"]["excess_off"][1][0] < 0.08, ph["recent"]
    po = R["b"]["pooled"]["effects"]["C - A"]
    assert po[1][1] < 0.0 and po[0] < -0.03, ("group C is worse than A under the reuse model", po)   # C answers with wrong values half the time
    print("ok reuse detected: observed", round(c["recent"]["observed"][0], 3), "excess(off)", [round(x, 3) for x in (c["recent"]["excess_off"][0],)])


def test_density_only_not_detected():
    R, _ = run(density_model, 12)
    c = R["c"]["real_pooled"]
    for kind in ("off",):
        for form in ("recent", "any"):
            e = c[form][f"excess_{kind}"]
            assert e[1][0] <= 0.02 and abs(e[0]) < 0.06, (form, kind, e)
    po = R["b"]["pooled"]["effects"]
    assert po["C - A"][1][0] <= 0.0 <= po["C - A"][1][1], po["C - A"]
    d = R["d"]
    cC = d["M2: group + p + corrupted turns"]["coefs"]["group C (vs A)"]
    assert cC["ci"][0] < 0.0 < cC["ci"][1], cC
    # density: A at p>0 is lower than at p = 0 through p alone, so 'A vs p0' shows a drop, which the key analysis does not attribute to the key
    assert R["b"]["A_vs_p0"][1.0]["diff"][0] < -0.2
    print("ok density only not detected: excess(off)", [round(float(x), 3) for x in (c["recent"]["excess_off"][0], *c["recent"]["excess_off"][1])])


def test_logit_recovers_count_effect():
    # corrupted-turn count (not group) drives accuracy: logit(acc) = 2 - 0.15 * (turns / 10) * ... via per-row noise count
    rng = np.random.default_rng(5)
    data = synth(lambda r, p, P, i, tgt: tgt if r.random() < 1 / (1 + np.exp(-(2.0 - 0.25 * P["ncor"][i] / 10))) else garbage(r, tgt), N=500, seed=21)
    d = K.e7d(K.prepare_all(data, DICT))
    m = d["M2: group + p + corrupted turns"]["coefs"]
    assert -0.5 < m["corrupted turns (per 10)"]["log_odds"] < -0.1 and m["corrupted turns (per 10)"]["ci"][1] < 0, m
    assert m["group C (vs A)"]["ci"][0] < 0.0 < m["group C (vs A)"]["ci"][1], m
    print("ok logit count effect", round(m["corrupted turns (per 10)"]["log_odds"], 3))


def test_logit_group_carries_effect():
    data = synth(lambda r, p, P, i, tgt: (tgt if r.random() < (0.35 if P["group"][i] == "C" else 0.9) else garbage(r, tgt)), N=500, seed=22)
    d = K.e7d(K.prepare_all(data, DICT))
    m = d["M2: group + p + corrupted turns"]["coefs"]
    assert m["group C (vs A)"]["ci"][1] < -1.0, m["group C (vs A)"]
    print("ok logit group effect", round(m["group C (vs A)"]["log_odds"], 3))


# ---- E8 ----
def fake_e8(n, mechanism, seed=0):
    """Synthetic E8 rows + records. Corrupted S2 values bad = true + offset (+-1..10). mechanism 'reuse': N1 answers = shown_prev + a corrupted value of the
    target word when it appeared among the source words (else correct with prob .6); 'density': N1 correct with prob .6 regardless; N0 correct with prob .8."""
    rng = np.random.default_rng(seed)
    rows, recs = [], {a: [] for a in ("F0", "F1", "N0", "N1")}
    for i in range(n):
        words = [WORDS[j] for j in rng.integers(0, 100, 80)]
        key = WORDS[int(rng.integers(0, 100))]
        v = DICT[key]
        wv = np.array([DICT[w] for w in words])
        off = rng.integers(1, 11, 80) * rng.choice([-1, 1], 80)
        bad = np.clip(wv + off, -99, 99)
        bad = np.where(bad == wv, wv - 1, bad)
        own = np.array([t for t in range(80) if words[t] == key], int)
        oth = np.array([t for t in range(80) if words[t] != key], int)
        prev = int(rng.integers(-300, 300))
        grp = "iii" if not len(own) else ("ii" if rng.random() < 0.3 else "i")
        rows.append({"group": grp, "key": key, "v": v, "prev": prev, "own": own, "oth": oth, "bad": bad, "wv": wv})
        for arm in recs:
            if arm == "N1" and mechanism == "reuse" and len(own) and rng.random() < 0.6:
                a = prev + int(bad[own[0]])
            else:
                acc = 0.8 if arm in ("N0", "F0", "F1") else 0.6
                a = prev + v if rng.random() < acc else prev + v + int(rng.integers(1, 11)) * int(rng.choice([-1, 1]))
            recs[arm].append({"parsed": a, "g1": a == prev + v})
    return rows, recs


def test_e8_fingerprint_detects_reuse_only_when_present():
    for mech, should in (("reuse", True), ("density", False)):
        rows, recs = fake_e8(800, mech, seed=4)
        W = K.cluster_weights(len(rows), 300)
        out = K.e8_run(rows, recs, W, np.random.default_rng(1), 200)
        r = out["N1"][("i+ii", "all answers", "total")]
        ex = r["excess_off"]
        if should:
            assert r["observed"][0] > 0.3 and ex[1][0] > 0.2, r
            assert out["N0"][("i+ii", "all answers", "total")]["excess_off"][1][0] <= 0.02
            assert out["paired"]["total"][1][0] > 0.2
        else:
            assert ex[1][0] <= 0.03 and abs(ex[0]) < 0.05, r
        diffs = K.e8_diffs(rows, recs, W)
        assert diffs["n"]["i"] + diffs["n"]["ii"] + diffs["n"]["iii"] == 800
        assert diffs["diff"]["N0 - N1"]["all"]["diff"][0] > 0.05
    print("ok E8 fingerprint")


def test_e8_group_difference_localised():
    # N1 hurts only when the target word is among the source words
    rng = np.random.default_rng(9)
    rows, recs = fake_e8(1200, "density", seed=9)
    for i, r in enumerate(rows):
        a = recs["N1"][i]
        right = rng.random() < (0.5 if r["group"] in ("i", "ii") else 0.8)
        a["parsed"] = r["prev"] + r["v"] + (0 if right else 3); a["g1"] = bool(right)
    W = K.cluster_weights(len(rows), 300)
    d = K.e8_diffs(rows, recs, W)["diff"]["N0 - N1"]
    assert d["i"]["diff"][1][0] > 0.15 and d["iii"]["diff"][1][0] < 0.12 and d["iii"]["diff"][0] < d["i"]["diff"][0] - 0.15, d
    print("ok E8 localisation")


def test_report_header_and_formatting():
    R, _ = run(reuse_model, 31, N=200)
    rows, recs = fake_e8(200, "reuse", seed=2)
    W = K.cluster_weights(200, 100)
    E = {"R": 40, "n": 200, "diffs": K.e8_diffs(rows, recs, W), "fp": K.e8_run(rows, recs, W, np.random.default_rng(0), 50)}
    md = K.make_report(R, {"samples": 1, "shown_totals_checked": 1}, E)
    assert md.startswith("EXPLORATORY — NOT PRE-REGISTERED"), md[:60]
    assert "E7d" in md and "E8c" in md and "## Summary" in md
    print("ok report")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("ALL OK")
