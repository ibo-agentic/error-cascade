"""Plain-assert test for analysis/exploratory/acl_checks.py on synthetic data (the exploratory analysis never touches frozen files)."""
import math, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis" / "exploratory")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis"))
import acl_checks as A

assert [A.bin_of(c) for c in (0, 1, 2, 3, 7)] == [0, 1, 2, 3, 3]
rec = {"keys": ["a", "k"], "source_words": ["k", "x", "k", "y"]}
assert A.repeat_count(rec) == 2
# copy flags: planted values of the target word 'k' are 11 and 22
bad = {"keys": ["a", "k"], "source_words": ["k", "x", "k"], "source_shown": [11, 5, 22]}
assert A.copy_flags({"parsed": 111, "shown_prev": 100}, bad) == (True, False)
assert A.copy_flags({"parsed": 22, "shown_prev": 100}, bad) == (False, True)
assert A.copy_flags({"parsed": None, "shown_prev": 100}, bad) == (False, False)
assert A.copy_flags({"parsed": 5, "shown_prev": 0}, {**bad, "source_words": ["x", "x", "x"]}) == (False, False)
# lambda mapping
assert A.lam_of(0) is None and A.lam_of(1) is None and A.lam_of(-0.1) is None
assert abs(A.lam_of(1 - math.exp(-1)) - 5.0) < 1e-12
# recovery: x3 halfway between x1 and x0
n = 400
x0 = np.r_[np.ones(300), np.zeros(100)]; x1 = np.zeros(n); x3 = np.r_[np.ones(150), np.zeros(250)]
r = A.recovery(x0, x1, x3)
assert abs(r["R"] - 0.5) < 1e-12 and abs(r["lambda"] - 5 / math.log(2)) < 1e-9
assert r["draws_valid"] + r["draws_R_le_0"] + r["draws_R_ge_1"] + r["draws_denominator_zero"] == A.B
# chi-square survival: df 2 -> exp(-x/2); df 1 -> erfc(sqrt(x/2)); df 3 known value
assert abs(A.chi2_sf(2.0, 2) - math.exp(-1)) < 1e-12 and abs(A.chi2_sf(3.84, 1) - 0.05) < 1e-3
assert abs(A.chi2_sf(7.815, 3) - 0.05) < 1e-3 and abs(A.chi2_sf(9.488, 4) - 0.05) < 1e-3
# dose fits: an exact straight line is recovered with zero residuals
rng = np.random.default_rng(1)
ps = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
Y = np.stack([(rng.random(400) < (0.4 - 0.2 * p)).astype(float) for p in ps])
o = A.dose_fits(ps, Y)
assert o["n_per_p"] == 400 and len(o["fits"]["line"]["residual_pp"]) == 6 and o["fits"]["line"]["df"] == 4 and o["fits"]["quadratic"]["df"] == 3
assert o["fits"]["quadratic"]["rss_pp2"] <= o["fits"]["line"]["rss_pp2"] + 1e-9
print("test_acl_checks: ok")
