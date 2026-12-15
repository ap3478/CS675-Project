"""Project 4 checks, on the simulated example (no download needed, about 15 seconds):

* dates are split chronologically and the splits don't overlap;
* every hidden entry is on a validation/test day, has at least one other observed sector peer,
  and each day has exactly HIDE_PER_DAY hidden entries;
* hidden values never reach a method: predictions at the hidden entries don't change when the true
  hidden values are changed, and fitted parameters come from training rows only;
* the leave-one-out sector mean matches a by-hand calculation;
* sanity on data with planted sector structure: sector mean beats zero and the market mean, and
  shrinking noisy values beats leaving them alone.

Run:  python tests/test_project4.py
"""
import os
import sys
import tempfile

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
out = tempfile.mkdtemp()
os.environ.update({"SIMULATE": "1", "P4_FAST": "1", "OUT_DIR": out, "MPLBACKEND": "Agg"})
script = os.path.join(here, "..", "ds675_project4.py")
g = {"__file__": script, "__name__": "p4"}
exec(compile(open(script).read(), script, "exec"), g)

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'ok ' if cond else 'FAIL'}  {name}")


DATES, IS, CASES, R_np = g["DATES"], g["IS"], g["CASES"], g["R_np"]
SEC_CODE = g["SEC_CODE"]

# 1. chronological, disjoint splits
check("train < val < test, no overlap",
      DATES[IS["train"]].max() < DATES[IS["val"]].min() and DATES[IS["val"]].max() < DATES[IS["test"]].min()
      and (IS["train"].astype(int) + IS["val"] + IS["test"] == 1).all())

# 2. hidden entries
split_of = np.where(IS["train"], "train", np.where(IS["val"], "val", "test"))
check("cases only on val/test days, in their own split",
      (split_of[CASES["date_idx"]] == CASES["split"]).all() and set(CASES["split"]) <= {"val", "test"})
check(f"{g['HIDE_PER_DAY']} hidden entry per evaluation day",
      (CASES.groupby("date_idx").size() == g["HIDE_PER_DAY"]).all())
for split, X in (("val", g["X_VAL"]), ("test", g["X_TEST"])):
    c = CASES[CASES["split"] == split]
    vis_peers = np.array([(~np.isnan(X[d, SEC_CODE == SEC_CODE[k]])).sum() for d, k in zip(c["date_idx"], c["col"])])
    check(f"{split}: every hidden entry is hidden and has >= 1 observed sector peer",
          np.isnan(X[c["date_idx"], c["col"]]).all() and (vis_peers >= 1).all())

# 3. no leakage of hidden values
tc = g["TEST_CASES"]
R_alt = R_np.copy()
R_alt[tc["date_idx"], tc["col"]] += np.random.default_rng(0).normal(0, 0.05, len(tc))   # change the answers
X_alt = g["hide"](R_alt, tc)
for name, m in g["METHODS"].items():
    a, b = g["at_cases"](m.predict(g["X_TEST"]), tc), g["at_cases"](m.predict(X_alt), tc)
    check(f"{name}: predictions ignore the hidden values", np.allclose(a, b, equal_nan=True))
check("R_TRAIN holds training rows only", np.isnan(g["R_TRAIN"][~IS["train"]]).all())
R_scr = R_np.copy()
R_scr[~IS["train"]] = np.random.default_rng(1).normal(0, 0.03, R_scr[~IS["train"]].shape)
check("per-stock scaling uses training rows only",
      np.allclose(np.nanmean(R_scr[IS["train"]], 0), g["MU"]) and np.allclose(np.nanstd(R_scr[IS["train"]], 0), g["SD"]))
pr = g["PeerRidge"](g["MU"], g["SD"]).fit(R_scr[IS["train"]])
check("peer ridge weights unchanged when non-training rows are scrambled",
      all(np.allclose(pr.W[a], g["METHODS"]["peer_ridge"].W[a]) for a in g["RIDGE_ALPHAS"]))

# 4. leave-one-out sector mean by hand
X = g["X_TEST"]
P = g["METHODS"]["sector_mean"].predict(X)
good = True
for _, r in tc.sample(10, random_state=2).iterrows():
    peers = (SEC_CODE == SEC_CODE[r["col"]]) & (np.arange(X.shape[1]) != r["col"])
    good &= np.isclose(P[r["date_idx"], r["col"]], np.nanmean(X[r["date_idx"], peers]))
check("sector mean = average of the other observed sector peers", good)
small = np.array([[1.0, 2.0, np.nan, 4.0], [np.nan, 1.0, 3.0, 5.0]])
loo = g["loo_group_mean"](small, np.array([0, 0, 1, 1]))
check("leave-one-out mean on a toy matrix", np.allclose(loo, [[2, 1, 4, np.nan], [1, np.nan, 5, 3]], equal_nan=True))

# 5. sanity on the simulated market
S = g["SUMMARY"]["MAE_pct"]
check("sector mean beats zero and the market mean", S["sector_mean"] < S["market_mean"] < S["zero"])
N = g["NOISE_WIDE"].iloc[0]
check("shrinking noisy returns beats leaving them alone", N["shrink_zero"] < N["leave_noisy"])

# 6. outputs
for f in ["p4_cases.csv", "p4_test_predictions.csv", "p4_summary.csv", "p4_by_sector.csv", "p4_by_size.csv",
          "p4_noise_summary.csv", "p4_mae_by_size_and_sector.png", "p4_noise.png"]:
    check(f"wrote {f}", os.path.exists(os.path.join(out, f)))

print("ALL CHECKS PASSED" if ok else "CHECK FAILED")
sys.exit(0 if ok else 1)
