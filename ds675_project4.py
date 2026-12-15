# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
# ---

# %% [markdown]
# # DS675 Project 4 — Recovering missing or noisy returns
#
# **Research question:** how well can you recover one stock's daily return when you can see what its
# peers did that same day?
#
# The experiment:
# 1. **Hide one known return per day.** Every model sees the other stocks' same-day returns. The masked
#    denoising autoencoder (DAE) also gets a mask that marks which entries are hidden or missing, and is
#    trained to fill in hidden values.
# 2. **Fixed evaluation cases.** Validation and test dates each get one hidden (date, stock) entry, chosen
#    once with a fixed seed and saved to `p4_cases.csv`. Every method fills exactly the same entries, and
#    the mean absolute error (MAE) counts those entries only. Errors are also broken down by sector and by
#    the size of the hidden return.
# 3. **Baseline:** fill each gap with the average same-day return of the stock's other observed sector
#    peers. A hidden stock must have at least one observed peer that day, so the baseline is always defined.
#    Also compared: zero, the average of all other stocks, a per-stock beta on the sector average, and a
#    ridge regression on all peers.
# 4. **Extension (noise removal):** add Gaussian noise to every observed return on a day, then try to
#    recover the original values. Compared: leaving the noisy values alone, shrinking them toward zero by a
#    factor chosen on validation dates, shrinking toward the sector average, and a denoising autoencoder.
#
# **Leakage rules.** Dates are split chronologically (train → validation → test, by calendar year).
# Per-stock means and standard deviations, regression weights and network weights come from training
# dates only. Validation dates are used only to choose the ridge penalty, the shrinkage factors and when
# to stop training. Test dates are scored once, at the end. A hidden value is never part of any method's
# input; `tests/test_project4.py` checks this by changing the hidden values and confirming that no
# prediction changes.
#
# **Data.** The code uses the team's S&P 500 price CSV (same file and lookup as `ds675_part1`). With no
# CSV, or with `SIMULATE=1`, it runs on a simulated market with known sector structure instead. The CSV
# has no sector column, so sectors come from `ref/sp500_sectors.csv` (current GICS sectors). On Kaggle or
# Colab, upload that file next to the notebook.

# %%
import glob
import os
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

warnings.filterwarnings("ignore", category=RuntimeWarning)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)

# %% [markdown]
# ## Configuration

# %%
def env_flag(name):
    return os.environ.get(name, "0").strip().lower() not in ("0", "", "false", "no")


FAST = env_flag("P4_FAST")            # small, quick settings (used by the tests)
SIMULATE = env_flag("SIMULATE")       # force the simulated example even if a CSV is present


def find_csv():
    """Env var SP500_CSV wins; otherwise Kaggle's input folder, then ./ and ./data/ (largest CSV)."""
    if os.environ.get("SP500_CSV"):
        return os.environ["SP500_CSV"]
    for pattern in ["/kaggle/input/**/*.csv", "./*.csv", "./data/*.csv"]:
        hits = [h for h in glob.glob(pattern, recursive=True)
                if not os.path.basename(h).startswith(("p4_", "sp500_sectors"))]
        hits = sorted(hits, key=os.path.getsize, reverse=True)
        if hits:
            return hits[0]
    return None


def find_sectors_csv():
    if os.environ.get("SECTORS_CSV"):
        return os.environ["SECTORS_CSV"]
    here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."
    for p in [os.path.join(here, "ref", "sp500_sectors.csv"), "ref/sp500_sectors.csv", "sp500_sectors.csv",
              *glob.glob("/kaggle/input/**/sp500_sectors.csv", recursive=True)]:
        if os.path.exists(p):
            return p
    return None


DATA_PATH = None if SIMULATE else find_csv()
if DATA_PATH is None:
    SIMULATE = True
SECTORS_PATH = None if SIMULATE else find_sectors_csv()

START_DATE = pd.Timestamp("2000-01-01")
EXCLUDE_TICKERS = ["CICC"]
SPIKE_LOG_RET = np.log(2.0)        # one-day >2x jump that fully reverses next day = bad print (as in Part 1)
MAX_ABS_RET = 1.0                  # daily |return| above 100% is treated as a data error -> missing
TRAIN_FRAC, VAL_FRAC = 0.60, 0.15  # share of dates, rounded to whole calendar years
MIN_TRAIN_OBS = 250                # a stock needs this many training-day returns to be in the universe
MIN_STOCKS_PER_DAY = 10 if FAST else 30
HIDE_PER_DAY = 1                   # hidden entries per evaluation day
N_CLUSTERS = 11                    # only used if no sector file covers the tickers
SIZE_QUANTILES = [0, 0.25, 0.5, 0.75, 0.9, 1.0]   # buckets of |hidden return| for the size breakdown

RIDGE_ALPHAS = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
DAE_HIDDEN = (512, 256, 512)
DAE_DROPOUT = 0.3
DAE_LINEAR_PATH = os.environ.get("P4_DAE_LINEAR", "1") != "0"   # add a linear input->output path
DAE_TRAIN_HIDE_FRAC = 0.15         # share of observed entries hidden per training row
DAE_EPOCHS = 6 if FAST else 150
DAE_PATIENCE = 3 if FAST else 10
DAE_LR = 5e-4
DAE_WEIGHT_DECAY = 1e-4
DAE_BATCH = 64
DAE_SEEDS = 1 if FAST else 3       # independent networks averaged

NOISE_LEVELS = [1.0] if FAST else [0.5, 1.0, 2.0]   # noise sd as a multiple of each stock's training sd
SHRINK_GRID = np.round(np.linspace(0, 1, 101), 2)
N_BOOT = 200 if FAST else 2000
RANDOM_SEED = 675
OUT_DIR = os.environ.get("OUT_DIR", ".")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(max(1, os.cpu_count() or 1))

print("Data:", "simulated example" if SIMULATE else DATA_PATH)
print("Sectors:", SECTORS_PATH or ("simulated" if SIMULATE else "none found -> inferred from returns"))
print("Torch device:", DEVICE)

# %% [markdown]
# ## Step 1 — Daily returns, sectors, date split and the fixed hidden entries
#
# ### 1a. Load prices (or simulate)
#
# Cleaning follows Part 1: Adj Close only, duplicates dropped, non-positive prices set to missing,
# single-day bad prints removed, near-empty holiday dates dropped. A daily return needs prices on two
# consecutive trading days of the shared calendar, so a gap is never counted as a one-day move.

# %%
def load_prices(path, exclude=EXCLUDE_TICKERS):
    df = pd.read_csv(path, usecols=["Date", "Ticker", "Adj Close"])
    df["Date"] = pd.to_datetime(df["Date"], utc=True, format="mixed").dt.tz_localize(None).dt.normalize()
    df["Ticker"] = df["Ticker"].astype(str)
    df = df[~df["Ticker"].isin(exclude)]
    df = df.sort_values(["Ticker", "Date"]).drop_duplicates(["Ticker", "Date"], keep="last")
    df = df[df["Adj Close"] > 0]
    lp = np.log(df["Adj Close"])
    r_in = lp - lp.groupby(df["Ticker"]).shift(1)
    r_out = lp.groupby(df["Ticker"]).shift(-1) - lp
    spike = ((r_in > SPIKE_LOG_RET) & (r_out < -SPIKE_LOG_RET)) | ((r_in < -SPIKE_LOG_RET) & (r_out > SPIKE_LOG_RET))
    print(f"rows {len(df):,}, tickers {df['Ticker'].nunique()}, bad prints removed {int(spike.sum())}")
    px = df[~spike].pivot(index="Date", columns="Ticker", values="Adj Close").astype("float64")
    n = px.notna().sum(axis=1)
    return px.loc[n >= 0.5 * n.rolling(21, min_periods=1).median()]


SIM_SECTORS = ["Information Technology", "Financials", "Health Care", "Industrials", "Consumer Discretionary",
               "Consumer Staples", "Energy", "Utilities", "Materials", "Real Estate", "Communication Services"]


def simulate_returns(seed=RANDOM_SEED, fast=FAST):
    """Market + sector + sub-industry factors + fat-tailed stock noise, with volatility regimes,
    late listings and a few missing days. Sector membership is known, so the answer is checkable."""
    rng = np.random.default_rng(seed)
    n_days = 1500 if fast else 5000
    sizes = [6] * len(SIM_SECTORS) if fast else [30, 30, 28, 30, 24, 16, 14, 14, 12, 12, 10]
    dates = pd.bdate_range("2004-01-01", periods=n_days)
    logvol = np.zeros(n_days)
    for t in range(1, n_days):                                   # persistent volatility regimes
        logvol[t] = 0.985 * logvol[t - 1] + rng.normal(0, 0.12)
    scale = np.exp(logvol)
    mkt = rng.normal(0.0003, 0.010, n_days) * scale
    cols, sector, data = [], {}, []
    for s, (name, size) in enumerate(zip(SIM_SECTORS, sizes)):
        f_sec = rng.normal(0, 0.007, n_days) * scale
        f_sub = rng.normal(0, 0.006, (2, n_days)) * scale       # two sub-industries per sector
        for k in range(size):
            tk = f"S{s:02d}_{k:02d}"
            sub = k % 2
            b_m, b_s, b_u = rng.uniform(0.6, 1.4), rng.uniform(0.5, 1.5), rng.uniform(0.5, 1.5)
            idio = rng.standard_t(4, n_days) / np.sqrt(2) * rng.uniform(0.007, 0.018) * np.sqrt(scale)
            r = b_m * mkt + b_s * f_sec + b_u * f_sub[sub] + idio
            if rng.random() < 0.25:                              # late listing -> unbalanced panel
                r[: rng.integers(n_days // 10, n_days // 3)] = np.nan
            r[rng.random(n_days) < 0.002] = np.nan               # scattered missing days
            cols.append(tk)
            sector[tk] = name
            data.append(r)
    R = pd.DataFrame(np.array(data).T, index=dates, columns=cols)
    return R, pd.Series(sector)


# %%
t0 = time.time()
if SIMULATE:
    R_all, SIM_SECTOR_MAP = simulate_returns()
else:
    PX = load_prices(DATA_PATH)
    R_all = PX / PX.shift(1) - 1.0
    SIM_SECTOR_MAP = None
n_bad = int((R_all.abs() > MAX_ABS_RET).sum().sum())
R_all = R_all.mask(R_all.abs() > MAX_ABS_RET)
R_all = R_all.loc[R_all.index >= START_DATE]
R_all = R_all.loc[R_all.notna().sum(axis=1) >= MIN_STOCKS_PER_DAY]
print(f"returns: {R_all.shape[0]:,} days x {R_all.shape[1]} stocks, {R_all.index.min().date()} to "
      f"{R_all.index.max().date()}; {n_bad} returns above {MAX_ABS_RET:.0%} set missing ({time.time() - t0:.1f}s)")

# %% [markdown]
# ### 1b. Chronological split by calendar year
#
# About 60% of dates train, 15% validate and the rest test, rounded to whole years so all stocks share the
# same cutoffs. A stock enters the universe only if it has `MIN_TRAIN_OBS` training returns, because its
# scaling and model weights come from the training years. Later listings are dropped and counted.

# %%
def year_split(dates, train_frac=TRAIN_FRAC, val_frac=VAL_FRAC):
    years = dates.year
    n = len(dates)
    val_start_year = years[min(int(n * train_frac), n - 1)]
    test_start_year = years[min(int(n * (train_frac + val_frac)), n - 1)]
    if test_start_year <= val_start_year:
        test_start_year = val_start_year + 1
    split = np.where(years < val_start_year, "train", np.where(years < test_start_year, "val", "test"))
    return pd.Series(split, index=dates)


SPLIT = year_split(R_all.index)
train_obs = R_all.loc[SPLIT.values == "train"].notna().sum()
keep = train_obs[train_obs >= MIN_TRAIN_OBS].index
dropped_late = sorted(set(R_all.columns) - set(keep))
R = R_all[keep].copy()
R = R.loc[R.notna().sum(axis=1) >= MIN_STOCKS_PER_DAY]
SPLIT = SPLIT.loc[R.index]
DATES, TICKERS = R.index, R.columns
R_np = R.to_numpy()
IS = {s: (SPLIT.values == s) for s in ("train", "val", "test")}
for s in ("train", "val", "test"):
    d = DATES[IS[s]]
    print(f"{s:5s}: {d.min().date()} to {d.max().date()}  ({IS[s].sum():,} days)")
print(f"universe: {len(TICKERS)} stocks; {len(dropped_late)} dropped for too little training history")

# %% [markdown]
# ### 1c. Sectors
#
# GICS sectors from `ref/sp500_sectors.csv`. These are today's sectors applied to all years (for example,
# GOOGL and META were IT stocks before the 2018 reshuffle); this is a known limitation. A ticker not in the
# file goes to the sector whose average training-day return it tracks most closely. If the file covers
# fewer than half the tickers (or is missing), sectors are replaced by `N_CLUSTERS` k-means clusters of
# training-day return correlations. Both fallbacks use training dates only.

# %%
def _norm_ticker(t):
    return str(t).upper().replace("-", ".").replace("/", ".")


def assign_sectors(R, train_mask, sector_file=None, sim_map=None, n_clusters=N_CLUSTERS, seed=RANDOM_SEED):
    tickers = R.columns
    if sim_map is not None:
        return sim_map.reindex(tickers), pd.Series("simulated", index=tickers)
    base = {}
    if sector_file:
        ref = pd.read_csv(sector_file)
        base = {_norm_ticker(t): s for t, s in zip(ref["ticker"], ref["sector"])}
    sec = pd.Series({t: base.get(_norm_ticker(t)) for t in tickers}, dtype=object)
    src = pd.Series(np.where(sec.notna(), "gics_file", ""), index=tickers, dtype=object)
    Rt = R.loc[train_mask]
    if sec.notna().mean() >= 0.5:
        means = pd.DataFrame({s: Rt[sec.index[sec == s]].mean(axis=1) for s in sec.dropna().unique()})
        for t in sec.index[sec.isna()]:
            c = means.corrwith(Rt[t])
            sec[t], src[t] = c.idxmax(), "inferred"
    else:
        from sklearn.cluster import KMeans
        corr = Rt.corr(min_periods=60).fillna(0).to_numpy()
        lab = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit_predict(corr)
        sec = pd.Series([f"cluster_{k}" for k in lab], index=tickers)
        src[:] = "clustered"
    return sec, src


SECTOR, SECTOR_SOURCE = assign_sectors(R, IS["train"], SECTORS_PATH, SIM_SECTOR_MAP)
SECTOR_NAMES = sorted(SECTOR.unique())
SEC_CODE = SECTOR.map({s: i for i, s in enumerate(SECTOR_NAMES)}).to_numpy()
print(pd.DataFrame({"stocks": SECTOR.value_counts()}).T.to_string())
print("sector source:", SECTOR_SOURCE.value_counts().to_dict())
if (SECTOR_SOURCE == "inferred").any():
    print("inferred:", {t: SECTOR[t] for t in SECTOR.index[SECTOR_SOURCE == "inferred"]})

# %% [markdown]
# ### 1d. Fixed hidden entries
#
# For every validation and test date, draw `HIDE_PER_DAY` stocks among those that (a) have an observed
# return that day and (b) have at least one other observed stock in the same sector. Each split uses its
# own fixed seed, so the cases never change between runs or methods. Setting `P4_CASES_CSV` to a file with
# `date,ticker` columns (for example one exported from the course starter notebook) uses those cases
# instead.

# %%
def make_cases(R_np, dates, sec_code, rows, k, seed, split_name):
    rng = np.random.default_rng(seed)
    obs = ~np.isnan(R_np)
    n_sec = sec_code.max() + 1
    out = []
    for d in np.flatnonzero(rows):
        o = obs[d]
        cnt = np.bincount(sec_code[o], minlength=n_sec)
        eligible = np.flatnonzero(o & (cnt[sec_code] >= 2))
        if len(eligible) < k:
            continue
        for c in rng.choice(eligible, size=k, replace=False):
            out.append((d, c))
    di, ci = np.array(out).T
    return pd.DataFrame({"date": dates[di], "date_idx": di, "col": ci, "split": split_name})


def cases_from_csv(path, dates, tickers, split):
    ext = pd.read_csv(path, parse_dates=["date"])
    d_pos = pd.Series(np.arange(len(dates)), index=dates)
    t_pos = pd.Series(np.arange(len(tickers)), index=tickers)
    ok = ext["date"].isin(d_pos.index) & ext["ticker"].isin(t_pos.index)
    print(f"external cases: {ok.sum()} of {len(ext)} match the universe")
    ext = ext[ok]
    di, ci = d_pos[ext["date"]].to_numpy(), t_pos[ext["ticker"]].to_numpy()
    return pd.DataFrame({"date": dates[di], "date_idx": di, "col": ci, "split": split.to_numpy()[di]})


if os.environ.get("P4_CASES_CSV"):
    CASES = cases_from_csv(os.environ["P4_CASES_CSV"], DATES, TICKERS, SPLIT)
    CASES = CASES[CASES["split"].isin(["val", "test"])].reset_index(drop=True)
else:
    CASES = pd.concat([make_cases(R_np, DATES, SEC_CODE, IS["val"], HIDE_PER_DAY, RANDOM_SEED + 1, "val"),
                       make_cases(R_np, DATES, SEC_CODE, IS["test"], HIDE_PER_DAY, RANDOM_SEED + 2, "test")],
                      ignore_index=True)
CASES["ticker"] = TICKERS[CASES["col"]]
CASES["sector"] = SECTOR.to_numpy()[CASES["col"]]
CASES["true_ret"] = R_np[CASES["date_idx"], CASES["col"]]
assert CASES["true_ret"].notna().all()
CASES[["split", "date", "ticker", "sector", "true_ret"]].to_csv(os.path.join(OUT_DIR, "p4_cases.csv"), index=False)
print(CASES.groupby("split").size().to_dict(), "hidden entries saved to p4_cases.csv")


def hide(R_np, cases):
    """The matrix every method sees: the true returns with the hidden entries removed."""
    X = R_np.copy()
    X[cases["date_idx"].to_numpy(), cases["col"].to_numpy()] = np.nan
    return X


X_VAL = hide(R_np, CASES[CASES["split"] == "val"])
X_TEST = hide(R_np, CASES[CASES["split"] == "test"])
VAL_CASES = CASES[CASES["split"] == "val"].reset_index(drop=True)
TEST_CASES = CASES[CASES["split"] == "test"].reset_index(drop=True)


def at_cases(P, cases):
    return P[cases["date_idx"].to_numpy(), cases["col"].to_numpy()]


def mae(P, cases):
    return float(np.mean(np.abs(at_cases(P, cases) - cases["true_ret"].to_numpy())))


# per-stock scaling from training dates only
MU = np.nanmean(R_np[IS["train"]], axis=0)
SD = np.nanstd(R_np[IS["train"]], axis=0)

# %% [markdown]
# ## Step 2 — Baselines: sector mean and peer regression
#
# Every method has a `predict(X)` that takes the visible matrix (NaN = hidden or not trading) and returns a
# full matrix of estimates. A hidden entry is NaN in `X`, so a "leave-one-out" sector average of `X` is
# automatically the average of the *other* observed sector peers.
#
# * **zero:** predict 0 (a sanity floor).
# * **market mean:** average same-day return of all other observed stocks.
# * **sector mean (the required baseline):** average same-day return of the other observed stocks in the
#   same sector.
# * **sector beta:** per stock, `a + b × (sector mean of the others)`, fitted by least squares on training
#   dates. Allows high- and low-beta members of a sector.
# * **peer ridge:** per stock, ridge regression on the standardised same-day returns of every other stock
#   (missing = 0), fitted on training dates. The penalty is chosen on the validation cases.

# %%
def loo_group_mean(X, codes):
    """For each entry, the mean of the other observed entries in its group that day."""
    obs = ~np.isnan(X)
    Xf = np.where(obs, X, 0.0)
    n_g = codes.max() + 1
    S = np.zeros((X.shape[0], n_g))
    C = np.zeros((X.shape[0], n_g))
    for g in range(n_g):
        cols = codes == g
        S[:, g] = Xf[:, cols].sum(axis=1)
        C[:, g] = obs[:, cols].sum(axis=1)
    S, C = S[:, codes], C[:, codes]
    S_other, C_other = S - Xf, C - obs
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(C_other > 0, S_other / C_other, np.nan)


class Zero:
    name = "zero"

    def predict(self, X):
        return np.zeros_like(X)


class MarketMean:
    name = "market_mean"

    def predict(self, X):
        return loo_group_mean(X, np.zeros(X.shape[1], dtype=int))


class SectorMean:
    name = "sector_mean"

    def __init__(self, sec_code):
        self.sec_code = sec_code

    def predict(self, X):
        return loo_group_mean(X, self.sec_code)


class SectorBeta:
    name = "sector_beta"

    def __init__(self, sec_code):
        self.sec_code = sec_code

    def fit(self, R_train):
        x_all = loo_group_mean(R_train, self.sec_code)
        n = R_train.shape[1]
        self.a, self.b = np.zeros(n), np.ones(n)
        for i in range(n):
            ok = ~np.isnan(R_train[:, i]) & ~np.isnan(x_all[:, i])
            if ok.sum() >= 60:
                self.b[i], self.a[i] = np.polyfit(x_all[ok, i], R_train[ok, i], 1)
        return self

    def predict(self, X):
        return self.a + self.b * loo_group_mean(X, self.sec_code)


class PeerRidge:
    """r_i = mu_i + sd_i * (c_i + sum_j w_ij z_j), w_ii = 0, z = standardised returns with missing -> 0."""
    name = "peer_ridge"

    def __init__(self, mu, sd, alphas=RIDGE_ALPHAS):
        self.mu, self.sd, self.alphas = mu, sd, alphas

    def _z(self, X):
        return np.nan_to_num((X - self.mu) / self.sd, nan=0.0)

    def fit(self, R_train):
        Z, obs = self._z(R_train), ~np.isnan(R_train)
        n = Z.shape[1]
        self.W = {a: np.zeros((n, n)) for a in self.alphas}
        self.c = {a: np.zeros(n) for a in self.alphas}
        for i in range(n):
            rows = obs[:, i]
            others = np.flatnonzero(np.arange(n) != i)
            A, y = Z[rows][:, others], Z[rows, i]
            A_mean, y_mean = A.mean(axis=0), y.mean()
            Ac, yc = A - A_mean, y - y_mean
            evals, evecs = np.linalg.eigh(Ac.T @ Ac)
            proj = evecs.T @ (Ac.T @ yc)
            for a in self.alphas:
                w = evecs @ (proj / (evals + a * len(y)))
                self.W[a][others, i] = w
                self.c[a][i] = y_mean - A_mean @ w
        self.alpha = self.alphas[0]
        return self

    def predict(self, X, alpha=None):
        a = self.alpha if alpha is None else alpha
        return self.mu + self.sd * (self.c[a] + self._z(X) @ self.W[a])


# %%
t0 = time.time()
R_TRAIN = np.where(IS["train"][:, None], R_np, np.nan)       # training rows only, other rows blank
METHODS = {"zero": Zero(), "market_mean": MarketMean(), "sector_mean": SectorMean(SEC_CODE),
           "sector_beta": SectorBeta(SEC_CODE).fit(R_TRAIN[IS["train"]]),
           "peer_ridge": PeerRidge(MU, SD).fit(R_TRAIN[IS["train"]])}
ridge_val = {a: mae(METHODS["peer_ridge"].predict(X_VAL, a), VAL_CASES) for a in RIDGE_ALPHAS}
METHODS["peer_ridge"].alpha = min(ridge_val, key=ridge_val.get)
print("peer ridge validation MAE by alpha:", {a: round(v, 5) for a, v in ridge_val.items()},
      "-> alpha =", METHODS["peer_ridge"].alpha)
print("validation MAE:", {k: round(mae(m.predict(X_VAL), VAL_CASES), 5) for k, m in METHODS.items()},
      f"({time.time() - t0:.1f}s)")

