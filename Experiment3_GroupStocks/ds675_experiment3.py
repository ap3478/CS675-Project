# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---

# %% [markdown]
# # DS675 Experiment 3 — Finding groups of stocks in the S&P 500
#
# **Research question:** do stocks with similar return histories fall into familiar sectors? Which pairs
# from different sectors keep moving together?
#
# This notebook starts from the course's worked reference
# ([`03-stock-groups-worked.ipynb`](03-stock-groups-worked.ipynb)) and runs it on the team's S&P 500 data,
# with GICS sectors from [`ref/sp500_sectors.csv`](../ref/sp500_sectors.csv). The baseline, the four-bit
# encoder and the scoring are the same as in the worked reference. Added here:
#
# 1. **Data prep** for the Kaggle file: Part 1 cleaning, one return column per ticker, sectors from the
#    reference file.
# 2. **Sector match as one number** per method: adjusted Rand index and purity.
# 3. **Reference correlations**, so "keep moving together" has a point of comparison: all cross-sector
#    pairs and all same-sector pairs over the same later windows.
# 4. **The pairs themselves:** which cross-sector pairs share a group, and which sector combinations recur.
# 5. **Sensitivity:** encoder seeds, formation window length, and formation dates rolled across the years.
#
# Optional reading: R. N. Mantegna,
# [*Hierarchical Structure in Financial Markets*](https://arxiv.org/abs/cond-mat/9802256) (1998).

# %%
import glob
import os
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import adjusted_rand_score
from sklearn.neural_network import MLPRegressor

try:
    from IPython.display import display
except ImportError:
    display = print

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)

# %% [markdown]
# ## Configuration
#
# The price file is found the same way as in Part 1 and Project 4: the `SP500_CSV` environment variable,
# then `/kaggle/input/`, then the current folder, its parent and their `data/` folders (largest CSV wins).
# The sector file is found through `SECTORS_CSV`, then `ref/sp500_sectors.csv` here or one folder up.
# On Kaggle or Colab, upload `sp500_sectors.csv` next to the notebook.

# %%
def find_csv():
    if os.environ.get("SP500_CSV"):
        return os.environ["SP500_CSV"]
    for pattern in ["/kaggle/input/**/*.csv", "./*.csv", "./data/*.csv", "../*.csv", "../data/*.csv"]:
        hits = [h for h in glob.glob(pattern, recursive=True)
                if not os.path.basename(h).startswith(("e3_", "p4_", "sp500_sectors"))]
        if hits:
            return max(hits, key=os.path.getsize)
    raise FileNotFoundError("No price CSV found. Put the Kaggle S&P 500 CSV in data/ or set SP500_CSV.")


def find_sectors_csv():
    if os.environ.get("SECTORS_CSV"):
        return os.environ["SECTORS_CSV"]
    for p in ["ref/sp500_sectors.csv", "../ref/sp500_sectors.csv", "sp500_sectors.csv",
              *glob.glob("/kaggle/input/**/sp500_sectors.csv", recursive=True)]:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("ref/sp500_sectors.csv not found. Set SECTORS_CSV or upload it next to the notebook.")


PRICE_CSV = find_csv()
SECTOR_CSV = find_sectors_csv()
OUT_DIR = os.environ.get("OUT_DIR", ".")
os.makedirs(OUT_DIR, exist_ok=True)

START_DATE = pd.Timestamp("2000-01-01")
EXCLUDE_TICKERS = ["CICC"]         # broken series, removed as in Part 1
SPIKE_LOG_RET = np.log(2.0)        # one-day >2x jump that fully reverses next day = bad print (Part 1)
MAX_ABS_RET = 1.0                  # daily |return| above 100% is treated as a data error -> missing
WINDOW = 100                       # formation and evaluation window, in trading days (as in the starter)
MIN_LATER_FRAC = 0.8               # a later-window correlation needs this share of days observed for both stocks
MODEL_SEED = 17                    # encoder seed (as in the worked reference)
N_BITS = 4                         # four hidden units -> up to 16 groups

SEEDS = list(range(10))            # sensitivity: encoder seeds on the main formation window
WINDOW_GRID = [60, 100, 250]       # sensitivity: formation window lengths
YEAR_LAG = 252                     # rolling runs: second evaluation window starts one year after formation

print("Prices: ", PRICE_CSV)
print("Sectors:", SECTOR_CSV)

# %% [markdown]
# ## Step 1 — Load and clean prices
#
# Cleaning follows Part 1: Adj Close only, duplicates dropped, non-positive prices removed, single-day bad
# prints removed, near-empty holiday dates dropped. Prices are pivoted to one column per ticker on a shared
# trading calendar, so a daily return always spans two consecutive trading days and a gap is never counted
# as one day's move.
#
# The starter requires a complete price panel. The S&P 500 file is not complete (stocks list later and
# a few days are missing), so instead each formation window keeps only the stocks with every return
# observed in that window (Step 3).

# %%
def load_returns(path, exclude=EXCLUDE_TICKERS):
    df = pd.read_csv(path, usecols=["Date", "Ticker", "Adj Close"])
    df["Date"] = pd.to_datetime(df["Date"], utc=True, format="mixed").dt.tz_localize(None).dt.normalize()
    df["Ticker"] = df["Ticker"].astype(str)
    df = df[~df["Ticker"].isin(exclude)]
    df = df.sort_values(["Ticker", "Date"]).drop_duplicates(["Ticker", "Date"], keep="last")
    df = df[df["Adj Close"] > 0]
    lp = np.log(df["Adj Close"])
    r_in = lp - lp.groupby(df["Ticker"]).shift(1)
    r_out = lp.groupby(df["Ticker"]).shift(-1) - lp
    spike = (((r_in > SPIKE_LOG_RET) & (r_out < -SPIKE_LOG_RET))
             | ((r_in < -SPIKE_LOG_RET) & (r_out > SPIKE_LOG_RET)))
    print(f"rows {len(df):,}, tickers {df['Ticker'].nunique()}, bad prints removed {int(spike.sum())}")
    px = df[~spike].pivot(index="Date", columns="Ticker", values="Adj Close").astype("float64")
    n = px.notna().sum(axis=1)
    px = px.loc[n >= 0.5 * n.rolling(21, min_periods=1).median()]
    returns = px / px.shift(1) - 1.0
    n_bad = int((returns.abs() > MAX_ABS_RET).sum().sum())
    returns = returns.mask(returns.abs() > MAX_ABS_RET)
    returns = returns.loc[returns.index >= START_DATE].iloc[1:]
    print(f"{n_bad} daily returns above {MAX_ABS_RET:.0%} set to missing")
    return returns


t0 = time.time()
returns_all = load_returns(PRICE_CSV)
print(f"returns: {returns_all.shape[0]:,} days x {returns_all.shape[1]} tickers, "
      f"{returns_all.index.min():%Y-%m-%d} to {returns_all.index.max():%Y-%m-%d} ({time.time() - t0:.1f}s)")

# %% [markdown]
# ## Step 2 — Sectors from `ref/sp500_sectors.csv`
#
# These are current GICS sectors applied to every year (for example, GOOGL and META were classed as
# Information Technology before the 2018 reshuffle). Ticker spellings are matched with `.`, `-` and `/`
# treated alike. Tickers missing from the file are dropped and listed; their sector is not guessed from
# returns, because that would build the answer into the test.

# %%
def norm_ticker(t):
    return str(t).upper().replace("-", ".").replace("/", ".")


lookup = pd.read_csv(SECTOR_CSV)
lookup.columns = [c.strip().lower() for c in lookup.columns]
lookup = lookup.assign(key=lookup["ticker"].map(norm_ticker)).drop_duplicates("key").set_index("key")["sector"]
sector_all = pd.Series({t: lookup.get(norm_ticker(t)) for t in returns_all.columns}, dtype=object)
no_sector = sorted(sector_all.index[sector_all.isna()])
stocks_all = returns_all.drop(columns=no_sector)
sector_all = sector_all.drop(no_sector)
print(f"{len(sector_all)} tickers with a sector; dropped without a sector: {no_sector or 'none'}")
display(sector_all.value_counts().rename("tickers").to_frame().T)

# %% [markdown]
# ## Step 3 — Windows and scoring
#
# As in the starter: dates split 60% train, 20% validation, 20% test, in time order. Groups are formed
# from the last `WINDOW` training days. They are inspected on the first `WINDOW` validation days and
# checked for persistence on the first `WINDOW` test days. Sector names are used only for scoring.
#
# **Universe of a formation window:** stocks with a sector and every return observed in that window
# (and some variation). Later windows do not filter the universe, which would use future data. A later
# correlation is computed for a pair only if both stocks are observed on at least `MIN_LATER_FRAC` of
# that window's days; pairs without one drop out of the counts.
#
# **Scores, for each grouping:**
#
# * **Adjusted Rand index (ARI)** between groups and sectors: 0 is chance agreement, 1 is groups equal
#   to sectors.
# * **Purity:** share of stocks whose group's most common sector is their own sector.
# * **Eligible pairs** and **mean later correlation** of cross-sector pairs that share a group, per later
#   window (the starter's score).
# * **References** over the same windows and universe: mean later correlation of *all* cross-sector
#   pairs and of all same-sector pairs. Grouped cross-sector pairs "keep moving together" only if they
#   stay above the all-cross-sector reference.

# %%
class Formation:
    """One formation window, its universe and the later windows it is scored on."""

    def __init__(self, stocks, sectors, form_end, window, eval_starts):
        history = stocks.iloc[form_end - window:form_end]
        keep = history.columns[history.notna().all() & history.std().gt(0)]
        self.history = history[keep]
        self.sectors = sectors.reindex(keep)
        self.tickers = keep
        n = len(keep)
        if n < 2:
            raise ValueError("Fewer than two stocks are fully observed in this formation window.")
        self.left, self.right = np.triu_indices(n, k=1)
        sec = self.sectors.to_numpy()
        self.cross_sector = sec[self.left] != sec[self.right]
        self.form_corr = self.history.corr().to_numpy()[self.left, self.right]
        min_obs = int(np.ceil(MIN_LATER_FRAC * window))
        self.later_corr = {}
        self.later_dates = {}
        for block, start in eval_starts.items():
            frame = stocks.iloc[start:start + window][keep]
            self.later_dates[block] = (frame.index.min(), frame.index.max())
            self.later_corr[block] = frame.corr(min_periods=min_obs).to_numpy()[self.left, self.right]
        self.period = f"{self.history.index.min():%Y-%m-%d} to {self.history.index.max():%Y-%m-%d}"

    def score(self, labels, method):
        labels = np.asarray(labels)
        if labels.shape != (len(self.tickers),):
            raise ValueError("Supply one group label per stock in the order of the formation universe.")
        same_group = labels[self.left] == labels[self.right]
        selected = self.cross_sector & same_group
        row = {"method": method, "groups": len(np.unique(labels)), "stocks": len(labels),
               "ARI": adjusted_rand_score(self.sectors, labels), "purity": purity(labels, self.sectors)}
        for block, corr in self.later_corr.items():
            ok = np.isfinite(corr)
            row[f"{block} pairs"] = int((selected & ok).sum())
            row[f"{block} mean corr"] = corr[selected & ok].mean() if (selected & ok).any() else np.nan
        return row

    def references(self):
        rows = []
        for name, mask in (("All cross-sector pairs", self.cross_sector),
                           ("All same-sector pairs", ~self.cross_sector)):
            row = {"method": name}
            for block, corr in self.later_corr.items():
                ok = mask & np.isfinite(corr)
                row[f"{block} pairs"] = int(ok.sum())
                row[f"{block} mean corr"] = corr[ok].mean() if ok.any() else np.nan
            rows.append(row)
        return rows

    def hierarchy(self, max_groups=2 ** N_BITS):
        distance = (1 - self.history.corr()).to_numpy().clip(0, 2)
        distance = 0.5 * (distance + distance.T)
        np.fill_diagonal(distance, 0)
        tree = linkage(squareform(distance), method="average")
        counts = range(1, min(max_groups, len(self.tickers)) + 1)
        return {k: cut_tree(tree, n_clusters=[k]).ravel() for k in counts}


def purity(labels, sectors):
    table = pd.crosstab(np.asarray(labels), np.asarray(sectors))
    return table.max(axis=1).sum() / table.to_numpy().sum()


def sector_table(labels, form):
    assignments = pd.Series(labels, index=form.tickers, name="group")
    return pd.crosstab(assignments, form.sectors.rename("sector"))


# %% [markdown]
# ### Main split (the starter's windows)

# %%
n_dates = len(stocks_all)
first_cut, second_cut = int(0.6 * n_dates), int(0.8 * n_dates)
window = min(WINDOW, first_cut, second_cut - first_cut, n_dates - second_cut)
main = Formation(stocks_all, sector_all, first_cut, window, {"validation": first_cut, "test": second_cut})
dates = stocks_all.index
print(f"train      {dates[0]:%Y-%m-%d} to {dates[first_cut - 1]:%Y-%m-%d}")
print(f"validation {dates[first_cut]:%Y-%m-%d} to {dates[second_cut - 1]:%Y-%m-%d}")
print(f"test       {dates[second_cut]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d}")
print(f"formation window {main.period} ({window} days): {len(main.tickers)} stocks fully observed, "
      f"{main.sectors.nunique()} sectors, {main.cross_sector.sum():,} cross-sector pairs")
for block, (a, b) in main.later_dates.items():
    print(f"{block:10s} window {a:%Y-%m-%d} to {b:%Y-%m-%d}")

# %% [markdown]
# ## Baseline · Correlation-based hierarchical clustering
#
# Distance 1 minus formation-window correlation, average linkage, cut at every group count from 1 to 16
# so the baseline can be matched to the number of groups the encoder occupies.

# %%
hierarchy = main.hierarchy()
baseline_scores = pd.DataFrame([main.score(labels, "Correlation hierarchy") for labels in hierarchy.values()])
display(baseline_scores.set_index("groups").drop(columns=["method", "stocks"]).round(3))
example_k = min(len(hierarchy), main.sectors.nunique())
print(f"Sector counts at {example_k} groups")
display(sector_table(hierarchy[example_k], main))

# %% [markdown]
# ## Experiment · Four-bit groups
#
# As in the worked reference: each stock's standardised formation history is one observation, an
# autoencoder with a 4-unit tanh hidden layer is fitted to reproduce it, and each hidden unit is split at
# its median across stocks. The four bits give up to 16 groups. Labels are frozen before any later window
# is scored, and the baseline is taken at the same number of occupied groups.

# %%
def four_bit_codes(history, seed=MODEL_SEED):
    x = ((history - history.mean()) / history.std()).T.to_numpy()
    encoder = MLPRegressor(hidden_layer_sizes=(N_BITS,), activation="tanh", learning_rate_init=0.01,
                           tol=0.0005, max_iter=750, random_state=seed).fit(x, x)
    hidden = np.tanh(x @ encoder.coefs_[0] + encoder.intercepts_[0])
    bits = (hidden >= np.median(hidden, axis=0)).astype(int)
    return bits @ (2 ** np.arange(N_BITS)[::-1])


def compare(form, seed=MODEL_SEED, hierarchy=None):
    """Encoder vs. the hierarchy at the same number of occupied groups, plus the reference rows."""
    codes = four_bit_codes(form.history, seed)
    hierarchy = hierarchy if hierarchy is not None else form.hierarchy()
    occupied = len(np.unique(codes))
    rows = [form.score(codes, "Four-bit encoder"), form.score(hierarchy[occupied], "Correlation hierarchy")]
    return codes, hierarchy[occupied], rows + form.references()


codes, matched, rows = compare(main, MODEL_SEED, hierarchy)
main_scores = pd.DataFrame(rows)
main_scores.round(4).to_csv(os.path.join(OUT_DIR, "e3_main_scores.csv"), index=False)
display(main_scores.set_index("method").round(3))

# %% [markdown]
# ### Sector composition
#
# Rows are groups, columns are sectors. A group that mirrors a sector has most of its stocks in one
# column.

# %%
for name, labels in (("Four-bit encoder", codes), ("Matched correlation hierarchy", matched)):
    print(name)
    display(sector_table(labels, main))

# %% [markdown]
# ## Which pairs from different sectors keep moving together?
#
# Every cross-sector pair the encoder puts in the same group, with its correlation in the formation
# window and both later windows, and whether the matched hierarchy also grouped it. Sorted by the lower
# of the two later correlations, so the top rows are the pairs that stayed together in both windows.

# %%
def pair_table(form, labels, other_labels=None):
    labels = np.asarray(labels)
    sel = form.cross_sector & (labels[form.left] == labels[form.right])
    a, b = form.left[sel], form.right[sel]
    out = pd.DataFrame({
        "ticker_a": form.tickers[a], "sector_a": form.sectors.to_numpy()[a],
        "ticker_b": form.tickers[b], "sector_b": form.sectors.to_numpy()[b],
        "group": labels[a], "formation corr": form.form_corr[sel],
    })
    for block, corr in form.later_corr.items():
        out[f"{block} corr"] = corr[sel]
    later = [f"{block} corr" for block in form.later_corr]
    out["min later corr"] = out[later].min(axis=1)
    if other_labels is not None:
        other_labels = np.asarray(other_labels)
        out["also in hierarchy group"] = other_labels[a] == other_labels[b]
    return out.sort_values("min later corr", ascending=False).reset_index(drop=True)


pairs = pair_table(main, codes, matched)
pairs.round(4).to_csv(os.path.join(OUT_DIR, "e3_cross_sector_pairs.csv"), index=False)
print(f"{len(pairs):,} cross-sector pairs share an encoder group; "
      f"{int(pairs['also in hierarchy group'].sum()):,} of them also share a hierarchy group")
display(pairs.head(20).round(3))

# %% [markdown]
# ### Which sector combinations recur?
#
# Grouped cross-sector pairs summarised by sector combination. **Lift** compares their mean test
# correlation with that of *every* pair from the same two sectors: above 0 means the encoder picked out
# pairs that kept moving together more than is typical for those sectors.

# %%
def sector_pair_summary(form, pairs, block="test"):
    sec = form.sectors.to_numpy()
    combo_all = pd.Series([" / ".join(sorted(p)) for p in zip(sec[form.left], sec[form.right])])
    corr = pd.Series(form.later_corr[block])
    base = corr[form.cross_sector].groupby(combo_all[form.cross_sector]).agg(["size", "mean"])
    base.columns = ["all pairs", f"all pairs mean {block} corr"]
    combo = pairs.apply(lambda r: " / ".join(sorted((r["sector_a"], r["sector_b"]))), axis=1)
    grouped = pairs.groupby(combo)[f"{block} corr"].agg(["size", "mean"])
    grouped.columns = ["grouped pairs", f"grouped mean {block} corr"]
    out = grouped.join(base)
    out["lift"] = out[f"grouped mean {block} corr"] - out[f"all pairs mean {block} corr"]
    return out.sort_values("grouped pairs", ascending=False)


combos = sector_pair_summary(main, pairs) if len(pairs) else pd.DataFrame()
combos.round(4).to_csv(os.path.join(OUT_DIR, "e3_sector_combinations.csv"))
display(combos.head(15).round(3))

# %% [markdown]
# ## Sensitivity
#
# ### Encoder seed
#
# The encoder is a small network fitted from a random start, so its groups can change with the seed.
# Same main formation window, `len(SEEDS)` seeds; each seed is compared with the hierarchy at its own
# number of occupied groups.

# %%
seed_rows = []
for seed in SEEDS:
    _, _, rows = compare(main, seed, hierarchy)
    seed_rows += [dict(r, seed=seed) for r in rows[:2]]
seed_scores = pd.DataFrame(seed_rows)
seed_scores.round(4).to_csv(os.path.join(OUT_DIR, "e3_seed_sensitivity.csv"), index=False)
cols = ["groups", "ARI", "purity", "validation pairs", "validation mean corr", "test pairs", "test mean corr"]
display(seed_scores.groupby("method")[cols].agg(["mean", "std"]).round(3))

# %% [markdown]
# ### Formation window length
#
# The starter's question: how sensitive is the result to a different formation window? Formation still
# ends where training ends; the evaluation windows have the same length as the formation window.

# %%
window_rows = []
for w in WINDOW_GRID:
    w = min(w, first_cut, second_cut - first_cut, n_dates - second_cut)
    form = Formation(stocks_all, sector_all, first_cut, w, {"validation": first_cut, "test": second_cut})
    _, _, rows = compare(form, MODEL_SEED)
    window_rows += [dict(r, window=w, formation=form.period) for r in rows]
window_scores = pd.DataFrame(window_rows)
window_scores.round(4).to_csv(os.path.join(OUT_DIR, "e3_window_sensitivity.csv"), index=False)
display(window_scores.set_index(["window", "method"]).drop(columns=["formation"]).round(3))

# %% [markdown]
# ### Formation date (rolling)
#
# One window is a thin basis for 200+ stocks, so the comparison is repeated with formation windows ending
# at the first trading day of every year. Each is scored on the next `WINDOW` days ("next") and on
# `WINDOW` days starting one year after formation ends ("year later"). Each run uses only the stocks fully
# observed in its own formation window.

# %%
year_starts = [int(np.searchsorted(dates, pd.Timestamp(f"{y}-01-01"))) for y in range(dates[0].year + 1, dates[-1].year + 1)]
roll_rows = []
t0 = time.time()
for end in year_starts:
    if end < WINDOW or end + YEAR_LAG + WINDOW > n_dates:
        continue
    form = Formation(stocks_all, sector_all, end, WINDOW, {"next": end, "year later": end + YEAR_LAG})
    _, _, rows = compare(form, MODEL_SEED)
    roll_rows += [dict(r, formation_end=dates[end - 1]) for r in rows]
rolling = pd.DataFrame(roll_rows)
rolling.to_csv(os.path.join(OUT_DIR, "e3_rolling.csv"), index=False, float_format="%.4f")
print(f"{rolling['formation_end'].nunique()} formation dates ({time.time() - t0:.1f}s)")
cols = ["groups", "ARI", "purity", "next pairs", "next mean corr", "year later pairs", "year later mean corr"]
display(rolling.groupby("method", sort=False)[cols].mean().round(3))

# %%
wide = rolling.pivot(index="formation_end", columns="method", values="year later mean corr")
ari = rolling.dropna(subset=["ARI"]).pivot(index="formation_end", columns="method", values="ARI")
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for name, style in (("Four-bit encoder", "o-"), ("Correlation hierarchy", "s-"),
                    ("All cross-sector pairs", "--"), ("All same-sector pairs", ":")):
    axes[0].plot(wide.index, wide[name], style, label=name, markersize=4)
axes[0].set_title("Grouped cross-sector pairs: correlation one year later")
axes[0].set_ylabel("mean correlation")
axes[0].legend(fontsize=8)
for name, style in (("Four-bit encoder", "o-"), ("Correlation hierarchy", "s-")):
    axes[1].plot(ari.index, ari[name], style, label=name, markersize=4)
axes[1].axhline(0, color="grey", lw=0.8)
axes[1].set_title("Agreement of groups with GICS sectors (ARI)")
axes[1].set_ylabel("adjusted Rand index")
axes[1].legend(fontsize=8)
for ax in axes:
    ax.set_xlabel("formation window end")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "e3_rolling.png"), dpi=120)
plt.show()

# %% [markdown]
# ## Interpreting the comparison
#
# Read the counts alongside the means: a missing mean means no measurable cross-sector pairs, and a mean
# over a handful of pairs is fragile. Questions to answer from the tables above:
#
# 1. **Familiar sectors:** how far above 0 is each method's ARI, and which sectors dominate single
#    groups in the composition tables? Sectors driven by one common factor (for example Utilities,
#    Energy, Real Estate) are expected to group most cleanly.
# 2. **Cross-sector pairs:** is the grouped pairs' later correlation above the all-cross-sector
#    reference, in both later windows and across most formation dates? The pair and sector-combination
#    tables name the pairs and sector combinations behind the result.
# 3. **Encoder vs. hierarchy:** at the same number of groups, which method matches sectors better, and
#    which finds cross-sector pairs that hold up later? Note the hierarchy often puts most stocks in one
#    large group plus a few small ones, which changes how many pairs it scores.
# 4. **Sensitivity:** do the conclusions survive other seeds, window lengths and formation dates?

# %%
summary = main_scores.set_index("method")
enc, hier = summary.loc["Four-bit encoder"], summary.loc["Correlation hierarchy"]
ref = summary.loc["All cross-sector pairs"]
print(f"Main formation window {main.period}, {len(main.tickers)} stocks, {int(enc['groups'])} occupied groups")
print(f"  ARI vs sectors: encoder {enc['ARI']:.3f}, hierarchy {hier['ARI']:.3f}")
for block in main.later_corr:
    print(f"  {block}: grouped cross-sector pairs mean corr encoder {enc[f'{block} mean corr']:.3f} "
          f"({int(enc[f'{block} pairs'])} pairs), hierarchy {hier[f'{block} mean corr']:.3f} "
          f"({int(hier[f'{block} pairs'])} pairs); all cross-sector pairs {ref[f'{block} mean corr']:.3f}")
roll = rolling.groupby("method", sort=False)["year later mean corr"].mean()
print(f"Rolling ({rolling['formation_end'].nunique()} formation dates), mean correlation one year later: "
      + ", ".join(f"{k} {v:.3f}" for k, v in roll.items()))
