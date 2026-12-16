# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
# ---

# %% [markdown]
# # DS675 Experiment 2 — How many factors does a day of returns need? Autoencoder vs PCA
#
# **Research question.** How accurately can a few factors reconstruct a *new* day of returns for 100 stocks,
# and does a nonlinear model (an autoencoder) improve on a linear one (PCA)?
#
# **Design.**
# * One row per trading day, one column per stock (100 stocks, balanced across the 11 GICS sectors, each with a
#   complete price history over the study period). Daily returns from Adj Close.
# * Time split: **train 2010–2018**, **validation 2019** (only for the autoencoder's early stopping),
#   **test 2020-01 → end of data**. Nothing from the validation or test period is used to fit anything else.
# * Each stock is standardised with its **training-period** mean and standard deviation (the same transform is
#   applied to validation and test days).
# * **PCA** (linear baseline) and **nonlinear autoencoders** (100 → 64 → k → 64 → 100, with ReLU or tanh units)
#   are fitted on the same training rows and reconstruct the same test days with k = 3, 5, 10 (plus 1, 2, 15, 20
#   for a smoother curve). Two activations are tried because daily returns have heavy tails: tanh units saturate
#   on extreme days, ReLU units do not.
# * A **linear autoencoder** (100 → k → 100, no activation) is also trained. In theory it can do no better than
#   PCA, so matching PCA is a check that the autoencoder training works and that the comparison is fair.
# * The metric is the **mean squared reconstruction error** on test days, in standardised units (1.0 = the
#   variance of a stock's daily return in the training period), plus R² = 1 − SSE / Σx² (share of test-day
#   variation reproduced).
# * Extension: where do PCA and the autoencoder differ most — which sectors, which stocks, which periods?

# %%
import copy
import glob
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor

warnings.filterwarnings("ignore", category=RuntimeWarning)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)

# %% [markdown]
# ## Configuration

# %%
def find_csv():
    """Env var SP500_CSV wins; otherwise look in Kaggle's input folder, then the current folder."""
    if os.environ.get("SP500_CSV"):
        return os.environ["SP500_CSV"]
    for pattern in ["/kaggle/input/**/*.csv", "./*.csv", "./data/*.csv"]:
        hits = sorted(glob.glob(pattern, recursive=True), key=os.path.getsize, reverse=True)
        if hits:
            return hits[0]
    raise FileNotFoundError("Set SP500_CSV or put the dataset CSV in ./ or ./data/")


DATA_PATH = find_csv()
OUT_DIR = os.environ.get("OUT_DIR", ".")
os.makedirs(OUT_DIR, exist_ok=True)

STUDY_START = "2010-01-01"          # first return used
TRAIN_END = "2018-12-31"            # train: STUDY_START .. TRAIN_END
VAL_END = "2019-12-31"              # validation: TRAIN_END .. VAL_END (autoencoder early stopping only)
                                    # test: after VAL_END to the end of the data
N_STOCKS = 100
MIN_COVERAGE = 0.995                # a stock must have prices on >= 99.5% of study days
EXCLUDE_TICKERS = ["CICC"]
K_LIST = [1, 2, 3, 5, 10, 15, 20]   # bottleneck sizes; 3, 5 and 10 are the ones the question asks about
K_MAIN = [3, 5, 10]
K_FOCUS = 5                         # bottleneck used for the sector / period breakdown
SEEDS = [0, 1, 2]                   # autoencoders are trained once per seed; results are averaged

AE_HIDDEN = 64                      # width of the layers around the bottleneck
AE_KINDS = {                        # name -> (activation, nonlinear architecture?)
    "AE (ReLU)": ("relu", True),
    "AE (tanh)": ("tanh", True),
    "AE (linear)": ("identity", False),   # check: should match PCA
}
AE_ALPHA = 1e-4                     # L2 penalty
AE_LR = 1e-3
AE_BATCH = 64
AE_MAX_EPOCHS = 400
AE_PATIENCE = 30                    # stop when validation MSE has not improved for this many epochs
print("Data file:", DATA_PATH)

# %% [markdown]
# ### Sector map
# The dataset has no sector column, so sectors are hand-coded from the GICS classification (as of 2026; edit if a
# company has been reclassified). Only tickers that are in the data and have full history are used.

# %%
SECTORS = {
    "Information Technology": "AAPL MSFT NVDA AVGO ORCL CRM ADBE AMD CSCO ACN IBM INTU NOW QCOM TXN AMAT MU LRCX KLAC ADI ANET PANW FTNT CRWD SNPS CDNS ROP ADSK MPWR MCHP NXPI APH TEL GLW HPQ HPE DELL WDC STX KEYS FICO IT CTSH ON TER ZBRA AKAM FFIV NTAP TYL PTC EPAM GDDY SMCI PLTR DDOG FSLR GEN JBL TRMB VRSN SWKS",
    "Communication Services": "GOOGL GOOG META NFLX DIS CMCSA T VZ TMUS CHTR EA TTWO WBD OMC IPG LYV FOXA FOX NWSA NWS MTCH PARA",
    "Consumer Discretionary": "AMZN TSLA HD MCD NKE SBUX LOW BKNG TJX MAR HLT ABNB CMG ORLY AZO ROST GM F YUM DHI LEN PHM NVR LVS MGM WYNN EXPE RCL CCL NCLH EBAY DRI BBY TSCO ULTA GPC LKQ POOL DPZ APTV BWA KMX HAS TPR RL GRMN DECK LULU",
    "Consumer Staples": "PG KO PEP COST WMT PM MO MDLZ CL KMB GIS KHC HSY STZ SYY KR ADM MNST KDP EL CHD CLX K CPB CAG SJM HRL MKC TSN TAP WBA DG DLTR TGT BG KVUE",
    "Energy": "XOM CVX COP EOG OXY DVN FANG APA SLB HAL BKR MPC VLO PSX WMB KMI OKE HES CTRA EQT MRO TRGP",
    "Financials": "JPM BAC WFC C GS MS SCHW BLK AXP USB PNC TFC COF BK STT MET PRU AIG ALL TRV CB PGR HIG MMC AON AJG SPGI MCO ICE CME NDAQ MSCI V MA PYPL FIS FI GPN BRK-B AFL L CINF TROW BEN IVZ NTRS KEY RF HBAN CFG FITB MTB ZION CMA SYF DFS AMP RJF WRB ACGL EG BRO CPAY",
    "Health Care": "UNH JNJ LLY PFE MRK ABBV TMO ABT DHR BMY AMGN GILD CVS CI ELV HUM CNC MOH MDT SYK BSX ISRG EW ZBH BDX BAX VRTX REGN BIIB MRNA IQV A MTD WAT IDXX RMD DXCM HCA UHS LH DGX CAH MCK COR HSIC ALGN COO HOLX TFX STE ZTS INCY CRL WST PODD TECH VTRS DVA BIO GEHC SOLV",
    "Industrials": "CAT DE HON GE RTX LMT BA UPS FDX UNP CSX NSC MMM ETN EMR ITW PH ROK AME DOV CMI PCAR GD NOC LHX TDG HWM CARR OTIS TT JCI LII GWW FAST URI WM RSG CTAS PAYX ADP VRSK EFX CPRT ODFL JBHT CHRW EXPD DAL UAL LUV AAL ALK SWK SNA IR XYL PNR AOS MAS ALLE WAB J PWR BLDR HII TXT NDSN IEX GNRC LDOS BR ROL AXON FTV DAY PAYC",
    "Materials": "LIN APD SHW ECL DD DOW PPG NEM FCX NUE STLD VMC MLM IP PKG BALL AVY ALB CF MOS CE EMN IFF LYB CTVA AMCR SEE",
    "Real Estate": "PLD AMT CCI EQIX SPG PSA O WELL DLR AVB EQR VTR ESS MAA UDR ARE BXP HST KIM REG FRT SBAC EXR IRM VICI INVH CPT CBRE CSGP",
    "Utilities": "NEE DUK SO D AEP EXC SRE XEL ED PEG WEC ES EIX DTE ETR FE PPL AEE CMS CNP NI LNT EVRG ATO PNW AES NRG CEG AWK PCG",
}
SECTOR_OF = {t: s for s, ts in SECTORS.items() for t in ts.split()}

# %% [markdown]
# ## 1. Build the day × stock return matrix

# %%
def load_prices(path):
    df = pd.read_csv(path, usecols=lambda c: c in {"Date", "Ticker", "Close", "Adj Close", "Volume"})
    df["Date"] = pd.to_datetime(df["Date"], utc=True, format="mixed").dt.tz_localize(None).dt.normalize()
    df["Ticker"] = df["Ticker"].astype(str)
    df = df[~df["Ticker"].isin(EXCLUDE_TICKERS)]
    df = df[df["Date"] >= pd.Timestamp(STUDY_START) - pd.Timedelta(days=10)]
    df = df[df["Adj Close"] > 0].drop_duplicates(["Ticker", "Date"], keep="last")
    return df


def select_stocks(df, n=N_STOCKS, min_cov=MIN_COVERAGE):
    """Balanced across sectors: round-robin over sectors, most heavily traded first within each sector."""
    px = df.pivot(index="Date", columns="Ticker", values="Adj Close").loc[STUDY_START:]
    # calendar days where most stocks report (drops holiday artefact rows)
    n_rep = px.notna().sum(axis=1)
    px = px[n_rep >= 0.5 * n_rep.median()]
    coverage = px.notna().mean()
    dv = (df.assign(dv=df["Close"] * df["Volume"]) if "Volume" in df else df.assign(dv=1.0)) \
        .groupby("Ticker")["dv"].median()
    cand = pd.DataFrame({"coverage": coverage, "dollar_volume": dv}).dropna(subset=["coverage"])
    cand["sector"] = cand.index.map(SECTOR_OF)
    cand = cand[(cand["coverage"] >= min_cov) & cand["sector"].notna()]
    queues = {s: list(g.sort_values("dollar_volume", ascending=False).index) for s, g in cand.groupby("sector")}
    chosen = []
    while len(chosen) < n and any(queues.values()):
        for s in sorted(queues):
            if queues[s] and len(chosen) < n:
                chosen.append(queues[s].pop(0))
    return px[chosen], cand.loc[chosen, "sector"]


raw = load_prices(DATA_PATH)
px, sector = select_stocks(raw)
rets = px.pct_change().iloc[1:]
print(f"{rets.shape[1]} stocks, {len(rets)} trading days, {rets.index.min().date()} to {rets.index.max().date()}")
print(f"missing returns: {rets.isna().mean().mean():.3%} (filled with the training mean = 0 after "
      "standardising, and left out of every error)")
sector.value_counts().rename("stocks").to_frame().T

# %% [markdown]
# ## 2. Time split and train-period standardisation

# %%
train_mask = rets.index <= TRAIN_END
val_mask = (rets.index > TRAIN_END) & (rets.index <= VAL_END)
test_mask = rets.index > VAL_END

mu = rets[train_mask].mean()
sd = rets[train_mask].std()
Z = (rets - mu) / sd                       # training mean and SD only
observed = Z.notna().to_numpy()
Zf = Z.fillna(0.0)

X_train, X_val, X_test = (Zf[m].to_numpy() for m in (train_mask, val_mask, test_mask))
O_train, O_val, O_test = (observed[m] for m in (train_mask, val_mask, test_mask))
test_dates = rets.index[test_mask]
print(f"train {X_train.shape[0]} days ({rets.index[train_mask].min().date()}–{rets.index[train_mask].max().date()}), "
      f"validation {X_val.shape[0]} days, test {X_test.shape[0]} days "
      f"({test_dates.min().date()}–{test_dates.max().date()})")
print(f"test-period variance in training units: {np.mean(X_test[O_test] ** 2):.2f} "
      "(> 1 means test days are more volatile than training days)")


def mse(X, Xhat, obs):
    return float(np.mean((X - Xhat)[obs] ** 2))


def r2(X, Xhat, obs):
    return 1.0 - np.sum((X - Xhat)[obs] ** 2) / np.sum(X[obs] ** 2)

# %% [markdown]
# ## 3. Baseline: PCA fitted on the training days

# %%
pca_full = PCA().fit(X_train)
pca_rec = {}
rows = []
for k in K_LIST:
    p = PCA(n_components=k).fit(X_train)
    rec_tr = p.inverse_transform(p.transform(X_train))
    rec_te = p.inverse_transform(p.transform(X_test))
    pca_rec[k] = rec_te
    rows.append({"model": "PCA", "k": k, "seed": 0, "train_mse": mse(X_train, rec_tr, O_train),
                 "test_mse": mse(X_test, rec_te, O_test), "test_r2": r2(X_test, rec_te, O_test)})
pca_results = pd.DataFrame(rows)
print("Share of training variance explained by the first components:",
      ", ".join(f"{k}: {pca_full.explained_variance_ratio_[:k].sum():.1%}" for k in K_MAIN))
pca_results

# %% [markdown]
# ## 4. Autoencoders
# `MLPRegressor` trained to output its own input is an autoencoder: the narrow middle layer is the bottleneck.
# Training runs one epoch at a time and keeps the weights with the lowest **validation-year** MSE (early stopping).

# %%
def train_autoencoder(k, seed, activation="relu", nonlinear=True):
    hidden = (AE_HIDDEN, k, AE_HIDDEN) if nonlinear else (k,)
    m = MLPRegressor(hidden_layer_sizes=hidden, activation=activation,
                     solver="adam", alpha=AE_ALPHA, learning_rate_init=AE_LR, batch_size=AE_BATCH,
                     shuffle=True, random_state=seed)
    best, best_val, wait, epochs = None, np.inf, 0, 0
    for epoch in range(AE_MAX_EPOCHS):
        m.partial_fit(X_train, X_train)
        v = mse(X_val, m.predict(X_val), O_val)
        epochs = epoch + 1
        if v < best_val - 1e-6:
            best_val, wait = v, 0
            best = (copy.deepcopy(m.coefs_), copy.deepcopy(m.intercepts_))
        else:
            wait += 1
            if wait >= AE_PATIENCE:
                break
    m.coefs_, m.intercepts_ = best
    return m, best_val, epochs


t0 = time.time()
ae_rows, ae_sqerr = [], {}
for kind, (act, nonlin) in AE_KINDS.items():
    for k in K_LIST:
        for seed in SEEDS:
            m, v, ep = train_autoencoder(k, seed, activation=act, nonlinear=nonlin)
            rec_tr, rec_te = m.predict(X_train), m.predict(X_test)
            ae_rows.append({"model": kind, "k": k, "seed": seed, "train_mse": mse(X_train, rec_tr, O_train),
                            "val_mse": v, "test_mse": mse(X_test, rec_te, O_test),
                            "test_r2": r2(X_test, rec_te, O_test), "epochs": ep})
            if nonlin and k == K_FOCUS:
                ae_sqerr.setdefault(kind, []).append(np.where(O_test, (X_test - rec_te) ** 2, np.nan))
    print(f"{kind}: done ({time.time() - t0:.0f}s)")
ae_results = pd.DataFrame(ae_rows)

# %% [markdown]
# ## 5. Results: reconstruction error on later (test) days

# %%
results = pd.concat([pca_results, ae_results], ignore_index=True)
summary = results.groupby(["model", "k"]).agg(
    test_mse=("test_mse", "mean"), test_mse_sd=("test_mse", "std"), test_r2=("test_r2", "mean"),
    train_mse=("train_mse", "mean")).reset_index()
table = summary.pivot(index="k", columns="model", values="test_mse")
for kind in ["AE (ReLU)", "AE (tanh)"]:
    table[f"{kind} vs PCA, %"] = 100 * (table[kind] - table["PCA"]) / table["PCA"]
table["linear AE − PCA"] = table["AE (linear)"] - table["PCA"]
zero_mse = mse(X_test, np.zeros_like(X_test), O_test)
print(f"Reference: predicting 0 (no factors) gives test MSE {zero_mse:.3f}")
print("Test MSE in standardised units (mean over seeds for the autoencoders):")
table.round(4)

# %%
print("Seed-to-seed spread of the autoencoders (SD of test MSE over seeds) and test R²:")
summary[summary["model"] != "PCA"].pivot(index="k", columns="model", values=["test_mse_sd", "test_r2"]).round(4)

# %%
try:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5))
    style = {"PCA": dict(color="#555555", marker="o", lw=2),
             "AE (ReLU)": dict(color="#1f6fd1", marker="s"),
             "AE (tanh)": dict(color="#e08a2c", marker="D"),
             "AE (linear)": dict(color="#9bbbe6", marker="^", ls="--")}
    for name, g in summary.groupby("model"):
        g = g.sort_values("k")
        label = "AE (linear) — check, should overlap PCA" if name == "AE (linear)" else name
        ax.errorbar(g["k"], g["test_mse"], yerr=g["test_mse_sd"].fillna(0), label=label, capsize=3, **style[name])
    ax.axhline(zero_mse, color="grey", lw=0.8, ls=":")
    ax.text(K_LIST[-1], zero_mse, " no factors", va="bottom", ha="right", color="grey", fontsize=9)
    for k in K_MAIN:
        ax.axvline(k, color="#dddddd", lw=0.8, zorder=0)
    ax.set_xlabel("number of values kept (PCA components / bottleneck units)")
    ax.set_ylabel("test MSE (standardised units)")
    ax.set_title(f"Reconstructing {test_dates.min().year}–{test_dates.max().year} daily returns of "
                 f"{X_test.shape[1]} stocks")
    ax.set_xticks(K_LIST)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "ae_vs_pca_test_mse.png"), dpi=130)
    plt.show()
except ImportError:
    pass

# %% [markdown]
# ## 6. Extension: where do the methods differ most?
# For one bottleneck size (`K_FOCUS`) we compare squared errors cell by cell (stock × test day), using the
# nonlinear autoencoder with the lower **validation** MSE (the test years play no part in that choice).
# Positive differences mean the autoencoder reconstructs **worse** than PCA.

# %%
val_by_kind = ae_results[(ae_results["k"] == K_FOCUS) & ae_results["model"].isin(ae_sqerr)] \
    .groupby("model")["val_mse"].mean()
AE_FOCUS = val_by_kind.idxmin()
print(f"validation MSE at k = {K_FOCUS}: {val_by_kind.round(4).to_dict()} → breakdown uses {AE_FOCUS}")
pca_sq = np.where(O_test, (X_test - pca_rec[K_FOCUS]) ** 2, np.nan)
ae_sq = np.nanmean(np.stack(ae_sqerr[AE_FOCUS]), axis=0)      # average over seeds
diff = pd.DataFrame(ae_sq - pca_sq, index=test_dates, columns=rets.columns)
total_gap = np.nanmean(diff.to_numpy())
print(f"{AE_FOCUS}, k = {K_FOCUS}: average test MSE PCA {np.nanmean(pca_sq):.4f}, AE {np.nanmean(ae_sq):.4f}, "
      f"gap (AE − PCA) {total_gap:+.4f}")

# by sector: mean gap and each sector's share of the total gap
cell_counts = diff.notna().sum()
by_stock = pd.DataFrame({"sector": sector, "pca_mse": np.nanmean(pca_sq, axis=0), "ae_mse": np.nanmean(ae_sq, axis=0),
                         "gap": diff.mean(), "gap_sum": diff.sum()}, index=rets.columns)
by_sector = by_stock.groupby("sector").agg(stocks=("gap", "size"), pca_mse=("pca_mse", "mean"),
                                           ae_mse=("ae_mse", "mean"), gap=("gap", "mean"), gap_sum=("gap_sum", "sum"))
by_sector["share_of_total_gap"] = by_sector["gap_sum"] / by_sector["gap_sum"].sum()
by_sector["gap_without_this_sector"] = [
    np.nanmean(diff.loc[:, by_stock["sector"] != s].to_numpy()) for s in by_sector.index]
by_sector.drop(columns="gap_sum").sort_values("gap", ascending=False).round(4)

# %%
print("Stocks where the autoencoder does much worse (top) and much better (bottom) than PCA:")
pd.concat([by_stock.sort_values("gap", ascending=False).head(8),
           by_stock.sort_values("gap").head(8)]).round(4)

# %%
daily_gap = diff.mean(axis=1)
by_year = pd.DataFrame({
    "days": daily_gap.groupby(daily_gap.index.year).size(),
    "pca_mse": pd.Series(np.nanmean(pca_sq, axis=1), index=test_dates).groupby(test_dates.year).mean(),
    "ae_mse": pd.Series(np.nanmean(ae_sq, axis=1), index=test_dates).groupby(test_dates.year).mean(),
    "gap": daily_gap.groupby(daily_gap.index.year).mean()})
by_year["share_of_total_gap"] = daily_gap.groupby(daily_gap.index.year).sum() / daily_gap.sum()
by_year["gap_without_this_year"] = [daily_gap[daily_gap.index.year != y].mean() for y in by_year.index]
by_year.round(4)

# %%
top = daily_gap.abs().sort_values(ascending=False)
n1 = max(1, int(round(0.01 * len(top))))
print(f"The {n1} days with the largest |gap| (1% of test days) carry "
      f"{daily_gap[top.index[:n1]].sum() / daily_gap.sum():.0%} of the total gap; without them the gap is "
      f"{daily_gap.drop(top.index[:n1]).mean():+.4f} (vs {daily_gap.mean():+.4f}).")
crash = (daily_gap.index >= "2020-02-15") & (daily_gap.index <= "2020-04-30")
print(f"COVID crash window (15 Feb – 30 Apr 2020): gap {daily_gap[crash].mean():+.4f} on {crash.sum()} days; "
      f"gap without it {daily_gap[~crash].mean():+.4f}.")
print("\nDays where the methods differ most:")
pd.DataFrame({"gap": daily_gap[top.index[:10]],
              "pca_mse": pd.Series(np.nanmean(pca_sq, axis=1), index=test_dates)[top.index[:10]],
              "ae_mse": pd.Series(np.nanmean(ae_sq, axis=1), index=test_dates)[top.index[:10]],
              "mean |z| that day": pd.Series(np.nanmean(np.abs(np.where(O_test, X_test, np.nan)), axis=1),
                                             index=test_dates)[top.index[:10]]}).round(3)

# %%
try:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5), gridspec_kw={"width_ratios": [1, 1.6]})
    s = by_sector.sort_values("gap")
    ax[0].barh(s.index, s["gap"], color=np.where(s["gap"] > 0, "#c0504d", "#4f81bd"))
    ax[0].axvline(0, color="black", lw=0.8)
    ax[0].set_title(f"AE − PCA test MSE by sector (k = {K_FOCUS})")
    m = daily_gap.resample("ME").mean()
    ax[1].bar(m.index, m.values, width=20, color=np.where(m.values > 0, "#c0504d", "#4f81bd"))
    ax[1].axhline(0, color="black", lw=0.8)
    ax[1].set_title(f"AE − PCA test MSE by month (k = {K_FOCUS}); red = autoencoder worse")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "ae_vs_pca_where.png"), dpi=130)
    plt.show()
except ImportError:
    pass

# %%
results.to_csv(os.path.join(OUT_DIR, "ae_vs_pca_results_by_seed.csv"), index=False)
table.to_csv(os.path.join(OUT_DIR, "ae_vs_pca_summary.csv"))
by_sector.to_csv(os.path.join(OUT_DIR, "ae_vs_pca_by_sector.csv"))
by_year.to_csv(os.path.join(OUT_DIR, "ae_vs_pca_by_year.csv"))
pd.DataFrame({"sector": sector}).to_csv(os.path.join(OUT_DIR, "ae_vs_pca_stocks.csv"))
print("saved results to", os.path.abspath(OUT_DIR))
