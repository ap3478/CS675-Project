# DS675 Mini Project — Relative Stock Returns on S&P 500 Data

**Group:** Eapen Abraham, Ketan Verma, Pothuri Aditya, Veerasingam Agileswaran

**Question:** over the next 5 trading days, will a given stock do better or worse than the median S&P 500 stock?

Each stock on each day gets the label `1` if its 5-day forward return (Adj Close) is above that day's
median across all stocks, else `0`. About half the stocks are `1` every day, so random guessing scores 50%
and anything reliably above that is real skill.

## Final presentation and report

- **Presentation (15 slides):** [`docs/final/DS675_Final_Presentation.pdf`](docs/final/DS675_Final_Presentation.pdf),
  with [speaker notes](docs/final/DS675_Final_Presentation_notes.md)
- **Final analysis report:** [`docs/final/DS675_Final_Report.pdf`](docs/final/DS675_Final_Report.pdf)
  (also as [Markdown](docs/final/DS675_Final_Report.md)): all five studies, what they agree on, limitations,
  and a review of this repository

## Experiments and notebooks

| Study | Question | Notebook (no outputs) | Script | Run with outputs | Write-up |
|---|---|---|---|---|---|
| Part 1 | Will a stock beat the median stock over 5 days? | [`ds675_part1.ipynb`](ds675_part1.ipynb) | [`ds675_part1.py`](ds675_part1.py) | [Kaggle run, 23 Nov 2026](runs/ds675_part1_kaggle_run_2026-11-23.ipynb) | [`docs/part1_results.md`](docs/part1_results.md) ([PDF](docs/part1_results.pdf)) |
| Experiment 2 | How many factors rebuild a day of returns? PCA vs autoencoders | [`ds675_experiment2.ipynb`](Experiment2_FactorReconstruction/ds675_experiment2.ipynb) | [`ds675_experiment2.py`](Experiment2_FactorReconstruction/ds675_experiment2.py) | [Kaggle run, 16 Dec 2026](runs/ds675_experiment2_run_2026-12-16.ipynb) | [`Experiment2.md`](Experiment2_FactorReconstruction/Experiment2.md) ([PDF](Experiment2_FactorReconstruction/Experiment2_results.pdf)) |
| Experiment 3 | Do similar stocks fall into familiar sectors? | [`ds675_experiment3.ipynb`](Experiment3_GroupStocks/ds675_experiment3.ipynb) | [`ds675_experiment3.py`](Experiment3_GroupStocks/ds675_experiment3.py) | [Run, 16 Dec 2026](runs/ds675_experiment3_run_2026-12-16.ipynb) | [`Experiment3.md`](Experiment3_GroupStocks/Experiment3.md), [`Experiment3_results.md`](Experiment3_GroupStocks/Experiment3_results.md) |
| Project 4 | Can same-day peers recover a hidden or noisy return? | [`ds675_project4.ipynb`](ds675_project4.ipynb) | [`ds675_project4.py`](ds675_project4.py) | – | [`docs/project4_results.md`](docs/project4_results.md) |
| Milestone project | Next-day ranking with earnings data, side studies, web app | [submodule `cs675_milestone_project`](https://github.com/av477/cs675_milestone_project) | | | its `README.md` and `results/*/FINDINGS.md` |

Experiment 3 also has the step-by-step notebooks [`03-stock-groups.ipynb`](Experiment3_GroupStocks/03-stock-groups.ipynb)
and [`03-stock-groups-worked.ipynb`](Experiment3_GroupStocks/03-stock-groups-worked.ipynb).

## Results so far (Kaggle run, 23 November 2026)

| Model | AUC | Mean IC | Years IC > 0 | Long-short after costs |
|---|---|---|---|---|
| Ensemble (logistic + LightGBM) | 0.5159 | 0.0328 | 22/22 | 4.1% / year |
| LightGBM | 0.5156 | 0.0315 | 22/22 | 4.5% / year |
| Logistic regression | 0.5149 | 0.0300 | 22/22 | 2.6% / year |
| 1-week reversal | 0.5090 | 0.0199 | 20/22 | — |
| Random | 0.4993 | −0.0021 | 7/22 | — |

Small but consistent skill in every out-of-sample year 2005–2026; trading costs (0.10% per dollar traded,
about 63% weekly turnover) take most of the profit.

- **Full write-up of every analysis:** [`docs/part1_results.md`](docs/part1_results.md)
  (also as [PDF](docs/part1_results.pdf)), with charts.
- **The run with all outputs:** [`runs/ds675_part1_kaggle_run_2026-11-23.ipynb`](runs/ds675_part1_kaggle_run_2026-11-23.ipynb).

## What's in this repo

| File | What it does |
|---|---|
| `ds675_part1.ipynb` | The main notebook (73 cells, no outputs): every analysis below |
| `ds675_part1.py` | The same code as a plain Python script, paired with the notebook via jupytext |
| `runs/ds675_part1_kaggle_run_2026-11-23.ipynb` | The notebook as run on Kaggle on the real data, **with all outputs** |
| `docs/part1_results.md` / `.pdf` | Results report: what each analysis does, its results and what they mean (charts in `docs/figures/`) |
| `tests/test_no_lookahead.py` | Checks that features use no future data, labels are correct and folds don't overlap |
| `tests/make_synthetic.py` | Builds a fake dataset with the same columns and quirks, for testing without the real file |
| `requirements.txt` | Python packages |
| `ds675_project4.ipynb` / `.py` | **Project 4:** recovering a hidden or noisy daily return from same-day peer returns (sector mean, peer regression, masked denoising autoencoder, noise removal) |
| `ref/sp500_sectors.csv` | GICS sector of every S&P 500 ticker (used by Project 4 and Experiment 3; the dataset has no sector column) |
| `tests/test_project4.py` | Project 4 checks: chronological split, fixed hidden entries, no leakage of hidden values |
| `docs/project4_results.md` | Project 4 method and results |
| `Experiment3_GroupStocks/ds675_experiment3.ipynb` / `.py` | **Experiment 3:** finding groups of stocks from return histories (correlation hierarchy vs. four-bit encoder), scored against GICS sectors |
| `Experiment3_GroupStocks/Experiment3_results.md` | Experiment 3 method and results |
| `Experiment3_GroupStocks/03-stock-groups*.ipynb` | Course starter and worked reference notebooks that Experiment 3 is built from |
| `runs/ds675_experiment3_run_2026-12-16.ipynb` | Experiment 3 run on the real data, **with all outputs** |
| `Experiment2_FactorReconstruction/ds675_experiment2.ipynb` / `.py` | **Experiment 2:** how many factors reconstruct a new day of returns for 100 stocks; PCA vs. ReLU, tanh and linear autoencoders |
| `Experiment2_FactorReconstruction/Experiment2.md` / `Experiment2_results.pdf` | Experiment 2 overview, how to run, and a two-page results write-up |
| `runs/ds675_experiment2_run_2026-12-16.ipynb` | Experiment 2 run on the real data, **with all outputs** |
| `tests/make_synthetic_factors.py` | Synthetic prices with a known factor structure (market + sectors), for testing Experiment 2 |

### Sections of the notebook

| Section | Milestone step | What it does |
|---|---|---|
| Configuration | — | Settings (dates, horizon, excluded tickers, model options) |
| Step 1 — Load and clean | 1 | Adj Close for all returns, zero prices → missing, duplicates dropped, single-day bad prints removed, `CICC` excluded, data from 2000 (plus warm-up); lists tickers with one-day moves > 100% for review |
| Step 2 — Label | 2 | 5-day forward return vs. that day's cross-sectional median |
| Step 3 — Features | 3 | 16 features from past prices only (returns, momentum, volatility, volume, size, RSI, MACD, Bollinger %B, 52-week high), each ranked among all stocks that day |
| Step 5 — Walk-forward folds | 5 | Train on years ≤ Y, tune on Y+1, test on Y+2; same cutoffs for every stock; 5-day purge. 22 test years (2005–2026) |
| Steps 6, 8 — Baselines and metrics | 6, 8 | Random, 12-1 momentum, 1-month momentum, 1-week reversal, logistic regression; accuracy, AUC, rank IC, IC t-stat, top-minus-bottom decile spread |
| Predicting the past | 8 | Saves every out-of-sample prediction (`oos_predictions.csv.gz`) |
| Look up one stock | — | Predictions vs. what happened for any ticker and period, label check against the median stock, hit rate by model confidence, best/worst 10 stocks, accuracy by company size |
| Backtest | 9 | Weekly long-short top/bottom 10%, 0.10% cost per dollar traded; long-only and all-stocks comparisons; yearly returns and growth chart |
| PCA | — | PCA on the 16 features (variance, loadings, models on k components, refit inside each fold) and on daily returns (market factor, sector-like components, nearest peers of a stock, market factor by year) |
| Step 7a — LightGBM | 7 | Gradient-boosted trees on the same folds with early stopping; ensemble with logistic regression; feature importance; backtest comparison |

Still to come: peer-group clustering (Step 4), the LSTM (Step 7b).

### Child project: `cs675_milestone_project/` (git submodule)

[`cs675_milestone_project/`](https://github.com/av477/cs675_milestone_project) is a separate
repository linked here as a git submodule. It extends the analysis with:

- **Next-day walk-forward K-fold backtest** of OLS, Ridge, Lasso, logistic regression,
  Random Forest and LightGBM on 12 price features plus 3 **earnings-release features**.
- **SEC EDGAR earnings dates** (8-K Item 2.02) for all 232 tickers, timed so after-close
  releases count from the next trading day.
- **Earnings event study:** how stocks move around releases, which stocks beat the market
  most often on earnings days, and whether some quarters are better.
- **1-, 5- and 10-year price projections** for 10 stocks, with ranges, checked against
  what actually happened.

See its [README](https://github.com/av477/cs675_milestone_project#readme) for how to run it.

After cloning this repo, fetch the submodule with:

```bash
git submodule update --init
```

Or clone both at once with `git clone --recurse-submodules https://github.com/ap3478/CS675-Project.git`.
To move the link to the submodule's latest commit, run
`git submodule update --remote cs675_milestone_project`, then commit the change here.

## Project 4 — Recovering missing or noisy returns

**Question:** how well can you recover one stock's daily return when you can observe what its peers did that day?

[`ds675_project4.ipynb`](ds675_project4.ipynb) hides one known return per validation/test day (fixed, saved
to `p4_cases.csv`), gives every method the other stocks' same-day returns, and scores mean absolute error
on the hidden entries only. Errors are also broken down by sector and by the size of the hidden return.

| Step | What it does |
|---|---|
| 1 | Daily Adj Close returns (Part 1 cleaning), GICS sectors from `ref/sp500_sectors.csv`, year-based train / validation / test split, one hidden entry per day among stocks with at least one observed sector peer |
| 2 | Baselines: **sector mean** (required), zero, market mean, per-stock beta on the sector mean, ridge regression on all peers |
| 3 | Masked denoising autoencoder (returns + mask in, all returns out), trained by hiding random entries on training days |
| 4 | Test MAE with bootstrap intervals vs. sector mean, by sector, by size of the hidden return |
| 5 | Extension: Gaussian noise on observed returns; leave noisy vs. shrink to zero vs. shrink to sector mean (factors chosen on validation days) vs. a DAE denoiser |

Run it like Part 1 (same CSV lookup). On Kaggle or Colab, also upload `ref/sp500_sectors.csv` next to the
notebook. Without it, sectors are inferred from return correlations. With no CSV at all (or `SIMULATE=1`), it
runs on a built-in simulated market with known sectors. Full run: about 5 minutes on a CPU.

```bash
SP500_CSV=data/<file>.csv OUT_DIR=results MPLBACKEND=Agg python ds675_project4.py
python tests/test_project4.py        # ~15 s on the simulated market; expected last line: ALL CHECKS PASSED
```

Outputs: `p4_cases.csv` (the fixed hidden entries), `p4_test_predictions.csv`, `p4_summary.csv`,
`p4_by_sector.csv`, `p4_by_size.csv`, `p4_noise_summary.csv` and two charts. To score another model (e.g.
from the course starter notebook) on exactly the same entries, use `p4_cases.csv`. To make this notebook use
cases from elsewhere, set `P4_CASES_CSV` to a file with `date,ticker` columns.
**Result (real data, test 2019–2026, 1,925 hidden returns):** sector mean MAE 1.067%; ridge regression on all
peers 0.998% (−6.5% vs. sector mean); masked autoencoder 1.022% (−4.2%); guessing zero 1.425%. In the
noise extension the denoising autoencoder beats shrinkage at every noise level (15–22% lower error than
shrinking toward zero). Full write-up: [`docs/project4_results.md`](docs/project4_results.md).

## Experiment 2 — How many factors does a day of returns need?

**Question:** how accurately can a few factors reconstruct a new day of returns for 100 stocks, and does a
nonlinear model (an autoencoder) improve on a linear one (PCA)?

[`Experiment2_FactorReconstruction/ds675_experiment2.ipynb`](Experiment2_FactorReconstruction/ds675_experiment2.ipynb)
uses 100 stocks with complete history 2010–2026, balanced across sectors; trains on 2010–2018 (2019 only stops
autoencoder training) and reconstructs 2020–2026 days, each stock standardised with its training mean and SD.
It compares PCA with ReLU and tanh autoencoders (100 → 64 → k → 64 → 100) at k = 3, 5, 10 (plus 1, 2, 15, 20),
with a linear autoencoder as a fairness check, then breaks the gap down by sector, stock, year and day.

```bash
SP500_CSV=data/<file>.csv OUT_DIR=results MPLBACKEND=Agg python Experiment2_FactorReconstruction/ds675_experiment2.py
python tests/make_synthetic_factors.py data/syn_factors.csv   # synthetic data with a known linear factor structure
```

About 10 minutes on a CPU (autoencoder training). Outputs: `ae_vs_pca_summary.csv`, `ae_vs_pca_results_by_seed.csv`,
`ae_vs_pca_by_sector.csv`, `ae_vs_pca_by_year.csv`, `ae_vs_pca_stocks.csv`, `ae_vs_pca_test_mse.png`,
`ae_vs_pca_where.png`.

**Result (real data, 100 stocks, test 2020–2026):**
- **A few factors go a long way.** 3 factors rebuild 47% of a new day's movement, 5 rebuild 51% and 10 rebuild
  57%, almost the same as on the training years.
- **Nonlinearity does not help.** The ReLU autoencoder is 2–7% worse than PCA at every k, the tanh version
  13–21% worse; the linear autoencoder matches PCA, so the comparison is fair.
- **Not driven by one sector or period:** worse in 8 of 10 sectors and all 7 test years, most of all in the 2020
  crash and on shock days.

Full write-up: [`Experiment2_FactorReconstruction/Experiment2.md`](Experiment2_FactorReconstruction/Experiment2.md)
and [`Experiment2_results.pdf`](Experiment2_FactorReconstruction/Experiment2_results.pdf).

## Experiment 3 — Finding groups of stocks

**Question:** do stocks with similar return histories fall into familiar sectors? Which pairs from different
sectors keep moving together?

[`Experiment3_GroupStocks/ds675_experiment3.ipynb`](Experiment3_GroupStocks/ds675_experiment3.ipynb) builds on
the course's worked reference. It forms groups from 100 days of daily returns in two ways: a correlation
hierarchy (distance 1 − correlation, average linkage) and a four-bit encoder (an autoencoder with 4 hidden
units, each split at its median, giving up to 16 groups). The two are compared at the same number of groups.
Sectors come from `ref/sp500_sectors.csv` and are used only for scoring.

| Step | What it does |
|---|---|
| 1–2 | Part 1 cleaning, one return column per ticker, GICS sectors; each formation window keeps the stocks with every return observed |
| 3 | Starter's 60 / 20 / 20 date split; formation = last 100 training days, scored on the first 100 validation and test days |
| 4 | Sector match (adjusted Rand index, purity), plus the cross-sector pairs that share a group and their later correlation against all cross-sector and all same-sector pairs |
| 5 | Sensitivity: 10 encoder seeds, 60 / 100 / 250-day windows, and a new formation window each year from 2000 to 2024 |

```bash
SP500_CSV=data/<file>.csv OUT_DIR=results MPLBACKEND=Agg python Experiment3_GroupStocks/ds675_experiment3.py
```

About 15 seconds on a CPU. It needs `scipy`, which scikit-learn installs. On Kaggle or Colab, upload
`ref/sp500_sectors.csv` next to the notebook. Outputs: `e3_main_scores.csv`, `e3_cross_sector_pairs.csv`,
`e3_sector_combinations.csv`, `e3_seed_sensitivity.csv`, `e3_window_sensitivity.csv`, `e3_rolling.csv` and
`e3_rolling.png`.

**Result (real data, 222 stocks, 25 yearly formation windows):**
- **Sectors matter, but the groups only weakly recover them.** Same-sector pairs stay more correlated than
  cross-sector pairs (0.42 vs. 0.30 one year later). Agreement with GICS sectors (adjusted Rand index, where
  0 is chance and 1 is groups identical to sectors) averages 0.12 for the encoder and 0.08 for the hierarchy.
- **Persistent cross-sector pairs** are mainly Financials with Industrials (e.g. GE with PRU, C, BAC, GS and
  MS). They stay more correlated than a typical cross-sector pair in nearly every year, by about 0.03.

Full write-up: [`Experiment3_GroupStocks/Experiment3_results.md`](Experiment3_GroupStocks/Experiment3_results.md).

## 1. Get the data

The dataset is **not** stored in this repo (~255 MB). It's on Kaggle:
<https://www.kaggle.com/datasets/parsalatifi/s-and-p-500-us-stock-market-data>

You need a free Kaggle account. Pick one option:

**A. Website:** click **Download**, unzip, and put the CSV in a `data/` folder in this repo.

**B. Kaggle CLI:** create an API token at Kaggle → Settings → API → *Create New Token*, save `kaggle.json` to
`~/.kaggle/` (Windows: `C:\Users\<you>\.kaggle\`), then:

```bash
pip install kaggle
kaggle datasets download -d parsalatifi/s-and-p-500-us-stock-market-data -p data --unzip
```

**C. Run on Kaggle itself:** see [Option 1](#option-1--kaggle-notebook-recommended) below; no download needed.

`data/` is in `.gitignore`, so the CSV will never be committed by accident.

## 2. Run it

The code finds the CSV automatically: first the `SP500_CSV` environment variable, then `/kaggle/input/`,
then `./` and `./data/` (it picks the largest CSV). Outputs go to `OUT_DIR` (default: current folder;
`/kaggle/working` on Kaggle).

**Runtime** for the whole notebook on the real data: about 10 minutes on Kaggle's CPU (loading and features
~1 min, baselines ~2.5 min, predictions ~0.5 min, PCA ~1 min, LightGBM ~3 min), well within Kaggle's memory.
No GPU needed.

### Option 1 — Kaggle notebook (recommended)

1. Open the dataset page on Kaggle and click **New Notebook** (the data is attached under `/kaggle/input/`).
2. **File → Import Notebook** and upload `ds675_part1.ipynb` from this repo.
3. Click **Save Version → Save & Run All (Commit)**. This runs the whole notebook in the background and
   **keeps all outputs**; outputs from an interactive session are lost when the session ends.
4. When the version finishes, open it. Download result files from its **Output** tab, or the notebook with
   outputs from the **⋮** menu → **Download**.

If you run cells interactively instead (**Run All**), every variable lives in memory and disappears when the
session stops or times out. A `NameError: name 'preds' is not defined` means the session restarted: choose
**Run → Run All** again, or load saved predictions (see [Looking up from saved predictions](#looking-up-from-saved-predictions-no-rerun)).

### Option 2 — Jupyter on your own computer

Python 3.10 or newer.

```bash
git clone https://github.com/ap3478/CS675-Project.git
cd CS675-Project
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab ds675_part1.ipynb      # then Run All
```

To use a CSV outside `./data/`, set `SP500_CSV` before starting Jupyter.

### Option 3 — Plain Python script

macOS / Linux:
```bash
mkdir -p results
SP500_CSV=data/<file>.csv OUT_DIR=results MPLBACKEND=Agg python ds675_part1.py
```

Windows PowerShell:
```powershell
mkdir results
$env:SP500_CSV="data\<file>.csv"; $env:OUT_DIR="results"; $env:MPLBACKEND="Agg"
python ds675_part1.py
```

A script only shows what the code explicitly prints (cleaning report, progress per fold, a few summaries);
the tables are saved to files instead (see [Outputs](#outputs)). `MPLBACKEND=Agg` saves charts without opening
windows that would pause the script.

## 3. Look up a different stock (change the ticker)

The lookup section of the notebook starts with a cell under the heading **"Look up one stock"**. Its first line is:

```python
TICKER, FROM, TO = "AAPL", "2020-02-15", "2022-04-15"   # change the ticker and dates here
```

1. Replace `"AAPL"` with the ticker you want, **in quotes and capitals**, e.g. `"NVDA"`, `"JPM"`, `"XOM"`.
   Change `FROM` and `TO` to the period you want (format `"YYYY-MM-DD"`).
   Predictions exist from **2005-01-03 to 2026-08-21**; a range outside that returns an empty table.
2. Run that cell, then the next two cells:
   - **"Check the labels for the looked-up stock against the median stock"**: the stock's 5-day return next to
     the median stock's, the hit rate for the period, and `labels match recomputation: True`.
   - **"Is the model more accurate when it is more confident about this stock?"**: hit rate by how strongly the
     model ranked the stock, and the stock's full 2005–2026 hit rate vs. the average stock.

You don't need to rerun the whole notebook, as long as the session is still running (`preds` exists).

Tips:
- **Only replace the ticker value.** Don't edit `preds["ticker"]` elsewhere in the cell: `preds["AAPL"]`
  raises `KeyError: 'AAPL'` because there is no column with that name.
- **See every ticker available:** run `sorted(preds["ticker"].unique())` in a new cell (231 tickers).
  A ticker that isn't in the data prints a message and falls back to the first ticker.
- **Show every row of a long period:** add `pd.set_option("display.max_rows", 1000)` at the top of the cell.
- **One day's top and bottom picks:** in the cell below the lookup, set e.g. `DAY = pd.Timestamp("2020-03-16")`
  (must be a trading day).

### Looking up from saved predictions (no rerun)

After a **Save Version** run, the predictions are saved as `oos_predictions.csv.gz` (logistic) and
`oos_predictions_lightgbm.csv.gz` (LightGBM). On Kaggle, attach that run's output to a notebook with
**+ Add Input → Your Work** and run:

```python
import glob
import pandas as pd

path = glob.glob("/kaggle/input/**/oos_predictions.csv.gz", recursive=True)[0]   # or a local path
preds = pd.read_csv(path, parse_dates=["date"])

TICKER, FROM, TO = "AAPL", "2020-02-15", "2022-04-15"
a = preds[(preds["ticker"] == TICKER) & preds["date"].between(FROM, TO)].copy()
med = preds.groupby("date")["fwd_ret"].median()
a["median_stock_5d"] = a["date"].map(med)
print(f"{TICKER}: {len(a)} days, model right {a['correct'].mean():.1%}")
a[["date", "rank_pct", "predicted_y", "fwd_ret", "median_stock_5d", "y", "correct"]]
```

Columns: `prob_beat_median` (model probability), `rank_pct` (rank that day, 1 = model's favourite),
`predicted_y` (model's call), `y` (1 = actually beat the median), `fwd_ret` (actual 5-day return),
`correct` (call was right).

## Outputs

| File | Contents |
|---|---|
| `baseline_summary.csv` | One row per baseline: accuracy, AUC, IC, IC t-stat across years, years with positive IC, decile spread |
| `baseline_results_by_year.csv` | Every metric for every baseline and test year |
| `oos_predictions.csv.gz` | Every out-of-sample logistic prediction (about 1.18 million rows) |
| `backtest_weekly.csv` | Weekly long-short, long-only and all-stocks returns, and turnover |
| `pca_logit_results_by_year.csv` | Models on k PCA components, by test year |
| `all_models_summary.csv` / `all_models_results_by_year.csv` | All models including LightGBM and the ensemble |
| `oos_predictions_lightgbm.csv.gz` | Every out-of-sample LightGBM prediction |
| `baselines_by_year.png`, `backtest_growth.png`, `pca_features.png`, `pca_returns.png`, `lightgbm_vs_logistic.png` | Charts |
| `panel.parquet` | Only if `SAVE_PANEL=1`: the full labelled feature table (needs `pyarrow`) |

How to read them: random should sit at accuracy/AUC ≈ 0.50 and IC ≈ 0. A model is useful if its AUC is
consistently above 0.50 and its IC is positive in most test years. AUC above about 0.58 would suggest leakage,
not skill.

## Configuration

Edit the **Configuration** cell near the top of the notebook/script, or the setting cells in each section:

| Setting | Default | Meaning |
|---|---|---|
| `START_DATE` | 2000-01-01 | First date that gets a label |
| `HORIZON` | 5 | Forward return horizon in trading days |
| `EXCLUDE_TICKERS` | `["CICC"]` | Tickers removed outright |
| `FLAG_ABS_DAILY_RET` | 1.0 | Tickers with a one-day move above 100% are *listed* for review (not dropped) |
| `MIN_TRAIN_YEARS` | 4 | First fold trains on 2000–2003, tunes on 2004, tests on 2005 |
| `LOGIT_C_GRID` | 0.001–1 | Regularisation values tried for logistic regression |
| `REFIT_ON_TRAIN_VAL` | `True` | After tuning on the validation year, refit on train + validation |
| `TICKER, FROM, TO` | AAPL, 2020-02-15, 2022-04-15 | Stock and period for the lookup ([section 3](#3-look-up-a-different-stock-change-the-ticker)) |
| `COST_PER_TRADE` | 0.001 | Backtest cost per dollar traded (0.10%) |
| `DECILE` | 0.10 | Backtest buys the top and shorts the bottom 10% |
| `PCA_K_LIST` | 1, 2, 3, 5, 8, 16 | Numbers of PCA components tested |
| `PEER_OF` | AAPL | Stock whose nearest return peers are listed in the PCA section |
| `LGB_PARAMS` | see notebook | LightGBM settings (learning rate 0.05, ≥ 2,000 rows per leaf, subsampling, L2) |

After the first run on new data, check the list of flagged tickers printed after cleaning and add any
that look broken to `EXCLUDE_TICKERS`. In the 2026 run only HIG and WMB were flagged, both real events.

## Tests

The tests run on the synthetic dataset, so they work without downloading anything:

```bash
python tests/make_synthetic.py data/synthetic.csv 120 1998-01-01 2012-12-31
python tests/test_no_lookahead.py data/synthetic.csv
```

Expected last line: `ALL CHECKS PASSED`. The test

* rebuilds the features on data cut off at three dates and checks they are identical to the full-data features (no lookahead),
* recomputes five random labels by hand,
* checks that no training or validation label window reaches into the following period.

To check the whole notebook end to end on synthetic data (about a minute):

```bash
SP500_CSV=data/synthetic.csv OUT_DIR=results MPLBACKEND=Agg python ds675_part1.py
```

The synthetic data has a weak 1-week reversal effect planted in it, so `reversal_1w`, `logistic` and
`lightgbm` should beat 0.50 AUC (LightGBM should put most of its importance on `ret_5`), while `random` and
`momentum_12_1` stay at about 0.50. The synthetic data has no AAPL and ends in 2012, so the lookup falls back
to the first ticker and shows an empty table for the default 2020–2022 period.

## Editing: keep the notebook and script in sync

`ds675_part1.py` uses jupytext's percent format (`# %%` marks a cell). After editing either file:

```bash
jupytext --sync ds675_part1.ipynb
```

Prefer editing the `.py` and committing both; notebook diffs are hard to merge. Keep `ds675_part1.ipynb`
without outputs (*Kernel → Restart & Clear Output* before committing). Runs with outputs you want to keep go
in `runs/`, named with the date.

## Data notes

* **Survivorship bias:** the dataset contains only current S&P 500 members (233 of 250 requested tickers).
  The equal-weight average stock returned 16.9% a year in 2005–2026, well above the real index, and models
  learn that small, volatile stocks did well. Treat long-only results as an upper bound; long-short is the
  fairer test.
* **Unbalanced panel:** 175 stocks per day in 2000 vs. 231 today. Ranks and the median-based label adjust to
  the number of stocks each day.
* **2026 is a partial year** (data ends 31 August 2026; the last label is 21 August).
