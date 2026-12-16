# Experiment 2 — How many factors does a day of returns need? PCA vs autoencoders

## Research question

How accurately can a few factors reconstruct a **new** day of returns for 100 stocks? Does a nonlinear model
(an autoencoder) improve on a linear one (PCA)?

## Files

| File | What it is |
|---|---|
| [`ds675_experiment2.ipynb`](ds675_experiment2.ipynb) | The experiment (no outputs). Paired with `ds675_experiment2.py` via jupytext |
| [`Experiment2_results.pdf`](Experiment2_results.pdf) | Two-page write-up of the results on the real data |
| [`../runs/ds675_experiment2_run_2026-12-16.ipynb`](../runs/ds675_experiment2_run_2026-12-16.ipynb) | The Kaggle run on the real data, **with all outputs** |
| [`../tests/make_synthetic_factors.py`](../tests/make_synthetic_factors.py) | Synthetic prices with a known factor structure (market + 11 sectors, heavy tails, a 2020 crash), for testing |

## Design

* **Data:** daily Adj Close returns of 100 stocks with complete history 2010–2026, balanced across sectors
  (round-robin, most heavily traded first). Sectors come from a GICS map inside the notebook. One row per
  trading day.
* **Split:** train 2010–2018, validation 2019 (only to stop autoencoder training), test 2020 → end of data.
* **Standardisation:** each stock with its **training-period** mean and standard deviation.
* **Models:** PCA; autoencoders 100 → 64 → k → 64 → 100 with ReLU or tanh units (scikit-learn `MLPRegressor`
  trained to reproduce its input, early stopping on the validation year, 3 seeds each); a linear autoencoder
  (100 → k → 100) as a check, since it can do no better than PCA.
* **Bottleneck sizes:** k = 3, 5, 10 (plus 1, 2, 15, 20 for a smoother curve).
* **Metric:** mean squared reconstruction error on test days (standardised units) and R² = share of test-day
  variation rebuilt.
* **Extension:** autoencoder − PCA error by sector, stock, year and day, with leave-one-sector-out and
  leave-one-year-out checks (k = 5, the nonlinear autoencoder with the lower validation error).

## How to run

On Kaggle: open the dataset page → **New Notebook** → **File → Import Notebook** → upload
`ds675_experiment2.ipynb` → **Save Version → Save & Run All (Commit)**. About 10 minutes on CPU (mostly
autoencoder training). Result CSVs and charts are in the version's **Output** tab.

Locally (from the repository root):

```bash
SP500_CSV=data/<file>.csv OUT_DIR=results MPLBACKEND=Agg python Experiment2_FactorReconstruction/ds675_experiment2.py
```

On synthetic data (no download needed; the true structure is linear, so PCA should win and the linear
autoencoder should match PCA):

```bash
python tests/make_synthetic_factors.py data/syn_factors.csv
SP500_CSV=data/syn_factors.csv OUT_DIR=results MPLBACKEND=Agg python Experiment2_FactorReconstruction/ds675_experiment2.py
```

Settings at the top of the notebook: `N_STOCKS`, `STUDY_START` / `TRAIN_END` / `VAL_END`, `K_LIST`,
`K_FOCUS`, `SEEDS`, `AE_HIDDEN`, `AE_KINDS`.

## Results (Kaggle run, 16 December 2026)

![Test MSE vs number of values kept](../docs/figures/e2_test_mse.png)

| k | PCA test MSE | PCA R² | AE (ReLU) vs PCA | AE (tanh) vs PCA | Linear AE − PCA |
|---|---|---|---|---|---|
| 0 (predict nothing) | 1.939 | 0% | – | – | – |
| 3 | 1.034 | 46.6% | +2.2% | +21.1% | 0.000 |
| 5 | 0.957 | 50.7% | +2.2% | +19.4% | 0.006 |
| 10 | 0.827 | 57.4% | +5.4% | +20.0% | 0.002 |

* **A few factors go a long way:** 3 factors rebuild 47% of a new day, 10 rebuild 57%, almost the same as on
  the training years (47.4%, 51.7%, 58.5%).
* **Nonlinearity does not help:** the ReLU autoencoder is 2–7% worse than PCA at every k (well beyond its
  seed-to-seed spread), tanh 13–21% worse. The linear autoencoder matches PCA, so the comparison is fair.
* **Not driven by one sector or period:** the autoencoder is worse in 8 of 10 sectors and all 7 test years;
  the gap is largest in the 2020 crash and on shock days (16 Mar 2020, 9 Nov 2020, 3 Apr 2025, 6 Nov 2024).

![Where the methods differ](../docs/figures/e2_where.png)

Notes: no Real Estate stock had full history from 2010, so 10 sectors are represented. The test period was
about 1.4× as volatile as training (variance 1.94 in training units), so R² is the clearer measure.
