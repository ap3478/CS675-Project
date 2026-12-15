# Project 4 — Recovering missing or noisy returns

**Research question:** how well can you recover one stock's daily return when you can see what its peers did
that same day?

Code: [`ds675_project4.ipynb`](../ds675_project4.ipynb) (paired with `ds675_project4.py`).
Checks: [`tests/test_project4.py`](../tests/test_project4.py).

> **Status.** The numbers below are from the **simulated market** built into the notebook (`SIMULATE=1`),
> which confirms the pipeline works and gives a reference point. Run the notebook on the Kaggle S&P 500 CSV
> (same steps as Part 1) and replace these tables with that run's `p4_summary.csv`, `p4_by_sector.csv`,
> `p4_by_size.csv` and `p4_noise_summary.csv`, then save the run with its outputs in `runs/`.

## 1. Setup

| Item | Choice |
|---|---|
| Returns | Daily simple returns from Adj Close, on the shared trading calendar (a gap is never one day's return). Part 1 cleaning: duplicates, non-positive prices, single-day bad prints, `CICC` excluded; daily moves above 100% set to missing. |
| Sectors | Current GICS sectors from `ref/sp500_sectors.csv` (503 tickers). Unlisted tickers go to the sector they track most closely on training days; if the file covers < 50% of tickers, k-means clusters of return correlations are used. |
| Split | Calendar years: about 60% of dates train, 15% validate, 25% test. On the real data that is roughly 2000–2015 / 2016–2019 / 2020–2026. |
| Universe | Stocks with ≥ 250 training-day returns (their scaling and weights come from training years). |
| Hidden entries | One per validation/test day, drawn once with a fixed seed among stocks that traded that day and have ≥ 1 observed sector peer. Saved in `p4_cases.csv`; every method fills the same entries. |
| Metric | MAE on hidden entries only, in percentage points; 95% interval for the change vs. sector mean from resampling test days (2,000 draws). |

## 2. Methods

| Method | What it predicts for the hidden stock *i* on day *t* | Fitted on |
|---|---|---|
| zero | 0 | — |
| market mean | Average return of all other observed stocks that day | — |
| **sector mean (baseline)** | Average return of the other observed stocks in *i*'s sector that day | — |
| sector beta | *aᵢ + bᵢ ×* sector mean of the others | Training days (least squares per stock) |
| peer ridge | Ridge regression of *i*'s standardised return on every other stock's standardised return (missing = 0) | Training days; penalty chosen on validation cases |
| masked DAE | Neural network: input = standardised returns with hidden/missing entries set to 0 **plus a 0/1 mask**; output = every stock's return. Layers 2N → 512 → 256 → 512 → N (GELU, dropout 0.3) plus a linear input → output path. Trained by hiding a random 15% of observed entries per training day and scoring only those, with absolute error in return units. AdamW, lr 5e-4, early stopping on validation MAE; 3 networks averaged. | Training days; stopping on validation cases |

Dropout and learning rate were picked from five settings by **validation** MAE (dropout 0.3 / lr 5e-4 was
best). The linear path made the network better on validation data: a plain MLP struggles to learn a
mostly linear mapping through a zero-filled input.

## 3. Results on the simulated market

Simulation: 220 stocks in 11 sectors of 10–30 stocks, 5,000 days. Returns = market + sector + sub-industry
factors + fat-tailed (t₄) stock-specific noise, with persistent volatility regimes, late listings and
scattered missing days. Test: 1,348 hidden entries (2018–2023 in simulated time); average |hidden return| 1.68%.

### Overall

| Method | MAE (%) | vs. sector mean | 95% interval | Corr. with truth |
|---|---|---|---|---|
| zero | 1.683 | +45.5% | +38.1 to +53.3 | — |
| market mean | 1.329 | +15.0% | +10.1 to +20.0 | 0.60 |
| **sector mean** | **1.157** | — | — | 0.74 |
| sector beta | 1.139 | −1.5% | −3.2 to +0.1 | 0.75 |
| **peer ridge** | **1.054** | **−8.9%** | −11.6 to −6.3 | 0.79 |
| masked DAE | 1.077 | −6.9% | −10.2 to −3.5 | 0.79 |

### By size of the hidden return (MAE, %)

| \|hidden return\| | n | sector mean | peer ridge | DAE | DAE vs. sector mean |
|---|---|---|---|---|---|
| 0.00–0.47% | 337 | 0.570 | 0.492 | 0.610 | +7.0% |
| 0.47–1.03% | 337 | 0.684 | 0.626 | 0.713 | +4.2% |
| 1.03–2.15% | 337 | 1.088 | 0.982 | 1.028 | −5.5% |
| 2.15–3.94% | 202 | 1.675 | 1.558 | 1.505 | −10.1% |
| 3.94–15.6% | 135 | 3.198 | 2.951 | 2.636 | −17.6% |

![MAE by size and sector (simulated)](figures/p4_sim_mae_by_size_and_sector.png)

### What it means (simulated market)

* **Peers recover most of a stock's day.** Using the sector average cuts the error by 31% compared with
  guessing zero, and the best methods cut it by about 37%. Their estimates correlate about 0.79 with the
  true hidden return.
* **Sector beats market.** The market average is 15% worse than the sector average: sector peers carry
  information that the whole market does not.
* **Learning beats averaging, and a linear model is enough here.** Ridge regression on all peers is 8.9%
  better than the sector mean. It can weight the closest peers (for example the same sub-industry) and
  each stock's own sensitivity. The DAE is 6.9% better than the sector mean but slightly behind ridge. That
  is expected, because the simulated market is linear by construction, so a non-linear model has nothing
  extra to find. Real returns are the real test.
* **Errors grow with the size of the move.** Every method's error rises steeply for large hidden returns,
  because large moves are mostly company-specific news that peers cannot show. The DAE predicts more
  extreme values: it is worse than the sector mean on small moves and 18% better on the largest ones.

## 4. Extension: removing Gaussian noise

Every observed return on validation/test days gets noise with standard deviation *k ×* the stock's
training-period sd; MAE is measured against the original returns over all observed test entries.

| Noise *k* | leave noisy | shrink to zero (c) | shrink to sector (c) | DAE denoiser | DAE vs. shrink to zero |
|---|---|---|---|---|---|
| 0.5 | 0.982 | 0.897 (0.64) | 0.775 (0.49) | **0.727** | −19.0% |
| 1.0 | 1.968 | 1.334 (0.28) | 1.059 (0.21) | **0.963** | −27.8% |
| 2.0 | 3.920 | 1.547 (0.08) | 1.389 (0.10) | **1.171** | −24.3% |

![Noise removal (simulated)](figures/p4_sim_noise.png)

* Leaving noisy values alone is always worst. Shrinking toward zero by a factor chosen on validation days
  already removes much of the error.
* The chosen factors are smaller than the textbook squared-error answer for Gaussian returns, 1/(1 + k²)
  (0.80, 0.50, 0.20). The likely reason: returns are fat-tailed and volatility changes over time, so on
  most days the noise is large relative to the stock's actual move, and MAE then rewards shrinking harder.
* Shrinking toward the **sector average** instead of zero is clearly better, because the noise is
  independent across stocks and averages out across peers. The DAE denoiser, which learns how much to
  trust each stock and which peers to borrow from, is best at every noise level.

## 5. Limitations

* **Sectors are today's GICS sectors**, applied to all years (e.g. GOOGL, META and NFLX were not
  "Communication Services" before 2018). Real historical classifications would be fairer to the baseline.
* **Survivorship bias** (as in Part 1): only current S&P 500 members, and stocks listed after the training
  period are excluded from the universe.
* **One hidden entry per day** gives about 1,700 test cases on the real data. That is enough for overall
  comparisons, but sector-level differences in small sectors have wide intervals.
* The simulated market is linear, so it understates what a non-linear model could add on real data.

## 6. Reproduce

```bash
pip install -r requirements.txt
python tests/test_project4.py                                          # ~15 s, simulated
SIMULATE=1 OUT_DIR=results MPLBACKEND=Agg python ds675_project4.py      # ~5 min, simulated, full size
SP500_CSV=data/<file>.csv OUT_DIR=results MPLBACKEND=Agg python ds675_project4.py   # real data
```
