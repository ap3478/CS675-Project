# Project 4 — Recovering missing or noisy returns

**Research question:** how well can you recover one stock's daily return when you can see what its peers did
that same day?

Code: [`ds675_project4.ipynb`](../ds675_project4.ipynb) (paired with `ds675_project4.py`).
Checks: [`tests/test_project4.py`](../tests/test_project4.py).
Run: real S&P 500 data (`master_stock_data.csv`, the Kaggle file used in Part 1), 14 December 2026, CPU,
about 7 minutes.

**Short answer.** Same-day peer returns recover a large part of a hidden daily return. The required
baseline, the average of the stock's sector peers, cuts the error by 25% compared with guessing zero. A
ridge regression on all peers cuts it by 30%, and a masked denoising autoencoder by 28%. Both are
significantly better than the sector mean. Large hidden moves (company news) stay hard for every method.
In the noise-removal extension, the denoising autoencoder beats leaving values alone and both shrinkage
rules at every noise level.

## 1. Setup

| Item | Choice |
|---|---|
| Data | 232 tickers, 6,704 trading days, 2000-01-03 to 2026-08-31. Daily simple returns from Adj Close on the shared trading calendar (a gap is never treated as one day's return). Part 1 cleaning; 2 daily moves above 100% set to missing. |
| Sectors | GICS sectors from `ref/sp500_sectors.csv`; all 219 stocks in the universe were found in the file (10 sectors). |
| Split | Train 2000–2014 (3,773 days), validation 2015–2018 (1,006 days), test 2019-01-02 to 2026-08-31 (1,925 days). |
| Universe | 219 stocks with ≥ 250 training-day returns; 13 later listings dropped (their scaling and weights would need training-period data). |
| Hidden entries | One per validation/test day (1,006 + 1,925), drawn once with a fixed seed among stocks that traded that day and have ≥ 1 observed sector peer. Saved in `p4_cases.csv`; every method fills the same entries. |
| Metric | MAE on hidden entries only, in percentage points of daily return; 95% interval for the change vs. sector mean from resampling test days (2,000 draws). |

## 2. Methods

| Method | What it predicts for the hidden stock *i* on day *t* | Fitted on |
|---|---|---|
| zero | 0 | — |
| market mean | Average return of all other observed stocks that day | — |
| **sector mean (baseline)** | Average return of the other observed stocks in *i*'s sector that day | — |
| sector beta | *aᵢ + bᵢ ×* sector mean of the others | Training days (least squares per stock) |
| peer ridge | Ridge regression of *i*'s standardised return on every other stock's standardised return (missing = 0) | Training days; penalty chosen on validation cases (α = 1) |
| masked DAE | Neural network: input = standardised returns with hidden/missing entries set to 0 **plus a 0/1 mask**; output = every stock's return. Layers 2N → 512 → 256 → 512 → N (GELU, dropout 0.3) plus a linear input → output path. Trained by hiding a random 15% of observed entries per training day and scoring only those, with absolute error in return units. AdamW, lr 5e-4, early stopping on validation MAE (stopped after 41–52 epochs); 3 networks averaged. | Training days; stopping on validation cases |

Network settings were chosen on validation data with the simulated market (section 6) before the real run.
The test period was used once.

## 3. Results: recovering a hidden return

1,925 test cases; average |hidden return| = 1.43%.

| Method | MAE (%) | Median error (%) | vs. sector mean | 95% interval | Corr. with truth |
|---|---|---|---|---|---|
| zero | 1.425 | 0.964 | +33.6% | +28.2 to +39.0 | — |
| market mean | 1.212 | 0.827 | +13.6% | +10.4 to +17.0 | 0.52 |
| **sector mean** | **1.067** | 0.713 | — | — | 0.64 |
| sector beta | 1.052 | 0.700 | −1.3% | −2.7 to −0.1 | 0.65 |
| **peer ridge** | **0.998** | 0.661 | **−6.5%** | −8.9 to −4.1 | 0.69 |
| masked DAE | 1.022 | 0.686 | −4.2% | −7.2 to −1.1 | 0.69 |

![MAE by size and sector](figures/p4_real_mae_by_size_and_sector.png)

### By sector (MAE, %)

| Sector | n | median peers | sector mean | sector beta | peer ridge | DAE | Best |
|---|---|---|---|---|---|---|---|
| Utilities | 76 | 8 | **0.507** | 0.519 | 0.554 | 0.563 | sector mean |
| Financials | 258 | 32 | 0.767 | 0.755 | **0.663** | 0.698 | peer ridge |
| Consumer Staples | 176 | 19 | 0.980 | 0.966 | **0.936** | 0.975 | peer ridge |
| Industrials | 226 | 26 | 0.982 | 0.976 | **0.919** | 0.934 | peer ridge |
| Materials | 83 | 8 | 1.108 | 1.043 | 0.956 | **0.933** | DAE |
| Health Care | 336 | 37 | 1.151 | 1.163 | **1.090** | 1.110 | peer ridge |
| Information Technology | 305 | 30 | 1.184 | 1.163 | **1.101** | 1.145 | peer ridge |
| Consumer Discretionary | 198 | 21 | 1.207 | 1.207 | **1.126** | 1.145 | peer ridge |
| Energy | 157 | 16 | 1.218 | **1.165** | 1.201 | 1.236 | sector beta |
| Communication Services | 110 | 12 | 1.393 | 1.338 | 1.296 | **1.293** | DAE |

### By size of the hidden return (MAE, %)

| \|hidden return\| | n | zero | sector mean | peer ridge | DAE | DAE vs. sector mean |
|---|---|---|---|---|---|---|
| 0.00–0.45% | 482 | 0.215 | 0.586 | 0.496 | 0.621 | +5.9% |
| 0.45–0.96% | 481 | 0.686 | 0.648 | 0.613 | 0.691 | +6.6% |
| 0.96–1.84% | 481 | 1.352 | 0.939 | 0.857 | 0.888 | −5.4% |
| 1.84–3.14% | 288 | 2.376 | 1.365 | 1.346 | 1.271 | −6.8% |
| 3.14–19.7% | 193 | 5.054 | 3.184 | 3.043 | 2.814 | −11.6% |

### What it means

* **Peers explain a large part of a stock's day.** The sector average alone correlates 0.64 with the hidden
  return and cuts the error by a quarter compared with guessing zero. The best methods reach a correlation of
  about 0.69.
* **The sector is the right peer group, but a weighted one is better.** The whole-market average is 14% worse
  than the sector average. Letting each stock have its own beta to its sector helps a little (−1.3%). Ridge
  regression, which learns *which* peers matter for each stock (inside and outside its sector), is the best
  method overall at −6.5%, with an interval well away from zero.
* **The autoencoder learns peer structure from returns alone, but does not beat a linear model.** At −4.2% it
  is significantly better than the sector mean but slightly behind ridge. That matches the simulated market,
  where the true relationships are linear. Here too, most of the recoverable information seems to be linear
  co-movement, and ridge uses 15 years of training data very efficiently.
* **Where the sector is tight, the plain average wins.** Utilities (8 peers, very similar businesses) is the
  only sector where the sector mean beats every learned method (ridge +9%, DAE +11%). Energy, also
  driven by one common factor (oil), is best served by the sector beta. In broad or mixed sectors (Financials,
  Materials, Communication Services) the learned methods gain the most, 7–16%.
* **Big moves are the hard part.** Error rises steeply with the size of the hidden return. A move above 3% is
  usually company news (earnings, deals), which peers can't show. The DAE makes bolder predictions: it is
  about 6% *worse* than the sector mean on quiet days and 12% *better* on the largest moves. Ridge is the
  more consistent of the two across sizes.

## 4. Extension: removing Gaussian noise

Every observed return on validation/test days gets noise with standard deviation *k ×* the stock's
training-period sd; MAE is measured against the original returns over all observed test entries.

| Noise *k* | leave noisy | shrink to zero (c) | shrink to sector (c) | DAE denoiser | DAE vs. shrink to zero |
|---|---|---|---|---|---|
| 0.5 | 0.929 | 0.826 (0.59) | 0.749 (0.45) | **0.699** | −15.4% |
| 1.0 | 1.865 | 1.192 (0.23) | 1.014 (0.18) | **0.931** | −21.9% |
| 2.0 | 3.713 | 1.354 (0.06) | 1.307 (0.08) | **1.086** | −19.8% |

![Noise removal](figures/p4_real_noise.png)

* Leaving noisy values alone is always worst. Shrinking toward zero by a factor chosen on validation days
  removes most of the damage (64% less error at *k* = 2).
* The chosen factors (0.59, 0.23, 0.06) are well below the textbook squared-error answer for Gaussian
  returns, 1/(1 + k²) = 0.80, 0.50, 0.20. The likely reason: returns are fat-tailed and volatility changes
  over time. On most days a stock's actual move is small next to noise scaled by its long-run sd, so MAE
  rewards shrinking harder.
* Shrinking toward the **sector average** instead of zero is better at every level, because the noise is
  independent across stocks and averages out across peers. The DAE denoiser, which learns how much to trust
  each stock and which peers to borrow from, is best at every level, 15–22% better than shrinking to zero.

## 5. Limitations

* **Sectors are today's GICS sectors**, applied to all years (e.g. GOOGL, META and NFLX were not
  "Communication Services" before 2018). Historical classifications would be fairer to the baseline. The
  dataset has no Real Estate stocks, so there are 10 sectors.
* **Survivorship bias** (as in Part 1): only current S&P 500 members. The 13 stocks listed after 2014 are
  not in the universe.
* **One hidden entry per day** gives 1,925 test cases. That is plenty for the overall comparison, but small
  sectors (Utilities 76, Materials 83 cases) have wide intervals, so treat sector rankings as indicative.
* The noise experiment uses artificial Gaussian noise; real data errors (stale prints, bad ticks) are rarer
  and larger.
* The DAE has only had light tuning. More capacity or inputs such as recent returns might close the gap
  to ridge; this run tested same-day peers only.

## 6. Reference: simulated market

The notebook also runs on a built-in simulated market (`SIMULATE=1`): 220 stocks, 11 sectors, linear market +
sector + sub-industry factors with fat-tailed stock noise. There, the ordering was the same: sector mean
1.157%, ridge 1.054% (−8.9%), DAE 1.077% (−6.9%). The DAE denoiser was again best at every noise level. The
real data behaves much like that linear simulation.
Charts: [`figures/p4_sim_mae_by_size_and_sector.png`](figures/p4_sim_mae_by_size_and_sector.png),
[`figures/p4_sim_noise.png`](figures/p4_sim_noise.png).

## 7. Reproduce

```bash
pip install -r requirements.txt   # Intel Mac: Python 3.12 + pip install "numpy<2" "torch==2.2.2" first
python tests/test_project4.py                                                            # ~15 s
SP500_CSV=data/master_stock_data.csv OUT_DIR=results MPLBACKEND=Agg python ds675_project4.py  # ~7 min
```
