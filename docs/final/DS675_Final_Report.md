# DS675 Final Analysis Report: Learning Models on the S&P 500 2026 Dataset

Dec 16, 2026 · DS675 Mini Project group

**Group:** Eapen Abraham, Ketan Verma, Pothuri Aditya, Veerasingam Agileswaran · **Repository:** github.com/ap3478/CS675-Project (main at commit cb447ca, with the `cs675_milestone_project` submodule at 4d9e7bd)

## Executive summary

Across five studies on the same Kaggle dataset, the consistent finding is that S&P 500 daily returns carry a small but real, mostly **linear** structure: simple models capture it as well as or better than neural networks, and trading on it loses most of its profit to costs.

| Study | Question | Best method | Headline result |
| --- | --- | --- | --- |
| Part 1 | Will a stock beat the median stock over the next 5 days? | Ensemble of logistic regression and LightGBM | AUC 0.516, rank IC 0.033, positive in 22/22 unseen years; 2.6–4.5% a year after costs |
| Milestone backtest (submodule) | Which stocks beat the average stock tomorrow? | Logistic regression (prediction); Random Forest (trading) | IC 0.024 positive in 10/10 folds; Random Forest +12.1% a year after costs, still below buying all stocks (+17.8%) |
| Experiment 2 | How many factors rebuild a new day of returns? Does an autoencoder beat PCA? | PCA | 3 factors rebuild 47% of a new day, 10 rebuild 57%; best autoencoder 2–7% worse than PCA |
| Experiment 3 | Do stocks with similar histories fall into familiar sectors? | Four-bit encoder (sector match) | Only loosely: adjusted Rand index 0.12 (0 = chance, 1 = sectors); same-sector pairs 0.42 vs. cross-sector 0.30 correlation a year later |
| Project 4 | Can same-day peers recover a hidden or noisy return? | Ridge regression (recovery); denoising autoencoder (noise removal) | Ridge 6.5% better than the sector average; autoencoder best at removing noise at every level |

**What the evidence supports.**

1. **Stock returns share strong common factors.** The market alone explains about a third of a day’s movement, and sector membership adds a measurable second layer.
2. **Predictable signal is small and real.** Every learned ranking model beats chance in every out-of-sample period, mainly through short-term reversal.
3. **Linear models are hard to beat.** PCA beat autoencoders, ridge beat a denoising autoencoder at recovery, and LightGBM only matched logistic regression on accuracy. Neural networks won only where their nonlinearity matters: removing heavy noise and handling large moves.
4. **Profit after costs is the binding constraint.** Weekly and daily strategies lose most of their gross return to turnover, and none beats simply holding every stock.
5. **Careful evaluation is the main contribution.** Leak-free walk-forward splits, baselines and cost-aware backtests turn the Kaggle notebook’s misleading R² of 0.998 into an honest, modest edge.

## 1. Dataset, preparation and what differs from previous Kaggle work

All studies use one file and the same cleaning rules, so their results can be compared; what sets the project apart from earlier Kaggle work is the evaluation, not a bigger model.

**Data.** `master_stock_data.csv` (Latifi, Kaggle 2026, CC BY-SA 4.0): daily prices, volume, splits and dividends for 233 current S&P 500 companies, 1962–2026, 2.2 million rows.

**Shared preparation (Part 1, reused by every study and by the submodule’s `clean_data.py`).**

- **Adj Close for all returns,** because raw Close drops on every split.
- **Data from 2000 on,** when enough stocks exist for daily cross-stock comparisons (175–231 per day).
- **Cleaning:** CICC removed, zero prices treated as missing, duplicates dropped, never filling gaps with later prices, one shared trading calendar.
- **Result:** about 1.41 million labelled stock-days for 231–232 tickers, 2000–2026. The dataset has no Real Estate stocks, so every sector analysis covers 10 sectors.

**Previous work.** The four public Kaggle notebooks on this dataset include one model: the author’s bidirectional LSTM, which predicts the next day’s price and reports R² 0.998 but calls the direction right only 49.7% of the time.

|  | Kaggle LSTM notebook | This project |
| --- | --- | --- |
| Target | Next-day price level | Relative returns, reconstruction, grouping, recovery: tasks where chance is known |
| Split | Each stock at its own 80% point; test set used for early stopping | Shared time cutoffs, validation separate from test, purge or embargo between periods |
| Baselines | None | Random, finance rules, sector averages, PCA, always-up |
| Evaluation | MAE, RMSE, R² on prices | AUC, rank IC with t-statistics, reconstruction R², ARI, MAE with resampled intervals, cost-aware backtests |
| Checks | None | Automated lookahead tests, planted-signal and simulated-market tests, leakage demonstration, 177 web-app tests |

**Known limitation shared by every study:** survivorship bias. Only companies in today’s S&P 500 are included, which inflates absolute returns and makes small, volatile stocks look better than they were.

## 2. Part 1: predicting which stocks beat the median over 5 days

All learned models beat chance in every one of 22 unseen years, but the edge is small and a weekly trading strategy keeps only 2.6–4.5% a year after costs.

**Design.** Label: 1 if a stock’s 5-day return beats that day’s median stock (chance = 50%). Features: 16 past-price features (returns, momentum, volatility, volume, size, RSI, MACD, Bollinger %B), each ranked across stocks daily. Evaluation: 22 yearly walk-forward folds (train ≤ Y, tune on Y+1, test Y+2, 2005–2026) with shared cutoffs and a 5-day purge.

| Model | AUC | Mean rank IC | IC t-stat | Years IC > 0 | Long-short return after costs |
| --- | --- | --- | --- | --- | --- |
| Ensemble (logistic + LightGBM) | 0.5159 | 0.0328 | 11.3 | 22/22 | 4.1% |
| LightGBM | 0.5156 | 0.0315 | 11.1 | 22/22 | 4.5% |
| Logistic regression | 0.5149 | 0.0300 | 10.6 | 22/22 | 2.6% |
| 1-week reversal rule | 0.5090 | 0.0199 | 6.9 | 20/22 | – |
| 12-1 momentum rule | 0.5073 | 0.0124 | 1.9 | 16/22 | – |
| Random | 0.4993 | −0.0021 | −2.0 | 7/22 | – |

- **The signal is short-term reversal:** last week’s biggest risers tend to lag next week. Combining 16 features adds about 50% to the best single rule’s IC.
- **LightGBM barely beats logistic regression on accuracy** (13 of 22 years), **but builds a better portfolio:** Sharpe 1.10 vs 0.89 before costs, worst drawdown −23% vs −43%.
- **Costs dominate.** The weekly top-10%/bottom-10% portfolio replaces 63% of its holdings each week; at 0.10% per dollar traded that costs about 14 points a year. The edge also faded: 10.5% a year after costs in 2005–2015, −5.7% in 2016–2025.
- **Diagnostics:** both models lean heavily toward small stocks (a survivorship effect); per-stock hit rates vary no more than chance; PCA shows the 16 features hold about 8 independent signals.
- **Correctness:** an automated lookahead test passes, labels were recomputed and AAPL returns matched published prices. Still planned: peer-group features (Step 4) and an LSTM on the same folds (Step 7b).

Full write-ups: `docs/part1_results.md` / `.pdf`.

## 3. Experiment 2: how many factors rebuild a day of returns?

Three factors rebuild 47% of a new day’s movement across 100 stocks and ten rebuild 57%; a nonlinear autoencoder does not improve on PCA.

**Design.** 100 stocks with complete history 2010–2026, balanced across 10 sectors. Train 2010–2018, validation 2019 (only to stop autoencoder training), test 2020–2026; each stock standardized with its training mean and SD. PCA vs autoencoders (100 → 64 → k → 64 → 100, ReLU or tanh), plus a linear autoencoder as a fairness check.

![Test MSE by number of factors](../figures/e2_test_mse.png)

*Chart: PCA rebuilds more of each new day than either autoencoder, at every number of factors (Experiment 2 Kaggle run, 16 December 2026; test days January 2020 – August 2026)*

- **Factor structure is stable:** PCA explains 47.4%, 51.7% and 58.5% of training-day variation at k = 3, 5, 10, and 46.6%, 50.7% and 57.4% of test days.
- **The comparison is fair:** the linear autoencoder matches PCA within run-to-run noise.
- **The ReLU autoencoder is 2–7% worse** than PCA at every k, well beyond its run-to-run spread; tanh is 13–21% worse because its units saturate on large moves.
- **Not driven by one sector or period:** worse in 8 of 10 sectors and all 7 test years; the gap is six times larger in the 2020 crash, and largest on shock days (16 Mar 2020, 9 Nov 2020, 3 Apr 2025, 6 Nov 2024).
- **Why:** co-movement is roughly proportional to market and sector exposure, which PCA captures exactly; the autoencoder’s \~13,500 weights on 2,263 training days fit noise and extrapolate poorly to extreme days.

Full write-up: `Experiment2_FactorReconstruction/Experiment2.md` and `Experiment2_results.pdf`.

## 4. Experiment 3: do similar stocks fall into familiar sectors?

Only loosely: sectors are real in the returns, but groups formed blindly from 100 days of returns rebuild them weakly, and the most persistent cross-sector links join Financials and Industrials.

**Design.** Built from the course’s worked reference. Groups are formed from 100 days of daily returns in two ways: a correlation hierarchy (distance 1 − correlation, average linkage) and a four-bit encoder (an autoencoder with 4 hidden units split at their medians, up to 16 groups), compared at the same number of groups. GICS sectors (`ref/sp500_sectors.csv`) are used only for scoring. 222 stocks, a 60/20/20 time split, and 25 yearly formation windows (2000–2024).

| Method | Mean ARI (25 years) | Mean correlation of grouped cross-sector pairs, one year later | Years above all cross-sector pairs |
| --- | --- | --- | --- |
| Four-bit encoder | 0.122 | 0.328 | 24 of 25 |
| Correlation hierarchy | 0.075 | 0.336 | 25 of 25 |
| All cross-sector pairs (reference) | – | 0.296 | – |
| All same-sector pairs (reference) | – | 0.416 | – |

- **Sectors matter:** same-sector pairs stay clearly more correlated than cross-sector pairs (0.42 vs 0.30 a year later).
- **But blind grouping matches sectors weakly:** ARI 0.12 for the encoder, 0.08 for the hierarchy, where 0 is chance and 1 is identical to sectors. Only sectors with one dominant driver form clean groups: Utilities (interest rates), Energy (oil) and part of Health Care.
- **The hierarchy often collapses:** at 16 groups it can put 195 of 222 stocks into one group, because the market factor dominates correlations.
- **Persistent cross-sector pairs** link Financials with Industrials (GE with PRU, C, BAC, GS and MS; HON with JPM), plus commodity pairs (ADM / CAT) and defensive Consumer Staples / Utilities. They stay more correlated than a typical cross-sector pair in nearly every year, by a small margin (about 0.03).
- **Sensitivity:** encoder ARI ranges 0.07–0.26 across seeds; sector match is best with 60-day windows and near chance with 250-day windows.

Full write-up: `Experiment3_GroupStocks/Experiment3_results.md`.

## 5. Project 4: recovering missing or noisy returns

Same-day peer returns recover a large part of a hidden return: ridge regression on all peers is best (6.5% better than the sector average), and a masked denoising autoencoder is best at removing noise.

**Design.** 219 stocks, train 2000–2014, validation 2015–2018, test 2019–2026. One known return per test day is hidden (1,925 cases, fixed seed, the same for every method); each method predicts it from that day’s other returns. Metric: mean absolute error (MAE) in percentage points, with 95% intervals from resampling test days.

| Method | MAE (%) | vs. sector mean | 95% interval | Correlation with truth |
| --- | --- | --- | --- | --- |
| Guess zero | 1.425 | +33.6% | +28.2 to +39.0 | – |
| Market average | 1.212 | +13.6% | +10.4 to +17.0 | 0.52 |
| **Sector average (baseline)** | 1.067 | – | – | 0.64 |
| Sector beta | 1.052 | −1.3% | −2.7 to −0.1 | 0.65 |
| **Peer ridge regression** | **0.998** | **−6.5%** | −8.9 to −4.1 | 0.69 |
| Masked denoising autoencoder | 1.022 | −4.2% | −7.2 to −1.1 | 0.69 |

- **Peers explain much of a stock’s day:** the sector average alone correlates 0.64 with the hidden return and cuts error by a quarter versus guessing zero.
- **Learning which peers matter helps,** and the linear ridge does it best. The autoencoder is significantly better than the baseline but slightly behind ridge, as on the simulated linear market.
- **Tight sectors favour the plain average:** in Utilities the sector mean beats every learned method; in broad sectors (Financials, Materials, Communication Services) learned methods gain 7–16%.
- **Big moves stay hard:** above 3% a move is usually company news. The autoencoder makes bolder predictions: 6% worse than the sector mean on quiet days, 12% better on the largest moves.
- **Noise removal (extension):** with Gaussian noise of 0.5–2 times a stock’s SD, the denoising autoencoder beats leaving values alone and both shrinkage rules at every level, 15–22% better than shrinking toward zero.

Full write-up: `docs/project4_results.md`.

## 6. Milestone project and web application (submodule)

The `cs675_milestone_project` submodule (github.com/av477/cs675\_milestone\_project) re-tests the ranking idea at a one-day horizon with earnings data, adds four side studies, and packages every result in a tested, deployable web app.

### Next-day ranking with earnings features

Target: tomorrow’s return minus the average stock’s. 12 price features plus 3 earnings features from SEC EDGAR 8-K filings (21,207 releases, 2003–2026, timed so after-close releases count from the next day). Walk-forward K-fold with 10 test folds of about 2.4 years, a 5-day embargo, tuning inside each training window, and a daily top/bottom-10% portfolio at 0.05% cost per unit of turnover.

| Model | Mean IC | AUC | Sharpe after costs | Folds positive after costs | Annual return after costs |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.0241 | 0.512 | −0.66 | 3/10 | −8.8% |
| LightGBM | 0.0171 | 0.508 | +0.18 | 5/10 | +5.8% |
| Random Forest | 0.0164 | 0.508 | **+0.47** | **7/10** | **+12.1%** |
| Ridge (L2) | 0.0147 | 0.507 | −0.03 | 5/10 | +4.0% |
| 1-week reversal rule | 0.0147 | 0.507 | −0.33 | 2/10 | −3.4% |
| Buy all stocks equally | – | – | 1.11 | 10/10 | +17.8% |

- **Same story as Part 1 at a shorter horizon:** IC is positive in all 10 folds for every model; logistic regression predicts best but trades too much; Random Forest’s steadier predictions trade less and earn the most after costs.
- **Earnings features help every model** (e.g. Random Forest Sharpe after costs 0.18 → 0.47).
- **No model beats buying all stocks,** and a leakage demonstration shows shuffled K-fold overstates IC by 7–18%.

### Side studies

- **Earnings event study:** reactions to earnings are not predictable by stock or quarter; a stock’s beat rate in 2016–21 barely predicts 2021–26 (correlation 0.05), and no quarter is significantly better (p = 0.60).
- **1-, 5- and 10-year price projections** (random walk with drift) for 10 large stocks: actual prices fell inside the 80% range 85–91% of the time when back-tested, so the ranges are honest; shrinking every stock’s growth toward the average (9.2% a year) gave better 5- and 10-year medians.
- **Market direction:** over 5 and 10 days, tuned models do no better than always predicting “up” (+0.2 and −0.1 points, not significant).
- **Reconstruction score and volatility:** an autoencoder’s daily reconstruction error does not improve forecasts of next week’s market volatility beyond recent volatility (−0.3%, p = 0.19).

### Web application

A FastAPI site (Docker image, CI workflow publishing to Docker Hub) shows every result, the next earnings date for 88 analyzed stocks with an empirical-Bayes chance of beating the market that day (48.6–53.5%), live news from free sources, and a JSON API. Its 177 automated tests pass (run during this review).

## 7. Cross-cutting findings, limitations and future work

The five studies approach the data from different angles and agree on one picture: strong, stable, mostly linear co-movement, plus a thin layer of predictable relative returns that trading costs largely absorb.

### What the studies agree on

| Finding | Evidence |
| --- | --- |
| A market factor dominates daily movement | 1 factor rebuilds 35% of a new day (Experiment 2); market factor 22% to 57% of daily variation, highest in crises (Part 1 PCA) |
| Sectors are a real second layer, but not the whole story | Same-sector pairs 0.42 vs. cross-sector 0.30 (Experiment 3); sector average correlates 0.64 with a hidden return (Project 4); blind grouping matches sectors only weakly (ARI 0.12) |
| The structure is linear and stable | PCA beats autoencoders (Experiment 2); ridge beats the denoising autoencoder (Project 4); LightGBM only matches logistic regression on accuracy (Part 1); factors learned on 2010–2018 fit 2020–2026 almost equally well |
| Neural networks help where nonlinearity matters | Denoising autoencoder best at noise removal and on the largest hidden moves (Project 4); four-bit encoder matches sectors better than the hierarchy (Experiment 3) |
| Relative returns are slightly predictable, mainly through reversal | IC 0.03 over 5 days (Part 1) and 0.02 over 1 day (submodule), positive in every out-of-sample period |
| Costs, not prediction, limit profit | Weekly strategy 16.6% → 2.6% a year after costs (Part 1); best daily strategy +12.1% vs +17.8% for buying all stocks (submodule) |
| Many plausible signals are not useful | Market direction, earnings-reaction persistence and reconstruction-based volatility forecasts all fail their baselines (submodule) |

### Limitations

- **Survivorship bias** (all studies): only today’s S&P 500 members, which flatters absolute returns, small stocks and every buy-and-hold benchmark.
- **Current GICS sectors applied to all years:** for example, Google and Meta were not “Communication Services” before 2018.
- **Different splits, horizons and cost levels** across studies (5-day vs 1-day horizons; test periods from 2005, 2019, 2020 or 2021; costs of 0.10% vs 0.05%), so their numbers should be compared in direction, not in size.
- **Multiple comparisons:** many models and stocks were tried on the same data; the leading results survive (t-statistics above 10), but small differences between models do not.
- **Simple trading model:** one cost level, no short-borrowing costs or market impact.

### Future work

- [ ] **Reduce turnover** (slower rebalancing, holding buffers, signal smoothing), which matters more than model choice.
- [ ] **Step 4 peer-group features,** using the return-PCA peers (Experiment 2 and Part 1) or ridge peer weights (Project 4).
- [ ] **An LSTM on Part 1’s task and folds (Step 7b),** to compare directly with the Kaggle model’s architecture.
- [ ] **Point-in-time index membership and historical sectors,** to remove survivorship bias.
- [ ] **One shared evaluation calendar and cost level** across studies, so results can be compared in size.

## 8. Repository review

The repository is well organised and reproducible, and the tests that could be run here pass; a few inconsistencies between studies are worth fixing before submission.

### What the repository contains

| Part | Code | Write-up | Run with outputs | Tests |
| --- | --- | --- | --- | --- |
| Part 1 | `ds675_part1.ipynb` / `.py` | `docs/part1_results.md` / `.pdf` | `runs/ds675_part1_kaggle_run_2026-11-23.ipynb` | `tests/test_no_lookahead.py` |
| Experiment 2 | `Experiment2_FactorReconstruction/` | `Experiment2.md`, `Experiment2_results.pdf` | `runs/ds675_experiment2_run_2026-12-16.ipynb` | synthetic factor data (`tests/make_synthetic_factors.py`) |
| Experiment 3 | `Experiment3_GroupStocks/` | `Experiment3_results.md` | `runs/ds675_experiment3_run_2026-12-16.ipynb` | simulated market in the notebook |
| Project 4 | `ds675_project4.ipynb` / `.py` | `docs/project4_results.md` | – | `tests/test_project4.py` |
| Milestone project | `cs675_milestone_project/` (submodule) | its README and `results/*.md` | `results/` CSVs and charts | 177 web-app tests (pytest) |

### Checks run during this review

| Check | Result |
| --- | --- |
| Part 1 lookahead, label and purge test on synthetic data | Passed |
| Experiment 2 end to end on synthetic factor data, from the repository root | Ran without errors; linear autoencoder matched PCA |
| Milestone web-app test suite | 177 passed |
| Submodule link | Pinned at 4d9e7bd; the submodule’s latest commit has identical content, so the link is current |
| Project 4 test | Not run here: it needs PyTorch, which could not be downloaded in this review environment |

### Strengths

- **Every study pairs a notebook with a plain script** (jupytext) and keeps an executed run with outputs, so results can be checked without rerunning.
- **Leakage is guarded explicitly:** lookahead tests, purges and embargoes, separate validation periods, fixed hidden entries in Project 4, and a shuffled-K-fold leakage demonstration in the submodule.
- **Every model is compared with simple baselines,** and most results report uncertainty (seeds, t-statistics, resampled intervals).
- **The data is not committed,** and each README explains how to download and rebuild it.

### Issues to fix

1. **Two sector lists:** Experiment 2 uses a sector map written into its notebook, while Project 4 and Experiment 3 use `ref/sp500_sectors.csv`. Switching Experiment 2 to the shared file (and rerunning it) would make the sector results consistent.
2. **Different evaluation calendars and costs** (Section 7): state this clearly wherever results from different studies appear side by side.
3. **Repository name:** the submodule’s README says it belongs to `ikoutis-course-projects/CS675-Project-Group3`, while this repository is `ap3478/CS675-Project`. Confirm which is the submission repository and align the links.
4. **Two Sharpe figures for the buy-all benchmark** in the submodule README (1.11 averaged over folds, 0.91 over the whole period) can confuse readers; label which is which.
5. **Part 1’s README still lists open steps** (Step 4 peer groups, Step 7b LSTM); either complete them or mark them as future work in the final submission.
6. **Python versions differ:** the main repository needs Python 3.10+, the submodule 3.12+. One stated version would simplify setup.
