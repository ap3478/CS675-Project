# Experiment 3 — Finding groups of stocks: results

**Research question:** do stocks with similar return histories fall into familiar sectors? Which pairs
from different sectors keep moving together?

Code: [`ds675_experiment3.ipynb`](ds675_experiment3.ipynb) (paired with `ds675_experiment3.py`), built
from the course's worked reference [`03-stock-groups-worked.ipynb`](03-stock-groups-worked.ipynb).
Background: [`Experiment3.md`](Experiment3.md).
Run: real S&P 500 data (`master_stock_data.csv`, the Kaggle file used in Part 1 and Project 4),
16 December 2026, CPU, about 15 seconds. The run with all outputs:
[`runs/ds675_experiment3_run_2026-12-16.ipynb`](../runs/ds675_experiment3_run_2026-12-16.ipynb).

**Short answer.** Only loosely. Stocks in the same sector do move together more: one year later, the
average same-sector pair has a correlation of 0.42, against 0.30 for the average cross-sector pair. But
groups formed from 100 days of returns rebuild sectors only weakly. The four-bit encoder reaches an
adjusted Rand index (ARI) of about 0.12 on average, where 0 is chance and 1 is groups identical to sectors.
The correlation hierarchy reaches 0.08. Cross-sector pairs that a method puts in the same group do keep
moving together more than a typical cross-sector pair, in 24 of 25 years for the encoder and 25 of 25 for
the hierarchy. The margin is small, about 0.03 to 0.04 in correlation. The most persistent pairs link
Financials with Industrials, such as GE with PRU, C, BAC, GS and MS, or HON with JPM.

## 1. Setup

| Item | Choice |
|---|---|
| Data | 232 tickers, 6,703 trading days, 2000-01-04 to 2026-08-31. Daily simple returns from Adj Close on a shared trading calendar, with Part 1 cleaning (CICC excluded, single-day bad prints removed, daily moves above 100% set to missing). No bad prints were found, and 2 returns above 100% were set to missing. |
| Sectors | Current GICS sectors from [`ref/sp500_sectors.csv`](../ref/sp500_sectors.csv), applied to all years. All 232 tickers matched. The dataset covers 10 sectors: it has no Real Estate stocks. |
| Split | 60 / 20 / 20 of dates in time order. Train 2000-01-04 to 2015-12-28, validation 2015-12-29 to 2021-04-27, test 2021-04-28 to 2026-08-31. |
| Formation window | Last 100 training days: 2015-08-06 to 2015-12-28. |
| Later windows | First 100 validation days (2015-12-29 to 2016-05-20) and first 100 test days (2021-04-28 to 2021-09-17). |
| Universe | Stocks with a sector and every return observed in the formation window: 222 stocks, 10 sectors, 21,679 cross-sector pairs and 2,852 same-sector pairs. Later windows never filter the universe. |
| Later correlations | Computed for a pair only if both stocks are observed on at least 80% of that window's days. Every pair qualified in this run. |

## 2. Methods

| Method | How it forms groups |
|---|---|
| **Correlation hierarchy (baseline)** | Distance 1 − correlation over the formation window, average-linkage hierarchical clustering, cut at the encoder's number of occupied groups. |
| **Four-bit encoder** | Each stock's standardised formation history is one observation. An autoencoder with a 4-unit tanh hidden layer (scikit-learn `MLPRegressor`, seed 17) reproduces it; each hidden unit is split at its median across stocks, giving up to 16 groups. |

**Scores**

| Score | Meaning |
|---|---|
| ARI | Adjusted Rand index between groups and sectors: 0 = chance agreement, 1 = groups identical to sectors. |
| Purity | Share of stocks whose group's most common sector is their own. |
| Grouped cross-sector pairs | Pairs from different sectors placed in the same group: how many, and their mean correlation in each later window. |
| References | Mean later correlation of all cross-sector pairs and of all same-sector pairs, over the same windows and universe. |

## 3. Do groups fall into familiar sectors?

Source: `e3_main_scores.csv`; the "Sector composition" section of the notebook.

| Method | Occupied groups | ARI | Purity |
|---|---|---|---|
| Four-bit encoder | 16 | 0.146 | 0.464 |
| Correlation hierarchy (matched) | 16 | −0.005 | 0.257 |

**Sector composition.**

- **Four-bit encoder.** The clearest sector groups are:
  - all 9 Utilities in one group, with 4 Consumer Staples;
  - 10 of 17 Energy stocks in one group;
  - 18 of 38 Health Care stocks in one group;
  - 9 Information Technology stocks in one group;
  - 7 Consumer Staples stocks in one group.

  Financials and Industrials are spread across many groups and often share them, which is where most
  cross-sector pairs come from (section 4).
- **Correlation hierarchy.** At 16 groups it puts 195 of the 222 stocks in one large group. It separates
  one Health Care cluster of 10 stocks, and the other 14 groups hold 1 or 2 stocks each. Average linkage
  on 1 − correlation splits off the least-correlated stocks first. When every stock shares a strong market
  factor, a cut at 16 groups therefore doesn't reach sector structure.

**Interpretation.** Sectors are real in the data: same-sector pairs are clearly more correlated than
cross-sector pairs in every window (section 4). But at 16 groups from 100 days of returns, neither method
comes close to reproducing GICS sectors. The encoder does better here, largely because its median splits
force groups of similar size. Only sectors driven by one strong common factor form clean groups:
Utilities (interest rates), Energy (oil prices) and, partly, Health Care.

## 4. Which cross-sector pairs keep moving together?

Source: `e3_main_scores.csv`.

| | Validation pairs | Validation mean corr | Test pairs | Test mean corr |
|---|---|---|---|---|
| Four-bit encoder, grouped cross-sector pairs | 1,229 | 0.411 | 1,229 | 0.281 |
| Correlation hierarchy, grouped cross-sector pairs | 16,804 | 0.357 | 16,804 | 0.232 |
| All cross-sector pairs (reference) | 21,679 | 0.343 | 21,679 | 0.219 |
| All same-sector pairs (reference) | 2,852 | 0.493 | 2,852 | 0.407 |

The encoder's grouped cross-sector pairs are more correlated than a typical cross-sector pair in both
later windows: by 0.068 right after formation, and by 0.062 about five years later. That is about half
the gap between cross-sector and same-sector pairs. The hierarchy's grouped pairs are barely above the
reference, because its one large group contains most cross-sector pairs.

### Strongest pairs

Source: `e3_cross_sector_pairs.csv`, sorted by the lower of the two later correlations. 983 of the
encoder's 1,229 grouped cross-sector pairs (80%) also share a hierarchy group; with one group holding 195
stocks, that overlap says little.

| Pair | Sectors | Formation corr | Validation corr | Test corr | Also grouped by hierarchy |
|---|---|---|---|---|---|
| GE / PRU | Industrials / Financials | 0.772 | 0.701 | 0.731 | yes |
| C / GE | Financials / Industrials | 0.685 | 0.714 | 0.671 | yes |
| ADM / CAT | Consumer Staples / Industrials | 0.549 | 0.658 | 0.660 | yes |
| BLK / TEL | Financials / Information Technology | 0.726 | 0.731 | 0.658 | yes |
| BAC / GE | Financials / Industrials | 0.661 | 0.669 | 0.651 | yes |
| EMR / TROW | Industrials / Financials | 0.729 | 0.677 | 0.647 | yes |
| HON / JPM | Industrials / Financials | 0.768 | 0.689 | 0.646 | yes |
| GE / GS | Industrials / Financials | 0.686 | 0.659 | 0.631 | yes |
| GE / MS | Industrials / Financials | 0.695 | 0.682 | 0.628 | yes |
| MS / TEL | Financials / Information Technology | 0.761 | 0.627 | 0.699 | yes |

### Sector combinations

Source: `e3_sector_combinations.csv`. Lift = grouped pairs' mean test correlation minus that of every pair
from the same two sectors. The table shows the most frequent combinations.

| Sector combination | Grouped pairs | Grouped mean test corr | All pairs mean test corr | Lift |
|---|---|---|---|---|
| Financials / Industrials | 101 | 0.533 | 0.479 | +0.054 |
| Financials / Information Technology | 95 | 0.267 | 0.207 | +0.060 |
| Financials / Health Care | 79 | 0.165 | 0.111 | +0.054 |
| Industrials / Information Technology | 68 | 0.342 | 0.236 | +0.106 |
| Health Care / Information Technology | 60 | 0.204 | 0.147 | +0.057 |
| Consumer Staples / Financials | 56 | 0.288 | 0.234 | +0.054 |
| Consumer Discretionary / Consumer Staples | 53 | 0.224 | 0.166 | +0.058 |
| Consumer Discretionary / Information Technology | 50 | 0.206 | 0.221 | −0.015 |
| Energy / Industrials | 41 | 0.400 | 0.396 | +0.003 |
| Consumer Staples / Utilities | 36 | 0.421 | 0.367 | +0.053 |

**Interpretation.**

- **Financials and Industrials.** The most persistent cross-sector links are between large banks, asset
  managers and insurers on one side and diversified industrial companies on the other. Both groups rise
  and fall with the business cycle and interest rates. Financials / Industrials is also the most
  correlated of the 40 sector combinations in `e3_sector_combinations.csv` (0.479 for every pair).
- **GE.** It appears in many of the top pairs. In 2015 it still owned a large finance arm (GE Capital),
  which fits its close link to banks.
- **Commodity-linked pairs.** ADM / CAT and CAT / FCX tie farm and mining equipment to commodity
  producers.
- **Consumer Staples and Utilities.** These defensive, rate-sensitive stocks also stay together
  (lift +0.053).
- **Lift.** The encoder adds the most within Industrials / Information Technology (+0.106).
- **Caveat.** These are high-beta, economically sensitive stocks, so part of what they share is a stronger
  exposure to the market itself (section 7).

## 5. Sensitivity

### Encoder seed

Source: `e3_seed_sensitivity.csv` (10 seeds, main formation window; mean ± standard deviation).

| Method | Groups | ARI | Purity | Validation mean corr | Test mean corr |
|---|---|---|---|---|---|
| Four-bit encoder | 15.7 ± 0.5 | 0.152 ± 0.047 | 0.459 ± 0.040 | 0.385 ± 0.018 | 0.262 ± 0.014 |
| Correlation hierarchy (matched) | 15.7 ± 0.5 | −0.005 ± 0.000 | 0.257 ± 0.000 | 0.357 ± 0.000 | 0.232 ± 0.000 |

- **ARI varies with the seed,** from 0.07 to 0.26. The exact groups depend on the random start.
- **The pair result holds for every seed.** The encoder's grouped cross-sector pairs stay above the
  all-cross-sector reference in every one of the 10 seeds: 0.357 to 0.416 against 0.343 in validation,
  and 0.239 to 0.286 against 0.219 in test.
- **Why the hierarchy barely moves:** with 15 or 16 groups occupied, its cuts are nearly identical.

### Formation window length

Source: `e3_window_sensitivity.csv`. Formation ends where training ends; later windows have the same
length.

| Window (days) | Stocks | Encoder ARI | Hierarchy ARI | Encoder test corr (pairs) | Hierarchy test corr (pairs) | All cross-sector test corr |
|---|---|---|---|---|---|---|
| 60 | 222 | 0.200 | 0.105 | 0.304 (1,171) | 0.316 (9,171) | 0.259 |
| 100 | 222 | 0.146 | −0.005 | 0.281 (1,229) | 0.232 (16,804) | 0.219 |
| 250 | 222 | 0.069 | −0.002 | 0.253 (3,169) | 0.260 (17,626) | 0.254 |

- **Shorter windows give a better sector match.** Sector match is best with the 60-day window, for both
  methods.
- **With 250 days, both methods lose their edge.** Sector match is near chance. The encoder occupies 15
  groups and puts 3,169 cross-sector pairs together, and those pairs are no more correlated later than a
  typical cross-sector pair (0.253 against 0.254).
- **How to read this:** longer windows mix several market phases, and the market factor dominates the
  correlations more.

### Formation date (rolling)

Source: `e3_rolling.csv` and [`e3_rolling.png`](../docs/figures/e3_rolling.png). Formation windows end on
the last trading day of each year from 2000 to 2024 (25 windows). Each is scored on the next 100 days and
on 100 days starting one year later.

| Method | Mean ARI | Mean next corr | Mean year-later corr | Years above the all-cross-sector reference (year later) |
|---|---|---|---|---|
| Four-bit encoder | 0.122 | 0.335 | 0.328 | 24 of 25 |
| Correlation hierarchy (matched) | 0.075 | 0.345 | 0.336 | 25 of 25 |
| All cross-sector pairs | — | 0.298 | 0.296 | — |
| All same-sector pairs | — | 0.418 | 0.416 | — |

![Rolling results](../docs/figures/e3_rolling.png)

**Interpretation.**

- **Sector match, year by year.** The encoder matches sectors better than the hierarchy in 21 of 25
  years. The hierarchy's ARI is near 0 in most years from 2006 to 2016, when it again puts most stocks in
  one large group.
- **Persistence.** Both methods' grouped cross-sector pairs are more correlated later than a typical
  cross-sector pair in nearly every year:
  - the average margin one year later is +0.031 for the encoder (about 1,200 pairs a year) and +0.039 for
    the hierarchy (about 9,800 pairs a year);
  - the encoder's pairs come out ahead of the hierarchy's in only 9 of 25 years;
  - so the encoder's better sector match doesn't come with more persistent cross-sector pairs.
- **The main split is one of the encoder's best cases.** Across the 25 years, the hierarchy matches or
  beats it on later correlation.
- **Stress periods.** In stress periods every correlation rises and the methods' margin shrinks. The
  formation window ending in 2018 is scored one year later in the first five months of 2020 (the COVID
  crash). There, grouped pairs reach 0.64 against 0.62 for all cross-sector pairs, because nearly
  everything moved together.

## 6. Answers

1. **Do stocks with similar return histories fall into familiar sectors?** Only partly.
   - Sector membership is a strong pattern in the returns: same-sector pairs are consistently more
     correlated, at 0.42 against 0.30 one year later.
   - But groups formed blind from 100 days of returns agree with GICS sectors only weakly: the average ARI
     is 0.12 for the encoder and 0.08 for the hierarchy, out of 1.
   - The sectors that do emerge are those with one dominant common driver: Utilities, Energy and part of
     Health Care.
   - Agreement is best with short (60-day) windows and fades with long (250-day) ones.
2. **Which pairs from different sectors keep moving together?** Mainly Financials with Industrials (the
   persistent pairs are listed in section 4), plus:
   - Financials or Industrials with Information Technology;
   - commodity-linked pairs such as ADM / CAT and CAT / FCX;
   - the defensive Consumer Staples / Utilities combination.

   These pairs stay more correlated than a typical cross-sector pair in nearly every year. The margin is
   small (about 0.03 to 0.06), well below the advantage of being in the same sector.
3. **Encoder vs. hierarchy at the same number of groups:**
   - **Sector match:** the encoder is better in 21 of 25 years and in the main split. This is largely
     because its median splits give balanced groups, while average linkage leaves one large group plus a
     few outliers.
   - **Later correlation:** the encoder's grouped pairs are no more persistent. They hold about 1,200
     pairs a year against the hierarchy's 9,800, and the hierarchy's pairs are slightly more correlated
     one year later on average.

## 7. Limitations

- **Survivorship bias:** the dataset holds only current S&P 500 members, so past groupings miss companies
  that left the index.
- **Today's sectors for every year:** GICS changed over time (for example, the 2018 reshuffle moved GOOGL
  and META from Information Technology), so some "cross-sector" pairs were same-sector at the time.
- **No Real Estate:** the dataset has no Real Estate stocks, so only 10 of the 11 GICS sectors are tested.
- **Fully observed formation windows:** a stock missing even one return in a formation window is left out
  of that window's universe. In this data that removed 10 stocks from the main window: 9 that listed later
  (IR, FOXA, DOW, CRWD, DDOG, CARR, OTIS, PLTR, CEG) and EA, which has only 6 rows in the file.
- **Short windows:** 100 days of returns give noisy correlations for 222 stocks; the rolling results are
  the more reliable guide.
- **Market co-movement:** groups are formed on raw returns, so part of any later correlation is the market
  factor shared by all stocks. Pairs grouped from a high formation-window correlation are likely to stay
  above average partly because some stocks are simply more tied to the market. A sharper test would
  compare against pairs with the same formation correlation, or use market-adjusted returns.
- **Unequal pair counts:** the two methods occupy the same number of groups with very different group
  sizes, so their means rest on very different numbers of pairs (about 1,200 against 9,800 a year).

## 8. Reproduce

```bash
SP500_CSV=data/master_stock_data.csv OUT_DIR=results MPLBACKEND=Agg python Experiment3_GroupStocks/ds675_experiment3.py
```

Outputs: `e3_main_scores.csv`, `e3_cross_sector_pairs.csv`, `e3_sector_combinations.csv`,
`e3_seed_sensitivity.csv`, `e3_window_sensitivity.csv`, `e3_rolling.csv`, `e3_rolling.png`.
