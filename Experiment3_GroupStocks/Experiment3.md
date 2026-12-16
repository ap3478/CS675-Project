# Experiment 3 — Finding groups of stocks

## Notebooks

| Notebook | What it is |
|---|---|
| [`ds675_experiment3.ipynb`](ds675_experiment3.ipynb) | **Our experiment on the S&P 500 data**, built from the worked reference, with sectors from [`ref/sp500_sectors.csv`](../ref/sp500_sectors.csv). Paired with `ds675_experiment3.py` via jupytext. |
| [`03-stock-groups.ipynb`](03-stock-groups.ipynb) | Course starter: data loading, windows, scoring functions and the correlation-hierarchy baseline. The experiment cells are left empty to implement. |
| [`03-stock-groups-worked.ipynb`](03-stock-groups-worked.ipynb) | Course worked reference: the same notebook with a four-bit encoder implemented and compared with the matched baseline. |

Both run on simulated returns by default (5 industry groups, 40 stocks, 1,250 days).

## Research question

Do stocks with similar return histories fall into familiar sectors? Which pairs from different sectors
keep moving together?

## Data

| Setting | Meaning |
|---|---|
| `PRICE_CSV` | A `Date` column plus one adjusted-close column per ticker, on a common trading calendar, with every price present and positive |
| `SECTOR_CSV` | A `Ticker,Sector` lookup covering every stock column (required for this project) |
| `MARKET_COLUMN` | Optional index column in the price file; it is excluded from the stocks. Unset means the equal-weight average of the stocks |
| `MODEL_SEED` | Seed for the encoder (default 17) |

Returns are decimals (0.01 = 1%).

## Windows

- **Split:** dates are divided 60% train, 20% validation, 20% test, in time order.
- **Formation:** the last 100 training days. Groups are formed from these days only.
- **Evaluation:** the first 100 days of validation (to inspect groups) and of test (to check persistence).
  Shorter histories use equal-length windows.
- Sector names are used only when the groups are evaluated, never to form them.

## Baseline — correlation hierarchy

1. Distance between two stocks = 1 − their formation-window return correlation.
2. Average-linkage hierarchical clustering on that distance.
3. Cut the tree at every group count from 1 to 16, so the baseline can be matched to however many groups
   the experiment occupies.

## Experiment — four-bit encoder

1. Each stock's standardised formation history is one observation.
2. Fit an autoencoder with a 4-unit hidden layer (the worked reference uses `MLPRegressor`, tanh).
3. Split each hidden unit at its median across stocks: 4 bits per stock, so up to 16 groups.
4. Count the occupied groups on formation data and take the baseline cut with the same count.

## Evaluation

For each grouping, compared at the same number of occupied groups:

- **Sector composition:** a crosstab of groups against sectors.
- **Cross-sector pairs:** pairs from different sectors that share a group. Report the number of such pairs
  and their mean correlation in the validation and test windows.
- A missing mean means zero measurable pairs. Read the counts alongside the means.

**Open question from the starter:** how sensitive is the result to a different formation window?

## Optional reading

R. N. Mantegna, [*Hierarchical Structure in Financial Markets*](https://arxiv.org/abs/cond-mat/9802256),
arXiv:cond-mat/9802256 (1998); Eur. Phys. J. B 11, 193–197 (1999). Builds a hierarchical tree of stocks
from return correlations and shows that it recovers an economic taxonomy of the stocks. The paper uses the
distance √(2(1 − ρ)) and single linkage (a minimum spanning tree). The baseline here applies the same idea
with 1 − ρ and average linkage.
