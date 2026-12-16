"""Synthetic prices with a known factor structure, for testing Experiment2_FactorReconstruction/ds675_experiment2.py.

Returns = beta_m * market + beta_s * sector factor + idiosyncratic noise (Student-t), with a volatility spike in
Feb-Apr 2020. Uses real tickers from the notebook's sector map so the sector logic is exercised; also adds a late
listing and a ticker with no sector, which must both be excluded.
usage: python make_synthetic_factors.py OUT.csv
"""
import sys

import numpy as np
import pandas as pd

out = sys.argv[1]
rng = np.random.default_rng(7)
src = open(__import__("os").path.join(__import__("os").path.dirname(__file__), "..",
                                      "Experiment2_FactorReconstruction", "ds675_experiment2.py")).read()
ns = {}
exec(src[src.index("SECTORS = {"):src.index("SECTOR_OF")], ns)
sectors = {s: ts.split()[:12] for s, ts in ns["SECTORS"].items()}

dates = pd.bdate_range("2009-12-01", "2026-08-31")
T = len(dates)
vol = np.ones(T)
vol[(dates >= "2020-02-20") & (dates <= "2020-04-30")] = 4.0          # crash regime
market = rng.standard_t(5, T) * 0.009 * vol
sector_f = {s: rng.standard_t(5, T) * 0.006 * np.sqrt(vol) for s in sectors}
rows = []
for s, tickers in sectors.items():
    for t in tickers:
        r = rng.uniform(0.7, 1.4) * market + rng.uniform(0.6, 1.2) * sector_f[s] \
            + rng.standard_t(4, T) * rng.uniform(0.008, 0.02)
        px = rng.uniform(20, 300) * np.exp(np.cumsum(r))
        d = pd.DataFrame({"Date": dates.strftime("%Y-%m-%d"), "Ticker": t, "Close": px, "Adj Close": px,
                          "Volume": rng.lognormal(15, 0.5, T).round()})
        rows.append(d.drop(index=d.sample(frac=0.001, random_state=len(rows)).index))   # a few missing days
late = rows[0].copy(); late["Ticker"] = "LATE"; late = late[late["Date"] >= "2015-01-01"]
nosec = rows[1].copy(); nosec["Ticker"] = "ZZZZ"
df = pd.concat(rows + [late, nosec]).sample(frac=1, random_state=1)
df.to_csv(out, index=False)
print(f"wrote {len(df):,} rows, {df['Ticker'].nunique()} tickers ({sum(map(len, sectors.values()))} with sectors)")
