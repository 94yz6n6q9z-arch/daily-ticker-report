# Market regimes used as the portfolio-level circuit breaker

`ndx_stormwarning_regime.csv` — daily output of the locked NDX Storm-Warning strategy
(`94yz6n6q9z-arch/ndx-stormwarning`, `v1opt.run4()`, run 31 Dec 2026 on the repo's live data:
pre-tax 30.4% CAGR / −23.1% max drawdown / 57 switches; the pinned canon on the frozen June-2026
reference data is 31.7% / −23%). Columns: `state` (LONG / CASH / SHORT / LEV / OVL), `lev`
(−1, 0, 0.5, 1, 2, 3), `score` (storm score 0–100), `ndx` (NASDAQ-100 close), `dd_peak`
(drawdown from the 2-year high).

The compounder portfolio is long-only and unlevered, so its exposure is `clip(lev, 0, 1)`:
cash when the strategy is in cash or short, half when the de-risk ladder is at 0.5×, fully
invested otherwise (the 2× / 3× recovery legs are 1× for stocks). The exposure known at a
close applies to the next day's return — no look-ahead. Regenerate with:

    cd ndx-stormwarning && python -c "from ndxsw import config, v1opt as V; ..."  (see analysis notes)
