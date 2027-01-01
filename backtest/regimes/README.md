# Market regimes used as the portfolio-level circuit breaker

`ndx_stormwarning_regime.csv` — daily output of the locked NDX Storm-Warning strategy
(`94yz6n6q9z-arch/ndx-stormwarning`, `v1opt.run4()`), regenerated 1 Jan 2027 on the repo's live data
(57 switches; the exposure is identical, day for day, to the file of 31 Dec 2026 the earlier backtests read).
The storm repo is read-only for this project: the export runs on a copy of it.

    python tools/export_storm_regime.py --repo /path/to/ndx-stormwarning

Columns:

| column | meaning |
|---|---|
| `state` | the regime each close leaves the strategy in: `LONG` (includes the drawdown ladder at 0.5× or 0), `CASH` / `SHORT` (the structural-bear posture, opened by the pre-peak warning latch), `LEV` (the recovery after a bear), `OVL` (the V-shape trade after an exogenous crash) |
| `lev` | the strategy's exposure at that close: −1, 0, 0.5, 1, 2, 3 |
| `score` | storm score 0–100 |
| `ndx` | NASDAQ-100 close |
| `dd_peak` | drawdown from the 2-year high |
| `latch` | the pre-peak warning latch (1 = armed) — used for a sensitivity test only |

How the Robotrader book reads it (backtest and live alike; everything known at a close applies from the next session):

- **Exposure** — `clip(lev, 0, 1)`: out when the strategy is in cash or short, half when its ladder is at 0.5×, full otherwise.
- **Leverage** (`gc_leverage.py`, never above 2×) — inside a leveraged storm trade that no short leg preceded (`OVL`, a V-shape
  window) the whole book runs at `min(lev, 2)`; after a structural bear (`LEV`) only names bought from the window's first day
  on run at 2×, until the NASDAQ-100 regains its high from before the bear, dropped under its 150-day and re-armed above a
  rising one.
- **The cyclicals' excuse** (`gc_lane.py`) — a market-wide fall excuses a cyclical only when it is exogenous: the previous
  close must not have left the strategy in `CASH` or `SHORT`.

Live days after the export come from `data/ndxsw_position.json` (the storm repo's `state/position.json`, fetched by the
daily workflow when the `NDXSW_TOKEN` secret is set): `exposure` and `regime` per day, in the same labels.
