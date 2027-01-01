"""The legends, on their own terms (Raul, 31 Dec 2026, 22:32 MTY): for hand-picked names over their strong runs — picked
with hindsight, which is the point of the exercise — what was the CAGR, and what would a "legend rule set" have made of them:
hold, exit only on the storm breaker (bear markets) or a stock-level circuit breaker, re-enter when the stock picks up again.

  python backtest/legend_sleeve.py --results-dir backtest/results_2007
Needs the price cache (backtest/cache/prices/<ticker>.parquet, from run_backtest.py) and the storm regime file.
Outputs legend_sleeve.md + legend_sleeve.csv in the results dir.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backtest"))
import gc_score as gs  # noqa: E402

PRICES = ROOT / "backtest" / "cache" / "prices"
REGIME = ROOT / "backtest" / "regimes" / "ndx_stormwarning_regime.csv"

# Raul's windows first; the rest are the obvious decade runs. All chosen with hindsight.
LEGENDS: List[Tuple[str, str, str]] = [
    ("AMZN", "2010-01-01", "2021-12-31"), ("NVDA", "2019-01-01", "2026-12-31"), ("NVDA", "2021-01-01", "2026-12-31"),
    ("AVGO", "2013-01-01", "2026-12-31"), ("AAPL", "2009-01-01", "2015-12-31"), ("AAPL", "2016-01-01", "2024-12-31"),
    ("NFLX", "2010-01-01", "2020-12-31"), ("MELI", "2010-01-01", "2021-12-31"), ("TSLA", "2013-01-01", "2021-12-31"),
    ("META", "2013-01-01", "2021-12-31"), ("GOOGL", "2009-01-01", "2021-12-31"), ("MSFT", "2014-01-01", "2024-12-31"),
    ("BKNG", "2009-01-01", "2018-12-31"), ("ISRG", "2009-01-01", "2021-12-31"), ("CRM", "2009-01-01", "2021-12-31"),
    ("ULTA", "2010-01-01", "2019-12-31"), ("ANET", "2015-01-01", "2026-12-31"), ("MA", "2009-01-01", "2021-12-31"),
]


def load_close(t: str) -> pd.Series:
    p = PRICES / f"{t}.parquet"
    if not p.exists():
        return pd.Series(dtype=float)
    d = pd.read_parquet(p)
    s = d["Close"].dropna()
    s.index = pd.to_datetime(s.index)
    return s[~s.index.duplicated()].sort_index()


def load_ohlcv(t: str) -> pd.DataFrame:
    d = pd.read_parquet(PRICES / f"{t}.parquet")
    d.index = pd.to_datetime(d.index)
    return d[~d.index.duplicated()].sort_index()


def stats(r: pd.Series) -> Dict[str, float]:
    r = r.dropna()
    if len(r) < 60:
        return {"CAGR": np.nan, "MaxDD": np.nan, "Years": np.nan}
    eq = (1 + r).cumprod()
    yrs = (r.index[-1] - r.index[0]).days / 365.25
    return {"CAGR": eq.iloc[-1] ** (1 / yrs) - 1, "MaxDD": (eq / eq.cummax() - 1).min(), "Years": yrs, "Final": eq.iloc[-1]}


def stock_breaker(close: pd.Series, out_at: float, window: int = 250) -> pd.Series:
    """1 = invested, 0 = out. Out on a close `out_at` (e.g. −0.25) below the rolling 250-day high; back in once the close is above
    a rising 50-day average (the storm strategy's re-entry logic). Decided at the close, applied from the next day by the caller."""
    hi = close.rolling(window, min_periods=60).max()
    dd = (close / hi - 1.0).values
    ma50 = close.rolling(50).mean()
    rising = (ma50 > ma50.shift(10)).values
    above = (close > ma50).values
    m = np.ones(len(close))
    on = True
    for i in range(len(close)):
        if np.isnan(dd[i]):
            m[i] = 1.0
            continue
        if on and dd[i] <= out_at:
            on = False
        elif (not on) and above[i] and rising[i]:
            on = True
        m[i] = 1.0 if on else 0.0
    return pd.Series(m, index=close.index)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=str(ROOT / "backtest" / "results_2007"))
    args = ap.parse_args()
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    reg = pd.read_csv(REGIME, parse_dates=["date"]).set_index("date").sort_index()
    lev = pd.to_numeric(reg["lev"], errors="coerce")
    storm = lev.clip(0, 1)
    storm2 = lev.clip(0, 2)
    rows = []
    sleeve: Dict[str, Dict[str, pd.Series]] = {}
    for t, a, b in LEGENDS:
        close = load_close(t)
        if close.empty:
            print(f"[legend] no prices for {t}")
            continue
        c = close.loc[a:b]
        if len(c) < 250:
            continue
        r = c.pct_change().fillna(0.0)
        ex_storm = storm.reindex(c.index).ffill().fillna(1.0).shift(1).fillna(1.0)
        ex_storm2 = storm2.reindex(c.index).ffill().fillna(1.0).shift(1).fillna(1.0)
        full_close = close.loc[:b]                                   # the breakers need history before the window
        sb25 = stock_breaker(full_close, -0.25).reindex(c.index).shift(1).fillna(1.0)
        sb30 = stock_breaker(full_close, -0.30).reindex(c.index).shift(1).fillna(1.0)
        sb20 = stock_breaker(full_close, -0.20).reindex(c.index).shift(1).fillna(1.0)
        try:
            tcb = gs.tcb_levels(load_ohlcv(t)).reindex(c.index).ffill().fillna(0).shift(1).fillna(0)
            tcb_ex = pd.Series(np.where(tcb >= 3, 0.0, np.where(tcb >= 2, 0.5, 1.0)), index=c.index)
        except Exception as ex:  # noqa: BLE001
            print(f"[legend] TCB failed for {t}: {ex!r}")
            tcb_ex = pd.Series(1.0, index=c.index)
        variants = {
            "buy & hold": r,
            "storm breaker only": r * ex_storm,
            "storm + stock breaker −25% (re-enter above rising 50-day)": r * ex_storm * sb25,
            "storm + stock breaker −30%": r * ex_storm * sb30,
            "storm + stock breaker −20%": r * ex_storm * sb20,
            "storm + tape circuit breaker (TCB L2 half / L3 out)": r * ex_storm * tcb_ex,
            "storm with V/bear 2x + stock breaker −25%": r * ex_storm2 * sb25,
        }
        key = f"{t} {a[:4]}–{b[:4]}"
        for name, rr in variants.items():
            st = stats(rr)
            invested = float((rr != 0).mean()) if name != "buy & hold" else 1.0
            rows.append({"legend": key, "ticker": t, "window": f"{a[:7]} → {b[:7]}", "rule": name, **st,
                         "time invested": invested if name == "buy & hold" else float(((ex_storm if 'storm' in name else 1) * (sb25 if '−25%' in name else (sb30 if '−30%' in name else (sb20 if '−20%' in name else (tcb_ex if 'tape' in name else 1)))) > 0).mean())})
            sleeve.setdefault(name, {})[key] = rr
    df = pd.DataFrame(rows)
    df.to_csv(out / "legend_sleeve.csv", index=False)
    md = ["# The legends on their own terms — CAGR over their strong runs, and under a legend rule set\n",
          "Names and windows chosen with hindsight (Raul's list first). 'storm breaker' = the NDX storm-warning exposure (1 / 0.5 / 0) applied to the "
          "stock; 'stock breaker −25%' = out on a close 25% below the stock's 250-day high, back in once it closes above a rising 50-day average; "
          "'tape circuit breaker' = Raul's TCB-lite levels on the stock (L2 half size, L3 out, its own reset). Leverage variant = the storm strategy's "
          "own 2x windows applied to the stock. No costs.\n"]
    md.append("| Legend | Rule | CAGR | Max DD | Time invested | Growth of 1 |\n|---|---|---:|---:|---:|---:|")
    for key, g in df.groupby("legend", sort=False):
        for _, x in g.iterrows():
            md.append(f"| {key if x['rule'] == 'buy & hold' else ''} | {x['rule']} | {x['CAGR'] * 100:.1f}% | {x['MaxDD'] * 100:.0f}% | {x['time invested'] * 100:.0f}% | {x['Final']:.1f}x |")
    # sleeve: equal weight across the legends active each day (daily rebalanced), per rule
    md.append("\n**The legends as a sleeve** — equal weight across whichever legends are inside their window on the day, rebalanced daily:\n")
    md.append("| Rule | CAGR | Max DD | Years |\n|---|---:|---:|---:|")
    for name, series in sleeve.items():
        panel = pd.DataFrame(series)
        port = panel.mean(axis=1, skipna=True).dropna()
        st = stats(port)
        md.append(f"| {name} | {st['CAGR'] * 100:.1f}% | {st['MaxDD'] * 100:.0f}% | {st['Years']:.1f} |")
    (out / "legend_sleeve.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
