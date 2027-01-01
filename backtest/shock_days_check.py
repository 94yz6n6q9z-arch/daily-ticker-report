"""Reconcile the market-wide shock-day flags (the memory project's test) between its reference implementation and the lane's port.
Prints, for a date window, the S&P drawdown-sigma and day-sigma readings and both flags.  Run in Actions on the price cache:
  python backtest/shock_days_check.py --from 2026-02-15 --to 2026-04-15 [--stock 000660.KS]"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from backtest.run_backtest import _price_path  # noqa: E402


def closes(t):
    d = pd.read_parquet(_price_path(t)); c = d["Close"].astype(float).dropna(); c.index = pd.to_datetime(c.index); return c[~c.index.duplicated()].sort_index()


def memory_project_flags(sp_close, index, cfg=dict(sp_vol_win=60, sp_dd_sigma=-4.0, sp_day_sigma=-2.0, sp_peak_window=250)):
    ret = sp_close.pct_change(); vol = ret.rolling(cfg["sp_vol_win"]).std()
    dd = sp_close / sp_close.rolling(cfg["sp_peak_window"], min_periods=20).max() - 1
    worst = lambda s: pd.concat([s, s.shift(1)], axis=1).min(axis=1)  # noqa: E731
    day = worst(ret / vol).reindex(index, method="ffill"); dds = worst(dd / vol).reindex(index, method="ffill")
    return day, dds, ((dds <= cfg["sp_dd_sigma"]) | (day <= cfg["sp_day_sigma"])).fillna(False)


ap = argparse.ArgumentParser(); ap.add_argument("--from", dest="d0", default="2026-02-15"); ap.add_argument("--to", dest="d1", default="2026-04-15"); ap.add_argument("--stock", default="000660.KS")
a = ap.parse_args()
sp = closes("^GSPC"); st = closes(a.stock)
day, dds, flag = memory_project_flags(sp, st.index)          # on the stock's own calendar, as the memory project does
day_us, dds_us, flag_us = memory_project_flags(sp, sp.index)  # on the US calendar, as the lane does
w = (st.index >= a.d0) & (st.index <= a.d1)
print(f"{'date':10s} {'stock close':>12s} {'day σ':>7s} {'dd σ':>7s} {'flag(stock cal)':>16s} {'flag(US cal)':>13s}")
for d in st.index[w]:
    fu = flag_us.reindex([d], method="ffill").iloc[0] if len(flag_us) else None
    du = day_us.reindex([d], method="ffill").iloc[0]; ddu = dds_us.reindex([d], method="ffill").iloc[0]
    print(f"{d.date()} {st[d]:12.0f} {day[d]:7.2f} {dds[d]:7.2f} {str(bool(flag[d])):>16s} {str(bool(fu)):>13s}   (US cal: day {du:.2f} dd {ddu:.2f})")
print("\nS&P closes in the window:"); sw = sp[(sp.index >= a.d0) & (sp.index <= a.d1)]
print(pd.DataFrame({"close": sw.round(1), "ret%": (sp.pct_change()[sw.index] * 100).round(2), "dd250%": ((sp / sp.rolling(250, min_periods=20).max() - 1)[sw.index] * 100).round(2), "vol60%": (sp.pct_change().rolling(60).std()[sw.index] * 100).round(2)}).to_string())
