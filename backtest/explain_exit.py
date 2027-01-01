"""Explain one trade's exit: the stock's path from entry to exit, day by day, with the state machine's
reading (Caution / Exit and which condition), the TCB-lite level, and where each exit rule would have sold.

Raul, 1 Jan 2027: "Explain me the exit of Samsung on Caution — from the peak it is way more than 30%;
don't we have the circuit breaker kicking in?"

Usage (Actions, mode=tool):
  python backtest/explain_exit.py --ticker 005930.KS --entry 2026-04-08 --exit 2026-09-04 [--from 2026-06-01]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backtest.run_backtest import load_prices, load_fx, prices_to_usd, ticker_ccy  # noqa: E402
import gc_score  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", required=True)
    ap.add_argument("--entry", required=True)
    ap.add_argument("--exit", required=True)
    ap.add_argument("--from", dest="from_", default=None, help="first day of the day-by-day table (default: 40 sessions before the peak)")
    ap.add_argument("--confirm", type=int, default=5)
    a = ap.parse_args()

    t = a.ticker
    raw = load_prices([t], min_rows=300)
    if t not in raw:
        print(f"no prices for {t}"); return
    local = raw[t].copy()
    ccy = ticker_ccy(t)
    usd = prices_to_usd({t: raw[t].copy()}, load_fx([ccy], skip_download=True))[t] if ccy != "USD" else raw[t].copy()

    rows = []
    for lab, px in (("USD", usd), (ccy, local)):
        tf = gc_score.technical_frame(px)
        st, ext = gc_score.state_series(tf)
        tcb = gc_score.tcb_levels(px)
        comp = gc_score.tcb_components(px)
        tf["state"] = st; tf["tcb"] = tcb
        for k in ("shock", "drawdown", "distribution", "trend_break", "stopout"):
            tf["tcb_" + k] = comp[k]
        rows.append((lab, tf))

    e0, e1 = pd.Timestamp(a.entry), pd.Timestamp(a.exit)
    print(f"# {t} — entry {a.entry}, exit {a.exit} (the backtest's Caution/Exit, {a.confirm}-day confirmation)\n")
    for lab, tf in rows:
        w = tf.loc[e0:e1]
        if w.empty:
            print(f"{lab}: no rows in the window"); continue
        c = w["close"]
        pk_d = c.idxmax(); pk = c.max()
        print(f"## {lab} tape")
        print(f"entry close {c.iloc[0]:,.2f} → peak {pk:,.2f} on {pk_d.date()} ({pk / c.iloc[0] - 1:+.1%}) → exit close {c.iloc[-1]:,.2f} "
              f"({c.iloc[-1] / c.iloc[0] - 1:+.1%} on the trade, {c.iloc[-1] / pk - 1:+.1%} from the peak, {(e1 - pk_d).days} days after it)")
        # first day of the confirmed Caution/Exit run that produced the exit
        bad = w["state"].isin(["Caution", "Exit"]).astype(int)
        run = bad.groupby((bad != bad.shift()).cumsum()).cumsum()
        first_sig = None
        for d in w.index[::-1]:
            if bad.loc[d] == 0:
                break
            first_sig = d
        if first_sig is not None:
            r = w.loc[first_sig]
            why = []
            if r["close"] < r["sma150"]: why.append("close < 150-day")
            if r["rs63"] < -0.10: why.append(f"RS63 {r['rs63']:+.1%} < -10%")
            if r["sma50"] < r["sma150"]: why.append("50-day < 150-day")
            if bool(r.get("below200_5", False)): why.append("5 days below the 200-day")
            if r["dd252"] < -0.30: why.append(f"dd252 {r['dd252']:+.1%} < -30%")
            print(f"first day of the Caution/Exit run: {first_sig.date()} at {r['close']:,.2f} ({r['close'] / pk - 1:+.1%} from the peak) — {', '.join(why) or '?'}")
        # where other rules would have sold, from the peak
        after = tf.loc[pk_d:e1]
        dd = after["close"] / pk - 1.0
        for lvl in (-0.15, -0.20, -0.25, -0.30):
            hit = dd[dd <= lvl]
            if len(hit):
                d = hit.index[0]
                print(f"  trail {lvl:+.0%} from the peak close: {d.date()} at {after.loc[d, 'close']:,.2f}")
        for L in (2, 3):
            hit = after[after["tcb"] >= L]
            if len(hit):
                d = hit.index[0]
                print(f"  TCB-lite L{L}: {d.date()} at {after.loc[d, 'close']:,.2f} ({after.loc[d, 'close'] / pk - 1:+.1%} from the peak)")
            else:
                print(f"  TCB-lite L{L}: never in the window")
        ema_break = after[(after["close"] < after["ema20"])]
        s50 = after[(after["close"] < after["sma50"])]
        for nm, hit in (("first close < EMA20", ema_break), ("first close < 50-day", s50)):
            if len(hit):
                d = hit.index[0]; print(f"  {nm}: {d.date()} at {after.loc[d, 'close']:,.2f} ({after.loc[d, 'close'] / pk - 1:+.1%} from the peak)")
        print(f"  150-day line at the peak: {after['sma150'].iloc[0]:,.2f} ({after['sma150'].iloc[0] / pk - 1:+.1%} under the peak); "
              f"at the exit: {w['sma150'].iloc[-1]:,.2f}; close/150-day at the peak {pk / after['sma150'].iloc[0]:.2f}x; "
              f"6-month multiple at the peak {pk / tf['close'].shift(126).loc[pk_d]:.2f}x")
        print()

    for lab, tf in rows:
        start = pd.Timestamp(a.from_) if a.from_ else tf.loc[e0:e1, "close"].idxmax() - pd.tseries.offsets.BDay(40)
        w = tf.loc[start:e1 + pd.tseries.offsets.BDay(3)]
        pk = tf.loc[e0:e1, "close"].max()
        out = pd.DataFrame({
            "close": w["close"].round(2),
            "d1": (w["close"].pct_change()).round(3),
            "from_peak": (w["close"] / pk - 1).round(3),
            "ema20": w["ema20"].round(2), "sma50": w["sma50"].round(2), "sma150": w["sma150"].round(2),
            "rs63": w["rs63"].round(3), "dd252": w["dd252"].round(3),
            "state": w["state"], "tcb": w["tcb"],
            "shock": w["tcb_shock"].astype(int), "dd20": w["tcb_drawdown"].astype(int), "dist": w["tcb_distribution"].astype(int), "tbrk": w["tcb_trend_break"].astype(int),
        })
        if lab == "USD" and len(rows) > 1:
            out["fx"] = (rows[0][1]["close"] / rows[1][1]["close"]).reindex(w.index).round(6)
        print(f"## day by day ({lab} tape)")
        print(out.to_string())
        print()


if __name__ == "__main__":
    main()
