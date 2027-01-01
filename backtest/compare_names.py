"""Trailing returns and drawdowns of two groups of names (Raul, 1 Jan 2027: the 11 international names the rule would add
vs the 11 US names they would displace). Reads the price cache (and the FX cache for USD returns).

  python backtest/compare_names.py --groups "intl:6181.HK,9863.HK;us:MU,PLTR" --results-dir backtest/results_2007_intl
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backtest"))
from run_backtest import PRICE_DIR, FX_DIR, ticker_ccy  # noqa: E402


def load_close_usd(t: str) -> pd.Series:
    f = PRICE_DIR / f"{t.replace('/', '-')}.parquet"
    if not f.exists():
        return pd.Series(dtype=float)
    d = pd.read_parquet(f)
    c = d["Close"].astype("float64").dropna()
    c.index = pd.to_datetime(c.index).tz_localize(None) if getattr(c.index, "tz", None) is not None else pd.to_datetime(c.index)
    c = c[~c.index.duplicated()].sort_index()
    ccy = ticker_ccy(t)
    if ccy != "USD":
        fxf = FX_DIR / f"{'GBP' if ccy == 'GBp' else ccy}USD.parquet"
        if fxf.exists():
            fx = pd.read_parquet(fxf)["fx"]
            fx.index = pd.to_datetime(fx.index)
            r = fx.reindex(c.index.union(fx.index)).ffill().reindex(c.index).bfill()
            c = c * r.values * (0.01 if ccy == "GBp" else 1.0)
    return c


def stats(c: pd.Series, end: pd.Timestamp, years: int) -> dict:
    start = end - pd.DateOffset(years=years)
    w = c[(c.index > start) & (c.index <= end)]
    if len(w) < 30 or w.iloc[0] <= 0:
        return {"ret": np.nan, "dd": np.nan, "n": len(w)}
    base = c[c.index <= start]
    p0 = float(base.iloc[-1]) if len(base) else float(w.iloc[0])
    ret = float(w.iloc[-1] / p0 - 1.0)
    path = pd.concat([pd.Series([p0], index=[start]), w]) if len(base) else w
    dd = float((path / path.cummax() - 1.0).min())
    return {"ret": ret, "dd": dd, "n": len(w), "since": w.index[0].date()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", required=True, help='"label:T1,T2;label2:T3,T4"')
    ap.add_argument("--results-dir", default=str(ROOT / "backtest" / "results_2007_intl"))
    ap.add_argument("--end", default="2026-12-31")
    args = ap.parse_args()
    end = pd.Timestamp(args.end)
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    md = [f"# Trailing returns and drawdowns to {end:%d %b %Y} (USD, dividends excluded)\n"]
    rows = []
    for grp in args.groups.split(";"):
        label, names = grp.split(":", 1)
        tickers = [x.strip() for x in names.split(",") if x.strip()]
        md.append(f"## {label}\n")
        md.append("| Ticker | 1y return | 1y max DD | 2y return | 2y max DD | 3y return | 3y max DD | Data since |\n|---|---:|---:|---:|---:|---:|---:|---|")
        closes = {}
        for t in tickers:
            c = load_close_usd(t)
            closes[t] = c
            s = {y: stats(c, end, y) for y in (1, 2, 3)} if len(c) else {y: {"ret": np.nan, "dd": np.nan} for y in (1, 2, 3)}
            rows.append({"group": label, "ticker": t, **{f"ret{y}": s[y]["ret"] for y in (1, 2, 3)}, **{f"dd{y}": s[y]["dd"] for y in (1, 2, 3)}, "since": c.index[0].date() if len(c) else None})
            f = lambda v: "–" if (v is None or (isinstance(v, float) and np.isnan(v))) else f"{v:+.0%}"  # noqa: E731
            md.append(f"| {t} | {f(s[1]['ret'])} | {f(s[1]['dd'])} | {f(s[2]['ret'])} | {f(s[2]['dd'])} | {f(s[3]['ret'])} | {f(s[3]['dd'])} | {c.index[0].date() if len(c) else '–'} |")
        # equal-weight basket, rebalanced daily, names enter when their data starts
        px = pd.DataFrame({t: c for t, c in closes.items() if len(c)}).sort_index()
        px = px[px.index <= end]
        r = px.pct_change()
        basket_lines = []
        for y in (1, 2, 3):
            start = end - pd.DateOffset(years=y)
            rr = r[(r.index > start)]
            port = rr.mean(axis=1, skipna=True).fillna(0.0)
            v = (1 + port).cumprod()
            if len(v):
                basket_lines.append(f"{y}y: **{v.iloc[-1] - 1:+.0%}**, max DD **{(v / v.cummax() - 1).min():+.0%}**")
        g = pd.DataFrame([x for x in rows if x["group"] == label])
        md.append(f"\nAverage of the names: 1y {g['ret1'].mean():+.0%} (median {g['ret1'].median():+.0%}), 2y {g['ret2'].mean():+.0%}, 3y {g['ret3'].mean():+.0%}; "
                  f"average max drawdown 1y {g['dd1'].mean():+.0%}, 2y {g['dd2'].mean():+.0%}, 3y {g['dd3'].mean():+.0%}.")
        md.append("Equal-weight basket (daily rebalanced, each name from its listing): " + "; ".join(basket_lines) + "\n")
    pd.DataFrame(rows).to_csv(out / "compare_names.csv", index=False)
    (out / "compare_names.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
