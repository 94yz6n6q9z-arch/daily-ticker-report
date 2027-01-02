"""How big was each name when the rule bought it? (sanity check, 1 Jan 2027)

The backtest's universe is TODAY's index membership (MSCI World / EM holdings) carried back through time: a name that is in the
index now is eligible from its first price bar, whether or not it was large enough to be in any index then — and names that
fell out or were delisted since are missing. That flatters a growth screen. This tool measures the first half of the problem
on the canon's own trade log: the market value of each name on the day it was bought (FMP /historical-market-capitalization),
restated in today's dollars with the S&P 500 (a $2bn company of 2010 is worth about as much, relative to the market, as a $10bn
one today), and how much of the rule's result came from names below the size an index would have held.

    python tools/entry_size_check.py --results backtest/results_2007_x_dmmem_fin --out backtest/results_entry_size

It is an attribution, not a re-run: it says where the result came from, not what the result would have been without those names.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backtest"))

import run_backtest as rb          # noqa: E402
import universe as U               # noqa: E402

BUCKETS = [(0, 2, "under $2bn"), (2, 5, "$2–5bn"), (5, 10, "$5–10bn"), (10, 50, "$10–50bn"), (50, 1e9, "over $50bn")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default=rb.CANON_LANE)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    key = os.environ.get("FMP_API_KEY", "").strip()
    if not key:
        print("no FMP key"); sys.exit(1)
    fmp = rb.FMP(key, per_min=280)
    ix = pd.read_csv(Path(a.results) / "cyc_trades_index.csv")
    f = ix.loc[ix["variant"] == a.variant, "file"].iloc[0]
    tr = pd.read_csv(Path(a.results) / f, parse_dates=["entry", "exit"])
    spx = pd.read_parquet(rb._price_path("^GSPC"))["Close"].dropna().astype("float64")
    spx.index = pd.to_datetime(spx.index)
    spx_end = float(spx.iloc[-1])
    sym_of: Dict[str, str] = {t: (U.ADR_MAP.get(t) or rb.backtest_fmp_symbol(t)) for t in tr["ticker"].unique()}
    caps: Dict[str, pd.Series] = {}
    miss: List[str] = []
    for t, sym in sym_of.items():
        rows: List[dict] = []
        for frm, to in (("2006-06-01", "2013-12-31"), ("2014-01-01", "2020-12-31"), ("2021-01-01", "2027-01-31")):
            body = fmp.get("/historical-market-capitalization", {"symbol": sym, "from": frm, "to": to, "limit": 5000})
            if isinstance(body, list):
                rows += [x for x in body if isinstance(x, dict) and x.get("marketCap")]
        if not rows:
            miss.append(f"{t} ({sym})")
            continue
        s = pd.Series({pd.Timestamp(str(x["date"])[:10]): float(x["marketCap"]) for x in rows}).sort_index()
        caps[t] = s[~s.index.duplicated()]
    recs = []
    for r in tr.itertuples():
        s = caps.get(r.ticker)
        cap = np.nan
        if s is not None:
            v = s[s.index <= r.entry]
            if len(v) and (r.entry - v.index[-1]).days <= 40:
                cap = float(v.iloc[-1])
        lvl = spx[spx.index <= r.entry]
        scale = spx_end / float(lvl.iloc[-1]) if len(lvl) else np.nan
        recs.append({"ticker": r.ticker, "entry": r.entry.date(), "exit": (r.exit.date() if pd.notna(r.exit) else ""), "ret": r.ret, "cyclical": getattr(r, "cyclical", False),
                     "mcap_at_entry_bn": cap / 1e9 if np.isfinite(cap) else np.nan, "in_todays_dollars_bn": cap * scale / 1e9 if np.isfinite(cap) else np.nan})
    df = pd.DataFrame(recs)
    # the per-trade market values stay out of the repository (vendor data, public repo): only the tables below are written
    df["log"] = np.log1p(df["ret"].clip(lower=-0.99))
    tot = float(df["log"].sum())
    known = df[df["in_todays_dollars_bn"].notna()]
    md = ["# How big were the names when the rule bought them?\n",
          f"_trade log: {a.results} — {a.variant}; {len(df)} trades, market value at entry found for {len(known)} ({len(known) / max(1, len(df)):.0%}); "
          f"values restated in today's dollars with the S&P 500 (x{spx_end / float(spx[spx.index >= '2008-01-01'].iloc[0]):.1f} since January 2008)_\n",
          "| Market value at entry (today's dollars) | Trades | Share of trades | Win rate | Mean return | Median | Share of the summed log return |\n|---|---:|---:|---:|---:|---:|---:|"]
    for lo, hi, lab in BUCKETS:
        g = known[(known["in_todays_dollars_bn"] >= lo) & (known["in_todays_dollars_bn"] < hi)]
        md.append(f"| {lab} | {len(g)} | {len(g) / max(1, len(df)):.0%} | {(g['ret'] > 0).mean() if len(g) else float('nan'):.0%} | {g['ret'].mean() if len(g) else float('nan'):+.1%} | "
                  f"{g['ret'].median() if len(g) else float('nan'):+.1%} | {g['log'].sum() / tot if tot else float('nan'):.0%} |")
    unk = df[df["in_todays_dollars_bn"].isna()]
    md.append(f"| not found | {len(unk)} | {len(unk) / max(1, len(df)):.0%} | {(unk['ret'] > 0).mean() if len(unk) else float('nan'):.0%} | {unk['ret'].mean() if len(unk) else float('nan'):+.1%} | "
              f"{unk['ret'].median() if len(unk) else float('nan'):+.1%} | {unk['log'].sum() / tot if tot else float('nan'):.0%} |")
    for floor in (2, 5, 10):
        g = known[known["in_todays_dollars_bn"] < floor]
        md.append(f"\nBelow ${floor}bn in today's dollars at entry: {len(g)} trades ({len(g) / max(1, len(df)):.0%}), {g['log'].sum() / tot if tot else float('nan'):.0%} of the summed log return.")
    md.append("\n## By period\n")
    md.append("| Entry years | Trades | Median market value at entry (today's dollars) | Share under $5bn | Their share of the period's summed log return |\n|---|---:|---:|---:|---:|")
    known = known.assign(year=pd.to_datetime(known["entry"]).dt.year)
    for y0, y1 in ((2008, 2012), (2013, 2016), (2017, 2020), (2021, 2024), (2025, 2026)):
        g = known[(known["year"] >= y0) & (known["year"] <= y1)]
        small = g[g["in_todays_dollars_bn"] < 5]
        md.append(f"| {y0}–{y1} | {len(g)} | ${g['in_todays_dollars_bn'].median():.1f}bn | {len(small) / max(1, len(g)):.0%} | {small['log'].sum() / g['log'].sum() if len(g) and g['log'].sum() else float('nan'):.0%} |")
    md.append("\n## The 25 best trades, with their size at entry\n")
    md.append("| Ticker | Entry | Exit | Return | Market value at entry | In today's dollars |\n|---|---|---|---:|---:|---:|")
    for r in df.sort_values("ret", ascending=False).head(25).itertuples():
        md.append(f"| {r.ticker} | {r.entry} | {r.exit} | {r.ret:+.0%} | {'$%.1fbn' % r.mcap_at_entry_bn if np.isfinite(r.mcap_at_entry_bn) else '–'} | "
                  f"{'$%.1fbn' % r.in_todays_dollars_bn if np.isfinite(r.in_todays_dollars_bn) else '–'} |")
    if miss:
        md.append(f"\nNo market-value history for {len(miss)} names: {', '.join(miss[:60])}")
    md.append(f"\n_{fmp.calls} FMP calls._")
    (out / "entry_size.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
