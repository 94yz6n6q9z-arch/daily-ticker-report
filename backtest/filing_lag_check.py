#!/usr/bin/env python3
"""How good are FMP's filing dates?  (1 Jan 2027)

The backtest makes a quarter visible on its filing date.  Where FMP's `filingDate` is missing or sits on (or within days of)
the period end, the old code showed the quarter on the day the quarter ended — weeks before anybody could have known it.
This tool measures how many quarters that was, by year and by filer type, and what the real lags look like, so the fallback
(period end + 60 days) can be judged.

    python backtest/filing_lag_check.py [--out backtest/results_filing_lag] [--suffix _L120]

Reads backtest/cache/fmp/*.json (what the backtest reads); writes filing_lag.md + filing_lag_by_year.csv +
filing_lag_symbols.csv.  Touches nothing else.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import universe as U  # noqa: E402

FMP_DIR = ROOT / "backtest" / "cache" / "fmp"


def _d(x):
    try:
        return dt.date.fromisoformat(str(x)[:10])
    except Exception:  # noqa: BLE001
        return None


def bucket(lag):
    if lag is None:
        return "missing"
    if lag < 0:
        return "before the period end"
    if lag < 10:
        return "0-9 days"
    if lag < 30:
        return "10-29"
    if lag < 60:
        return "30-59"
    if lag < 90:
        return "60-89"
    return "90+"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="backtest/results_filing_lag")
    ap.add_argument("--suffix", default="_L120", help="cache file suffix (the 2007 runs use --fmp-limit 120 → _L120)")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    adr_syms = set(getattr(U, "ADR_MAP", {}).values())            # the map this run uses (GC_ADR_AUTO; the canon is dmmem)
    all_adr = set(adr_syms) | set(getattr(U, "ADR_MAP_SUPPLEMENT", {}).values())
    try:                                                           # every discovered US listing of a non-US name, accepted or not
        import csv as _csv
        with open(ROOT / "config" / "adr_map_auto.csv", newline="", encoding="utf-8") as fh:
            all_adr |= {r["adr_symbol"] for r in _csv.DictReader(fh) if r.get("adr_symbol")}
    except Exception:  # noqa: BLE001
        pass
    files = sorted(FMP_DIR.glob(f"*{a.suffix}.json")) if a.suffix else sorted(p for p in FMP_DIR.glob("*.json") if "_L" not in p.stem)
    rows = []
    for p in files:
        try:
            rec = json.loads(p.read_text())
        except Exception:  # noqa: BLE001
            continue
        sym = rec.get("symbol") or p.stem.replace(a.suffix, "")
        kind = "foreign filer, in this run's ADR map" if sym in adr_syms else ("foreign filer, outside the map" if sym in all_adr else "US filer")
        # the earnings-release dates, to compare with the statement dates
        rel = sorted(x for x in (_d(r.get("date")) for r in (rec.get("earnings") or []) if isinstance(r, dict) and (r.get("epsActual") is not None or r.get("actualEarningResult") is not None)) if x)
        for r in rec.get("income") or []:
            if not isinstance(r, dict):
                continue
            pe = _d(r.get("date"))
            if pe is None or r.get("revenue") in (None, 0):
                continue
            fd = _d(r.get("filingDate") or r.get("fillingDate") or r.get("acceptedDate"))
            lag = (fd - pe).days if fd else None
            rl = [x for x in rel if 10 <= (x - pe).days <= 120]
            acc = _d(r.get("acceptedDate"))
            rows.append({"symbol": sym, "kind": kind, "period_end": pe, "year": pe.year, "lag": lag, "bucket": bucket(lag),
                         "release_lag": (min(rl) - pe).days if rl else None,
                         "accepted_lag": (acc - pe).days if acc else None, "keys": ",".join(sorted(k for k in r.keys() if "ate" in k))})
    df = pd.DataFrame(rows)
    if df.empty:
        print("no cache files found under", FMP_DIR, "with suffix", a.suffix)
        return
    df["bad"] = df["bucket"].isin(["missing", "before the period end", "0-9 days"])
    df["era"] = pd.cut(df["year"], [0, 2004, 2007, 2010, 2014, 2019, 2100], labels=["–2004", "2005–07", "2008–10", "2011–14", "2015–19", "2020–"])
    L = ["# FMP filing dates — how many quarters were visible too early", "",
         f"_{len(files)} cache files ({a.suffix or 'default'}), {len(df):,} quarters with revenue; bad = filing date missing, before the period end, or within 10 days of it_", ""]
    # by era and filer type
    t = df.groupby(["kind", "era"], observed=True).agg(quarters=("bad", "size"), bad=("bad", "sum"), share_bad=("bad", "mean"),
                                                       median_real_lag=("lag", lambda s: float(np.nanmedian([x for x in s if x is not None and x >= 10])) if any(x is not None and x >= 10 for x in s) else np.nan),
                                                       p90_real_lag=("lag", lambda s: float(np.nanpercentile([x for x in s if x is not None and x >= 10], 90)) if any(x is not None and x >= 10 for x in s) else np.nan),
                                                       median_release_lag=("release_lag", "median")).reset_index()
    L += ["## By era and filer type", "", "| filer | era | quarters | bad | share bad | median real filing lag | 90th pct | median earnings-release lag |", "|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        L.append(f"| {r['kind']} | {r['era']} | {int(r['quarters']):,} | {int(r['bad']):,} | {r['share_bad'] * 100:.0f}% | {r['median_real_lag']:.0f} d | {r['p90_real_lag']:.0f} d | {r['median_release_lag']:.0f} d |")
    by = df.groupby(["kind", "year"]).agg(quarters=("bad", "size"), bad=("bad", "sum"), share_bad=("bad", "mean")).reset_index()
    by.to_csv(out / "filing_lag_by_year.csv", index=False)
    # the bucket split
    L += ["", "## Where the bad ones sit", ""]
    bc = df.groupby(["kind", "bucket"]).size().unstack(fill_value=0)
    L += ["| filer | " + " | ".join(bc.columns) + " |", "|---|" + "---|" * len(bc.columns)]
    for k, r in bc.iterrows():
        L.append(f"| {k} | " + " | ".join(f"{int(v):,}" for v in r.values) + " |")
    # for bad quarters: how late is "period end + 60" against the earnings release (when one is on file)?
    b = df[df["bad"] & df["release_lag"].notna()]
    if len(b):
        L += ["", f"Bad quarters with an earnings-release date on file: {len(b):,}; the release came a median {b['release_lag'].median():.0f} days after the period end "
                  f"(90th percentile {b['release_lag'].quantile(0.9):.0f}). The fallback (period end + 60 days) is later than the release in {float((b['release_lag'] <= 60).mean()) * 100:.0f}% of them."]
    # what else could date a bad quarter: FMP's acceptedDate, or the earnings-release date
    L += ["", "## Bad quarters: what else dates them", "", "| filer | era | bad quarters | acceptedDate 10+ days after the period end | earnings release on file | median release lag | 90th pct | neither |", "|---|---|---|---|---|---|---|---|"]
    bd = df[df["bad"]].copy()
    bd["acc_ok"] = bd["accepted_lag"].map(lambda x: x is not None and not pd.isna(x) and x >= 10)
    bd["rel_ok"] = bd["release_lag"].notna()
    for (k, e), g in bd.groupby(["kind", "era"], observed=True):
        L.append(f"| {k} | {e} | {len(g):,} | {g['acc_ok'].mean() * 100:.0f}% | {g['rel_ok'].mean() * 100:.0f}% | {g['release_lag'].median():.0f} d | {g['release_lag'].quantile(0.9):.0f} d | {float((~g['acc_ok'] & ~g['rel_ok']).mean()) * 100:.0f}% |")
    L += ["", "Date fields present on the statement rows: " + "; ".join(f"{k or '(none)'}: {v:,}" for k, v in Counter(df["keys"]).most_common(6))]
    # good quarters: does the release come before the filing (it should)?
    gd = df[~df["bad"] & df["release_lag"].notna()]
    if len(gd):
        L += ["", f"Good quarters with a release on file: {len(gd):,}; the release came before or on the filing day in {float((gd['release_lag'] <= gd['lag']).mean()) * 100:.0f}% "
                  f"(median release {gd['release_lag'].median():.0f} d, median filing {gd['lag'].median():.0f} d after the period end)."]
    # symbols: share of bad quarters
    s = df.groupby(["symbol", "kind"]).agg(quarters=("bad", "size"), bad=("bad", "sum"), share_bad=("bad", "mean"), first=("period_end", "min"), last=("period_end", "max")).reset_index()
    s.sort_values(["share_bad", "quarters"], ascending=[False, False]).to_csv(out / "filing_lag_symbols.csv", index=False)
    L += ["", "## Symbols", "",
          f"- every quarter bad: {int((s['share_bad'] >= 0.999).sum())} symbols ({', '.join(s[s['share_bad'] >= 0.999].sort_values('quarters', ascending=False)['symbol'].head(40))})",
          f"- more than half bad: {int((s['share_bad'] > 0.5).sum())} symbols",
          f"- none bad: {int((s['share_bad'] == 0).sum())} of {len(s)} symbols"]
    for k in sorted(s["kind"].unique()):
        sk = s[s["kind"] == k]
        L.append(f"- {k}: {len(sk)} symbols — every quarter bad {int((sk['share_bad'] >= 0.999).sum())}, more than half bad {int((sk['share_bad'] > 0.5).sum())}, none bad {int((sk['share_bad'] == 0).sum())}")
    us = s[(s["kind"] == "US filer") & (s["bad"] > 0)].sort_values("bad", ascending=False).head(40)
    L += ["", "US filers with the most bad quarters: " + ", ".join(f"{r['symbol']} ({int(r['bad'])}/{int(r['quarters'])})" for _, r in us.iterrows())]
    # by year, US filers
    yy = by[by["kind"] == "US filer"]
    L += ["", "## US filers by year (share of quarters bad)", "", ", ".join(f"{int(r['year'])}: {r['share_bad'] * 100:.0f}%" for _, r in yy.iterrows() if r["year"] >= 2003)]
    for k in sorted(x for x in by["kind"].unique() if x != "US filer"):
        yy = by[by["kind"] == k]
        L += ["", f"## {k} by year", "", ", ".join(f"{int(r['year'])}: {r['share_bad'] * 100:.0f}%" for _, r in yy.iterrows() if r["year"] >= 2003)]
    # US filers: is the bad share a few symbols or spread out?
    su = s[s["kind"] == "US filer"]
    if len(su):
        q = su["share_bad"].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(2).tolist()
        L += ["", f"US filers, share of bad quarters per symbol — 10th/25th/50th/75th/90th percentile: {q}"]
        # fiscal-quarter pattern: are the bad ones the Q4 rows (10-K)?
        du = df[df["kind"] == "US filer"].copy()
        du["m"] = du["period_end"].map(lambda d: d.month)
        L += ["US filers, share bad by month of the period end: " + ", ".join(f"{int(m)}: {v * 100:.0f}%" for m, v in du.groupby("m")["bad"].mean().items())]
        ex = du[du["bad"]].sort_values("period_end").groupby("symbol").tail(2).head(0)
        big = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "MU", "AMD", "AVGO", "CRM", "NFLX", "TSLA"]
        for sy in big:
            d1 = du[du["symbol"] == sy].sort_values("period_end")
            if len(d1):
                L.append(f"- {sy}: {int(d1['bad'].sum())}/{len(d1)} bad; last 6 lags {d1['lag'].tail(6).tolist()}; 2009 lags {d1[d1['year'] == 2009]['lag'].tolist()}")
    (out / "filing_lag.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
