"""What does the FMP key in use actually return? (Raul, 1 Jan 2027: a second, full-tier key for one month of testing.)

Run in Actions (the workspace cannot reach FMP), backtest workflow, mode = tool:
    python backtest/fmp_probe_full.py --out backtest/results_fmp_probe_full        with fmp_key = full
    python backtest/fmp_probe_full.py --out backtest/results_fmp_probe_default     with fmp_key = default   (the comparison)

It answers, with counts rather than impressions:
  1. International statements — for a sample of the universe's non-US names (up to --per-exchange per exchange suffix, on
     their local FMP symbol): does /income-statement return quarters, how many, from when, and does it carry filingDate /
     acceptedDate (what the point-in-time dating needs)?
  2. The lane's known gaps on the standing key — Advantest, MediaTek, Kioxia, SK Hynix, Samsung on their home listings.
  3. What else the tier opens that the open items need: delisted companies (survivorship), historical index constituents,
     historical market cap, analyst-estimate depth, bulk statement endpoints.

Writes probe.md, intl_coverage.csv and endpoints.csv into --out. Never prints or writes the key or a URL.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backtest"))

import run_backtest as rb                    # noqa: E402
from universe import load_universe           # noqa: E402

LANE_GAPS = ["6857.T", "2454.TW", "285A.T", "000660.KS", "005930.KS", "8035.T", "ASML.AS", "BESI.AS", "IFX.DE", "STMPA.PA"]
US_CONTROL = ["NVDA", "MU", "CRWD"]


def shape(body: Any) -> Dict[str, Any]:
    """rows, first/last date, and the fields that matter, of one endpoint answer"""
    if isinstance(body, dict) and "_error" in body:
        return {"ok": False, "rows": 0, "note": str(body["_error"])[:120]}
    rows = body if isinstance(body, list) else ([body] if isinstance(body, dict) else [])
    rows = [r for r in rows if isinstance(r, dict)]
    if not rows:
        return {"ok": False, "rows": 0, "note": "empty"}
    dates = sorted(str(r.get("date") or r.get("publishedDate") or r.get("fiscalYear") or r.get("ipoDate") or "") for r in rows)
    dates = [d for d in dates if d]
    keys = set(rows[0].keys())
    return {"ok": True, "rows": len(rows), "first": dates[0][:10] if dates else "", "last": dates[-1][:10] if dates else "",
            "filingDate": "filingDate" in keys, "acceptedDate": "acceptedDate" in keys,
            "currency": str(rows[0].get("reportedCurrency") or rows[0].get("currency") or ""), "keys": ", ".join(sorted(keys))[:400]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-exchange", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    key = os.environ.get("FMP_API_KEY", "").strip()
    klass = os.environ.get("GC_FMP_KEY_CLASS", "default")
    if not key:
        print("no FMP key in the environment"); sys.exit(1)
    fmp = rb.FMP(key)
    md: List[str] = [f"# FMP probe — key class: {klass}\n", f"_run {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}_\n"]

    # 1. international statements, by exchange suffix
    uni = load_universe()
    tick = [t for t in uni["Ticker"].tolist() if "." in t]
    by_sfx: Dict[str, List[str]] = {}
    for t in sorted(tick):
        by_sfx.setdefault(t.rsplit(".", 1)[-1], []).append(t)
    rows = []
    for sfx, names in sorted(by_sfx.items(), key=lambda kv: -len(kv[1])):
        step = max(1, len(names) // a.per_exchange)
        for t in names[::step][: a.per_exchange]:
            sym = rb.backtest_fmp_symbol(t)
            inc = shape(fmp.get("/income-statement", {"symbol": sym, "period": "quarter", "limit": 120}))
            rows.append({"exchange": sfx, "names_in_universe": len(names), "ticker": t, "fmp_symbol": sym, **{k: inc.get(k) for k in
                         ("ok", "rows", "first", "last", "filingDate", "acceptedDate", "currency", "note")}})
    cov = pd.DataFrame(rows)
    cov.to_csv(out / "intl_coverage.csv", index=False)
    md.append("## 1. International quarterly income statements (sample per exchange, local FMP symbol)\n")
    if len(cov):
        g = cov.groupby("exchange").agg(names_in_universe=("names_in_universe", "first"), sampled=("ticker", "count"), with_data=("ok", "sum"),
                                        median_quarters=("rows", "median"), earliest=("first", lambda x: min([v for v in x if isinstance(v, str) and v] or ["-"])),
                                        with_filing_date=("filingDate", lambda x: int(sum(bool(v) for v in x)))).sort_values("names_in_universe", ascending=False)
        md.append("| Exchange | Names in the universe | Sampled | With statements | Median quarters | Earliest quarter | With filingDate |\n|---|---:|---:|---:|---:|---|---:|")
        for sfx, r in g.iterrows():
            md.append(f"| .{sfx} | {int(r.names_in_universe)} | {int(r.sampled)} | {int(r.with_data)} | {r.median_quarters:.0f} | {r.earliest} | {int(r.with_filing_date)} |")
        md.append(f"\nAll exchanges: {int(cov['ok'].sum())} of {len(cov)} sampled names with statements "
                  f"({cov['ok'].mean():.0%}); non-US names in the universe: {len(tick)}.\n")
        bad = cov[~cov["ok"].astype(bool)]
        if len(bad):
            md.append("Refusals / empties (first 30): " + "; ".join(f"{r.fmp_symbol} ({r.note})" for r in bad.head(30).itertuples()) + "\n")

    # 2. the lane's gaps and a US control, four statement endpoints each
    md.append("## 2. Lane gaps on their home listings, and a US control\n")
    md.append("| Symbol | Income (quarters, first → last) | Balance | Cash flow | Earnings dates | filingDate | Currency |\n|---|---|---|---|---|---|---|")
    ep_rows = []
    for sym in LANE_GAPS + US_CONTROL:
        inc = shape(fmp.get("/income-statement", {"symbol": sym, "period": "quarter", "limit": 120}))
        bal = shape(fmp.get("/balance-sheet-statement", {"symbol": sym, "period": "quarter", "limit": 120}))
        cfs = shape(fmp.get("/cash-flow-statement", {"symbol": sym, "period": "quarter", "limit": 120}))
        ern = shape(fmp.get("/earnings", {"symbol": sym, "limit": 120}))
        def _c(x):
            return f"{x['rows']} ({x.get('first', '')} → {x.get('last', '')})" if x["ok"] else f"– ({x.get('note', '')})"
        md.append(f"| {sym} | {_c(inc)} | {_c(bal)} | {_c(cfs)} | {_c(ern)} | {'yes' if inc.get('filingDate') else 'no'} | {inc.get('currency', '')} |")
        ep_rows.append({"symbol": sym, "endpoint": "/income-statement", **inc})

    # 3. what else the tier opens
    md.append("\n## 3. Other endpoints the open items need\n")
    md.append("| Endpoint | Parameters | Result | Rows | First → last | Fields |\n|---|---|---|---:|---|---|")
    checks = [
        ("/delisted-companies", {"page": 0, "limit": 100}),
        ("/historical-sp500-constituent", {}),
        ("/historical-nasdaq-constituent", {}),
        ("/sp500-constituent", {}),
        ("/historical-market-capitalization", {"symbol": "NVDA", "from": "2009-01-01", "to": "2009-12-31"}),
        ("/historical-market-capitalization", {"symbol": "6857.T", "from": "2015-01-01", "to": "2015-12-31"}),
        ("/historical-price-eod/full", {"symbol": "6857.T", "from": "2010-01-01", "to": "2010-03-31"}),
        ("/historical-price-eod/full", {"symbol": "LEHMQ", "from": "2008-01-01", "to": "2008-12-31"}),
        ("/income-statement", {"symbol": "LEHMQ", "period": "quarter", "limit": 40}),
        ("/analyst-estimates", {"symbol": "NVDA", "period": "quarter", "limit": 200}),
        ("/analyst-estimates", {"symbol": "6857.T", "period": "annual", "limit": 20}),
        ("/grades-historical", {"symbol": "NVDA", "limit": 1000}),
        ("/price-target-news", {"symbol": "6857.T", "limit": 100, "page": 0}),
        ("/income-statement-bulk", {"year": 2015, "period": "Q1"}),
        ("/earnings-calendar", {"from": "2015-01-01", "to": "2015-01-31"}),
        ("/shares-float", {"symbol": "NVDA"}),
        ("/employee-count", {"symbol": "NVDA"}),
        ("/financial-statement-symbol-list", {}),
        ("/available-exchanges", {}),
        ("/profile", {"symbol": "000660.KS"}),
        ("/income-statement-as-reported", {"symbol": "MU", "period": "quarter", "limit": 4}),
    ]
    for path, params in checks:
        body = fmp.get(path, params)
        if isinstance(body, str):                                   # bulk endpoints answer in CSV
            n = body.count("\n")
            sh = {"ok": n > 1, "rows": n, "note": "csv", "first": "", "last": "", "keys": body.split("\n", 1)[0][:300]}
        else:
            sh = shape(body)
        ep_rows.append({"symbol": params.get("symbol", ""), "endpoint": path, **sh})
        md.append(f"| {path} | {', '.join(f'{k}={v}' for k, v in params.items())} | {'ok' if sh['ok'] else 'refused / empty: ' + str(sh.get('note', ''))} | "
                  f"{sh['rows']} | {sh.get('first', '')} → {sh.get('last', '')} | {str(sh.get('keys', ''))[:160]} |")
    # 4. revisions: which estimate / rating / price-target data exists, how deep, and is any of it point in time?
    #    (Raul, 1 Jan 2027 17:53 MTY). A backtest of estimate revisions needs the consensus AS IT STOOD on past dates. Two kinds
    #    of data can give that: (a) a dated event stream (each analyst action with its own date: a grade change, a new price
    #    target) and (b) snapshots of the consensus stored through time. Today's consensus for a past quarter is neither.
    md.append("\n## 4. Revisions — estimates, ratings, price targets\n")
    md.append("| Symbol | Endpoint | Parameters | Result | Rows | First → last | Fields |\n|---|---|---|---|---:|---|---|")
    rev_syms = ["NVDA", "CRWD", "MU", "6857.T", "ASML.AS", "000660.KS", "SAP.DE", "0700.HK", "NOVO-B.CO", "RELIANCE.NS"]
    rev_eps = [
        ("/analyst-estimates", {"period": "quarter", "limit": 200, "page": 0}),
        ("/analyst-estimates", {"period": "annual", "limit": 40, "page": 0}),
        ("/earnings", {"limit": 200}),
        ("/grades", {"limit": 1000}),
        ("/grades-historical", {"limit": 1000}),
        ("/grades-consensus", {}),
        ("/price-target-news", {"limit": 100, "page": 0}),
        ("/price-target-summary", {}),
        ("/price-target-consensus", {}),
        ("/ratings-historical", {"limit": 2000}),
        ("/ratings-snapshot", {}),
        ("/historical-analyst-estimates", {"period": "quarter", "limit": 200}),
        ("/analyst-estimates-historical", {"period": "quarter", "limit": 200}),
        ("/estimates-revisions", {"limit": 200}),
        ("/earnings-surprises", {}),
        ("/financial-scores", {}),
    ]
    rev_rows = []
    samples: List[str] = []
    for sym in rev_syms:
        for path, params in rev_eps:
            if sym not in ("NVDA", "6857.T", "ASML.AS") and path in ("/historical-analyst-estimates", "/analyst-estimates-historical", "/estimates-revisions",
                                                                     "/earnings-surprises", "/financial-scores", "/ratings-snapshot", "/grades-consensus"):
                continue                                           # the speculative and the snapshot endpoints: three symbols are enough
            body = fmp.get(path, {"symbol": sym, **params})
            sh = shape(body)
            rev_rows.append({"symbol": sym, "endpoint": path, "params": str(params), **sh})
            md.append(f"| {sym} | {path} | {', '.join(f'{k}={v}' for k, v in params.items())} | {'ok' if sh['ok'] else 'refused / empty: ' + str(sh.get('note', ''))} | "
                      f"{sh['rows']} | {sh.get('first', '')} → {sh.get('last', '')} | {str(sh.get('keys', ''))[:220]} |")
            if sh["ok"] and sym in ("NVDA", "6857.T") and isinstance(body, list) and body:
                import json as _json
                samples.append(f"- `{sym} {path}` newest: `{_json.dumps(body[0])[:420]}`")
                samples.append(f"- `{sym} {path}` oldest: `{_json.dumps(body[-1])[:420]}`")
    # depth of the dated event streams: page through price-target-news and grades for one US and one non-US name
    md.append("\n**Depth of the dated event streams** (each row is an analyst action with its own date — usable point in time):\n")
    for sym in ("NVDA", "MU", "6857.T", "ASML.AS"):
        n_pt, first_pt, last_pt = 0, "", ""
        for page in range(0, 40):
            body = fmp.get("/price-target-news", {"symbol": sym, "limit": 100, "page": page})
            rows_ = [r for r in body if isinstance(r, dict)] if isinstance(body, list) else []
            if not rows_:
                break
            ds = sorted(str(r.get("publishedDate") or r.get("date") or "")[:10] for r in rows_)
            n_pt += len(rows_); first_pt = min([first_pt, ds[0]]) if first_pt else ds[0]; last_pt = max(last_pt, ds[-1])
            if len(rows_) < 100:
                break
        g = fmp.get("/grades", {"symbol": sym, "limit": 5000})
        g_rows = [r for r in g if isinstance(r, dict)] if isinstance(g, list) else []
        gd = sorted(str(r.get("date") or "")[:10] for r in g_rows)
        md.append(f"- {sym}: price-target changes {n_pt} ({first_pt} → {last_pt}); grade actions {len(g_rows)} ({gd[0] if gd else '-'} → {gd[-1] if gd else '-'})")
    # is the consensus for a past quarter frozen at the report, or does the feed only hold one row per period (today's view)?
    md.append("\n**Is there more than one consensus reading per fiscal period?** (several rows for the same period with different dates = snapshots; one row = today's view only)\n")
    for sym in ("NVDA", "6857.T"):
        body = fmp.get("/analyst-estimates", {"symbol": sym, "period": "quarter", "limit": 200, "page": 0})
        rows_ = [r for r in body if isinstance(r, dict)] if isinstance(body, list) else []
        per = pd.Series([str(r.get("date"))[:10] for r in rows_])
        md.append(f"- {sym} /analyst-estimates quarter: {len(rows_)} rows, {per.nunique()} distinct periods, "
                  f"{'ONE row per period — no history of the consensus' if len(rows_) == per.nunique() else 'several rows per period'}; "
                  f"periods {per.min() if len(per) else '-'} → {per.max() if len(per) else '-'}")
    if samples:
        md.append("\n**Sample rows**\n")
        md += samples
    pd.DataFrame(rev_rows).to_csv(out / "revisions_endpoints.csv", index=False)
    pd.DataFrame(ep_rows).to_csv(out / "endpoints.csv", index=False)
    md.append(f"\n_{fmp.calls} calls, {fmp.errors} transport errors._")
    (out / "probe.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
