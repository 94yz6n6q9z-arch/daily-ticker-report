"""Probe FMP's estimate / revision / guidance endpoints: what exists, how far back, which fields (Raul, 31 Dec 2026).
Run in Actions (the workspace cannot reach FMP):  python backtest/fmp_probe.py  — prints only; commits nothing."""
from __future__ import annotations

import json
import os
import sys
import urllib.parse
import urllib.request

BASE = "https://financialmodelingprep.com/stable"
KEY = os.environ.get("FMP_API_KEY", "")
SYMS = ["NVDA", "CRWD", "ULTA"]

ENDPOINTS = [
    ("/analyst-estimates", {"period": "annual", "limit": 10}),
    ("/analyst-estimates", {"period": "quarter", "limit": 12}),
    ("/earnings", {"limit": 8}),
    ("/earnings-surprises", {}),
    ("/grades", {"limit": 10}),
    ("/grades-historical", {"limit": 12}),
    ("/grades-consensus", {}),
    ("/price-target-news", {"limit": 10}),
    ("/price-target-summary", {}),
    ("/price-target-consensus", {}),
    ("/earning-call-transcript-latest", {}),
    ("/earning-call-transcript-dates", {}),
    ("/ratings-historical", {"limit": 5}),
    ("/key-metrics", {"period": "quarter", "limit": 2}),
]


def get(path: str, params: dict):
    qs = urllib.parse.urlencode({**params, "apikey": KEY})
    url = f"{BASE}{path}?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "robotrader-probe"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")[:200]
    except Exception as ex:  # noqa: BLE001
        return -1, repr(ex)


def main() -> None:
    if not KEY:
        print("no FMP_API_KEY"); sys.exit(1)
    for sym in SYMS:
        print(f"\n===== {sym}")
        for path, params in ENDPOINTS:
            st, body = get(path, {"symbol": sym, **params})
            if st != 200 or not isinstance(body, (list, dict)):
                print(f"  {path:38s} {params}  -> HTTP {st}: {str(body)[:160]}")
                continue
            rows = body if isinstance(body, list) else [body]
            if not rows:
                print(f"  {path:38s} {params}  -> 200, empty")
                continue
            keys = sorted(rows[0].keys()) if isinstance(rows[0], dict) else type(rows[0]).__name__
            dates = [r.get("date") or r.get("publishedDate") or r.get("fiscalYear") for r in rows if isinstance(r, dict)]
            dates = [d for d in dates if d]
            print(f"  {path:38s} {params}  -> {len(rows)} rows; dates {min(dates) if dates else '-'} … {max(dates) if dates else '-'}")
            print(f"      keys: {keys}")
            print(f"      first: {json.dumps(rows[0])[:400]}")
    # how deep does grades-historical / price-target-news go?
    for path, params in (("/grades-historical", {"symbol": "NVDA", "limit": 1000}), ("/price-target-news", {"symbol": "NVDA", "limit": 1000, "page": 0}),
                         ("/analyst-estimates", {"symbol": "NVDA", "period": "quarter", "limit": 200})):
        st, body = get(path, params)
        if st == 200 and isinstance(body, list) and body:
            dates = [r.get("date") or r.get("publishedDate") for r in body if isinstance(r, dict)]
            dates = [d for d in dates if d]
            print(f"\n  depth {path}: {len(body)} rows, {min(dates)} … {max(dates)}")


if __name__ == "__main__":
    main()
