"""How much statement history FMP serves for given symbols (run in Actions):  python tools/fmp_symbol_probe.py HXSCL SSNLF KXIAY"""
from __future__ import annotations
import json, os, sys, urllib.parse, urllib.request

BASE = "https://financialmodelingprep.com/stable"
KEY = os.environ.get("FMP_API_KEY", "")


def get(path, params):
    qs = urllib.parse.urlencode({**params, "apikey": KEY})
    req = urllib.request.Request(f"{BASE}{path}?{qs}", headers={"User-Agent": "robotrader-probe"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")[:200]
    except Exception as ex:  # noqa: BLE001
        return -1, repr(ex)


for sym in sys.argv[1:]:
    st, prof = get("/profile", {"symbol": sym})
    p = prof[0] if isinstance(prof, list) and prof else {}
    st2, inc = get("/income-statement", {"symbol": sym, "period": "quarter", "limit": 120})
    rows = inc if isinstance(inc, list) else []
    dates = sorted(r.get("date") for r in rows if isinstance(r, dict) and r.get("date"))
    st3, inca = get("/income-statement", {"symbol": sym, "period": "annual", "limit": 30})
    rowsa = inca if isinstance(inca, list) else []
    datesa = sorted(r.get("date") for r in rowsa if isinstance(r, dict) and r.get("date"))
    print(f"{sym:8s} profile: {p.get('companyName')!r} exch={p.get('exchange')} active={p.get('isActivelyTrading')} adr={p.get('isAdr')} ccy={p.get('currency')} | "
          f"quarters: {len(dates)} ({dates[0] if dates else '-'} → {dates[-1] if dates else '-'}) filing dates: {sum(1 for r in rows if isinstance(r, dict) and r.get('filingDate'))} | "
          f"annual: {len(datesa)} ({datesa[0] if datesa else '-'} → {datesa[-1] if datesa else '-'}) | reportedCurrency: {rows[0].get('reportedCurrency') if rows and isinstance(rows[0], dict) else '-'}")
    if st2 != 200:
        print(f"   income HTTP {st2}: {str(inc)[:160]}")
