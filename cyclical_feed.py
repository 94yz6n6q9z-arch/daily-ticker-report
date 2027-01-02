"""Quarterly statements for the cyclicals lane (Raul, 1 Jan 2027: "build it into the engine").

The lane's up-cycle gate reads revenue growth this quarter against last quarter's — six quarters — and a ten-year
operating-margin record. The nightly Yahoo layer holds five quarters, so the gate takes its numbers from the same place
the backtest did: FMP's quarterly income statements, one call per cyclical name (about 40 names).

  python cyclical_feed.py                 # fetch -> data/cyclical_quarters.json (keeps the last good record on a failed call)
  python cyclical_feed.py --show MU       # print the gate's reading for one name from the file on disk

Names: every cyclical name in docs/gc_state.json (gc_score.is_cyclical) that the rule can trade (gc_book.in_universe:
US listings and ADR-mapped names); the FMP symbol is the US ticker or the mapped ADR symbol (SK Hynix -> SKHYV).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent
STATE = ROOT / "docs" / "gc_state.json"
OUT = ROOT / "data" / "cyclical_quarters.json"
FMP_BASE = "https://financialmodelingprep.com/stable"
LIMIT = 48                       # 12 years of quarters: the 10-year margin record plus the year-on-year base
KEEP = ("date", "filingDate", "fillingDate", "acceptedDate", "period", "fiscalYear", "reportedCurrency", "revenue", "operatingIncome", "grossProfit", "netIncome")
KEEP_E = ("date", "epsActual", "epsEstimated", "revenueActual", "revenueEstimated")   # the earnings calendar: when each quarter was released
_LAST = [0.0]


def _fmp(path: str, params: Dict[str, Any], key: str, min_gap: float = 0.5) -> Any:
    """One FMP call, at most ~120 a minute, backing off on 429; never raises."""
    qs = urllib.parse.urlencode({**params, "apikey": key})
    req = urllib.request.Request(f"{FMP_BASE}{path}?{qs}", headers={"User-Agent": "robotrader-cyclical-feed"})
    last = "failed"
    for attempt in range(4):
        try:
            wait = min_gap - (time.time() - _LAST[0])
            if wait > 0:
                time.sleep(wait)
            _LAST[0] = time.time()
            with urllib.request.urlopen(req, timeout=25) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429:
                last = "http 429"; time.sleep(15 * (attempt + 1)); continue
            return {"_error": f"http {e.code}"}
        except Exception as ex:  # noqa: BLE001
            last = repr(ex)[:120].replace(key, "***") if key else repr(ex)[:120]; time.sleep(2)
    return {"_error": last}


def lane_names() -> Dict[str, str]:
    """{ticker: FMP symbol} for the cyclical names the rule can trade."""
    import gc_score as gs                              # noqa: PLC0415
    import gc_book as gb                               # noqa: PLC0415
    from gc_engine import _yahoo_to_fmp                # noqa: PLC0415
    try:
        from universe import ADR_MAP                   # noqa: PLC0415
    except Exception:  # noqa: BLE001
        ADR_MAP = {}
    ec = json.loads(STATE.read_text(encoding="utf-8")).get("earnings_cache", {})
    out: Dict[str, str] = {}
    for t, e in ec.items():
        if not isinstance(e, dict):
            continue
        if gs.is_cyclical((e.get("info") or {}).get("industry"), t) and gb.in_universe(t):
            out[t] = ADR_MAP.get(t) or _yahoo_to_fmp(t)
    return dict(sorted(out.items()))


def load(path: Path = OUT) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {"names": {}}


def fetch(key: str, path: Path = OUT, only: Optional[List[str]] = None) -> Dict[str, Any]:
    prev = load(path)
    names = lane_names()
    if only:
        names = {t: s for t, s in names.items() if t in only}
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    out: Dict[str, Any] = {"fetched_at": now, "source": "FMP /stable/income-statement (period=quarter) + /stable/earnings", "limit": LIMIT, "names": dict(prev.get("names") or {})}
    ok = kept = failed = 0
    for t, sym in names.items():
        rows = _fmp("/income-statement", {"symbol": sym, "period": "quarter", "limit": LIMIT}, key)
        good = isinstance(rows, list) and len(rows) > 0 and isinstance(rows[0], dict)
        if good:
            slim = [{k: r.get(k) for k in KEEP if r.get(k) is not None} for r in rows if isinstance(r, dict) and r.get("date")]
            rec = {"symbol": sym, "fetched_at": now, "income": slim}
            # release dates: FMP stamps many foreign filers' statements with the period end, so the release day dates them
            er = _fmp("/earnings", {"symbol": sym, "limit": LIMIT}, key)
            if isinstance(er, list) and er and isinstance(er[0], dict):
                rec["earnings"] = [{k: r.get(k) for k in KEEP_E if r.get(k) is not None} for r in er if isinstance(r, dict) and r.get("date")]
            elif (out["names"].get(t) or {}).get("earnings"):
                rec["earnings"] = out["names"][t]["earnings"]            # keep the last good calendar
            out["names"][t] = rec
            ok += 1
        elif t in out["names"]:
            kept += 1
            print(f"[feed] {t} ({sym}): call failed ({rows.get('_error') if isinstance(rows, dict) else 'empty'}) — keeping the record of {out['names'][t].get('fetched_at')}")
        else:
            failed += 1
            print(f"[feed] {t} ({sym}): no statements ({rows.get('_error') if isinstance(rows, dict) else 'empty'})")
    # names that left the lane universe stay in the file (a held position still needs nothing from here, but history is harmless)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"[feed] {len(names)} lane names: {ok} fetched, {kept} kept from before, {failed} without statements -> {path}")
    return out


def show(tickers: List[str], path: Path = OUT) -> None:
    import gc_lane as gl                               # noqa: PLC0415
    import gc_book as gb                               # noqa: PLC0415
    feed, meta = gl.load_feed(path)
    asof = gl.gate_asof(dt.date.today(), gb.is_month_end, gb.trading_days)
    try:
        ec = json.loads(STATE.read_text(encoding="utf-8")).get("earnings_cache", {})
    except Exception:  # noqa: BLE001
        ec = {}
    print(f"[feed] file of {meta.get('fetched_at')} ({meta.get('age_days')} days old), {len(feed)} names; gate as of {asof}")
    for t in (tickers or sorted(feed)):
        q, n_add = gl.extend_with_cache(feed.get(t) or [], ec.get(t))      # as the lane reads it: Yahoo's newer quarters appended
        g = gl.gate(q, asof)
        src = Counter(x.get("avail_src", "?") for x in q[-8:])
        print(f"  {t:10s} {'OPEN  ' if g['open'] else 'closed'} {g['why']}" + (f"  [+{n_add} quarter(s) from the nightly Yahoo layer]" if n_add else "")
              + f"  [last 8 quarters dated by: {', '.join(f'{k} {v}' for k, v in src.items())}]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", nargs="*", default=None, help="print the gate's reading from the file on disk (all names when none given)")
    ap.add_argument("--only", nargs="*", default=None, help="fetch only these tickers")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    if a.show is not None:
        show(a.show, Path(a.out)); return
    key = os.environ.get("FMP_API_KEY", "").strip()
    if not key:
        print("[feed] no FMP_API_KEY — nothing fetched; the lane keeps the file on disk (entries stop once it is more than 10 days old)")
        sys.exit(0)
    fetch(key, Path(a.out), a.only)


if __name__ == "__main__":
    main()
