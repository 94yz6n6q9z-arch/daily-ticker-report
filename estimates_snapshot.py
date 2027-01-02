"""Point-in-time consensus snapshots (Raul, 31 Dec 2026): record every night what the market expects for each scored
name, so that revisions — the change in forward revenue and EPS consensus over 30 / 60 / 90 days, in size and in
direction, and whether it happened two quarters in a row — become a measured, history-backed input instead of a
same-day guess.

  python estimates_snapshot.py --record        # fetch FMP + Yahoo for the scored names -> data/estimates/YYYY-MM-DD.json.gz
  python estimates_snapshot.py --summarize     # build docs/revisions_latest.json from the snapshots on disk

Sources (what each actually gives, probed 1 Jan 2027):
  FMP /earnings?symbol=X&limit=8           forward quarters: epsEstimated, revenueEstimated (+ lastUpdated); past rows have actuals
  FMP /analyst-estimates?period=annual     consensus revenue / EPS per fiscal year, with analyst counts (current FY, next FY)
  Yahoo earningsTrend (yfinance)           eps_trend: consensus EPS now and 7/30/60/90 days ago for 0q,+1q,0y,+1y;
                                           eps_revisions: up/down revision counts last 7/30 days; revenue_estimate: avg/growth
Nothing here is backtestable before the first snapshot; the file grows one day at a time. The first 30-day revision is
available after 30 snapshots, the "two quarters in a row" flag after ~180.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent
SNAP_DIR = ROOT / "data" / "estimates"
SCORES = ROOT / "docs" / "gc_scores_latest.json"
OUT = ROOT / "docs" / "revisions_latest.json"
FMP_BASE = "https://financialmodelingprep.com/stable"


# ----------------------------------------------------------------------------- fetch
_LAST_CALL = [0.0]


def _fmp(path: str, params: Dict[str, Any], key: str, min_gap: float = 0.5) -> Any:
    """One FMP call, at most ~120 a minute, backing off on 429; never raises."""
    qs = urllib.parse.urlencode({**params, "apikey": key})
    req = urllib.request.Request(f"{FMP_BASE}{path}?{qs}", headers={"User-Agent": "robotrader-estimates"})
    last = "failed"
    for attempt in range(4):
        try:
            wait = min_gap - (time.time() - _LAST_CALL[0])
            if wait > 0:
                time.sleep(wait)
            _LAST_CALL[0] = time.time()
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429:
                last = "http 429"; time.sleep(15 * (attempt + 1)); continue
            return {"_error": f"http {e.code}"}
        except Exception as ex:  # noqa: BLE001
            last = repr(ex)[:120]; time.sleep(2)
    return {"_error": last}


def _num(v) -> Optional[float]:
    try:
        f = float(v)
        return f if f == f else None
    except (TypeError, ValueError):
        return None


def fmp_snapshot(sym: str, key: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    e = _fmp("/earnings", {"symbol": sym, "limit": 8}, key)
    if isinstance(e, list):
        fwd = [r for r in e if isinstance(r, dict) and r.get("epsActual") is None and r.get("date")]
        out["fmp_quarters"] = sorted(({"period": r["date"], "eps": _num(r.get("epsEstimated")), "revenue": _num(r.get("revenueEstimated")),
                                       "updated": r.get("lastUpdated")} for r in fwd), key=lambda x: x["period"])[:4]
    a = _fmp("/analyst-estimates", {"symbol": sym, "period": "annual", "limit": 4}, key)
    if isinstance(a, list):
        today = dt.date.today().isoformat()
        fy = [r for r in a if isinstance(r, dict) and r.get("date") and r["date"] >= today[:4] + "-01-01"]
        out["fmp_years"] = sorted(({"period": r["date"], "revenue": _num(r.get("revenueAvg")), "eps": _num(r.get("epsAvg")),
                                    "n_rev": _num(r.get("numAnalystsRevenue")), "n_eps": _num(r.get("numAnalystsEps"))} for r in fy),
                                  key=lambda x: x["period"])[:3]
    return out


def yahoo_snapshot(sym: str) -> Dict[str, Any]:
    """eps_trend / eps_revisions / revenue_estimate from yfinance; each is a DataFrame indexed by period (0q, +1q, 0y, +1y)."""
    out: Dict[str, Any] = {}
    try:
        import yfinance as yf  # noqa: PLC0415
        tk = yf.Ticker(sym)
        for attr in ("eps_trend", "eps_revisions", "revenue_estimate", "earnings_estimate"):
            try:
                df = getattr(tk, attr, None)
            except Exception:  # noqa: BLE001
                df = None
            if df is None or getattr(df, "empty", True):
                continue
            rec = {}
            for period, row in df.iterrows():
                rec[str(period)] = {str(k): _num(v) for k, v in row.items()}
            out[f"y_{attr}"] = rec
    except Exception as ex:  # noqa: BLE001
        out["y_error"] = repr(ex)[:120]
    return out


def _rule_universe(symbols: List[str]) -> List[str]:
    """Keep the names the rule can buy: US listings and the mapped non-US names (gc_book.in_universe)."""
    try:
        import gc_book  # noqa: PLC0415
        return [s for s in symbols if gc_book.in_universe(s)]
    except Exception as ex:  # noqa: BLE001 — never lose a night over the filter
        print(f"[estimates] rule-universe filter unavailable ({repr(ex)[:80]}); recording every scored name")
        return symbols


def _fmp_symbol(sym: str) -> str:
    """FMP serves a mapped non-US name under its US listing on the standing key (ASML.AS -> ASML)."""
    if "." not in sym:
        return sym
    try:
        import universe  # noqa: PLC0415
        return universe.ADR_MAP.get(sym, sym)
    except Exception:  # noqa: BLE001
        return sym


def record(limit: int = 0, symbols: Optional[List[str]] = None, rule_universe: bool = False) -> Path:
    key = os.environ.get("FMP_API_KEY", "").strip()
    if symbols is None:
        d = json.loads(SCORES.read_text()) if SCORES.exists() else {"rows": {}}
        symbols = sorted(d.get("rows", {}).keys())
        if rule_universe:
            symbols = _rule_universe(symbols)
    if limit:
        symbols = symbols[:limit]
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    today = dt.date.today().isoformat()
    rows: Dict[str, Dict[str, Any]] = {}
    t0 = time.time()
    n_err = 0
    # Yahoo in a few threads while FMP is paced in this one: the night's run stays short (it runs on a private repository's minutes)
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415
    workers = max(1, int(os.environ.get("GC_EST_YAHOO_WORKERS", "4") or 4))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        yfut = {sym: pool.submit(yahoo_snapshot, sym) for sym in symbols}
        for i, sym in enumerate(symbols):
            rec: Dict[str, Any] = {"asof": today}
            try:
                if key:
                    fs = _fmp_symbol(sym)
                    rec.update(fmp_snapshot(fs, key))
                    if fs != sym:
                        rec["fmp_symbol"] = fs
            except Exception as ex:  # noqa: BLE001 — one name never stops the night's snapshot
                rec["error"] = repr(ex)[:160]; n_err += 1
            rows[sym] = rec
            if (i + 1) % 50 == 0:
                print(f"[estimates] FMP {i + 1}/{len(symbols)} in {time.time() - t0:.0f}s", flush=True)
        for sym, fut in yfut.items():
            try:
                rows[sym].update(fut.result(timeout=120))
            except Exception as ex:  # noqa: BLE001
                rows[sym]["y_error"] = repr(ex)[:120]
    path = SNAP_DIR / f"{today}.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump({"asof": today, "n": len(rows), "rows": rows}, f)
    n_fmp = sum(1 for r in rows.values() if r.get("fmp_quarters") or r.get("fmp_years"))
    n_y = sum(1 for r in rows.values() if r.get("y_eps_trend"))
    print(f"[estimates] wrote {path.name} ({len(rows)} names; FMP consensus for {n_fmp}, Yahoo trend for {n_y}, errors {n_err}; {time.time() - t0:.0f}s)")
    return path


# ----------------------------------------------------------------------------- summarize
def _load(path: Path) -> Dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def _fwd(rec: Dict[str, Any], kind: str) -> Dict[str, Dict[str, Optional[float]]]:
    """period -> {eps, revenue} for the forward quarters ('q') or fiscal years ('y')."""
    out = {}
    for r in rec.get("fmp_quarters" if kind == "q" else "fmp_years", []) or []:
        out[r["period"]] = {"eps": r.get("eps"), "revenue": r.get("revenue")}
    return out


def _pct(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None or b == 0:
        return None
    if (a < 0) != (b < 0):                      # sign flips: direction is meaningful, size is not
        return None
    return a / abs(b) - 1.0


def summarize(windows=(30, 60, 90)) -> Dict[str, Any]:
    files = sorted(SNAP_DIR.glob("*.json.gz"))
    if not files:
        return {"asof": None, "days": 0, "rows": {}}
    latest = _load(files[-1])
    by_day = {f.stem.replace(".json", ""): f for f in files}
    days = sorted(by_day)
    out_rows: Dict[str, Any] = {}
    cache: Dict[str, Dict[str, Any]] = {}

    def snap_on_or_before(day: str) -> Optional[Dict[str, Any]]:
        cands = [d for d in days if d <= day]
        if not cands:
            return None
        d = cands[-1]
        if d not in cache:
            cache[d] = _load(by_day[d])
        return cache[d]

    asof = latest["asof"]
    asof_d = dt.date.fromisoformat(asof)
    for sym, rec in latest["rows"].items():
        r: Dict[str, Any] = {}
        for w in windows:
            past = snap_on_or_before((asof_d - dt.timedelta(days=w)).isoformat())
            if not past or sym not in past["rows"] or (asof_d - dt.date.fromisoformat(past["asof"])).days < w - 5:
                continue
            prev = past["rows"][sym]
            for kind in ("q", "y"):
                now_f, prev_f = _fwd(rec, kind), _fwd(prev, kind)
                common = [p for p in now_f if p in prev_f]
                if not common:
                    continue
                p = common[0]                                         # the nearest forward period present in both
                r[f"{kind}_eps_rev_{w}d"] = _pct(now_f[p]["eps"], prev_f[p]["eps"])
                r[f"{kind}_rev_rev_{w}d"] = _pct(now_f[p]["revenue"], prev_f[p]["revenue"])
                r[f"{kind}_period"] = p
        # Yahoo's own 90-day trend and revision counts (snapshot values, always available)
        yt = rec.get("y_eps_trend", {})
        for per, lab in (("0q", "q0"), ("+1q", "q1"), ("0y", "y0"), ("+1y", "y1")):
            row = yt.get(per) or {}
            cur, ago = row.get("current"), row.get("90daysAgo")
            r[f"yahoo_eps_rev_90d_{lab}"] = _pct(cur, ago)
        yr = rec.get("y_eps_revisions", {})
        ups = sum((yr.get(p) or {}).get("upLast30days") or 0 for p in ("0q", "+1q", "0y", "+1y"))
        downs = sum((yr.get(p) or {}).get("downLast30days") or 0 for p in ("0q", "+1q", "0y", "+1y"))
        r["yahoo_up_30d"], r["yahoo_down_30d"] = ups, downs
        r["yahoo_breadth_30d"] = (ups - downs) / (ups + downs) if (ups + downs) else None
        # Raul's "strong" flag: forward-year revenue AND EPS consensus both up >= 5% over 90 days, and the same in the previous 90 days
        e90, v90 = r.get("y_eps_rev_90d"), r.get("y_rev_rev_90d")
        strong_now = e90 is not None and v90 is not None and e90 >= 0.05 and v90 >= 0.05
        past180 = snap_on_or_before((asof_d - dt.timedelta(days=180)).isoformat())
        past90 = snap_on_or_before((asof_d - dt.timedelta(days=90)).isoformat())
        strong_prev = False
        if past180 and past90 and sym in past180["rows"] and sym in past90["rows"]:
            a, b = _fwd(past90["rows"][sym], "y"), _fwd(past180["rows"][sym], "y")
            common = [p for p in a if p in b]
            if common:
                p = common[0]
                pe, pv = _pct(a[p]["eps"], b[p]["eps"]), _pct(a[p]["revenue"], b[p]["revenue"])
                strong_prev = pe is not None and pv is not None and pe >= 0.05 and pv >= 0.05
        r["both_up_5pct_90d"] = strong_now
        r["strong_two_quarters"] = bool(strong_now and strong_prev)
        out_rows[sym] = r
    res = {"asof": asof, "days": len(days), "first": days[0], "rows": out_rows,
           "note": "FMP forward consensus + Yahoo earningsTrend snapshots; *_rev_Nd = % change of the nearest forward period's consensus over N days"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    have = sum(1 for v in out_rows.values() if v.get("y_eps_rev_90d") is not None or v.get("q_eps_rev_30d") is not None)
    print(f"[estimates] summary for {len(out_rows)} names from {len(days)} snapshot days ({days[0]} → {asof}); {have} with a measured revision")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--symbols", default="", help="comma-separated override")
    ap.add_argument("--rule-universe", action="store_true", help="record only the names the rule can buy (US listings and mapped non-US names)")
    args = ap.parse_args()
    if not (args.record or args.summarize):
        ap.print_help(); sys.exit(1)
    if args.record:
        record(limit=args.limit, symbols=[s for s in args.symbols.split(",") if s] or None, rule_universe=args.rule_universe)
    if args.summarize:
        summarize()


if __name__ == "__main__":
    main()
