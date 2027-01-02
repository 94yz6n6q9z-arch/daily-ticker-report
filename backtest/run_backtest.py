#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
backtest/run_backtest.py — point-in-time backtest of the Compounder Score + state machine
========================================================================================

Question answered: over 10+ years, would the redesigned system have (a) ranked the
eventual big winners near the top before most of their move, (b) put them in a buy
state early, and (c) moved them to Caution/Exit near their peaks — and how does that
compare with the current gate logic, plain momentum and the index?

Data (fetched here, cached under backtest/cache/, never committed):
  * Prices: yfinance, period=max, auto-adjusted daily OHLCV for the live universe
    (MSCI World + EM as loaded by universe.py) plus ^GSPC / ACWI benchmarks.
  * Fundamentals: FMP /stable quarterly income statement, balance sheet, cash flow and
    earnings (EPS/revenue actual vs estimate) for US-listed names and the ADR-mapped
    APAC names.  Each quarter is visible from its filing date; EPS from its report date.

Method:
  * Month-end rebalance dates from START_YEAR-12-31 to the last complete month.
  * Per date: gc_score.fundamental_features -> score_universe (cross-sectional), and
    gc_score.state_series sampled at the date.  Same code as the live report.
  * Forward returns 1/3/6/12 months from total-return (adjusted) closes.
  * "Peaks": episodes where a stock doubles within 252 trading days; did a flag fire
    before half the move, and did Caution/Exit fire after the peak.

Outputs: backtest/results/summary.md + CSVs + PNG charts.

Usage:
  python backtest/run_backtest.py --start-year 2014 [--fmp-scope us|all] [--limit N] [--skip-download]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gc_score as gs                                   # noqa: E402
import gc_leverage as gv                                # noqa: E402  (the leverage windows, shared with the live book)
from universe import (load_universe, is_ghost_ticker, KNOWN_DEAD_TICKERS,   # noqa: E402
                      DEAD_MARKET_SUFFIXES, ADR_MAP, DOCS_DIR)

CACHE = ROOT / "backtest" / "cache"
PRICE_DIR = CACHE / "prices"
FMP_DIR = CACHE / "fmp"
RESULTS = ROOT / "backtest" / "results"
for p in (PRICE_DIR, FMP_DIR, RESULTS):
    p.mkdir(parents=True, exist_ok=True)

BENCH = {"^GSPC": "S&P 500", "ACWI": "MSCI ACWI (ETF)"}
REGIME_DIR = ROOT / "backtest" / "regimes"


def load_regimes() -> Dict[str, pd.Series]:
    """Daily market-level exposure series in [0, 1] for the long-only portfolio (see backtest/regimes/README.md).
    'ndxsw' = Raul's NDX Storm-Warning strategy, clip(lev, 0, 1); 'ndxsw_bin' = the same, all-or-nothing
    (cash whenever the strategy is not long)."""
    out: Dict[str, pd.Series] = {}
    f = REGIME_DIR / "ndx_stormwarning_regime.csv"
    if f.exists():
        r = pd.read_csv(f, parse_dates=["date"]).set_index("date").sort_index()
        lev = pd.to_numeric(r["lev"], errors="coerce")
        out["ndxsw"] = lev.clip(0.0, 1.0)
        out["ndxsw_bin"] = (lev > 0).astype(float)
        out["ndxsw_lev"] = lev                                   # the strategy's own exposure, −1x … 3x (V-shape leverage tests)
        if "state" in r.columns:
            # the structural-bear posture (the pre-peak warning latch opened the shield / the short): CASH or SHORT.
            # LONG includes the drawdown ladder of an exogenous crash; OVL is the V-shape trade; LEV the recovery after a bear.
            out["ndxsw_bear"] = r["state"].isin(["CASH", "SHORT"]).astype(float)
        if "latch" in r.columns:
            # the wider definition, a sensitivity check only: the pre-peak warning latch itself (armed before the fall, cleared
            # back within 5% of the high) — the live position file does not carry it
            out["ndxsw_latch"] = pd.to_numeric(r["latch"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    return out


def regime_forward_returns(closes_ff: pd.DataFrame, look: list, exposure: pd.Series) -> pd.DataFrame:
    """1-month forward return of each ticker with the daily exposure applied inside the month: the exposure
    known at a close scales the next day's return (cash earns 0).  Rows = formation dates, columns = tickers."""
    e = exposure.reindex(closes_ff.index).ffill().fillna(1.0)
    rows = {}
    for a, b in zip(look[:-1], look[1:]):
        win = closes_ff.loc[a:b]
        if len(win) < 2:
            rows[a] = pd.Series(np.nan, index=closes_ff.columns)
            continue
        r = win.pct_change().iloc[1:]                      # returns of the days after the formation close
        ex = e.loc[win.index].shift(1).iloc[1:].values      # exposure known at the previous close
        adj = (1.0 + r.values * ex[:, None])
        adj = np.where(np.isfinite(adj), adj, 1.0)
        rows[a] = pd.Series(np.prod(adj, axis=0) - 1.0, index=closes_ff.columns).where(win.iloc[-1].notna() & win.iloc[0].notna())
    out = pd.DataFrame(rows).T
    out.index = pd.DatetimeIndex(out.index)
    return out.clip(-0.95, 3.0)
HORIZONS = {"1M": 1, "3M": 3, "6M": 6, "12M": 12}   # calendar months, month-end to month-end (keys used as labels)
FMP_BASE = "https://financialmodelingprep.com/stable"
FMP_LIMIT = 80          # quarters per statement endpoint (20 years); --fmp-limit overrides

# Known compounders for the named-list check (ticker as in the universe, "obvious from" year)
KNOWN_COMPOUNDERS = [
    ("NVDA", 2016), ("AMD", 2018), ("AVGO", 2016), ("ANET", 2017), ("NFLX", 2015), ("TSLA", 2020),
    ("SMCI", 2023), ("PLTR", 2024), ("CRDO", 2025), ("ALAB", 2025), ("MU", 2025), ("SNDK", 2026),
    ("NOW", 2016), ("CRWD", 2020), ("DDOG", 2020), ("AXON", 2021), ("FICO", 2021), ("APP", 2024),
    ("VRT", 2023), ("FIX", 2023), ("PWR", 2022), ("CLS.TO", 2024), ("SHOP.TO", 2017), ("MELI", 2017),
    ("LLY", 2023), ("ASML", 2017), ("2330.TW", 2020), ("RHM.DE", 2023), ("SAP", 2024), ("HOOD", 2025),
    ("CVNA", 2024), ("RDDT", 2025), ("NET", 2020), ("TTD", 2019), ("ENPH", 2020), ("CELH", 2023),
    ("DECK", 2023), ("ORLY", 2015), ("MA", 2015), ("ADBE", 2016), ("ISRG", 2018), ("MSFT", 2016),
]


# ──────────────────────────────────────────────────────────────────────────────
# 1) Universe
# ──────────────────────────────────────────────────────────────────────────────
def build_universe(limit: int = 0, us_only: bool = False) -> pd.DataFrame:
    u = load_universe()
    u = u[~u["Ticker"].apply(is_ghost_ticker)]
    u = u[~u["Ticker"].isin(KNOWN_DEAD_TICKERS)]
    u = u[~u["Ticker"].apply(lambda t: ("." in t) and t.rsplit(".", 1)[1] in DEAD_MARKET_SUFFIXES)]
    # meta from live cache (industry, mcap) when present
    meta = {}
    try:
        gc = json.loads((DOCS_DIR / "gc_state.json").read_text(encoding="utf-8"))
        for t, e in gc.get("earnings_cache", {}).items():
            info = e.get("info") or {}
            meta[t] = {"industry": info.get("industry"), "yf_sector": info.get("sector"),
                       "mcap_usd": e.get("_mcap_usd") or e.get("_last_known_mcap"),
                       "name": info.get("short_name")}
    except Exception as ex:
        print(f"[universe] no gc_state meta: {ex}")
    u = u.copy()
    u["industry"] = u["Ticker"].map(lambda t: (meta.get(t) or {}).get("industry"))
    u["yf_sector"] = u["Ticker"].map(lambda t: (meta.get(t) or {}).get("yf_sector"))
    u["mcap_usd"] = u["Ticker"].map(lambda t: (meta.get(t) or {}).get("mcap_usd"))
    u["is_us"] = ~u["Ticker"].str.contains(r"\.")
    u["fmp_symbol"] = u["Ticker"].map(lambda t: t if "." not in t else ADR_MAP.get(t))
    if us_only:
        u = u[u["is_us"]]
    if limit:
        u = pd.concat([u[u["is_us"]].head(max(limit // 2, 1)), u[~u["is_us"]].head(limit // 2)])
    u = u.drop_duplicates("Ticker").reset_index(drop=True)
    # one company, one position: the secondary share line of a pair is not bought (universe.SECONDARY_LINES); GC_KEEP_SECONDARY=1
    # keeps them (how every run before 1 Jan 2027 18:20 MTY was made)
    if os.environ.get("GC_KEEP_SECONDARY", "0") in ("0", "", "false", "no"):
        try:
            from universe import SECONDARY_LINES
            sec_ = u["Ticker"].isin(list(SECONDARY_LINES))
            if sec_.any():
                print(f"[universe] secondary share lines left out: {sorted(u.loc[sec_, 'Ticker'])}")
                u = u[~sec_].reset_index(drop=True)
        except Exception as ex:  # noqa: BLE001
            print(f"[universe] secondary-line filter not applied: {ex}")
    print(f"[universe] {len(u)} tickers ({int(u.is_us.sum())} US, {int(u.fmp_symbol.notna().sum())} with FMP symbol)")
    return u


# ──────────────────────────────────────────────────────────────────────────────
# 2) Prices
# ──────────────────────────────────────────────────────────────────────────────
def _price_path(t: str) -> Path:
    return PRICE_DIR / (t.replace("/", "_") + ".parquet")


def download_prices(tickers: List[str], skip_download: bool = False, chunk: int = 50) -> None:
    import yfinance as yf
    todo = [t for t in tickers if not _price_path(t).exists()]
    if skip_download:
        print(f"[prices] skip-download: {len(tickers) - len(todo)} cached, {len(todo)} missing")
        return
    print(f"[prices] {len(tickers) - len(todo)} cached, downloading {len(todo)} (chunks of {chunk})")
    for i in range(0, len(todo), chunk):
        batch = todo[i:i + chunk]
        for attempt in range(3):
            try:
                data = yf.download(batch, period="max", interval="1d", auto_adjust=True,
                                   group_by="ticker", threads=True, progress=False)
                break
            except Exception as ex:
                print(f"[prices] chunk {i // chunk} attempt {attempt + 1} failed: {ex}")
                time.sleep(10 * (attempt + 1))
                data = None
        if data is None or data.empty:
            for t in batch:
                pd.DataFrame().to_parquet(_price_path(t))
            continue
        for t in batch:
            try:
                d = data[t] if isinstance(data.columns, pd.MultiIndex) else data
                d = d.dropna(subset=["Close"])
                d = d[d["Close"] > 0]
                d.index = pd.to_datetime(d.index).tz_localize(None)
                d[["Open", "High", "Low", "Close", "Volume"]].to_parquet(_price_path(t))
            except Exception:
                pd.DataFrame().to_parquet(_price_path(t))
        print(f"[prices] chunk {i // chunk + 1}/{math.ceil(len(todo) / chunk)} done")
        time.sleep(1.0)


# ──────────────────────────────────────────────────────────────────────────────
# International names (Raul, 1 Jan 2027): FMP symbols for the local listings, prices in USD, revenue gate in USD
# ──────────────────────────────────────────────────────────────────────────────
SUFFIX_CCY = {"L": "GBp", "DE": "EUR", "F": "EUR", "PA": "EUR", "AS": "EUR", "MI": "EUR", "MC": "EUR", "BR": "EUR", "HE": "EUR",
              "VI": "EUR", "LS": "EUR", "IR": "EUR", "AT": "EUR", "SW": "CHF", "ST": "SEK", "OL": "NOK", "CO": "DKK", "WA": "PLN",
              "PR": "CZK", "BD": "HUF", "IS": "TRY", "TA": "ILS", "JO": "ZAR", "SR": "SAR", "QA": "QAR", "KW": "KWD", "AE": "AED",
              "T": "JPY", "HK": "HKD", "KS": "KRW", "KQ": "KRW", "TW": "TWD", "TWO": "TWD", "SS": "CNY", "SZ": "CNY", "NS": "INR",
              "BO": "INR", "SI": "SGD", "KL": "MYR", "BK": "THB", "JK": "IDR", "AX": "AUD", "NZ": "NZD", "TO": "CAD", "V": "CAD",
              "CN": "CAD", "SA": "BRL", "MX": "MXN", "SN": "CLP", "BA": "ARS", "PS": "PHP", "AD": "AED"}
FX_DIR = CACHE / "fx"


def ticker_ccy(t: str) -> str:
    """Trading currency from the Yahoo exchange suffix ('USD' for US listings and ADRs)."""
    if "." not in t:
        return "USD"
    return SUFFIX_CCY.get(t.rsplit(".", 1)[1], "USD")


def backtest_fmp_symbol(t: str) -> str:
    """FMP statement symbol for a Yahoo ticker. London keeps its .L (stripping it would hit the US namesake: BA.L → BA)."""
    from gc_engine import _yahoo_to_fmp
    if t.endswith(".L"):
        return t
    return _yahoo_to_fmp(t)


def load_symbol_map(path: Optional[Path] = None) -> Dict[str, str]:
    """{universe ticker: verified FMP symbol} from config/symbol_map.csv (tools/match_symbols.py → reviewed → committed).
    Only rows the matcher accepted on identity and that returned statements (fmp_usable) are read."""
    f = path or (ROOT / "config" / "symbol_map.csv")
    if not f.exists():
        return {}
    try:
        d = pd.read_csv(f, dtype=str)
        ok = d[d["fmp_usable"].astype(str).str.lower().isin(["true", "1"])]
        return {str(t): str(s_) for t, s_ in zip(ok["Ticker"], ok["fmp_symbol"]) if isinstance(s_, str) and s_}
    except Exception as ex:  # noqa: BLE001
        print(f"[fmp] symbol map unreadable: {ex}")
        return {}


def load_fx(ccys: List[str], skip_download: bool = False) -> Dict[str, pd.Series]:
    """USD per unit of each currency (Yahoo '<CCY>USD=X'), cached in backtest/cache/fx/. GBp = GBP / 100."""
    FX_DIR.mkdir(parents=True, exist_ok=True)
    out: Dict[str, pd.Series] = {}
    need = sorted({("GBP" if c == "GBp" else c) for c in ccys if c not in ("USD",)})
    for c in need:
        f = FX_DIR / f"{c}USD.parquet"
        ser = None
        if f.exists():
            try:
                ser = pd.read_parquet(f)["fx"]
            except Exception:
                ser = None
        if (ser is None or not skip_download) and not skip_download:
            try:
                import yfinance as yf
                d = yf.download(f"{c}USD=X", period="max", interval="1d", auto_adjust=False, progress=False, threads=False)
                if isinstance(d.columns, pd.MultiIndex):
                    d.columns = d.columns.get_level_values(0)
                if len(d):
                    ser = d["Close"].astype("float64").dropna()
                    ser.index = pd.to_datetime(ser.index).tz_localize(None) if getattr(ser.index, "tz", None) is not None else pd.to_datetime(ser.index)
                    ser = ser[~ser.index.duplicated()].sort_index()
                    ser.to_frame("fx").to_parquet(f)
            except Exception as ex:
                print(f"[fx] {c}: {ex}")
        if ser is not None and len(ser):
            out[c] = ser
    out["GBp"] = out["GBP"] / 100.0 if "GBP" in out else None
    return {k: v for k, v in out.items() if v is not None}


def prices_to_usd(prices: Dict[str, pd.DataFrame], fx: Dict[str, pd.Series]) -> Dict[str, pd.DataFrame]:
    """Open/High/Low/Close of every non-USD listing converted at the day's rate (forward-filled); volume unchanged."""
    out = {}
    dropped = []
    for t, d in prices.items():
        c = ticker_ccy(t)
        if c == "USD":
            out[t] = d
            continue
        rate = fx.get(c)
        if rate is None:
            dropped.append(t)
            continue
        r = rate.reindex(d.index.union(rate.index)).ffill().reindex(d.index)
        if r.isna().all():
            dropped.append(t)
            continue
        r = r.bfill()
        dd = d.copy()
        for col in ("Open", "High", "Low", "Close"):
            if col in dd.columns:
                dd[col] = dd[col].astype("float64") * r.values
        out[t] = dd
    if dropped:
        print(f"[fx] no rate for {len(dropped)} names, dropped: {dropped[:12]}{'…' if len(dropped) > 12 else ''}")
    return out


def load_prices(tickers: List[str], min_rows: int = 300, since: Optional[str] = None) -> Dict[str, pd.DataFrame]:
    out = {}
    for t in tickers:
        p = _price_path(t)
        if not p.exists():
            continue
        try:
            d = pd.read_parquet(p)
        except Exception:
            continue
        if since is not None and len(d):
            d = d[d.index >= pd.Timestamp(since)]
        if len(d) >= min_rows and "Close" in d.columns:
            out[t] = d.astype("float32") if len(d.columns) <= 5 else d
    print(f"[prices] {len(out)} tickers with >= {min_rows} bars")
    return out


# ──────────────────────────────────────────────────────────────────────────────
# 3) Fundamentals (FMP)
# ──────────────────────────────────────────────────────────────────────────────
class FMP:
    def __init__(self, key: str, per_min: int = 240):
        self.key = key
        self.min_gap = 60.0 / per_min
        self._last = 0.0
        self.calls = 0
        self.errors = 0

    def get(self, path: str, params: Dict[str, Any]) -> Any:
        import urllib.request, urllib.parse, urllib.error
        wait = self.min_gap - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        qs = urllib.parse.urlencode({**params, "apikey": self.key})
        url = f"{FMP_BASE}{path}?{qs}"
        for attempt in range(3):
            try:
                self._last = time.time()
                self.calls += 1
                with urllib.request.urlopen(url, timeout=20) as r:
                    raw = r.read().decode("utf-8")
                data = json.loads(raw)
                if isinstance(data, dict) and ("Error Message" in data or "message" in data):
                    return {"_error": data}
                return data
            except urllib.error.HTTPError as e:
                if e.code in (402, 403, 404):
                    return {"_error": f"http {e.code}"}
                if e.code == 429:
                    time.sleep(5 * (attempt + 1))
                    continue
                self.errors += 1
                return {"_error": f"http {e.code}"}
            except Exception as ex:
                time.sleep(2)
                last = str(ex)
        self.errors += 1
        return {"_error": last if 'last' in dir() else "failed"}


def fetch_fundamentals(symbols: List[str], api_key: str, skip_download: bool = False) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    todo = []
    suffix = "" if FMP_LIMIT == 80 else f"_L{FMP_LIMIT}"
    # on the full-tier test key (GC_FMP_KEY_CLASS=full, set by the workflow) a cached record without income statements is
    # fetched again: the standing key may have been refused for that symbol (http 402), and the refusal is what was cached
    refetch_empty = os.environ.get("GC_FMP_KEY_CLASS", "") == "full" and not skip_download and bool(api_key)
    n_again = 0
    for s in symbols:
        p = FMP_DIR / f"{s}{suffix}.json"
        if p.exists():
            try:
                rec_ = json.loads(p.read_text())
                if refetch_empty and not (isinstance(rec_.get("income"), list) and rec_["income"]):
                    n_again += 1
                    todo.append(s)
                    continue
                out[s] = rec_
                continue
            except Exception:
                pass
        todo.append(s)
    if n_again:
        print(f"[fmp] full-tier key: {n_again} cached records without income statements will be fetched again")
    if skip_download or not api_key:
        print(f"[fmp] {len(out)} cached; {'no API key — ' if not api_key else ''}skipping {len(todo)}")
        return out
    fmp = FMP(api_key)
    print(f"[fmp] {len(out)} cached, fetching {len(todo)} symbols x 4 endpoints")
    t0 = time.time()
    for i, s in enumerate(todo):
        rec = {"symbol": s, "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat()}
        rec["income"] = fmp.get("/income-statement", {"symbol": s, "period": "quarter", "limit": FMP_LIMIT})
        rec["balance"] = fmp.get("/balance-sheet-statement", {"symbol": s, "period": "quarter", "limit": FMP_LIMIT})
        rec["cashflow"] = fmp.get("/cash-flow-statement", {"symbol": s, "period": "quarter", "limit": FMP_LIMIT})
        rec["earnings"] = fmp.get("/earnings", {"symbol": s, "limit": FMP_LIMIT})
        (FMP_DIR / f"{s}{suffix}.json").write_text(json.dumps(rec))
        out[s] = rec
        if (i + 1) % 50 == 0:
            n_ok = sum(1 for r in out.values() if isinstance(r.get("income"), list) and r["income"])
            print(f"[fmp] {i + 1}/{len(todo)} | with income data: {n_ok} | calls {fmp.calls} | {time.time() - t0:.0f}s")
    return out


REV_DIR = CACHE / "fmp_rev"


def fetch_revisions(symbols: List[str], api_key: str, skip_download: bool = False) -> Dict[str, Dict[str, Any]]:
    """Point-in-time analyst actions from FMP: every upgrade/downgrade/maintain (/grades, since 2012) and every dated
    price-target change (/price-target-news). Cached per symbol in backtest/cache/fmp_rev/. The proxy for estimate
    revisions in the backtest (Raul, 31 Dec 2026): targets are built from estimates and move with them."""
    REV_DIR.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Dict[str, Any]] = {}
    todo = []
    for s in symbols:
        pth = REV_DIR / f"{s}.json"
        if pth.exists():
            try:
                out[s] = json.loads(pth.read_text()); continue
            except Exception:
                pass
        todo.append(s)
    if skip_download or not api_key:
        print(f"[fmp-rev] {len(out)} cached; skipping {len(todo)}")
        return out
    fmp = FMP(api_key)
    t0 = time.time()
    print(f"[fmp-rev] {len(out)} cached, fetching {len(todo)} symbols x 2 endpoints")
    for i, s in enumerate(todo):
        rec = {"symbol": s, "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat()}
        rec["grades"] = fmp.get("/grades", {"symbol": s, "limit": 2000})
        pts = []
        for page in range(6):                                   # up to 6 x 500 target changes per symbol
            chunk = fmp.get("/price-target-news", {"symbol": s, "limit": 500, "page": page})
            if not isinstance(chunk, list) or not chunk:
                break
            pts.extend(chunk)
            if len(chunk) < 500:
                break
        rec["targets"] = pts
        (REV_DIR / f"{s}.json").write_text(json.dumps(rec))
        out[s] = rec
        if (i + 1) % 50 == 0:
            print(f"[fmp-rev] {i + 1}/{len(todo)} | calls {fmp.calls} | {time.time() - t0:.0f}s")
    return out


def revision_features(rev_raw: Dict[str, Dict[str, Any]], sym_of: Dict[str, str], dates: List[pd.Timestamp]) -> pd.DataFrame:
    """Per (date, ticker): pt_rev_90 = change in the average adjusted price target of the trailing 90 days vs the 90 days
    before (the size of the revision), pt_n_90 = targets in the window, grade_breadth_90 = (upgrades − downgrades) /
    actions over 90 days, rev_strong = pt_rev_90 >= +5% in each of the last two 90-day windows (two quarters in a row)."""
    rows = []
    d_idx = pd.DatetimeIndex(dates)
    for t, s in sym_of.items():
        rec = rev_raw.get(s)
        if not rec:
            continue
        g = pd.DataFrame([r for r in (rec.get("grades") or []) if isinstance(r, dict)])
        pt = pd.DataFrame([r for r in (rec.get("targets") or []) if isinstance(r, dict)])
        if len(g):
            g["date"] = pd.to_datetime(g["date"], errors="coerce"); g = g.dropna(subset=["date"]).sort_values("date")
            act = g["action"].astype(str).str.lower()
            g["up"] = act.eq("upgrade").astype(int); g["down"] = act.eq("downgrade").astype(int); g["n"] = 1
        if len(pt):
            pt["date"] = pd.to_datetime(pt["publishedDate"], errors="coerce").dt.tz_localize(None); pt = pt.dropna(subset=["date"]).sort_values("date")
            pt["tgt"] = pd.to_numeric(pt.get("adjPriceTarget", pt.get("priceTarget")), errors="coerce")
            pt = pt.dropna(subset=["tgt"])
        for d in d_idx:
            r = {"date": d, "ticker": t}
            if len(pt):
                w1 = pt[(pt["date"] > d - pd.Timedelta(days=90)) & (pt["date"] <= d)]
                w2 = pt[(pt["date"] > d - pd.Timedelta(days=180)) & (pt["date"] <= d - pd.Timedelta(days=90))]
                w3 = pt[(pt["date"] > d - pd.Timedelta(days=270)) & (pt["date"] <= d - pd.Timedelta(days=180))]
                r["pt_n_90"] = len(w1)
                if len(w1) >= 2 and len(w2) >= 2:
                    r["pt_rev_90"] = w1["tgt"].mean() / w2["tgt"].mean() - 1.0
                    if len(w3) >= 2:
                        prev = w2["tgt"].mean() / w3["tgt"].mean() - 1.0
                        r["rev_strong"] = bool(r["pt_rev_90"] >= 0.05 and prev >= 0.05)
            if len(g):
                wg = g[(g["date"] > d - pd.Timedelta(days=90)) & (g["date"] <= d)]
                if len(wg) >= 2:
                    r["grade_n_90"] = len(wg)
                    r["grade_breadth_90"] = (wg["up"].sum() - wg["down"].sum()) / len(wg)
            rows.append(r)
    return pd.DataFrame(rows)


def extra_features(qs: List[Dict[str, Any]], asof: dt.date, close: float) -> Dict[str, float]:
    """Trailing gross-profit growth, cash conversion (TTM FCF / TTM net income) and EV/Sales at the month-end close,
    from the quarters visible on `asof`."""
    vis = gs._visible(qs, asof)
    out = {"gp_growth": np.nan, "cash_conv": np.nan, "ev_sales": np.nan}
    if len(vis) < 4:
        return out
    gp = [q.get("gross_profit") for q in vis]
    if len(vis) >= 8 and all(isinstance(v, (int, float)) for v in gp[-8:]) and sum(gp[-8:-4]) > 0:
        out["gp_growth"] = sum(gp[-4:]) / sum(gp[-8:-4]) - 1.0
    fcf = [q.get("fcf") for q in vis[-4:]]; ni = [q.get("net_income") for q in vis[-4:]]
    if all(isinstance(v, (int, float)) for v in fcf) and all(isinstance(v, (int, float)) for v in ni) and sum(ni) > 0:
        out["cash_conv"] = float(np.clip(sum(fcf) / sum(ni), -3.0, 3.0))
    rev = [q.get("revenue") for q in vis[-4:]]
    sh = vis[-1].get("shares_diluted"); nd = vis[-1].get("net_debt")
    if all(isinstance(v, (int, float)) for v in rev) and sum(rev) > 0 and isinstance(sh, (int, float)) and sh > 0 and np.isfinite(close):
        ev = sh * close + (nd if isinstance(nd, (int, float)) else 0.0)
        out["ev_sales"] = ev / sum(rev)
    return out


def _median_str(s: pd.Series):
    v = sorted(x for x in s.dropna().tolist() if x)
    return v[len(v) // 2] if v else None


def fundamentals_coverage(fund: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for s, r in fund.items():
        inc = r.get("income") if isinstance(r.get("income"), list) else []
        earn = r.get("earnings") if isinstance(r.get("earnings"), list) else []
        dates = sorted(str(x.get("date"))[:10] for x in inc if isinstance(x, dict) and x.get("date"))
        edates = sorted(str(x.get("date"))[:10] for x in earn if isinstance(x, dict) and x.get("date"))
        rows.append({"symbol": s, "n_income_q": len(dates), "first_income": dates[0] if dates else None,
                     "last_income": dates[-1] if dates else None, "n_earnings": len(edates),
                     "first_earnings": edates[0] if edates else None,
                     "error": str(r.get("income", {}).get("_error"))[:60] if isinstance(r.get("income"), dict) else None})
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────────────────
# 4) Current-system proxy (binary gates, no pattern filter)
# ──────────────────────────────────────────────────────────────────────────────
def current_gates(quarters: List[Dict[str, Any]], asof: dt.date) -> bool:
    """EPS beat streak >= 2 (any size) AND revenue YoY > 0 streak >= 2 AND latest Q YoY >= 20%."""
    vis = [q for q in quarters if q.get("avail_date") and q["avail_date"] <= asof]
    revq = [q for q in vis if q.get("revenue")]
    if len(revq) < 6:
        return False
    rev = [q["revenue"] for q in revq]
    yoy = gs._yoy_series(rev)
    if yoy[-1] is None or yoy[-1] < 0.20:
        return False
    rev_streak = 0
    for y in reversed(yoy):
        if y is not None and y > 0:
            rev_streak += 1
        else:
            break
    eps_streak = 0
    for q in reversed([q for q in vis if q.get("eps_actual") is not None and q.get("eps_estimate") is not None]):
        if q["eps_actual"] > q["eps_estimate"] + 0.01:
            eps_streak += 1
        else:
            break
    return eps_streak >= 2 and rev_streak >= 2


# ──────────────────────────────────────────────────────────────────────────────
# 5) Simulation
# ──────────────────────────────────────────────────────────────────────────────
def month_ends(start: dt.date, end: dt.date, calendar: pd.DatetimeIndex) -> List[pd.Timestamp]:
    cal = calendar[(calendar >= pd.Timestamp(start)) & (calendar <= pd.Timestamp(end))]
    s = pd.Series(cal, index=cal)
    return [pd.Timestamp(x) for x in s.groupby([cal.year, cal.month]).last().values]


# ──────────────────────────────────────────────────────────────────────────────
# Daily event-driven simulation — buy the day the state flips (Raul, 31 Dec 2026: "if it happens today, we buy it today")
# ──────────────────────────────────────────────────────────────────────────────
STATE_CODE = {"Base": 0, "Confirmed trend": 1, "Breakout": 2, "Pullback-buy": 3, "Ignition": 4, "Caution": 5, "Exit": 6}
import selection  # noqa: E402  (backtest/selection.py: flat blends and gated screens)

SUBS6 = ["growth_level", "growth_durability", "profitability", "returns_on_capital", "earnings_quality", "balance_sheet"]
DEFAULT_DAILY_VECTORS = ("G15.Q75.G67,50/50/0/0/0/0,20/15/15/10/15/10,"                       # the chosen rule (B), the flat decile, the current weights
                         "G15.Q75.M67,H15.Q75.H67,G15.Q75.H67,G15.Q75.R67,G15.Q75.S67,"             # momentum / revisions-boosted growth / revisions as the last stage
                         "G15.K75.G67,E15.Q75.E67,G15.Q75.G67.V75,G15.Q75.G67.V67")                 # cash-conversion quality, GP growth, EV/Sales guardrail (factor tests, 1 Jan 2027)


def _dstats(r: pd.Series) -> Dict[str, float]:
    r = r.dropna()
    if len(r) < 60:
        return {}
    eq = (1 + r).cumprod()
    yrs = max((r.index[-1] - r.index[0]).days / 365.25, 1 / 12)     # calendar time: the day count depends on the calendar used
    ppy = len(r) / yrs                                              # observations per year on this calendar
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * math.sqrt(ppy)
    dd = eq / eq.cummax() - 1
    return {"CAGR": cagr, "Vol": vol, "Sharpe": (r.mean() * ppy) / vol if vol > 0 else np.nan, "MaxDD": dd.min(),
            "MaxDD date": dd.idxmin(), "Calmar": cagr / abs(dd.min()) if dd.min() < 0 else np.nan, "Days": len(r)}


def _crash_episodes_from_series(level: pd.Series, depth: float = -0.18) -> List[Dict[str, Any]]:
    """Peak-to-trough episodes of `depth` or worse from a running 2-year high; peak = last high before the trough."""
    hi = level.rolling(504, min_periods=100).max()
    dd = level / hi - 1
    out, i, n = [], 0, len(level)
    vals, idx = dd.values, level.index
    while i < n:
        if vals[i] <= depth:
            j = i
            while j < n and vals[j] < 0:
                j += 1
            seg = dd.iloc[i:j]
            trough = seg.idxmin()
            peak_lvl = hi.loc[trough]
            peak = level.loc[:trough][level.loc[:trough] >= peak_lvl - 1e-9].index[-1]
            rec = idx[j] if j < n else None
            out.append({"peak": peak, "trough": trough, "depth": float(seg.min()), "recovered": rec})
            i = j + 1
        else:
            i += 1
    return out


def drawdown_ladder(close: pd.Series, l1: float, l2: float, window: int = 250) -> pd.Series:
    """Exposure multiplier from a drawdown ladder on `close` (an index or an equity curve), decided at each close:
    full → half when the drawdown from the rolling `window`-day high reaches l1, → out at l2; out → half once the close is back
    above its 20-day average; half → full once the close is above a rising 50-day average or the drawdown is inside −5%.
    (The NDX storm-warning strategy's own ladder is −18% → 0.5× / −25% → cash with re-entry above a rising 50-day.)"""
    hi = close.rolling(window, min_periods=60).max()
    dd = (close / hi - 1.0).values
    ma50 = close.rolling(50).mean()
    rising = (ma50 > ma50.shift(10)).values
    above50 = (close > ma50).values
    above20 = (close > close.rolling(20).mean()).values
    m = np.ones(len(close))
    level = 1.0
    for i in range(len(close)):
        d = dd[i]
        if np.isnan(d):
            m[i] = level
            continue
        if level == 1.0:
            if d <= l2:
                level = 0.0
            elif d <= l1:
                level = 0.5
        elif level == 0.5:
            if d <= l2:
                level = 0.0
            elif (above50[i] and rising[i]) or d > -0.05:
                level = 1.0
        else:
            if above50[i] and rising[i]:
                level = 1.0
            elif above20[i]:
                level = 0.5
        m[i] = level
    return pd.Series(m, index=close.index)


def franchise_flags(panel: pd.DataFrame, min_conditions: int = 3, persist: int = 9, window: int = 12, mode: str = "quality", cap: int = 0) -> pd.DataFrame:
    """Raul's "way better than anybody else" test (1 Jan 2027), measured at each month-end within the scored core lane:
    c1 outgrowth — TTM revenue growth >= 10% and >= the sector median + 5 points; c2 pricing power — gross margin in the
    sector's top quartile; c3 returns — ROIC in the sector's top quartile; c4 execution — beat on both revenue and EPS in
    >= 3 of the last 4 quarters. A name is a franchise once it meets >= `min_conditions` of the four in >= `persist` of the
    last `window` month-ends. Returns a date x ticker boolean frame."""
    sc = panel[(panel["status"] == "scored") & (panel["lane"] == "core")].copy()
    if not len(sc):
        return pd.DataFrame()
    grp = sc.groupby(["date", "sector"])
    g_med = grp["g_ttm"].transform("median")
    gm_p75 = grp["gm_ttm"].transform(lambda x: x.quantile(0.75))
    roic_p75 = grp["roic"].transform(lambda x: x.quantile(0.75))
    c1 = (sc["g_ttm"] >= 0.10) & (sc["g_ttm"] >= g_med + 0.05)
    c2 = sc["gm_ttm"] >= gm_p75
    c3 = sc["roic"] >= roic_p75
    c4 = sc["dual4"] >= 0.75 if "dual4" in sc.columns else pd.Series(False, index=sc.index)
    if mode == "quality":
        sc["fr_now"] = (c1.fillna(False).astype(int) + c2.fillna(False).astype(int) + c3.fillna(False).astype(int) + c4.fillna(False).astype(int)) >= min_conditions
    else:
        # Raul (21:50 MTY): "way better than anybody else" = growth relative to peers and the market rewarding it — relative strength
        # mandatory, ROIC not required. r1 outgrowth vs sector (as c1); r2 3-year revenue CAGR in the sector's top quartile;
        # r3 2-year total return in the top quartile of the universe; r4 gross margin at or above the sector median.
        g3 = sc["g_3y"] if "g_3y" in sc.columns else pd.Series(np.nan, index=sc.index)
        g3_p75 = sc.assign(_g3=g3).groupby(["date", "sector"])["_g3"].transform(lambda x: x.quantile(0.75))
        r2 = g3 >= g3_p75
        r3 = sc["ret504"] >= sc.groupby("date")["ret504"].transform(lambda x: x.quantile(0.75)) if "ret504" in sc.columns else pd.Series(False, index=sc.index)
        gm_med = grp["gm_ttm"].transform("median")
        r4 = sc["gm_ttm"] >= gm_med
        if mode == "relative":
            others = c1.fillna(False).astype(int) + r2.fillna(False).astype(int) + r4.fillna(False).astype(int)
        else:                                            # "growth": no margin condition at all (Raul, 21:59 MTY — Amazon is famously thin)
            others = c1.fillna(False).astype(int) + r2.fillna(False).astype(int)
        sc["fr_now"] = r3.fillna(False) & (others >= max(min_conditions - 1, 1))
    now = sc.pivot_table(index="date", columns="ticker", values="fr_now", aggfunc="max").fillna(0.0)
    cnt = now.rolling(window, min_periods=window).sum()
    flags = cnt >= persist
    if cap and "ret504" in sc.columns:                   # at most `cap` franchises at a time: the strongest by 2-year relative strength
        rs = sc.pivot_table(index="date", columns="ticker", values="ret504", aggfunc="max").reindex(index=flags.index, columns=flags.columns)
        ranked = rs.where(flags).rank(axis=1, ascending=False)
        flags = flags & (ranked <= cap)
    return flags


HEADLINE_SPECS = ("G15.Q75.G67",)                                              # rules that get the ladder / leverage variants
V_SPECS = ("G15.Q75.G67",)                                                     # rules that get the stock-level V-shape channel
V_VARIANTS = {"storm + V 1x all": (1.0, 1.0), "storm + V 2x top-quartile": (2.0, 1.0), "storm + V 2x all": (2.0, 2.0),
              "storm + V 3x top-quartile": (3.0, 1.0), "storm + V 3x top-quartile, 2x rest": (3.0, 2.0), "storm + V stop-sized all": (None, None),
              # stock-level entries and stops, but the trade runs until the INDEX is back at its pre-crash peak (the storm rule's exit)
              "storm + V 2x top-quartile, index exit": (2.0, 1.0), "storm + V 2x all, index exit": (2.0, 2.0),
              "storm + V 3x top-quartile, 2x rest, index exit": (3.0, 2.0), "storm + V stop-sized all, index exit": (None, None),
              # bear recoveries (2009, 2023): stock-level confirmation inside the storm's leveraged window, 2x, out when the window closes
              "storm + stock V 2x in bear recoveries": (2.0, 2.0),
              "storm 2x V windows + stock V 2x in bear recoveries": (2.0, 2.0)}
BEAR_FRESH = {"storm + 2x fresh confirmations in bear recoveries": "storm window",
              "storm 2x V windows + 2x fresh confirmations in bear recoveries": "storm window",
              "storm 2x V windows + 2x fresh confirmations in bear recoveries until peak": "until peak",
              "storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day": "until below 50-day",
              "storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break": "until peak or 150-day break",
              "storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed": "until peak or 150-day break, re-armed"}
# Sanity check, 1 Jan 2027: after a bear the book re-enters with a handful of names (June 2009: three), and 2x on a three-name book is
# the rule's weakest point (-35% in the narrow universe; -41% with every trade one close later). The same leverage with a limit on
# what one name may carry: a levered position's exposure (weight x multiplier) is capped at a share of the book — a name already
# above that share at 1x simply gets no leverage.
_CANON_LEVER_BASE = "storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed"
NAME_CAP_LEVERS = {f"{_CANON_LEVER_BASE}; no levered name above {int(c * 100)}% of the book": c for c in (0.10, 0.15, 0.20, 0.25)}
for _k in NAME_CAP_LEVERS:
    BEAR_FRESH[_k] = "until peak or 150-day break, re-armed"


def vshape_stock_signals(closes: pd.DataFrame, ndx: pd.Series, lev: pd.Series, hy: pd.Series, depth: float = 0.18, min_fall: float = 0.25,
                         hold_n: int = 2, ma_n: int = 20, calm: float = 0.05, hywin: int = 21, shock: float = 1.5, lev_gap: float = 0.05,
                         db_bounce: float = 0.05, db_dip: float = 0.03, db_near: float = 0.05, db_turn: float = 0.03, db_regain: float = 0.25,
                         max_hold: int = 252, calm_ref: str = "episode", exit_ref: str = "stock", mode: str = "v") -> List[Dict[str, Any]]:
    """The NDX storm-warning V-shape rule (v1opt.vrule_windows, PR 24) ported stock by stock. Market-level, as in the storm rule:
    the episode opens when the NASDAQ-100 is `depth` below its 2-year high without a structural short (no −1x leg since its peak),
    and buys need a credit shock (HY OAS at some point since the index peak ≥ 1.5 points above its level that day) that is easing
    (HY OAS ≤ 95% of its 1-month high on the buy day). Stock-level: each name's own peak (its 250-day high at the index peak), its
    own low and one-third line, its own confirmation — two closes at or above the one-third line with the close above its 20-day
    average, or a double bottom (bounce ≥5% off the low, a dip ≥3% to a second low within 5% of the first, then a close 3% above
    the second low with 25% of the fall regained) — its own stop (the one-third line, or the second low) and its own exit at its
    pre-crash peak; the fall from the stock's peak must be at least `min_fall`. Stop-sized leverage as in the storm rule: 3x if the
    stop is within `lev_gap` of the entry close, else 2x. One trade per stock per episode; a stop-out spends it.
    Returns one record per stock trade with entry/exit day indexes on `closes.index`."""
    cal = closes.index
    px = closes.values.astype(float)
    n_d, n_t = px.shape
    nd = ndx.reindex(cal).ffill().values.astype(float)
    hi2y = pd.Series(nd, index=cal).rolling(504, min_periods=120).max().values
    dd = nd / hi2y - 1.0
    lv = lev.reindex(cal).ffill().fillna(1.0).values
    hyv = hy.reindex(cal).ffill().values.astype(float)
    hym = pd.Series(hyv, index=cal).rolling(hywin, min_periods=1).max().values
    ma = pd.DataFrame(px, index=cal).rolling(ma_n).mean().values
    hi250 = pd.DataFrame(px, index=cal).rolling(250, min_periods=60).max().values
    trades: List[Dict[str, Any]] = []
    i = 0
    while i < n_d:
        if not (np.isfinite(dd[i]) and dd[i] <= -depth):
            i += 1
            continue
        P = float(hi2y[i])
        pday = int(np.where(nd[:i + 1] >= P - 1e-6)[0][-1])
        structural = bool((lv[pday:i + 1] < 0).any())
        # the episode runs until the index regains its peak
        j_end = i
        while j_end < n_d and nd[j_end] < P:
            j_end += 1
        j_end = min(j_end, n_d - 1)
        if mode == "v" and structural:
            i = j_end + 1
            continue
        if mode == "bear":
            if not structural:
                i = j_end + 1
                continue
            # a bear: wait for the storm strategy's own all-clear — its leveraged recovery window (lev >= 2); entries while it is open
            k = i
            while k < n_d and lv[k] < 2:
                k += 1
            if k >= n_d:
                i = j_end + 1
                continue
            i = k
            j_end = k
            while j_end < n_d and lv[j_end] >= 2:
                j_end += 1
            j_end = min(j_end - 1, n_d - 1)
        hy0 = hyv[pday]
        ep = {"trigger": cal[i], "ndx_peak": cal[pday], "ndx_peak_px": P, "end": cal[j_end]}
        for t in range(n_t):
            Ps = hi250[pday, t]
            if not np.isfinite(Ps) or Ps <= 0:
                continue
            seg = px[pday:i + 1, t]
            if not np.isfinite(seg).all():
                continue
            low = float(np.nanmin(seg)); lowday = pday + int(np.nanargmin(seg))
            H, L2, l2day, hold, armed = low, None, None, 0, None
            entry = None
            j = i
            while j <= j_end + max_hold and j < n_d:
                c = px[j, t]
                if not np.isfinite(c):
                    j += 1
                    continue
                if entry is None:
                    if j > j_end:
                        break                                           # the index has recovered: no new entries
                    if c < low:
                        low, lowday, hold, H, L2, l2day, armed = c, j, 0, c, None, None, None
                    fall = 1.0 - low / Ps
                    third_line = low + (Ps - low) / 3.0
                    fl = low + db_regain * (Ps - low)
                    hold = hold + 1 if c >= third_line else 0
                    if hold >= hold_n and armed is None:
                        armed = third_line
                    if armed is not None and c < armed:
                        armed, hold = None, 0
                    third = hold >= hold_n and bool(c > ma[j, t]) if np.isfinite(ma[j, t]) else False
                    dbl = False
                    if L2 is None:
                        H = max(H, c)
                        if H >= low * (1 + db_bounce) and c <= H * (1 - db_dip):
                            L2, l2day = c, j
                    else:
                        if c < L2:
                            L2, l2day = c, j
                        dbl = c >= L2 * (1 + db_turn) and c >= fl and L2 <= low * (1 + db_near)
                    hyhi = np.nanmax(hyv[pday:j + 1])
                    shock_ok = (hyhi - hy0 >= shock) if mode == "v" else True
                    # easing: the spread receding from its episode high (Raul, 31 Dec 2026: "5% below its peak"); the index
                    # rule in v1opt uses the 1-month high — the same day in every episode since 2007 except when the spread
                    # re-widens within the episode
                    calm_ok = bool(hyv[j] <= (1 - calm) * (hyhi if calm_ref == "episode" else hym[j])) if mode == "v" else True
                    via = "third" if (shock_ok and calm_ok and third and fall >= min_fall) else ("db" if (shock_ok and calm_ok and dbl and fall >= min_fall) else None)
                    if via:
                        stop = third_line if via == "third" else L2
                        sized = 3.0 if 1 - stop / c <= lev_gap else 2.0
                        entry = j
                        tr = {"ticker": closes.columns[t], "episode": str(ep["ndx_peak"].date()), "stock_peak": Ps, "stock_peak_day": cal[int(np.where(px[:pday + 1, t] >= Ps - 1e-6)[0][-1])],
                              "low": low, "low_day": cal[lowday], "fall": fall, "via": via, "entry_i": j, "entry": cal[j], "entry_px": c, "stop": stop,
                              "stop_gap": 1 - stop / c, "sized_lev": sized}
                    elif c >= Ps:
                        break                                           # recovered before any buy
                else:
                    hit = c < tr["stop"]
                    at_peak = (c >= Ps) if exit_ref == "stock" else ((nd[j] >= P) if exit_ref == "index" else (lv[j] < 2))   # stock peak / index peak / storm window end
                    if at_peak or hit or j - entry >= max_hold:
                        tr.update({"exit_i": j, "exit": cal[j], "exit_px": c, "reason": "stop" if hit else ("peak" if at_peak else "time"),
                                   "ret": c / tr["entry_px"] - 1.0})
                        trades.append(tr)
                        entry = None
                        break
                j += 1
            if entry is not None:                                       # still open on the last day
                tr.update({"exit_i": n_d - 1, "exit": pd.NaT, "exit_px": px[n_d - 1, t], "reason": "open", "ret": px[n_d - 1, t] / tr["entry_px"] - 1.0})
                trades.append(tr)
        i = j_end + 1
    return trades


def _slugify(x: str) -> str:
    """file-name slug; long names keep 72 characters plus a 6-character hash so two variants never share a file"""
    sl = "".join(ch if ch.isalnum() else "_" for ch in x).strip("_")
    if len(sl) <= 80:
        return sl
    import hashlib
    return sl[:72] + "_" + hashlib.md5(x.encode()).hexdigest()[:6]


# the memory project's Parabola Circuit Breaker constants (Raul's file, 1 Jan 2027)
PCB_CONFIG = dict(first_stop=0.30, start_speed=0.015, step=0.001, max_speed=0.075, doubled_multiple=2.0, doubled_speed=0.10,
                  excuse_market_shock=True, floor_from_high=0.35, lapse_sessions=126, run_end_fall=0.50)


# the canon since 1 Jan 2027 (Raul, 15:05 MTY: "go ahead... this will be the new canon"): the cyclicals lane with the PCB on the stock's own
# tape, the two re-buys, the industry cap max(4, 25%) and the complex breaker (shock days excused; entry block + 50-day leash for unbranded names)
# and since 17:13 MTY the same day: the market excuse (in the breaker and in the PCB) holds for exogenous falls only — not while the storm
# strategy is in its structural-bear posture (CASH / SHORT)
# Raul, 1 Jan 2027 19:15 MTY: "narrow to real crashes of the NASDAQ, more than 10% at least. Check we don't lose Micron." The excuse holds
# only while the NASDAQ-100 is 10%+ under its 250-session high (no storm bear), at the breaker and at the PCB stop; at the stop a close
# under it in a market fall that is not yet a crash gets one more session (Micron, 26 Mar 2026: the index was 9.7% under its high).
CANON_LANE = "Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed"
PREV_CANON_LANE = "Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt"      # the S&P test outside storm bears (17:13-19:15 MTY)
# … and since the sanity check of 1 Jan 2027 the leverage carries a limit per name: no levered name above 25% of the book
PREV_CANON_LEVER = "storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed"      # no limit per name
CANON_LEVER = PREV_CANON_LEVER + f"; no levered name above {int(gv.NAME_CAP * 100)}% of the book"
assert CANON_LEVER in NAME_CAP_LEVERS, "gc_leverage.NAME_CAP must be one of the tested caps"
# lane variants that also run under the leverage rules (the decided one and the V windows alone)
LEVERED_LANES = (CANON_LANE, PREV_CANON_LANE,
                 "Caution/Exit; lane; no cyclical entries while the complex is 10% under its high",
                 "Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%)")
# the unlevered configurations that also get an execution-delay curve (every trade one close later): a sanity check on timing
DELAY_CHECK = (CANON_LANE, "Caution/Exit")
LANE_LEVERS = ("storm, 2x in V windows", PREV_CANON_LEVER)
# cyclicals lane variants (exit-name keyed; all with the 5-day confirmation, monthly EW, storm breaker)
CYC_VARIANTS = {
    "Caution/Exit; cyclicals excluded": {"entry": "excluded"},
    "Caution/Exit; cyclicals: turn add-on": {"entry": "turn add-on"},
    "Caution/Exit; cyclicals: upcycle add-on": {"entry": "upcycle add-on"},
    "Caution/Exit; cyclicals: upcycle only": {"entry": "upcycle only"},
    "Caution/Exit; cyclicals: peak exit": {"peak_exit": True},
    "Caution/Exit; cyclicals: parabolic trail 1.8x/-12%": {"stop_k": 1.8, "stop_pct": 0.12, "mode": "trail"},
    "Caution/Exit; cyclicals: parabolic ema20 1.8x": {"stop_k": 1.8, "mode": "ema20", "n_closes": 2},
    "Caution/Exit; cyclicals: parabolic ema20 1.5x": {"stop_k": 1.5, "mode": "ema20", "n_closes": 2},
    "Caution/Exit; cyclicals: parabolic ema20 1.8x, 1 close": {"stop_k": 1.8, "mode": "ema20", "n_closes": 1},
    "Caution/Exit; cyclicals: parabolic chandelier 3 ATR 1.8x": {"stop_k": 1.8, "mode": "chandelier", "atr_mult": 3.0},
    "Caution/Exit; cyclicals: parabolic chandelier 4 ATR 1.8x": {"stop_k": 1.8, "mode": "chandelier", "atr_mult": 4.0},
    "Caution/Exit; cyclicals: parabolic SAR 1.8x": {"stop_k": 1.8, "mode": "sar"},
    "Caution/Exit; cyclicals: parabolic SAR 1.5x": {"stop_k": 1.5, "mode": "sar"},
    "Caution/Exit; all names: parabolic ema20 1.8x": {"stop_k": 1.8, "mode": "ema20", "n_closes": 2, "all_names": True},
    "Caution/Exit; all names: parabolic SAR 1.8x": {"stop_k": 1.8, "mode": "sar", "all_names": True},
    "Caution/Exit; cyclicals: upcycle add-on + ema20 1.8x": {"entry": "upcycle add-on", "stop_k": 1.8, "mode": "ema20", "n_closes": 2},
    "Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x": {"entry": "upcycle add-on", "stop_k": 1.8, "mode": "sar"},
    "Caution/Exit; cyclicals: upcycle add-on + chandelier 3 ATR 1.8x": {"entry": "upcycle add-on", "stop_k": 1.8, "mode": "chandelier", "atr_mult": 3.0},
    "Caution/Exit; cyclicals: upcycle only + ema20 1.8x": {"entry": "upcycle only", "stop_k": 1.8, "mode": "ema20", "n_closes": 2},
    "Caution/Exit; cyclicals: upcycle only + SAR 1.8x": {"entry": "upcycle only", "stop_k": 1.8, "mode": "sar"},
    "Caution/Exit; cyclicals: turn add-on + ema20 1.8x": {"entry": "turn add-on", "stop_k": 1.8, "mode": "ema20", "n_closes": 2},
    "Caution/Exit; cyclicals: upcycle add-on + peak exit + ema20 1.8x": {"entry": "upcycle add-on", "peak_exit": True, "stop_k": 1.8, "mode": "ema20", "n_closes": 2},
    # round 3 (1 Jan 2027): the parabolic stop on every name, the peak signature, concentration caps, later arming
    "Caution/Exit; cyclicals: upcycle add-on + all-names SAR 1.8x": {"entry": "upcycle add-on", "stop_k": 1.8, "mode": "sar", "all_names": True},
    "Caution/Exit; cyclicals: upcycle add-on + all-names ema20 1.8x": {"entry": "upcycle add-on", "stop_k": 1.8, "mode": "ema20", "n_closes": 2, "all_names": True},
    "Caution/Exit; cyclicals: upcycle add-on + peak exit + SAR 1.8x": {"entry": "upcycle add-on", "peak_exit": True, "stop_k": 1.8, "mode": "sar"},
    "Caution/Exit; cyclicals: upcycle add-on + peak exit + all-names SAR 1.8x": {"entry": "upcycle add-on", "peak_exit": True, "stop_k": 1.8, "mode": "sar", "all_names": True},
    "Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 4 per industry": {"entry": "upcycle add-on", "stop_k": 1.8, "mode": "sar", "cap_industry": 4},
    "Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 3 per industry": {"entry": "upcycle add-on", "stop_k": 1.8, "mode": "sar", "cap_industry": 3},
    "Caution/Exit; cyclicals: upcycle add-on + peak exit + SAR 1.8x + max 4 per industry": {"entry": "upcycle add-on", "peak_exit": True, "stop_k": 1.8, "mode": "sar", "cap_industry": 4},
    "Caution/Exit; cyclicals: upcycle add-on + SAR 2.0x": {"entry": "upcycle add-on", "stop_k": 2.0, "mode": "sar"},
    "Caution/Exit; cyclicals: upcycle add-on + SAR 1.5x": {"entry": "upcycle add-on", "stop_k": 1.5, "mode": "sar"},
    "Caution/Exit; cyclicals: turn add-on + SAR 1.8x": {"entry": "turn add-on", "stop_k": 1.8, "mode": "sar"},
    "Caution/Exit; cyclicals: upcycle add-on + all-names SAR 1.8x + max 4 per industry": {"entry": "upcycle add-on", "stop_k": 1.8, "mode": "sar", "all_names": True, "cap_industry": 4},
    # round 4 (Raul, 1 Jan 2027: "fine capping at max 7 on a 20–30 horizon"): the cap as a count 5 / 6 / 7 and as a share of the book
    "Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 5 per industry": {"entry": "upcycle add-on", "stop_k": 1.8, "mode": "sar", "cap_industry": 5},
    "Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 6 per industry": {"entry": "upcycle add-on", "stop_k": 1.8, "mode": "sar", "cap_industry": 6},
    "Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 7 per industry": {"entry": "upcycle add-on", "stop_k": 1.8, "mode": "sar", "cap_industry": 7},
    "Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 25% of book per industry": {"entry": "upcycle add-on", "stop_k": 1.8, "mode": "sar", "cap_share": 0.25},
    "Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 30% of book per industry": {"entry": "upcycle add-on", "stop_k": 1.8, "mode": "sar", "cap_share": 0.30},
    "Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 35% of book per industry": {"entry": "upcycle add-on", "stop_k": 1.8, "mode": "sar", "cap_share": 0.35},
    "Caution/Exit; max 4 per industry": {"cap_industry": 4},
    "Caution/Exit; max 30% of book per industry": {"cap_share": 0.30},
    # round 5 (Raul, 1 Jan 2027): the cap as "4 or 25% of the book, whichever is higher", and exits informed by the memory project's tape work
    "Caution/Exit; lane: upcycle + SAR 1.8x + cap max(4, 25%)": {"entry": "upcycle add-on", "stop_k": 1.8, "mode": "sar", "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle + trail -20% + cap max(4, 25%)": {"entry": "upcycle add-on", "stop_k": 1.8, "mode": "trail", "stop_pct": 0.20, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle + trail -20% idio / -30% macro + cap max(4, 25%)": {"entry": "upcycle add-on", "stop_k": 1.8, "mode": "trail_idio", "stop_pct": 0.20, "macro_pct": 0.30, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle + 20% under a 45-day-old 90-day high + cap max(4, 25%)": {"entry": "upcycle add-on", "stop_k": 1.8, "mode": "p5c", "stop_pct": 0.20, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle + SAR confirmed by 3 distribution days + cap max(4, 25%)": {"entry": "upcycle add-on", "stop_k": 1.8, "mode": "sar_dist", "dist_min": 3, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle + SAR confirmed by 2 distribution days + cap max(4, 25%)": {"entry": "upcycle add-on", "stop_k": 1.8, "mode": "sar_dist", "dist_min": 2, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle + slow SAR (AF max 0.10) + cap max(4, 25%)": {"entry": "upcycle add-on", "stop_k": 1.8, "mode": "sar", "af_max": 0.10, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle + SAR, re-entry on a new high + cap max(4, 25%)": {"entry": "upcycle add-on", "stop_k": 1.8, "mode": "sar", "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle + SAR 1.5x + cap max(4, 25%)": {"entry": "upcycle add-on", "stop_k": 1.5, "mode": "sar", "cap_industry": 4, "cap_share": 0.25},
    # round 6 (Raul, 10:09 MTY): "parabolic" defined as a multiple of the price 3 / 6 / 12 months ago, with the recommended lane
    "Caution/Exit; lane: upcycle + SAR armed at 2x in 6 months, re-entry + cap max(4, 25%)": {"entry": "upcycle add-on", "stop_k": 2.0, "arm": "m126", "mode": "sar", "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle + SAR armed at 2.5x in 6 months, re-entry + cap max(4, 25%)": {"entry": "upcycle add-on", "stop_k": 2.5, "arm": "m126", "mode": "sar", "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle + SAR armed at 3x in 6 months, re-entry + cap max(4, 25%)": {"entry": "upcycle add-on", "stop_k": 3.0, "arm": "m126", "mode": "sar", "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle + SAR armed at 4x in 6 months, re-entry + cap max(4, 25%)": {"entry": "upcycle add-on", "stop_k": 4.0, "arm": "m126", "mode": "sar", "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle + SAR armed at 3x in 12 months, re-entry + cap max(4, 25%)": {"entry": "upcycle add-on", "stop_k": 3.0, "arm": "m252", "mode": "sar", "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle + SAR armed at 1.6x in 3 months, re-entry + cap max(4, 25%)": {"entry": "upcycle add-on", "stop_k": 1.6, "arm": "m63", "mode": "sar", "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle + SAR 1.8x150d, re-entry + cap max(4, 25%)": {"entry": "upcycle add-on", "stop_k": 1.8, "arm": "x150", "mode": "sar", "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle + slow SAR 1.8x150d, re-entry + cap max(4, 25%)": {"entry": "upcycle add-on", "stop_k": 1.8, "arm": "x150", "mode": "sar", "af_max": 0.10, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25},
    # round 7: the proven-margin bar (20% kept WDC / STX / SNDK out), on the recommended lane
    "Caution/Exit; lane: upcycle (proven 15%) + SAR 1.8x150d, re-entry + cap max(4, 25%)": {"entry": "upcycle add-on", "proven": 0.15, "stop_k": 1.8, "arm": "x150", "mode": "sar", "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle (proven 10%) + SAR 1.8x150d, re-entry + cap max(4, 25%)": {"entry": "upcycle add-on", "proven": 0.10, "stop_k": 1.8, "arm": "x150", "mode": "sar", "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle (no proven bar) + SAR 1.8x150d, re-entry + cap max(4, 25%)": {"entry": "upcycle add-on", "proven": 0.0, "stop_k": 1.8, "arm": "x150", "mode": "sar", "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle (proven 15%) + slow SAR, re-entry + cap max(4, 25%)": {"entry": "upcycle add-on", "proven": 0.15, "stop_k": 1.8, "arm": "x150", "mode": "sar", "af_max": 0.10, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle (proven 15%) + trail -20% idio / -30% macro, re-entry + cap max(4, 25%)": {"entry": "upcycle add-on", "proven": 0.15, "stop_k": 1.8, "arm": "x150", "mode": "trail_idio", "stop_pct": 0.20, "macro_pct": 0.30, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25},
    # round 8: the gate without the peak-signature block, and the bare read for short histories
    "Caution/Exit; lane: upcycle (no peak block) + SAR, re-entry + cap max(4, 25%)": {"entry": "upcycle add-on", "proven": "nopeak", "stop_k": 1.8, "arm": "x150", "mode": "sar", "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle (no peak block, proven 15%) + SAR, re-entry + cap max(4, 25%)": {"entry": "upcycle add-on", "proven": "nopeak15", "stop_k": 1.8, "arm": "x150", "mode": "sar", "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle (bare read, 6+ quarters, no bars) + SAR, re-entry + cap max(4, 25%)": {"entry": "upcycle add-on", "proven": "raw", "stop_k": 1.8, "arm": "x150", "mode": "sar", "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR, re-entry + cap max(4, 25%)": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 1.8, "arm": "x150", "mode": "sar", "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR confirmed by 2 distribution days, re-entry + cap max(4, 25%)": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 1.8, "arm": "x150", "mode": "sar_dist", "dist_min": 2, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle (no peak block, proven 15%) + SAR confirmed by 2 distribution days, re-entry + cap max(4, 25%)": {"entry": "upcycle add-on", "proven": "nopeak15", "stop_k": 1.8, "arm": "x150", "mode": "sar_dist", "dist_min": 2, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25},
    # round 9 (Raul, 11:09 MTY): the memory project's Parabola Circuit Breaker as the lane's parabolic exit
    "Caution/Exit; lane: upcycle + PCB (brand 4x/6m near 3y high) + cap max(4, 25%)": {"entry": "upcycle add-on", "stop_k": 4.0, "arm": "pcb", "mode": "pcb", "pcb": PCB_CONFIG, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB + cap max(4, 25%)": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb", "mode": "pcb", "pcb": PCB_CONFIG, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle + PCB stop armed at 1.8x150d + cap max(4, 25%)": {"entry": "upcycle add-on", "stop_k": 1.8, "arm": "x150", "mode": "pcb", "pcb": PCB_CONFIG, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle + PCB stop armed at 3x/6m + cap max(4, 25%)": {"entry": "upcycle add-on", "stop_k": 3.0, "arm": "m126", "mode": "pcb", "pcb": PCB_CONFIG, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle + SAR armed at the PCB brand + cap max(4, 25%)": {"entry": "upcycle add-on", "stop_k": 4.0, "arm": "pcb", "mode": "sar", "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB stop armed at 1.8x150d + cap max(4, 25%)": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 1.8, "arm": "x150", "mode": "pcb", "pcb": PCB_CONFIG, "cap_industry": 4, "cap_share": 0.25},
    # round 9b: the PCB's give-back in a crowded crash — no market-shock excuse, a tighter floor, the fast speed sooner
    "Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB without the market-shock excuse + cap max(4, 25%)": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb", "mode": "pcb", "pcb": {**PCB_CONFIG, "excuse_market_shock": False}, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB, floor 25% under the high + cap max(4, 25%)": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb", "mode": "pcb", "pcb": {**PCB_CONFIG, "floor_from_high": 0.25}, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB, fast speed 0.15 once doubled + cap max(4, 25%)": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb", "mode": "pcb", "pcb": {**PCB_CONFIG, "doubled_speed": 0.15}, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB armed at 3x/6m near 3y high + cap max(4, 25%)": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 3.0, "arm": "pcb", "mode": "pcb", "pcb": PCB_CONFIG, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR 1.8x150d, re-entry + cap max(4, 25%) [ref]": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 1.8, "arm": "x150", "mode": "sar", "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25},
    # round 10 (Raul, 12:27 MTY): the PCB read on the stock's own tape (local currency), March 2026 excused as exogenous, buy back once it climbs again
    "Caution/Exit; lane: upcycle (bare read) + PCB on the local tape + cap max(4, 25%)": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local"}, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock re-entry + cap max(4, 25%)": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%)": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: upcycle (bare read) + PCB (USD tape), shock re-entry + cap max(4, 25%)": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb", "mode": "pcb", "pcb": {**PCB_CONFIG, "reenter_after_shock": True}, "cap_industry": 4, "cap_share": 0.25},
    # round 11 (Raul, 12:48 MTY, Samsung's exit): the cyclicals that never brand get a tighter breaker than Caution/Exit
    "Caution/Exit; lane: PCB local, shock re-entry; cyclicals: or TCB L3 + cap max(4, 25%)": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "cyc_exit": "tcb3", "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: PCB local, shock re-entry; cyclicals: or TCB L2 + cap max(4, 25%)": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "cyc_exit": "tcb2", "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: PCB local, shock re-entry; cyclicals: or -20% from the 250-day high + cap max(4, 25%)": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "cyc_exit": "trail20", "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit; lane: PCB local, shock re-entry; cyclicals: or -25% from the 250-day high + cap max(4, 25%)": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "cyc_exit": "trail25", "cap_industry": 4, "cap_share": 0.25},
    "Caution/Exit or TCB L3; lane: PCB local, shock re-entry + cap max(4, 25%)": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "all_exit": "tcb3", "cap_industry": 4, "cap_share": 0.25},
    # round 12 (the drawdown): the June 2026 book was 16 of 23 names in the semis complex — a complex cap, and an intra-month trim
    "Caution/Exit; lane PCB local + re-entries; complex cap 50%": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_complex": 0.50, "cap_complex_min": 4},
    "Caution/Exit; lane PCB local + re-entries; complex cap 40%": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_complex": 0.40, "cap_complex_min": 4},
    "Caution/Exit; lane PCB local + re-entries; complex cap 30%": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_complex": 0.30, "cap_complex_min": 4},
    "Caution/Exit; lane PCB local + re-entries + cap max(4, 25%); trim any name at 2x its share": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "trim_mult": 2.0},
    "Caution/Exit; lane PCB local + re-entries + cap max(4, 25%); trim any name at 1.5x its share": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "trim_mult": 1.5},
    "Caution/Exit; lane PCB local + re-entries + cap max(4, 25%); trim cyclicals at 2x their share": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "trim_mult": 2.0, "trim_scope": "cyclicals"},
    "Caution/Exit; lane PCB local + re-entries; complex cap 40% + trim any name at 2x its share": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_complex": 0.40, "cap_complex_min": 4, "trim_mult": 2.0},
    # and the canon itself under the complex cap (no lane), for the attribution
    "Caution/Exit; complex cap 40% (no lane)": {"entry": "none", "cap_complex": 0.40, "cap_complex_min": 4},
    "Caution/Exit; trim any name at 2x its share (no lane)": {"entry": "none", "stop_k": None, "trim_mult": 2.0},
    # round 13: who made the worst drawdown — per name and industry (dd_attribution_*.md)
    "Caution/Exit [attributed]": {"entry": "none", "attrib": "canon"},
    "Caution/Exit; complex cap 40% (no lane) [attributed]": {"entry": "none", "cap_complex": 0.40, "cap_complex_min": 4, "attrib": "canon complex cap 40"},
    "Caution/Exit; lane PCB local + re-entries + cap max(4, 25%) [attributed]": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "attrib": "lane"},
    "Caution/Exit; lane PCB local + re-entries; complex cap 40% [attributed]": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_complex": 0.40, "cap_complex_min": 4, "attrib": "lane complex cap 40"},
    "Caution/Exit; lane PCB local + re-entries; complex cap 30% [attributed]": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_complex": 0.30, "cap_complex_min": 4, "attrib": "lane complex cap 30"},
    # round 14: the drawdown is the up-cycle gate feeding 27 semis names into a falling complex (dd_attribution) — a complex-level breaker on entries
    "Caution/Exit; lane; no lane entries while the complex is 10% under its high": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "lane", "rule": "dd10"}},
    "Caution/Exit; lane; no lane entries while the complex is 15% under its high": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "lane", "rule": "dd15"}},
    "Caution/Exit; lane; no lane entries while the complex is 20% under its high": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "lane", "rule": "dd20"}},
    "Caution/Exit; lane; no lane entries while the complex is under its 150-day": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "lane", "rule": "ma150"}},
    "Caution/Exit; lane; no cyclical entries while the complex is 10% under its high": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd10"}, "attrib": "lane cx all dd10"},
    "Caution/Exit; lane; no cyclical entries while the complex is 15% under its high": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd15"}, "attrib": "lane cx all dd15"},
    "Caution/Exit; lane; no cyclical entries while the complex is 20% under its high": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd20"}},
    "Caution/Exit; lane; no cyclical entries while the complex is 25% under its high": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd25"}},
    "Caution/Exit; lane; no cyclical entries while the complex is under its 150-day": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "ma150"}, "attrib": "lane cx all ma150"},
    "Caution/Exit; lane; no cyclical entries while the complex is 15% under its high and under its 150-day": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd15_or_ma150"}},
    "Caution/Exit; lane; no cyclical entries for 126 sessions after 2 PCB exits in 20 sessions": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "pcb_lock": {"n": 2, "window": 20, "days": 126}, "attrib": "lane pcb lock 126"},
    "Caution/Exit; lane; no cyclical entries for 252 sessions after 2 PCB exits in 20 sessions": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "pcb_lock": {"n": 2, "window": 20, "days": 252}},
    "Caution/Exit; no cyclical entries while the complex is 15% under its high (no lane)": {"entry": "none", "cx_block": {"scope": "all", "rule": "dd15"}, "attrib": "canon cx all dd15"},
    "Caution/Exit; no cyclical entries while the complex is under its 150-day (no lane)": {"entry": "none", "cx_block": {"scope": "all", "rule": "ma150"}},
    # round 15: the breaker's threshold (8 / 12%), and the breaker with the whole complex capped (the canon alone with a 40% complex cap was -28.7%)
    "Caution/Exit; lane; no cyclical entries while the complex is 8% under its high": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd8"}},
    "Caution/Exit; lane; no cyclical entries while the complex is 12% under its high": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd12"}},
    "Caution/Exit; lane; complex breaker 10% + complex cap 50%": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cx_block": {"scope": "all", "rule": "dd10"}, "cap_complex": 0.50, "cap_complex_min": 4},
    "Caution/Exit; lane; complex breaker 10% + complex cap 40%": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cx_block": {"scope": "all", "rule": "dd10"}, "cap_complex": 0.40, "cap_complex_min": 4, "attrib": "lane cx10 cap40"},
    "Caution/Exit; lane; complex breaker 10% + complex cap 30%": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cx_block": {"scope": "all", "rule": "dd10"}, "cap_complex": 0.30, "cap_complex_min": 4},
    "Caution/Exit; lane; complex breaker 10% + complex cap 25%": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cx_block": {"scope": "all", "rule": "dd10"}, "cap_complex": 0.25, "cap_complex_min": 4},
    "Caution/Exit; lane; PCB lock 126 + complex cap 40%": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "pcb_lock": {"n": 2, "window": 20, "days": 126}, "cap_complex": 0.40, "cap_complex_min": 4},
    "Caution/Exit; lane; complex breaker 15% + complex cap 40%": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cx_block": {"scope": "all", "rule": "dd15"}, "cap_complex": 0.40, "cap_complex_min": 4},
    "Caution/Exit; lane; complex breaker 10% + PCB lock 126": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd10"}, "pcb_lock": {"n": 2, "window": 20, "days": 126}},
    "Caution/Exit; complex breaker 10% + complex cap 40% (no lane)": {"entry": "none", "cx_block": {"scope": "all", "rule": "dd10"}, "cap_complex": 0.40, "cap_complex_min": 4},
    "Caution/Exit; no cyclical entries while the complex is 10% under its high (no lane)": {"entry": "none", "cx_block": {"scope": "all", "rule": "dd10"}},
    # round 16: the breaker also tightens the leash on the cyclicals already held (branded names keep the PCB)
    "Caution/Exit; lane; complex breaker 10%: no entries, held cyclicals out on the first Caution day": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd10"}, "cx_exit": {"rule": "dd10", "mode": "caution1"}},
    "Caution/Exit; lane; complex breaker 10%: no entries, held cyclicals out below the 50-day": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd10"}, "cx_exit": {"rule": "dd10", "mode": "sma50"}, "attrib": "lane cx10 sma50"},
    "Caution/Exit; lane; complex breaker 10%: no entries, held cyclicals out below the 20-day EMA": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd10"}, "cx_exit": {"rule": "dd10", "mode": "ema20"}},
    "Caution/Exit; lane; complex breaker 10%: no entries, held cyclicals out 15% under their high": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd10"}, "cx_exit": {"rule": "dd10", "mode": "trail15"}},
    "Caution/Exit; lane; complex breaker 10%: no entries, all cyclicals sold": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd10"}, "cx_exit": {"rule": "dd10", "mode": "flat"}},
    "Caution/Exit; lane; complex breaker 15%: no entries, held cyclicals out below the 50-day": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd15"}, "cx_exit": {"rule": "dd15", "mode": "sma50"}},
    "Caution/Exit; lane; complex breaker 15%: no entries, all cyclicals sold": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd15"}, "cx_exit": {"rule": "dd15", "mode": "flat"}},
    "Caution/Exit; lane; complex breaker 12%: no entries, held cyclicals out below the 50-day": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd12"}, "cx_exit": {"rule": "dd12", "mode": "sma50"}},
    "Caution/Exit; lane; complex breaker 8%: no entries, held cyclicals out below the 50-day": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd8"}, "cx_exit": {"rule": "dd8", "mode": "sma50"}},
    "Caution/Exit; complex breaker 10%: no entries, held cyclicals out below the 50-day (no lane)": {"entry": "none", "cx_block": {"scope": "all", "rule": "dd10"}, "cx_exit": {"rule": "dd10", "mode": "sma50"}},
    # round 17 (the leash sold SK Hynix / Micron in the March 2026 shock and Seagate in Nov 2025): branded names exempt, market shocks excused, persistence
    "Caution/Exit; lane; breaker 10%: block + leash (50-day), branded exempt": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd10"}, "leash": {"rule": "dd10", "mode": "sma50"}},
    "Caution/Exit; lane; breaker 10% ex shocks: block only": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd10x"}, "attrib": "lane cx10x block"},
    "Caution/Exit; lane; breaker 10% ex shocks: block + leash (50-day), branded exempt": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd10x"}, "leash": {"rule": "dd10x", "mode": "sma50"}, "attrib": "lane cx10x leash"},
    # Raul, 1 Jan 2027 17:13 MTY: the excuse is for exogenous (V-shape) cases, not bear cases — the market test counts only outside storm bears
    "Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True, "excuse": "exo"}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd10e"}, "leash": {"rule": "dd10e", "mode": "sma50"}, "attrib": "lane cx10e leash"},
    "Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt; PCB excuse on every market fall": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd10e"}, "leash": {"rule": "dd10e", "mode": "sma50"}},
    "Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt; PCB without excuse": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True, "excuse_market_shock": False}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd10e"}, "leash": {"rule": "dd10e", "mode": "sma50"}},
    "Caution/Exit; lane; breaker 10% ex falls outside the storm latch: block + leash (50-day), branded exempt": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True, "excuse": "latch"}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd10l"}, "leash": {"rule": "dd10l", "mode": "sma50"}},
    "Caution/Exit; lane; breaker 8% ex exogenous falls: block + leash (50-day), branded exempt": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True, "excuse": "exo"}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd8e"}, "leash": {"rule": "dd8e", "mode": "sma50"}},
    "Caution/Exit; lane; breaker 12% ex exogenous falls: block + leash (50-day), branded exempt": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True, "excuse": "exo"}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd12e"}, "leash": {"rule": "dd12e", "mode": "sma50"}},
    "Caution/Exit; lane; breaker 10% ex exogenous falls: block only": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True, "excuse": "exo"}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd10e"}},
    "Caution/Exit; lane; breaker 10%: block + leash after 10 sessions, branded exempt": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd10"}, "leash": {"rule": "dd10", "mode": "sma50", "after": 10}},
    "Caution/Exit; lane; breaker 10% ex shocks: block + leash after 10 sessions, branded exempt": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd10x"}, "leash": {"rule": "dd10x", "mode": "sma50", "after": 10}, "attrib": "lane cx10x leash10"},
    "Caution/Exit; lane; breaker 10% ex shocks: block + leash after 5 sessions, branded exempt": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd10x"}, "leash": {"rule": "dd10x", "mode": "sma50", "after": 5}},
    "Caution/Exit; lane; breaker 10% ex shocks: block + leash after 20 sessions, branded exempt": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd10x"}, "leash": {"rule": "dd10x", "mode": "sma50", "after": 20}},
    "Caution/Exit; lane; breaker 10% ex shocks: block + first-Caution leash after 10 sessions, branded exempt": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd10x"}, "leash": {"rule": "dd10x", "mode": "caution1", "after": 10}},
    "Caution/Exit; lane; breaker 10% ex shocks: block + leash after 10 sessions, branded too": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd10x"}, "leash": {"rule": "dd10x", "mode": "sma50", "after": 10, "exempt_branded": False}},
    "Caution/Exit; lane; breaker 8% ex shocks: block + leash after 10 sessions, branded exempt": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd8x"}, "leash": {"rule": "dd8x", "mode": "sma50", "after": 10}},
    "Caution/Exit; lane; breaker 12% ex shocks: block + leash after 10 sessions, branded exempt": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd12x"}, "leash": {"rule": "dd12x", "mode": "sma50", "after": 10}},
    "Caution/Exit; lane; breaker 15% ex shocks: block + leash after 10 sessions, branded exempt": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd15x"}, "leash": {"rule": "dd15x", "mode": "sma50", "after": 10}},
    "Caution/Exit; lane; breaker 8% ex shocks: block only": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd8x"}},
    "Caution/Exit; lane; breaker 12% ex shocks: block only": {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True}, "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25, "cx_block": {"scope": "all", "rule": "dd12x"}},
}


# Raul, 1 Jan 2027 (19:15 MTY): "narrow to real crashes of the NASDAQ, more than 10% at least. Check we don't lose Micron."
# The excuse holds only in a real crash: the NASDAQ-100 at least X% under its 250-session closing high (today or yesterday) and no
# storm bear. Excuse keys: cr<X>. Rules dd10c<X> = the complex breaker's latch with that excuse. "grace" = a close under the stop in a
# market fall that is not (yet) a real crash gets N sessions: sold at the end of them unless the crash is confirmed by then or the
# close is back above the stop (Micron, 26 Mar 2026: the NASDAQ-100 was 9.7% under its high; 11.4% the next day).
CRASH_LEVELS = (6, 7, 8, 9, 10, 12, 15)


def _crash_lane(c: int, grace: int = 0, pcb_excuse: Optional[str] = None, rule: Optional[str] = None) -> Dict[str, object]:
    pcb = {**PCB_CONFIG, "tape": "local", "reenter_after_shock": True, "excuse": pcb_excuse or f"cr{c}"}
    if grace:
        pcb["grace"] = int(grace)
    r = rule or f"dd10c{c}"
    return {"entry": "upcycle add-on", "proven": "raw15", "stop_k": 4.0, "arm": "pcb_local", "mode": "pcb", "pcb": pcb,
            "reenter_on_new_high": True, "cap_industry": 4, "cap_share": 0.25,
            "cx_block": {"scope": "all", "rule": r}, "leash": {"rule": r, "mode": "sma50"}}


def crash_lane_name(c: int, grace: int = 0) -> str:
    return (f"Caution/Exit; lane; breaker 10% ex NASDAQ crashes {c}%: block + leash (50-day), branded exempt"
            + (f"; {grace}-session grace before a crash is confirmed" if grace else ""))


for _c in CRASH_LEVELS:
    CYC_VARIANTS[crash_lane_name(_c)] = _crash_lane(_c)
for _c, _g in ((10, 1), (10, 2), (12, 1), (15, 1)):
    CYC_VARIANTS[crash_lane_name(_c, _g)] = _crash_lane(_c, grace=_g)
# which half matters: the narrow excuse at the PCB only (breaker as in the canon), and at the breaker only (PCB as in the canon)
CYC_VARIANTS["Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt; PCB excuse in NASDAQ crashes 10% only"] = _crash_lane(10, rule="dd10e")
CYC_VARIANTS["Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt; PCB excuse in NASDAQ crashes 10% only, 1-session grace"] = _crash_lane(10, grace=1, rule="dd10e")
CYC_VARIANTS["Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt; PCB excuse in NASDAQ crashes 8% only"] = _crash_lane(8, rule="dd10e")
CYC_VARIANTS["Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; PCB excuse on exogenous falls"] = _crash_lane(10, pcb_excuse="exo")
# candidates that also run under the leverage rules and one close later
assert CANON_LANE == crash_lane_name(10, 1), "the canon lane is the 10% crash excuse with one session of grace"
try:                                       # the live lane (gc_lane.py) must run the excuse the canon tests
    import gc_lane as _gl
    assert abs(_gl.CRASH["depth"] - 0.10) < 1e-12 and _gl.CRASH["high_window"] == 250 and _gl.GRACE_SESSIONS == int(CYC_VARIANTS[CANON_LANE]["pcb"].get("grace", 0)), \
        "gc_lane's crash excuse (CRASH, GRACE_SESSIONS) differs from the canon lane's"
except ImportError:
    pass
CYC_VARIANTS[CANON_LANE]["attrib"] = "lane crash10 grace"
CRASH_CANDIDATES = (crash_lane_name(8), crash_lane_name(10), "Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt; PCB excuse in NASDAQ crashes 10% only, 1-session grace")
# one-session flickers of the breaker (22 Apr 2024, 21 Nov 2025, 2 Jul 2026) sell unbranded cyclicals that are then not bought back:
# the canon with a leash that only sells from the breaker's Nth consecutive session on (the entry block does not wait)
LEASH_WAIT_CANDIDATES = []
for _n in (2, 3, 5):
    _v = _crash_lane(10, grace=1)
    _v["leash"] = {**_v["leash"], "after": _n}
    _nm = crash_lane_name(10, 1) + f"; leash-wait {_n} sessions"
    CYC_VARIANTS[_nm] = _v
    LEASH_WAIT_CANDIDATES.append(_nm)
CRASH_CANDIDATES = CRASH_CANDIDATES + tuple(LEASH_WAIT_CANDIDATES)
# Raul, 1 Jan 2027 (21:43 MTY): "if we need to make the cycle a little bit more lenient to make sure that we don't sell them, then just
# do that. But tell me what you propose." Other ways to keep the names the one-session flicker sold, next to the leash-wait:
#   spare  — the leash never sells a cyclical whose up-cycle gate is open (the cycle is up: hold it)
#   re-buy — what the leash sold is bought back once the breaker is off, the close is above the 50-day and the buy state still holds
#   12% / 15% — a deeper breaker threshold (the Nov 2025 dip took the cyclical index to -10.4%)
FLICKER_CANDIDATES = []
def _flicker(suffix: str, leash_extra: Optional[Dict[str, object]] = None, rule: Optional[str] = None, name: Optional[str] = None) -> None:
    v = _crash_lane(10, grace=1, rule=rule)
    if leash_extra:
        v["leash"] = {**v["leash"], **leash_extra}
    nm = name or (crash_lane_name(10, 1) + suffix)
    CYC_VARIANTS[nm] = v
    FLICKER_CANDIDATES.append(nm)
_flicker("; leash spares open gates", {"spare_gate": True})
_flicker("; leash re-buy", {"rebuy": True})
_flicker("; leash-wait 2 sessions + re-buy", {"after": 2, "rebuy": True})
for _t in (12, 15):
    _flicker("", rule=f"dd{_t}c10", name=crash_lane_name(10, 1).replace("breaker 10% ex", f"breaker {_t}% ex"))
CRASH_CANDIDATES = CRASH_CANDIDATES + tuple(FLICKER_CANDIDATES)
# Raul, 1 Jan 2027 (23:53 MTY): "10% is too shallow … their ATR is likely a lot higher. Don't want to limit it by holding an extra
# day but by tolerating lower lows … a special circuit breaker … I would have thought we tolerate even a 25% drop, at least. Do the
# numbers and suggest the number." More room for a cyclical on the way up (names carry "room:" so one filter token selects them):
#   basket  — the basket still blocks buys at 10%, but sells only once it is X% under its high (then: first close under the 50-day)
#   both    — buys and sales both at a basket level of X%
#   share   — with the basket 10% down, a share is sold when it closes X% under its own 250-session high (instead of under its 50-day)
#   50d+X   — … when it is under its 50-day AND X% under its own high
#   ATR     — … when it closes k ATRs (14 sessions) under its own high
#   always  — no basket condition for the sale: the share's own stop (X% or k ATRs under its high) is always on; the basket only blocks buys
ROOM_CANDIDATES: List[str] = []


def _room(suffix: str, leash_extra: Optional[Dict[str, object]] = None, rule: Optional[str] = None) -> None:
    v = _crash_lane(10, grace=1, rule=rule)
    if leash_extra:
        v["leash"] = {**v["leash"], **leash_extra}
    nm = crash_lane_name(10, 1) + "; room: " + suffix
    CYC_VARIANTS[nm] = v
    ROOM_CANDIDATES.append(nm)


_v0 = _crash_lane(10, grace=1)                      # reference: the basket only blocks buys, it never sells (the normal exit and the PCB do)
_v0.pop("leash")
CYC_VARIANTS[crash_lane_name(10, 1) + "; room: the brake only blocks buys"] = _v0
ROOM_CANDIDATES.append(crash_lane_name(10, 1) + "; room: the brake only blocks buys")
for _x in (15, 20, 25, 30):
    _room(f"sells only once the basket is {_x}% down", {"rule": f"dd{_x}c10"})
for _x in (20, 25):
    _room(f"basket brake at {_x}% for buys and sales", rule=f"dd{_x}c10")
for _x in (15, 20, 25, 30):
    _room(f"sells a share {_x}% under its high", {"mode": "dd", "dd": _x / 100.0})
for _x in (15, 20, 25):
    _room(f"sells a share under its 50-day and {_x}% under its high", {"mode": "sma50+dd", "dd": _x / 100.0})
for _k in (4, 5, 6, 8):
    _room(f"sells a share {_k} ATR under its high", {"mode": "atr", "atr_k": float(_k)})
for _x in (25, 30):
    _room(f"always-on stop {_x}% under its high", {"mode": "dd", "dd": _x / 100.0, "always": True})
for _k in (5, 6, 8):
    _room(f"always-on stop {_k} ATR under its high", {"mode": "atr", "atr_k": float(_k), "always": True})
CRASH_CANDIDATES = CRASH_CANDIDATES + tuple(ROOM_CANDIDATES)
# Raul, 2 Jan 2027 (00:58 MTY): "If it's a single stock that is breaking … a TCB tuned for cyclicals, so we may give it up to a 25%
# drop. If it's collective … we measure the basket; 10% is way too restrictive, I would say 15% — but then what?" Two layers
# (names carry "tier:"): a single-share breaker that is always on (the close X% under the share's own 250-session high), and the
# basket's alarm at B% with what it does once on — the first close under the 50-day, a tighter share stop, or every unbranded
# cyclical out at once. New cyclical buys stay blocked from a basket level of 10% unless the name says otherwise.
TIER_CANDIDATES: List[str] = []


def _tier(suffix: str, leash_extra: Dict[str, object], rule: Optional[str] = None) -> None:
    v = _crash_lane(10, grace=1, rule=rule)
    v["leash"] = {**v["leash"], **leash_extra}
    nm = crash_lane_name(10, 1) + "; tier: " + suffix
    CYC_VARIANTS[nm] = v
    TIER_CANDIDATES.append(nm)


for _b in (12, 15, 20):
    _tier(f"share 25% | basket {_b}% then under its 50-day", {"rule": f"dd{_b}c10", "also_dd": 0.25})
_tier("share 30% | basket 15% then under its 50-day", {"rule": "dd15c10", "also_dd": 0.30})
_tier("share 20% | basket 15% then under its 50-day", {"rule": "dd15c10", "also_dd": 0.20})
_tier("share 25% | basket 15% then all out", {"rule": "dd15c10", "mode": "all", "also_dd": 0.25})
_tier("share 25% | basket 15% then 15% under its high", {"rule": "dd15c10", "mode": "dd", "dd": 0.15, "also_dd": 0.25})
_tier("share 25% | basket 15% then 20% under its high", {"rule": "dd15c10", "mode": "dd", "dd": 0.20, "also_dd": 0.25})
_tier("share 25% | basket 15% for buys and sales, then under its 50-day", {"also_dd": 0.25}, rule="dd15c10")
_tier("share 25% | basket 10% then under its 50-day", {"also_dd": 0.25})
_tier("no share stop | basket 15% then all out", {"rule": "dd15c10", "mode": "all"})
_tier("share 25% | basket 20% then all out", {"rule": "dd20c10", "mode": "all", "also_dd": 0.25})
CRASH_CANDIDATES = CRASH_CANDIDATES + tuple(TIER_CANDIDATES)
# beat entries: the canon plus "bought on the first sessions after a report whose EPS beat the estimate by X% (revenue at or above
# its own estimate), if the name is on the list and in a buy state that day" — no five-session wait for those
BEAT_ENTRY_CANDIDATES = []
for _thr, _win in ((0.15, 5), (0.05, 5), (0.15, 20)):
    _v = _crash_lane(10, grace=1)
    _v["beat_entry"] = (_thr, _win)
    _nm = crash_lane_name(10, 1) + f"; beat entry {int(_thr * 100)}% within {_win} sessions"
    CYC_VARIANTS[_nm] = _v
    BEAT_ENTRY_CANDIDATES.append(_nm)
CRASH_CANDIDATES = CRASH_CANDIDATES + tuple(BEAT_ENTRY_CANDIDATES)
DELAY_CHECK = DELAY_CHECK + tuple(x for x in CRASH_CANDIDATES if x not in DELAY_CHECK)


# exact names for the lane filter (--cyc-filter / --lane-extra): a token that starts with "=" selects one variant, not every name
# that contains it
CYC_EXACT = {"=canon": CANON_LANE, "=wait2": CANON_LANE + "; leash-wait 2 sessions",
             "=share20": CANON_LANE + "; room: sells a share 20% under its high", "=share25": CANON_LANE + "; room: sells a share 25% under its high",
             "=basket15": CANON_LANE + "; room: sells only once the basket is 15% down", "=basket20": CANON_LANE + "; room: sells only once the basket is 20% down",
             "=t25b15": CANON_LANE + "; tier: share 25% | basket 15% then under its 50-day", "=t25b15all": CANON_LANE + "; tier: share 25% | basket 15% then all out",
             "=t25b12": CANON_LANE + "; tier: share 25% | basket 12% then under its 50-day", "=t25b20": CANON_LANE + "; tier: share 25% | basket 20% then under its 50-day",
             "=t25b10": CANON_LANE + "; tier: share 25% | basket 10% then under its 50-day"}


def _cyc_match(name: str, tokens: List[str]) -> bool:
    return any((name == CYC_EXACT[f_]) if f_ in CYC_EXACT else (f_ in name) for f_ in tokens)


# Raul, 1 Jan 2027 (21:43 MTY): "when they beat expectations, normally they tend to go up … have a look". The direct test in the
# rule: a listed name that has just reported a beat is bought at once if it is in a buy state, without waiting five sessions.
# ticker -> [(report day, EPS surprise, revenue at or above its estimate)]; filled by main() from the quarter records.
EARN_EVENTS: Dict[str, List[Tuple[pd.Timestamp, float, bool]]] = {}


def earnings_events(quarters: Dict[str, List[Dict[str, Any]]]) -> Dict[str, List[Tuple[pd.Timestamp, float, bool]]]:
    out: Dict[str, List[Tuple[pd.Timestamp, float, bool]]] = {}
    for t, qs in quarters.items():
        ev = []
        for q in qs:
            d, e, a = q.get("report_date"), q.get("eps_estimate"), q.get("eps_actual")
            if d is None or e is None or a is None or abs(e) <= 0.005:
                continue
            s_ = float((a - e) / abs(e))
            if abs(s_) >= 3.0:                                  # a unit or currency mismatch, not a surprise (as gc_score.beat_flags)
                continue
            re_, ra = q.get("revenue_estimate"), (q.get("revenue_actual") or q.get("revenue"))
            rev_ok = True if (re_ is None or ra is None or re_ <= 0) else bool(ra >= re_)
            ev.append((pd.Timestamp(d), s_, rev_ok))
        if ev:
            out[t] = ev
    return out


def _list_profile(core: pd.DataFrame, mm: np.ndarray, spec: str, S: np.ndarray, dcodes: np.ndarray, extra_cols: Dict[str, Optional[np.ndarray]]) -> None:
    """How a list looks through time: its size per year (average / smallest / largest month-end), how many of its names are
    outside today's universe and from where, the names at the last month-end, and — for a fixed bar — the bar's value and what a
    company at the bar looks like (medians of the reference universe's rows near it). Names, our own score and aggregates only."""
    d = pd.DataFrame({"date": pd.to_datetime(core["date"].values), "ticker": core["ticker"].values, "on": np.asarray(mm, dtype=bool)})
    ref = selection.ref_mask(extra_cols, len(d))
    d["ref"] = ref
    d["region"] = [("today" if r_ else INTL_REGION_CODES.get(intl_region_code(t_), "US listing")) for t_, r_ in zip(d["ticker"], d["ref"])]
    A_ok = np.isfinite(S)
    a_val = selection.metric_values("A", np.where(A_ok, S, 0.0), A_ok, dcodes, extra_cols)
    d["A"] = a_val
    on = d[d["on"]]
    per = on.groupby("date").agg(n=("ticker", "size"), n_other=("ref", lambda x: int((~x).sum())))
    per = per.reindex(sorted(d["date"].unique()), fill_value=0)
    yr = per.groupby(per.index.year).agg(average=("n", "mean"), smallest=("n", "min"), largest=("n", "max"), outside_today=("n_other", "mean"))
    slug = selection.slug(spec)
    lines = [f"# The list through time — `{spec}`\n",
             f"Month-ends {per.index.min().date()} → {per.index.max().date()}: average {per['n'].mean():.1f} names, smallest {int(per['n'].min())}, largest {int(per['n'].max())}; "
             f"month-ends with fewer than 15 names {int((per['n'] < 15).sum())} of {len(per)}, with more than 30 names {int((per['n'] > 30).sum())}; "
             f"names from outside today's universe {per['n_other'].mean():.1f} on average.\n"]
    r_ = selection.parse(spec)
    for (metric, pv), mode, alt_ in zip(r_["stages"], r_.get("modes", []), r_.get("alts", []) or [None] * len(r_["stages"])):
        if mode == "b" and metric in ("A", "D"):
            m_val = a_val if metric == "A" else selection.metric_values("D", np.where(A_ok, S, 0.0), A_ok, dcodes, extra_cols)
            sfx = "" if metric == "A" else "_usd"
            for who, pv_ in (("today's names", pv),) + ((("names outside today's universe", alt_),) if alt_ is not None else ()):
                thr = selection.bar_value(m_val, ref, pv_)
                near = ref & np.isfinite(m_val) & (np.abs(m_val - thr) <= 2.5)
                def med(cn, mult=1.0):
                    v = extra_cols.get(cn + sfx)
                    return float(np.nanmedian(np.asarray(v, dtype=float)[near]) * mult) if (v is not None and near.any()) else float("nan")
                share_ref = float((ref & np.isfinite(m_val) & (m_val >= thr)).sum() / max(1, (ref & np.isfinite(m_val)).sum()))
                by_year = pd.Series((m_val >= thr) & ref & np.isfinite(m_val)).groupby(d["date"].dt.year.values).sum() / pd.Series(ref & np.isfinite(m_val)).groupby(d["date"].dt.year.values).sum()
                lines.append(f"**Bar {metric}b{pv_:g} ({who}): growth score ≥ {thr:.1f} (of 100){', revenue in US dollars' if sfx else ''}.** A company at the bar (medians of today's-universe rows within 2.5 points of it, "
                             f"{int(near.sum())} company-months): revenue growth latest quarter {med('g_q', 100):.0f}%, trailing year {med('g_ttm', 100):.0f}%, three-year rate {med('g_3y', 100):.0f}% a year, "
                             f"{med('share15_8q', 8):.1f} of the last 8 quarters at 15%+, {med('consistency_8q', 8):.1f} of 8 growing. "
                             f"Cleared by {share_ref:.1%} of today's-universe company-months; by year, lowest {by_year.min():.1%} ({int(by_year.idxmin())}), highest {by_year.max():.1%} ({int(by_year.idxmax())}).\n")
                print(f"[list] {spec}: bar {metric}b{pv_:g} ({who}) = {thr:.1f}; at the bar: latest quarter {med('g_q', 100):.0f}%, trailing year {med('g_ttm', 100):.0f}%, 3-year {med('g_3y', 100):.0f}%, {med('share15_8q', 8):.1f}/8 quarters 15%+")
    lines.append("| Year | Average | Smallest | Largest | From outside today's universe (average) |\n|---|---|---|---|---|")
    for y_, r in yr.iterrows():
        lines.append(f"| {int(y_)} | {r['average']:.1f} | {int(r['smallest'])} | {int(r['largest'])} | {r['outside_today']:.1f} |")
    reg = on[~on["ref"]].groupby("region").agg(names=("ticker", "nunique"), name_months=("ticker", "size"))
    if len(reg):
        lines.append("\n**Names from outside today's universe that were on the list, by region:**\n\n| Region | Names | Name-months |\n|---|---|---|")
        for k_, r in reg.sort_values("name_months", ascending=False).iterrows():
            lines.append(f"| {k_} | {int(r['names'])} | {int(r['name_months'])} |")
        top = on[~on["ref"]].groupby("ticker").agg(months=("date", "size"), first=("date", "min"), last=("date", "max"), region=("region", "first")).sort_values("months", ascending=False).head(40)
        lines.append("\n**The 40 that stayed longest:** " + "; ".join(f"{t_} ({r['region']}, {int(r['months'])} months, {r['first']:%b %Y}–{r['last']:%b %Y})" for t_, r in top.iterrows()))
    last = on[on["date"] == per.index.max()].sort_values("A", ascending=False)
    lines.append(f"\n**On the list at {per.index.max().date()} ({len(last)} names, growth score in brackets):** " + ", ".join(f"{t_} ({a_:.0f}{'' if r_ref else ', ' + rg})" for t_, a_, r_ref, rg in zip(last["ticker"], last["A"], last["ref"], last["region"])))
    (RESULTS / f"list_profile_{slug}.md").write_text("\n".join(lines) + "\n")
    per.assign(year=per.index.year).to_csv(RESULTS / f"list_size_{slug}.csv")
    print(f"[list] {spec}: average {per['n'].mean():.1f} names (smallest {int(per['n'].min())}, largest {int(per['n'].max())}); outside today's universe {per['n_other'].mean():.1f} on average")


def daily_event_sims(panel: pd.DataFrame, tech: Dict[str, pd.DataFrame], closes_ff: pd.DataFrame, calendar: pd.DatetimeIndex,
                     dates: List[pd.Timestamp], regimes: Dict[str, pd.Series], spx_al: pd.Series, vectors_spec: str,
                     bench_ndx: Optional[pd.Series] = None, us_days: Optional[pd.DatetimeIndex] = None,
                     franchise: Optional[Dict[str, pd.DataFrame]] = None, universe: str = "core", min_adv_usd: float = 0.0,
                     closes_local_ff: Optional[pd.DataFrame] = None, cx_closes: Optional[pd.DataFrame] = None,
                     adv_exception_growth_pct: float = 0.0) -> List[str]:
    """For each weight vector: top-decile membership from each month-end (core lane) applied to the following days;
    entries on the day a member's state turns into a buy state, exits on the day it turns Caution/Exit (variant: or TCB L3);
    each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at
    each month-end (as the monthly backtest did); the storm-warning exposure known at the previous close scales each day.
    Cadences: daily, 3- and 5-day confirmation, fresh Breakout/Pullback/Ignition events only, month-end."""
    t0 = time.time()
    md = ["\n## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)\n",
          "Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every "
          "trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) "
          "or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous "
          "close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the "
          "S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the "
          "state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / "
          "Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.\n"]
    tickers = [t for t in closes_ff.columns if t in tech]
    # US trading days only: the union calendar carries other exchanges' days (Sundays included); on those a US name has no
    # return, a confirmation count would run faster than the market, and a year would hold ~313 rows instead of 252
    cal = calendar[calendar.isin(us_days)] if us_days is not None else calendar
    me_days = pd.DatetimeIndex(sorted({cal[cal.searchsorted(pd.Timestamp(d), side="right") - 1] for d in dates if pd.Timestamp(d) >= cal[0]}))
    # daily state code matrix
    codes = {}
    tcbm = {}
    for t in tickers:
        st = tech[t]["state"].map(STATE_CODE).reindex(cal).ffill()
        codes[t] = st
        tcbm[t] = tech[t]["tcb"].reindex(cal).ffill() if "tcb" in tech[t].columns else pd.Series(0, index=cal)
    code = pd.DataFrame(codes).astype("float32")
    tcb = pd.DataFrame(tcbm).fillna(0).astype("int8")
    # Raul, 1 Jan 2027 ("memory names go parabolic, then crash 50-60%"): stretch above the 150-day and the extended flag, per day
    stretch = pd.DataFrame({t: (tech[t]["close"] / tech[t]["sma150"]).reindex(cal).ffill() for t in tickers}).astype("float32")
    extm = pd.DataFrame({t: tech[t]["extended"].reindex(cal).ffill() if "extended" in tech[t].columns else pd.Series(False, index=cal) for t in tickers}).fillna(False).astype(bool)
    ind_of = panel.drop_duplicates("ticker", keep="last").set_index("ticker")

    def _group_codes(col: str) -> np.ndarray:
        """one code per group label; a name without a label gets a group of its own (never capped with the other unknowns)"""
        labels = []
        for t in tickers:
            v = ind_of[col].get(t) if col in ind_of.columns else None
            v = str(v).strip() if v is not None and not (isinstance(v, float) and np.isnan(v)) else ""
            labels.append(v if v and v.lower() not in ("none", "nan") else f"__{t}")
        return pd.factorize(pd.Series(labels))[0]
    ind_codes, sec_codes = _group_codes("industry"), _group_codes("sector")
    COMPLEX = ("semiconductors", "semiconductor equipment & materials", "computer hardware", "electronic components")
    def _complex_codes() -> np.ndarray:
        """the semis complex (the 2026 unwind was the whole complex, not one industry) as one group; every other industry as itself"""
        labels = []
        for t in tickers:
            v = ind_of["industry"].get(t) if "industry" in ind_of.columns else None
            v = str(v).strip() if v is not None and not (isinstance(v, float) and np.isnan(v)) else ""
            if v.lower() in COMPLEX or t in gs.CYCLICAL_TICKERS:
                labels.append("__complex")
            else:
                labels.append(v if v and v.lower() not in ("none", "nan") else f"__{t}")
        return pd.factorize(pd.Series(labels))[0]
    cx_codes = _complex_codes()
    print(f"[complex] {int((pd.Series(cx_codes).value_counts().max()))} names in the semis complex group")
    # cyclicals lane (Raul, 1 Jan 2027): which names are cyclical, and their month-end turn / late / peak signals carried by day
    cyc = np.array([bool(gs.is_cyclical(ind_of["industry"].get(t) if "industry" in ind_of.columns else None, t)) for t in tickers])
    px_d = closes_ff[tickers].reindex(cal).ffill().astype("float64").values

    def _cyc_mat(col: str) -> np.ndarray:
        if col not in panel.columns:
            return np.zeros((len(cal), len(tickers)), dtype=bool)
        sub = panel[panel["cyclical"] == True][["date", "ticker", col]] if "cyclical" in panel.columns else panel[["date", "ticker", col]]
        m = sub.assign(_v=sub[col].fillna(False).astype(float)).pivot_table(index="date", columns="ticker", values="_v", aggfunc="max")
        return m.reindex(index=cal, columns=tickers).ffill().fillna(0.0).values.astype(bool)
    cyc_turn_m, cyc_late_m, cyc_peak_m, cyc_proven_m, cyc_up_m = _cyc_mat("cyc_turn"), _cyc_mat("cyc_late"), _cyc_mat("cyc_peak"), _cyc_mat("cyc_proven"), _cyc_mat("cyc_up")
    cyc_enter_m = cyc_turn_m & cyc_proven_m & ~cyc_late_m & cyc[None, :]          # the turn gate: early cycle, proven franchise, not late
    cyc_upcycle_m = (cyc_turn_m | cyc_up_m) & cyc_proven_m & ~cyc_peak_m & cyc[None, :]   # the up-cycle gate: turn or mid-cycle, no peak signature
    # the "proven" bar at other levels (round 7: the 20% bar kept WDC / STX / SNDK — peak margins 15–20% — out of the lane)
    def _om_max_mat() -> np.ndarray:
        col = "cyc_om_max10y"
        if col not in panel.columns:
            return np.full((len(cal), len(tickers)), np.nan)
        sub = panel[panel["cyclical"] == True][["date", "ticker", col]]
        m = sub.pivot_table(index="date", columns="ticker", values=col, aggfunc="max")
        return m.reindex(index=cal, columns=tickers).ffill().values.astype(float)
    _ommax = _om_max_mat()
    cyc_upcycle_by_proven = {0.20: cyc_upcycle_m}
    for bar in (0.15, 0.10, 0.0):
        prov = np.nan_to_num(_ommax, nan=-1.0) >= bar if bar > 0 else np.ones_like(cyc_up_m, dtype=bool)
        cyc_upcycle_by_proven[bar] = (cyc_turn_m | cyc_up_m) & prov & ~cyc_peak_m & cyc[None, :]
    # round 8: the peak signature as an entry block kept STX (record margins for a year before the top) out; the bare read
    # (from 6 quarters) lets spin-offs such as SanDisk in
    cyc_up_raw_m = _cyc_mat("cyc_up_raw")                      # the up-cycle read WITHOUT the peak-signature block (cyc_up carries it inside)
    _known12 = np.isfinite(_ommax)                              # names with the 12-quarter history the full read needs
    cyc_upcycle_by_proven["nopeak"] = (cyc_turn_m | cyc_up_raw_m) & _known12 & cyc_proven_m & cyc[None, :]
    cyc_upcycle_by_proven["nopeak15"] = (cyc_turn_m | cyc_up_raw_m) & (np.nan_to_num(_ommax, nan=-1.0) >= 0.15) & cyc[None, :]
    cyc_upcycle_by_proven["raw"] = (cyc_turn_m | cyc_up_raw_m) & cyc[None, :]
    cyc_upcycle_by_proven["raw15"] = (cyc_turn_m | cyc_up_raw_m) & ((np.nan_to_num(_ommax, nan=-1.0) >= 0.15) | ~_known12) & cyc[None, :]
    # the live gate's safeguard, same in the backtest: a name whose newest quarter on file is more than 200 days old has no
    # current reading (statements stopped arriving) — closed, not carried
    _stale_m = _cyc_mat("cyc_stale")
    print(f"[lane] gate open-days removed by the stale-statements guard: {int((cyc_upcycle_by_proven['raw15'] & _stale_m).sum()):,} of {int(cyc_upcycle_by_proven['raw15'].sum()):,}")
    cyc_upcycle_by_proven["raw15"] = cyc_upcycle_by_proven["raw15"] & ~_stale_m
    if os.environ.get("GC_GATE_REF_ONLY", "") == "1" and "ref_universe" in panel.columns:
        # international test (Raul, 2 Jan 2027: a bar, not a bigger quota): the up-cycle gate lets in today's cyclical names only, so a
        # name from another market reaches the book through the list — by clearing the bar — and not through the gate
        _refn = panel.groupby("ticker")["ref_universe"].max()
        _ref_t = np.array([bool(_refn.get(t, 0.0) > 0) for t in tickers])
        _before = int(cyc_upcycle_by_proven["raw15"].any(axis=0).sum())
        for _k in list(cyc_upcycle_by_proven):
            cyc_upcycle_by_proven[_k] = cyc_upcycle_by_proven[_k] & _ref_t[None, :]
        cyc_upcycle_m = cyc_upcycle_m & _ref_t[None, :]
        print(f"[lane] --gate-ref-only: the gate opens for {int(cyc_upcycle_by_proven['raw15'].any(axis=0).sum())} of today's cyclical names (it would have opened for {_before} names)")
    ema20_d = pd.DataFrame({t: tech[t]["ema20"].reindex(cal).ffill() if "ema20" in tech[t].columns else pd.Series(np.nan, index=cal) for t in tickers}).astype("float64").values
    # the memory project's tape ingredients (Raul, 1 Jan 2027): distribution days (close <= -1.5% on volume >= 1.3x the 50-day median,
    # counted over 20 sessions), the 90-day high and its age, and whether the market itself is in a drawdown (macro-excused falls)
    _px = pd.DataFrame(px_d, index=cal, columns=tickers)
    _ret1 = _px.pct_change()
    _volr = pd.DataFrame({t: tech[t]["volr50"].reindex(cal) if "volr50" in tech[t].columns else pd.Series(np.nan, index=cal) for t in tickers}).astype("float64")
    dist20_d = ((_ret1 <= -0.015) & (_volr >= 1.3)).astype(float).rolling(20, min_periods=1).sum().values
    hi90_d = _px.rolling(90, min_periods=20).max().values
    dd250_d = (_px / _px.rolling(250, min_periods=20).max() - 1.0).values
    hi250_d = _px.rolling(250, min_periods=20).max().values
    sma50_d = _px.rolling(50, min_periods=30).mean().values
    _idx = _px.rolling(90, min_periods=20).apply(lambda a: float(np.argmax(a[::-1])), raw=True)   # sessions since the 90-day high
    hi90_age_d = _idx.fillna(0).values
    _spx_lvl = spx_al.reindex(cal).ffill()
    spx_dd60 = (_spx_lvl / _spx_lvl.rolling(60, min_periods=10).max() - 1.0).fillna(0.0).values
    # alternative "parabolic" definitions: the close as a multiple of its own level 3 / 6 / 12 months ago
    arm_ratios = {"x150": stretch.values,
                  "m63": (_px / _px.shift(63)).values, "m126": (_px / _px.shift(126)).values, "m252": (_px / _px.shift(252)).values}
    # the memory project's Parabola Circuit Breaker (Raul, 11:09 MTY, 1 Jan 2027): brand = 4x in 126 sessions while within 5% of the
    # 3-year high; market-wide shock days excuse a close under the stop (S&P drawdown from its 250-session high <= -4 of its own
    # 60-session daily sigmas, or one S&P day <= -2 sigmas, worst of today and yesterday)
    hi756_d = _px.rolling(756, min_periods=252).max().values
    arm_ratios["pcb"] = np.where(np.isfinite(hi756_d) & (px_d >= 0.95 * hi756_d), arm_ratios["m126"], np.nan)
    # the same on the stock's own tape (local currency where the listing is not in USD)
    _pxl = _px.copy()
    if closes_local_ff is not None:
        for t in tickers:
            if t in closes_local_ff.columns:
                _pxl[t] = closes_local_ff[t].reindex(cal).ffill().values
    pxl_d = _pxl.astype("float64").values
    _hi756l = _pxl.rolling(756, min_periods=252).max().values
    arm_ratios["pcb_local"] = np.where(np.isfinite(_hi756l) & (pxl_d >= 0.95 * _hi756l), (_pxl / _pxl.shift(126)).values, np.nan)
    _spx_ret = _spx_lvl.pct_change()
    _spx_vol = _spx_ret.rolling(60).std()
    _spx_dd250 = _spx_lvl / _spx_lvl.rolling(250, min_periods=20).max() - 1.0
    _worst = lambda s: pd.concat([s, s.shift(1)], axis=1).min(axis=1)     # noqa: E731
    spx_shock = ((_worst(_spx_dd250 / _spx_vol) <= -4.0) | (_worst(_spx_ret / _spx_vol) <= -2.0)).fillna(False).values
    # Raul, 1 Jan 2027 (17:13 MTY): "the excuse is for the ramp-up phase on cyclicals only, for exogenous (V-shape) cases, not bear
    # cases". A market-wide fall excuses a cyclical only while the storm strategy has NOT called a structural bear: its regime at
    # the previous close is not CASH / SHORT. In a bear (2008-09, 2022) nothing is excused.
    _bear_s = regimes.get("ndxsw_bear")
    bear_prev = (_bear_s.reindex(cal).ffill().fillna(0.0).shift(1).fillna(0.0).values > 0.5) if _bear_s is not None else np.zeros(len(cal), dtype=bool)
    excuse_exo = spx_shock & ~bear_prev
    _latch_s = regimes.get("ndxsw_latch")
    latch_prev = (_latch_s.reindex(cal).ffill().fillna(0.0).shift(1).fillna(0.0).values > 0.5) if _latch_s is not None else bear_prev
    excuse_latch = spx_shock & ~latch_prev                  # sensitivity: "bear" = the storm latch armed (wider than the posture)
    # real crashes only (Raul, 19:15 MTY): the NASDAQ-100 at least X% under its 250-session closing high, today or yesterday
    _ndx_x = (bench_ndx.reindex(cal).ffill() if bench_ndx is not None else _spx_lvl).astype("float64")
    _ndx_dd250 = _ndx_x / _ndx_x.rolling(250, min_periods=20).max() - 1.0
    ndx_dd_worst = _worst(_ndx_dd250)
    excuse_by: Dict[str, np.ndarray] = {"all": spx_shock, "exo": excuse_exo, "latch": excuse_latch}
    for _c in CRASH_LEVELS:
        excuse_by[f"cr{_c}"] = (ndx_dd_worst <= -_c / 100.0).fillna(False).values & ~bear_prev
    print("[excuse] real-crash days outside storm bears (NASDAQ-100 under its 250-session high, today or yesterday): "
          + "; ".join(f"{_c}% {int(excuse_by[f'cr{_c}'].sum()):,}" for _c in CRASH_LEVELS) + f" of {len(cal):,} sessions")
    print(f"[excuse] market-fall days (the PCB's S&P test) {int(spx_shock.sum()):,} of {len(cal):,}; in a storm bear {int((spx_shock & bear_prev).sum()):,}; "
          f"exogenous (excused) {int(excuse_exo.sum()):,}")
    atr_d = pd.DataFrame({t: tech[t]["atr"].reindex(cal).ffill() if "atr" in tech[t].columns else pd.Series(np.nan, index=cal) for t in tickers}).astype("float64").values
    print(f"[daily] cyclicals lane: {int(cyc.sum())} cyclical names; turn-gate open on {int(cyc_enter_m.any(axis=0).sum())} of them at some point; "
          f"peak signature seen on {int(cyc_peak_m.any(axis=0).sum())}")
    dd252_d = pd.DataFrame({t: tech[t]["dd252"].reindex(cal).ffill() for t in tickers}).astype("float32").values if all("dd252" in tech[t].columns for t in tickers) else None
    buy = code.isin([1, 2, 3, 4])
    exitm = code.isin([5, 6])
    new_buy = buy & ~buy.shift(1).fillna(False)
    rets = closes_ff[tickers].reindex(cal).pct_change().astype("float32")      # close to close across US trading days
    # the cyclical complex as one index (Raul, 1 Jan 2027: "memory crashes 50-60% — predictable, just not when"): equal weight of every
    # cyclical name that has a price that day; its fall from the 250-session high and its 150-day line gate new cyclical entries
    if cx_closes is not None and cx_closes.shape[1] >= 10:
        # the live definition: every cyclical name on its own tape, read on US days, a bad print masked for that day only
        _cxp = cx_closes.reindex(cx_closes.index.union(cal)).sort_index().ffill().reindex(cal)
        _cxr = _cxp / _cxp.shift(1) - 1.0
        _cxr = _cxr.where(np.isfinite(_cxr) & (_cxr <= 1.5) & (_cxr >= -0.7))
        _cx_r = _cxr.mean(axis=1, skipna=True).fillna(0.0)
        _cx_n = _cxr.notna().sum(axis=1)
        print(f"[complex] index: {cx_closes.shape[1]} names (live definition: own tape, bad prints masked by day)")
    else:
        _cx_r = rets.loc[:, cyc].where(np.isfinite(rets.loc[:, cyc])).mean(axis=1, skipna=True).fillna(0.0) if cyc.any() else pd.Series(0.0, index=cal)
        _cx_n = rets.loc[:, cyc].ne(0).sum(axis=1) if cyc.any() else pd.Series(0, index=cal)
        print(f"[complex] index: {int(cyc.sum())} names (old definition: USD closes of the traded universe)")
    cx_idx = (1.0 + _cx_r).cumprod()
    cx_dd = (cx_idx / cx_idx.rolling(250, min_periods=60).max() - 1.0).fillna(0.0)
    cx_ma150 = cx_idx.rolling(150, min_periods=100).mean()
    cx_ok_by = {"dd8": (cx_dd > -0.08).values, "dd12": (cx_dd > -0.12).values, "dd10": (cx_dd > -0.10).values, "dd15": (cx_dd > -0.15).values, "dd20": (cx_dd > -0.20).values, "dd25": (cx_dd > -0.25).values,
                "ma150": (cx_idx >= cx_ma150.fillna(0.0)).values,
                "dd15_or_ma150": ((cx_dd > -0.15) | (cx_idx >= cx_ma150.fillna(0.0))).values}
    def _cx_latch(thr: float, excuse: Optional[np.ndarray] = None) -> np.ndarray:
        """the breaker as a latch that ignores excused market-fall days: it switches on when the complex is thr under its high on
        a day that is not excused, and off when the complex is back within thr of its high. excuse = the PCB's own S&P test
        (rules dd..x, every market fall) or the same test outside storm bears (rules dd..e, exogenous falls only)"""
        exc = spx_shock if excuse is None else excuse
        below = (cx_dd <= -thr).values
        out = np.zeros(len(below), dtype=bool); on = False
        for i_ in range(len(below)):
            if not on and below[i_] and not exc[i_]:
                on = True
            elif on and not below[i_]:
                on = False
            out[i_] = on
        return out
    for _thr, _lab in ((0.08, "dd8x"), (0.10, "dd10x"), (0.12, "dd12x"), (0.15, "dd15x")):
        cx_ok_by[_lab] = ~_cx_latch(_thr)
    for _thr, _lab in ((0.08, "dd8e"), (0.10, "dd10e"), (0.12, "dd12e")):
        cx_ok_by[_lab] = ~_cx_latch(_thr, excuse_exo)
    cx_ok_by["dd10l"] = ~_cx_latch(0.10, excuse_latch)
    for _c in CRASH_LEVELS:
        cx_ok_by[f"dd10c{_c}"] = ~_cx_latch(0.10, excuse_by[f"cr{_c}"])
    for _thr, _lab in ((0.12, "dd12c10"), (0.15, "dd15c10"), (0.20, "dd20c10"), (0.25, "dd25c10"), (0.30, "dd30c10")):   # a deeper breaker threshold under the canon's crash excuse
        cx_ok_by[_lab] = ~_cx_latch(_thr, excuse_by["cr10"])
    def _runlen1(b: np.ndarray) -> np.ndarray:
        out = np.zeros(len(b), dtype=int); n_ = 0
        for i_ in range(len(b)):
            n_ = n_ + 1 if b[i_] else 0
            out[i_] = n_
        return out
    cx_run_by = {k: _runlen1(~v) for k, v in cx_ok_by.items()}          # consecutive sessions the breaker has been on
    rets = rets.where(np.isfinite(rets), 0.0)
    try:
        _cxo = pd.DataFrame({"index": cx_idx, "dd250": cx_dd, "ma150": cx_ma150, "names": _cx_n, "spx_shock": spx_shock, "storm_bear_prev": bear_prev,
                             "excused": excuse_exo, "on_ex_shocks": ~cx_ok_by["dd10x"], "on_ex_exogenous": ~cx_ok_by["dd10e"]})
        _cxo.to_csv(RESULTS / "complex_index.csv")
        _one = (~pd.Series(cx_ok_by["dd10e"], index=cal)).astype(int); _ge = (_one != _one.shift()).cumsum()
        pd.DataFrame([(g.index[0].date(), g.index[-1].date(), len(g), float(cx_dd.loc[g.index].min())) for _, g in _one.groupby(_ge) if g.iloc[0] == 1],
                     columns=["from", "to", "sessions", "deepest"]).to_csv(RESULTS / "complex_breaker_spells_canon.csv", index=False)
        _onx = (~pd.Series(cx_ok_by["dd10x"], index=cal)).astype(int); _gx = (_onx != _onx.shift()).cumsum()
        pd.DataFrame([(g.index[0].date(), g.index[-1].date(), len(g), float(cx_dd.loc[g.index].min())) for _, g in _onx.groupby(_gx) if g.iloc[0] == 1],
                     columns=["from", "to", "sessions", "deepest"]).to_csv(RESULTS / "complex_breaker_spells_ex_shocks.csv", index=False)
        _ex = pd.DataFrame({"sessions": 1, "market_fall_days": spx_shock.astype(int), "of_which_in_a_storm_bear": (spx_shock & bear_prev).astype(int),
                            "excused_exogenous": excuse_exo.astype(int), "storm_bear_days": bear_prev.astype(int), "storm_latch_days": latch_prev.astype(int)}, index=cal)
        _ex.groupby(_ex.index.year).sum().to_csv(RESULTS / "excuse_days_by_year.csv")
        # the spells in which the complex breaker (10% under the 250-session high) was on
        _on = (cx_dd <= -0.10).astype(int); _g = (_on != _on.shift()).cumsum()
        _sp = [(g.index[0].date(), g.index[-1].date(), len(g), float(cx_dd.loc[g.index].min())) for _, g in _on.groupby(_g) if g.iloc[0] == 1 and len(g) >= 5]
        pd.DataFrame(_sp, columns=["from", "to", "sessions", "deepest"]).to_csv(RESULTS / "complex_breaker_spells.csv", index=False)
    except Exception as _e:
        print(f"[complex] index output failed: {_e}")
    expo = regimes.get("ndxsw")
    expo_d = (expo.reindex(cal).ffill().fillna(1.0) if expo is not None else pd.Series(1.0, index=cal))
    spx_c = spx_al.reindex(cal).ffill()
    below200 = (spx_c < spx_c.rolling(200, min_periods=120).mean()).astype(float)      # S&P 500 under its 200-day average
    trend_half = 1.0 - 0.5 * below200
    trend_out = 1.0 - below200
    # the exposure known at the previous close, per breaker variant
    breakers = {"storm": expo_d, "storm + trend half": expo_d * trend_half, "storm + trend out": expo_d * trend_out,
                "trend half": trend_half, "none": pd.Series(1.0, index=cal)}
    ndx_c = bench_ndx.reindex(cal).ffill() if bench_ndx is not None else spx_c
    lad_a = drawdown_ladder(ndx_c, -0.10, -0.15)
    lad_b = drawdown_ladder(ndx_c, -0.12, -0.20)
    breakers.update({"storm + NDX ladder -10/-15": expo_d * lad_a, "storm + NDX ladder -12/-20": expo_d * lad_b,
                     "NDX ladder -10/-15 alone": lad_a})
    lev_raw = regimes.get("ndxsw_lev")                                              # the storm strategy's own exposure (up to 3x)
    lev_d = lev_raw.reindex(cal).ffill().fillna(1.0) if lev_raw is not None else expo_d
    breakers["storm, V-shape 2x all"] = lev_d.clip(0.0, 2.0)
    # the storm strategy's leveraged windows (lev >= 2), split into V-shape (after an exogenous crash) and bear recoveries
    # (after a structural bear = a short leg since the index peak): 2009-06 and 2023-02 are bear recoveries; 2019, 2020, 2025 V-shapes
    lv_arr = lev_d.values
    n_cal = len(cal)
    win_rows = []
    k0 = None
    for k in range(n_cal):
        if lv_arr[k] >= 2 and k0 is None:
            k0 = k
        elif lv_arr[k] < 2 and k0 is not None:
            win_rows.append((k0, k - 1)); k0 = None
    if k0 is not None:
        win_rows.append((k0, n_cal - 1))
    ndx_cal = bench_ndx.reindex(cal).ffill() if bench_ndx is not None else spx_c
    ndx_hi = ndx_cal.rolling(504, min_periods=120).max()
    bear_day = np.zeros(n_cal, dtype=bool)
    v_day = np.zeros(n_cal, dtype=bool)
    bear_windows = []
    for a, b in win_rows:
        pk_val = float(ndx_hi.iloc[a])
        pk_i = int(np.where(ndx_cal.values[:a + 1] >= pk_val - 1e-6)[0][-1]) if (ndx_cal.values[:a + 1] >= pk_val - 1e-6).any() else a
        structural = bool((lv_arr[pk_i:a] < 0).any())
        (bear_day if structural else v_day)[a:b + 1] = True
        if structural:
            bear_windows.append((a, b))
    breakers["storm, 2x in V windows"] = pd.Series(np.where(v_day, np.clip(lv_arr, 0, 2), np.clip(lv_arr, 0, 1)), index=cal)
    breakers["storm, 2x in bear recoveries"] = pd.Series(np.where(bear_day, np.clip(lv_arr, 0, 2), np.clip(lv_arr, 0, 1)), index=cal)
    bear_win_start = np.full(n_cal, -1)                                        # start index of the open bear window, per day (prev close)
    for a, b in bear_windows:
        bear_win_start[a:b + 1] = a
    bear_win_start_prev = np.concatenate([[-1], bear_win_start[:-1]])
    # alternative ends for the bear-recovery window (Raul, 31 Dec: "do we wait for 100% or exit sooner?"): until the index regains its
    # pre-bear peak, or until it first closes below its 50-day average after the window opened; the storm's own exit is ~90% of the peak
    ndx_v = ndx_cal.values
    ma50_v = ndx_cal.rolling(50).mean().values
    ma150_v = ndx_cal.rolling(150).mean().values
    ma150_up = (ndx_cal.rolling(150).mean() > ndx_cal.rolling(150).mean().shift(20)).values
    lev01 = np.clip(lv_arr, 0, 1)
    bear_alt = {}
    for label, rule in (("until peak", "peak"), ("until below 50-day", "ma50"),
                        ("until peak or 150-day break", "peak_or_150"), ("until peak or 150-day break, re-armed", "peak_or_150_rearm")):
        day = np.zeros(n_cal, dtype=bool)
        start_arr = np.full(n_cal, -1)
        for a, b in bear_windows:
            pk_val = float(ndx_hi.iloc[a])
            if rule == "peak":
                k = a
                while k < n_cal and ndx_v[k] < pk_val:
                    k += 1
                end = min(k, n_cal - 1)
                day[a:end + 1] = True
                start_arr[a:end + 1] = a
            elif rule == "ma50":
                k = a + 1
                while k < n_cal and not (ndx_v[k] < ma50_v[k]):
                    k += 1
                end = min(k, n_cal - 1)
                day[a:end + 1] = True
                start_arr[a:end + 1] = a
            else:
                # Raul (31 Dec, 20:22 MTY): hold the 2x until the index regains its pre-bear peak, unless it breaks its 150-day average;
                # re-armed: after a break, lever again once the index is back above a rising 150-day while still below the peak
                on = True
                k = a
                while k < n_cal and ndx_v[k] < pk_val:
                    if on:
                        if np.isfinite(ma150_v[k]) and ndx_v[k] < ma150_v[k] and k > a:
                            on = False
                            if rule == "peak_or_150":
                                break
                        else:
                            day[k] = True
                            start_arr[k] = a
                    else:
                        if np.isfinite(ma150_v[k]) and ndx_v[k] > ma150_v[k] and ma150_up[k] and lv_arr[k] >= 1:
                            on = True
                            day[k] = True
                            start_arr[k] = a
                    k += 1
        bear_alt[label] = (day, np.concatenate([[-1], start_arr[:-1]]))
        breakers[f"storm, 2x in bear recoveries {label}"] = pd.Series(np.where(day, 2.0 * lev01, lev01), index=cal)
    bear_start_by = {"storm window": bear_win_start_prev, **{k: v[1] for k, v in bear_alt.items()}}
    # parity: gc_leverage.windows (what the live book reads) against the arrays above — a difference must never be silent
    _gw = gv.windows(lev_d, ndx_cal)
    _canon_day, _canon_start = bear_alt["until peak or 150-day break, re-armed"]
    _chk = {"V days": bool((_gw["v_day"].values == v_day).all()),
            "bear-recovery days": bool((_gw["bear_on"].values == _canon_day).all()),
            "bear window start": bool((np.concatenate([[-1], _gw["bear_start"].values[:-1]]) == _canon_start).all()),
            "book exposure": bool(np.allclose(_gw["book_expo"].values, breakers["storm, 2x in V windows"].values))}
    print(f"[lever] gc_leverage.windows against the engine: {_chk}")
    if not all(_chk.values()):
        raise RuntimeError(f"gc_leverage.windows differs from the backtest's leverage windows: {_chk}")
    try:
        pd.DataFrame([{"kind": "V-shape window", "from": a.date(), "to": b.date()} for a, b in gv.spells(_gw, "v_day")]
                     + [{"kind": "bear recovery, armed", "from": a.date(), "to": b.date()} for a, b in gv.spells(_gw, "bear_on")]).to_csv(RESULTS / "leverage_windows.csv", index=False)
    except Exception as _e:
        print(f"[lever] window file not written: {_e}")
    expo_prev_by = {k: v.shift(1).fillna(1.0).values for k, v in breakers.items()}
    lev_prev = lev_d.shift(1).fillna(1.0).values
    is_me = pd.Series(cal.isin(me_days), index=cal)                             # the last US trading day of each month
    spx_ret = spx_al.reindex(cal).ffill().pct_change().fillna(0.0)
    addon_mask = None
    if universe == "fin_addon":
        # the core list as is, plus financials-lane names that individually clear a stricter bar in the pooled ranks
        # (growth composite top 5% of core + lane, quality composite not in the bottom quarter): fintech as an add-on, not a pool
        pooled = panel[(panel["status"] == "scored") & (panel["status_nx"] == "scored")]
        Sp = pooled[[f"{c}_nx" for c in SUBS6]].values.astype(float)
        Ap = np.isfinite(Sp); Sp0 = np.where(Ap, Sp, 0.0)
        dcp, _ = pd.factorize(pooled["date"], sort=True)
        gp = selection._pct(selection.composite(Sp0, Ap, selection.GROWTH_W), dcp)
        qp = selection._pct(selection.composite(Sp0, Ap, selection.QUALITY_W), dcp)
        ok = (pooled["lane"].values == "financials") & (gp >= 95.0) & (qp >= 25.0)
        addon_mask = pooled.assign(_m=ok.astype(float)).pivot_table(index="date", columns="ticker", values="_m", aggfunc="max")
        md.append("\n**Universe: core list + fintech add-on** (financials-lane names in the pooled growth top 5% with quality above the bottom quarter join the list; exclusions kept).\n")
    if universe == "fin":
        # core + the financials lane pooled (banks, insurers, brokers, fintech scored with the core sub-scores in one pool;
        # the sector/industry exclusions stay): Raul's "keep fintech" test, 1 Jan 2027
        core = panel[(panel["status"] == "scored") & (panel["status_nx"] == "scored")]
        S = core[[f"{c}_nx" for c in SUBS6]].values.astype(float)
        md.append("\n**Universe: core + financials lane in one pool** (exclusions kept; a bank enters the list only if its revenue growth makes the cut).\n")
    elif universe == "nx":
        # no sector/industry exclusions: every name with fundamentals (size and history gates kept), scored as one pool
        # (banks, insurers, energy, utilities, REITs ranked with everyone else by the same sub-scores; a bank's margin and
        # ROIC sub-scores are empty, so its quality cut rests on earnings quality alone)
        core = panel[panel["status_nx"] == "scored"]
        S = core[[f"{c}_nx" for c in SUBS6]].values.astype(float)
        md.append("\n**Universe: no sector/industry exclusions** — every name with fundamentals, one pool, the same rules.\n")
    elif universe == "us":
        # the backtested universe inside an international panel: US listings and ADR-mapped names only
        from universe import ADR_MAP as _ADR
        core = panel[(panel["status"] == "scored") & (panel["lane"] == "core") & panel["ticker"].map(lambda t: ("." not in t) or (t in _ADR)).astype(bool)]
        S = core[SUBS6].values.astype(float)
        md.append("\n**Universe: US listings + ADR-mapped names only** (the ranks are those of the full international pool).\n")
    else:
        core = panel[(panel["status"] == "scored") & (panel["lane"] == "core")]
        S = core[SUBS6].values.astype(float)
    if min_adv_usd > 0 and "adv_usd" in core.columns:
        before = len(core)
        keep = core["adv_usd"].fillna(0.0) >= min_adv_usd
        if adv_exception_growth_pct > 0:
            # Raul, 1 Jan 2027: an illiquid name stays eligible only if it is supreme — growth composite in the top
            # (100 − x)% of the whole universe that month
            A0 = np.isfinite(S); S0 = np.where(A0, S, 0.0)
            dc0, _ = pd.factorize(core["date"], sort=True)
            gp0 = selection._pct(selection.composite(S0, A0, selection.GROWTH_W), dc0)
            keep = keep | (pd.Series(gp0, index=core.index) >= adv_exception_growth_pct)
        core, S = core[keep], S[keep.values]
        md.append(f"\n**Liquidity floor:** 60-day median dollar volume ≥ ${min_adv_usd / 1e6:.0f}m"
                  + (f", except names in the growth top {100 - adv_exception_growth_pct:.0f}%" if adv_exception_growth_pct > 0 else "")
                  + f" — {before - len(core):,} of {before:,} name-months dropped.\n")
    dcodes, duniq = pd.factorize(core["date"], sort=True)
    extra_cols = {c: pd.to_numeric(core[c], errors="coerce").values.astype(float) if c in core.columns else None for c in selection.EXTRA_COLS}
    # quality percentile (universe level, at each month-end) per name, forward-filled by day: for the V-shape leverage variants
    qcomp = selection.composite(np.where(np.isfinite(S), S, 0.0), np.isfinite(S), selection.QUALITY_W)
    qpct = pd.Series(qcomp).groupby(dcodes).rank(pct=True).values * 100.0
    qpct_d = core.assign(_q=qpct).pivot_table(index="date", columns="ticker", values="_q", aggfunc="max")
    qpct_d = qpct_d.reindex(index=cal, columns=tickers).ffill().fillna(0.0).values
    lever_by = {"storm, V-shape 2x quality top quintile": np.where((lev_prev[:, None] >= 2.0) & (qpct_d >= 80.0), 2.0, 1.0),
                "storm, V-shape 2x quality top decile": np.where((lev_prev[:, None] >= 2.0) & (qpct_d >= 90.0), 2.0, 1.0)}
    sim_start = pd.Timestamp(dates[0])
    # franchise ("way better than anybody else") flags, per day, per name: core holdings exempt from the stock-level exits
    fr_daily = {}
    for fname, fdf in (franchise or {}).items():
        fr_daily[fname] = fdf.reindex(index=cal, columns=tickers).ffill().fillna(False).astype(bool).values if len(fdf) else np.zeros((len(cal), len(tickers)), dtype=bool)
    # stock-level V-shape channel (Raul, 31 Dec 2026): the storm rule's credit gate, each stock's own confirmation, stop and exit
    v_trades: List[Dict[str, Any]] = []
    hyf = REGIME_DIR / "hy_oas.csv"
    if bench_ndx is not None and lev_raw is not None and hyf.exists():
        hy_ser = pd.read_csv(hyf, parse_dates=["date"]).set_index("date").iloc[:, 0]
        t_v = time.time()
        v_trades = vshape_stock_signals(closes_ff[tickers].reindex(cal), bench_ndx, lev_raw, pd.to_numeric(hy_ser, errors="coerce"))
        v_trades_ix = vshape_stock_signals(closes_ff[tickers].reindex(cal), bench_ndx, lev_raw, pd.to_numeric(hy_ser, errors="coerce"), exit_ref="index")
        v_trades_bear = vshape_stock_signals(closes_ff[tickers].reindex(cal), bench_ndx, lev_raw, pd.to_numeric(hy_ser, errors="coerce"), exit_ref="window", mode="bear")
        print(f"[daily] V-shape stock signals: {len(v_trades)} candidate trades ({len(v_trades_ix)} with the index exit; {len(v_trades_bear)} bear-recovery trades) in {time.time() - t_v:.0f}s")
    else:
        v_trades_ix = []
        v_trades_bear = []
    tix = {t: k for k, t in enumerate(tickers)}
    _beat_win_cache: Dict[Tuple[float, int], np.ndarray] = {}
    def _beat_win(thr: float, win: int) -> np.ndarray:
        """True on the first `win` sessions after a report whose EPS surprise is >= thr (revenue at or above its estimate)."""
        key = (float(thr), int(win))
        if key not in _beat_win_cache:
            M = np.zeros((len(cal), len(tickers)), dtype=bool)
            calv = cal.values.astype("datetime64[ns]")
            n_ev = 0
            for j_, t_ in enumerate(tickers):
                for d_, s_, rev_ok in EARN_EVENTS.get(t_, ()):
                    if s_ >= thr and rev_ok:
                        i0 = int(np.searchsorted(calv, np.datetime64(d_), side="right"))      # first session after the report day
                        if i0 < len(cal):
                            M[i0:min(len(cal), i0 + int(win)), j_] = True
                            n_ev += 1
            print(f"[beat-entry] {n_ev} reports with an EPS surprise of {thr:.0%}+ on {int(M.any(axis=0).sum())} names (window {win} sessions)")
            _beat_win_cache[key] = M
        return _beat_win_cache[key]
    v_by_day_sets: Dict[str, Dict[int, List[Dict[str, Any]]]] = {"stock": {}, "index": {}, "bear": {}}
    for tr in v_trades:
        v_by_day_sets["stock"].setdefault(int(tr["entry_i"]), []).append(tr)
    for tr in v_trades_ix:
        v_by_day_sets["index"].setdefault(int(tr["entry_i"]), []).append(tr)
    for tr in v_trades_bear:
        v_by_day_sets["bear"].setdefault(int(tr["entry_i"]), []).append(tr)
    v_log: Dict[str, pd.DataFrame] = {}
    results = {}
    curves = {}
    trade_logs = {}
    crashes = _crash_episodes_from_series(bench_ndx.reindex(cal).ffill(), -0.18) if bench_ndx is not None else _crash_episodes_from_series(spx_al.reindex(cal).ffill(), -0.15)
    crashes = [c for c in crashes if c["trough"] >= sim_start]
    for spec in [x.strip() for x in vectors_spec.split(",") if x.strip()]:
        mm = selection.member_mask(S, dcodes, spec, extra_cols)           # flat blend (top decile) or gated screen
        if selection.is_gated(spec):
            try:
                _list_profile(core, mm, spec, S, dcodes, extra_cols)
            except Exception as _e:
                print(f"[list] profile for {spec} failed: {_e}")
        mem = core.assign(_m=mm.astype(float)).pivot_table(index="date", columns="ticker", values="_m", aggfunc="max")
        if addon_mask is not None:                                       # fintech add-on names join the month-end list
            cols = mem.columns.union(addon_mask.columns)
            am = addon_mask.reindex(index=mem.index, columns=cols).fillna(0.0)
            mem = ((mem.reindex(columns=cols).fillna(0.0) > 0) | (am > 0)).astype(float)
        mem = mem.reindex(index=cal, columns=tickers).ffill().fillna(0).astype(bool)      # membership from the month-end onwards
        # confirmation filters for the daily cadence
        def _runlen(B: pd.DataFrame) -> pd.DataFrame:
            """Consecutive-True run length per column (0 where False)."""
            cs = B.astype(np.int32).cumsum()
            reset = cs.where(~B).ffill().fillna(0)
            return (cs - reset).where(B, 0).astype(np.int32)
        n_members = float(mem.loc[mem.index.isin(me_days)].sum(axis=1).mean())   # average list size at month-ends
        # sticky eligibility (Raul's mega-winner question, 1 Jan 2027): a name held in the last 12 months may be re-entered while it is
        # still in a wider screen (growth top 30% / 40%, quality cut kept), even if it has dropped out of the list itself
        mem_wide = {}
        if spec in HEADLINE_SPECS:
            for wlabel, wspec in (("G30.Q75", "G30.Q75"), ("G40.Q75", "G40.Q75")):
                mw = selection.member_mask(S, dcodes, wspec, extra_cols)
                mem_wide[wlabel] = core.assign(_m=mw.astype(float)).pivot_table(index="date", columns="ticker", values="_m", aggfunc="max").reindex(index=cal, columns=tickers).ffill().fillna(0).astype(bool).values
        # quality top quartile within the list (per month-end), forward-filled by day — the names that get the higher V leverage
        qin = pd.Series(np.where(mm, qcomp, np.nan)).groupby(dcodes).rank(pct=True).values * 100.0
        tq = core.assign(_t=np.where(mm, (qin >= 75.0).astype(float), np.nan)).pivot_table(index="date", columns="ticker", values="_t", aggfunc="max")
        tq = tq.reindex(index=cal, columns=tickers).ffill().fillna(0.0).values.astype(bool)
        buy_run = _runlen(buy)                                          # consecutive days in a buy state
        ex_run = _runlen(exitm)                                         # consecutive days in Caution/Exit
        event_only = code.isin([2, 3, 4]) & ~code.shift(1).isin([2, 3, 4]).fillna(False)   # a fresh Breakout / Pullback-buy / Ignition
        cadences = {
            "daily": ((new_buy & mem).values, exitm.values),
            "daily, 3-day confirmation": (((buy_run == 3) & mem).values, (ex_run >= 3).values),
            "daily, 5-day confirmation": (((buy_run == 5) & mem).values, (ex_run >= 5).values),
            # variant (1 Jan 2027): a name already 5+ sessions into a buy state enters the day it joins the list, not at the next fresh run
            "daily, 5-day confirmation, list join": (((buy_run >= 5) & mem).values, (ex_run >= 5).values),
            "daily, Breakout/Pullback/Ignition events only": ((event_only & mem).values, (ex_run >= 3).values),
            "month-end": ((buy & mem & is_me.values[:, None]).values, (exitm & is_me.values[:, None]).values),
        }
        ent_raw_by = {"daily": new_buy.values, "daily, 3-day confirmation": (buy_run == 3).values, "daily, 5-day confirmation": (buy_run == 5).values,
                      "daily, 5-day confirmation, list join": (buy_run >= 5).values,
                      "daily, Breakout/Pullback/Ignition events only": event_only.values, "month-end": (buy & is_me.values[:, None]).values}
        n_d, n_t = rets.shape
        R = rets.values

        R_next = np.vstack([R[1:], np.zeros((1, R.shape[1]), dtype=R.dtype)])      # the next session's returns (execution-delay check)
        def simulate(ent, ex, expo_prev, rebal, lever=None, vmult=None, v_by_day=None, fresh2x=None, sticky=None, core=None, cap=None, cyc_rule=None, delay=0, name_cap=None, diag=None):
            """cap = (group codes per ticker, max positions per group): a new entry is refused while its group is full.
            cyc_rule = {"stop_k": 1.8, "stop_pct": 0.12}: for cyclical names, once the close is stop_k x its 150-day average the
            position is handed to a trailing stop stop_pct below its highest close since then (the parabolic circuit breaker)."""
            # delay=1: every trade (and every exposure change) is executed one close later than decided — the positions decided at
            # close i earn the return from close i+1 to close i+2. A sanity check on same-close execution, not a rule.
            Rm = R_next if delay else R
            bstart = bear_start_by.get(fresh2x) if fresh2x is not None else None
            cyc_k = float(cyc_rule["stop_k"]) if cyc_rule and cyc_rule.get("stop_k") else None
            cyc_pct = float(cyc_rule.get("stop_pct", 0.12)) if cyc_rule else None
            cyc_mode = (cyc_rule.get("mode") or "trail") if cyc_rule else None      # trail | ema20 | chandelier | sar | sar_dist | trail_idio | p5c
            cyc_af_max = float(cyc_rule.get("af_max", 0.20)) if cyc_rule else 0.20
            cyc_dist_min = int(cyc_rule.get("dist_min", 3)) if cyc_rule else 3
            cyc_macro_pct = float(cyc_rule.get("macro_pct", 0.30)) if cyc_rule else 0.30
            cyc_reenter_high = bool(cyc_rule.get("reenter_on_new_high")) if cyc_rule else False
            cyc_exit_peak = np.zeros(n_t)                           # the highest close before a parabolic exit (re-entry on a new high)
            cyc_arm_mat = arm_ratios.get(cyc_rule.get("arm", "x150"), arm_ratios["x150"]) if cyc_rule else arm_ratios["x150"]
            pcb = cyc_rule.get("pcb") if cyc_rule else None                    # the memory project's stop dynamics (dict of its CONFIG)
            pcb_first = np.zeros(n_t); pcb_stop = np.zeros(n_t); pcb_speed = np.zeros(n_t); pcb_high_i = np.zeros(n_t, dtype=int)
            pcb_entry = np.zeros(n_t); pcb_doubled = np.zeros(n_t, dtype=bool)
            pcb_run_high = np.zeros(n_t); pcb_run_high_i = np.zeros(n_t, dtype=int)
            pxt = pxl_d if (pcb is not None and pcb.get("tape") == "local") else px_d     # the tape the stop reads
            shock_reenter = bool(pcb.get("reenter_after_shock")) if pcb else False
            shock_exit_px = np.full(n_t, np.nan); shock_exit_day = np.full(n_t, -10**6); shock_above = np.zeros(n_t, dtype=int)
            pcb_grace = np.zeros(n_t, dtype=int); grace_log: List[Tuple[str, str]] = []
            reclaim_now = np.zeros(n_t, dtype=bool)
            cyc_high_day = np.full(n_t, -10**6)                     # day the new-high rule lifted the spent flag
            entry_channel = np.full(n_t, None, dtype=object)
            cyc_scope = cyc if not (cyc_rule and cyc_rule.get("all_names")) else np.ones(n_t, dtype=bool)
            cyc_armed = np.zeros(n_t, dtype=bool)
            cyc_peak_px = np.zeros(n_t)
            cyc_below = np.zeros(n_t, dtype=int)                    # consecutive closes under the 20-day EMA while armed
            cyc_sar = np.zeros(n_t)
            cyc_af = np.zeros(n_t)
            cyc_spent = np.zeros(n_t, dtype=bool)                   # after a parabolic exit: no re-entry until the stretch has unwound
            cyc_exits = 0
            wide = mem_wide.get(sticky) if sticky else None
            frm = fr_daily.get(core) if core else None
            core_stop = -0.40 if (core and "stop -40%" in core) else None
            last_exit = np.full(n_t, -10**6)
            """vmult = (m_top, m_rest) turns the stock-level V-shape channel on: V positions carry multiplier m (None = stop-sized),
            are exempt from the storm scaling, ignore the state machine and exit by their own stop / peak rule."""
            wts = np.zeros(n_t)                       # capital shares of the invested book (sum 1 when any position)
            attrib = np.zeros((n_d, n_t), dtype="float32") if (cyc_rule and cyc_rule.get("attrib")) else None   # per-name contribution by day
            leash = cyc_rule.get("leash") if cyc_rule else None            # {"on": bool per day, "mode": "sma50" | "caution1", "exempt_branded": True}
            leash_sold = np.zeros(n_t, dtype=bool)                         # sold by the leash and not yet back (the "rebuy" option)
            pcb_lock = cyc_rule.get("pcb_lock") if cyc_rule else None      # {"n": 2, "window": 20, "days": 126}
            pcb_exit_days: List[int] = []
            lock_until = -1
            chair_w = (1.0 / float(os.environ["GC_CHAIRS"])) if os.environ.get("GC_CHAIRS") else None
            trim_mult = float(cyc_rule["trim_mult"]) if (cyc_rule and cyc_rule.get("trim_mult")) else None
            trim_scope = (cyc if (cyc_rule and cyc_rule.get("trim_scope") == "cyclicals") else None) if trim_mult is not None else None
            n_trims = 0
            vm = np.zeros(n_t)                        # V-shape multiplier per name (0 = not a V position)
            v_exit_i = np.full(n_t, -1)
            v_open: Dict[int, Dict[str, Any]] = {}
            entry_day = np.full(n_t, -1)
            port = np.zeros(n_d)
            npos = np.zeros(n_d)
            trades = []
            vlog = []
            for i in range(start_i, n_d):
                pos = wts > 0
                if pos.any():
                    r_day = Rm[i, pos] * (lever[i, pos] if lever is not None else 1.0)
                    scale = np.where(vm[pos] > 0, vm[pos], expo_prev[i])        # V positions: own multiplier, no storm scaling
                    if bstart is not None and bstart[i] >= 0:                    # bear recovery: positions confirmed inside the window run at 2x
                        scale = np.where((vm[pos] <= 0) & (entry_day[pos] >= bstart[i]), min(2.0 * expo_prev[i], gv.CAP), scale)
                    if name_cap is not None:
                        # no levered name above name_cap of the book: the multiplier of a levered position is cut until weight x multiplier fits
                        e0 = min(float(expo_prev[i]), 1.0)
                        scale = np.where(scale > e0, np.minimum(scale, np.maximum(e0, name_cap / wts[pos])), scale)
                    if chair_w is not None:
                        # a chair is at most chair_w of the book (Raul, 2 Jan 2027: "if there's only 10 that are great, then I'll pick 10 …
                        # it could even be cash"): with few positions each one keeps its chair's size and the empty chairs stay in cash
                        scale = scale * np.minimum(1.0, chair_w / wts[pos])
                    if diag is not None:
                        ex_i = wts[pos] * scale
                        diag["gross"][i] = float(ex_i.sum()); diag["max_name"][i] = float(ex_i.max()); diag["n"][i] = int(pos.sum())
                    port[i] = float((wts[pos] * r_day * scale).sum())
                    npos[i] = pos.sum()
                    if attrib is not None:
                        attrib[i, pos] = wts[pos] * r_day * scale
                    wts[pos] = wts[pos] * (1.0 + r_day * np.where(vm[pos] > 0, vm[pos], 1.0))        # drift
                    tot = wts.sum()
                    if tot > 0:
                        wts /= tot
                    if trim_mult is not None:
                        # Raul's drawdown rule (1 Jan 2027): a name that has outgrown trim_mult x its equal-weight share is cut back to that share
                        n_p = int(pos.sum()); tgt = 1.0 / n_p
                        big = pos & (wts > trim_mult * tgt) & (vm <= 0)
                        if trim_scope is not None:
                            big &= trim_scope
                        if big.any():
                            excess = float((wts[big] - tgt).sum())
                            wts[big] = tgt
                            rest = pos & ~big
                            if rest.any():
                                wts[rest] += excess * wts[rest] / wts[rest].sum()
                            n_trims += int(big.sum())
                # V-shape exits at today's close (stop / peak / time), before the ordinary exits
                if vmult is not None:
                    vx = (vm > 0) & (v_exit_i == i)
                    if vx.any():
                        sell = np.zeros(n_t, dtype=bool)
                        for j in np.flatnonzero(vx):
                            tr = v_open.pop(j)
                            # at the stock's peak (or the time limit) a name in a buy state stays on as an ordinary 1x position;
                            # a stop-out, or a name not in a buy state, is sold
                            keep = tr["reason"] in ("peak", "time") and bool(buy.values[i, j])
                            vlog.append({**tr, "mult": vm[j], "spec": spec, "after": "kept 1x" if keep else "sold"})
                            if not keep:
                                sell[j] = True
                                e = entry_day[j]
                                seg = Rm[e + 1:i + 1, j]
                                trades.append({"ticker": tickers[j], "entry": cal[e], "exit": cal[i], "days": (cal[i] - cal[e]).days,
                                               "ret": float(np.prod(1 + seg) - 1), "spx_ret": float(np.prod(1 + spx_ret.values[e + 1:i + 1]) - 1), "channel": "V"})
                        vm[vx] = 0.0
                        if sell.any():
                            wts[sell] = 0.0
                            tot = wts.sum()
                            if tot > 0:
                                wts /= tot
                xo = pos & ex[i] & (vm <= 0)
                if leash is not None and (leash["on"][i] or leash.get("also_dd") is not None):
                    # complex breaker on: cyclicals that never branded are sold on the first close under their 50-day (or first Caution day)
                    _lm = leash.get("mode", "sma50")
                    if not leash["on"][i]:
                        lcond = np.zeros(n_t, dtype=bool)
                    elif _lm == "sma50":
                        lcond = px_d[i] < sma50_d[i]
                    elif _lm == "dd":                       # the share's own close X or more under its 250-session closing high
                        lcond = dd250_d[i] <= -float(leash["dd"])
                    elif _lm == "sma50+dd":                 # under the 50-day AND X or more under its high
                        lcond = (px_d[i] < sma50_d[i]) & (dd250_d[i] <= -float(leash["dd"]))
                    elif _lm == "atr":                      # k ATRs (14 sessions) under its 250-session closing high
                        lcond = px_d[i] <= hi250_d[i] - float(leash["atr_k"]) * atr_d[i]
                    elif _lm == "all":                      # the basket's alarm sells every unbranded cyclical at once
                        lcond = np.ones(n_t, dtype=bool)
                    else:
                        lcond = exitm.values[i]
                    if leash.get("also_dd") is not None:    # the single-share breaker, always on: the close X or more under its own high
                        lcond = np.nan_to_num(lcond, nan=False).astype(bool) | np.nan_to_num(dd250_d[i] <= -float(leash["also_dd"]), nan=False).astype(bool)
                    lz = pos & cyc & np.nan_to_num(lcond, nan=False).astype(bool) & (vm <= 0)
                    if leash.get("exempt_branded", True):
                        lz &= ~cyc_armed
                    if leash.get("spare") is not None:
                        lz &= ~leash["spare"][i]
                    if leash.get("rebuy_ok") is not None:
                        leash_sold |= lz
                    xo = xo | lz
                para_hit = np.zeros(n_t, dtype=bool)
                if cyc_k is not None:                                   # parabolic circuit breaker for cyclical names
                    st_i = stretch.values[i]
                    reclaim_now[:] = False
                    if pcb is not None:
                        # a new brand only after the old run has ended: the close 50% under the run's high, or 126 sessions without a new high
                        sp_ = cyc_spent
                        nh = sp_ & (pxt[i] > pcb_run_high)
                        pcb_run_high[nh] = pxt[i, nh]; pcb_run_high_i[nh] = i
                        ended = sp_ & ((pxt[i] <= (1.0 - pcb.get("run_end_fall", 0.50)) * pcb_run_high) | ((i - pcb_run_high_i) >= pcb.get("lapse_sessions", 126)))
                        cyc_spent &= ~ended
                        if shock_reenter:
                            # Raul, 1 Jan 2027: a stop-out in a market-wide shock is exogenous — buy back once it starts climbing again:
                            # three consecutive closes above the exit price within 45 sessions (the Growth Engine's fast re-entry)
                            cand = cyc_spent & np.isfinite(shock_exit_px) & ((i - shock_exit_day) <= 45)
                            shock_above = np.where(cand & (pxt[i] > shock_exit_px), shock_above + 1, 0)
                            reclaim_now = cand & (shock_above >= 3)
                            cyc_spent &= ~reclaim_now
                            shock_exit_px[reclaim_now] = np.nan
                    else:
                        cyc_spent &= ~(st_i <= 1.2)                      # the episode is over once the close is back within 20% of the 150-day
                    if cyc_reenter_high:
                        lifted = cyc_spent & (pxt[i] > 1.02 * cyc_exit_peak)
                        cyc_high_day[lifted] = i
                        cyc_spent &= ~lifted                              # ...or once the parabola resumes above its pre-exit high
                        if pcb is not None:
                            reclaim_now = reclaim_now | lifted            # PCB lane: buy back that day (a melt-up never restarts the 5-day run)
                    held_c = pos & cyc_scope
                    if held_c.any():
                        arm_i = cyc_arm_mat[i]
                        newly = held_c & ~cyc_armed & (arm_i >= cyc_k) & ~cyc_spent
                        cyc_armed[newly] = True
                        cyc_peak_px[newly] = px_d[i, newly]
                        cyc_below[newly] = 0
                        cyc_sar[newly] = np.where(np.isfinite(ema20_d[i, newly]), ema20_d[i, newly], px_d[i, newly] * 0.9)
                        cyc_af[newly] = 0.02
                        if pcb is not None and newly.any():
                            pcb_entry[newly] = pxt[i, newly]
                            pcb_first[newly] = pxt[i, newly] * (1.0 - pcb.get("first_stop", 0.30))
                            pcb_stop[newly] = pcb_first[newly]
                            pcb_speed[newly] = pcb.get("start_speed", 0.015)
                            pcb_high_i[newly] = i
                            pcb_doubled[newly] = False
                            cyc_peak_px[newly] = pxt[i, newly]
                        arm = held_c & cyc_armed
                        if pcb is not None and arm.any():
                            # the memory project's stop: toward the highest close at `speed`, never above the lower of the two previous closes
                            prev2 = np.minimum(pxt[i - 1], pxt[i - 2]) if i >= 2 else pxt[i - 1]
                            was_new = arm & (pxt[i] > cyc_peak_px)
                            pcb_stop[arm] = pcb_stop[arm] + pcb_speed[arm] * (cyc_peak_px[arm] - pcb_stop[arm])
                            pcb_stop[arm] = np.minimum(pcb_stop[arm], np.nan_to_num(prev2[arm], nan=np.inf))
                            below = arm & (pxt[i] < pcb_stop)
                            shock_day = bool(excuse_by.get(pcb.get("excuse") or "all", spx_shock)[i])
                            floor_ = np.maximum(pcb_first, cyc_peak_px * (1.0 - pcb.get("floor_from_high", 0.35)))
                            below0 = below
                            if pcb.get("excuse_market_shock", True) and shock_day:
                                below = below0 & ~(pxt[i] > floor_)
                                pcb_grace[arm] = 0
                            elif pcb.get("grace"):
                                # a market fall that is not (yet) a real crash: the close under the stop waits `grace` sessions
                                _fall = bool(excuse_exo[i])
                                in_grace = below0 & (pcb_grace > 0)
                                start = below0 & (pcb_grace == 0) & (pxt[i] > floor_) & _fall
                                pcb_grace[in_grace] -= 1
                                keep = (in_grace & (pcb_grace > 0) & (pxt[i] > floor_) & _fall) | start
                                pcb_grace[start] = int(pcb["grace"])
                                below = below0 & ~keep
                                if start.any():
                                    grace_log.extend((cal[i].date().isoformat(), tickers[j_]) for j_ in np.where(start & ~xo)[0])
                            pcb_grace[arm & ~below0] = 0
                            hit = below
                            pcb_grace[hit] = 0
                            if shock_reenter and hit.any() and shock_day:
                                shock_exit_px[hit] = pxt[i, hit]; shock_exit_day[hit] = i; shock_above[hit] = 0
                            # new closing high: faster stop; doubled the brand close: the fast speed
                            cyc_peak_px[was_new] = pxt[i, was_new]
                            pcb_high_i[was_new] = i
                            step_up = was_new & ~pcb_doubled
                            pcb_speed[step_up] = np.minimum(pcb_speed[step_up] + pcb.get("step", 0.001), pcb.get("max_speed", 0.075))
                            dbl = arm & ~pcb_doubled & (cyc_peak_px / np.where(pcb_entry > 0, pcb_entry, np.inf) >= pcb.get("doubled_multiple", 2.0))
                            if pcb.get("doubled_speed") is not None:
                                pcb_speed[dbl] = np.maximum(pcb_speed[dbl], pcb.get("doubled_speed", 0.10))
                            pcb_doubled[dbl] = True
                            # the brand lapses after 126 sessions without a new closing high: back to the ordinary rules
                            lapsed = arm & ((i - pcb_high_i) >= pcb.get("lapse_sessions", 126)) & ~hit
                            cyc_armed[lapsed] = False
                            if hit.any():
                                cyc_exits += int((hit & ~xo).sum())
                                cyc_spent[hit] = True
                                cyc_exit_peak[hit] = cyc_peak_px[hit]
                                pcb_run_high[hit] = cyc_peak_px[hit]; pcb_run_high_i[hit] = pcb_high_i[hit]
                                if pcb_lock is not None:
                                    pcb_exit_days.extend([i] * int((hit & ~xo).sum()))
                                    recent = [d_ for d_ in pcb_exit_days if i - d_ <= int(pcb_lock.get("window", 20))]
                                    if len(recent) >= int(pcb_lock.get("n", 2)):
                                        lock_until = max(lock_until, i + int(pcb_lock.get("days", 126)))
                                para_hit = hit & ~xo
                                xo = xo | hit
                        elif arm.any():
                            new_high = arm & (px_d[i] > cyc_peak_px)
                            if cyc_mode in ("sar", "sar_dist"):
                                # Wilder's parabolic SAR on closes: the stop accelerates while new highs keep coming
                                cyc_sar[arm] = cyc_sar[arm] + cyc_af[arm] * (np.maximum(cyc_peak_px[arm], px_d[i, arm]) - cyc_sar[arm])
                                cyc_af[new_high] = np.minimum(cyc_af[new_high] + 0.02, cyc_af_max)
                            cyc_peak_px[arm] = np.maximum(cyc_peak_px[arm], px_d[i, arm])
                            if cyc_mode == "trail":
                                hit = arm & (px_d[i] <= (1.0 - cyc_pct) * cyc_peak_px)
                            elif cyc_mode == "trail_idio":
                                # the memory project's rule: a fall of our stock alone exits at -20%; a fall the whole market shares rides to -30%
                                macro = spx_dd60[i] <= -0.08
                                lim = cyc_macro_pct if macro else cyc_pct
                                hit = arm & (px_d[i] <= (1.0 - lim) * cyc_peak_px)
                            elif cyc_mode == "p5c":
                                # the memory project's Phase-5 price rule: 20% under the 90-day high, and that high at least 45 sessions old
                                hit = arm & np.isfinite(hi90_d[i]) & (px_d[i] <= (1.0 - cyc_pct) * hi90_d[i]) & (hi90_age_d[i] >= 45)
                            elif cyc_mode == "sar_dist":
                                # a SAR break counts only with distribution behind it; otherwise the stop re-arms from today's close
                                brk_ = arm & (px_d[i] < cyc_sar)
                                hit = brk_ & (dist20_d[i] >= cyc_dist_min)
                                rearm = brk_ & ~hit
                                if rearm.any():
                                    cyc_sar[rearm] = np.where(np.isfinite(ema20_d[i, rearm]), np.minimum(ema20_d[i, rearm], px_d[i, rearm] * 0.97), px_d[i, rearm] * 0.9)
                                    cyc_af[rearm] = 0.02
                                    cyc_peak_px[rearm] = px_d[i, rearm]
                            elif cyc_mode == "ema20":
                                under = arm & np.isfinite(ema20_d[i]) & (px_d[i] < ema20_d[i])
                                cyc_below[arm] = np.where(under[arm], cyc_below[arm] + 1, 0)
                                hit = arm & (cyc_below >= int(cyc_rule.get("n_closes", 2)))
                            elif cyc_mode == "chandelier":
                                hit = arm & np.isfinite(atr_d[i]) & (px_d[i] <= cyc_peak_px - float(cyc_rule.get("atr_mult", 3.0)) * atr_d[i])
                            elif cyc_mode == "sar":
                                hit = arm & (px_d[i] < cyc_sar)
                            else:
                                hit = np.zeros(n_t, dtype=bool)
                            if hit.any():
                                cyc_exits += int((hit & ~xo).sum())
                                cyc_spent[hit] = True
                                cyc_exit_peak[hit] = cyc_peak_px[hit]
                                para_hit = hit & ~xo
                                xo = xo | hit
                if frm is not None:
                    keep_core = frm[i].copy()
                    if core_stop is not None and dd252_d is not None:
                        keep_core &= ~(dd252_d[i] <= core_stop)    # a core is still sold on a fall of 40%+ from its 52-week high
                    xo = xo & ~keep_core                           # franchise cores: no stock-level exit while the status holds
                if xo.any():
                    for j in np.flatnonzero(xo):
                        e = entry_day[j]
                        seg = Rm[e + 1:i + 1, j]
                        trades.append({"ticker": tickers[j], "entry": cal[e], "exit": cal[i], "days": (cal[i] - cal[e]).days,
                                       "ret": float(np.prod(1 + seg) - 1), "spx_ret": float(np.prod(1 + spx_ret.values[e + 1:i + 1]) - 1),
                                       "channel": "parabolic" if para_hit[j] else ("armed" if (cyc_k is not None and cyc_armed[j]) else None),
                                       "entry_channel": entry_channel[j]})
                    wts[xo] = 0.0
                    last_exit[xo] = i
                    cyc_armed[xo] = False
                    tot = wts.sum()
                    if tot > 0:
                        wts /= tot                             # proceeds re-spread over the remaining names
                eo = ent[i] & (wts <= 0) & ~ex[i]
                if pcb_lock is not None and i <= lock_until:
                    eo = eo & ~cyc                                       # the parabola broke: no new cyclical entries for the lock period
                if cyc_k is not None:
                    eo = eo & ~cyc_spent
                    if pcb is not None and (shock_reenter or cyc_reenter_high):
                        eo = eo | (reclaim_now & (wts <= 0) & cyc_scope)
                leash_rb = None
                if leash is not None and leash.get("rebuy_ok") is not None:
                    leash_sold &= leash["rebuy_ok"][i] & (wts <= 0)          # the buy state broke (the 5-day rule takes over) or it is held again
                    if not leash["breaker_on"][i]:
                        leash_rb = leash_sold & ~ex[i] & np.nan_to_num(px_d[i] > sma50_d[i], nan=False)
                        eo = eo | leash_rb
                if wide is not None:                           # ent was built on the list; add re-entries of recent holdings still in the wide screen
                    eo = eo | (ent_raw[i] & (wts <= 0) & ~ex[i] & wide[i] & (i - last_exit <= 252))
                if frm is not None:                            # franchise names are eligible whether or not they are on the list
                    eo = eo | (ent_raw[i] & (wts <= 0) & ~ex[i] & frm[i])
                if eo.any() and cap is not None:
                    gcodes, gmax = cap
                    if isinstance(gmax, tuple):                            # (share, minimum count): Raul's "4 or 25% of the book, whichever is higher"
                        share, cmin = gmax
                        gmax = max(int(cmin), int(np.floor(share * (int((wts > 0).sum()) + int(eo.sum())) + 1e-9)))
                    elif isinstance(gmax, float) and gmax < 1.0:           # a share of the book: the book after today's entries, at least 2 names
                        gmax = max(2, int(np.floor(gmax * (int((wts > 0).sum()) + int(eo.sum())) + 1e-9)))
                    held_g = np.bincount(gcodes[wts > 0], minlength=gcodes.max() + 1) if (wts > 0).any() else np.zeros(gcodes.max() + 1, dtype=int)
                    for j in sorted(np.flatnonzero(eo), key=tickers.__getitem__):
                        if held_g[gcodes[j]] >= gmax:
                            eo[j] = False
                        else:
                            held_g[gcodes[j]] += 1
                if eo.any():
                    n_old = int((wts > 0).sum())
                    n_new = int(eo.sum())
                    if n_old > 0:
                        wts[wts > 0] *= n_old / (n_old + n_new)
                    wts[eo] = 1.0 / (n_old + n_new)
                    entry_day[eo] = i
                    if cyc_k is not None:
                        for j in np.flatnonzero(eo):
                            entry_channel[j] = "re-entry (new high)" if (i - cyc_high_day[j]) <= 126 else ("re-entry (shock reclaim)" if (pcb is not None and shock_reenter and reclaim_now[j]) else None)
                            if leash_rb is not None and leash_rb[j] and not ent[i, j]:
                                entry_channel[j] = "re-entry (after the breaker)"
                    leash_sold[eo] = False
                # V-shape entries at today's close: list names whose own confirmation printed today under the credit gate
                if vmult is not None and i in v_by_day:
                    new_v = []
                    for tr in v_by_day[i]:
                        j = tix[tr["ticker"]]
                        if not mem.values[i, j] or vm[j] > 0:
                            continue
                        m = tr["sized_lev"] if vmult[0] is None else (vmult[0] if tq[i, j] else vmult[1])
                        new_v.append((j, m, tr))
                    if new_v:
                        fresh = [j for j, m, tr in new_v if wts[j] <= 0]
                        if fresh:
                            n_old = int((wts > 0).sum())
                            n_new = len(fresh)
                            if n_old > 0:
                                wts[wts > 0] *= n_old / (n_old + n_new)
                            for j in fresh:
                                wts[j] = 1.0 / (n_old + n_new)
                                entry_day[j] = i
                        for j, m, tr in new_v:
                            vm[j] = m
                            v_exit_i[j] = int(tr["exit_i"])
                            v_open[j] = {k: v for k, v in tr.items() if k not in ("entry_i", "exit_i")}
                            v_open[j]["top_quartile"] = bool(tq[i, j])
                if rebal == "monthly EW" and is_me.values[i]:
                    pos = wts > 0
                    if pos.any():
                        wts[pos] = 1.0 / pos.sum()                 # month-end reset to equal weight
            for j in np.flatnonzero(wts > 0):
                e = entry_day[j]
                seg = Rm[e + 1:, j]
                trades.append({"ticker": tickers[j], "entry": cal[e], "exit": pd.NaT, "days": (cal[-1] - cal[e]).days, "ret": float(np.prod(1 + seg) - 1),
                               "spx_ret": float(np.prod(1 + spx_ret.values[e + 1:]) - 1), "channel": "V" if vm[j] > 0 else "normal",
                               "entry_channel": entry_channel[j]})
            for j, tr in v_open.items():
                vlog.append({**tr, "mult": vm[j], "spec": spec})
            if vmult is not None:
                v_log[f"{spec} | {cadence} | {brk}"] = pd.DataFrame(vlog)
            if attrib is not None:
                # the worst drawdown episode (equity peak → trough), attributed by name and by industry: who made it
                pr = pd.Series(port, index=cal).iloc[start_i:]
                eq = (1 + pr).cumprod(); dd = eq / eq.cummax() - 1
                t_i = int(dd.values.argmin()); p_i = int(eq.values[:t_i + 1].argmax())
                a = pd.DataFrame(attrib[start_i:], index=cal[start_i:], columns=tickers).iloc[p_i:t_i + 1]
                byname = a.sum().sort_values()
                rows = []
                for t_, v in byname.items():
                    if abs(v) < 1e-6: continue
                    ind_ = ind_of["industry"].get(t_) if "industry" in ind_of.columns else None
                    rows.append({"ticker": t_, "industry": ind_, "complex": bool(str(ind_).strip().lower() in COMPLEX or t_ in gs.CYCLICAL_TICKERS),
                                 "cyclical": bool(cyc[tix[t_]]), "contribution": float(v),
                                 "days_held": int((a[t_] != 0).sum())})
                out = pd.DataFrame(rows)
                out.attrs = {}
                fn = RESULTS / f"dd_attribution_{selection.slug(spec)}_{_slugify(str(cyc_rule.get('attrib')))}.csv"
                out.to_csv(fn, index=False)
                with open(RESULTS / f"dd_attribution_{selection.slug(spec)}_{_slugify(str(cyc_rule.get('attrib')))}.md", "w") as fh:
                    fh.write(f"# worst drawdown {dd.min():+.1%}: {cal[start_i + p_i].date()} → {cal[start_i + t_i].date()}\n\n")
                    fh.write(f"sum of daily contributions over the episode {a.values.sum():+.1%} (arithmetic; the compounded fall is {dd.min():+.1%})\n\n")
                    if len(out):
                        g = out.groupby("complex")["contribution"].sum()
                        fh.write(f"semis complex {g.get(True, 0.0):+.1%} ({int((out.complex).sum())} names), everything else {g.get(False, 0.0):+.1%} ({int((~out.complex).sum())} names)\n\n")
                        gi = out.groupby("industry")["contribution"].sum().sort_values()
                        fh.write("| industry | contribution | names |\n|---|---:|---:|\n")
                        for k_, v_ in gi.items():
                            fh.write(f"| {k_} | {v_:+.1%} | {int((out.industry == k_).sum())} |\n")
                        fh.write("\n| ticker | industry | cyclical | contribution | days held |\n|---|---|---|---:|---:|\n")
                        for _, r_ in out.iterrows():
                            fh.write(f"| {r_.ticker} | {r_.industry} | {'yes' if r_.cyclical else ''} | {r_.contribution:+.1%} | {r_.days_held} |\n")
            if grace_log and not delay and lever is None and fresh2x is None and vmult is None:
                print(f"[grace] excuse {(pcb or {}).get('excuse')}, {(pcb or {}).get('grace')} session(s): "
                      f"{len(grace_log)} grace starts: {grace_log[-30:]}")
            return (pd.Series(port, index=cal).shift(1).fillna(0.0) if delay else pd.Series(port, index=cal)).iloc[start_i:], pd.DataFrame(trades), npos

        start_i = int(np.searchsorted(cal.values, np.datetime64(sim_start)))
        for cadence, (ent, ex_base) in cadences.items():
            ent_raw = ent_raw_by[cadence]
            configs = [("Caution/Exit", "drift", "storm"), ("Caution/Exit", "monthly EW", "storm"), ("Caution/Exit or TCB L3", "monthly EW", "storm")]
            if cadence == "daily, 5-day confirmation" and spec in HEADLINE_SPECS:
                configs += [("Caution/Exit", "monthly EW", b) for b in ("storm, sticky re-entry G30.Q75", "storm, sticky re-entry G40.Q75")]
                configs += [("Caution/Exit", "monthly EW", f"storm, franchise core {k}") for k in fr_daily]
            if cadence in ("daily, 5-day confirmation", "month-end"):
                configs += [("Caution/Exit", "monthly EW", b) for b in ("storm + trend half", "storm + trend out", "trend half", "none")]
            if cadence == "daily, 5-day confirmation, list join" and spec in HEADLINE_SPECS:
                configs += [("Caution/Exit", "monthly EW", b) for b in ("none", "storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed")]
            if cadence == "daily, 5-day confirmation" and spec in HEADLINE_SPECS:
                # parabolic / concentration tests (Raul, 1 Jan 2027)
                configs += [(x, "monthly EW", "storm") for x in ("Caution/Exit or parabolic 1.5x150d", "Caution/Exit or parabolic 1.8x150d",
                                                                 "Caution/Exit; no entry while extended", "Caution/Exit; no entry while parabolic 1.5x150d",
                                                                 "Caution/Exit; max 3 per industry", "Caution/Exit; max 2 per industry", "Caution/Exit; max 5 per sector")]
                # cyclicals lane (Raul, 1 Jan 2027): cyclical names excluded / let in by the turn gate (added to the list, or instead of it) /
                # taken out by the fundamental peak signature and by the parabolic stop
                _cf = [f_ for f_ in os.environ.get("GC_CYC_FILTER", "").split(",") if f_]
                configs += [(x, "monthly EW", "storm") for x in CYC_VARIANTS if not _cf or _cyc_match(x, _cf)]
            if cadence == "daily, 5-day confirmation" and spec in HEADLINE_SPECS:
                configs += [("Caution/Exit", "monthly EW", b) for b in ("storm + NDX ladder -10/-15", "storm + NDX ladder -12/-20", "NDX ladder -10/-15 alone",
                                                                         "storm + book ladder -15/-20", "storm, V-shape 2x all",
                                                                         "storm, V-shape 2x quality top quintile", "storm, V-shape 2x quality top decile")]
            if cadence == "daily, 5-day confirmation" and spec in V_SPECS and v_trades:
                configs += [("Caution/Exit", "monthly EW", b) for b in V_VARIANTS]
                configs += [("Caution/Exit", "monthly EW", b) for b in ("storm, 2x in V windows", "storm, 2x in bear recoveries",
                                                                         "storm, 2x in bear recoveries until peak", "storm, 2x in bear recoveries until below 50-day",
                                                                         "storm, 2x in bear recoveries until peak or 150-day break",
                                                                         "storm, 2x in bear recoveries until peak or 150-day break, re-armed") + tuple(BEAR_FRESH)]
                # the leverage rules on top of the lane (Raul, 1 Jan 2027 15:05 MTY)
                configs += [(x, "monthly EW", b) for x in LEVERED_LANES for b in LANE_LEVERS]
                configs += [(CANON_LANE, "monthly EW", b) for b in NAME_CAP_LEVERS]
                _cf2 = [f_ for f_ in os.environ.get("GC_CYC_FILTER", "").split(",") if f_]
                configs += [(x, "monthly EW", CANON_LEVER) for x in CRASH_CANDIDATES if not _cf2 or _cyc_match(x, _cf2)]
            if cadence == "daily, 5-day confirmation" and spec not in HEADLINE_SPECS and spec in [x_ for x_ in os.environ.get("GC_LANE_SPECS", "").split(",") if x_]:
                # a selection variant under the rule as live: the canon lane, unlevered and with the canon leverage
                configs += [(CANON_LANE, "monthly EW", "storm")] + ([(CANON_LANE, "monthly EW", CANON_LEVER)] if v_trades else [])
                _lxt = [f_ for f_ in os.environ.get("GC_LANE_EXTRA", "").split(",") if f_]
                for _lx in [x_ for x_ in CYC_VARIANTS if x_ != CANON_LANE and _lxt and _cyc_match(x_, _lxt)]:
                    configs += [(_lx, "monthly EW", "storm")] + ([(_lx, "monthly EW", CANON_LEVER)] if v_trades else [])
            for exit_name, rebal, brk in configs:
                ent_use, cap_use, cyc_use = ent, None, None
                if exit_name in CYC_VARIANTS:
                    cv = CYC_VARIANTS[exit_name]
                    ex = ex_base.copy()
                    entm = ent.copy()
                    if cv.get("beat_entry"):
                        _bt, _bw = cv["beat_entry"]
                        entm = entm | (_beat_win(_bt, _bw) & (np.asarray(buy_run.values) >= 1) & np.asarray(mem.values, dtype=bool))
                    if cv.get("entry") == "excluded":
                        entm = entm & ~cyc[None, :]
                    elif cv.get("entry") == "turn add-on":
                        entm = entm | (ent_raw & cyc_enter_m)
                    elif cv.get("entry") == "turn only":
                        entm = (entm & ~cyc[None, :]) | (ent_raw & cyc_enter_m)
                    elif cv.get("entry") == "upcycle add-on":
                        lane_ent = ent_raw & cyc_upcycle_by_proven.get(cv.get("proven", 0.20), cyc_upcycle_m)
                        if cv.get("cx_block"):
                            lane_ent = lane_ent & cx_ok_by[cv["cx_block"]["rule"]][:, None]      # no lane entries while the complex is broken
                        entm = entm | lane_ent
                    elif cv.get("entry") == "upcycle only":
                        entm = (entm & ~cyc[None, :]) | (ent_raw & cyc_upcycle_m)
                    if cv.get("peak_exit"):
                        ex = ex | (cyc_peak_m & cyc[None, :])
                        entm = entm & ~(cyc_peak_m & cyc[None, :])
                    if cv.get("cx_block") and cv["cx_block"].get("scope") == "all":
                        entm = entm & ~(cyc[None, :] & ~cx_ok_by[cv["cx_block"]["rule"]][:, None])   # ...and no cyclical entries from the list either
                    if cv.get("cx_exit"):
                        # the same complex breaker as a tighter leash on the cyclicals already held (the PCB keeps the branded ones)
                        ce = cv["cx_exit"]; off = ~cx_ok_by[ce["rule"]][:, None]
                        if ce["mode"] == "caution1":
                            cond = exitm.values                              # the first Caution/Exit day, no 5-day confirmation
                        elif ce["mode"] == "sma50":
                            cond = px_d < sma50_d
                        elif ce["mode"] == "ema20":
                            cond = px_d < ema20_d
                        elif ce["mode"] == "trail15":
                            cond = dd250_d <= -0.15
                        elif ce["mode"] == "flat":
                            cond = np.ones_like(off, dtype=bool)
                        else:
                            raise ValueError(ce["mode"])
                        ex = ex | (cyc[None, :] & off & np.nan_to_num(cond, nan=False).astype(bool))
                    if cv.get("all_exit") == "tcb3":
                        ex = ex | (tcb.values >= 3)
                    if cv.get("cyc_exit"):
                        # Raul, 1 Jan 2027 (Samsung's exit): the cyclicals that never branded still fall 50-60% — a tighter breaker for them
                        ce = cv["cyc_exit"]
                        if ce == "tcb2":
                            extra = tcb.values >= 2
                        elif ce == "tcb3":
                            extra = tcb.values >= 3
                        elif ce.startswith("trail"):
                            extra = dd250_d <= -float(ce[5:]) / 100.0
                        else:
                            raise ValueError(ce)
                        ex = ex | (extra & cyc[None, :])
                    ent_use = entm
                    if cv.get("stop_k"):
                        cyc_use = {k: v for k, v in cv.items() if k not in ("entry", "peak_exit", "cap_industry", "cap_share", "cap_complex", "cap_complex_min", "cyc_exit", "all_exit", "cx_block", "cx_exit", "leash")}
                        if cv.get("mode") in ("trail_idio", "p5c") and "stop_pct" not in cv:
                            cyc_use["stop_pct"] = 0.20
                    elif cv.get("trim_mult") or cv.get("attrib"):
                        cyc_use = {"trim_mult": cv.get("trim_mult"), "trim_scope": cv.get("trim_scope"), "attrib": cv.get("attrib")}
                    if cv.get("leash") and cyc_use is not None:
                        lz_ = cv["leash"]
                        cyc_use["leash"] = {"on": (np.ones(len(cal), dtype=bool) if lz_.get("always") else (cx_run_by[lz_["rule"]] >= int(lz_.get("after", 1)))),
                                            "mode": lz_.get("mode", "sma50"), "exempt_branded": bool(lz_.get("exempt_branded", True)),
                                            **{k_: lz_[k_] for k_ in ("dd", "atr_k", "also_dd") if k_ in lz_}}
                        _gate_d = cyc_upcycle_by_proven.get(cv.get("proven", 0.20), cyc_upcycle_m)
                        if lz_.get("spare_gate"):
                            cyc_use["leash"]["spare"] = np.asarray(_gate_d, dtype=bool)          # the up-cycle gate is open: the leash does not sell
                        if lz_.get("rebuy"):
                            # a name the leash sold comes back once the breaker is off and the close is above the 50-day, while it is still
                            # 5+ sessions into a buy state and still on the list or through the gate
                            cyc_use["leash"]["rebuy_ok"] = (np.asarray(buy_run.values) >= 5) & (np.asarray(mem.values, dtype=bool) | np.asarray(_gate_d, dtype=bool))
                            cyc_use["leash"]["breaker_on"] = ~np.asarray(cx_ok_by[lz_["rule"]], dtype=bool)
                    if cv.get("cap_complex"):
                        cap_use = (cx_codes, (float(cv["cap_complex"]), int(cv.get("cap_complex_min", 4))))
                    elif cv.get("cap_industry") and cv.get("cap_share"):
                        cap_use = (ind_codes, (float(cv["cap_share"]), int(cv["cap_industry"])))
                    elif cv.get("cap_industry"):
                        cap_use = (ind_codes, int(cv["cap_industry"]))
                    elif cv.get("cap_share"):
                        cap_use = (ind_codes, float(cv["cap_share"]))
                elif exit_name == "Caution/Exit or TCB L3":
                    ex = ex_base | ((tcb.values >= 3) & (is_me.values[:, None] if cadence == "month-end" else True))
                elif exit_name.startswith("Caution/Exit or parabolic"):
                    k = float(exit_name.split("parabolic ")[1].split("x")[0])
                    ex = ex_base | (stretch.values >= k)
                    ent_use = ent & ~(stretch.values >= k)                       # and no re-entry while still stretched
                elif exit_name == "Caution/Exit; no entry while extended":
                    ex, ent_use = ex_base, ent & ~extm.values
                elif exit_name.startswith("Caution/Exit; no entry while parabolic"):
                    ex, ent_use = ex_base, ent & ~(stretch.values >= 1.5)
                elif exit_name.startswith("Caution/Exit; max"):
                    ex = ex_base
                    n_cap = int(exit_name.split("max ")[1].split(" ")[0])
                    cap_use = (ind_codes if "industry" in exit_name else sec_codes, n_cap)
                else:
                    ex = ex_base
                if cyc_use is not None and cyc_use.get("attrib") and brk != "storm":
                    if brk == CANON_LEVER:
                        cyc_use["attrib"] = f'{cyc_use["attrib"]} levered'                                    # own attribution file per breaker
                    elif brk == "storm, 2x in V windows":
                        cyc_use["attrib"] = f'{cyc_use["attrib"]} V2x'
                    else:
                        cyc_use["attrib"] = None                                                              # no attribution file for the other leverage variants
                lever = lever_by.get(brk)
                vmult = V_VARIANTS.get(brk)
                fresh2x = BEAR_FRESH.get(brk)                       # None, or which bear-window end the fresh-confirmation 2x uses
                sticky = brk.split("sticky re-entry ")[1] if "sticky re-entry" in brk else None
                core_key = brk.split("franchise core ")[1] if "franchise core" in brk else None
                if brk == "storm + book ladder -15/-20":
                    ref = curves.get((spec, cadence, "Caution/Exit", "monthly EW", "storm"))
                    if ref is None:
                        continue
                    eq_ref = (1 + ref).cumprod().reindex(cal).ffill().fillna(1.0)
                    mult = drawdown_ladder(eq_ref, -0.15, -0.20).shift(1).fillna(1.0).values
                    expo_prev = expo_prev_by["storm"] * mult
                elif brk.startswith("storm 2x V windows"):
                    expo_prev = expo_prev_by["storm, 2x in V windows"]             # market-level 2x in the V windows, plus the bear rule
                elif lever is not None or vmult is not None or fresh2x is not None or sticky is not None or core_key is not None:
                    expo_prev = expo_prev_by["storm"]
                else:
                    expo_prev = expo_prev_by[brk]
                vset = v_by_day_sets["bear" if "bear recoveries" in brk else ("index" if brk.endswith("index exit") else "stock")]
                ncap = NAME_CAP_LEVERS.get(brk)
                dg = ({"gross": np.zeros(n_d), "max_name": np.zeros(n_d), "n": np.zeros(n_d, dtype=int)}
                      if (exit_name == CANON_LANE and cadence == "daily, 5-day confirmation" and rebal == "monthly EW" and (brk == PREV_CANON_LEVER or brk in NAME_CAP_LEVERS)) else None)
                r, tr, npos = simulate(ent_use, ex, expo_prev, rebal, lever, vmult, vset, fresh2x, sticky, core_key, cap_use, cyc_use, name_cap=ncap, diag=dg)
                if dg is not None:
                    try:
                        _lv = pd.DataFrame({"positions": dg["n"], "gross": dg["gross"], "largest_name": dg["max_name"], "return": r.reindex(cal).values}, index=cal).iloc[start_i:]
                        _lv = _lv[_lv["gross"] > 1.0 + 1e-9]
                        _lv.to_csv(RESULTS / f"leverage_book_{'nocap' if brk == PREV_CANON_LEVER else ('canon' if brk == CANON_LEVER else 'cap' + str(int(ncap * 100)))}.csv")
                    except Exception as _e:
                        print(f"[lever] book diagnostics not written: {_e}")
                key = (spec, cadence, exit_name, rebal, brk)
                st = _dstats(r)
                st.update({"Trades": len(tr), "Win rate": (tr["ret"] > 0).mean() if len(tr) else np.nan, "Avg trade": tr["ret"].mean() if len(tr) else np.nan,
                           "Median trade": tr["ret"].median() if len(tr) else np.nan, "P(trade +50%)": (tr["ret"] >= 0.5).mean() if len(tr) else np.nan,
                           "P(trade -30%)": (tr["ret"] <= -0.3).mean() if len(tr) else np.nan,
                           "Avg days held": tr["days"].mean() if len(tr) else np.nan, "Median days held": tr["days"].median() if len(tr) else np.nan,
                           "Avg positions": npos[start_i:][npos[start_i:] > 0].mean() if (npos[start_i:] > 0).any() else 0.0,
                           "List size": n_members})
                results[key] = st
                curves[key] = r
                trade_logs[key] = tr
                if (cadence == "daily, 5-day confirmation" and rebal == "monthly EW" and exit_name in DELAY_CHECK
                        and (brk == "storm" or ((brk == PREV_CANON_LEVER or brk in NAME_CAP_LEVERS) and exit_name == CANON_LANE))):
                    # sanity check: the same rule with every trade one close later than decided
                    # its own attribution file: the delayed run used to overwrite the file of the run at the signal's close
                    cyc_d = ({**cyc_use, "attrib": f'{cyc_use["attrib"]} next close'} if (cyc_use is not None and cyc_use.get("attrib")) else cyc_use)
                    r_d, tr_d, npos_d = simulate(ent_use, ex, expo_prev, rebal, lever, vmult, vset, fresh2x, sticky, core_key, cap_use, cyc_d, delay=1, name_cap=ncap)
                    st_d = _dstats(r_d)
                    st_d.update({"Trades": len(tr_d), "Win rate": (tr_d["ret"] > 0).mean() if len(tr_d) else np.nan, "Avg trade": tr_d["ret"].mean() if len(tr_d) else np.nan,
                                 "Median trade": tr_d["ret"].median() if len(tr_d) else np.nan, "P(trade +50%)": (tr_d["ret"] >= 0.5).mean() if len(tr_d) else np.nan,
                                 "P(trade -30%)": (tr_d["ret"] <= -0.3).mean() if len(tr_d) else np.nan,
                                 "Avg days held": tr_d["days"].mean() if len(tr_d) else np.nan, "Median days held": tr_d["days"].median() if len(tr_d) else np.nan,
                                 "Avg positions": npos_d[start_i:][npos_d[start_i:] > 0].mean() if (npos_d[start_i:] > 0).any() else 0.0,
                                 "List size": n_members})
                    key_d = (spec, cadence, exit_name, rebal, brk + " [executed one close later]")
                    results[key_d] = st_d; curves[key_d] = r_d; trade_logs[key_d] = tr_d
        print(f"[daily] {spec} done {time.time() - t0:.0f}s")
    spx_d = spx_ret.iloc[int(np.searchsorted(cal.values, np.datetime64(sim_start))):]
    sts = _dstats(spx_d)
    # table
    md.append("| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |\n|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for (spec, cad, exn, rebal, brk), st in results.items():
        if not st:
            continue
        md.append(f"| {spec} | {cad} | {exn} | {rebal} | {brk} | {st['CAGR'] * 100:+.1f}% | {st['MaxDD'] * 100:.1f}% | {pd.Timestamp(st['MaxDD date']).date()} | {st['Sharpe']:.2f} | {st['Trades']} | "
                  f"{st['Win rate'] * 100:.0f}% | {st['Avg trade'] * 100:+.1f}% | {st['Median trade'] * 100:+.1f}% | {st['P(trade +50%)'] * 100:.0f}% | {st['P(trade -30%)'] * 100:.0f}% | "
                  f"{st['Median days held']:.0f} / {st['Avg days held']:.0f} | {st['Avg positions']:.1f} | {st['List size']:.0f} |")
    md.append(f"| S&P 500 | | | | | {sts['CAGR'] * 100:+.1f}% | {sts['MaxDD'] * 100:.1f}% | {pd.Timestamp(sts['MaxDD date']).date()} | {sts['Sharpe']:.2f} | | | | | | | | | |")
    # calendar years for the headline configurations, Caution/Exit
    for cad_h, reb_h in (("daily, 5-day confirmation", "monthly EW"), ("month-end", "monthly EW"), ("daily, 5-day confirmation", "drift")):
        md.append(f"\n**Calendar years ({cad_h}; weights {reb_h}; exit on Caution/Exit; storm breaker):**\n")
        yr = pd.DataFrame({spec: (1 + curves[(spec, cad_h, 'Caution/Exit', reb_h, 'storm')]).groupby(curves[(spec, cad_h, 'Caution/Exit', reb_h, 'storm')].index.year).prod() - 1
                           for (spec, cad, exn, reb, brk) in results if cad == cad_h and exn == "Caution/Exit" and reb == reb_h and brk == "storm"})
        yr["S&P 500"] = (1 + spx_d).groupby(spx_d.index.year).prod() - 1
        md.append("| Year | " + " | ".join(yr.columns) + " |\n|---|" + "---:|" * len(yr.columns))
        for y, row in yr.iterrows():
            md.append(f"| {y} | " + " | ".join(f"{v * 100:+.1f}%" for v in row.values) + " |")
    # crashes: 12 months after each trough
    md.append("\n**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):\n")
    hdr = [f"{c['peak'].date()} → {c['trough'].date()} ({c['depth'] * 100:.0f}%)" for c in crashes]
    md.append("| Rule | Cadence | Weights held | Breaker | " + " | ".join(hdr) + " | Average |\n|---|---|---|---|" + "---:|" * (len(hdr) + 1))
    for (spec, cad, exn, reb, brk), r in curves.items():
        if exn != "Caution/Exit":
            continue
        vals = []
        for c in crashes:
            seg = r.loc[c["trough"] + pd.Timedelta(days=1): c["trough"] + pd.Timedelta(days=365)]
            vals.append((1 + seg).prod() - 1 if (r.index[-1] - c["trough"]).days >= 300 else np.nan)
        md.append(f"| {spec} | {cad} | {reb} | {brk} | " + " | ".join("" if np.isnan(v) else f"{v * 100:+.1f}%" for v in vals) + f" | {np.nanmean(vals) * 100:+.1f}% |")
    # the fall inside each crash window (portfolio peak to trough between the index peak and trough), per breaker
    md.append("\n**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):\n")
    md.append("| Rule | Breaker | " + " | ".join(hdr) + " |\n|---|---|" + "---:|" * len(hdr))
    for (spec, cad, exn, reb, brk), r in curves.items():
        if exn != "Caution/Exit" or cad != "daily, 5-day confirmation" or reb != "monthly EW":
            continue
        eq = (1 + r).cumprod()
        vals = []
        for c in crashes:
            seg = eq.loc[c["peak"]:c["trough"]]
            vals.append((seg / seg.cummax() - 1).min() if len(seg) else np.nan)
        md.append(f"| {spec} | {brk} | " + " | ".join("" if np.isnan(v) else f"{v * 100:.1f}%" for v in vals) + " |")
    for name, ser in (("storm", breakers["storm"]), ("storm + trend half", breakers["storm + trend half"]), ("trend half", breakers["trend half"]),
                      ("storm + NDX ladder -10/-15", breakers["storm + NDX ladder -10/-15"]), ("storm + NDX ladder -12/-20", breakers["storm + NDX ladder -12/-20"]),
                      ("storm, V-shape 2x all", breakers["storm, V-shape 2x all"])):
        vals = [ser.loc[c["peak"]:c["trough"]].mean() for c in crashes]
        md.append(f"| exposure: {name} (mean in window) | | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    vals = []
    for c in crashes:
        seg = (1 + spx_d).cumprod().loc[c["peak"]:c["trough"]]
        vals.append((seg / seg.cummax() - 1).min() if len(seg) else np.nan)
    md.append("| S&P 500 | | " + " | ".join("" if np.isnan(v) else f"{v * 100:.1f}%" for v in vals) + " |")
    vals = []
    for c in crashes:
        seg = spx_d.loc[c["trough"] + pd.Timedelta(days=1): c["trough"] + pd.Timedelta(days=365)]
        vals.append((1 + seg).prod() - 1 if (spx_d.index[-1] - c["trough"]).days >= 300 else np.nan)
    md.append("| S&P 500 | | | | " + " | ".join("" if np.isnan(v) else f"{v * 100:+.1f}%" for v in vals) + f" | {np.nanmean(vals) * 100:+.1f}% |")
    # Mega-winner capture (Raul, 31 Dec 20:51 MTY): do the exit / re-entry rules lose the +1,000% names?
    for cap_brk in ("storm", "storm, sticky re-entry G30.Q75") + tuple(f"storm, franchise core {k}" for k in fr_daily):
      cap_key = (V_SPECS[0], "daily, 5-day confirmation", "Caution/Exit", "monthly EW", cap_brk)
      if cap_key in trade_logs and len(trade_logs[cap_key]):
        tr = trade_logs[cap_key].copy()
        tr["exit_f"] = pd.to_datetime(tr["exit"]).fillna(pd.Timestamp(cal[-1]))
        px_all = closes_ff[tickers].reindex(cal)
        rows = []
        for t, g in tr.groupby("ticker"):
            g = g.sort_values("entry")
            first, last = pd.Timestamp(g["entry"].min()), pd.Timestamp(g["exit_f"].max())
            px = px_all[t].loc[first:last].dropna()
            if len(px) < 120:
                continue
            bh = px.iloc[-1] / px.iloc[0] - 1.0
            strat = float(np.prod(1.0 + g["ret"].values) - 1.0)
            span = max((last - first).days, 1)
            held = int(g["days"].sum())
            # re-entries: the next entry price vs the previous exit price
            reb = []
            ent_px = px_all[t].reindex(pd.to_datetime(g["entry"])).values
            ex_px = px_all[t].reindex(g["exit_f"]).values
            for k in range(1, len(g)):
                if np.isfinite(ent_px[k]) and np.isfinite(ex_px[k - 1]) and ex_px[k - 1] > 0:
                    reb.append(ent_px[k] / ex_px[k - 1] - 1.0)
            rows.append({"ticker": t, "first_entry": first.date(), "last_exit": last.date(), "span_years": span / 365.25, "trades": len(g),
                         "share_of_time_held": held / span, "buy_and_hold": bh, "strategy_compounded": strat,
                         "capture": (np.log1p(strat) / np.log1p(bh)) if bh > 0 and strat > -1 else np.nan,
                         "stock_max_dd": float((px / px.cummax() - 1.0).min()), "worst_trade": float(g["ret"].min()), "best_trade": float(g["ret"].max()),
                         "median_rebuy_vs_exit": float(np.median(reb)) if reb else np.nan, "rebuys_higher": float(np.mean(np.array(reb) > 0)) if reb else np.nan})
        cap = pd.DataFrame(rows).sort_values("buy_and_hold", ascending=False)
        if len(cap):
            cap.to_csv(RESULTS / f"capture_{selection.slug(V_SPECS[0])}_{cap_brk.replace('storm, ', '').replace(' ', '_').replace('/', '-') if cap_brk != 'storm' else 'storm'}.csv", index=False)
            big = cap[cap["buy_and_hold"] >= 5.0]
            md.append(f"\n**Mega-winner capture — {V_SPECS[0]}, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: {cap_brk}.** "
                      f"Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = "
                      f"log-return share. Names with buy-and-hold ≥ +500% over their span: {len(big)}; median capture {big['capture'].median() * 100:.0f}%, "
                      f"median share of time held {big['share_of_time_held'].median() * 100:.0f}%, median round trips {big['trades'].median():.0f}, "
                      f"median re-buy price vs the previous exit {big['median_rebuy_vs_exit'].median() * 100:+.1f}% "
                      f"({big['rebuys_higher'].median() * 100:.0f}% of re-entries above the exit price), median worst stock drawdown in the span "
                      f"{big['stock_max_dd'].median() * 100:.0f}% vs median worst trade {big['worst_trade'].median() * 100:.0f}%.\n")
            _pc = lambda v: "" if pd.isna(v) else f"{v * 100:.0f}%"      # noqa: E731
            _pcs = lambda v: "" if pd.isna(v) else f"{v * 100:+.0f}%"    # noqa: E731
            md.append("| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for _, x in cap.head(30).iterrows():
                md.append(f"| {x['ticker']} | {x['first_entry']} → {x['last_exit']} | {x['span_years']:.1f} | {x['trades']} | {x['share_of_time_held'] * 100:.0f}% | "
                          f"{x['buy_and_hold'] * 100:+.0f}% | {x['strategy_compounded'] * 100:+.0f}% | {_pc(x['capture'])} | "
                          f"{x['stock_max_dd'] * 100:.0f}% | {x['worst_trade'] * 100:+.0f}% | {x['best_trade'] * 100:+.0f}% | "
                          f"{_pcs(x['median_rebuy_vs_exit'])} |")
    # franchise roster: which names carried the status, and when
    for fname, fdf in (franchise or {}).items():
        if not len(fdf):
            continue
        fdf = fdf.loc[fdf.index >= sim_start]
        rows = []
        for t in fdf.columns:
            col = fdf[t]
            if not col.any():
                continue
            on = col[col]
            rows.append({"ticker": t, "first": on.index[0].date(), "last": on.index[-1].date(), "months": int(col.sum()),
                         "years": ", ".join(str(y) for y in sorted(set(on.index.year)))})
        if not rows:
            md.append(f"\n**Franchise roster ({fname})** — no name met the test inside the simulated window.\n")
            continue
        ros = pd.DataFrame(rows).sort_values("months", ascending=False)
        ros.to_csv(RESULTS / f"franchise_roster_{fname.replace(' ', '_')}.csv", index=False)
        n_by_year = fdf.groupby(fdf.index.year).apply(lambda x: int(x.any(axis=0).sum()))
        md.append(f"\n**Franchise roster ({fname})** — names that met the test at some month-end; names flagged per year: "
                  + ", ".join(f"{y}: {n}" for y, n in n_by_year.items()) + ". Longest-standing:\n")
        md.append("| Ticker | First | Last | Month-ends flagged | Years |\n|---|---|---|---:|---|")
        for _, x in ros.head(40).iterrows():
            md.append(f"| {x['ticker']} | {x['first']} | {x['last']} | {x['months']} | {x['years']} |")
    # V-shape channel: the trades, episode by episode (the example Raul asked for), and the log
    if v_log:
        allv = pd.concat([df.assign(config=k) for k, df in v_log.items() if len(df)], ignore_index=True) if any(len(df) for df in v_log.values()) else pd.DataFrame()
        if len(allv):
            allv.to_csv(RESULTS / "vshape_trades.csv", index=False)
            md.append("\n**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — "
                      "with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). "
                      "Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).\n")
            ex_key = next((k for k in v_log if k.endswith("storm + V 2x top-quartile") and k.startswith(V_SPECS[0] + " |")), None)
            if ex_key is not None and len(v_log[ex_key]):
                d0 = v_log[ex_key].copy()
                md.append(f"Episodes for {V_SPECS[0]} (names on the list at entry; returns unlevered, per trade):\n")
                md.append("| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |\n|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
                for ep, g in d0.groupby("episode"):
                    days = (pd.to_datetime(g["exit"]).fillna(pd.Timestamp(cal[-1])) - pd.to_datetime(g["entry"])).dt.days
                    md.append(f"| {ep} | {len(g)} | {(g['via'] == 'third').sum()} / {(g['via'] == 'db').sum()} | {g['fall'].median() * 100:.0f}% | {g['stop_gap'].median() * 100:.1f}% | "
                              f"{(g['ret'] > 0).mean() * 100:.0f}% | {g['ret'].mean() * 100:+.1f}% | {g['ret'].median() * 100:+.1f}% | {(g['reason'] == 'stop').sum()} | {(g['reason'] == 'peak').sum()} | "
                              f"{(g.get('after', pd.Series(dtype=object)) == 'kept 1x').sum()} | {int(g['top_quartile'].sum())} | {days.median():.0f} |")
                md.append(f"\nThe trades, {V_SPECS[0]} (multiplier under '2x top-quartile'):\n")
                md.append("| Episode | Ticker | Stock peak (date) | Low (date) | Fall | Via | Entry (date, price) | Stop gap | Exit (date, price) | Reason | Return | Top quartile | Mult |\n|---|---|---|---|---:|---|---|---:|---|---|---:|---|---:|")
                for _, x in d0.sort_values(["episode", "entry"]).iterrows():
                    md.append(f"| {x['episode']} | {x['ticker']} | {x['stock_peak']:.2f} ({pd.Timestamp(x['stock_peak_day']).date()}) | {x['low']:.2f} ({pd.Timestamp(x['low_day']).date()}) | "
                              f"{x['fall'] * 100:.0f}% | {x['via']} | {pd.Timestamp(x['entry']).date()}, {x['entry_px']:.2f} | {x['stop_gap'] * 100:.1f}% | "
                              f"{'open' if pd.isna(x['exit']) else pd.Timestamp(x['exit']).date()}, {x['exit_px']:.2f} | {x['reason']} | {x['ret'] * 100:+.1f}% | {'yes' if x['top_quartile'] else ''} | {x['mult']:.0f}x |")
    # persist
    pd.DataFrame({f"{spec} | {cad} | {exn} | {reb} | {brk}": r for (spec, cad, exn, reb, brk), r in curves.items()}).to_csv(RESULTS / "daily_curves.csv")
    _slug_index: List[Dict[str, Any]] = []
    for (spec, cad, exn, reb, brk), tr in trade_logs.items():
        if exn in CYC_VARIANTS and brk == "storm" and len(tr) and spec in HEADLINE_SPECS:
            tr2 = tr.copy()
            tr2["cyclical"] = tr2["ticker"].map(dict(zip(tickers, cyc)))
            tr2.to_csv(RESULTS / f"cyc_trades_{selection.slug(spec)}_{_slugify(exn)}.csv", index=False)
            _slug_index.append({"variant": exn, "file": f"cyc_trades_{selection.slug(spec)}_{_slugify(exn)}.csv", "trades": len(tr2)})
    if _slug_index:
        pd.DataFrame(_slug_index).to_csv(RESULTS / "cyc_trades_index.csv", index=False)
    # when did the turn gate open and the peak signature fire, name by name (the check against what Raul knows from the memory cycle)
    try:
        rows_c = []
        for j, t in enumerate(tickers):
            if not cyc[j]:
                continue
            for label, M in (("turn", cyc_enter_m), ("upcycle", cyc_upcycle_m), ("peak", cyc_peak_m), ("late", cyc_late_m)):
                v = M[:, j]
                if not v.any():
                    continue
                on = np.flatnonzero(v & ~np.concatenate([[False], v[:-1]]))
                off = np.flatnonzero(~v & np.concatenate([[False], v[:-1]]))
                for k, a in enumerate(on):
                    b = off[off > a]
                    rows_c.append({"ticker": t, "signal": label, "from": cal[a].date(), "to": (cal[b[0]].date() if len(b) else None),
                                   "close_from": float(px_d[a, j]) if np.isfinite(px_d[a, j]) else np.nan,
                                   "close_to": float(px_d[b[0], j]) if len(b) and np.isfinite(px_d[b[0], j]) else np.nan})
        if rows_c:
            pd.DataFrame(rows_c).sort_values(["ticker", "from"]).to_csv(RESULTS / "cyclical_signals.csv", index=False)
    except Exception as ex_c:
        print(f"[daily] cyclical signal table failed: {ex_c}")
    for (spec, cad, exn, reb, brk), tr in trade_logs.items():
        if exn == "Caution/Exit" and reb == "drift" and brk == "storm" and len(tr):      # trades do not depend on how weights are held
            slug = {"daily": "daily", "daily, 3-day confirmation": "conf3", "daily, 5-day confirmation": "conf5", "daily, 5-day confirmation, list join": "conf5join",
                    "daily, Breakout/Pullback/Ignition events only": "events", "month-end": "monthend"}[cad]
            tr.to_csv(RESULTS / f"daily_trades_{selection.slug(spec)}_{slug}.csv", index=False)
    pd.DataFrame([{"weights": k[0], "cadence": k[1], "exit": k[2], "weights_held": k[3], "breaker": k[4], **v} for k, v in results.items()]).to_csv(RESULTS / "daily_sims.csv", index=False)
    print(f"[daily] all vectors done in {time.time() - t0:.0f}s")
    return md


INTL_REGION_CODES = {"eu": "Europe", "caau": "Canada and Australia", "jp": "Japan", "krtw": "Korea and Taiwan", "hkcn": "Hong Kong and China",
                     "in": "India", "ilsg": "Israel and Singapore", "emx": "other emerging markets"}
_INTL_SUFFIX = {"T": "jp", "KS": "krtw", "KQ": "krtw", "TW": "krtw", "TWO": "krtw", "HK": "hkcn", "SS": "hkcn", "SZ": "hkcn", "NS": "in", "BO": "in",
                "L": "eu", "PA": "eu", "DE": "eu", "F": "eu", "AS": "eu", "MI": "eu", "MC": "eu", "SW": "eu", "ST": "eu", "CO": "eu", "HE": "eu", "OL": "eu",
                "BR": "eu", "LS": "eu", "VI": "eu", "IR": "eu", "TO": "caau", "V": "caau", "NE": "caau", "AX": "caau", "NZ": "caau", "TA": "ilsg", "SI": "ilsg"}


def intl_region_code(ticker: str) -> str:
    """Region of a listing by its Yahoo suffix: 'us' for a US listing (no suffix, or a one-letter share class)."""
    if "." not in ticker:
        return "us"
    suf = ticker.rsplit(".", 1)[1].upper()
    if len(suf) == 1 and suf in ("A", "B", "C"):
        return "us"
    return _INTL_SUFFIX.get(suf, "emx")


def run(args) -> None:
    t_all = time.time()
    uni = build_universe(limit=args.limit, us_only=args.us_only)
    if getattr(args, "intl_set", "all") == "dm" and "SourceFund" in uni.columns:
        # international test, developed markets only: the canon names (US listings + mapped ADRs) plus the MSCI World names on
        # their home listings; emerging-market home listings (India, Taiwan, Korea, China, Brazil …) stay out
        from universe import ADR_MAP as _AM
        keep_ = uni["is_us"] | uni["Ticker"].isin(list(_AM)) | (uni["SourceFund"].astype(str) == "IWDA")
        print(f"[universe] --intl-set dm: {int((~keep_).sum())} emerging-market home listings left out, {int(keep_.sum())} names kept")
        uni = uni[keep_].reset_index(drop=True)
    _iset = str(getattr(args, "intl_set", "all"))
    if _iset.startswith("add:") and "is_us" in uni.columns:
        # country by country (Raul, 1 Jan 2027 21:43 MTY: "is it only for developed countries … let's check these"): today's
        # universe (US listings + the foreign names traded through a mapped listing) plus the home listings of the named regions
        from universe import ADR_MAP as _AM
        _want = {c_ for c_ in _iset[4:].split("+") if c_ and c_ != "none"}
        _bad = _want - set(INTL_REGION_CODES)
        if _bad:
            raise SystemExit(f"--intl-set: unknown region code(s) {sorted(_bad)}; known: {sorted(INTL_REGION_CODES)}")
        _code = uni["Ticker"].map(intl_region_code)
        _today = uni["is_us"] | uni["Ticker"].isin(list(_AM))
        keep_ = _today | _code.isin(list(_want))
        print(f"[universe] --intl-set {_iset}: today's universe {int(_today.sum())} names + {int((keep_ & ~_today).sum())} home listings "
              f"({', '.join(f'{INTL_REGION_CODES[c_]} {int(((_code == c_) & ~_today).sum())}' for c_ in sorted(_want)) or 'none'}); {int((~keep_).sum())} left out")
        uni = uni[keep_].reset_index(drop=True)
    tickers = uni["Ticker"].tolist()
    from universe import ADR_MAP as _AM_REF
    _ref_set = set(uni.loc[uni["is_us"].astype(bool) | uni["Ticker"].isin(list(_AM_REF)), "Ticker"]) if "is_us" in uni.columns else set(tickers)
    download_prices(tickers + list(BENCH), skip_download=args.skip_download)
    # keep 3 years of history before the first simulation date (lookbacks need < 2y)
    prices = load_prices(tickers, since=f"{args.start_year - 3}-01-01")
    intl = args.fmp_scope == "all"
    fxon = intl or bool(getattr(args, "usd", True))       # 1 Jan 2027: every non-USD listing in USD (ADR-mapped names included), unless --no-usd
    fx: Dict[str, pd.Series] = {}
    smap: Dict[str, str] = {}
    if intl:
        # local listings get their FMP statement symbol. With the verified map (config/symbol_map.csv, written by tools/match_symbols.py
        # and reviewed: identity by ISIN, or by name and price) a name takes the symbol that was matched to it and a name without a
        # verified match gets NO fundamentals — never a symbol that might be another company's. Without the map: the suffix rule,
        # as before 1 Jan 2027 (Raul: the index's codes do not always match FMP's or Yahoo's).
        smap = load_symbol_map()
        if smap:
            uni["fmp_symbol"] = [smap.get(t) or (fs if isinstance(fs, str) and fs else None) for t, fs in zip(uni["Ticker"], uni["fmp_symbol"])]
            print(f"[fmp] verified symbol map: {len(smap)} names; universe names with a symbol {int(uni['fmp_symbol'].notna().sum())} of {len(uni)}; "
                  f"without a verified match (no fundamentals) {int(uni['fmp_symbol'].isna().sum())}")
        else:
            print("[fmp] NO verified symbol map (config/symbol_map.csv): FMP symbols by the suffix rule — unverified")
            uni["fmp_symbol"] = [fs if isinstance(fs, str) and fs else backtest_fmp_symbol(t) for t, fs in zip(uni["Ticker"], uni["fmp_symbol"])]
    closes_local: Optional[pd.DataFrame] = None
    if fxon:
        fx = load_fx(sorted({ticker_ccy(t) for t in tickers}), skip_download=args.skip_download)
        print(f"[fx] {len(fx)} currencies; converting {sum(1 for t in prices if ticker_ccy(t) != 'USD')} local listings to USD")
        # the stock's own tape (local currency) is kept for the parabolic stops: a currency move during a shock is not the stock's doing
        closes_local = pd.DataFrame({t: d["Close"].astype("float64") for t, d in prices.items() if ticker_ccy(t) != "USD"}).sort_index()
        prices = prices_to_usd(prices, fx)
    bench = {}
    for b in BENCH:
        p = _price_path(b)
        if p.exists():
            d = pd.read_parquet(p)
            if len(d):
                bench[b] = d["Close"]
    if "^GSPC" not in bench:
        raise SystemExit("benchmark ^GSPC missing")
    spx = bench["^GSPC"]

    # fundamentals
    fmp_syms = sorted(set(uni.loc[uni["fmp_symbol"].notna(), "fmp_symbol"]))
    if intl and not smap:
        fmp_syms = sorted(set(fmp_syms) | {backtest_fmp_symbol(t) for t in tickers})
    fund_raw = fetch_fundamentals(fmp_syms, os.environ.get("FMP_API_KEY", "").strip(), skip_download=args.skip_download)
    rev_raw = fetch_revisions(fmp_syms, os.environ.get("FMP_API_KEY", "").strip(), skip_download=args.skip_download) if not args.no_revisions else {}
    if getattr(args, "fetch_only", False):
        # the private store's downloader (tools/private_store.py): prices, FX and statements are on disk now — no simulation
        n_inc = sum(1 for r in fund_raw.values() if isinstance(r.get("income"), list) and r["income"])
        print(f"[fetch-only] prices for {len(prices)} tickers; statements for {n_inc} of {len(fmp_syms)} symbols; nothing simulated")
        return
    cov = fundamentals_coverage(fund_raw)
    cov.to_csv(RESULTS / "fundamentals_coverage.csv", index=False)
    print("[fmp] coverage: symbols", len(cov), "| with >=8 quarters:", int((cov.n_income_q >= 8).sum()),
          "| median first income date:", _median_str(cov.first_income))

    # quarters per ticker (ticker -> fmp symbol)
    quarters: Dict[str, List[Dict[str, Any]]] = {}
    for _, r in uni.iterrows():
        s = r["fmp_symbol"]
        if not s or s not in fund_raw:
            continue
        rec = fund_raw[s]
        q = gs.quarters_from_fmp(rec.get("income") if isinstance(rec.get("income"), list) else None,
                                 rec.get("balance") if isinstance(rec.get("balance"), list) else None,
                                 rec.get("cashflow") if isinstance(rec.get("cashflow"), list) else None,
                                 rec.get("earnings") if isinstance(rec.get("earnings"), list) else None)
        if len(q) >= 4:
            quarters[r["Ticker"]] = q
    print(f"[fund] {len(quarters)} tickers with >= 4 quarters of FMP fundamentals")
    # reporting currency per ticker (FMP's reportedCurrency on the latest income statement) → the $100m revenue gate in USD
    rep_ccy: Dict[str, str] = {}
    if fxon:
        for _, r in uni.iterrows():
            rec = fund_raw.get(r["fmp_symbol"]) if r["fmp_symbol"] else None
            inc = rec.get("income") if isinstance(rec, dict) else None
            if isinstance(inc, list) and inc and isinstance(inc[0], dict):
                rep_ccy[r["Ticker"]] = str(inc[0].get("reportedCurrency") or ticker_ccy(r["Ticker"]))
        print(f"[fx] reporting currencies: {pd.Series(list(rep_ccy.values())).value_counts().head(8).to_dict()}")

    def usd_rate(ccy: str, d: pd.Timestamp) -> float:
        if ccy in ("USD", "", None):
            return 1.0
        ser = fx.get("GBp" if ccy == "GBp" else ccy)
        if ser is None:
            return np.nan
        v = ser[ser.index <= d]
        return float(v.iloc[-1]) if len(v) else np.nan

    # growth in US dollars (Raul, 2 Jan 2027: "adjust for inflation"): for a company that does not report in dollars, every
    # quarter's revenue converted at that quarter's end, so that growth made of its currency's inflation does not count
    quarters_usd: Dict[str, List[Dict[str, Any]]] = {}
    if fxon:
        # exchange rates for reporting currencies that are not a listing's own (a Chinese company listed in New York reports in yuan)
        _miss = sorted({("GBP" if c_ == "GBp" else c_) for c_ in rep_ccy.values() if c_ not in ("USD", "", None)} - set(fx))
        if _miss:
            fx.update(load_fx(_miss, skip_download=args.skip_download))
            print(f"[fx] reporting currencies without a listing of their own: {_miss}; loaded {[c_ for c_ in _miss if c_ in fx]}")
        for t_, qs_ in quarters.items():
            ccy_ = rep_ccy.get(t_, ticker_ccy(t_))
            if ccy_ in ("USD", "", None):
                continue
            ser_ = fx.get("GBp" if ccy_ == "GBp" else ccy_)
            if ser_ is None or not len(ser_):
                quarters_usd[t_] = []                     # no exchange-rate history: no dollar growth, the name cannot clear a dollar bar
                continue
            ix_ = ser_.index.values.astype("datetime64[ns]"); vv_ = ser_.values.astype(float)
            out_ = []
            for q_ in qs_:
                rv_ = q_.get("revenue")
                k_ = int(np.searchsorted(ix_, np.datetime64(pd.Timestamp(q_["period_end"])), side="right")) - 1
                out_.append({**q_, "revenue": (rv_ * vv_[k_]) if (rv_ not in (None, 0) and k_ >= 0 and np.isfinite(vv_[k_])) else None})
            quarters_usd[t_] = out_
        print(f"[fx] dollar growth: {len(quarters_usd)} companies reporting in another currency ({sum(1 for v in quarters_usd.values() if not v)} without an exchange-rate history)")
    USD_FEATS = ("g_q", "g_ttm", "g_3y", "accel", "share15_8q", "consistency_8q")

    # technical frames
    t0 = time.time()
    tech: Dict[str, pd.DataFrame] = {}
    states: Dict[str, pd.Series] = {}
    SLIM = ["close", "sma200", "sma150", "ema20", "atr", "mom12_1", "rs63", "dd252"]
    for t, d in prices.items():
        try:
            tf = gs.technical_frame(d.astype("float64"), spx)
            st, ext = gs.state_series(tf)
            slim = tf[SLIM].copy()
            slim["state"] = st
            slim["extended"] = ext
            try:
                vol = d["Volume"].astype("float64").reindex(slim.index)
                slim["volr50"] = (vol / vol.rolling(50, min_periods=20).median().replace(0, np.nan)).astype("float32")
            except Exception:
                slim["volr50"] = np.nan
            try:
                slim["tcb"] = gs.tcb_levels(d).reindex(slim.index).ffill().fillna(0).astype("int8")
            except Exception as ex:
                print(f"[tcb] {t}: {ex}")
                slim["tcb"] = 0
            tech[t] = slim
        except Exception as ex:
            print(f"[tech] {t}: {ex}")
    print(f"[tech] frames for {len(tech)} tickers in {time.time() - t0:.0f}s")

    # wide close matrix on a union calendar (for forward returns and peaks)
    closes = pd.DataFrame({t: d["Close"].astype("float64") for t, d in prices.items()}).sort_index()
    closes = closes[closes.index >= pd.Timestamp(f"{args.start_year - 2}-01-01")]
    # data-glitch filter: a daily move beyond +150% / -70% is a bad print or a corporate-action
    # artefact in the adjusted series, not a return — drop the ticker from all return analyses
    dr = closes.pct_change()
    glitch = [t for t in closes.columns if ((dr[t] > 1.5) | (dr[t] < -0.7)).any()]
    # the cyclical complex index by the live engine's definition (gc_lane.py; 1 Jan 2027, after the parity test): every cyclical name
    # on its own tape — local currency, a bad print masked for that day only — built here, before bad-print tickers are dropped from
    # the trading universe (a bad TWD/USD print had taken TSMC and MediaTek out of the index; the live index has 62 names, this had 46)
    _ind0 = dict(zip(uni["Ticker"], uni["industry"]))
    cx_closes = pd.DataFrame({t: (closes_local[t] if (closes_local is not None and t in closes_local.columns) else d["Close"]).astype("float64")
                              for t, d in prices.items() if gs.is_cyclical(_ind0.get(t), t)}).sort_index()
    print(f"[complex] index inputs: {cx_closes.shape[1]} cyclical names on their own tape")
    if glitch:
        print(f"[prices] dropping {len(glitch)} tickers with price glitches: {glitch[:15]}{' …' if len(glitch) > 15 else ''}")
        closes = closes.drop(columns=glitch)
        for t in glitch:
            prices.pop(t, None)
            tech.pop(t, None)
    calendar = closes.index
    closes_ff = closes.ffill()
    closes_local_ff = closes_local.reindex(calendar).ffill() if closes_local is not None and len(closes_local) else None
    spx_al = spx.reindex(calendar).ffill()
    # market regime: TCB-lite on the index itself and the plain 200-DMA test
    spx_tcb = pd.Series(0, index=calendar, dtype="int8")
    spx_above200 = pd.Series(True, index=calendar)
    try:
        spx_df = pd.read_parquet(_price_path("^GSPC"))
        spx_tcb = gs.tcb_levels(spx_df).reindex(calendar).ffill().fillna(0).astype("int8")
        spx_above200 = (spx_df["Close"] > spx_df["Close"].rolling(200).mean()).reindex(calendar).ffill().fillna(True)
    except Exception as ex:
        print(f"[regime] S&P regime series failed: {ex}")
    last_full = (pd.Timestamp.today().normalize() - pd.offsets.MonthEnd(1)).date()
    dates = month_ends(dt.date(args.start_year, 12, 1), last_full, calendar)
    print(f"[sim] {len(dates)} month-ends from {dates[0].date()} to {dates[-1].date()}")
    # Forward returns are measured month-end to month-end (1 / 3 / 6 / 12 calendar months), the same way the
    # index series is built.  (Until 31 Dec 2026 they were 21/63/126/252 rows of the *union* calendar of all
    # markets — about 0.8 of a month — which understated every strategy by ~0.3 pp a month against the index.)
    # The last available close serves as a pseudo month-end so the final formation dates keep a forward window.
    look = list(dates) + ([calendar[-1]] if calendar[-1] > dates[-1] else [])
    lvl = closes_ff.reindex(look)
    spx_lvl = spx_al.reindex(look)
    HORIZON_MONTHS = {"1M": 1, "3M": 3, "6M": 6, "12M": 12}
    # winsorise forward returns (a +300% year is kept as +300%; beyond that it is a data problem)
    fwd = {h: (lvl.shift(-k) / lvl - 1.0).clip(-0.95, 3.0) for h, k in HORIZON_MONTHS.items()}
    fwd_spx = {h: (spx_lvl.shift(-k) / spx_lvl - 1.0) for h, k in HORIZON_MONTHS.items()}
    # market-level circuit breakers: the same 1-month forward returns with a daily exposure series applied
    regimes = load_regimes()
    fwd_reg: Dict[str, pd.DataFrame] = {}
    spx_reg: Dict[str, pd.Series] = {}
    reg_expo: Dict[str, pd.Series] = {}
    for rname, expo in regimes.items():
        if rname in ("ndxsw_lev", "ndxsw_bear", "ndxsw_latch"):      # raw leverage and the bear flags: used by the daily engine only
            continue
        t_r = time.time()
        fwd_reg[rname] = regime_forward_returns(closes_ff, look, expo)
        spx_reg[rname] = regime_forward_returns(spx_al.to_frame("spx"), look, expo)["spx"]
        reg_expo[rname] = expo.reindex(calendar).ffill().fillna(1.0)
        print(f"[regime] {rname}: forward returns with daily exposure in {time.time() - t_r:.0f}s; "
              f"share of days fully invested {(reg_expo[rname] >= 1).mean():.0%}, out {(reg_expo[rname] <= 0).mean():.0%}")

    # a missing label is None, never NaN: a name the nightly layer has not described yet (BRK-B, new on 1 Jan 2027) crashed the
    # exclusion test with a float, and NaN is truthy in "a or b"
    try:
        from universe import ADR_MAP as _AM2
        _canon_mapped = set(_AM2)
    except Exception:  # noqa: BLE001
        _canon_mapped = set()
    _lab = lambda v: v if isinstance(v, str) and v.strip() else None          # noqa: E731
    sector_map = {t: _lab(v) for t, v in zip(uni["Ticker"], uni["Sector"])}
    ysector_map = {t: _lab(v) for t, v in zip(uni["Ticker"], uni["yf_sector"])}
    industry_map = {t: _lab(v) for t, v in zip(uni["Ticker"], uni["industry"])}
    name_map = dict(zip(uni["Ticker"], uni["Company"]))

    # revisions proxy per (date, ticker)
    sym_of = {r["Ticker"]: r["fmp_symbol"] for _, r in uni.iterrows() if r["fmp_symbol"] in rev_raw}
    t_r = time.time()
    revf = revision_features(rev_raw, sym_of, dates) if rev_raw else pd.DataFrame(columns=["date", "ticker"])
    revf = revf.set_index(["date", "ticker"]) if len(revf) else revf
    print(f"[fmp-rev] revision features for {len(sym_of)} tickers in {time.time() - t_r:.0f}s; "
          f"{(revf['pt_rev_90'].notna().mean() * 100 if len(revf) and 'pt_rev_90' in revf else 0):.0f}% of rows with a target revision")
    ret504 = (closes_ff / closes_ff.shift(504) - 1.0).reindex(pd.DatetimeIndex(dates), method="ffill")   # 2-year return at each month-end
    # liquidity: 60-day median dollar volume (USD) at each month-end
    dollar_vol = pd.DataFrame({t: (d["Close"].astype("float64") * d["Volume"].astype("float64")) for t, d in prices.items()}).sort_index()
    adv60 = dollar_vol.rolling(60, min_periods=20).median().reindex(pd.DatetimeIndex(dates), method="ffill")
    panel_rows = []
    t0 = time.time()
    for di, d in enumerate(dates):
        asof = d.date()
        feats = []
        for t, qs in quarters.items():
            f = gs.fundamental_features(qs, asof)
            if f.get("n_rev_quarters", 0) < 4 and f.get("n_sur", 0) < 4:
                continue
            if intl and industry_map.get(t) is None and "." in t and t not in _canon_mapped:
                continue        # international test: a home listing the nightly layer has not described (no industry label) cannot be
                                # screened for banks, insurers, utilities … — it is left unscored rather than scored as a core name
            f["ticker"] = t
            f["sector"] = ysector_map.get(t) or sector_map.get(t)
            f["industry"] = industry_map.get(t)
            if fxon and f.get("ttm_revenue") is not None:
                rate = usd_rate(rep_ccy.get(t, ticker_ccy(t)), d)
                if np.isfinite(rate):
                    f["ttm_revenue_usd"] = f["ttm_revenue"] * rate
                    f["ttm_revenue"] = f["ttm_revenue_usd"]          # growth rates are ratios, unaffected; the gate is in USD
            f["excluded"] = gs.exclusion_reason(f["sector"], f["industry"], f)
            f["current_gates"] = current_gates(qs, asof)
            if t in quarters_usd:
                fu = gs.fundamental_features(quarters_usd[t], asof) if quarters_usd[t] else {}
                for c_ in USD_FEATS:
                    f[c_ + "_usd"] = fu.get(c_)
            else:
                for c_ in USD_FEATS:
                    f[c_ + "_usd"] = f.get(c_)
            feats.append(f)
        feat_df = pd.DataFrame(feats).set_index("ticker") if feats else pd.DataFrame()
        scored = gs.score_universe(feat_df) if len(feat_df) else pd.DataFrame()
        # the same names scored with the sector/industry exclusions switched off (size/history gates kept)
        if len(feat_df):
            fx = feat_df.copy()
            fx["excluded"] = [None if (isinstance(e, str) and (e.startswith("sector:") or e.startswith("industry:"))) else e
                              for e in fx["excluded"]]
            fx["lane"] = "core"                      # one pool: banks, insurers, energy, utilities ranked with everyone else (Raul, 1 Jan 2027)
            scored_nx = gs.score_universe(fx)
        else:
            scored_nx = pd.DataFrame()
        # technical states at d
        for t in prices:
            tf = tech.get(t)
            if tf is None:
                continue
            pos = tf.index.searchsorted(d, side="right") - 1
            if pos < 0 or (d - tf.index[pos]).days > 7:
                continue
            row = tf.iloc[pos]
            if not np.isfinite(row.get("sma200", np.nan)):
                continue
            rec = {"date": d, "ticker": t, "state": row["state"], "extended": bool(row["extended"]),
                   "mom12_1": row["mom12_1"], "rs63": row["rs63"], "dd252": row["dd252"],
                   "ret504": (ret504.at[d, t] if (t in ret504.columns and d in ret504.index) else np.nan),
                   "adv_usd": (adv60.at[d, t] if (t in adv60.columns and d in adv60.index) else np.nan),
                   "ccy": ticker_ccy(t),
                   "close": row["close"], "tcb": int(row.get("tcb", 0)),
                   "spx_tcb": int(spx_tcb.get(d, 0)), "spx_above200": bool(spx_above200.get(d, True)),
                   "sector": ysector_map.get(t) or sector_map.get(t), "industry": industry_map.get(t)}
            for h in HORIZONS:
                rec[f"fwd_{h}"] = fwd[h].at[d, t] if t in fwd[h].columns else np.nan
                rec[f"spx_{h}"] = fwd_spx[h].get(d, np.nan)
            for rname in fwd_reg:
                rec[f"fwd_1M_{rname}"] = fwd_reg[rname].at[d, t] if (d in fwd_reg[rname].index and t in fwd_reg[rname].columns) else np.nan
                rec[f"spx_1M_{rname}"] = spx_reg[rname].get(d, np.nan)
                rec[f"expo_{rname}"] = float(reg_expo[rname].get(d, 1.0))
            if len(scored) and t in scored.index:
                s = scored.loc[t]
                rec.update({"score": s["compounder_score"], "score_pct": s["score_pct"], "status": s["status"],
                            "lane": s.get("lane", "core"),
                            "coverage": s["coverage"], "current_gates": bool(s.get("current_gates", False)),
                            "excluded": s.get("excluded") if isinstance(s.get("excluded"), str) else None,
                            "growth_level": s["growth_level"], "earnings_quality": s["earnings_quality"],
                            "profitability": s["profitability"], "growth_durability": s["growth_durability"],
                            "returns_on_capital": s.get("returns_on_capital", np.nan),
                            "balance_sheet": s.get("balance_sheet", np.nan),
                            "g_q": s.get("g_q", np.nan), "g_ttm": s.get("g_ttm", np.nan), "g_3y": s.get("g_3y", np.nan), "accel": s.get("accel", np.nan),
                            "share15_8q": s.get("share15_8q", np.nan), "consistency_8q": s.get("consistency_8q", np.nan),
                            **{c_ + "_usd": s.get(c_ + "_usd", np.nan) for c_ in USD_FEATS},
                            "sue4": s.get("sue4", np.nan), "latest_surprise": s.get("latest_surprise", np.nan), "dual4": s.get("dual4", np.nan),
                            "beat_streak": s.get("beat_streak", np.nan), "beat_start": float(bool(s.get("beat_start"))) if pd.notna(s.get("beat_start", np.nan)) else np.nan,
                            "n_rev_quarters": s.get("n_rev_quarters", np.nan),
                            "gm_ttm": s.get("gm_ttm", np.nan), "roic": s.get("roic", np.nan),
                            "ttm_revenue": s.get("ttm_revenue", np.nan)})
                rec.update(extra_features(quarters[t], asof, float(row["close"])) if t in quarters else {})
                if len(revf) and (d, t) in revf.index:
                    rv = revf.loc[(d, t)]
                    rec.update({"pt_rev_90": rv.get("pt_rev_90", np.nan), "pt_n_90": rv.get("pt_n_90", np.nan),
                                "grade_breadth_90": rv.get("grade_breadth_90", np.nan), "rev_strong": bool(rv.get("rev_strong", False)) if pd.notna(rv.get("rev_strong", np.nan)) else False})
                if len(scored_nx) and t in scored_nx.index:
                    sx = scored_nx.loc[t]
                    rec.update({"score_nx": sx["compounder_score"], "score_pct_nx": sx["score_pct"], "status_nx": sx["status"],
                                "coverage_nx": sx["coverage"], **{f"{c}_nx": sx.get(c, np.nan) for c in SUBS6}})
            else:
                rec.update({"score": np.nan, "score_pct": np.nan, "status": "no fundamentals", "lane": None, "coverage": np.nan,
                            "current_gates": False})
            rec["cyclical"] = gs.is_cyclical(industry_map.get(t), t)
            rec["ref_universe"] = float(t in _ref_set)           # a name of today's universe (a US listing or a mapped foreign name)
            if rec["cyclical"] and t in quarters:
                rec.update(gs.cyclical_features(quarters[t], asof))
            panel_rows.append(rec)
        if (di + 1) % 12 == 0:
            print(f"[sim] {di + 1}/{len(dates)} dates | scored names at {asof}: {int((scored['status'] == 'scored').sum()) if len(scored) else 0} | {time.time() - t0:.0f}s")
    panel = pd.DataFrame(panel_rows)
    panel["date"] = pd.to_datetime(panel["date"])
    for c in ("g_q", "g_ttm", "accel", "sue4", "latest_surprise", "n_rev_quarters"):
        if c not in panel.columns:
            panel[c] = np.nan
    # "Inflection" = growth is turning sharply up and the tape confirms: buy state AND
    # (latest-quarter revenue growth >= 40%, or growth accelerating >= 15pp, or latest EPS surprise >= 10%),
    # not excluded by industry, at least 4 quarters of data — regardless of coverage / score rank.
    panel["inflection"] = gs.inflection_mask(panel)
    # within-date demeaned forward returns (neutralises survivorship/time effects in relative comparisons)
    for h in HORIZONS:
        panel[f"dm_all_{h}"] = panel[f"fwd_{h}"] - panel.groupby("date")[f"fwd_{h}"].transform("mean")
        sc_mask = (panel["status"] == "scored") & (panel["lane"] == "core")
        sc_mean = panel[sc_mask].groupby("date")[f"fwd_{h}"].transform("mean")
        panel[f"dm_sc_{h}"] = np.nan
        panel.loc[sc_mask, f"dm_sc_{h}"] = panel.loc[sc_mask, f"fwd_{h}"] - sc_mean
    panel.to_parquet(CACHE / "panel.parquet")
    print(f"[sim] panel rows {len(panel)}")
    if getattr(args, "beats", False):
        try:
            import beats_study
            beats_study.run_study(quarters, panel, closes_ff, spx, RESULTS)
            # second look (Raul, 1 Jan 2027, 21:43 MTY): the jump on the day against the drift afterwards, by region, by run of beats,
            # and by what the analysts did in the ten days after (where the rating history is loaded, i.e. without --no-revisions)
            import beats_reaction
            beats_reaction.run_study(quarters, panel, closes_ff, spx, RESULTS, rev_raw or None, sym_of if rev_raw else None)
        except Exception as _e:                                    # the study must never stop the backtest
            import traceback
            print(f"[beats] study failed: {_e}")
            traceback.print_exc()

    # ── analyses ──
    md: List[str] = []
    md.append(f"# Backtest — Compounder Score v{gs.GC_SCORE_VERSION} + state machine\n")
    md.append(f"_Run {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} UTC · {len(dates)} month-ends {dates[0].date()} → {dates[-1].date()} · "
              f"{len(prices)} tickers with prices · {len(quarters)} with FMP fundamentals · "
              f"universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_\n")

    md += decile_analysis(panel)
    md += state_analysis(panel)
    md += portfolio_analysis(panel, spx_al, bench, calendar, dates)
    md += peaks_analysis(panel, closes_ff, tech, dates, name_map)
    try:
        ndx_series = None
        rf = REGIME_DIR / "ndx_stormwarning_regime.csv"
        if rf.exists():
            rr = pd.read_csv(rf, parse_dates=["date"]).set_index("date").sort_index()
            ndx_series = pd.to_numeric(rr["ndx"], errors="coerce")
        franchise = {"relative strength + 2 of 3": franchise_flags(panel, 3, 9, 12, mode="relative"),
                     "RS + growth vs peers (no margin)": franchise_flags(panel, 3, 9, 12, mode="growth"),
                     "RS + growth vs peers, top 8 by RS": franchise_flags(panel, 3, 9, 12, mode="growth", cap=8),
                     "RS + growth vs peers, top 8, stop -40%": franchise_flags(panel, 3, 9, 12, mode="growth", cap=8),
                     "RS + 2 of 3, top 8, stop -40%": franchise_flags(panel, 3, 9, 12, mode="relative", cap=8)}
        for k, v in franchise.items():
            print(f"[franchise] {k}: {int(v.any(axis=0).sum()) if len(v) else 0} names ever flagged; avg per month-end {float(v.sum(axis=1).mean()) if len(v) else 0:.1f}")
        globals()["EARN_EVENTS"] = earnings_events(quarters)
        md += daily_event_sims(panel, tech, closes_ff, calendar, dates, regimes, spx_al, args.daily_vectors, bench_ndx=ndx_series, closes_local_ff=closes_local_ff,
                               cx_closes=(None if getattr(args, "cx_index", "live") == "old" else cx_closes),
                               us_days=spx.dropna().index, franchise=franchise, universe=args.universe, min_adv_usd=args.min_adv_usd,
                               adv_exception_growth_pct=args.adv_exception_growth_pct)
    except Exception as ex:
        traceback.print_exc()
        md.append(f"\n## 7. Daily cadence — failed: {ex}\n")
    md += known_list_check(panel, closes_ff, name_map)
    md += fmp_coverage_section(cov, quarters)
    md.append("\n## Caveats\n")
    md.append("- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters "
              "absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. "
              "non-flags, score vs. current gates) are less affected.\n"
              "- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical "
              "and peak analyses but are 'no fundamentals' in the score tables.\n"
              "- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised "
              "over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.\n"
              "- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.\n")
    (RESULTS / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"[done] {time.time() - t_all:.0f}s")


# ──────────────────────────────────────────────────────────────────────────────
# Analyses
# ──────────────────────────────────────────────────────────────────────────────
def _fmt_pct(x) -> str:
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x * 100:+.1f}%"


def _fmt_num(x) -> str:
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.0f}"


def decile_analysis(panel: pd.DataFrame) -> List[str]:
    md = ["\n## 1. Does the score rank future returns? (deciles, pooled over all month-ends)\n"]
    sc = panel[(panel["status"] == "scored") & (panel["lane"] == "core")].copy()
    if sc.empty:
        return md + ["_No scored names (no fundamentals)._\n"]
    sc["decile"] = np.ceil(sc["score_pct"].clip(0.01, 100) / 10).clip(1, 10).astype(int)
    rows = []
    for dec, g in sc.groupby("decile"):
        r = {"Decile": int(dec), "n": len(g)}
        for h in HORIZONS:
            ex = (g[f"fwd_{h}"] - g[f"spx_{h}"]).dropna()
            r[f"{h} mean"] = g[f"fwd_{h}"].mean()
            r[f"{h} xSPX mean"] = ex.mean()
            r[f"{h} xSPX median"] = ex.median()
            r[f"{h} beat SPX"] = (ex > 0).mean()
            r[f"{h} dm"] = g[f"dm_sc_{h}"].mean()
        rows.append(r)
    tab = pd.DataFrame(rows).set_index("Decile")
    tab.to_csv(RESULTS / "deciles.csv")
    md.append("| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |\n|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for dec, r in tab.iterrows():
        md.append(f"| {dec} | {int(r['n'])} | {_fmt_pct(r['1M xSPX mean'])} | {_fmt_pct(r['3M xSPX mean'])} | "
                  f"{_fmt_pct(r['6M xSPX mean'])} | {_fmt_pct(r['12M xSPX mean'])} | {r['12M beat SPX'] * 100:.0f}% | {_fmt_pct(r['12M mean'])} | {_fmt_pct(r['12M dm'])} |")
    top, bot = tab.loc[10], tab.loc[1]
    md.append(f"\nTop decile minus bottom decile, 12M excess return: **{(top['12M xSPX mean'] - bot['12M xSPX mean']) * 100:+.1f} pp**; "
              f"rank correlation of decile vs 12M excess: **{tab['12M xSPX mean'].rank().corr(pd.Series(tab.index, index=tab.index).rank()):.2f}**.\n")
    # precision: probability of a big 12-month gain
    md.append("\n**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):\n")
    md.append("| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |\n|---|---:|---:|---:|---:|")
    buy = panel["state"].isin(gs.BUY_STATES)
    core = (panel["status"] == "scored") & (panel["lane"] == "core")
    sels = {
        "All scored names (base rate)": sc,
        "Score decile 10": sc[sc["decile"] == 10],
        "Score decile 1": sc[sc["decile"] == 1],
        "Score top quintile ∩ buy state": panel[core & (panel["score_pct"] >= 80) & buy],
        "Score top decile ∩ buy state": panel[core & (panel["score_pct"] >= 90) & buy],
        "Financials lane top decile ∩ buy state": panel[(panel["status"] == "scored") & (panel["lane"] == "financials") & (panel["score_pct"] >= 90) & buy],
        "Current gates proxy": panel[panel["current_gates"].fillna(False).astype(bool)],
        "Inflection (buy state + accelerating growth)": panel[panel["inflection"]],
        "Score top quintile ∩ buy state OR Inflection": panel[(core & (panel["score_pct"] >= 80) & buy) | panel["inflection"]],
        "Buy state, any score (all tickers)": panel[buy],
    }
    prec_rows = []
    for k, g in sels.items():
        r12 = g["fwd_12M"].dropna()
        if len(r12) == 0:
            continue
        prec_rows.append({"Selection": k, "n": len(r12), "p50": (r12 >= 0.5).mean(), "p100": (r12 >= 1.0).mean(), "pm30": (r12 <= -0.3).mean()})
        md.append(f"| {k} | {len(r12)} | {(r12 >= 0.5).mean() * 100:.1f}% | {(r12 >= 1.0).mean() * 100:.1f}% | {(r12 <= -0.3).mean() * 100:.1f}% |")
    pd.DataFrame(prec_rows).to_csv(RESULTS / "precision.csv", index=False)
    # by period
    sc["period"] = pd.cut(sc["date"].dt.year, [0, 2019, 2022, 2100], labels=["≤2019", "2020–22", "2023–26"])
    md.append("\n**Top decile 12M excess return by period** (mean / beat rate):\n")
    for per, g in sc[sc["decile"] == 10].groupby("period", observed=True):
        ex = (g["fwd_12M"] - g["spx_12M"]).dropna()
        md.append(f"- {per}: {_fmt_pct(ex.mean())} / {(ex > 0).mean() * 100:.0f}% (n={len(ex)})")
    # chart
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(tab.index, tab["12M xSPX mean"] * 100, color=["#b91c1c" if v < 0 else "#11823b" for v in tab["12M xSPX mean"]])
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xlabel("Compounder Score decile (10 = best)")
        ax.set_ylabel("12M excess return vs S&P 500 (pp)")
        ax.set_title("Forward 12-month excess return by score decile")
        fig.tight_layout()
        fig.savefig(RESULTS / "deciles_12m.png", dpi=130)
        plt.close(fig)
    except Exception as ex:
        print(f"[chart] deciles: {ex}")
    return md


def state_analysis(panel: pd.DataFrame) -> List[str]:
    md = ["\n## 2. Does the technical state add timing information?\n"]
    rows = []
    for st, g in panel.groupby("state"):
        r = {"State": st, "n": len(g)}
        for h in ("1M", "3M", "12M"):
            ex = (g[f"fwd_{h}"] - g[f"spx_{h}"]).dropna()
            r[f"{h} xSPX"] = ex.mean()
            r[f"{h} xSPX med"] = ex.median()
            r[f"{h} beat"] = (ex > 0).mean()
            r[f"{h} dm"] = g[f"dm_all_{h}"].mean()
        rows.append(r)
    tab = pd.DataFrame(rows).set_index("State").reindex([s for s in gs.STATE_ORDER if s in panel["state"].unique()])
    tab.to_csv(RESULTS / "states.csv")
    md.append("All tickers (fundamentals or not):\n")
    md.append("| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for st, r in tab.iterrows():
        md.append(f"| {st} | {int(r['n'])} | {_fmt_pct(r['1M xSPX'])} / {_fmt_pct(r['1M xSPX med'])} | {r['1M beat'] * 100:.0f}% | {_fmt_pct(r['3M xSPX'])} / {_fmt_pct(r['3M xSPX med'])} | "
                  f"{r['3M beat'] * 100:.0f}% | {_fmt_pct(r['12M xSPX'])} / {_fmt_pct(r['12M xSPX med'])} | {r['12M beat'] * 100:.0f}% | {_fmt_pct(r['1M dm'])} | {_fmt_pct(r['12M dm'])} |")
    # within top quintile of score
    tq = panel[(panel["status"] == "scored") & (panel["lane"] == "core") & (panel["score_pct"] >= 80)]
    if len(tq):
        md.append("\nTop-quintile Compounder Score only:\n")
        md.append("| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |\n|---|---:|---:|---:|---:|---:|")
        for st in gs.STATE_ORDER:
            g = tq[tq["state"] == st]
            if len(g) < 30:
                continue
            e1 = (g["fwd_1M"] - g["spx_1M"]).dropna(); e3 = (g["fwd_3M"] - g["spx_3M"]).dropna(); e12 = (g["fwd_12M"] - g["spx_12M"]).dropna()
            md.append(f"| {st} | {len(g)} | {_fmt_pct(e1.mean())} | {_fmt_pct(e3.mean())} | {_fmt_pct(e12.mean())} | {(e12 > 0).mean() * 100:.0f}% |")
    return md


def _portfolio_returns(panel: pd.DataFrame, mask: pd.Series) -> pd.Series:
    """Monthly equal-weight 1-month-forward return of the selected names per date."""
    sel = panel[mask & panel["fwd_1M"].notna()]
    return sel.groupby("date")["fwd_1M"].mean(), sel.groupby("date").size()


def _stats(rets: pd.Series) -> Dict[str, float]:
    rets = rets.dropna()
    if rets.empty:
        return {}
    eq = (1 + rets).cumprod()
    yrs = len(rets) / 12.0
    cagr = eq.iloc[-1] ** (1 / yrs) - 1 if yrs > 0 else np.nan
    vol = rets.std() * math.sqrt(12)
    dd = (eq / eq.cummax() - 1).min()
    return {"CAGR": cagr, "Vol": vol, "Sharpe": (rets.mean() * 12) / vol if vol > 0 else np.nan, "MaxDD": dd,
            "Months": len(rets), "Hit": (rets > 0).mean()}


def portfolio_analysis(panel, spx_al, bench, calendar, dates) -> List[str]:
    md = ["\n## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)\n"]
    scored = (panel["status"] == "scored") & (panel["lane"] == "core")
    fin = (panel["status"] == "scored") & (panel["lane"] == "financials")
    buy = panel["state"].isin(gs.BUY_STATES)
    defs = {
        "Financials lane: top decile ∩ Buy state": fin & (panel["score_pct"] >= 90) & buy,
        "Financials lane: top quintile ∩ Buy state": fin & (panel["score_pct"] >= 80) & buy,
        "Score top decile": scored & (panel["score_pct"] >= 90),
        "Score top quintile ∩ Buy state": scored & (panel["score_pct"] >= 80) & buy,
        "Score top decile ∩ Buy state": scored & (panel["score_pct"] >= 90) & buy,
        "Score top decile ∩ Confirmed trend": scored & (panel["score_pct"] >= 90) & (panel["state"] == "Confirmed trend"),
        "Buy state only (all tickers)": buy,
        "Inflection (buy state + accelerating growth)": panel["inflection"],
        "Score top quintile ∩ Buy state OR Inflection": (scored & (panel["score_pct"] >= 80) & buy) | panel["inflection"],
        "Current gates proxy (beat≥2Q, rev≥20%)": panel["current_gates"].fillna(False).astype(bool),
        "12-1 momentum top decile (all)": panel["mom12_1"] >= panel.groupby("date")["mom12_1"].transform(lambda s: s.quantile(0.9)),
        "Scored universe (equal weight)": scored,
        "All tickers (equal weight)": panel["state"].notna(),
    }
    series = {}
    counts = {}
    for name, m in defs.items():
        r, n = _portfolio_returns(panel, m)
        series[name] = r
        counts[name] = n
    # the same selections under the market-level circuit breaker (daily exposure applied inside the month)
    for rname, label in (("ndxsw", "NDX storm-warning regime"), ("ndxsw_bin", "NDX storm-warning, all-or-nothing")):
        col = f"fwd_1M_{rname}"
        if col not in panel.columns or panel[col].notna().sum() == 0:
            continue
        for name in ("Score top decile ∩ Buy state", "Score top decile ∩ Confirmed trend", "Score top decile", "Inflection (buy state + accelerating growth)", "Scored universe (equal weight)"):
            if name not in defs:
                continue
            sel = panel[defs[name] & panel[col].notna()]
            series[f"{name} + {label}"] = sel.groupby("date")[col].mean()
            counts[f"{name} + {label}"] = sel.groupby("date").size()
    # index monthly returns aligned to the same dates
    idx = pd.Series(dates)
    spx_m = pd.Series([spx_al.get(d, np.nan) for d in dates], index=pd.to_datetime(dates))
    series["S&P 500"] = spx_m.shift(-1) / spx_m - 1.0
    for rname, label in (("ndxsw", "NDX storm-warning regime"),):
        col = f"spx_1M_{rname}"
        if col in panel.columns and panel[col].notna().any():
            series[f"S&P 500 + {label}"] = panel.groupby("date")[col].first()
    if "ACWI" in bench:
        ac = bench["ACWI"].reindex(calendar).ffill()
        ac_m = pd.Series([ac.get(d, np.nan) for d in dates], index=pd.to_datetime(dates))
        series["MSCI ACWI (ETF)"] = ac_m.shift(-1) / ac_m - 1.0
    common = pd.DatetimeIndex(sorted(set(pd.to_datetime(dates)))).intersection(series["S&P 500"].dropna().index)
    rows = []
    for name, s in series.items():
        if name in counts:
            s = s.reindex(common).fillna(0.0)      # no holdings that month = cash
        st = _stats(s.reindex(common))
        st["Avg names"] = float(counts[name].reindex(common).mean()) if name in counts else np.nan
        rows.append({"Portfolio": name, **st})
    tab = pd.DataFrame(rows).set_index("Portfolio")
    tab.to_csv(RESULTS / "portfolios.csv")
    md.append(f"Common window: {common.min().date()} → {common.max().date()} ({len(common)} months)\n")
    md.append("| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |\n|---|---:|---:|---:|---:|---:|---:|")
    for name, r in tab.iterrows():
        md.append(f"| {name} | {_fmt_pct(r.get('CAGR'))} | {_fmt_pct(r.get('Vol'))} | {r.get('Sharpe', np.nan):.2f} | {_fmt_pct(r.get('MaxDD'))} | "
                  f"{r.get('Hit', np.nan) * 100:.0f}% | {_fmt_num(r.get('Avg names', np.nan))} |")
    # equity curves
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 5))
        for name in ["Score top decile", "Score top decile ∩ Buy state", "Current gates proxy (beat≥2Q, rev≥20%)",
                     "12-1 momentum top decile (all)", "All tickers (equal weight)", "S&P 500"]:
            s = series[name].reindex(common).fillna(0.0)
            ax.plot(common, (1 + s).cumprod(), label=name, lw=1.4)
        ax.set_yscale("log")
        ax.set_title("Growth of 1 (log scale), monthly rebalance")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(RESULTS / "equity_curves.png", dpi=130)
        plt.close(fig)
        pd.DataFrame({k: (v.reindex(common).fillna(0.0) if k in counts else v.reindex(common)) for k, v in series.items()}).to_csv(RESULTS / "monthly_returns.csv")
    except Exception as ex:
        print(f"[chart] equity: {ex}")
    return md


def find_episodes(close: pd.Series, horizon: int = 252, mult: float = 2.0) -> List[Tuple[pd.Timestamp, pd.Timestamp, float, float]]:
    """Episodes where price at least doubles within `horizon` bars.  Returns (start, peak, p_start, p_peak)."""
    c = close.dropna()
    if len(c) < horizon + 30:
        return []
    vals = c.values
    idx = c.index
    # forward max over next `horizon` bars
    rev_max = pd.Series(vals[::-1]).rolling(horizon, min_periods=1).max().values[::-1]
    fwd_max = np.concatenate([rev_max[1:], [vals[-1]]])
    ratio = fwd_max / vals
    episodes = []
    i = 0
    n = len(vals)
    while i < n - 1:
        if ratio[i] >= mult:
            j_end = min(n, i + horizon + 1)
            j = i + 1 + int(np.argmax(vals[i + 1:j_end]))
            # extend peak while the run continues making higher highs within horizon of previous high
            k = j
            while True:
                k_end = min(n, k + horizon + 1)
                if k + 1 >= n:
                    break
                k2 = k + 1 + int(np.argmax(vals[k + 1:k_end]))
                if vals[k2] > vals[k] * 1.05 and (k2 - k) <= horizon:
                    k = k2
                else:
                    break
            episodes.append((idx[i], idx[k], float(vals[i]), float(vals[k])))
            i = k + 1
        else:
            i += 1
    return episodes


def peaks_analysis(panel, closes_ff, tech, dates, name_map) -> List[str]:
    md = ["\n## 4. Peak detection: did we catch the big runs early, and exit near the top?\n"]
    md.append("An episode = the stock at least doubles within 252 trading days (start = first day from which the "
              "doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a "
              "month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with "
              "state Caution or Exit.\n")
    pan = panel.set_index(["ticker", "date"]).sort_index()
    pan_tickers = set(pan.index.get_level_values(0))
    rows = []
    first_date = pd.Timestamp(dates[0])
    for t in closes_ff.columns:
        c = closes_ff[t].dropna()
        c = c[c.index >= first_date - pd.Timedelta(days=400)]
        for (s, p, ps, pp) in find_episodes(c):
            if p < first_date or s < first_date:
                continue
            if t not in pan_tickers:
                continue
            sub = pan.loc[t]
            win = sub[(sub.index >= s) & (sub.index <= p)]
            half = ps * (1 + 0.5 * (pp / ps - 1))
            quarter = ps * (1 + 0.25 * (pp / ps - 1))
            def first_flag(mask):
                w = win[mask]
                if w.empty:
                    return None, None, None, None
                d0 = w.index[0]
                px = w.iloc[0]["close"]
                return d0, px, (px <= half), (px <= quarter)
            f_tech = first_flag(win["state"].isin(gs.BUY_STATES))
            f_score = first_flag(win["score_pct"] >= 80)
            f_both = first_flag(win["state"].isin(gs.BUY_STATES) & (win["score_pct"] >= 80))
            f_cur = first_flag(win["current_gates"].fillna(False).astype(bool))
            f_inf = first_flag(win["inflection"].fillna(False).astype(bool))
            f_union = first_flag((win["state"].isin(gs.BUY_STATES) & (win["score_pct"] >= 80)) | win["inflection"].fillna(False).astype(bool))
            after = sub[sub.index > p]
            ex = after[after["state"].isin(["Caution", "Exit"])]
            exit_date = ex.index[0] if len(ex) else None
            exit_dd = (ex.iloc[0]["close"] / pp - 1) if len(ex) else None
            post = closes_ff[t][(closes_ff.index > p) & (closes_ff.index <= p + pd.Timedelta(days=365))]
            max_dd_12m = (post.min() / pp - 1) if len(post) else None
            rows.append({
                "ticker": t, "name": name_map.get(t, t), "start": s.date(), "peak": p.date(), "gain": pp / ps - 1,
                "has_fund": bool(win["status"].eq("scored").any()),
                "tech_flag": f_tech[0].date() if f_tech[0] is not None else None, "tech_caught": f_tech[2], "tech_early": f_tech[3],
                "tech_capture": (pp / f_tech[1] - 1) / (pp / ps - 1) if f_tech[1] else None,
                "score_flag": f_score[0].date() if f_score[0] is not None else None, "score_caught": f_score[2], "score_early": f_score[3],
                "both_flag": f_both[0].date() if f_both[0] is not None else None, "both_caught": f_both[2], "both_early": f_both[3],
                "both_capture": (pp / f_both[1] - 1) / (pp / ps - 1) if f_both[1] else None,
                "cur_flag": f_cur[0].date() if f_cur[0] is not None else None, "cur_caught": f_cur[2], "cur_early": f_cur[3],
                "inf_flag": f_inf[0].date() if f_inf[0] is not None else None, "inf_caught": f_inf[2], "inf_early": f_inf[3],
                "inf_capture": (pp / f_inf[1] - 1) / (pp / ps - 1) if f_inf[1] else None,
                "union_flag": f_union[0].date() if f_union[0] is not None else None, "union_caught": f_union[2], "union_early": f_union[3],
                "union_capture": (pp / f_union[1] - 1) / (pp / ps - 1) if f_union[1] else None,
                "exit_date": exit_date.date() if exit_date is not None else None, "exit_dd_from_peak": exit_dd,
                "max_dd_12m_after_peak": max_dd_12m,
            })
    ep = pd.DataFrame(rows)
    if ep.empty:
        return md + ["_No episodes found._\n"]
    ep.to_csv(RESULTS / "episodes.csv", index=False)
    n = len(ep)
    nf = int(ep["has_fund"].sum())
    md.append(f"Episodes found: **{n}** across {ep.ticker.nunique()} tickers ({nf} episodes in names with fundamentals). "
              f"Median gain {ep.gain.median() * 100:.0f}%, median length {((pd.to_datetime(ep.peak) - pd.to_datetime(ep.start)).dt.days).median():.0f} days.\n")
    md.append("| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |\n|---|---|---:|---:|---:|---:|---:|")
    def line(label, col_caught, col_flag, col_cap, sub):
        flagged = sub[col_flag].notna().mean()
        caught = sub[col_caught].fillna(False).astype(bool).mean()
        early = sub[col_caught.replace("_caught", "_early")].fillna(False).astype(bool).mean()
        cap = sub[col_cap].dropna().median() if col_cap and col_cap in sub else np.nan
        md.append(f"| {label} | {'with fundamentals' if sub is epf else 'all tickers'} | {len(sub)} | {flagged * 100:.0f}% | **{caught * 100:.0f}%** | {early * 100:.0f}% | {'' if np.isnan(cap) else f'{cap * 100:.0f}%'} |")
    epf = ep[ep["has_fund"]]
    line("Technical buy state (any)", "tech_caught", "tech_flag", "tech_capture", ep)
    line("Technical buy state (any)", "tech_caught", "tech_flag", "tech_capture", epf)
    line("Score top quintile", "score_caught", "score_flag", None, epf)
    line("Score top quintile ∩ buy state", "both_caught", "both_flag", "both_capture", epf)
    line("Current gates proxy", "cur_caught", "cur_flag", None, epf)
    line("Inflection (buy state + accelerating growth)", "inf_caught", "inf_flag", "inf_capture", epf)
    line("Score top quintile ∩ buy state OR Inflection", "union_caught", "union_flag", "union_capture", epf)
    ex = ep.dropna(subset=["exit_dd_from_peak"])
    md.append(f"\n**Exit after the peak** (all episodes with a later Caution/Exit, n={len(ex)}): median drawdown from peak when the "
              f"state first turned Caution/Exit **{ex.exit_dd_from_peak.median() * 100:.0f}%**; median worst drawdown in the 12 months after "
              f"the peak {ep.max_dd_12m_after_peak.dropna().median() * 100:.0f}%; episodes with no Caution/Exit within the sample: "
              f"{(ep.exit_date.isna()).mean() * 100:.0f}%.\n")
    # by year
    ep["year"] = pd.to_datetime(ep["start"]).dt.year
    md.append("\n**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**\n")
    md.append("| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |\n|---:|---:|---:|---:|---:|---:|")
    for y, g in epf.groupby(pd.to_datetime(epf["start"]).dt.year):
        md.append(f"| {y} | {len(g)} | {g.both_caught.fillna(False).astype(bool).mean() * 100:.0f}% | {g.inf_caught.fillna(False).astype(bool).mean() * 100:.0f}% | "
                  f"{g.union_caught.fillna(False).astype(bool).mean() * 100:.0f}% | {g.tech_caught.fillna(False).astype(bool).mean() * 100:.0f}% |")
    # biggest episodes table
    md.append("\n**The 25 largest episodes (names with fundamentals):**\n")
    def _p(v):
        return '' if v is None or (isinstance(v, float) and np.isnan(v)) else f'{v * 100:.0f}%'
    md.append("| Ticker | Start | Peak | Gain | Score+state flag | Captured | Inflection flag | Captured | Union caught | Exit drawdown |\n|---|---|---|---:|---|---:|---|---:|---|---:|")
    for _, r in epf.sort_values("gain", ascending=False).head(30).iterrows():
        md.append(f"| {r.ticker} | {r.start} | {r.peak} | {r.gain * 100:+.0f}% | {r.both_flag or '–'} | {_p(r.both_capture)} | "
                  f"{r.inf_flag or '–'} | {_p(r.inf_capture)} | {'yes' if r.union_caught else 'no'} | {_p(r.exit_dd_from_peak)} |")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 4))
        labels = ["Tech buy state", "Score top quintile", "Score ∩ buy state", "Current gates", "Inflection", "Score∩buy OR Infl."]
        vals = [epf.tech_caught.fillna(False).astype(bool).mean(), epf.score_caught.fillna(False).astype(bool).mean(),
                epf.both_caught.fillna(False).astype(bool).mean(), epf.cur_caught.fillna(False).astype(bool).mean(),
                epf.inf_caught.fillna(False).astype(bool).mean(), epf.union_caught.fillna(False).astype(bool).mean()]
        ax.bar(labels, [v * 100 for v in vals], color="#2563eb")
        ax.set_ylabel("% of doubling episodes caught before half the move")
        ax.set_title(f"Catch rate on {len(epf)} doubling episodes (names with fundamentals)")
        fig.tight_layout()
        fig.savefig(RESULTS / "catch_rate.png", dpi=130)
        plt.close(fig)
    except Exception as ex2:
        print(f"[chart] catch: {ex2}")
    return md


def known_list_check(panel, closes_ff, name_map) -> List[str]:
    md = ["\n## 5. Named compounders: when did the system first flag them?\n"]
    md.append("| Ticker | Obvious from | First month-end in score top quintile | First score top quintile ∩ buy state | Price gain from that flag to the later high |\n|---|---:|---|---|---:|")
    pan = panel.set_index(["ticker", "date"]).sort_index()
    for t, yr in KNOWN_COMPOUNDERS:
        if t not in pan.index.get_level_values(0):
            md.append(f"| {t} | {yr} | not in universe/prices | | |")
            continue
        sub = pan.loc[t]
        s1 = sub[sub["score_pct"] >= 80]
        s2 = sub[(sub["score_pct"] >= 80) & sub["state"].isin(gs.BUY_STATES)]
        d1 = s1.index[0].date() if len(s1) else None
        d2 = s2.index[0].date() if len(s2) else None
        gain = ""
        if d2 is not None:
            c = closes_ff[t]
            later = c[c.index >= pd.Timestamp(d2)]
            if len(later):
                gain = f"{(later.max() / later.iloc[0] - 1) * 100:+.0f}%"
        md.append(f"| {t} | {yr} | {d1 or ('no fundamentals' if sub['status'].eq('no fundamentals').all() else 'never')} | {d2 or '–'} | {gain} |")
    return md


def fmp_coverage_section(cov: pd.DataFrame, quarters) -> List[str]:
    md = ["\n## 6. Data coverage\n"]
    if cov.empty:
        return md + ["_No FMP data fetched._\n"]
    ok = cov[cov.n_income_q > 0]
    md.append(f"- FMP symbols requested: {len(cov)}; with income statements: {len(ok)}; with ≥ 40 quarters (10y): "
              f"{int((cov.n_income_q >= 40).sum())}; median first quarter: {_median_str(ok.first_income) or '–'}; "
              f"median earnings rows: {cov.n_earnings.median():.0f}")
    errs = cov["error"].dropna().value_counts().head(5).to_dict()
    if errs:
        md.append(f"- FMP errors (top): {errs}")
    qlen = pd.Series({t: len(q) for t, q in quarters.items()})
    if len(qlen):
        md.append(f"- Tickers with usable quarters: {len(qlen)}; median quarters per ticker: {qlen.median():.0f}; "
                  f"earliest usable quarter overall: {min(q[0]['period_end'] for q in quarters.values())}")
    return md


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-year", type=int, default=2014)
    ap.add_argument("--fmp-scope", choices=["us", "all"], default="us")
    ap.add_argument("--limit", type=int, default=0, help="limit universe size for smoke tests")
    ap.add_argument("--us-only", action="store_true")
    ap.add_argument("--skip-download", action="store_true", help="use caches only")
    ap.add_argument("--results-dir", default=str(RESULTS), help="where summary.md / CSVs / PNGs go")
    ap.add_argument("--fmp-limit", type=int, default=FMP_LIMIT, help="quarters per FMP statement endpoint (80 = 20y)")
    ap.add_argument("--daily-vectors", default=DEFAULT_DAILY_VECTORS, help="weight vectors for the daily event-driven simulation")
    ap.add_argument("--cyc-filter", default="", help="comma-separated substrings: run only the cyclicals-lane variants whose name contains one of them; =canon / =wait2 select exactly that variant")
    ap.add_argument("--chairs", type=float, default=0.0, help="a position is at most 1/N of the book; with fewer than N positions the rest stays in cash (0 = off: positions share the whole book)")
    ap.add_argument("--gate-ref-only", action="store_true", help="international runs: the cyclicals lane's up-cycle gate admits today's universe names only")
    ap.add_argument("--lane-extra", default="", help="comma-separated exact variants (=wait2) that the --lane-specs screens also run, unlevered and with the canon leverage")
    ap.add_argument("--lane-specs", default="", help="comma-separated selection specs (from --daily-vectors) that also run under the canon lane and the canon leverage")
    ap.add_argument("--beats", action="store_true", help="write the earnings-beats study (backtest/beats_study.py) for this run's universe")
    ap.add_argument("--fetch-only", action="store_true", help="download prices, FX and FMP statements for the universe, then stop (the private store's downloader)")
    ap.add_argument("--cx-index", choices=["live", "old"], default="live",
                    help="complex index: live = every cyclical name on its own tape, bad prints masked by day (gc_lane.py); old = USD closes of the traded universe (rounds 14-17)")
    ap.add_argument("--usd", action=argparse.BooleanOptionalAction, default=True,
                    help="convert every non-USD listing (ADR-mapped names included) to USD with Yahoo FX; --no-usd keeps local currencies (the pre-2027 convention)")
    ap.add_argument("--no-revisions", action="store_true", help="skip the FMP grades / price-target download")
    ap.add_argument("--intl-set", default="all",
                    help="with --fmp-scope all: all = every index name with a verified FMP symbol; dm = the canon names plus MSCI World home listings only; "
                         "add:<code>+<code> = today's universe plus the home listings of those regions (eu, caau, jp, krtw, hkcn, in, ilsg, emx; add:none = today's universe only)")
    ap.add_argument("--min-adv-usd", type=float, default=0.0, help="liquidity floor for the daily engine: 60-day median dollar volume in USD (0 = off)")
    ap.add_argument("--adv-exception-growth-pct", type=float, default=0.0, help="with --min-adv-usd: keep an illiquid name if its growth composite percentile is at least this (e.g. 95)")
    ap.add_argument("--universe", choices=["core", "nx", "fin", "fin_addon", "us"], default="core", help="daily engine universe: core lane with exclusions (default); nx = no sector/industry exclusions; fin = core + financials lane pooled")
    args = ap.parse_args()
    if getattr(args, "cyc_filter", ""):
        os.environ["GC_CYC_FILTER"] = args.cyc_filter
    if getattr(args, "lane_specs", ""):
        os.environ["GC_LANE_SPECS"] = args.lane_specs
    if getattr(args, "lane_extra", ""):
        os.environ["GC_LANE_EXTRA"] = args.lane_extra
    if getattr(args, "gate_ref_only", False):
        os.environ["GC_GATE_REF_ONLY"] = "1"
    if getattr(args, "chairs", 0.0):
        os.environ["GC_CHAIRS"] = str(float(args.chairs))
    RESULTS = Path(args.results_dir)
    RESULTS.mkdir(parents=True, exist_ok=True)
    FMP_LIMIT = int(args.fmp_limit)
    try:
        run(args)
    except Exception:
        traceback.print_exc()
        raise
