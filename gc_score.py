#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gc_score.py — Compounder Score + technical state machine (v2 of the GC layer)
============================================================================

ONE scoring module shared by the live report (scan.py Section 7) and the
backtest (backtest/run_backtest.py), so what is measured is what is shipped.

Design (see the 31 Dec 2026 assessment doc):
  * Rank, don't gate.  Every input is a 0–100 percentile sub-score; the
    Compounder Score is a weighted average over the sub-scores that are
    available for the ticker (weights renormalised), plus a coverage figure.
  * Separate "who" (fundamentals) from "when" (technical state).  A bearish
    technical signal can only move a name to Caution / Exit — never into the pool.
  * Everything is point-in-time: a quarter is visible only from its
    availability date (filing / report date) onwards.

Public API
----------
Quarter rows (dicts) — produced by the adapters below:
    period_end, avail_date, revenue, gross_profit, operating_income, net_income,
    ebitda, eps_actual, eps_estimate, revenue_estimate, revenue_actual,
    shares_diluted, fcf, net_debt, total_equity          (missing -> None)

quarters_from_gc_state(entry)                 adapter: live docs/gc_state.json entry
quarters_from_fmp(income, balance, cashflow, earnings)   adapter: FMP stable endpoints
fundamental_features(quarters, asof)          raw features for one ticker as of a date
exclusion_reason(sector, industry, feats)     hard exclusions (commodity pass-through etc.)
score_universe(features_df)                   cross-sectional sub-scores + Compounder Score
technical_frame(ohlcv_df, bench_close)        daily indicator frame for one ticker
state_series(tech_df)                         daily state labels (+ extended flag)
"""
from __future__ import annotations

import datetime as dt
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

GC_SCORE_VERSION = "2.3.0"   # 2.3.0: TCB-lite circuit breaker (tcb_levels) added for the backtest; scoring unchanged

# ──────────────────────────────────────────────────────────────────────────────
# Weights (sum = 100).  A sub-score that cannot be computed is dropped and the
# remaining weights are renormalised; `coverage` reports how much was available.
# ──────────────────────────────────────────────────────────────────────────────
WEIGHTS: Dict[str, float] = {
    "growth_level": 20.0,
    "growth_durability": 15.0,
    "profitability": 15.0,
    "returns_on_capital": 10.0,
    "earnings_quality": 15.0,
    "revisions": 15.0,          # live only until estimate snapshots exist
    "balance_sheet": 10.0,
}
MIN_COVERAGE = 0.45             # below this the name is "insufficient data", not ranked
MIN_TTM_REVENUE_USD = 1.0e8     # $100m
MIN_QUARTERS = 4

# Buy states used by the backtest and the report
BUY_STATES = ("Ignition", "Pullback-buy", "Breakout", "Confirmed trend")
STATE_ORDER = ["Exit", "Caution", "Ignition", "Pullback-buy", "Breakout", "Confirmed trend", "Base"]

# Hard exclusions: commodity pass-through / balance-sheet businesses whose
# revenue growth does not measure compounding.  Matched on yfinance industry
# strings (substring, case-insensitive) and on GICS/yfinance sector.
EXCLUDED_SECTORS = {"energy", "utilities"}
EXCLUDED_INDUSTRY_SUBSTRINGS = [
    "oil & gas", "oil and gas", "airlines", "marine shipping", "utilities",
    "steel", "aluminum", "copper", "gold", "silver", "coal", "uranium",
    "other industrial metals", "other precious metals", "agricultural inputs",
    "banks", "insurance", "reit", "mortgage", "shell companies", "paper & paper",
    "lumber", "farm products", "tobacco", "thermal coal", "coking coal",
]
EXCLUDED_INDUSTRY_EXACT = {"chemicals"}   # commodity chemicals; 'specialty chemicals' stays

# Financials lane (added 31 Dec 2026): banks, insurers, brokers / capital markets and mortgage
# finance are no longer excluded but scored in their own lane, on the sub-scores that mean the
# same thing for them (growth level and durability, earnings quality, sector-relative returns on
# capital, dilution).  Gross margin, margin change, FCF margin and net debt/EBITDA are dropped for
# them.  Ranks and percentiles are computed within the lane, so the core list is unchanged.
FINANCIALS_LANE = True
FINANCIALS_LANE_SUBSTRINGS = ("bank", "insurance", "capital markets", "mortgage finance")
FINANCIALS_DROP = ("gm_ttm", "gm_chg", "om_chg", "fcf_margin", "nd_ebitda")


def lane_for(sector: Optional[str], industry: Optional[str]) -> str:
    """'financials' for the lane industries (when the lane is on), else 'core'."""
    i = (industry if isinstance(industry, str) else "").strip().lower()      # NaN / None → core
    if FINANCIALS_LANE and any(sub in i for sub in FINANCIALS_LANE_SUBSTRINGS):
        return "financials"
    return "core"


# ──────────────────────────────────────────────────────────────────────────────
# Small helpers
# ──────────────────────────────────────────────────────────────────────────────
def _f(x) -> Optional[float]:
    """float or None (NaN/inf -> None)."""
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return None
    return v if math.isfinite(v) else None


def _date(s) -> Optional[dt.date]:
    if s is None:
        return None
    if isinstance(s, dt.datetime):
        return s.date()
    if isinstance(s, dt.date):
        return s
    try:
        return dt.date.fromisoformat(str(s)[:10])
    except Exception:
        return None


def _sum(vals: List[Optional[float]]) -> Optional[float]:
    v = [x for x in vals if x is not None]
    return sum(v) if len(v) == len(vals) and vals else None


# ──────────────────────────────────────────────────────────────────────────────
# Adapters
# ──────────────────────────────────────────────────────────────────────────────
def quarters_from_gc_state(entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build quarter rows from a live docs/gc_state.json earnings_cache entry.

    quarterly_revenue rows carry period-end dates; earnings_dates rows carry
    report dates with EPS actual/estimate and (sometimes) revenue actual/estimate.
    We join an earnings row to the revenue quarter whose period end lies within
    the 10–120 days before the report date (the report follows the quarter end).
    Extended fields (margins, shares, fcf, net debt) are read if gc_engine has
    stored them under `quarterly_fin` (added in gc_engine 0.9+), else None.
    """
    today = dt.date.today()
    rev_rows = []
    for r in entry.get("quarterly_revenue", []) or []:
        if r.get("revenue_source") == "annual_estimated":
            continue                      # FY/4 proxies are handled by annual_from_gc_state()
        pe = _date(r.get("date"))
        rev = _f(r.get("revenue"))
        if pe and rev is not None and rev > 0:
            rev_rows.append({"period_end": pe, "revenue": rev})
    fin_rows = {}
    for r in entry.get("quarterly_fin", []) or []:     # optional extended block
        pe = _date(r.get("period_end") or r.get("date"))
        if pe:
            fin_rows[pe] = r
    earn_rows = []
    for r in entry.get("earnings_dates", []) or []:
        d = _date(r.get("date"))
        if not d or d > today or r.get("eps_reported") is None:
            continue
        earn_rows.append({
            "report_date": d,
            "eps_actual": _f(r.get("eps_reported")),
            "eps_estimate": _f(r.get("eps_estimate")),
            "revenue_estimate": _f(r.get("revenue_estimate")),
            "revenue_actual": _f(r.get("revenue_reported")),
        })
    earn_rows.sort(key=lambda x: x["report_date"])

    quarters: List[Dict[str, Any]] = []
    used_earn = set()
    for rr in sorted(rev_rows, key=lambda x: x["period_end"]):
        pe = rr["period_end"]
        q: Dict[str, Any] = {k: None for k in (
            "gross_profit", "operating_income", "net_income", "ebitda", "eps_actual",
            "eps_estimate", "revenue_estimate", "revenue_actual", "shares_diluted",
            "fcf", "net_debt", "total_equity")}
        q.update({"period_end": pe, "revenue": rr["revenue"], "avail_date": None})
        # match earnings row: report 10..120 days after period end
        best = None
        for i, er in enumerate(earn_rows):
            if i in used_earn:
                continue
            lag = (er["report_date"] - pe).days
            if 10 <= lag <= 120:
                if best is None or lag < (earn_rows[best]["report_date"] - pe).days:
                    best = i
        if best is not None:
            used_earn.add(best)
            er = earn_rows[best]
            q["avail_date"] = er["report_date"]
            q["eps_actual"] = er["eps_actual"]
            q["eps_estimate"] = er["eps_estimate"]
            q["revenue_estimate"] = er["revenue_estimate"]
            q["revenue_actual"] = er["revenue_actual"]
        else:
            q["avail_date"] = pe + dt.timedelta(days=60)   # conservative availability
        fr = fin_rows.get(pe)
        if fr:
            for k in ("gross_profit", "operating_income", "net_income", "ebitda",
                      "shares_diluted", "fcf", "net_debt", "total_equity"):
                q[k] = _f(fr.get(k))
        quarters.append(q)
    # earnings rows with no revenue quarter (e.g. revenue missing) still carry EPS quality.
    # Their FMP revenueActual extends the revenue history (US names: ~11 quarters instead
    # of 5) — but only when the value is not a duplicate of another quarter's revenue,
    # which is the signature of the ±2-month linkage bug in gc_engine (NVDA Aug-2025 row).
    known_rev = {round(rr["revenue"]) for rr in rev_rows}
    extra = []
    for i, er in enumerate(earn_rows):
        if i in used_earn:
            continue
        ra = er["revenue_actual"]
        if ra is not None and (round(ra) in known_rev or ra <= 0):
            ra = None
        extra.append({
            "period_end": er["report_date"] - dt.timedelta(days=45), "avail_date": er["report_date"],
            "revenue": ra, "gross_profit": None, "operating_income": None, "net_income": None,
            "ebitda": None, "eps_actual": er["eps_actual"], "eps_estimate": er["eps_estimate"],
            "revenue_estimate": er["revenue_estimate"], "revenue_actual": er["revenue_actual"],
            "shares_diluted": None, "fcf": None, "net_debt": None, "total_equity": None,
        })
    # a revenue value repeated across two extra rows is also a linkage artefact
    seen: Dict[float, int] = {}
    for q in extra:
        if q["revenue"] is not None:
            seen[round(q["revenue"])] = seen.get(round(q["revenue"]), 0) + 1
    for q in extra:
        if q["revenue"] is not None and seen.get(round(q["revenue"]), 0) > 1:
            q["revenue"] = None
    # unit / currency guard: FMP revenueActual for ADR-mapped names is in USD while the
    # income statement is in local currency (Toyota, TSMC).  A value more than 3x away
    # from the nearest statement quarter is a different unit, not growth.
    if rev_rows:
        srt = sorted(rev_rows, key=lambda x: x["period_end"])
        for q in extra:
            if q["revenue"] is None:
                continue
            nearest = min(srt, key=lambda rr: abs((rr["period_end"] - q["period_end"]).days))
            ratio = q["revenue"] / nearest["revenue"] if nearest["revenue"] else None
            if ratio is None or ratio > 3.0 or ratio < 1 / 3.0:
                q["revenue"] = None
    quarters.extend(extra)
    quarters.sort(key=lambda x: x["period_end"])
    return quarters


def annual_from_gc_state(entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Annual rows (FY) from a live cache entry: `annual_fin` (gc_engine 0.9+) or the
    annual_estimated (FY/4) revenue proxies written for semi-annual reporters."""
    out = []
    for r in entry.get("annual_fin", []) or []:
        pe = _date(r.get("period_end") or r.get("date"))
        rev = _f(r.get("revenue"))
        if pe and rev is not None and rev > 0:
            out.append({"period_end": pe, "revenue": rev, "gross_profit": _f(r.get("gross_profit")),
                        "operating_income": _f(r.get("operating_income")), "net_income": _f(r.get("net_income")),
                        "shares_diluted": _f(r.get("shares_diluted"))})
    if not out:
        for r in entry.get("quarterly_revenue", []) or []:
            if r.get("revenue_source") != "annual_estimated":
                continue
            pe = _date(r.get("date"))
            rev = _f(r.get("revenue"))
            if pe and rev is not None and rev > 0:
                out.append({"period_end": pe, "revenue": rev * 4.0, "gross_profit": None, "operating_income": None,
                            "net_income": None, "shares_diluted": None})
    out.sort(key=lambda x: x["period_end"])
    return out


MIN_FILING_LAG_DAYS = 10      # a "filing date" closer to the period end than this is not a filing date
FALLBACK_AVAIL_DAYS = 60      # a quarter with no usable filing date and no release date is visible this long after it ends


def quarters_from_fmp(income: Optional[list], balance: Optional[list], cashflow: Optional[list],
                      earnings: Optional[list]) -> List[Dict[str, Any]]:
    """Build quarter rows from FMP /stable endpoints (quarterly statements + earnings)."""
    def rows(lst):
        return [r for r in (lst or []) if isinstance(r, dict) and r.get("date")]

    by_pe: Dict[dt.date, Dict[str, Any]] = {}
    for r in rows(income):
        pe = _date(r.get("date"))
        if not pe:
            continue
        filing = _date(r.get("filingDate") or r.get("fillingDate") or r.get("acceptedDate"))
        q = by_pe.setdefault(pe, {"period_end": pe})
        # When was this quarter public?  (1 Jan 2027, backtest/filing_lag_check.py.)  FMP stamps the period end itself as
        # the "filing date" on 8% of US-filer quarters (history under a predecessor entity: Alphabet before 2015, Broadcom
        # before 2018) and on about two-thirds of foreign filers' quarters (Samsung, SK Hynix, Tokyo Electron: every one).
        # Until today such a quarter was visible on the day it ended — four to six weeks early.  Nobody files within ten days
        # of a quarter's end, so such a date is not a filing date: the quarter is then visible on its earnings-release day
        # (FMP's earnings calendar, below), and at the latest FALLBACK_AVAIL_DAYS after the period end (also when no release
        # is on file; the calendar carries placeholder dates around day 91).
        if filing and filing >= pe + dt.timedelta(days=MIN_FILING_LAG_DAYS):
            q["avail_date"], q["avail_src"] = filing, "filing"
        else:
            q["avail_date"], q["avail_src"] = pe + dt.timedelta(days=FALLBACK_AVAIL_DAYS), "assumed"
        q["revenue"] = _f(r.get("revenue"))
        q["gross_profit"] = _f(r.get("grossProfit"))
        q["operating_income"] = _f(r.get("operatingIncome"))
        q["net_income"] = _f(r.get("netIncome"))
        q["ebitda"] = _f(r.get("ebitda"))
        q["shares_diluted"] = _f(r.get("weightedAverageShsOutDil") or r.get("weightedAverageShsOut"))
    for r in rows(balance):
        pe = _date(r.get("date"))
        if pe in by_pe:
            q = by_pe[pe]
            nd = _f(r.get("netDebt"))
            if nd is None:
                td, cash = _f(r.get("totalDebt")), _f(r.get("cashAndCashEquivalents"))
                nd = (td - cash) if (td is not None and cash is not None) else None
            q["net_debt"] = nd
            q["total_equity"] = _f(r.get("totalStockholdersEquity") or r.get("totalEquity"))
    for r in rows(cashflow):
        pe = _date(r.get("date"))
        if pe in by_pe:
            q = by_pe[pe]
            fcf = _f(r.get("freeCashFlow"))
            if fcf is None:
                ocf, capex = _f(r.get("operatingCashFlow")), _f(r.get("capitalExpenditure"))
                fcf = (ocf + capex) if (ocf is not None and capex is not None) else None   # capex negative in FMP
            q["fcf"] = fcf
    # earnings (report date, EPS/revenue actual vs estimate) -> join to the quarter ending 10..120d before
    pes = sorted(by_pe)
    for r in rows(earnings):
        rd = _date(r.get("date"))
        eps_a = _f(r.get("epsActual") if "epsActual" in r else r.get("actualEarningResult"))
        if rd is None or eps_a is None:
            continue
        cand = [pe for pe in pes if 10 <= (rd - pe).days <= 120]
        if cand:
            pe = max(cand)   # the latest quarter end before the report
            q = by_pe[pe]
            q.setdefault("eps_actual", eps_a)
            q["eps_actual"] = eps_a
            q["eps_estimate"] = _f(r.get("epsEstimated") if "epsEstimated" in r else r.get("estimatedEarning"))
            q["revenue_estimate"] = _f(r.get("revenueEstimated"))
            q["revenue_actual"] = _f(r.get("revenueActual"))
            q["report_date"] = rd
            # the report date is the true availability date for EPS; statements file later
            if q.get("avail_date") is None or rd < q["avail_date"]:
                q["avail_date_eps"] = rd
            # a quarter without a usable filing date: public on its release day, when that is earlier than the fallback
            if q.get("avail_src") in ("assumed", "release") and rd < q["avail_date"]:
                q["avail_date"], q["avail_src"] = rd, "release"
    out = []
    for pe in pes:
        q = by_pe[pe]
        for k in ("gross_profit", "operating_income", "net_income", "ebitda", "eps_actual",
                  "eps_estimate", "revenue_estimate", "revenue_actual", "shares_diluted",
                  "fcf", "net_debt", "total_equity", "revenue"):
            q.setdefault(k, None)
        q.setdefault("avail_date", pe + dt.timedelta(days=FALLBACK_AVAIL_DAYS))
        q.setdefault("avail_src", "assumed")
        out.append(q)
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Fundamental features (point in time)
# ──────────────────────────────────────────────────────────────────────────────
def _visible(quarters: List[Dict[str, Any]], asof: dt.date) -> List[Dict[str, Any]]:
    """Quarters whose statements were available on `asof` (EPS may be visible earlier)."""
    vis = []
    for q in quarters:
        ad = q.get("avail_date")
        if ad is not None and ad <= asof:
            vis.append(q)
    return vis


def _eps_visible(quarters: List[Dict[str, Any]], asof: dt.date) -> List[Dict[str, Any]]:
    vis = []
    for q in quarters:
        ad = q.get("avail_date_eps") or q.get("avail_date")
        if ad is not None and ad <= asof and q.get("eps_actual") is not None:
            vis.append(q)
    return vis


def _yoy_series(vals: List[Optional[float]]) -> List[Optional[float]]:
    out: List[Optional[float]] = []
    for i, v in enumerate(vals):
        if i >= 4 and v is not None and vals[i - 4] not in (None, 0) and vals[i - 4] > 0:
            out.append(v / vals[i - 4] - 1.0)
        else:
            out.append(None)
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Cyclicals lane (Raul, 1 Jan 2027): "sectors known to be cyclical need a different way to detect them earlier,
# and once they are bound to go parabolic, a proper exit".  Which names count as cyclical is decided by industry
# (CYCLICAL_INDUSTRIES / CYCLICAL_TICKERS); the signals below are computed from the quarterly statements visible
# on the day.  Nothing here changes the ordinary scoring.
# ──────────────────────────────────────────────────────────────────────────────
CYCLICAL_INDUSTRIES = {"semiconductors", "semiconductor equipment & materials"}
CYCLICAL_TICKERS = {"MU", "WDC", "STX", "SNDK", "NTAP", "PSTG", "SMCI",         # memory / storage / servers listed under other industries
                    "000660.KS", "005930.KS", "285A.T"}                        # SK Hynix, Samsung Electronics, Kioxia (home listings)


def is_cyclical(industry: Optional[str], ticker: Optional[str] = None) -> bool:
    i = (industry if isinstance(industry, str) else "").strip().lower()
    return i in CYCLICAL_INDUSTRIES or (ticker or "").upper() in CYCLICAL_TICKERS


CYC_STALE_DAYS = 200


def cyclical_features(quarters: List[Dict[str, Any]], asof: dt.date) -> Dict[str, Any]:
    """Cycle-position signals from the quarters visible on `asof` (point in time):
      cyc_turn   — coming off a slowdown (YoY growth <= +5% somewhere in the last 6 quarters), YoY growth has now
                   improved two quarters in a row, and the TTM operating margin is still below its 5-year median:
                   early in an up-cycle.
      cyc_up     — YoY growth positive and accelerating (or 25%+) with no peak signature: mid-cycle, still eligible.
      cyc_late   — TTM operating margin at 90%+ of its 10-year high: late cycle.
      cyc_peak   — late AND YoY growth decelerating: the peak signature (exit).
      cyc_proven — the business earned a 20%+ TTM operating margin at some point in the last 10 years.
      cyc_amp_hi / cyc_amp_lo — highest / lowest quarterly YoY growth in the last 10 years (an empirical cyclicality
                   measure: boom and bust both seen)."""
    f: Dict[str, Any] = {"cyc_turn": False, "cyc_up": False, "cyc_up_raw": False, "cyc_late": False, "cyc_peak": False, "cyc_proven": False,
                         "cyc_amp_hi": None, "cyc_amp_lo": None, "cyc_om_ttm": None, "cyc_om_med5y": None, "cyc_om_max10y": None,
                         "cyc_stale": False}
    vis = _visible(quarters, asof)
    revq = [q for q in vis if q.get("revenue") not in (None, 0) and q["revenue"] > 0]
    # a report is missing when the newest quarter on file ended more than CYC_STALE_DAYS ago (a quarter plus its filing lag
    # is ~150 days at most): the readings below are then old news and the lane's gate treats them as closed
    f["cyc_stale"] = bool(revq and (asof - revq[-1]["period_end"]).days > CYC_STALE_DAYS)
    if len(revq) >= 6:
        # the bare up-cycle read, available from 6 quarters (spin-offs such as SanDisk): growth positive and accelerating, or 25%+
        yy = _yoy_series([q["revenue"] for q in revq])
        if yy[-1] is not None and yy[-2] is not None:
            f["cyc_up_raw"] = bool(yy[-1] > 0 and (yy[-1] > yy[-2] or yy[-1] >= 0.25))
    if len(revq) < 12:
        return f
    rev = [q["revenue"] for q in revq]
    oi = [q.get("operating_income") for q in revq]
    yoy = _yoy_series(rev)
    om_ttm: List[Optional[float]] = []
    for k in range(len(rev)):
        if k < 3 or any(v is None for v in oi[k - 3:k + 1]):
            om_ttm.append(None)
        else:
            om_ttm.append(sum(oi[k - 3:k + 1]) / sum(rev[k - 3:k + 1]))
    y10 = [y for y in yoy[-40:] if y is not None]
    m10 = [m for m in om_ttm[-40:] if m is not None]
    m5 = [m for m in om_ttm[-20:] if m is not None]
    if y10:
        f["cyc_amp_hi"], f["cyc_amp_lo"] = max(y10), min(y10)
    if m10:
        f["cyc_om_max10y"] = max(m10)
        f["cyc_proven"] = max(m10) >= 0.20
    if m5:
        f["cyc_om_med5y"] = float(np.median(m5))
    f["cyc_om_ttm"] = om_ttm[-1]
    y1, y2, y3 = yoy[-1], yoy[-2], yoy[-3]
    last6 = [y for y in yoy[-6:] if y is not None]
    if None not in (y1, y2, y3) and om_ttm[-1] is not None and m5 and last6:
        f["cyc_turn"] = bool(y1 > y2 > y3 and min(last6) <= 0.05 and om_ttm[-1] < f["cyc_om_med5y"])
    if om_ttm[-1] is not None and m10 and f["cyc_om_max10y"] > 0:
        f["cyc_late"] = bool(om_ttm[-1] >= 0.90 * f["cyc_om_max10y"])
        f["cyc_peak"] = bool(f["cyc_late"] and y1 is not None and y2 is not None and y1 < y2)
    # up-cycle: growth positive and still accelerating (or running at 25%+), and no peak signature yet — the gate that stays
    # open through the middle of the cycle (the turn gate closes once margins cross their 5-year median)
    if y1 is not None and y2 is not None:
        f["cyc_up"] = bool(y1 > 0 and (y1 > y2 or y1 >= 0.25) and not f["cyc_peak"])
    return f


def fundamental_features(quarters: List[Dict[str, Any]], asof: dt.date,
                         annual: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Raw (un-ranked) features for one ticker as of `asof`.  None = not computable.
    `annual` (FY rows) fills growth-durability and margin features when the quarterly
    history is too short (non-US names with 5 quarters), flagged with `annual_fallback`."""
    f: Dict[str, Any] = {"n_quarters": 0, "n_rev_quarters": 0}
    vis = _visible(quarters, asof)
    revq = [q for q in vis if q.get("revenue") not in (None, 0) and q["revenue"] > 0]
    f["n_quarters"] = len(vis)
    f["n_rev_quarters"] = len(revq)
    f["last_period_end"] = revq[-1]["period_end"].isoformat() if revq else None

    # ---- revenue growth ----
    if revq:
        rev = [q["revenue"] for q in revq]
        yoy = _yoy_series(rev)
        yoy_valid = [y for y in yoy if y is not None]
        f["g_q"] = yoy[-1]
        f["g_q_prev"] = yoy[-2] if len(yoy) >= 2 else None
        f["accel"] = (yoy[-1] - yoy[-2]) if (yoy[-1] is not None and len(yoy) >= 2 and yoy[-2] is not None) else None
        if len(rev) >= 8:
            ttm, ttm_prev = sum(rev[-4:]), sum(rev[-8:-4])
            f["g_ttm"] = ttm / ttm_prev - 1.0 if ttm_prev > 0 else None
        else:
            f["g_ttm"] = None
        if len(rev) >= 16:
            ttm, ttm_3y = sum(rev[-4:]), sum(rev[-16:-12])
            f["g_3y"] = (ttm / ttm_3y) ** (1 / 3) - 1.0 if ttm_3y > 0 else None
        else:
            f["g_3y"] = None
        last8 = [y for y in yoy[-8:] if y is not None]
        f["share15_8q"] = (sum(1 for y in last8 if y >= 0.15) / len(last8)) if len(last8) >= 4 else None
        f["consistency_8q"] = (sum(1 for y in last8 if y > 0) / len(last8)) if len(last8) >= 4 else None
        f["ttm_revenue"] = sum(rev[-4:]) if len(rev) >= 4 else None
        # ---- margins ----
        gp = [q.get("gross_profit") for q in revq]
        oi = [q.get("operating_income") for q in revq]
        fcf = [q.get("fcf") for q in revq]
        if len(rev) >= 4 and all(x is not None for x in gp[-4:]):
            f["gm_ttm"] = sum(gp[-4:]) / sum(rev[-4:])
            if len(rev) >= 8 and all(x is not None for x in gp[-8:-4]):
                f["gm_chg"] = f["gm_ttm"] - sum(gp[-8:-4]) / sum(rev[-8:-4])
        if len(rev) >= 4 and all(x is not None for x in oi[-4:]):
            f["om_ttm"] = sum(oi[-4:]) / sum(rev[-4:])
            if len(rev) >= 8 and all(x is not None for x in oi[-8:-4]):
                f["om_chg"] = f["om_ttm"] - sum(oi[-8:-4]) / sum(rev[-8:-4])
        if len(rev) >= 4 and all(x is not None for x in fcf[-4:]):
            f["fcf_margin"] = sum(fcf[-4:]) / sum(rev[-4:])
        # ---- returns on capital (TTM operating income after 21% tax / invested capital) ----
        eq = revq[-1].get("total_equity")
        nd = revq[-1].get("net_debt")
        if len(rev) >= 4 and all(x is not None for x in oi[-4:]) and eq is not None:
            nopat = sum(oi[-4:]) * 0.79
            inv_cap = eq + (nd if nd is not None else 0.0)
            if inv_cap > 0:
                f["roic"] = nopat / inv_cap
            elif nopat > 0:
                f["roic"] = 1.0          # negative book equity with positive profits: buyback compounder
        # ---- dilution & leverage ----
        sh = [q.get("shares_diluted") for q in revq]
        if len(sh) >= 5 and sh[-1] and sh[-5]:
            f["share_chg_1y"] = sh[-1] / sh[-5] - 1.0
        if len(sh) >= 13 and sh[-1] and sh[-13]:
            f["share_chg_3y"] = sh[-1] / sh[-13] - 1.0
        ebitda = [q.get("ebitda") for q in revq]
        if nd is not None and len(ebitda) >= 4 and all(x is not None for x in ebitda[-4:]) and sum(ebitda[-4:]) > 0:
            f["nd_ebitda"] = nd / sum(ebitda[-4:])
        elif nd is not None and len(oi) >= 4 and all(x is not None for x in oi[-4:]) and sum(oi[-4:]) > 0:
            f["nd_ebitda"] = nd / sum(oi[-4:])

    # ---- annual fallbacks (FY rows visible ~90 days after period end) ----
    ann = [a for a in (annual or []) if a.get("period_end") and (a["period_end"] + dt.timedelta(days=90)) <= asof
           and a.get("revenue")]
    if ann:
        arev = [a["revenue"] for a in ann]
        a_yoy = [arev[i] / arev[i - 1] - 1.0 for i in range(1, len(arev)) if arev[i - 1] > 0]
        used = False
        if f.get("g_3y") is None and len(arev) >= 4 and arev[-4] > 0:
            f["g_3y"] = (arev[-1] / arev[-4]) ** (1 / 3) - 1.0; used = True
        if f.get("g_ttm") is None and a_yoy:
            f["g_ttm"] = a_yoy[-1]; used = True
        if f.get("share15_8q") is None and len(a_yoy) >= 2:
            f["share15_8q"] = sum(1 for y in a_yoy[-3:] if y >= 0.15) / len(a_yoy[-3:]); used = True
        if f.get("consistency_8q") is None and len(a_yoy) >= 2:
            f["consistency_8q"] = sum(1 for y in a_yoy[-3:] if y > 0) / len(a_yoy[-3:]); used = True
        if f.get("ttm_revenue") is None:
            f["ttm_revenue"] = arev[-1]; used = True
        agp = [a.get("gross_profit") for a in ann]
        aoi = [a.get("operating_income") for a in ann]
        if f.get("gm_ttm") is None and agp[-1] is not None:
            f["gm_ttm"] = agp[-1] / arev[-1]; used = True
            if len(ann) >= 2 and agp[-2] is not None and arev[-2] > 0:
                f["gm_chg"] = f["gm_ttm"] - agp[-2] / arev[-2]
        if f.get("om_ttm") is None and aoi[-1] is not None:
            f["om_ttm"] = aoi[-1] / arev[-1]; used = True
            if len(ann) >= 2 and aoi[-2] is not None and arev[-2] > 0:
                f["om_chg"] = f["om_ttm"] - aoi[-2] / arev[-2]
        ash = [a.get("shares_diluted") for a in ann]
        if f.get("share_chg_1y") is None and len(ash) >= 2 and ash[-1] and ash[-2]:
            f["share_chg_1y"] = ash[-1] / ash[-2] - 1.0; used = True
        if used:
            f["annual_fallback"] = True
        f["n_annual"] = len(ann)

    # ---- earnings quality (uses report dates, visible possibly before statements) ----
    eq_rows = _eps_visible(quarters, asof)[-4:]
    sur, dual, n_rev_est = [], 0.0, 0
    for q in eq_rows:
        e, a = q.get("eps_estimate"), q.get("eps_actual")
        s = None
        if e is not None and a is not None and abs(e) > 0.005:
            s = (a - e) / abs(e)
        if s is not None:
            sur.append(max(-0.5, min(0.5, s)))
            re_, ra = q.get("revenue_estimate"), q.get("revenue_actual") or q.get("revenue")
            if re_ is not None and ra is not None and re_ > 0:
                n_rev_est += 1
                if s >= 0.05 and (ra / re_ - 1.0) >= 0.02:
                    dual += 1.0
            elif s >= 0.05:
                dual += 0.5
    # estimates that are off by >=50% in 3 of the last 4 quarters are a unit/currency
    # mismatch (pence vs pounds, local vs ADR), not information — drop them.
    if sur and sum(1 for s in sur if abs(s) >= 0.5) >= 3:
        f["n_sur"] = len(sur)
        f["estimates_unreliable"] = True
        sur = []
    if sur:
        f["sue4"] = float(np.mean(sur))
        f["latest_surprise"] = sur[-1]
        f["dual4"] = dual / len(sur)
        f["n_sur"] = len(sur)
        # beat streaks (Raul, 1 Jan 2027: "strong companies that start beating will accelerate"): consecutive reports, ending at
        # the latest, with an EPS beat of BEAT_EPS or more and revenue at or above its estimate where one is on file
        flags = beat_flags(_eps_visible(quarters, asof)[-8:])
        if flags and flags[-1] is not None:
            n_ = 0
            for b_ in reversed(flags):
                if b_:
                    n_ += 1
                else:
                    break                                   # a miss, or a report without an estimate, ends the streak
            f["beat_streak"] = n_
            f["beat_now"] = bool(flags[-1])
            f["beat_start"] = bool(flags[-1] and len(flags) >= 2 and flags[-2] is False)
    return f


BEAT_EPS = 0.05          # an EPS surprise of 5% or more counts as a beat (the bar the dual-beat count has always used)


def beat_flags(rows: List[Dict[str, Any]], eps_min: float = BEAT_EPS, rev_min: Optional[float] = 0.0) -> List[Optional[bool]]:
    """Per report, oldest to newest: True = beat, False = no beat, None = no usable estimate. A beat = EPS surprise >= eps_min
    and, where a revenue estimate is on file and rev_min is not None, revenue surprise >= rev_min."""
    out: List[Optional[bool]] = []
    for q in rows:
        e, a = q.get("eps_estimate"), q.get("eps_actual")
        if e is None or a is None or abs(e) <= 0.005:
            out.append(None)
            continue
        s_ = (a - e) / abs(e)
        if abs(s_) >= 3.0:                                  # a unit or currency mismatch, not a surprise
            out.append(None)
            continue
        ok = s_ >= eps_min
        re_, ra = q.get("revenue_estimate"), q.get("revenue_actual") or q.get("revenue")
        if ok and rev_min is not None and re_ is not None and ra is not None and re_ > 0:
            ok = (ra / re_ - 1.0) >= rev_min
        out.append(bool(ok))
    return out


def exclusion_reason(sector: Optional[str], industry: Optional[str], feats: Dict[str, Any]) -> Optional[str]:
    s = (sector if isinstance(sector, str) else "").strip().lower()          # NaN / None: no label
    i = (industry if isinstance(industry, str) else "").strip().lower()
    if s in EXCLUDED_SECTORS:
        return f"sector:{sector}"
    if lane_for(sector, industry) == "financials":
        pass                                   # scored in the financials lane, not excluded
    elif i in EXCLUDED_INDUSTRY_EXACT:
        return f"industry:{industry}"
    else:
        for sub in EXCLUDED_INDUSTRY_SUBSTRINGS:
            if sub in i:
                return f"industry:{industry}"
    if feats.get("n_rev_quarters", 0) < MIN_QUARTERS and feats.get("n_sur", 0) < MIN_QUARTERS:
        return "insufficient history"
    ttm = feats.get("ttm_revenue")
    if ttm is not None and ttm < MIN_TTM_REVENUE_USD:
        return "revenue < $100m"
    return None


# ──────────────────────────────────────────────────────────────────────────────
# Cross-sectional scoring
# ──────────────────────────────────────────────────────────────────────────────
def _pr(s: pd.Series) -> pd.Series:
    """Percentile rank 0..100 ignoring NaN."""
    return s.rank(pct=True, na_option="keep") * 100.0


def _pr_sector(df: pd.DataFrame, col: str, min_group: int = 8) -> pd.Series:
    """Percentile rank within sector when the sector has >= min_group values, else global."""
    glob = _pr(df[col])
    if "sector" not in df.columns:
        return glob
    out = glob.copy()
    for sec, g in df.groupby(df["sector"].fillna("?")):
        if g[col].notna().sum() >= min_group:
            out.loc[g.index] = _pr(g[col])
    return out


def score_universe(feat: pd.DataFrame) -> pd.DataFrame:
    """feat: one row per ticker; columns = fundamental_features keys (+ sector, industry,
    excluded, rev_30d, rev_90d optional).  Returns sub-scores, composite, coverage, rank."""
    df = feat.copy()
    for c in ("g_q", "g_ttm", "g_3y", "accel", "share15_8q", "consistency_8q", "gm_ttm", "gm_chg",
              "om_chg", "fcf_margin", "roic", "sue4", "dual4", "latest_surprise", "share_chg_1y",
              "nd_ebitda", "rev_30d", "rev_90d"):
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if "excluded" not in df.columns:
        df["excluded"] = None
    excl = df["excluded"]
    if pd.api.types.is_bool_dtype(excl):
        eligible = ~excl.fillna(False).astype(bool)
    else:
        eligible = excl.isna() | (excl.astype(str).str.strip().isin(["", "None", "nan", "False"]))
    if "lane" not in df.columns:
        df["lane"] = [lane_for(sec, ind) for sec, ind in zip(df.get("sector", pd.Series(index=df.index, dtype=object)),
                                                             df.get("industry", pd.Series(index=df.index, dtype=object)))]
    df["lane"] = df["lane"].fillna("core")
    subs = []
    for lane_name, e in df[eligible].groupby("lane"):
        e = e.copy()
        if lane_name == "financials":
            for c in FINANCIALS_DROP:
                e[c] = np.nan
        subs.append(_subscores(e))
    sub = pd.concat(subs) if subs else pd.DataFrame(index=df.index[:0])

    out = df.join(sub, how="left")
    # rank and percentile within the lane (core list unchanged by the financials lane)
    out["rank"] = out.groupby("lane")["compounder_score"].rank(ascending=False, method="min")
    out["score_pct"] = out.groupby("lane")["compounder_score"].rank(pct=True) * 100.0
    out["status"] = np.where(~eligible, "excluded",
                             np.where(out["compounder_score"].isna(), "insufficient data", "scored"))
    return out


def _subscores(e: pd.DataFrame) -> pd.DataFrame:
    """Sub-scores (percentiles within the frame given) + coverage + composite for one lane."""
    sub = pd.DataFrame(index=e.index)

    # growth level: average percentile of available horizons (clipped to tame outliers)
    gl = pd.concat([_pr(e["g_q"].clip(-0.6, 3.0)), _pr(e["g_ttm"].clip(-0.6, 3.0)), _pr(e["g_3y"].clip(-0.6, 2.0))], axis=1)
    sub["growth_level"] = gl.mean(axis=1, skipna=True).where(gl.notna().any(axis=1))

    # growth durability: bounded fractions + accel percentile
    acc = _pr(e["accel"].clip(-1.0, 1.0))
    parts = pd.concat([e["share15_8q"] * 100.0, acc, e["consistency_8q"] * 100.0], axis=1)
    w = np.array([0.5, 0.25, 0.25])
    num = (parts.fillna(0.0).values * w).sum(axis=1)
    den = (parts.notna().values * w).sum(axis=1)
    sub["growth_durability"] = pd.Series(np.where(den > 0, num / np.where(den > 0, den, 1), np.nan), index=e.index)

    # profitability trajectory
    pt = pd.concat([_pr_sector(e, "gm_ttm"), _pr(e["gm_chg"].clip(-0.3, 0.3)), _pr(e["om_chg"].clip(-0.3, 0.3)),
                    _pr(e["fcf_margin"].clip(-1.0, 1.0))], axis=1)
    sub["profitability"] = pt.mean(axis=1, skipna=True).where(pt.notna().any(axis=1))

    # returns on capital (sector-neutral)
    sub["returns_on_capital"] = _pr_sector(e.assign(roic=e["roic"].clip(-1.0, 1.5)), "roic")

    # earnings quality
    eqp = pd.concat([0.4 * _pr(e["sue4"]), 0.4 * (e["dual4"] * 100.0), 0.2 * _pr(e["latest_surprise"])], axis=1)
    sub["earnings_quality"] = (eqp.sum(axis=1, skipna=True) / pd.concat(
        [0.4 * e["sue4"].notna(), 0.4 * e["dual4"].notna(), 0.2 * e["latest_surprise"].notna()], axis=1).sum(axis=1)
    ).where(e["sue4"].notna())

    # revisions (live only: 30/90-day change in next-FY consensus)
    rv = pd.concat([_pr(e["rev_30d"]), _pr(e["rev_90d"])], axis=1)
    sub["revisions"] = rv.mean(axis=1, skipna=True).where(rv.notna().any(axis=1))

    # balance sheet & dilution: less dilution and less leverage rank higher
    bs = pd.concat([0.6 * _pr(-e["share_chg_1y"].clip(-0.5, 0.5)), 0.4 * _pr(-e["nd_ebitda"].clip(-10, 10))], axis=1)
    bsw = pd.concat([0.6 * e["share_chg_1y"].notna(), 0.4 * e["nd_ebitda"].notna()], axis=1).sum(axis=1)
    sub["balance_sheet"] = (bs.sum(axis=1, skipna=True) / bsw.replace(0, np.nan))

    # composite with renormalised weights
    wv = pd.Series(WEIGHTS)
    avail = sub[wv.index].notna()
    cov = (avail * wv).sum(axis=1) / wv.sum()
    comp = (sub[wv.index].fillna(0.0) * wv).sum(axis=1) / (avail * wv).sum(axis=1).replace(0, np.nan)
    sub["coverage"] = cov
    sub["compounder_score"] = comp.where(cov >= MIN_COVERAGE)

    return sub


# ──────────────────────────────────────────────────────────────────────────────
# Inflection rule (shared by report and backtest)
# ──────────────────────────────────────────────────────────────────────────────
INFLECTION_MIN_GQ = 0.40        # latest-quarter revenue growth
INFLECTION_MIN_ACCEL = 0.15     # acceleration vs prior quarter, with growth itself >= 15%
INFLECTION_MIN_SURPRISE = 0.10  # latest EPS surprise (ignored when at the ±50% clip = unit mismatch)


def inflection_mask(df: pd.DataFrame) -> pd.Series:
    """Growth turning sharply up AND the tape confirms.  Needs columns state, status,
    n_rev_quarters, g_q, accel, latest_surprise.  No coverage / rank requirement."""
    d = df
    g_q = pd.to_numeric(d.get("g_q"), errors="coerce")
    accel = pd.to_numeric(d.get("accel"), errors="coerce")
    sur = pd.to_numeric(d.get("latest_surprise"), errors="coerce")
    nq = pd.to_numeric(d.get("n_rev_quarters"), errors="coerce").fillna(0)
    # Backtest 2014-2026 (465 doubling episodes in names with fundamentals), catch rate before half the
    # move / P(+50% in 12M) / P(-30%): this rule 57% / 13.6% / 5.4%; requiring growth >= 0 on the accel and
    # surprise paths 48% / 13.7% / 6.0%; requiring growth >= 15% 41% / 15.9% / 7.5%.  The unconditional
    # version catches the most runs at equal precision, so it stays; the surprise path ignores values at
    # the ±50% clip (a unit or currency mismatch in the estimate, not information).
    growth_turn = (g_q >= INFLECTION_MIN_GQ) | (accel >= INFLECTION_MIN_ACCEL) | \
                  ((sur >= INFLECTION_MIN_SURPRISE) & (sur < 0.499))
    return d["state"].isin(BUY_STATES) & (d["status"] != "excluded") & (nq >= 4) & growth_turn.fillna(False)


# ──────────────────────────────────────────────────────────────────────────────
# Technical frame + state machine (daily, vectorised)
# ──────────────────────────────────────────────────────────────────────────────
def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    h, l, c = df["High"], df["Low"], df["Close"]
    pc = c.shift(1)
    tr = pd.concat([(h - l), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def technical_frame(df: pd.DataFrame, bench_close: Optional[pd.Series] = None) -> pd.DataFrame:
    """Daily indicators for one ticker.  df: OHLCV indexed by date (adjusted close)."""
    d = df[["Open", "High", "Low", "Close", "Volume"]].astype(float).dropna(subset=["Close"]).copy()
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    t = pd.DataFrame(index=d.index)
    t["close"] = c
    t["sma20"] = c.rolling(20).mean()
    t["sma50"] = c.rolling(50).mean()
    t["sma150"] = c.rolling(150).mean()
    t["sma200"] = c.rolling(200).mean()
    t["sma200_20ago"] = t["sma200"].shift(20)
    t["ema20"] = c.ewm(span=20, adjust=False).mean()
    t["ema50"] = c.ewm(span=50, adjust=False).mean()
    t["hi252"] = c.rolling(252).max()
    t["lo252"] = c.rolling(252).min()
    t["hi60_prior"] = h.rolling(60).max().shift(1)
    t["hi60c"] = c.rolling(60).max()
    t["atr"] = _atr(d, 14)
    rng = (h - l).replace(0, np.nan)
    t["clv"] = ((2 * c - h - l) / rng).fillna(0.0)
    t["avgvol20"] = v.rolling(20).mean()
    t["volr"] = v / t["avgvol20"].replace(0, np.nan)
    t["vol10_60"] = v.rolling(10).mean() / v.rolling(60).mean().replace(0, np.nan)
    t["ret20"] = c / c.shift(20) - 1.0
    t["ret63"] = c / c.shift(63) - 1.0
    t["ret126"] = c / c.shift(126) - 1.0
    t["ret252"] = c / c.shift(252) - 1.0
    t["mom12_1"] = c.shift(21) / c.shift(252) - 1.0
    if bench_close is not None:
        b = bench_close.reindex(t.index).ffill()
        t["rs63"] = t["ret63"] - (b / b.shift(63) - 1.0)
    else:
        t["rs63"] = t["ret63"]
    t["dd60"] = c / t["hi60c"] - 1.0
    t["dd252"] = c / t["hi252"] - 1.0
    t["below200_5"] = (c < t["sma200"]).rolling(5).sum() >= 5
    t["cross50"] = (c > t["sma50"]) & (c.shift(1) <= t["sma50"].shift(1))
    # ignition bars (signed): up-move >= 0.5 ATR, CLV >= 0.70, volume >= 2x avg20
    up = (c - c.shift(1))
    bar = (up >= 0.5 * t["atr"]) & (t["clv"] >= 0.70) & (t["volr"] >= 2.0)
    run = bar.astype(int).groupby((~bar).cumsum()).cumsum()        # consecutive run length
    t["ign_run"] = run
    # run of >=3 completed at bar i: cumulative move from close before run start
    start_close = c.shift(1).where(run == 1).ffill()
    cum_ok = (c - start_close) >= 1.5 * t["atr"]
    ign_event = (run >= 3) & cum_ok
    t["ign_event"] = ign_event
    # recent ignition: an event in the last 15 bars and price still above the pre-run close
    ev_close = start_close.where(ign_event).ffill()
    ev_age = (~ign_event).astype(int).groupby(ign_event.cumsum()).cumsum()
    t["ign_recent"] = ign_event.cumsum().gt(0) & (ev_age <= 15) & (c >= ev_close)
    return t


def state_series(t: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """Daily state labels and `extended` flag from a technical_frame."""
    c = t["close"]
    stage2_core = (c > t["sma150"]) & (c > t["sma200"]) & (t["sma200"] > t["sma200_20ago"]) & \
                  (t["sma50"] > t["sma150"]) & (t["sma150"] > t["sma200"]) & (c >= 1.30 * t["lo252"]) & (t["rs63"] > 0)
    confirmed = stage2_core & (c >= 0.75 * t["hi252"])
    # event days
    breakout_ev = (c >= t["hi60_prior"] - 0.25 * t["atr"]) & (t["volr"] >= 1.25) & (t["clv"] >= 0.5) & \
                  (t["ret20"] >= 0.08) & (t["ema20"] > t["ema50"])
    pullback_ev = (c > t["sma150"]) & (t["sma150"] > t["sma200"]) & (t["dd60"].shift(1).between(-0.20, -0.08)) & \
                  (t["vol10_60"].shift(1) < 0.8) & t["cross50"] & (t["clv"] >= 0.5) & (t["volr"] >= 1.25)
    # a state lasts up to 10 bars after its event while the setup still holds
    bo_recent = breakout_ev.fillna(False).astype(int).rolling(10, min_periods=1).max().astype(bool)
    pb_recent = pullback_ev.fillna(False).astype(int).rolling(10, min_periods=1).max().astype(bool)
    breakout = bo_recent & (c >= t["hi60_prior"] * 0.97) & (t["ema20"] > t["ema50"])
    pullback = pb_recent & (c > t["sma50"]) & (c > t["sma150"])
    ignition = t["ign_recent"].astype(bool)
    caution = (c < t["sma150"]) | (t["rs63"] < -0.10) | (t["sma50"] < t["sma150"])
    exit_ = t["below200_5"].astype(bool) | (t["dd252"] < -0.30)
    extended = (c > t["sma20"] + 2.5 * t["atr"]) | (c > 1.25 * t["sma50"])

    state = pd.Series("Base", index=t.index, dtype=object)
    state[confirmed.fillna(False)] = "Confirmed trend"
    state[breakout.fillna(False)] = "Breakout"
    state[pullback.fillna(False)] = "Pullback-buy"
    state[ignition.fillna(False)] = "Ignition"
    state[caution.fillna(False)] = "Caution"
    state[exit_.fillna(False)] = "Exit"
    state[t["sma200"].isna()] = "Base"
    return state, extended.fillna(False)


# ──────────────────────────────────────────────────────────────────────────────
# Tape Circuit Breaker (TCB-lite) — Raul's position-level breaker from the
# memory-cycle repo (src/analysis/tape_circuit_breaker.py v3.42/43), reduced to its
# deterministic core so it can run on every ticker in the backtest:
#   shock        any of the last 15 sessions with return <= max(-8%, -3 sigma_120)
#   drawdown     close <= -20% from the trailing 250-day high (stop-out at -30%)
#   distribution >= 4 of the last 20 sessions closing <= -1.5% on volume >= 1.3x 50d median
#   trend_break  close < SMA50, SMA50 below its value 10 sessions ago, SMA20 < SMA50
# Levels: L1 any component; L2 >= 3 components, or shock+drawdown, or stop-out;
# L3 = L2 and (trend_break or stop-out).  The level ratchets up and only resets after
# 10 consecutive closes above SMA50 with the drawdown back inside -15%.
# Not included: BREAKING (needs the framework phase) and Distribution v2 (v1 is kept).
# ──────────────────────────────────────────────────────────────────────────────
TCB_SHOCK_SIGMA = 3.0
TCB_SHOCK_ABS = -0.08
TCB_SHOCK_LOOKBACK = 15
TCB_DD_FIRE = -0.20
TCB_DD_STOPOUT = -0.30
TCB_DIST_RET = -0.015
TCB_DIST_VOL_MULT = 1.3
TCB_DIST_WINDOW = 20
TCB_DIST_MIN_DAYS = 4
TCB_PEAK_WINDOW = 250
TCB_DEESC_ABOVE_MA50 = 10
TCB_DEESC_DD = -0.15


def tcb_components(df: pd.DataFrame) -> pd.DataFrame:
    """Daily TCB-lite component flags for one ticker (df: OHLCV with Close, Volume)."""
    c = df["Close"].astype(float)
    v = df["Volume"].astype(float) if "Volume" in df.columns else pd.Series(np.nan, index=df.index)
    rets = c.pct_change()
    sigma = rets.rolling(120, min_periods=30).std().shift(1)
    thr = np.maximum(TCB_SHOCK_ABS, -TCB_SHOCK_SIGMA * sigma.fillna(TCB_SHOCK_ABS / -TCB_SHOCK_SIGMA))
    shock_day = rets <= thr
    out = pd.DataFrame(index=df.index)
    out["shock"] = shock_day.astype(int).rolling(TCB_SHOCK_LOOKBACK, min_periods=1).max().astype(bool)
    dd = c / c.rolling(TCB_PEAK_WINDOW, min_periods=20).max() - 1.0
    out["dd"] = dd
    out["drawdown"] = dd <= TCB_DD_FIRE
    out["stopout"] = dd <= TCB_DD_STOPOUT
    if v.notna().sum() >= 60:
        med50 = v.rolling(50, min_periods=20).median()
        dist_day = (rets <= TCB_DIST_RET) & (v >= TCB_DIST_VOL_MULT * med50)
        out["distribution"] = dist_day.astype(int).rolling(TCB_DIST_WINDOW, min_periods=1).sum() >= TCB_DIST_MIN_DAYS
    else:
        out["distribution"] = False
    sma20 = c.rolling(20).mean()
    sma50 = c.rolling(50).mean()
    out["trend_break"] = (c < sma50) & (sma50 < sma50.shift(10)) & (sma20 < sma50)
    out["above50"] = c > sma50
    return out


def tcb_levels(df: pd.DataFrame) -> pd.Series:
    """Daily TCB-lite level 0..3 with the ratchet/de-escalation hysteresis."""
    comp = tcb_components(df)
    n = comp[["shock", "drawdown", "distribution", "trend_break"]].fillna(False).astype(int).sum(axis=1).values
    shock = comp["shock"].fillna(False).values
    ddn = comp["drawdown"].fillna(False).values
    stop = comp["stopout"].fillna(False).values
    tb = comp["trend_break"].fillna(False).values
    raw = np.where(n >= 1, 1, 0)
    raw = np.where((n >= 3) | (shock & ddn) | stop, 2, raw)
    raw = np.where((raw >= 2) & (tb | stop), 3, raw)
    above = comp["above50"].fillna(False).tolist()
    dd = comp["dd"].fillna(0.0).tolist()
    raw_l = raw.tolist()
    run_above = 0
    held = 0
    out = [0] * len(raw_l)
    for i in range(len(raw_l)):
        run_above = run_above + 1 if above[i] else 0
        if held > 0 and run_above >= TCB_DEESC_ABOVE_MA50 and dd[i] > TCB_DEESC_DD:
            held = 0
        if raw_l[i] > held:
            held = raw_l[i]
        out[i] = held
    return pd.Series(np.asarray(out, dtype=np.int8), index=df.index, name="tcb")


# ──────────────────────────────────────────────────────────────────────────────
# Live report helper: rank the whole earnings cache
# ──────────────────────────────────────────────────────────────────────────────
def score_gc_state(earnings_cache: Dict[str, Dict[str, Any]], asof: Optional[dt.date] = None,
                   meta: Optional[Dict[str, Dict[str, str]]] = None, pool_lanes: bool = False) -> pd.DataFrame:
    """Compounder Score for every ticker in docs/gc_state.json (fundamentals only).
    pool_lanes=True scores the financials lane together with the core names in one pool (the fintech add-on ranks)."""
    asof = asof or dt.date.today()
    rows = []
    for t, entry in earnings_cache.items():
        if not isinstance(entry, dict):
            continue
        if entry.get("status") == "below_min_mcap" or entry.get("below_min_mcap"):
            continue
        info = entry.get("info") or {}
        m = (meta or {}).get(t, {})
        # yfinance sector/industry (English) drive exclusions and sector-neutral ranks;
        # the report's own (localised) sector label is kept for display only.
        sector = info.get("sector") or m.get("sector")
        industry = info.get("industry") or m.get("industry")
        quarters = quarters_from_gc_state(entry)
        f = fundamental_features(quarters, asof, annual=annual_from_gc_state(entry))
        f["ticker"] = t
        f["name"] = info.get("short_name") or m.get("name") or t
        f["sector"] = sector
        f["industry"] = industry
        f["sector_display"] = m.get("sector") or sector
        f["mcap_usd"] = _f(entry.get("_mcap_usd")) or _f(entry.get("_last_known_mcap"))
        f["forward_pe"] = _f(info.get("forward_pe"))
        f["excluded"] = exclusion_reason(sector, industry, f)
        rows.append(f)
    if not rows:
        return pd.DataFrame()
    feat = pd.DataFrame(rows).set_index("ticker")
    if pool_lanes:
        feat["lane"] = "core"
    return score_universe(feat)
