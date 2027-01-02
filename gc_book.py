#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gc_book.py — the rule, live: the list, the paper book and today's actions
=========================================================================

The backtested rule (branch compounder-v2, 31 Dec 2026), run every day on the live data:

  list      `G15.Q75.G67` — growth composite (level + durability, 50/50) top 15% of the scored core universe,
            drop the bottom quarter on the quality composite (profitability 25 / ROIC 5 / earnings quality 5) among
            those, keep the top two-thirds by growth. Locked at each month-end (the backtest's membership).
  entry     a listed name enters at the close of the 5th consecutive session in a buy state
            (Ignition / Pullback-buy / Breakout / Confirmed trend); it takes 1/N of the book, the others give pro rata.
  exit      a position leaves at the close of the 5th consecutive session in Caution / Exit, whether or not it is
            still on the list; proceeds spread over the remaining names.
  month-end reset to equal weight.
  exposure  the NDX storm-warning position (1 / 0.5 / 0) scales the whole book; the value curve applies the
            exposure known at the previous close, as the backtest did.
  leverage  (gc_leverage.py, rulebook section 11; live since 1 Jan 2027) never above 2x, and only when the storm strategy
            itself is in a recovery trade: the whole book at 2x inside a storm V-shape window (an exogenous crash and its
            rebound); names bought inside a bear-recovery window at 2x until the NASDAQ-100 regains its pre-bear peak,
            dropped on a close under its 150-day and re-armed above a rising one. No levered name carries more than 25%
            of the book (a three-name book gets no leverage). Needs a storm position at most 3 sessions old: on stale
            data no position runs above 1x. GC_LEVERAGE=0 runs the book without it.

  cyclicals the lane (gc_lane.py, the canon since 1 Jan 2027): cyclical names — chips, chip equipment, memory, storage —
            are also bought through the up-cycle gate (reported growth accelerating) without being on the list; every
            industry is capped at max(4, 25% of the book) names; a cyclical that brands (4x in 126 sessions at its 3-year
            high) is handed to the Parabola Circuit Breaker's stop on its own tape; after a PCB exit the name is re-bought
            only on a new high or a reclaim after an excused market fall; and while the complex breaker is on (the
            equal-weight cyclical index 10%+ under its 250-session high) no cyclical is bought and unbranded ones are sold
            on the first close under their 50-day. A market-wide fall excuses a cyclical only when it is exogenous: not
            while the storm strategy is in its structural-bear posture (cash or short). GC_LANE=0 runs the book without
            the lane (the canon of 31 Dec 2026).

The book is a deterministic replay from its start date: every run re-plays the days since the last close it saw,
so a missed day is caught up and a revised close changes the record (logged). The actions logged at the latest close
are what the email tells Raul to do at today's open. A change of the rule (GC_BOOK_VERSION) restarts the replay from
the start date under the new rule.

State: docs/gc_book.json. Storm position: data/ndxsw_position.json (fetched by the workflow from the ndx-stormwarning
repo when a token is configured), else the regime export in backtest/regimes/, else exposure 1 with a warning.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import gc_score as gs
import gc_selection as sel

try:
    import gc_lane as gl
except Exception as _lane_err:  # noqa: BLE001
    gl = None
    print(f"[gc_book] gc_lane not importable: {_lane_err}")

try:
    import gc_leverage as gv
except Exception as _lev_err:  # noqa: BLE001
    gv = None
    print(f"[gc_book] gc_leverage not importable: {_lev_err}")

# 1.1.0 (1 Jan 2027): the cyclicals lane — gate entries, industry cap, PCB, re-buys, complex breaker
# 1.2.0 (1 Jan 2027): the leverage rules live; the lane's market excuse for exogenous falls only (not in a storm bear)
# 1.3.0 (1 Jan 2027, 19:15 MTY): the excuse only in a real NASDAQ-100 crash (10%+ under its high); one session of grace at the PCB stop
GC_BOOK_VERSION = "1.3.0"
LANE_ON = os.environ.get("GC_LANE", "1") not in ("0", "false", "no")
LEVERAGE_ON = os.environ.get("GC_LEVERAGE", "1") not in ("0", "false", "no")
STORM_STALE_SESSIONS = 3           # leverage needs a storm position at most this many sessions old; older: nothing above 1x
RULE = os.environ.get("GC_RULE", "G15.Q75.G67")
FINTECH_ADDON = os.environ.get("GC_FINTECH_ADDON", "1") not in ("0", "false", "no")   # backtest 1 Jan 2027: +0.2–0.3 pp, −1 pt DD
# The universe the rule was backtested on: US listings (no exchange suffix, ADRs included) plus the ADR-mapped names —
# since 1 Jan 2027 the developed-market names with a NYSE / NASDAQ / AMEX listing and SK Hynix, Samsung and Kioxia
# (universe.py, GC_ADR_AUTO=dmmem; =0 keeps the 24 hand-written mappings). The live data layer also scores ~700 other
# local names (India, HK, emerging markets, OTC-only ADRs) from Yahoo fundamentals — untested or diluting in the backtest,
# so they stay out (GC_UNIVERSE=all lets them in).
UNIVERSE = os.environ.get("GC_UNIVERSE", "us")
try:
    from universe import ADR_MAP as _ADR_MAP
except Exception:  # noqa: BLE001
    _ADR_MAP = {}
try:
    from universe import SECONDARY_LINES as _SECONDARY_LINES
except Exception:  # noqa: BLE001
    _SECONDARY_LINES = {}


def in_universe(ticker: str) -> bool:
    if ticker in _SECONDARY_LINES:                 # one company, one position: GOOG is Alphabet's second line, GOOGL is bought
        return False
    if UNIVERSE == "all":
        return True
    return ("." not in ticker) or (ticker in _ADR_MAP)
ADDON_GROWTH_PCT, ADDON_QUALITY_PCT = 95.0, 25.0
CONFIRM = int(os.environ.get("GC_CONFIRM_DAYS", "5"))
START_DEFAULT = os.environ.get("GC_BOOK_START", "2026-10-30")      # a month-end close: the first list is locked there
SUBS6 = ["growth_level", "growth_durability", "profitability", "returns_on_capital", "earnings_quality", "balance_sheet"]
ROOT = Path(__file__).resolve().parent
BOOK_PATH = ROOT / "docs" / "gc_book.json"
STORM_LIVE = ROOT / "data" / "ndxsw_position.json"
STORM_EXPORT = ROOT / "backtest" / "regimes" / "ndx_stormwarning_regime.csv"
EXIT_STATES = ("Caution", "Exit")


# ──────────────────────────────────────────────────────────────────────────────
# NYSE calendar (weekdays minus the exchange holidays; good enough for month-ends and day counts)
# ──────────────────────────────────────────────────────────────────────────────
def _easter(y: int) -> dt.date:
    a = y % 19; b = y // 100; c = y % 100; d = b // 4; e = b % 4; f = (b + 8) // 25; g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30; i = c // 4; k = c % 4; l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31; day = ((h + l - 7 * m + 114) % 31) + 1
    return dt.date(y, month, day)


def _nth_weekday(y: int, m: int, weekday: int, n: int) -> dt.date:
    d = dt.date(y, m, 1)
    off = (weekday - d.weekday()) % 7
    return d + dt.timedelta(days=off + 7 * (n - 1))


def _last_weekday(y: int, m: int, weekday: int) -> dt.date:
    d = dt.date(y + (m == 12), (m % 12) + 1, 1) - dt.timedelta(days=1)
    return d - dt.timedelta(days=(d.weekday() - weekday) % 7)


def _observed(d: dt.date) -> dt.date:
    if d.weekday() == 5:
        return d - dt.timedelta(days=1)
    if d.weekday() == 6:
        return d + dt.timedelta(days=1)
    return d


def nyse_holidays(y0: int, y1: int) -> set:
    out = set()
    for y in range(y0, y1 + 1):
        out |= {_observed(dt.date(y, 1, 1)), _nth_weekday(y, 1, 0, 3), _nth_weekday(y, 2, 0, 3), _easter(y) - dt.timedelta(days=2),
                _last_weekday(y, 5, 0), _observed(dt.date(y, 7, 4)), _nth_weekday(y, 9, 0, 1), _nth_weekday(y, 11, 3, 4),
                _observed(dt.date(y, 12, 25))}
        if y >= 2022:
            out.add(_observed(dt.date(y, 6, 19)))
    return out


def trading_days(start: dt.date, end: dt.date) -> List[dt.date]:
    hol = nyse_holidays(start.year, end.year)
    d, out = start, []
    while d <= end:
        if d.weekday() < 5 and d not in hol:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def next_trading_day(d: dt.date) -> dt.date:
    hol = nyse_holidays(d.year, d.year + 1)
    n = d + dt.timedelta(days=1)
    while n.weekday() >= 5 or n in hol:
        n += dt.timedelta(days=1)
    return n


def is_month_end(d: dt.date) -> bool:
    return next_trading_day(d).month != d.month


# ──────────────────────────────────────────────────────────────────────────────
# the list
# ──────────────────────────────────────────────────────────────────────────────
def scored_table(ec: Dict[str, Any], meta: Dict[str, Dict[str, str]], asof: dt.date) -> pd.DataFrame:
    """Core-lane scored names at `asof` with the rule's membership and the two composites' universe percentiles."""
    table = gs.score_gc_state(ec, asof=asof, meta=meta)
    if table.empty:
        return table
    if "lane" not in table.columns:
        table["lane"] = "core"
    table = table[np.array([in_universe(t) for t in table.index], dtype=bool)]
    core = table[(table["status"] == "scored") & (table["lane"].fillna("core") == "core")].copy()
    if core.empty:
        return core
    S = core[SUBS6].values.astype(float)
    A = np.isfinite(S)
    S0 = np.where(A, S, 0.0)
    dc = np.zeros(len(core), dtype=int)
    core["growth_pct"] = sel._pct(sel.composite(S0, A, sel.GROWTH_W), dc)
    core["quality_pct"] = sel._pct(sel.composite(S0, A, sel.QUALITY_W), dc)
    core["on_list"] = sel.member_mask(S, dc, RULE)
    # quality percentile inside the growth cohort (the cut the rule applies): 25 = the bottom of the kept names
    stages = sel.parse(RULE)["stages"] if sel.is_gated(RULE) else []
    g_cut = 100.0 - stages[0][1] if stages else 85.0
    core["growth_cut"] = g_cut
    coh = core[core["growth_pct"] >= g_cut]
    if len(coh) and len(stages) > 1:
        q_in = pd.Series(sel.composite(S0, A, sel.QUALITY_W), index=core.index).loc[coh.index].rank(pct=True) * 100.0
        core["quality_in_cohort_pct"] = q_in.reindex(core.index)
    else:
        core["quality_in_cohort_pct"] = np.nan
    core["addon"] = False
    if FINTECH_ADDON:
        # fintech add-on: financials-lane names (banks, brokers, lenders, insurers) that rank in the pooled growth top 5% with
        # quality above the bottom quarter join the list — the disruptors (NU, HOOD, FUTU…), never the lane as a whole
        lane = table[(table["status"] == "scored") & (table["lane"].fillna("core") == "financials")]
        if len(lane):
            pooled = gs.score_gc_state(ec, asof=asof, meta=meta, pool_lanes=True)
            pooled = pooled[(pooled["status"] == "scored") & np.array([in_universe(t) for t in pooled.index], dtype=bool)]
            if len(pooled):
                Sp = pooled[SUBS6].values.astype(float)
                Ap = np.isfinite(Sp)
                Sp0 = np.where(Ap, Sp, 0.0)
                dcp = np.zeros(len(pooled), dtype=int)
                gp = pd.Series(sel._pct(sel.composite(Sp0, Ap, sel.GROWTH_W), dcp), index=pooled.index)
                qp = pd.Series(sel._pct(sel.composite(Sp0, Ap, sel.QUALITY_W), dcp), index=pooled.index)
                hits = [t for t in lane.index if t in gp.index and gp[t] >= ADDON_GROWTH_PCT and qp[t] >= ADDON_QUALITY_PCT]
                if hits:
                    add = lane.loc[hits].copy()
                    add["growth_pct"] = gp.loc[hits].values
                    add["quality_pct"] = qp.loc[hits].values
                    add["on_list"] = True
                    add["growth_cut"] = g_cut
                    add["quality_in_cohort_pct"] = np.nan
                    add["addon"] = True
                    core = pd.concat([core, add])
    return core.sort_values(["on_list", "growth_pct"], ascending=[False, False])


# ──────────────────────────────────────────────────────────────────────────────
# technical runs (state per day, consecutive days in a buy state / in Caution-Exit)
# ──────────────────────────────────────────────────────────────────────────────
def _runlen(b: pd.Series) -> pd.Series:
    cs = b.astype(int).cumsum()
    reset = cs.where(~b).ffill().fillna(0)
    return (cs - reset).where(b, 0).astype(int)


def runs_for(ohlcv: Dict[str, pd.DataFrame], names: List[str], spx: Optional[pd.Series]) -> Dict[str, pd.DataFrame]:
    """Per name: the daily state and the consecutive sessions in a buy state / in Caution-Exit. States are computed on the
    name's own bars and then read on US trading days with the last reading carried forward — the backtest's calendar, so a
    Seoul or Tokyo listing counts its five sessions on the same days as a US one (1 Jan 2027: on its own calendar a fifth
    session that fell on a US holiday was never seen, and Samsung's April 2026 entry was missed in the parity test)."""
    out = {}
    us_idx = None
    if spx is not None and len(spx.dropna()) > 200:
        us_idx = pd.to_datetime(spx.dropna().index)
        us_idx = us_idx.tz_localize(None) if getattr(us_idx, "tz", None) is not None else us_idx
        us_idx = pd.DatetimeIndex(sorted(set(us_idx)))
    for t in names:
        d = ohlcv.get(t)
        if d is None or d.empty or len(d) < 60:
            continue
        try:
            dd = d.copy()
            dd.index = pd.to_datetime(dd.index).tz_localize(None) if getattr(dd.index, "tz", None) is not None else pd.to_datetime(dd.index)
            dd = dd[~dd.index.duplicated()].sort_index()
            tf = gs.technical_frame(dd, spx)
            st, ext = gs.state_series(tf)
            if len(tf) < 200:
                st[:] = "Base (short history)"
            fr = pd.DataFrame({"state": st, "ext": ext.astype(float), "close": tf["close"], "dd252": tf["dd252"],
                               "sma50": tf["sma50"], "sma150": tf["sma150"], "sma200": tf["sma200"], "sma200_20ago": tf["sma200_20ago"],
                               "lo252": tf["lo252"], "hi252": tf["hi252"], "rs63": tf["rs63"], "hi60_prior": tf.get("hi60_prior"),
                               "ema20": tf.get("ema20"), "ema50": tf.get("ema50"), "ret20": tf.get("ret20"), "atr": tf.get("atr")})
            if us_idx is not None:
                fr = fr.reindex(us_idx).ffill()                      # US sessions; a local holiday reads the last local close
                fr = fr[fr["close"].notna()]
            if fr.empty:
                continue
            fr["ext"] = fr["ext"].fillna(0.0).astype(bool)
            fr["buy"] = fr["state"].isin(gs.BUY_STATES)
            fr["exit"] = fr["state"].isin(EXIT_STATES)
            fr["buy_run"] = _runlen(fr["buy"])
            fr["exit_run"] = _runlen(fr["exit"])
            out[t] = fr
        except Exception as ex_:  # noqa: BLE001
            print(f"[gc_book] tech {t}: {ex_}")
    return out


def waiting_for(row: pd.Series) -> List[str]:
    """What a name not in a buy state still needs for a Confirmed trend (the durable buy state), in words."""
    c = row["close"]
    needs = []
    if not (c > row["sma150"]):
        needs.append(f"close above the 150-day ({row['sma150']:,.0f})")
    if not (c > row["sma200"]):
        needs.append(f"close above the 200-day ({row['sma200']:,.0f})")
    if not (row["sma200"] > row["sma200_20ago"]):
        needs.append("200-day turning up")
    if not (row["sma50"] > row["sma150"]):
        needs.append("50-day back above the 150-day")
    if not (row["rs63"] > 0):
        needs.append("3-month relative strength positive")
    if not (c >= 1.30 * row["lo252"]):
        needs.append("30% above its 52-week low")
    if not (c >= 0.75 * row["hi252"]):
        needs.append(f"within 25% of its 52-week high ({0.75 * row['hi252']:,.0f})")
    return needs[:3]


# ──────────────────────────────────────────────────────────────────────────────
# storm exposure
# ──────────────────────────────────────────────────────────────────────────────
def load_storm_full() -> Dict[str, Any]:
    """The NDX storm-warning strategy per date, from the regime export and (newer days) the live position file:
    expo (its exposure, -1 … 3), regime (LONG / CASH / SHORT / LEV / OVL), ndx (NASDAQ-100 close), plus today's position
    dict (the ndx repo's `today`, if the live file is there) and a source note."""
    expo = pd.Series(dtype=float)
    regime = pd.Series(dtype=object)
    ndx = pd.Series(dtype=float)
    today: Optional[Dict[str, Any]] = None
    notes = []
    if STORM_EXPORT.exists():
        try:
            r = pd.read_csv(STORM_EXPORT, parse_dates=["date"]).set_index("date").sort_index()
            expo = pd.to_numeric(r["lev"], errors="coerce").dropna()
            if "state" in r.columns:
                regime = r["state"].dropna().astype(str)
            if "ndx" in r.columns:
                ndx = pd.to_numeric(r["ndx"], errors="coerce").dropna()
            notes.append(f"regime export to {expo.index[-1]:%d %b %Y}")
        except Exception as ex:  # noqa: BLE001
            notes.append(f"regime export unreadable ({ex})")
    if STORM_LIVE.exists():
        try:
            j = json.loads(STORM_LIVE.read_text(encoding="utf-8"))
            today = j.get("today")
            hist = j.get("history") or {}
            add = {pd.Timestamp(k): float(v.get("exposure")) for k, v in hist.items() if v.get("exposure") is not None}
            add_r = {pd.Timestamp(k): str(v.get("regime")) for k, v in hist.items() if v.get("regime")}
            if today and today.get("as_of") and today.get("exposure") is not None:
                add[pd.Timestamp(today["as_of"])] = float(today["exposure"])
                if today.get("regime"):
                    add_r[pd.Timestamp(today["as_of"])] = str(today["regime"])
                try:
                    if today.get("close") is not None and math.isfinite(float(today["close"])):
                        ndx = pd.concat([ndx[ndx.index != pd.Timestamp(today["as_of"])], pd.Series({pd.Timestamp(today["as_of"]): float(today["close"])})]).sort_index()
                except Exception:  # noqa: BLE001
                    pass
            if add:
                s_ = pd.Series(add).sort_index()
                expo = pd.concat([expo[~expo.index.isin(s_.index)], s_]).sort_index()
            if add_r:
                s_ = pd.Series(add_r).sort_index()
                regime = pd.concat([regime[~regime.index.isin(s_.index)], s_]).sort_index()
            notes.append(f"live position file as of {today.get('as_of') if today else '?'}")
        except Exception as ex:  # noqa: BLE001
            notes.append(f"live position file unreadable ({ex})")
    if expo.empty:
        notes.append("no storm data — exposure 1")
    return {"expo": expo, "regime": regime, "ndx": ndx, "today": today, "note": "; ".join(notes)}


def load_storm() -> Tuple[pd.Series, Optional[Dict[str, Any]], str]:
    """Daily exposure (index = date), today's position dict, source note."""
    st = load_storm_full()
    return st["expo"], st["today"], st["note"]


def storm_bear(storm: Dict[str, Any]) -> Optional[pd.Series]:
    """Per date, True when that close left the storm strategy in its structural-bear posture (CASH or SHORT). None when the
    regime is not on file."""
    reg = storm.get("regime")
    if reg is None or not len(reg):
        return None
    return reg.isin(list(gl.BEAR_REGIMES) if gl is not None else ["CASH", "SHORT"])


def storm_age(expo: pd.Series, d: dt.date) -> int:
    """Sessions between the newest storm position on file and the close of d (0 = the storm run has reported this close)."""
    if expo.empty:
        return 10 ** 6
    last = expo.index[-1].date()
    return 0 if last >= d else len(trading_days(last + dt.timedelta(days=1), d))


def make_lever(storm: Dict[str, Any], ohlcv: Dict[str, pd.DataFrame]) -> Tuple[Optional[Any], Optional[str]]:
    """The leverage windows for this run (gc_leverage.Lever), or (None, why not)."""
    if not LEVERAGE_ON:
        return None, "switched off (GC_LEVERAGE=0)"
    if gv is None:
        return None, "gc_leverage not importable"
    expo = storm.get("expo")
    if expo is None or expo.empty:
        return None, "no storm data"
    ndx = ndx_series(storm, ohlcv)                                              # the export's closes where it has them, the price layer's after
    if len(ndx) < gv.PEAK_MIN:
        return None, "no NASDAQ-100 history for the leverage windows"
    try:
        return gv.Lever(expo, ndx), None
    except Exception as ex:  # noqa: BLE001
        return None, str(ex)


def exposure_at(expo: pd.Series, d: dt.date) -> float:
    """The storm exposure known at the close of `d` (the file's value dated d or the last one before), clipped to 0–1."""
    if expo.empty:
        return 1.0
    s = expo[expo.index <= pd.Timestamp(d)]
    if s.empty:
        return 1.0
    return float(min(max(s.iloc[-1], 0.0), 1.0))


# ──────────────────────────────────────────────────────────────────────────────
# the book
# ──────────────────────────────────────────────────────────────────────────────
def load_book() -> Optional[Dict[str, Any]]:
    try:
        return json.loads(BOOK_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def save_book(book: Dict[str, Any]) -> None:
    BOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    BOOK_PATH.write_text(json.dumps(book, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


def new_book(start: dt.date, lane_on: bool = False, leverage_on: bool = False) -> Dict[str, Any]:
    return {"version": GC_BOOK_VERSION, "rule": RULE, "confirm_days": CONFIRM, "start": start.isoformat(), "as_of": start.isoformat(),
            "lane_on": bool(lane_on), "leverage_on": bool(leverage_on), "value": 1.0, "positions": {}, "list": {"locked_on": None, "names": []},
            "curve": [], "log": [], "today": {}, "lane": {}, "leverage": {}}


def _log(book: Dict[str, Any], d: dt.date, action: str, ticker: str = "", detail: str = "") -> None:
    book["log"].append({"date": d.isoformat(), "action": action, "ticker": ticker, "detail": detail})


def ndx_series(storm: Optional[Dict[str, Any]], ohlcv: Dict[str, pd.DataFrame], prefer_prices: bool = False) -> pd.Series:
    """NASDAQ-100 closes. Default: the storm export's closes where it has them, the price layer's (^NDX) after — what the leverage
    windows read. prefer_prices: the price layer's closes where it has them, the export's before — what the lane's crash test reads
    (the backtest measures the crash on the price layer's ^NDX)."""
    ndx = (storm or {}).get("ndx")
    ndx = ndx.copy() if ndx is not None else pd.Series(dtype=float)
    d_ = ohlcv.get("^NDX")
    c = pd.Series(dtype=float)
    if d_ is not None and not getattr(d_, "empty", True) and "Close" in d_.columns:
        c = d_["Close"].astype("float64").dropna()
        c.index = pd.to_datetime(c.index).tz_localize(None) if getattr(c.index, "tz", None) is not None else pd.to_datetime(c.index)
        c = c[~c.index.duplicated()].sort_index()
    if prefer_prices:
        return pd.concat([ndx[~ndx.index.isin(c.index)], c]).sort_index()
    return pd.concat([ndx, c[~c.index.isin(ndx.index)]]).sort_index()


def make_lane(ec: Dict[str, Any], ohlcv: Dict[str, pd.DataFrame], spx: Optional[pd.Series],
              storm: Optional[Dict[str, Any]] = None) -> Tuple[Optional[Any], Optional[str]]:
    """The cyclicals lane for this run, or (None, why not). The storm regime tells the lane which market falls are bears."""
    if not LANE_ON:
        return None, "switched off (GC_LANE=0)"
    if gl is None:
        return None, "gc_lane not importable"
    try:
        storm = storm if storm is not None else load_storm_full()
        bear = storm_bear(storm)
        return gl.Lane(ec, ohlcv, spx, in_universe, is_month_end, trading_days, bear=bear, ndx=ndx_series(storm, ohlcv, prefer_prices=True)), None
    except Exception as ex:  # noqa: BLE001
        return None, str(ex)


def _asof_close(fr: Optional[pd.DataFrame], ts: pd.Timestamp) -> Optional[float]:
    if fr is None or fr.empty:
        return None
    c = fr["close"]
    c = c[c.index <= ts]
    return float(c.iloc[-1]) if len(c) and np.isfinite(c.iloc[-1]) else None


def replay(book: Dict[str, Any], ec: Dict[str, Any], meta: Dict[str, Dict[str, str]], ohlcv: Dict[str, pd.DataFrame],
           spx: Optional[pd.Series], expo: pd.Series, last_close: dt.date, init_fill: bool = True, lane: Optional[Any] = None,
           lever: Optional[Any] = None) -> Dict[str, Any]:
    """Replay the rule from the book's as_of to `last_close`. Returns the book; book['today'] holds the actions at the last close.
    `lane` (gc_lane.Lane) adds the cyclicals lane; without it the book runs the list rule alone.
    `lever` (gc_leverage.Lever) adds the leverage rules; without it no position runs above the storm exposure (0 … 1)."""
    as_of = dt.date.fromisoformat(book["as_of"])
    if lane is not None:
        lane.bind(book)

    def lever_live(d_: dt.date) -> bool:
        """leverage needs a storm position that is not stale"""
        return lever is not None and storm_age(expo, d_) <= STORM_STALE_SESSIONS

    def book_expo(d_: dt.date) -> float:
        """exposure of the whole book known at the close of d_: the storm position 0 … 1, and 2 inside a storm V-shape window"""
        return float(lever.book_expo(d_)) if lever_live(d_) else exposure_at(expo, d_)

    def pos_scale(d_: dt.date, p_: Dict[str, Any]) -> float:
        """what multiplies one position's return on the session after d_: the book exposure, doubled (cap 2x) for a name bought
        inside an armed bear-recovery window. Initial-fill names were confirmed before the book started: never 'fresh'."""
        if not lever_live(d_):
            return exposure_at(expo, d_)
        return float(lever.scale(d_, "" if p_.get("init") else str(p_.get("entry") or ""), weight=float(p_.get("weight") or 0.0)))

    def lever_key(d_: dt.date) -> Tuple[str, Dict[str, Any]]:
        if lever is None:
            return "off", {}
        if not lever_live(d_):
            return "stale", {}
        ls_ = lever.state(d_)
        return ("bear" if ls_["bear"] else ("waiting" if ls_["bear_waiting"] else "none")), ls_
    lane_names: List[str] = list(lane.universe) if lane is not None else []
    if not book["list"]["names"]:
        # first run: lock the list at the start close; optionally fill with the names already confirmed (≥ 5 days)
        tbl = scored_table(ec, meta, as_of)
        names = list(tbl.index[tbl["on_list"]]) if len(tbl) else []
        book["list"] = {"locked_on": as_of.isoformat(), "names": names}
        _log(book, as_of, "LIST", "", f"first list locked: {len(names)} names")
        runs0 = runs_for(ohlcv, sorted(set(names) | set(lane_names)), spx)
        if init_fill:
            def _confirmed(t: str) -> Optional[float]:
                fr = runs0.get(t)
                if fr is None or fr.empty:
                    return None
                r = fr[fr.index <= pd.Timestamp(as_of)]
                return float(r["close"].iloc[-1]) if (len(r) and int(r["buy_run"].iloc[-1]) >= CONFIRM) else None
            fill: Dict[str, Tuple[float, str]] = {}
            for t in names:
                px = _confirmed(t)
                if px is None or (lane is not None and lane.blocked(t, as_of)):
                    continue
                fill[t] = (px, "list")
            if lane is not None and not lane.breaker_on(as_of):
                for t in lane_names:
                    if t in fill or lane.spent(t) or not lane.gate_open(t, as_of):
                        continue
                    px = _confirmed(t)
                    if px is not None:
                        fill[t] = (px, "lane")
            order = sorted(fill)
            if lane is not None and order:
                order, dropped = gl.cap_filter(order, [], lane.industry)
                for t, why in dropped:
                    _log(book, as_of, "SKIP", t, f"initial fill skipped — {why}")
            for t in order:
                px, via = fill[t]
                book["positions"][t] = {"entry": as_of.isoformat(), "entry_close": px, "weight": 1.0 / len(order), "via": via, "init": True}
                _log(book, as_of, "BUY", t, f"initial fill ({'the list' if via == 'list' else 'up-cycle gate'}): in a buy state for {CONFIRM}+ sessions at the start")
        if lane is not None:
            b0 = lane.record_breaker(as_of)
            if b0["on"]:
                _log(book, as_of, "BREAKER", "", f"complex breaker on at the start (since {b0['since']}; cyclical index {b0['dd']:+.0%} from its 250-session high)")
        k0, _ = lever_key(as_of)
        book["leverage"] = {"state": k0, "two_x": []}
        book["curve"].append({"date": as_of.isoformat(), "value": 1.0, "n": len(book["positions"]), "exposure": book_expo(as_of),
                              "gross": book_expo(as_of)})
    days = [d for d in trading_days(as_of + dt.timedelta(days=1), last_close)]
    if not days:
        return book
    universe = sorted(set(book["list"]["names"]) | set(book["positions"]) | set(lane_names))
    runs = runs_for(ohlcv, universe, spx)
    todays: List[Dict[str, str]] = []
    prev_expo = book_expo(as_of)
    prev_d = as_of
    book.setdefault("leverage", {})
    prev_key = str(book["leverage"].get("state") or lever_key(as_of)[0])
    prev_breaker = bool(lane.breaker_on(as_of)) if lane is not None else False
    for d in days:
        ts = pd.Timestamp(d)
        todays = []
        pos = book["positions"]
        # 1. the day's return on the held names with the exposure known at the previous close
        if pos:
            w = np.array([pos[t]["weight"] for t in pos])
            r = np.zeros(len(pos))
            for k, t in enumerate(pos):
                fr = runs.get(t)
                if fr is None:
                    continue
                c = fr["close"]
                c1 = c[c.index <= ts]
                c0 = c[c.index <= pd.Timestamp(prev_d)]
                if len(c1) and len(c0) and c1.index[-1] == ts and c0.iloc[-1] > 0:
                    r[k] = float(c1.iloc[-1] / c0.iloc[-1] - 1.0)
            sc = np.array([pos_scale(prev_d, pos[t]) for t in pos])        # per name: the exposure known at the previous close (2x where the leverage rules say so)
            book["value"] = float(book["value"] * (1.0 + float((w * r * sc).sum())))
            w = w * (1.0 + r)
            if w.sum() > 0:
                w = w / w.sum()
            for k, t in enumerate(pos):
                pos[t]["weight"] = float(w[k])
        # 2. exits at this close: the 5th session in Caution / Exit; for cyclicals also the complex breaker's leash and the PCB stop
        if lane is not None:
            b = lane.record_breaker(d)
            if b["on"] != prev_breaker:
                det = (f"complex breaker ON — the cyclical index is {b['dd']:+.0%} from its 250-session high: no new cyclical buys, "
                       f"unbranded cyclicals sell on the first close under their 50-day") if b["on"] else \
                      "complex breaker OFF — the cyclical index is back within 10% of its 250-session high: cyclical buys allowed again"
                _log(book, d, "BREAKER", "", det)
                todays.append({"action": "BREAKER", "ticker": "", "detail": det})
                prev_breaker = b["on"]
        held0 = list(pos)
        sells: Dict[str, str] = {}
        for t in held0:
            fr = runs.get(t)
            if fr is None or ts not in fr.index:
                continue
            row = fr.loc[ts]
            if int(row["exit_run"]) >= CONFIRM:
                sells[t] = f"{CONFIRM}th session in {row['state']}"
        lres = lane.step(d, held0) if lane is not None else None
        if lres is not None:
            for t, why in lres["leash"].items():
                sells.setdefault(t, why)
            for t, why in lres["pcb"].items():
                sells[t] = (sells[t] + " (the PCB stop broke the same day)") if t in sells else why
            for t in lres["branded"]:
                st_ = lane.st.get(t, {})
                det = (f"branded: 4x in 126 sessions at its 3-year high (close {st_.get('brand_close', float('nan')):,.2f}); "
                       f"now on the PCB stop, first stop {st_.get('first_stop', float('nan')):,.2f}")
                _log(book, d, "BRAND", t, det)
                todays.append({"action": "BRAND", "ticker": t, "detail": det})
            for t in lres["excused"]:
                st_ = lane.st.get(t, {})
                _b = lane.breaker(d)
                det = (f"close under the PCB stop ({st_.get('stop', float('nan')):,.2f}) in a real crash (the NASDAQ-100 "
                       f"{abs(_b.get('ndx_dd') or 0.0):.0%} under its 250-session high, at least 10% today or yesterday; no storm bear) — excused, position kept")
                _log(book, d, "EXCUSED", t, det)
                todays.append({"action": "EXCUSED", "ticker": t, "detail": det})
            for t in lres.get("grace", []):
                st_ = lane.st.get(t, {})
                _b = lane.breaker(d)
                det = (f"close under the PCB stop ({st_.get('stop', float('nan')):,.2f}) while the market is falling but not in a crash "
                       f"(NASDAQ-100 {abs(_b.get('ndx_dd') or 0.0):.1%} under its high; a crash is 10%) — one more session: the stop steps down to "
                       f"today's close, and the name is sold at the next close under it unless the crash is confirmed by then")
                _log(book, d, "GRACE", t, det)
                todays.append({"action": "GRACE", "ticker": t, "detail": det})
            for t in lres["lapsed"]:
                _log(book, d, "LAPSE", t, "126 sessions without a new closing high — the brand lapses, back to the ordinary exits")
        for t, why in sells.items():
            px = _asof_close(runs.get(t), ts)
            ret = px / pos[t]["entry_close"] - 1.0 if (px and pos[t].get("entry_close")) else float("nan")
            det = f"{why}; {ret:+.1%} since {pos[t]['entry']}"
            _log(book, d, "SELL", t, det)
            todays.append({"action": "SELL", "ticker": t, "detail": det})
            del pos[t]
            if lane is not None:
                lane.on_exit(t)
        if pos:
            tot = sum(p["weight"] for p in pos.values())
            if tot > 0:
                for p in pos.values():
                    p["weight"] /= tot
        # 3. entries at this close: listed names on the 5th session in a buy state; cyclicals through the up-cycle gate the same way;
        #    re-buys of names the PCB sold; then the industry cap
        cands: Dict[str, Tuple[float, str, str]] = {}
        for t in book["list"]["names"]:
            if t in pos:
                continue
            fr = runs.get(t)
            if fr is None or ts not in fr.index:
                continue
            row = fr.loc[ts]
            if int(row["buy_run"]) == CONFIRM and int(row["exit_run"]) == 0:
                why_not = lane.blocked(t, d) if lane is not None else None
                if why_not:
                    det = f"{CONFIRM}th session in a buy state, not bought — {why_not}"
                    _log(book, d, "SKIP", t, det)
                    todays.append({"action": "SKIP", "ticker": t, "detail": det})
                    continue
                cands[t] = (float(row["close"]), str(row["state"]), "list")
        if lane is not None:
            if not lane.breaker_on(d):
                for t in lane_names:
                    if t in pos or t in cands or lane.spent(t):
                        continue
                    fr = runs.get(t)
                    if fr is None or ts not in fr.index:
                        continue
                    row = fr.loc[ts]
                    if int(row["buy_run"]) == CONFIRM and int(row["exit_run"]) == 0 and lane.gate_open(t, d):
                        cands[t] = (float(row["close"]), str(row["state"]), "lane")
            for t, kind in (lres or {}).get("rebuy", {}).items():
                if t in pos or t in cands:
                    continue
                px = _asof_close(runs.get(t), ts) or lane.close_at(t, d)
                if px:
                    cands[t] = (float(px), "re-buy", f"re-buy ({kind})")
        new: List[Tuple[str, float, str, str]] = []
        if cands:
            order = sorted(cands)
            if lane is not None:
                order, dropped = gl.cap_filter(order, list(pos), lane.industry)
                for t, why in dropped:
                    det = f"buy signal ({cands[t][2]}), not bought — {why}"
                    _log(book, d, "SKIP", t, det)
                    todays.append({"action": "SKIP", "ticker": t, "detail": det})
            new = [(t, cands[t][0], cands[t][1], cands[t][2]) for t in order]
        if new:
            n_old, n_new = len(pos), len(new)
            for p in pos.values():
                p["weight"] *= n_old / (n_old + n_new)
            for t, px, st, via in new:
                pos[t] = {"entry": d.isoformat(), "entry_close": px, "weight": 1.0 / (n_old + n_new), "via": via}
                if via == "list":
                    det = f"{CONFIRM}th session in a buy state ({st}); 1/{n_old + n_new} of the book"
                elif via == "lane":
                    det = f"up-cycle gate open and {CONFIRM}th session in a buy state ({st}); 1/{n_old + n_new} of the book"
                elif "new high" in via:
                    det = f"re-buy: close above the high it was sold from by 2%+; 1/{n_old + n_new} of the book"
                else:
                    det = f"re-buy: three closes above the crash-day exit price; 1/{n_old + n_new} of the book"
                if lever_live(d) and pos_scale(d, pos[t]) > book_expo(d) + 1e-9:
                    det += f" — runs at {pos_scale(d, pos[t]) / max(book_expo(d), 1e-9):.2g}x: bought inside the bear-recovery window"
                _log(book, d, "BUY", t, det)
                todays.append({"action": "BUY", "ticker": t, "detail": det})
        # 4. month-end: equal weight + a new list
        if is_month_end(d):
            if pos:
                for p in pos.values():
                    p["weight"] = 1.0 / len(pos)
                _log(book, d, "REBALANCE", "", f"month-end: {len(pos)} names to equal weight")
                todays.append({"action": "REBALANCE", "ticker": "", "detail": f"month-end: reset {len(pos)} names to equal weight ({100 / len(pos):.1f}% each)"})
            tbl = scored_table(ec, meta, d)
            names = list(tbl.index[tbl["on_list"]]) if len(tbl) else []
            if names:
                old = set(book["list"]["names"])
                adds, drops = sorted(set(names) - old), sorted(old - set(names))
                book["list"] = {"locked_on": d.isoformat(), "names": names}
                det = f"{len(names)} names; in: {', '.join(adds) or 'none'}; out: {', '.join(drops) or 'none'}"
                _log(book, d, "LIST", "", det)
                todays.append({"action": "LIST", "ticker": "", "detail": "new month-end list — " + det})
                for t in adds:
                    if t not in runs:
                        runs.update(runs_for(ohlcv, [t], spx))
        # 5. the storm exposure, and the leverage windows (both apply from the next session)
        e_now = book_expo(d)
        if abs(e_now - prev_expo) > 1e-9:
            if e_now > 1.0:
                det = (f"book exposure {prev_expo:g} → {e_now:g} — the storm strategy is in a V-shape trade (an exogenous fall and its rebound): "
                       f"the whole book runs at {e_now:g}x until that trade ends (no name above {gv.NAME_CAP:.0%} of the book)")
            elif prev_expo > 1.0:
                det = f"book exposure {prev_expo:g} → {e_now:g} — the storm V-shape window is over" + (" (storm position stale)" if (lever is not None and not lever_live(d)) else "")
            else:
                det = f"storm exposure {prev_expo:g} → {e_now:g}"
            _log(book, d, "EXPOSURE", "", det)
            todays.append({"action": "EXPOSURE", "ticker": "", "detail": det})
        key, ls = lever_key(d)
        # names levered by the bear-recovery rule (bought inside the armed window), and every position's multiplier for tomorrow
        two_x = sorted(t for t, p_ in pos.items() if pos_scale(d, p_) > e_now + 1e-9) if key == "bear" else []
        mult_raw = {t: pos_scale(d, p_) for t, p_ in pos.items() if pos_scale(d, p_) > min(e_now, 1.0) + 1e-9} if lever_live(d) else {}
        mult = {t: round(v_, 3) for t, v_ in mult_raw.items()}
        if key != prev_key and "off" not in (key, prev_key):
            det = ""
            if key == "bear":
                det = (f"bear-recovery window {'re-armed' if prev_key == 'waiting' else 'open'} (since {ls.get('bear_start')}): names bought from that day on run at 2x "
                       f"until the NASDAQ-100 regains {float(ls.get('peak') or 0):,.0f} (its high before the bear) or closes under its 150-day"
                       + (f" — levered now: {', '.join(f'{t} x{mult.get(t, 1.0):.2g}' for t in two_x)}" if two_x else " — none held yet")
                       + f"; no levered name above {gv.NAME_CAP:.0%} of the book")
            elif key == "waiting":
                det = (f"bear-recovery leverage dropped: the NASDAQ-100 closed under its 150-day ({float(ls.get('ma150') or 0):,.0f}) — every position back to 1x; "
                       f"re-arms on a close above a rising 150-day while the storm strategy is at 1x or more")
            elif key == "none" and prev_key in ("bear", "waiting"):
                det = "bear-recovery window over: the NASDAQ-100 is back at its high from before the bear — every position at 1x"
            elif key == "stale" and (prev_key == "bear" or prev_expo > 1.0):
                det = f"storm position {storm_age(expo, d)} sessions old — leverage off until it updates: every position at 1x or less"
            if det:
                _log(book, d, "LEVERAGE", "", det)
                todays.append({"action": "LEVERAGE", "ticker": "", "detail": det})
        # inside an open window the 25% limit moves a name's multiplier as weights move (a new buy, a month-end reset): say so
        prev_mult = dict((book.get("leverage") or {}).get("mult") or {})
        base_m = min(e_now, 1.0)
        chg = [f"{t} x{float(prev_mult.get(t, base_m)):.2g} → x{float(mult.get(t, base_m)):.2g}" for t in sorted(set(mult) | set(prev_mult))
               if t in pos and t in held0 and abs(float(mult.get(t, base_m)) - float(prev_mult.get(t, base_m))) >= 0.2]     # held yesterday too: a new buy has its own line
        if chg and key == prev_key and abs(e_now - prev_expo) < 1e-9 and not any(a_["action"] == "LEVERAGE" for a_ in todays):
            det = "multipliers changed with the weights: " + ", ".join(chg[:14]) + ("…" if len(chg) > 14 else "")
            _log(book, d, "LEVERAGE", "", det)
            todays.append({"action": "LEVERAGE", "ticker": "", "detail": det})
        gross = float(sum(p_["weight"] * pos_scale(d, p_) for p_ in pos.values())) if pos else e_now
        max_lev = max([pos[t]["weight"] * m_ for t, m_ in mult_raw.items()] or [0.0])
        book["leverage"] = {"state": key, "two_x": two_x, "mult": mult, "v": bool(ls.get("v")) if ls else False,
                            "bear_start": str(ls.get("bear_start")) if ls and ls.get("bear_start") else None}
        book["curve"].append({"date": d.isoformat(), "value": round(book["value"], 8), "n": len(pos), "exposure": e_now, "gross": round(gross, 4),
                              "n2x": len(two_x), "max_lev_name": round(float(max_lev), 6)})
        prev_expo, prev_d, prev_key = e_now, d, key
        book["as_of"] = d.isoformat()
    book["today"] = {"date": book["as_of"], "actions": todays}
    return book


# ──────────────────────────────────────────────────────────────────────────────
# rendering
# ──────────────────────────────────────────────────────────────────────────────
def _pct(x, digits=1, sign=True) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    return f"{x * 100:{'+' if sign else ''}.{digits}f}%"


def _bench_return(ohlcv: Dict[str, pd.DataFrame], key: str, start: dt.date, end: dt.date) -> Optional[float]:
    d = ohlcv.get(key)
    if d is None or d.empty:
        return None
    c = d["Close"].copy()
    c.index = pd.to_datetime(c.index).tz_localize(None) if getattr(c.index, "tz", None) is not None else pd.to_datetime(c.index)
    a = c[c.index <= pd.Timestamp(start)]
    b = c[c.index <= pd.Timestamp(end)]
    if len(a) and len(b) and a.iloc[-1] > 0:
        return float(b.iloc[-1] / a.iloc[-1] - 1.0)
    return None


def build_sections(ec: Dict[str, Any], meta: Dict[str, Dict[str, str]], ohlcv: Dict[str, pd.DataFrame], spx: Optional[pd.Series],
                   last_close: dt.date, name_of: Callable[[str], str], earnings_dates: Optional[Dict[str, dt.date]] = None,
                   html_table: Optional[Callable] = None) -> Dict[str, Any]:
    """Runs the book to `last_close` and returns the email blocks: action_line, so_what (md), book_table, list_table,
    candidates, warnings (list of str), context (dict for the LLM summary)."""
    storm = load_storm_full()
    expo, storm_today, storm_note = storm["expo"], storm["today"], storm["note"]
    lane, lane_err = make_lane(ec, ohlcv, spx, storm)
    lever, lever_err = make_lever(storm, ohlcv)
    stalled = LANE_ON and lane is None            # the lane is part of the rule: without it the book is not advanced (the next run catches up)
    book = load_book()
    restarted = None
    if not stalled:
        if book is not None and (book.get("version") != GC_BOOK_VERSION or bool(book.get("lane_on")) != LANE_ON
                                 or bool(book.get("leverage_on")) != LEVERAGE_ON):
            restarted = (f"the rule changed (book {book.get('version')} → {GC_BOOK_VERSION}"
                         f"{', cyclicals lane on' if LANE_ON else ', cyclicals lane off'}{', leverage rules on' if LEVERAGE_ON else ', leverage rules off'}): "
                         f"the paper book is replayed from {START_DEFAULT} under the current rule")
            book = None
        if book is None:
            book = new_book(dt.date.fromisoformat(START_DEFAULT), lane_on=LANE_ON, leverage_on=LEVERAGE_ON)
            if restarted:
                _log(book, dt.date.fromisoformat(START_DEFAULT), "RULE", "", restarted)
        book = replay(book, ec, meta, ohlcv, spx, expo, last_close, lane=lane, lever=lever)
        save_book(book)
    elif book is None:
        book = new_book(dt.date.fromisoformat(START_DEFAULT), lane_on=LANE_ON, leverage_on=LEVERAGE_ON)
    pos = book["positions"]
    listed = book["list"]["names"]
    live = scored_table(ec, meta, last_close)                        # today's list (not locked until month-end)
    live_names = list(live.index[live["on_list"]]) if len(live) else []
    lane_names = list(lane.universe) if lane is not None else []
    runs = runs_for(ohlcv, sorted(set(listed) | set(pos) | set(live_names) | set(lane_names)), spx)
    ts = pd.Timestamp(last_close)
    _last_pt = (book.get("curve") or [{}])[-1]
    e_book = float(_last_pt["exposure"]) if _last_pt.get("exposure") is not None else exposure_at(expo, last_close)   # 0 … 1, 2 in a V-shape window
    gross = float(_last_pt.get("gross", e_book)) if pos else e_book                    # with the names that run at 2x in a bear-recovery window
    two_x = set((book.get("leverage") or {}).get("two_x") or [])
    mult = dict((book.get("leverage") or {}).get("mult") or {})                    # ticker -> multiplier from the next session (levered names only)
    warnings: List[str] = []
    rows_pos, rows_cand = [], []
    brk = lane.breaker(last_close) if lane is not None else None
    if stalled:
        warnings.append(f"**The book was not advanced today**: the cyclicals lane could not be computed ({lane_err}). Positions and the list below are as of "
                        f"{book.get('as_of')}; PCB stops, the complex breaker and today's entries and exits were not checked. The next run catches up.")
    if restarted:
        warnings.append(restarted[0].upper() + restarted[1:] + ".")
    if lane is not None:
        warnings.extend(lane.notes)

    def last(t):
        fr = runs.get(t)
        if fr is None or fr.empty:
            return None
        r = fr[fr.index <= ts]
        return r.iloc[-1] if len(r) else None

    # positions
    for t, p in sorted(pos.items(), key=lambda kv: -kv[1]["weight"]):
        r = last(t)
        px = float(r["close"]) if r is not None else float("nan")
        pnl = px / p["entry_close"] - 1.0 if (r is not None and p.get("entry_close")) else float("nan")
        st = str(r["state"]) if r is not None else "–"
        flags = []
        if r is not None:
            if int(r["exit_run"]) > 0:
                flags.append(f"day {int(r['exit_run'])} of {CONFIRM} in {st} — sells on day {CONFIRM}")
            if bool(r["ext"]):
                flags.append("extended above trend")
            if np.isfinite(r["dd252"]) and r["dd252"] <= -0.20:
                flags.append(f"{r['dd252']:+.0%} from its 52-week high")
        via = str(p.get("via") or "list")
        if t in mult:
            flags.append(f"**x{float(mult[t]):.2g}**" + (" — bought inside the bear-recovery window" if t in two_x else " — V-shape window")
                         + (f" (held under {gv.NAME_CAP:.0%} of the book)" if float(mult[t]) < gv.CAP - 1e-6 and e_book >= 1 else ""))
        if lane is not None and lane.is_cyclical(t):
            st_l = lane.st.get(t) or {}
            br = lane.brand_reading(t, last_close)
            c_l = br.get("close")
            if st_l.get("armed") and c_l:
                stop = float(st_l.get("stop") or 0.0)
                flags.append(f"branded {st_l.get('brand_date')}: PCB stop {stop:,.2f} ({stop / c_l - 1.0:+.0%} from the close), "
                             f"highest close {float(st_l.get('peak') or 0):,.2f}")
                warnings.append(f"**{t}** — on the PCB stop: {stop:,.2f}, {c_l / stop - 1.0:.0%} under the close ({c_l:,.2f}); a close below sells it"
                                + (" unless the NASDAQ-100 is in a real crash that day (as today) and the close holds above the floor" if (brk or {}).get("shock")
                                   else (" — it has used its one session of grace: a second close under the stop sells it unless the crash is confirmed"
                                         if int(st_l.get("grace") or 0) > 0 else "")))
            elif (brk or {}).get("on") and c_l and br.get("sma50"):
                gap = c_l / br["sma50"] - 1.0
                flags.append(f"complex breaker on: sells on a close under the 50-day ({br['sma50']:,.2f}, {gap:+.1%})")
                if gap <= 0.03:
                    warnings.append(f"**{t}** — {gap:+.1%} from its 50-day ({br['sma50']:,.2f}); with the complex breaker on, a close below sells it")
            elif br.get("m126") and br["m126"] >= 3.0:
                flags.append(f"x{br['m126']:.1f} in 6 months, {br.get('vs_high', 0.0):+.0%} from its 3-year high (brands at x4 within 5%)")
            if via == "lane":
                flags.append("bought through the up-cycle gate")
            elif via.startswith("re-buy"):
                flags.append(via)
        if t not in live_names and via == "list":
            flags.append("off today's list (stays until an exit; no re-entry)")
        ed = (earnings_dates or {}).get(t)
        if ed and 0 <= (ed - last_close).days <= 7:
            flags.append(f"earnings {ed:%d %b}")
        for f in flags:
            if "sells on day" in f or f.startswith("earnings"):
                warnings.append(f"**{t}** — {f}")
        rows_pos.append([t, name_of(t)[:26], p["entry"], f"{p['weight'] * 100:.1f}%", _pct(pnl), st + (f" (day {int(r['buy_run'])})" if (r is not None and int(r['buy_run']) > 0) else ""),
                         _pct(float(r["dd252"]), 0) if r is not None and np.isfinite(r["dd252"]) else "–", "; ".join(flags) or ""])
    # candidates: listed, not held
    for t in listed:
        if t in pos:
            continue
        r = last(t)
        if r is None:
            continue
        st = str(r["state"])
        why_not = lane.blocked(t, last_close) if lane is not None else None
        if why_not:
            status = f"{st}" + (f", day {int(r['buy_run'])}" if int(r["buy_run"]) > 0 else "") + f" — cyclical, not eligible: {why_not}"
        elif int(r["buy_run"]) > CONFIRM:
            status = f"{st}, day {int(r['buy_run'])} — past day {CONFIRM} of this run (fresh runs only): waits for a new run"
        elif int(r["buy_run"]) > 0:
            status = f"{st}, day {int(r['buy_run'])} of {CONFIRM}" + (" — **buys at today's close if it holds**" if int(r["buy_run"]) == CONFIRM - 1 else "")
        elif int(r["exit_run"]) > 0:
            status = f"{st} — not eligible"
        elif st.startswith("Base (short history)"):
            status = "Base — fewer than 200 sessions of price history: no state yet"
        else:
            needs = waiting_for(r)
            status = "Base — needs " + ("; ".join(needs) if needs else "a breakout or pullback signal")
        lv = live.loc[t] if t in live.index else None
        rows_cand.append([t, name_of(t)[:26], f"{lv['growth_pct']:.0f}" if lv is not None else "–", f"{lv['quality_pct']:.0f}" if lv is not None else "–",
                          status, _pct(float(r["dd252"]), 0) if np.isfinite(r["dd252"]) else "–"])
    # list warnings: names that would leave at month-end (in the locked list, not in today's), names near the growth cut
    leaving = [t for t in listed if t not in live_names]
    joining = [t for t in live_names if t not in listed]
    if len(live):
        cut = float(live["growth_cut"].iloc[0])
        near = live[(live["on_list"]) & (live["growth_pct"] < cut + 3)]
        if len(near):
            warnings.append("Near the growth cut (would drop off at a weaker quarter): " + ", ".join(f"{t} ({r['growth_pct']:.0f})" for t, r in near.iterrows()))
    if leaving:
        warnings.append("Would leave the list at month-end on today's ranks: " + ", ".join(leaving))
    # actions → the action line
    acts = book["today"].get("actions", [])
    buys = [a for a in acts if a["action"] == "BUY"]
    sells = [a for a in acts if a["action"] == "SELL"]
    reb = [a for a in acts if a["action"] == "REBALANCE"]
    expo_chg = [a for a in acts if a["action"] == "EXPOSURE"]
    brk_chg = [a for a in acts if a["action"] == "BREAKER"]
    brands = [a for a in acts if a["action"] == "BRAND"]
    skips = [a for a in acts if a["action"] == "SKIP"]
    excused = [a for a in acts if a["action"] in ("EXCUSED", "GRACE")]
    parts = []
    if sells:
        parts.append("**SELL** " + ", ".join(f"{a['ticker']} ({a['detail'].split(';')[0]})" for a in sells))
    if buys:
        n_after = len(pos)

        def _how(a):
            d_ = a["detail"]
            return " (up-cycle gate)" if d_.startswith("up-cycle gate") else (" (re-buy)" if d_.startswith("re-buy") else "")
        parts.append("**BUY** " + ", ".join(a["ticker"] + _how(a) for a in buys) + f" — {100 / max(n_after, 1):.1f}% of the book each (the others give pro rata)")
    if brk_chg:
        parts.append("**CYCLICALS** " + brk_chg[0]["detail"])
    for a in brands:
        warnings.insert(0, f"**{a['ticker']}** — {a['detail']}")
    for a in excused:
        warnings.insert(0, f"**{a['ticker']}** — {a['detail']}")
    for a in skips:
        warnings.append(f"**{a['ticker']}** — {a['detail']}")
    if reb:
        parts.append("**REBALANCE** " + reb[0]["detail"].split(": ", 1)[-1])
    if expo_chg:
        _how_e = (" — sell everything to cash" if e_book == 0 else (f" — every position at {e_book:.0%} of its weight" if e_book < 1 else
                  (f" — every position at the multiplier in the book table (2x; less where a name would pass {gv.NAME_CAP:.0%} of the book)" if e_book > 1
                   else " — every position at its full weight")))
        parts.append("**EXPOSURE** " + expo_chg[0]["detail"] + _how_e)
    lev_chg = [a for a in acts if a["action"] == "LEVERAGE"]
    if lev_chg:
        parts.append("**LEVERAGE** " + lev_chg[0]["detail"])
    action_line = " · ".join(parts) if parts else "**No action today** — hold."
    if stalled:
        action_line = f"**Book not advanced today** — the cyclicals lane could not be computed; nothing to act on from this email (book as of {book.get('as_of')})."
    # storm line (+ a flag when the storm run has not yet reported this close)
    if storm_today and storm_today.get("as_of"):
        try:
            storm_as_of = dt.date.fromisoformat(str(storm_today["as_of"])[:10])
            if storm_as_of < last_close and storm_age(expo, last_close) <= 1:
                warnings.insert(0, f"Storm position is from {storm_as_of:%d %b}, one close behind this report — exposure assumed unchanged until the storm run reports {last_close:%d %b}.")
        except Exception:
            pass
    if storm_today:
        storm_line = (f"NASDAQ storm-warning: **{storm_today.get('stance', storm_today.get('label', ''))}** since {storm_today.get('since', '?')} "
                      f"(score {float(storm_today.get('score', float('nan'))):.0f}, regime {storm_today.get('regime', '?')}, as of {storm_today.get('as_of', '?')}). "
                      f"{(storm_today.get('nearest') or {}).get('text', '')}")
    else:
        storm_line = f"NASDAQ storm-warning exposure {e_book:g} ({storm_note})."
    # leverage line: what the rules are doing today (the rules themselves: rulebook section 11)
    age = storm_age(expo, last_close)
    if not LEVERAGE_ON:
        lever_line = "Leverage: rules switched off (GC_LEVERAGE=0) — no position above 1x."
    elif lever is None:
        lever_line = f"Leverage: not available today ({lever_err}) — no position above 1x."
        warnings.append(f"Leverage rules could not be computed ({lever_err}) — the book ran without them today.")
    elif age > STORM_STALE_SESSIONS:
        lever_line = (f"Leverage: off — the storm position on file is {age} sessions old (the rules need it at most {STORM_STALE_SESSIONS} sessions old); "
                      f"no position above 1x until it updates.")
    else:
        ls = lever.state(last_close)
        if ls["v"]:
            lever_line = (f"Leverage: **storm V-shape window open since {ls['since']:%d %b %Y}** — the whole book runs at {ls['book_expo']:g}x "
                          f"until the storm strategy closes that trade; no name above {gv.NAME_CAP:.0%} of the book (gross exposure {gross:.0%}).")
        elif ls["bear"]:
            lever_line = (f"Leverage: **bear-recovery window armed** (opened {ls['bear_start']:%d %b %Y}) — names bought since then run at 2x, "
                          f"no levered name above {gv.NAME_CAP:.0%} of the book"
                          + (f": {', '.join(f'{t} x{float(mult.get(t, 1.0)):.2g}' for t in sorted(two_x))}" if two_x else " (none levered yet)") + "; the rest at 1x. "
                          f"Dropped on a NASDAQ-100 close under its 150-day ({(ls['ma150'] or 0):,.0f}); over once the index is back at {(ls['peak'] or 0):,.0f}, "
                          f"its high before the bear (now {(ls['close'] or 0):,.0f}).")
        elif ls["bear_waiting"]:
            lever_line = (f"Leverage: none — the bear-recovery window opened {ls['bear_start']:%d %b %Y} is dropped (NASDAQ-100 under its 150-day). "
                          f"It re-arms on a close above a rising 150-day ({(ls['ma150'] or 0):,.0f}; now {(ls['close'] or 0):,.0f}) while the storm strategy is at 1x or more.")
        else:
            lever_line = ("Leverage: none — the storm strategy is not in a recovery trade. (2x needs one: the whole book inside a storm V-shape trade; "
                          f"names bought inside a bear-recovery window; never more than {gv.NAME_CAP:.0%} of the book in one levered name.)")
    if storm_today and age > 1:
        warnings.insert(0, f"Storm position is {age} sessions old ({storm_today.get('as_of', '?')}) — exposure frozen at {exposure_at(expo, last_close):g} until the storm run reports"
                           + ("; leverage rules off" if (LEVERAGE_ON and age > STORM_STALE_SESSIONS) else "") + ".")
    # book line
    start = dt.date.fromisoformat(book["start"])
    v = float(book["value"])
    ndx_ret = _bench_return(ohlcv, "^NDX", start, last_close)
    spx_ret = _bench_return(ohlcv, "^GSPC", start, last_close)
    bench = []
    if ndx_ret is not None:
        bench.append(f"NDX {ndx_ret:+.1%}")
    if spx_ret is not None:
        bench.append(f"S&P {spx_ret:+.1%}")
    book_line = (f"The rule's book since {start:%d %b %Y}: **{v - 1:+.1%}**" + (f" (vs {', '.join(bench)})" if bench else "") +
                 f"; {len(pos)} positions at {e_book:.0%} exposure" + (f", {1 - e_book:.0%} cash" if e_book < 1 else (" (storm V-shape window: the whole book at 2x)" if e_book > 1 else "")) +
                 (f"; gross {gross:.0%} with {len(two_x)} levered name{'s' if len(two_x) != 1 else ''} (bear-recovery window)" if (two_x and gross > e_book + 1e-6) else "") +
                 f"; list locked {book['list']['locked_on']} with {len(listed)} names" + (f" ({len(joining)} would join, {len(leaving)} would leave on today's ranks)" if (joining or leaving) else "") + ".")
    if storm_note and "live position file" not in storm_note:
        warnings.append(f"Storm data: {storm_note} — configure NDXSW_TOKEN for the live position.")
    tbl = html_table or (lambda h, r, numeric=None: "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h)] + ["| " + " | ".join(map(str, x)) + " |" for x in r]))
    book_table = tbl(["Ticker", "Name", "Since", "Weight", "P&L", "State", "vs 52w hi", "Notes"], rows_pos, numeric={"Weight", "P&L", "vs 52w hi"}) if rows_pos else "_No positions._"
    cand_table = tbl(["Ticker", "Name", "Growth pct", "Quality pct", "Status", "vs 52w hi"], rows_cand, numeric={"Growth pct", "Quality pct", "vs 52w hi"}) if rows_cand else "_Every listed name is held._"
    # today's list table (live ranks)
    rows_list = []
    if len(live):
        for t, r in live[live["on_list"]].iterrows():
            rr = last(t)
            held = "held" if t in pos else ("locked" if t in listed else "joins at month-end")
            rows_list.append([t + (" ᶠ" if bool(r.get("addon")) else ""), name_of(t)[:26], str(r.get("sector_display") or r.get("sector") or "")[:16], f"{r['growth_pct']:.0f}", f"{r['quality_pct']:.0f}",
                              (str(rr["state"]) + (f" ({int(rr['buy_run'])}d)" if rr is not None and int(rr["buy_run"]) > 0 else "")) if rr is not None else "–", held,
                              _pct(float(rr["dd252"]), 0) if rr is not None and np.isfinite(rr["dd252"]) else "–"])
    list_table = tbl(["Ticker", "Name", "Sector", "Growth pct", "Quality pct", "State", "Book", "vs 52w hi"], rows_list, numeric={"Growth pct", "Quality pct", "vs 52w hi"}) if rows_list else "_No scored names._"
    # the cyclicals lane: the breaker's line and the lane table (gate, tape, how close to the brand, what each name is waiting for)
    lane_line, lane_table, open_names = "", "", []
    if lane is not None and brk is not None:
        asof_g = gl.gate_asof(last_close, is_month_end, trading_days)
        open_names = [t for t in lane_names if lane.gate_open(t, last_close)]
        try:
            since_txt = f"{dt.date.fromisoformat(brk['since']):%d %b %Y}"
        except Exception:
            since_txt = str(brk.get("since"))
        if brk["on"]:
            lane_line = (f"Cyclicals: complex breaker **ON** since {since_txt} — the cyclical index ({brk['n']} names) is {abs(brk['dd']):.0%} under its "
                         f"250-session high (on at 10%, off once back within 10%). No new cyclical buys; unbranded cyclicals sell on the first close "
                         f"under their 50-day; branded names stay on the PCB stop. ")
        else:
            first_day = lane.us_days[0].date().isoformat()
            lane_line = (f"Cyclicals: complex breaker off{'' if brk.get('since') == first_day else ' since ' + since_txt} — the cyclical index ({brk['n']} names) is "
                         f"{abs(brk['dd']):.0%} under its 250-session high (it switches on at 10%, unless the NASDAQ-100 is in a real crash that day). ")
        lane_line += (f"Up-cycle gate (statements to {asof_g:%d %b}): open on {len(open_names)} of {len(lane_names)} lane names"
                      + (": " + ", ".join(open_names[:14]) + ("…" if len(open_names) > 14 else "") if open_names else "") + ".")
        _nd = brk.get("ndx_dd")
        if brk.get("shock"):
            lane_line += (f" Today counts as a real crash — the NASDAQ-100 is {abs(_nd or 0.0):.0%} under its 250-session high (10% or more, today or yesterday) "
                          "and the storm strategy is not in a bear posture: a close under a PCB stop is excused while it holds above the floor, and the "
                          "complex breaker cannot switch on today.")
        elif brk.get("crash") and brk.get("bear"):
            lane_line += (" The NASDAQ-100 is 10%+ under its high and the storm strategy is in its bear posture (cash or short): a bear, not an exogenous "
                          "crash — nothing is excused; a close under a PCB stop sells.")
        elif brk.get("market_fall") and not brk.get("bear") and _nd is not None:
            lane_line += (f" The market is falling but not in a crash (NASDAQ-100 {abs(_nd):.1%} under its high; a crash is 10%): nothing is excused; "
                          "a branded name that closes under its stop gets one more session.")
        rows_lane = []
        for t in sorted(set(lane_names) | {x for x in pos if lane.is_cyclical(x)}):
            st_l = lane.st.get(t) or {}
            is_open = lane.gate_open(t, last_close)
            held_ = t in pos
            if not (held_ or st_l.get("spent") or is_open or t in listed):
                continue
            g = lane.gate(t, last_close)
            r = last(t)
            n_run = 0 if r is None else int(r["buy_run"])
            tape = "–" if r is None else (str(r["state"]) + (f" (day {n_run} of {CONFIRM})" if 0 < n_run <= CONFIRM else (f" (day {n_run})" if n_run > CONFIRM else "")))
            br = lane.brand_reading(t, last_close)
            c_l = br.get("close")
            brand_txt = f"x{br['m126']:.1f} · {br['vs_high']:+.0%}" if (br.get("m126") is not None and br.get("vs_high") is not None) else "–"
            if held_ and st_l.get("armed") and c_l:
                status, rank = f"**held — branded {st_l.get('brand_date')}**: PCB stop {float(st_l['stop']):,.2f} ({float(st_l['stop']) / c_l - 1.0:+.0%})", 0
            elif held_:
                status, rank = "**held**" + (f" — sells on a close under the 50-day ({br['sma50']:,.2f})" if (brk["on"] and br.get("sma50")) else ""), 1
            elif st_l.get("spent"):
                ex_ = st_l.get("pcb_exit") or {}
                bits = [f"sold by the PCB {ex_.get('date', '')}".strip(), f"re-buy on a close above {gl.REBUY['new_high'] * float(st_l.get('exit_peak') or 0.0):,.2f}"]
                if st_l.get("shock_exit_px") is not None:
                    bits.append(f"or three closes above {float(st_l['shock_exit_px']):,.2f}")
                status, rank = "; ".join(bits), 2
            elif brk["on"]:
                status, rank = "not eligible — complex breaker on", 4
            elif is_open and r is not None and int(r["buy_run"]) > CONFIRM:
                status, rank = f"gate open — past day {CONFIRM} of this run: waits for a new run", 3
            elif is_open and r is not None and int(r["buy_run"]) > 0:
                status, rank = f"gate open — buys on day {CONFIRM}" + (" (**today's close if it holds**)" if int(r["buy_run"]) == CONFIRM - 1 else ""), 3
            elif is_open:
                if r is not None and int(r["exit_run"]) > 0:
                    status = "gate open — in Caution / Exit, not eligible"
                else:
                    needs = waiting_for(r) if r is not None else []
                    status = "gate open — needs " + ("; ".join(needs) if needs else "a buy state")
                rank = 3
            else:
                status, rank = "on the list, gate closed — buys by the list rule", 5
            gate_txt = ("**open** — " if is_open else "closed — ") + (g["why"] if lane.feed_ok else "statements file missing or stale")
            rows_lane.append((rank, [t, name_of(t)[:24], gate_txt, tape, brand_txt, status]))
        rows_lane = [x for _, x in sorted(rows_lane, key=lambda z: (z[0], z[1][0]))]
        lane_table = (tbl(["Ticker", "Name", "Up-cycle gate", "Tape", "6-month multiple · vs 3-year high", "Status"], rows_lane)
                      if rows_lane else "_No lane name with an open gate, a position or a pending re-buy._")
    context = {"action_line": action_line, "book": book_line, "storm": storm_line, "leverage": lever_line, "cyclicals": lane_line, "warnings": warnings[:8],
               "positions": {t: {"since": p["entry"], "weight": round(p["weight"], 3), "via": p.get("via", "list")} for t, p in pos.items()}}
    scope = set(listed) | set(pos) | set(live_names) | (set(open_names) if (brk is not None and not brk["on"]) else set())
    return {"action_line": action_line, "storm_line": storm_line, "book_line": book_line, "warnings": warnings, "book_table": book_table,
            "list_table": list_table, "cand_table": cand_table, "book": book, "context": context, "listed": listed, "live_names": live_names,
            "lane_line": lane_line, "lane_table": lane_table, "lane_on": lane is not None, "breaker": brk, "gate_open": open_names,
            "lever_line": lever_line, "lever_on": lever is not None, "leverage": book.get("leverage") or {}, "exposure": e_book, "gross": gross,
            "holdings": list(pos), "universe": sorted(scope)}
