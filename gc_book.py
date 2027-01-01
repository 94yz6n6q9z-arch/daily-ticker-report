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

The book is a deterministic replay from its start date: every run re-plays the days since the last close it saw,
so a missed day is caught up and a revised close changes the record (logged). The actions logged at the latest close
are what the email tells Raul to do at today's open.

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

GC_BOOK_VERSION = "1.0.0"
RULE = os.environ.get("GC_RULE", "G15.Q75.G67")
FINTECH_ADDON = os.environ.get("GC_FINTECH_ADDON", "1") not in ("0", "false", "no")   # backtest 1 Jan 2027: +0.2–0.3 pp, −1 pt DD
# The universe the rule was backtested on: US listings (no exchange suffix, ADRs included) plus the ADR-mapped APAC names.
# The live data layer also scores ~700 local non-US names (India, HK, Korea, Japan…) from Yahoo fundamentals — untested, so
# they are out until the non-US backtest says otherwise (GC_UNIVERSE=all lets them in).
UNIVERSE = os.environ.get("GC_UNIVERSE", "us")
try:
    from universe import ADR_MAP as _ADR_MAP
except Exception:  # noqa: BLE001
    _ADR_MAP = {}


def in_universe(ticker: str) -> bool:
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
    out = {}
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
            buy = st.isin(gs.BUY_STATES)
            ex = st.isin(EXIT_STATES)
            fr = pd.DataFrame({"state": st, "ext": ext.astype(bool), "close": tf["close"], "buy": buy, "exit": ex,
                               "buy_run": _runlen(buy), "exit_run": _runlen(ex), "dd252": tf["dd252"],
                               "sma50": tf["sma50"], "sma150": tf["sma150"], "sma200": tf["sma200"], "sma200_20ago": tf["sma200_20ago"],
                               "lo252": tf["lo252"], "hi252": tf["hi252"], "rs63": tf["rs63"], "hi60_prior": tf.get("hi60_prior"),
                               "ema20": tf.get("ema20"), "ema50": tf.get("ema50"), "ret20": tf.get("ret20"), "atr": tf.get("atr")})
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
def load_storm() -> Tuple[pd.Series, Optional[Dict[str, Any]], str]:
    """Daily exposure (index = date), today's position dict (the ndx repo's `today`, if the live file is there), source note."""
    expo = pd.Series(dtype=float)
    today: Optional[Dict[str, Any]] = None
    notes = []
    if STORM_EXPORT.exists():
        try:
            r = pd.read_csv(STORM_EXPORT, parse_dates=["date"]).set_index("date").sort_index()
            expo = pd.to_numeric(r["lev"], errors="coerce").dropna()
            notes.append(f"regime export to {expo.index[-1]:%d %b %Y}")
        except Exception as ex:  # noqa: BLE001
            notes.append(f"regime export unreadable ({ex})")
    if STORM_LIVE.exists():
        try:
            j = json.loads(STORM_LIVE.read_text(encoding="utf-8"))
            today = j.get("today")
            hist = j.get("history") or {}
            add = {pd.Timestamp(k): float(v.get("exposure")) for k, v in hist.items() if v.get("exposure") is not None}
            if today and today.get("as_of") and today.get("exposure") is not None:
                add[pd.Timestamp(today["as_of"])] = float(today["exposure"])
            if add:
                s = pd.Series(add).sort_index()
                expo = pd.concat([expo[~expo.index.isin(s.index)], s]).sort_index()
            notes.append(f"live position file as of {today.get('as_of') if today else '?'}")
        except Exception as ex:  # noqa: BLE001
            notes.append(f"live position file unreadable ({ex})")
    if expo.empty:
        notes.append("no storm data — exposure 1")
    return expo, today, "; ".join(notes)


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


def new_book(start: dt.date) -> Dict[str, Any]:
    return {"version": GC_BOOK_VERSION, "rule": RULE, "confirm_days": CONFIRM, "start": start.isoformat(), "as_of": start.isoformat(),
            "value": 1.0, "positions": {}, "list": {"locked_on": None, "names": []}, "curve": [], "log": [], "today": {}}


def _log(book: Dict[str, Any], d: dt.date, action: str, ticker: str = "", detail: str = "") -> None:
    book["log"].append({"date": d.isoformat(), "action": action, "ticker": ticker, "detail": detail})


def replay(book: Dict[str, Any], ec: Dict[str, Any], meta: Dict[str, Dict[str, str]], ohlcv: Dict[str, pd.DataFrame],
           spx: Optional[pd.Series], expo: pd.Series, last_close: dt.date, init_fill: bool = True) -> Dict[str, Any]:
    """Replay the rule from the book's as_of to `last_close`. Returns the book; book['today'] holds the actions at the last close."""
    as_of = dt.date.fromisoformat(book["as_of"])
    if not book["list"]["names"]:
        # first run: lock the list at the start close; optionally fill with the listed names already confirmed (≥ 5 days)
        tbl = scored_table(ec, meta, as_of)
        names = list(tbl.index[tbl["on_list"]]) if len(tbl) else []
        book["list"] = {"locked_on": as_of.isoformat(), "names": names}
        _log(book, as_of, "LIST", "", f"first list locked: {len(names)} names")
        runs0 = runs_for(ohlcv, names, spx)
        if init_fill:
            fill = []
            for t in names:
                fr = runs0.get(t)
                if fr is None or fr.empty:
                    continue
                r = fr[fr.index <= pd.Timestamp(as_of)]
                if len(r) and int(r["buy_run"].iloc[-1]) >= CONFIRM:
                    fill.append((t, float(r["close"].iloc[-1])))
            if fill:
                for t, px in fill:
                    book["positions"][t] = {"entry": as_of.isoformat(), "entry_close": px, "weight": 1.0 / len(fill)}
                    _log(book, as_of, "BUY", t, f"initial fill: in a buy state for {CONFIRM}+ sessions at the start")
        book["curve"].append({"date": as_of.isoformat(), "value": 1.0, "n": len(book["positions"]), "exposure": exposure_at(expo, as_of)})
    days = [d for d in trading_days(as_of + dt.timedelta(days=1), last_close)]
    if not days:
        return book
    universe = sorted(set(book["list"]["names"]) | set(book["positions"]))
    runs = runs_for(ohlcv, universe, spx)
    todays: List[Dict[str, str]] = []
    prev_expo = exposure_at(expo, as_of)
    prev_d = as_of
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
            book["value"] = float(book["value"] * (1.0 + prev_expo * float((w * r).sum())))
            w = w * (1.0 + r)
            if w.sum() > 0:
                w = w / w.sum()
            for k, t in enumerate(pos):
                pos[t]["weight"] = float(w[k])
        # 2. exits at this close
        for t in list(pos):
            fr = runs.get(t)
            if fr is None or ts not in fr.index:
                continue
            row = fr.loc[ts]
            if int(row["exit_run"]) >= CONFIRM:
                px = float(row["close"])
                ret = px / pos[t]["entry_close"] - 1.0 if pos[t].get("entry_close") else float("nan")
                det = f"{CONFIRM}th session in {row['state']}; {ret:+.1%} since {pos[t]['entry']}"
                _log(book, d, "SELL", t, det)
                todays.append({"action": "SELL", "ticker": t, "detail": det})
                del pos[t]
        if pos:
            tot = sum(p["weight"] for p in pos.values())
            if tot > 0:
                for p in pos.values():
                    p["weight"] /= tot
        # 3. entries at this close: listed, not held, 5th session in a buy state, not in Caution/Exit
        new = []
        for t in book["list"]["names"]:
            if t in pos:
                continue
            fr = runs.get(t)
            if fr is None or ts not in fr.index:
                continue
            row = fr.loc[ts]
            if int(row["buy_run"]) == CONFIRM and int(row["exit_run"]) == 0:
                new.append((t, float(row["close"]), str(row["state"])))
        if new:
            n_old, n_new = len(pos), len(new)
            for p in pos.values():
                p["weight"] *= n_old / (n_old + n_new)
            for t, px, st in new:
                pos[t] = {"entry": d.isoformat(), "entry_close": px, "weight": 1.0 / (n_old + n_new)}
                det = f"{CONFIRM}th session in a buy state ({st}); 1/{n_old + n_new} of the book"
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
        # 5. exposure
        e_now = exposure_at(expo, d)
        if abs(e_now - prev_expo) > 1e-9:
            det = f"storm exposure {prev_expo:g} → {e_now:g}"
            _log(book, d, "EXPOSURE", "", det)
            todays.append({"action": "EXPOSURE", "ticker": "", "detail": det})
        book["curve"].append({"date": d.isoformat(), "value": round(book["value"], 6), "n": len(pos), "exposure": e_now})
        prev_expo, prev_d = e_now, d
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
    expo, storm_today, storm_note = load_storm()
    book = load_book() or new_book(dt.date.fromisoformat(START_DEFAULT))
    book = replay(book, ec, meta, ohlcv, spx, expo, last_close)
    save_book(book)
    pos = book["positions"]
    listed = book["list"]["names"]
    live = scored_table(ec, meta, last_close)                        # today's list (not locked until month-end)
    live_names = list(live.index[live["on_list"]]) if len(live) else []
    runs = runs_for(ohlcv, sorted(set(listed) | set(pos) | set(live_names)), spx)
    ts = pd.Timestamp(last_close)
    e_book = exposure_at(expo, last_close)
    warnings: List[str] = []
    rows_pos, rows_cand = [], []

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
        if t not in live_names:
            flags.append("off today's list (stays until an exit; no re-entry)")
        ed = (earnings_dates or {}).get(t)
        if ed and 0 <= (ed - last_close).days <= 7:
            flags.append(f"earnings {ed:%d %b}")
        for f in flags:
            if "sells on day" in f or "earnings" in f:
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
        if int(r["buy_run"]) > 0:
            status = f"{st}, day {int(r['buy_run'])} of {CONFIRM}" + (" — **buys at today's close if it holds**" if int(r["buy_run"]) == CONFIRM - 1 else "")
        elif int(r["exit_run"]) > 0:
            status = f"{st} — not eligible"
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
    parts = []
    if sells:
        parts.append("**SELL** " + ", ".join(f"{a['ticker']} ({a['detail'].split(';')[0]})" for a in sells))
    if buys:
        n_after = len(pos)
        parts.append("**BUY** " + ", ".join(a["ticker"] for a in buys) + f" — {100 / max(n_after, 1):.1f}% of the book each (the others give pro rata)")
    if reb:
        parts.append("**REBALANCE** " + reb[0]["detail"].split(": ", 1)[-1])
    if expo_chg:
        parts.append("**EXPOSURE** " + expo_chg[0]["detail"] + (" — halve every position" if e_book < 1 and e_book > 0 else (" — sell everything to cash" if e_book == 0 else " — back to full size")))
    action_line = " · ".join(parts) if parts else "**No action today** — hold."
    # storm line (+ a flag when the storm run has not yet reported this close)
    if storm_today and storm_today.get("as_of"):
        try:
            storm_as_of = dt.date.fromisoformat(str(storm_today["as_of"])[:10])
            if storm_as_of < last_close:
                warnings.insert(0, f"Storm position is from {storm_as_of:%d %b}, one close behind this report — exposure assumed unchanged until the storm run reports {last_close:%d %b}.")
        except Exception:
            pass
    if storm_today:
        storm_line = (f"NASDAQ storm-warning: **{storm_today.get('stance', storm_today.get('label', ''))}** since {storm_today.get('since', '?')} "
                      f"(score {float(storm_today.get('score', float('nan'))):.0f}, regime {storm_today.get('regime', '?')}, as of {storm_today.get('as_of', '?')}). "
                      f"{(storm_today.get('nearest') or {}).get('text', '')}")
    else:
        storm_line = f"NASDAQ storm-warning exposure {e_book:g} ({storm_note})."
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
                 f"; {len(pos)} positions at {e_book:.0%} exposure" + (f", {1 - e_book:.0%} cash" if e_book < 1 else "") +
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
    context = {"action_line": action_line, "book": book_line, "storm": storm_line, "warnings": warnings[:8],
               "positions": {t: {"since": p["entry"], "weight": round(p["weight"], 3)} for t, p in pos.items()}}
    return {"action_line": action_line, "storm_line": storm_line, "book_line": book_line, "warnings": warnings, "book_table": book_table,
            "list_table": list_table, "cand_table": cand_table, "book": book, "context": context, "listed": listed, "live_names": live_names,
            "holdings": list(pos), "universe": sorted(set(listed) | set(pos) | set(live_names))}
