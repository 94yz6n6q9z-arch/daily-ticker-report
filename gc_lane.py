#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gc_lane.py — the cyclicals lane, live (the canon since 1 Jan 2027)
==================================================================

Cyclical names (chips, chip equipment, memory, storage) behave in two phases — a ramp-up that reported growth shows
early, and a parabola that only price shows — and the whole complex tops together. The backtested lane
(`backtest/run_backtest.py`, CANON_LANE), run here day by day on the live data:

  ramp-up     the up-cycle gate: revenue growth positive and accelerating, or 25%+, read from six quarters (or the turn
              off a slowdown), with an operating margin proven at 15%+ at some point in ten years — or no ten-year record
              yet. Read at each month-end from FMP's quarterly statements (data/cyclical_quarters.json). A gated name is
              bought on the 5th session in a buy state whether or not it is on the list.
  cap         at most max(4, 25% of the book) names per industry — every industry, every entry.
  parabola    the memory project's Parabola Circuit Breaker. Brand: the close at 4x its level 126 sessions earlier,
              within 5% of the 3-year high. First stop 30% under the brand close; the stop moves toward the highest
              close at speed 0.015 (+0.001 per new closing high, cap 0.075; 0.10 once the high has doubled the brand
              close), never above the lower of the two previous closes. Exit on a close below it. An excused day (see
              "excuse") keeps the position unless the close is at or below the first stop, or 35% under the high. The
              brand lapses after 126 sessions without a new high. All of it on the stock's own tape (local currency).
  re-buys     after a stop-out on an excused day: three consecutive closes above the exit price within 45 sessions.
              After any PCB stop-out: the day the close clears the pre-exit high by 2%. Otherwise the name stays out
              until the run has ended (50% under its high, or 126 sessions without a new one).
  breaker     the complex breaker: an equal-weight index of every cyclical name. On when it closes 10%+ under its
              250-session high on a day that is not excused; off when it is back within 10%. While on: no new
              cyclical buys (lane or list), and cyclicals that never branded are sold on the first close under their
              50-day average. Branded names answer to the PCB alone.
  excuse      Raul, 1 Jan 2027 (19:15 MTY): only a real crash excuses. A day is excused when the NASDAQ-100 closed 10% or more
              under its 250-session closing high, today or yesterday, AND the NDX storm-warning strategy is not in its
              structural-bear posture (regime CASH or SHORT at the previous close). On an excused day the breaker does not
              switch on and a close under a PCB stop is forgiven down to the floor. In a bear nothing is excused.
  grace       a stock falls faster than the index: Micron closed under its stop on 26 Mar 2026 with the NASDAQ-100 9.7% under
              its high, a day before it was 11.4% under. So a first close under the stop on a day the market is falling (the
              PCB's own S&P 500 test: 4 daily sigmas under its 250-session high, or a -2 sigma day; no storm bear) but not yet
              a crash gets ONE more session: at the next close the name is sold unless the crash is confirmed by then (excused)
              or the close is back above the stop — which, by the PCB's own rule, has stepped down to the lower of the two
              previous closes, so in practice: sold on a second lower close. Never under the floor.

Everything here is computed on US trading days with each close carried forward (the backtest's calendar), so a Seoul
or Tokyo listing is read on the same days as the S&P 500 shock test.

State lives in the book (docs/gc_book.json → "lane"): per name the brand, the stop, its speed and the highest close, the
"spent" flag after a PCB exit with what a re-buy needs, and the breaker's last reading.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import gc_score as gs

LANE_VERSION = "1.2.0"            # 1.2.0 (1 Jan 2027, 19:15 MTY): only a real NASDAQ-100 crash (10%+) excuses; one session of grace at the stop
ROOT = Path(__file__).resolve().parent
FEED_PATH = ROOT / "data" / "cyclical_quarters.json"
FEED_MAX_AGE_DAYS = 10            # older than this the gate is not trusted: no new lane entries (exits and the breaker still run)
STALE_DAYS = gs.CYC_STALE_DAYS    # the latest quarter on file ends longer ago than this (200 days): a report is missing, the gate stays closed

# the memory project's Parabola Circuit Breaker (Raul's file, 1 Jan 2027) — same constants as PCB_CONFIG in the backtest
PCB = dict(brand_multiple=4.0, brand_window=126, high_window=756, high_min=252, near_high=0.95,
           first_stop=0.30, start_speed=0.015, step=0.001, max_speed=0.075, doubled_multiple=2.0, doubled_speed=0.10,
           floor_from_high=0.35, lapse_sessions=126, run_end_fall=0.50)
BREAKER = dict(threshold=0.10, high_window=250, high_min=60, leash_ma=50, leash_min=30)
SHOCK = dict(vol_window=60, dd_window=250, dd_min=20, dd_sigmas=-4.0, day_sigmas=-2.0)
BEAR_REGIMES = ("CASH", "SHORT")        # the storm strategy's structural-bear posture: no excuse while the previous close left it there
CRASH = dict(depth=0.10, high_window=250, high_min=20)      # a real crash: the NASDAQ-100 this far under its 250-session closing high, today or yesterday
GRACE_SESSIONS = 1                      # a close under the stop in a market fall that is not (yet) a crash waits this many sessions
REBUY = dict(shock_closes=3, shock_window=45, new_high=1.02)
CAP_MIN, CAP_SHARE = 4, 0.25
GATE_PROVEN = 0.15
GLITCH_UP, GLITCH_DOWN = 1.5, -0.7      # a daily move beyond these is a bad print: that day's return is left out of the complex index
INDEX_MIN_BARS = 300                    # bars a name needs before it counts in the complex index (the backtest's price floor)
FAR = -10 ** 6


# ──────────────────────────────────────────────────────────────────────────────
# the gate (fundamentals, point in time)
# ──────────────────────────────────────────────────────────────────────────────
def load_feed(path: Path = FEED_PATH) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """{ticker: quarters in gc_score's format} from the FMP feed file, and {fetched_at, age_days, missing, n}."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}, {"fetched_at": None, "age_days": None, "missing": True, "n": 0}
    out: Dict[str, List[Dict[str, Any]]] = {}
    for t, rec in (raw.get("names") or {}).items():
        try:
            q = gs.quarters_from_fmp(rec.get("income"), None, None, rec.get("earnings"))
        except Exception:  # noqa: BLE001
            q = []
        if q:
            out[t] = q
    fetched = raw.get("fetched_at")
    age = None
    try:
        age = (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(str(fetched))).days
    except Exception:  # noqa: BLE001
        pass
    return out, {"fetched_at": fetched, "age_days": age, "missing": False, "n": len(out)}


def gate_asof(d: dt.date, is_month_end: Callable[[dt.date], bool], trading_days: Callable[[dt.date, dt.date], List[dt.date]]) -> dt.date:
    """The month-end close whose statements the gate reads on day d: d itself on a month-end, else the last one before
    (the backtest computes the gate at each month-end and carries it through the following month)."""
    if is_month_end(d):
        return d
    first = d.replace(day=1)
    prev = trading_days(first - dt.timedelta(days=12), first - dt.timedelta(days=1))
    return prev[-1] if prev else d


def _pct(x: Optional[float]) -> str:
    return "n/a" if x is None or not math.isfinite(x) else f"{x * 100:+.0f}%"


def extend_with_cache(quarters: List[Dict[str, Any]], entry: Optional[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """FMP's file can end quarters before the company's latest report (SK Hynix via SKHYV: Q1 2026 on 1 Jan 2027, while the
    nightly Yahoo layer holds Q2 and Q3 with the same figures). Quarters in the live cache that end more than 45 days after
    FMP's last one are appended, so the gate reads the newest report. Returns (quarters, how many were added)."""
    if not entry:
        return quarters, 0
    try:
        yq = [q for q in gs.quarters_from_gc_state(entry) if q.get("revenue") not in (None, 0) and q.get("period_end")]
    except Exception:  # noqa: BLE001
        return quarters, 0
    if not yq:
        return quarters, 0
    last = max((q["period_end"] for q in quarters), default=None)
    add = [q for q in yq if last is None or (q["period_end"] - last).days > 45] if quarters else []
    if not add:
        return quarters, 0
    # the two sources must be the same series: the quarters both hold (same period within 20 days) agree on revenue
    # within 15% — otherwise (another currency, another revenue definition, no common quarter) nothing is appended
    ratios = []
    for y in yq:
        for f in quarters:
            if f.get("revenue") and abs((y["period_end"] - f["period_end"]).days) <= 20:
                ratios.append(float(y["revenue"]) / float(f["revenue"]))
    if not ratios or any(abs(r - 1.0) > 0.15 for r in ratios[-3:]):
        return quarters, 0
    return sorted(list(quarters) + add, key=lambda q: q["period_end"]), len(add)


def gate(quarters: List[Dict[str, Any]], asof: dt.date) -> Dict[str, Any]:
    """The up-cycle gate on the statements visible at `asof` (backtest: cyc_upcycle_by_proven['raw15']):
    (turn OR growth positive and accelerating / 25%+) AND (ten-year peak operating margin >= 15% OR no ten-year record).
    Live safeguard: closed when the latest quarter visible ends more than STALE_DAYS before `asof` (a report is missing)."""
    f = gs.cyclical_features(quarters or [], asof)
    om = f.get("cyc_om_max10y")
    proven = (om is None) or (om >= GATE_PROVEN)
    vis = gs._visible(quarters or [], asof)
    revq = [q for q in vis if q.get("revenue") not in (None, 0) and q["revenue"] > 0]
    yy = gs._yoy_series([q["revenue"] for q in revq]) if revq else []
    y1 = yy[-1] if len(yy) >= 1 else None
    y2 = yy[-2] if len(yy) >= 2 else None
    turn, up = bool(f.get("cyc_turn")), bool(f.get("cyc_up_raw"))
    is_open = bool((turn or up) and proven)
    last_pe = revq[-1]["period_end"].isoformat() if revq else None
    if len(revq) < 6:
        why = f"{len(revq)} quarters on file (the read needs 6)"
    elif y1 is None or y2 is None:
        why = "year-on-year growth not computable"
    else:
        g = f"growth {_pct(y1)} vs {_pct(y2)} the quarter before"
        if up and y1 > y2:
            why = g + " — accelerating"
        elif up:
            why = g + " — 25%+"
        elif turn:
            why = g + " — turning up off a slowdown, margin under its 5-year median"
        elif y1 <= 0:
            why = g + " — not growing"
        else:
            why = g + " — slowing, under 25%"
        if (turn or up) and not proven:
            why += f"; peak operating margin {om * 100:.0f}% in ten years (needs {GATE_PROVEN * 100:.0f}%)"
    stale = bool(f.get("cyc_stale"))
    if stale:
        is_open = False
        why = f"statements stale — the last quarter on file ends {last_pe}"
    return {"open": is_open, "turn": turn, "up": up, "y1": y1, "y2": y2, "om_max": om, "proven": proven, "stale": stale,
            "n_quarters": len(revq), "last_period": last_pe, "why": why}


# ──────────────────────────────────────────────────────────────────────────────
# the cap
# ──────────────────────────────────────────────────────────────────────────────
def cap_filter(cands: List[str], held: List[str], industry: Dict[str, Optional[str]]) -> Tuple[List[str], List[Tuple[str, str]]]:
    """Raul's cap: at most max(4, 25% of the book after today's entries) names per industry. Candidates are taken in the
    order given; a name without an industry label is its own group. Returns (accepted, [(dropped, why)])."""
    def grp(t: str) -> str:
        v = industry.get(t)
        v = str(v).strip() if isinstance(v, str) else ""
        return v if v and v.lower() not in ("none", "nan") else f"__{t}"
    gmax = max(CAP_MIN, int(math.floor(CAP_SHARE * (len(held) + len(cands)) + 1e-9)))
    n = Counter(grp(t) for t in held)
    keep: List[str] = []
    dropped: List[Tuple[str, str]] = []
    for t in cands:
        g = grp(t)
        if n[g] >= gmax:
            dropped.append((t, f"industry cap: {n[g]} {g} names held, cap {gmax}"))
        else:
            keep.append(t)
            n[g] += 1
    return keep, dropped


# ──────────────────────────────────────────────────────────────────────────────
# the lane on the tape
# ──────────────────────────────────────────────────────────────────────────────
def _naive(idx) -> pd.DatetimeIndex:
    i = pd.to_datetime(idx)
    return i.tz_localize(None) if getattr(i, "tz", None) is not None else i


def spx_shock(lvl: pd.Series) -> pd.Series:
    """The memory project's market-shock test on S&P 500 closes: the drawdown from the 250-session high at -4 of its
    60-session sigmas or worse, or one day at -2 sigmas or worse — the worse of today and yesterday."""
    ret = lvl / lvl.shift(1) - 1.0
    vol = ret.rolling(SHOCK["vol_window"]).std()
    dd = lvl / lvl.rolling(SHOCK["dd_window"], min_periods=SHOCK["dd_min"]).max() - 1.0

    def worst(s: pd.Series) -> pd.Series:
        return pd.concat([s, s.shift(1)], axis=1).min(axis=1)
    return ((worst(dd / vol) <= SHOCK["dd_sigmas"]) | (worst(ret / vol) <= SHOCK["day_sigmas"])).fillna(False)


def latch(below: np.ndarray, shock: np.ndarray) -> np.ndarray:
    """The breaker as a latch: on at the first `below` day that is not an excused day, off at the first day not below."""
    out = np.zeros(len(below), dtype=bool)
    on = False
    for i in range(len(below)):
        if not on and below[i] and not shock[i]:
            on = True
        elif on and not below[i]:
            on = False
        out[i] = on
    return out


class Lane:
    """Price context for one run (frames on US trading days, the shock days, the complex index and its breaker) plus the
    per-name state kept in the book. gc_book drives it one close at a time."""

    def __init__(self, ec: Dict[str, Any], ohlcv: Dict[str, pd.DataFrame], spx: Optional[pd.Series], in_universe: Callable[[str], bool],
                 is_month_end: Callable[[dt.date], bool], trading_days: Callable[[dt.date, dt.date], List[dt.date]],
                 feed_path: Path = FEED_PATH, bear: Optional[pd.Series] = None, ndx: Optional[pd.Series] = None):
        """bear: per date, True when that close left the NDX storm-warning strategy in its structural-bear posture (regime
        CASH or SHORT). None or empty = never a bear.
        ndx: NASDAQ-100 closes. None or too short = no day counts as a real crash, so nothing is excused (said in the notes)."""
        self.is_month_end, self.trading_days = is_month_end, trading_days
        self.industry: Dict[str, Optional[str]] = {t: (e.get("info") or {}).get("industry") for t, e in ec.items() if isinstance(e, dict)}
        self.cyc_all: List[str] = sorted(t for t in self.industry if gs.is_cyclical(self.industry.get(t), t))
        self.cyc_set = set(self.cyc_all)
        self.universe: List[str] = [t for t in self.cyc_all if in_universe(t)]          # the names the lane may buy
        self.notes: List[str] = []
        # US calendar = the S&P 500's sessions
        if spx is None or len(spx.dropna()) < 300:
            raise ValueError("no S&P 500 history for the lane's calendar and shock test")
        s = spx.dropna().astype("float64").copy()
        s.index = _naive(s.index)
        s = s[~s.index.duplicated()].sort_index()
        self.us_days: pd.DatetimeIndex = s.index
        self.pos_of: Dict[pd.Timestamp, int] = {d: i for i, d in enumerate(self.us_days)}
        self.market_fall: pd.Series = spx_shock(s)                   # the PCB's S&P test, every market-wide fall
        if bear is not None and len(bear):
            b = bear.copy()
            b.index = _naive(b.index)
            b = b[~b.index.duplicated()].sort_index().astype(bool)
            b = b.reindex(self.us_days, method="ffill").fillna(False).astype(bool)
            self.bear_prev: pd.Series = b.shift(1).fillna(False).astype(bool)         # the regime known at the previous close
            self.bear_known = True
        else:
            self.bear_prev = pd.Series(False, index=self.us_days)
            self.bear_known = False
            self.notes.append("Cyclicals lane: no storm regime on file — no fall is treated as a bear.")
        # a real crash: the NASDAQ-100 10%+ under its 250-session closing high, today or yesterday (Raul, 1 Jan 2027 19:15 MTY)
        self.ndx_dd: pd.Series = pd.Series(np.nan, index=self.us_days)
        self.crash: pd.Series = pd.Series(False, index=self.us_days)
        self.crash_known = False
        if ndx is not None and len(ndx.dropna()) >= 300:
            n_ = ndx.dropna().astype("float64").copy()
            n_.index = _naive(n_.index)
            n_ = n_[~n_.index.duplicated()].sort_index().reindex(self.us_days, method="ffill")
            self.ndx_dd = n_ / n_.rolling(CRASH["high_window"], min_periods=CRASH["high_min"]).max() - 1.0
            worst_ = pd.concat([self.ndx_dd, self.ndx_dd.shift(1)], axis=1).min(axis=1)
            self.crash = (worst_ <= -CRASH["depth"]).fillna(False)
            self.crash_known = True
        else:
            self.notes.append("Cyclicals lane: no NASDAQ-100 history on file — no day counts as a real crash, so nothing is excused.")
        self.fall: pd.Series = self.market_fall & ~self.bear_prev     # a market-wide fall outside a storm bear: grace at the stop, no more
        self.shock: pd.Series = self.crash & ~self.bear_prev          # the excused days: real crashes only, never in a storm bear
        # frames for every cyclical name with prices
        self.frames: Dict[str, pd.DataFrame] = {}
        self.glitch: List[str] = []                                   # names with a bad print somewhere in the window (for the record)
        self.index_names: List[str] = []
        for t in self.cyc_all:
            d_ = ohlcv.get(t)
            fr = self._frame(d_)
            if fr is None:
                continue
            self.frames[t] = fr
            if len(d_) >= INDEX_MIN_BARS:
                self.index_names.append(t)
            r = fr["ret"]
            if bool(((r > GLITCH_UP) | (r < GLITCH_DOWN)).any()):
                self.glitch.append(t)
        # the complex index: equal weight of every cyclical name with a price that day, on its own tape; a bad print is masked for
        # that day only (backtest: the same definition since 1 Jan 2027, so the breaker tested is the breaker run)
        R = pd.DataFrame({t: self.frames[t]["ret"] for t in self.index_names})
        if R.shape[1] < 10:
            raise ValueError(f"only {R.shape[1]} cyclical names with prices — no complex index")
        R = R.where(np.isfinite(R) & (R <= GLITCH_UP) & (R >= GLITCH_DOWN))
        r = R.mean(axis=1, skipna=True).fillna(0.0)
        idx = (1.0 + r).cumprod()
        dd = (idx / idx.rolling(BREAKER["high_window"], min_periods=BREAKER["high_min"]).max() - 1.0).fillna(0.0)
        on = latch((dd <= -BREAKER["threshold"]).values, self.shock.reindex(self.us_days).fillna(False).values)
        self.cx = pd.DataFrame({"index": idx, "dd": dd, "on": on, "n": R.notna().sum(axis=1)}, index=self.us_days)
        # the gate's statements: FMP's quarterly file, with any newer quarter the nightly Yahoo layer already holds
        self.feed, self.feed_meta = load_feed(feed_path)
        self.extended: Dict[str, int] = {}
        for t in list(self.feed):
            self.feed[t], n_add = extend_with_cache(self.feed[t], ec.get(t))
            if n_add:
                self.extended[t] = n_add
        age = self.feed_meta.get("age_days")
        self.feed_ok = bool(self.feed) and not self.feed_meta.get("missing") and (age is None or age <= FEED_MAX_AGE_DAYS)
        if not self.feed:
            self.notes.append("Cyclicals lane: no statements file (data/cyclical_quarters.json) — the up-cycle gate is closed for every name until the feed runs.")
        elif not self.feed_ok:
            self.notes.append(f"Cyclicals lane: the statements file is {age} days old — no new lane entries until the feed runs again.")
        self._gate_cache: Dict[Tuple[str, dt.date], Dict[str, Any]] = {}
        self.st: Dict[str, Dict[str, Any]] = {}

    # -- construction helpers
    def _frame(self, d: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
        if d is None or getattr(d, "empty", True) or "Close" not in d.columns:
            return None
        c = d["Close"].astype("float64").copy()
        c.index = _naive(c.index)
        c = c[~c.index.duplicated()].sort_index().dropna()
        if len(c) < 60:
            return None
        cu = c.reindex(self.us_days, method="ffill")                    # each US session reads the last close at or before it
        fr = pd.DataFrame({"close": cu})
        fr["ret"] = cu / cu.shift(1) - 1.0
        fr["sma50"] = cu.rolling(BREAKER["leash_ma"], min_periods=BREAKER["leash_min"]).mean()
        fr["m126"] = cu / cu.shift(PCB["brand_window"])
        fr["hi756"] = cu.rolling(PCB["high_window"], min_periods=PCB["high_min"]).max()
        fr["c1"], fr["c2"] = cu.shift(1), cu.shift(2)
        return fr

    def bind(self, book: Dict[str, Any]) -> None:
        """Attach the per-name state kept in the book."""
        ln = book.setdefault("lane", {})
        ln.setdefault("version", LANE_VERSION)
        self.st = ln.setdefault("states", {})
        self._book_lane = ln

    # -- readings
    def _i(self, d: dt.date) -> Optional[int]:
        return self.pos_of.get(pd.Timestamp(d))

    def _pos(self, iso: Optional[str]) -> int:
        """Session number of a stored date; far in the past when it is outside the price window."""
        if not iso:
            return FAR
        return self.pos_of.get(pd.Timestamp(iso), FAR)

    def breaker(self, d: dt.date) -> Dict[str, Any]:
        """The complex breaker at the close of d: on/off, the index's distance from its 250-session high, since when."""
        i = self._i(d)
        if i is None:
            i = int(np.searchsorted(self.us_days.values, np.datetime64(pd.Timestamp(d)), side="right")) - 1
        if i < 0:
            return {"on": False, "dd": 0.0, "since": None, "n": 0, "shock": False, "market_fall": False, "bear": False, "crash": False, "ndx_dd": None}
        on = bool(self.cx["on"].iat[i])
        j = i
        while j > 0 and bool(self.cx["on"].iat[j - 1]) == on:
            j -= 1
        return {"on": on, "dd": float(self.cx["dd"].iat[i]), "since": self.us_days[j].date().isoformat(), "n": int(self.cx["n"].iat[i]),
                "shock": bool(self.shock.iat[i]), "market_fall": bool(self.market_fall.iat[i]), "bear": bool(self.bear_prev.iat[i]),
                "crash": bool(self.crash.iat[i]), "ndx_dd": (float(self.ndx_dd.iat[i]) if np.isfinite(self.ndx_dd.iat[i]) else None)}

    def breaker_on(self, d: dt.date) -> bool:
        return bool(self.breaker(d)["on"])

    def is_cyclical(self, t: str) -> bool:
        return t in self.cyc_set

    def spent(self, t: str) -> bool:
        return bool((self.st.get(t) or {}).get("spent"))

    def armed(self, t: str) -> bool:
        return bool((self.st.get(t) or {}).get("armed"))

    def gate(self, t: str, d: dt.date) -> Dict[str, Any]:
        asof = gate_asof(d, self.is_month_end, self.trading_days)
        k = (t, asof)
        if k not in self._gate_cache:
            g = gate(self.feed.get(t) or [], asof)
            g["asof"] = asof.isoformat()
            if t not in self.feed:
                g["why"] = "no statements on file"
            self._gate_cache[k] = g
        return self._gate_cache[k]

    def gate_open(self, t: str, d: dt.date) -> bool:
        return bool(self.feed_ok and t in self.universe and self.gate(t, d)["open"])

    def blocked(self, t: str, d: dt.date) -> Optional[str]:
        """Why a cyclical name may not be bought today by the ordinary rules (None = it may)."""
        if t not in self.cyc_set:
            return None
        if self.spent(t):
            return "sold by the PCB — out until the run ends or a re-buy signal"
        if self.breaker_on(d):
            return "complex breaker on"
        return None

    def close_at(self, t: str, d: dt.date) -> Optional[float]:
        fr, i = self.frames.get(t), self._i(d)
        if fr is None or i is None:
            return None
        c = fr["close"].iat[i]
        return float(c) if np.isfinite(c) else None

    def brand_reading(self, t: str, d: dt.date) -> Dict[str, Any]:
        """How close a name is to the brand: 6-month multiple, distance from the 3-year high, 50-day."""
        fr, i = self.frames.get(t), self._i(d)
        if fr is None or i is None:
            return {}
        c, m, hi, ma = fr["close"].iat[i], fr["m126"].iat[i], fr["hi756"].iat[i], fr["sma50"].iat[i]
        return {"close": float(c) if np.isfinite(c) else None, "m126": float(m) if np.isfinite(m) else None,
                "vs_high": float(c / hi - 1.0) if (np.isfinite(hi) and hi > 0 and np.isfinite(c)) else None,
                "sma50": float(ma) if np.isfinite(ma) else None}

    # -- the day
    def step(self, d: dt.date, held: List[str]) -> Dict[str, Any]:
        """The lane at the close of d for the positions held at the start of the day, in the backtest's order:
        1. the leash (breaker on, name not branded before today, close under its 50-day);
        2. names sold by the PCB earlier: has the run ended, or does a re-buy signal fire today;
        3. branding, the stop's move, and whether today's close broke it.
        Returns {'leash': {t: why}, 'pcb': {t: why}, 'rebuy': {t: kind}, 'branded': [...], 'excused': [...], 'lapsed': [...]}."""
        res: Dict[str, Any] = {"leash": {}, "pcb": {}, "rebuy": {}, "branded": [], "excused": [], "lapsed": [], "ended": [], "grace": []}
        i = self._i(d)
        if i is None:
            return res
        on = bool(self.cx["on"].iat[i])
        shock = bool(self.shock.iat[i])                 # a real crash, no storm bear
        fall = bool(self.fall.iat[i])                   # the market is falling (the PCB's S&P test), no storm bear
        iso = d.isoformat()
        # 1. leash
        if on:
            for t in held:
                fr = self.frames.get(t)
                if fr is None or t not in self.cyc_set or self.armed(t):
                    continue
                c, ma = fr["close"].iat[i], fr["sma50"].iat[i]
                if np.isfinite(c) and np.isfinite(ma) and c < ma:
                    res["leash"][t] = f"complex breaker on and the close ({c:,.2f}) is under the 50-day ({ma:,.2f})"
        # 2. names out after a PCB exit
        for t, st in list(self.st.items()):
            if not st.get("spent"):
                continue
            fr = self.frames.get(t)
            if fr is None:
                continue
            c = fr["close"].iat[i]
            if not np.isfinite(c):
                continue
            if c > float(st.get("run_high") or 0.0):
                st["run_high"], st["run_high_date"] = float(c), iso
            if c <= (1.0 - PCB["run_end_fall"]) * float(st["run_high"]) or (i - self._pos(st.get("run_high_date"))) >= PCB["lapse_sessions"]:
                st["spent"] = False
                st["run_ended"] = iso
                res["ended"].append(t)
            if st.get("spent") and st.get("shock_exit_px") is not None and (i - self._pos(st.get("shock_exit_date"))) <= REBUY["shock_window"]:
                st["shock_above"] = int(st.get("shock_above") or 0) + 1 if c > float(st["shock_exit_px"]) else 0
                if st["shock_above"] >= REBUY["shock_closes"]:
                    st["spent"] = False
                    st["shock_exit_px"] = None
                    res["rebuy"][t] = "shock reclaim"
            else:
                st["shock_above"] = 0
            if st.get("spent") and c > REBUY["new_high"] * float(st.get("exit_peak") or 0.0):
                st["spent"] = False
                st["high_day"] = iso
                res["rebuy"][t] = "new high"
        # 3. held cyclicals: brand, stop, break
        for t in held:
            fr = self.frames.get(t)
            if fr is None or t not in self.cyc_set:
                continue
            c = fr["close"].iat[i]
            if not np.isfinite(c):
                continue
            st = self.st.setdefault(t, {})
            if not st.get("armed") and not st.get("spent"):
                hi, m = fr["hi756"].iat[i], fr["m126"].iat[i]
                if np.isfinite(hi) and np.isfinite(m) and c >= PCB["near_high"] * hi and m >= PCB["brand_multiple"]:
                    first = float(c * (1.0 - PCB["first_stop"]))
                    st.update({"armed": True, "brand_date": iso, "brand_close": float(c), "first_stop": first, "stop": first,
                               "speed": PCB["start_speed"], "peak": float(c), "peak_date": iso, "doubled": False})
                    res["branded"].append(t)
            if not st.get("armed"):
                continue
            c1, c2 = fr["c1"].iat[i], fr["c2"].iat[i]
            prev2 = float(min(c1, c2)) if (np.isfinite(c1) and np.isfinite(c2)) else float("inf")
            was_new = c > float(st["peak"])
            stop = float(st["stop"]) + float(st["speed"]) * (float(st["peak"]) - float(st["stop"]))
            stop = min(stop, prev2)
            st["stop"] = float(stop)
            hit = bool(c < stop)
            below0 = hit
            floor_ = max(float(st["first_stop"]), float(st["peak"]) * (1.0 - PCB["floor_from_high"]))
            g_ = int(st.get("grace") or 0)
            if shock:
                if hit and c > floor_:
                    hit = False
                    st["excused"] = iso
                    res["excused"].append(t)
                g_ = 0
            elif GRACE_SESSIONS and below0:
                if g_ > 0:                                            # already waiting: one session less
                    g_ -= 1
                    if g_ > 0 and c > floor_ and fall:
                        hit = False
                elif c > floor_ and fall:                             # first close under the stop in a fall that is not a crash
                    g_ = GRACE_SESSIONS
                    hit = False
                    st["grace_date"] = iso
                    res["grace"].append(t)
            if not below0 or hit:
                g_ = 0
            st["grace"] = g_
            if hit and shock:
                st["shock_exit_px"], st["shock_exit_date"], st["shock_above"] = float(c), iso, 0
            if was_new:
                st["peak"], st["peak_date"] = float(c), iso
                if not st.get("doubled"):
                    st["speed"] = float(min(float(st["speed"]) + PCB["step"], PCB["max_speed"]))
            if not st.get("doubled") and float(st["peak"]) / float(st["brand_close"]) >= PCB["doubled_multiple"]:
                st["speed"] = float(max(float(st["speed"]), PCB["doubled_speed"]))
                st["doubled"] = True
            if (i - self._pos(st.get("peak_date"))) >= PCB["lapse_sessions"] and not hit:
                st["armed"] = False
                st["lapsed"] = iso
                res["lapsed"].append(t)
            if hit:
                st["spent"] = True
                st["exit_peak"], st["run_high"], st["run_high_date"] = float(st["peak"]), float(st["peak"]), st.get("peak_date")
                st["pcb_exit"] = {"date": iso, "close": float(c), "stop": float(stop), "peak": float(st["peak"]), "on_shock_day": shock}
                res["pcb"][t] = (f"PCB stop broken: close {c:,.2f} under the stop {stop:,.2f} "
                                 f"({c / float(st['peak']) - 1.0:+.0%} from the highest close {float(st['peak']):,.2f}; branded {st.get('brand_date')})")
        return res

    def on_exit(self, t: str) -> None:
        """Any exit ends the brand (the 'spent' flag, set only by a PCB exit, stays)."""
        st = self.st.get(t)
        if st is not None:
            st["armed"] = False

    def record_breaker(self, d: dt.date) -> Dict[str, Any]:
        b = self.breaker(d)
        self._book_lane["breaker"] = {**b, "as_of": d.isoformat()}
        return b
