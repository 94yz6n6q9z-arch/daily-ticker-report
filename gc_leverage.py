"""Leverage windows — rulebook section 11, one implementation for the backtest and the live book.

Leverage is borrowed from the NDX Storm-Warning strategy's recovery rules and capped at 2x. It exists in two situations,
both opened by the NASDAQ-100, never by a single stock:

  A. V-shape window   the storm strategy is in a leveraged trade (its exposure is 2x or 3x) that was NOT preceded by a
                      short leg since the index's 2-year peak — an exogenous crash and its rebound (2019, 2020, 2025).
                      The WHOLE book runs at min(storm exposure, 2).
  B. Bear recovery    the storm strategy is in a leveraged trade after a structural bear (a short leg since the peak:
                      2009, 2023). Only positions bought on or after the window's first day ("fresh confirmations") run
                      at 2x; the rest stay at 1x. The 2x is
                        held    until the index regains its pre-bear peak (its 2-year high on the window's first day),
                        dropped on a close below the 150-day average,
                        re-armed on a close above a rising 150-day (higher than 20 sessions ago) while the storm
                                strategy is at least 1x and the index is still below the peak.

Everything here is computed at a close from that close's data; the book applies it to the NEXT day's return.
No position is ever scaled above CAP (2x): a fresh position inside a V window is 2x, not 4x.

And no levered name may carry more than NAME_CAP (25%) of the book (sanity check, 1 Jan 2027): after a bear the book re-enters
with a handful of names — in June 2009 with one — and without the limit the rule ran a single stock at 200% of the book. A
levered position's multiplier is cut until weight x multiplier fits under the cap; a name already above the cap at 1x simply
gets no leverage. Full 2x therefore needs a book of eight names or more.

`windows(lev, ndx)` is the function the backtest calls (and checks against its own arrays) and the live book reads.
"""
from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

CAP = 2.0                 # no position above 2x
NAME_CAP = 0.25           # no levered name above this share of the book (weight x multiplier); 0 = no limit
PEAK_WINDOW = 504         # the index's 2-year high (sessions)
PEAK_MIN = 120
MA_EXIT = 150             # the bear-recovery 2x is dropped on a close below this average …
MA_SLOPE = 20             # … and re-armed above it once it is higher than this many sessions ago


def windows(lev: pd.Series, ndx: pd.Series) -> pd.DataFrame:
    """lev = the storm strategy's exposure per day (-1 … 3), ndx = NASDAQ-100 close, same daily index (US sessions).
    Returns, per day (all as of that day's close):
      v_day       bool   a V-shape window is open
      bear_on     bool   a bear-recovery window is open and armed
      bear_start  int    position in the index of that window's first day (-1 when none)
      book_expo   float  exposure of the whole book: min(max(lev, 0), 2) in a V window, else min(max(lev, 0), 1)
      kind        str    "" | "V" | "bear" — the storm strategy's own leveraged run that day (lev >= 2)"""
    idx = lev.index
    lv = np.asarray(lev.values, dtype=float)
    px = np.asarray(ndx.reindex(idx).values, dtype=float)
    n = len(idx)
    hi = pd.Series(px, index=idx).rolling(PEAK_WINDOW, min_periods=PEAK_MIN).max().values
    ma = pd.Series(px, index=idx).rolling(MA_EXIT).mean()
    ma_v = ma.values
    ma_up = (ma > ma.shift(MA_SLOPE)).values
    # the storm strategy's leveraged runs
    runs: List[Tuple[int, int]] = []
    k0 = None
    for k in range(n):
        if lv[k] >= 2 and k0 is None:
            k0 = k
        elif lv[k] < 2 and k0 is not None:
            runs.append((k0, k - 1)); k0 = None
    if k0 is not None:
        runs.append((k0, n - 1))
    v_day = np.zeros(n, dtype=bool)
    kind = np.full(n, "", dtype=object)
    bear_runs: List[Tuple[int, int]] = []
    for a, b in runs:
        pk_val = float(hi[a]) if np.isfinite(hi[a]) else np.nan
        at_peak = px[:a + 1] >= pk_val - 1e-6 if np.isfinite(pk_val) else np.zeros(a + 1, dtype=bool)
        pk_i = int(np.where(at_peak)[0][-1]) if at_peak.any() else a
        structural = bool((lv[pk_i:a] < 0).any())                 # a short leg between the peak and the re-entry = a structural bear
        if structural:
            bear_runs.append((a, b)); kind[a:b + 1] = "bear"
        else:
            v_day[a:b + 1] = True; kind[a:b + 1] = "V"
    bear_on = np.zeros(n, dtype=bool)
    bear_start = np.full(n, -1)
    for a, b in bear_runs:
        pk_val = float(hi[a]) if np.isfinite(hi[a]) else np.nan
        on = True
        k = a
        while k < n and np.isfinite(pk_val) and px[k] < pk_val:
            if on:
                if np.isfinite(ma_v[k]) and px[k] < ma_v[k] and k > a:
                    on = False                                    # dropped: a close below the 150-day
                else:
                    bear_on[k] = True; bear_start[k] = a
            else:
                if np.isfinite(ma_v[k]) and px[k] > ma_v[k] and ma_up[k] and lv[k] >= 1:
                    on = True                                     # re-armed
                    bear_on[k] = True; bear_start[k] = a
            k += 1
    book = np.where(v_day, np.clip(lv, 0.0, CAP), np.clip(lv, 0.0, 1.0))
    return pd.DataFrame({"v_day": v_day, "bear_on": bear_on, "bear_start": bear_start, "book_expo": book, "kind": kind}, index=idx)


def spells(w: pd.DataFrame, col: str) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    """(first day, last day) of each run of True in a boolean column."""
    s = w[col].astype(bool)
    g = (s != s.shift()).cumsum()
    return [(x.index[0], x.index[-1]) for _, x in s.groupby(g) if bool(x.iloc[0])]


class Lever:
    """The live book's view of the windows: what applies to a day's return (known at the previous close) and what to print."""

    def __init__(self, lev: pd.Series, ndx: pd.Series):
        lev = lev.dropna().sort_index()
        ndx = ndx.dropna().sort_index()
        idx = lev.index.intersection(ndx.index) if len(ndx) else lev.index
        # days with an exposure but no index close yet (the newest day) carry the last close: the tests below use closes only
        self.idx = lev.index
        self.lev = lev
        self.ndx = ndx.reindex(lev.index).ffill()
        self.w = windows(self.lev, self.ndx) if len(self.lev) else pd.DataFrame()
        self.n_px = int(len(idx))

    def _row(self, d: dt.date) -> Optional[pd.Series]:
        if self.w.empty:
            return None
        s = self.w[self.w.index <= pd.Timestamp(d)]
        return s.iloc[-1] if len(s) else None

    def book_expo(self, d: dt.date) -> float:
        """Exposure of the whole book known at the close of d: 0 … 1, and up to 2 inside a V-shape window."""
        r = self._row(d)
        if r is None:
            return 1.0
        return float(r["book_expo"])

    def bear_start(self, d: dt.date) -> Optional[dt.date]:
        """First day of the armed bear-recovery window at the close of d (positions bought on or after it run at 2x), or None."""
        r = self._row(d)
        if r is None or not bool(r["bear_on"]) or int(r["bear_start"]) < 0:
            return None
        return self.w.index[int(r["bear_start"])].date()

    def scale(self, d: dt.date, entry: str, weight: Optional[float] = None, name_cap: Optional[float] = None) -> float:
        """Multiplier of one position's return on the day AFTER d: the book exposure, doubled for a fresh confirmation in an
        armed bear-recovery window, never above CAP; and, given the position's weight in the book, cut so that a levered name
        carries at most name_cap (default NAME_CAP) of the book."""
        e = self.book_expo(d)
        e0 = min(e, 1.0)                                   # what the position would carry without any leverage rule
        bs = self.bear_start(d)
        if bs is not None and entry and entry >= bs.isoformat():
            e = 2.0 * e
        e = float(min(e, CAP))
        cap = NAME_CAP if name_cap is None else name_cap
        if weight is not None and weight > 0 and cap and e > e0:
            e = float(min(e, max(e0, cap / weight)))
        return e

    def state(self, d: dt.date) -> Dict[str, Any]:
        """What the email prints at the close of d."""
        r = self._row(d)
        out: Dict[str, Any] = {"v": False, "bear": False, "bear_start": None, "bear_waiting": False, "book_expo": 1.0,
                               "peak": None, "ma150": None, "close": None, "since": None, "kind": ""}
        if r is None:
            return out
        i = int(self.w.index.get_indexer([r.name])[0])
        out.update(v=bool(r["v_day"]), bear=bool(r["bear_on"]), book_expo=float(r["book_expo"]), kind=str(r["kind"]))
        px = self.ndx
        out["close"] = float(px.iloc[i]) if np.isfinite(px.iloc[i]) else None
        ma = px.rolling(MA_EXIT).mean()
        out["ma150"] = float(ma.iloc[i]) if np.isfinite(ma.iloc[i]) else None
        if out["v"]:
            j = i
            while j > 0 and bool(self.w["v_day"].iloc[j - 1]):
                j -= 1
            out["since"] = self.w.index[j].date()
        if out["bear"]:
            a = int(r["bear_start"])
            out["bear_start"] = self.w.index[a].date()
            hi = px.rolling(PEAK_WINDOW, min_periods=PEAK_MIN).max()
            out["peak"] = float(hi.iloc[a])
        else:
            # a bear-recovery window that is open but dropped (below the 150-day), waiting to re-arm: the last armed day was in
            # a window whose peak the index has not regained
            on = self.w["bear_on"].values[: i + 1]
            if on.any():
                last = int(np.where(on)[0][-1])
                a = int(self.w["bear_start"].iloc[last])
                hi = px.rolling(PEAK_WINDOW, min_periods=PEAK_MIN).max()
                pk = float(hi.iloc[a]) if a >= 0 else np.nan
                if np.isfinite(pk) and not (px.values[last: i + 1] >= pk).any():
                    out.update(bear_waiting=True, bear_start=self.w.index[a].date(), peak=pk)
        return out
