#!/usr/bin/env python3
"""
price_journal.py
================
A local price history for the Key-tape instruments, so the report no longer
depends on the data vendor keeping history available.

Why this exists
---------------
A vendor can keep quoting an instrument while silently dropping its past. Yahoo
did exactly that to the continuous cocoa future CC=F on 2026-12-19, when the
Dec-26 contract rolled off: the chart API still serves a live price but returns
exactly ONE data point for every range (1y/2y/5y). "Last" kept rendering while
1D..6M all came out NaN and showed as blank cells.

So we keep our own history. Every run upserts whatever closes we actually got
into data/price_journal.csv, and the snapshot merges that journal back in to
fill anything the vendor no longer serves. One good observation per day is
enough to rebuild a curve over time — and the journal can be seeded
retroactively from the committed daily reports, which already hold ~10 months
of prices (see tools/backfill_price_journal.py).

Design notes
------------
* Keyed by INSTRUMENT, not symbol, so history survives a symbol change
  (CC=F -> CCH27.NYB). The symbol is still recorded, for provenance.
* Live vendor data always wins on dates present in both; the journal only ever
  fills gaps. That keeps full vendor precision whenever it is available and
  avoids mixing two contracts' price levels on the same dates.
* Entries are keyed by the DATA date reported by the source, never the run
  date, so a run on a market holiday does not record a duplicate point and
  manufacture a fake 0.00% day.
* Upserts are idempotent: re-running a day overwrites rather than appends.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd

JOURNAL_PATH = Path(__file__).resolve().parent / "data" / "price_journal.csv"
_COLUMNS = ["date", "instrument", "symbol", "close"]

# A backfilled point is only trustworthy if its rounding step is small next to
# the price itself. The reports render prices to ~4-6 significant figures, which
# is harmless for Cocoa (5647 -> one unit is 0.018%) but destroys EUR/USD
# (1.07 -> one unit is 0.93%, far larger than a normal daily move). Anything
# coarser than this threshold is refused rather than silently poisoning returns.
MAX_QUANTIZATION_PCT = 0.10


def quantization_pct(value: float, text: str) -> float:
    """Rounding step of a rendered price as a % of the price.

    '1.07'  -> 0.93   (step 0.01 on 1.07)
    '5647'  -> 0.0177 (step 1 on 5647)
    """
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float("inf")
    if value == 0:
        return float("inf")
    text = str(text).strip()
    decimals = len(text.split(".")[1]) if "." in text else 0
    step = 10.0 ** (-decimals)
    return abs(step / value) * 100.0


def _naive_index(index) -> pd.DatetimeIndex:
    idx = pd.to_datetime(index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert(None)
    return idx.normalize()


class PriceJournal:
    """Instrument -> {date: (symbol, close)} backed by a CSV."""

    def __init__(self, path: Path = JOURNAL_PATH) -> None:
        self.path = Path(path)
        self._data: Dict[str, Dict[dt.date, Tuple[str, float]]] = {}
        self._dirty = False

    # ---------------- persistence ----------------
    def load(self) -> "PriceJournal":
        if not self.path.exists():
            return self
        try:
            df = pd.read_csv(self.path)
        except Exception:
            return self
        if not all(c in df.columns for c in _COLUMNS):
            return self
        for r in df.itertuples(index=False):
            try:
                d = pd.to_datetime(r.date).date()
                px = float(r.close)
            except Exception:
                continue
            self._data.setdefault(str(r.instrument), {})[d] = (str(r.symbol), px)
        return self

    def save(self) -> bool:
        """Write the journal. Returns True if anything was written."""
        if not self._dirty:
            return False
        rows = [
            {"date": d.isoformat(), "instrument": inst, "symbol": sym, "close": px}
            for inst, rec in self._data.items()
            for d, (sym, px) in rec.items()
        ]
        if not rows:
            return False
        df = pd.DataFrame(rows, columns=_COLUMNS).sort_values(["instrument", "date"])
        self.path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.path, index=False)
        self._dirty = False
        return True

    # ---------------- read / write ----------------
    def series(self, instrument: str) -> Optional[pd.Series]:
        rec = self._data.get(instrument)
        if not rec:
            return None
        items = sorted(rec.items())
        return pd.Series(
            [px for _, (_sym, px) in items],
            index=pd.to_datetime([d for d, _ in items]),
        )

    def upsert(self, instrument: str, symbol: str, series: Optional[pd.Series]) -> int:
        """Record observed closes at full precision. Returns points added/changed."""
        if series is None or len(series) == 0:
            return 0
        s = series.dropna()
        if s.empty:
            return 0
        idx = _naive_index(s.index)
        rec = self._data.setdefault(instrument, {})
        changed = 0
        for ts, val in zip(idx, s.values):
            try:
                d = pd.Timestamp(ts).date()
                px = float(val)
            except Exception:
                continue
            prev = rec.get(d)
            if prev is None or prev[1] != px or prev[0] != symbol:
                rec[d] = (str(symbol), px)
                changed += 1
        if changed:
            self._dirty = True
        return changed

    def merge(self, instrument: str, live: Optional[pd.Series]) -> Optional[pd.Series]:
        """Return live data backfilled from the journal. Live wins on shared dates."""
        hist = self.series(instrument)
        if hist is None or hist.empty:
            return live
        if live is None or len(live) == 0:
            return hist.sort_index()
        live = pd.Series(live.values, index=_naive_index(live.index)).dropna()
        if live.empty:
            return hist.sort_index()
        return live.combine_first(hist).sort_index()

    def coverage(self, instrument: str) -> int:
        return len(self._data.get(instrument, {}))
