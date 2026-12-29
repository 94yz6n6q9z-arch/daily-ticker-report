#!/usr/bin/env python3
"""
backfill_price_journal.py
=========================
One-off seed for data/price_journal.csv, harvested from the daily reports this
repo has already committed (reports/report_YYYYMMDD-HHMM.md).

Those reports each carry the Key-tape table, so ~10 months of closes for every
tape instrument are already in git. Seeding from them means the journal is
useful immediately instead of taking six months to become able to compute a 6M
return.

Two honest limitations, both handled here:

1. PRECISION. Reports store the *rendered* price, rounded to ~4-6 significant
   figures. That is harmless for Cocoa (5647 -> one unit is 0.018%) but ruins
   EUR/USD (1.07 -> one unit is 0.93%, bigger than a typical daily move). Any
   instrument whose median rounding step exceeds price_journal.MAX_QUANTIZATION_PCT
   is refused rather than silently poisoning its returns.

2. DATING. Reports record only their generation timestamp, not the market data
   date, so seeded points are keyed by run date — typically the prior session's
   close. A uniform one-day shift is immaterial for 7D/1M/3M/6M returns, and
   seeded rows are only ever consulted where live vendor data is missing
   (live always wins on shared dates). Rows are tagged `backfill:report` so
   their provenance stays visible.

Usage
-----
    python tools/backfill_price_journal.py            # write the journal
    python tools/backfill_price_journal.py --dry-run  # report only
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Dict, List, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from price_journal import MAX_QUANTIZATION_PCT, PriceJournal, quantization_pct  # noqa: E402

_FNAME = re.compile(r"report_(\d{8})-(\d{4})\.md$")
_TAG = re.compile(r"<[^>]+>")
BACKFILL_SYMBOL = "backfill:report"

# The report runs Mon-Sat, so ~17% of harvested rows land on a non-trading day
# carrying the previous session's stale close. Seeding those would invent
# trading days and distort a 1D return computed off the journal. Instruments
# that genuinely trade round the clock keep their weekend points.
TRADES_WEEKENDS = {"Bitcoin"}


def _parse_report(path: Path) -> Tuple[datetime.date, List[Tuple[str, float, str]]]:
    """Return (run date, [(instrument, price, rendered text), ...])."""
    m = _FNAME.search(path.name)
    if not m:
        return None, []
    day = datetime.strptime(m.group(1), "%Y%m%d").date()
    try:
        txt = path.read_text(encoding="utf-8")
    except Exception:
        return day, []
    i = txt.find("Key tape")
    if i < 0:
        return day, []
    out: List[Tuple[str, float, str]] = []
    for line in txt[i:].splitlines()[1:]:
        line = line.strip()
        if not line.startswith("|"):
            if out:          # table finished
                break
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 2:
            continue
        name = cells[0]
        if name in ("Instrument", "") or set(name) <= set("-: "):
            continue
        raw = _TAG.sub("", cells[1]).replace(",", "").strip()
        try:
            px = float(raw)
        except ValueError:
            continue
        out.append((name, px, raw))
    return day, out


def main() -> None:
    ap = argparse.ArgumentParser(description="Seed the price journal from committed reports")
    ap.add_argument("--reports", type=Path, default=ROOT / "reports")
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    args = ap.parse_args()

    files = sorted(args.reports.glob("report_*.md"))
    if not files:
        sys.exit(f"no reports found in {args.reports}")

    # instrument -> {date: (price, rendered)}
    harvested: Dict[str, Dict[object, Tuple[float, str]]] = {}
    for f in files:
        day, rows = _parse_report(f)
        if day is None:
            continue
        for name, px, raw in rows:
            harvested.setdefault(name, {})[day] = (px, raw)

    print(f"parsed {len(files)} reports "
          f"({_FNAME.search(files[0].name).group(1)} -> {_FNAME.search(files[-1].name).group(1)})\n")

    journal = PriceJournal().load()
    header = f"{'Instrument':<18}{'pts':>6}{'median step %':>15}  verdict"
    print(header)
    print("-" * len(header))

    kept = skipped = 0
    for name in sorted(harvested, key=lambda n: -len(harvested[n])):
        points = harvested[name]
        if len(points) < 2:
            print(f"{name:<18}{len(points):>6}{'-':>15}  skipped (too few points)")
            skipped += 1
            continue
        q = median(quantization_pct(px, raw) for px, raw in points.values())
        if q > MAX_QUANTIZATION_PCT:
            print(f"{name:<18}{len(points):>6}{q:>14.3f}%  SKIPPED — rounding coarser "
                  f"than {MAX_QUANTIZATION_PCT}%, would distort returns")
            skipped += 1
            continue
        usable = sorted(points.items())
        dropped = 0
        if name not in TRADES_WEEKENDS:
            before = len(usable)
            usable = [(d, v) for d, v in usable if d.weekday() < 5]
            dropped = before - len(usable)
        if not usable:
            print(f"{name:<18}{len(points):>6}{q:>14.3f}%  skipped (no trading-day points)")
            skipped += 1
            continue
        s = pd.Series(
            [px for _d, (px, _r) in usable],
            index=pd.to_datetime([d for d, _ in usable]),
        )
        n = journal.upsert(name, BACKFILL_SYMBOL, s)
        note = f" (-{dropped} non-trading)" if dropped else ""
        print(f"{name:<18}{len(usable):>6}{q:>14.3f}%  seeded ({n} new){note}")
        kept += 1

    print(f"\n{kept} instruments seeded, {skipped} skipped")
    if args.dry_run:
        print("--dry-run: nothing written")
        return
    if journal.save():
        print(f"wrote {journal.path.relative_to(ROOT)}")
    else:
        print("journal unchanged")


if __name__ == "__main__":
    main()
