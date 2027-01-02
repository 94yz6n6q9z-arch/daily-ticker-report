#!/usr/bin/env python3
"""Fetch the NDX storm-warning position (state/position.json of 94yz6n6q9z-arch/ndx-stormwarning) for the book.

Waits for the storm run of the same close: the storm repo's daily run reports the previous US close, as this email
does, so the file is fresh when its `today.as_of` is the last NYSE trading day that has already closed in New York.
Polls until it is (every 2 minutes, up to --max-minutes), then writes data/ndxsw_position.json. If the storm run is
late, the last fetched file is written anyway and the email says so (gc_book flags a position older than the close).

  NDXSW_TOKEN=<fine-grained PAT, Contents: read-only on ndx-stormwarning> python tools/fetch_storm_position.py
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gc_book import trading_days  # noqa: E402

URL = "https://api.github.com/repos/94yz6n6q9z-arch/ndx-stormwarning/contents/state/position.json?ref=main"
OUT = ROOT / "data" / "ndxsw_position.json"


def expected_close() -> dt.date:
    now_ny = dt.datetime.now(ZoneInfo("America/New_York"))
    cutoff = now_ny.date() if now_ny.time() >= dt.time(16, 30) else now_ny.date() - dt.timedelta(days=1)
    days = trading_days(cutoff - dt.timedelta(days=10), cutoff)
    return days[-1]


def fetch(token: str) -> dict:
    req = urllib.request.Request(URL, headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github.raw",
                                               "User-Agent": "daily-ticker-report"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-minutes", type=float, default=30.0)
    ap.add_argument("--check", default="", help="only test the token: read the file once, write one line to this path, change nothing else "
                                                "(prints the file's date, never the token, the stance or the file)")
    args = ap.parse_args()
    token = os.environ.get("NDXSW_TOKEN", "").strip()
    if args.check:
        if not token:
            line = "NDXSW_TOKEN: not set in this workflow run (the secret is missing or empty)."
        else:
            try:
                body = fetch(token)
                as_of = str((body.get("today") or {}).get("as_of", ""))[:10]
                line = f"NDXSW_TOKEN: works. state/position.json of ndx-stormwarning was read; it reports the close of {as_of or 'an unknown date'}."
            except urllib.error.HTTPError as ex:
                why = {401: "the token is not valid (wrong value or expired)", 403: "the token is valid but lacks the Contents: Read-only permission",
                       404: "the token has no access to the repository ndx-stormwarning (or the file is missing)"}.get(ex.code, "unexpected answer")
                line = f"NDXSW_TOKEN: does not work — GitHub answered {ex.code}: {why}."
            except Exception as ex:  # noqa: BLE001
                line = f"NDXSW_TOKEN: could not be tested — {type(ex).__name__}."
        print(line)
        out = Path(args.check)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} UTC — {line}\n", encoding="utf-8")
        return 0 if ": works" in line else 1
    if not token:
        print("NDXSW_TOKEN not set — the book falls back to the committed copy / the regime export (stale).")
        return 0
    want = expected_close()
    deadline = time.time() + args.max_minutes * 60
    last = None
    while True:
        try:
            last = fetch(token)
            as_of = str((last.get("today") or {}).get("as_of", ""))
            print(f"storm position as of {as_of} (want {want}) — {(last.get('today') or {}).get('stance')}")
            if as_of and dt.date.fromisoformat(as_of[:10]) >= want:
                break
        except Exception as ex:  # noqa: BLE001
            print(f"fetch failed: {ex}")
        if time.time() >= deadline:
            print("storm run not yet reported for that close — using the latest available file")
            break
        time.sleep(120)
    if last is not None:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(last, indent=1), encoding="utf-8")
        print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
