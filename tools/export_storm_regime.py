#!/usr/bin/env python3
"""Export the NDX Storm-Warning strategy's daily regime for the backtest and the live book.

Runs the storm repo's locked `v1opt.run4()` in a child process ON A COPY of that repo (nothing is written into it) and
writes backtest/regimes/ndx_stormwarning_regime.csv:

    date, state, lev, score, ndx, dd_peak, latch

  state   the regime each close leaves the strategy in: LONG / CASH / SHORT / LEV / OVL
          (LONG includes the drawdown ladder at 0.5x or 0; CASH and SHORT are the structural-bear posture the pre-peak
          warning latch opens; LEV = the recovery after a bear; OVL = the V-shape trade after an exogenous crash)
  lev     the strategy's exposure at that close: -1, 0, 0.5, 1, 2, 3
  latch   the pre-peak warning latch (1 = armed)

    python tools/export_storm_regime.py --repo /path/to/ndx-stormwarning [--out backtest/regimes/ndx_stormwarning_regime.csv]

The storm repo's FRED close lags a day; the last row is completed from its state/position.json (same close as its email).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CHILD = r'''
import io, contextlib, sys
import pandas as pd
with contextlib.redirect_stdout(io.StringIO()):
    from ndxsw import v1opt as V
ep, et, reg, ntr, lv, trades = V.run4()
idx = V.idx
post = pd.Series(None, index=idx, dtype=object); post.iloc[0] = "LONG"
for d, c, st, tst, tl in trades:
    post.loc[d] = tst
post = post.ffill()
out = pd.DataFrame({"state": post, "lev": pd.Series(list(lv), index=idx), "score": V.SC.reindex(idx).round(2),
                    "ndx": V.ndx.reindex(idx).round(2), "dd_peak": V.dd_peak.reindex(idx).round(4),
                    "latch": V.warn_latch().reindex(idx).astype(int)})
out.index.name = "date"
out.to_csv(sys.argv[1])
print(f"[storm] {len(out)} days to {out.index[-1].date()}, {ntr} switches")
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="path of a checkout of ndx-stormwarning (read only: the run happens on a copy)")
    ap.add_argument("--out", default=str(ROOT / "backtest" / "regimes" / "ndx_stormwarning_regime.csv"))
    a = ap.parse_args()
    repo = Path(a.repo).resolve()
    with tempfile.TemporaryDirectory() as td:
        work = Path(td) / "ndxsw"
        shutil.copytree(repo, work, ignore=shutil.ignore_patterns(".git"))
        tmp_csv = Path(td) / "regime.csv"
        r = subprocess.run([sys.executable, "-c", CHILD, str(tmp_csv)], cwd=str(work), capture_output=True, text=True, timeout=900)
        print(r.stdout.strip()[-400:])
        if r.returncode != 0 or not tmp_csv.exists():
            print(r.stderr[-2000:])
            sys.exit(1)
        df = pd.read_csv(tmp_csv, parse_dates=["date"]).set_index("date")
    # the same close as the storm email: its position file carries it a day ahead of FRED
    try:
        pos = json.loads((repo / "state" / "position.json").read_text(encoding="utf-8"))
        for day, h in sorted((pos.get("history") or {}).items()):
            ts = pd.Timestamp(day)
            if ts > df.index[-1]:
                close = pos.get("today", {}).get("close") if pos.get("today", {}).get("as_of") == day else None
                df.loc[ts] = {"state": h.get("regime"), "lev": float(h.get("exposure")), "score": None, "ndx": close,
                              "dd_peak": None, "latch": int(df["latch"].iloc[-1])}
    except Exception as ex:  # noqa: BLE001
        print(f"[storm] position file not read ({ex}); the export ends {df.index[-1].date()}")
    df = df.sort_index()
    df["latch"] = df["latch"].astype(int)
    out = Path(a.out)
    old = pd.read_csv(out, parse_dates=["date"]).set_index("date") if out.exists() else None
    df.to_csv(out)
    print(f"[storm] wrote {out} ({len(df)} days, {df.index[0].date()} → {df.index[-1].date()})")
    if old is not None:
        common = old.index.intersection(df.index)
        n_lev = int((old.loc[common, "lev"] != df.loc[common, "lev"]).sum())
        print(f"[storm] against the previous file: {n_lev} days with a different exposure out of {len(common)}")


if __name__ == "__main__":
    main()
