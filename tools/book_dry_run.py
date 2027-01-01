"""Dry run of the live book on real prices, without the email (Actions: backtest workflow, mode=tool).

  python tools/book_dry_run.py --out backtest/results_live_dryrun                      # the book as the email would build it today
  python tools/book_dry_run.py --out ... --start 2025-05-30 --prices cache \
         --compare backtest/results_2011_lev_dmmem                                     # parity test of the cyclicals lane

--prices yahoo   3 years of daily bars, unadjusted closes — what the email downloads (scan.py: DOWNLOAD_PERIOD, auto_adjust=False)
--prices cache   the backtest's price cache (Yahoo max history, adjusted) — the same tape the backtest read, for the parity test
--start          replay start (a month-end close; default GC_BOOK_START). A long replay is the lane's parity test: the cyclical
                 trades the live code makes are set against the backtest's trade log for the canon (CANON_LANE).
--feed           fetch data/cyclical_quarters.json first (needs FMP_API_KEY)
--compare        a backtest results folder with cyc_trades_index.csv

Writes into --out: gc_book.json, book.md (the email's blocks), lane_trades.csv, parity.md, breaker_spells.csv.
Nothing under docs/ is touched and nothing is sent.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gc_book as gb        # noqa: E402
import gc_lane as gl        # noqa: E402
import gc_score as gs       # noqa: E402

BENCH = ["^GSPC", "^NDX"]


def yahoo_prices(tickers: List[str], period: str = "3y") -> Dict[str, pd.DataFrame]:
    import yfinance as yf  # noqa: PLC0415
    out: Dict[str, pd.DataFrame] = {}
    groups: Dict[str, List[str]] = {}
    for t in sorted(set(tickers)):
        groups.setdefault(("." + t.rsplit(".", 1)[-1]) if "." in t else "US", []).append(t)
    for sfx, names in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        for i in range(0, len(names), 60):
            chunk = names[i:i + 60]
            data = None
            for attempt in range(3):
                try:
                    data = yf.download(chunk, period=period, interval="1d", group_by="ticker", auto_adjust=False, threads=False, progress=False)
                    break
                except Exception as ex:  # noqa: BLE001
                    print(f"[prices] {sfx} chunk {i // 60}: {ex}")
                    time.sleep(5 * (attempt + 1))
            if data is None or data.empty:
                continue
            for t in chunk:
                try:
                    d = data[t] if isinstance(data.columns, pd.MultiIndex) else data
                    d = d.dropna(subset=["Close"])
                    if len(d):
                        d.index = pd.to_datetime(d.index).tz_localize(None)
                        out[t] = d[["Open", "High", "Low", "Close", "Volume"]].copy()
                except Exception:  # noqa: BLE001
                    pass
    return out


def cache_prices(tickers: List[str]) -> Dict[str, pd.DataFrame]:
    price_dir = ROOT / "backtest" / "cache" / "prices"               # run_backtest._price_path, without importing the backtest
    out: Dict[str, pd.DataFrame] = {}
    for t in sorted(set(tickers)):
        p = price_dir / (t.replace("/", "_") + ".parquet")
        if not p.exists():
            continue
        try:
            d = pd.read_parquet(p)
        except Exception:  # noqa: BLE001
            continue
        if len(d) >= 60 and "Close" in d.columns:
            d.index = pd.to_datetime(d.index)
            out[t] = d
    return out


def paired_trades(book: Dict[str, Any]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    open_: Dict[str, Dict[str, Any]] = {}
    for e in book.get("log", []):
        if e["action"] == "BUY":
            open_[e["ticker"]] = {"ticker": e["ticker"], "entry": e["date"], "how": e["detail"].split(";")[0][:70]}
        elif e["action"] == "SELL" and e["ticker"] in open_:
            r = open_.pop(e["ticker"])
            det = e["detail"]
            ret = None
            try:
                ret = float(det.rsplit(";", 1)[1].split("%")[0].strip().replace("+", "")) / 100.0
            except Exception:  # noqa: BLE001
                pass
            rows.append({**r, "exit": e["date"], "ret": ret, "why": det.rsplit(";", 1)[0][:110]})
    for r in open_.values():
        rows.append({**r, "exit": None, "ret": None, "why": "open"})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--prices", choices=["yahoo", "cache"], default="yahoo")
    ap.add_argument("--feed", action="store_true")
    ap.add_argument("--compare", default=None)
    ap.add_argument("--variant", default="Caution/Exit; lane; breaker 10% ex shocks: block + leash (50-day), branded exempt")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.feed:
        import cyclical_feed as cf  # noqa: PLC0415
        key = os.environ.get("FMP_API_KEY", "").strip()
        if key:
            cf.fetch(key)
        else:
            print("[dry-run] --feed asked but no FMP_API_KEY")

    gc = json.loads((ROOT / "docs" / "gc_state.json").read_text(encoding="utf-8"))
    ec = gc.get("earnings_cache", {})
    meta = {t: {"name": (e.get("info") or {}).get("short_name") or t, "sector": (e.get("info") or {}).get("sector")} for t, e in ec.items() if isinstance(e, dict)}
    name_of = lambda t: (meta.get(t) or {}).get("name") or t  # noqa: E731
    start = dt.date.fromisoformat(a.start or gb.START_DEFAULT)
    end = dt.date.fromisoformat(a.end) if a.end else dt.date.today()

    # names whose prices the run needs: every list the replay can lock, the lane's names, every cyclical name (the complex index)
    month_ends = [d for d in gb.trading_days(start, end) if gb.is_month_end(d)]
    need = set(BENCH)
    for d in sorted(set([start] + month_ends + [end])):
        tbl = gb.scored_table(ec, meta, d)
        if len(tbl):
            need |= set(tbl.index[tbl["on_list"]])
    cyc_all = [t for t, e in ec.items() if isinstance(e, dict) and gs.is_cyclical((e.get("info") or {}).get("industry"), t)]
    need |= set(cyc_all)
    print(f"[dry-run] {len(need)} names to price ({len(cyc_all)} cyclical); ADR map {len(gb._ADR_MAP)}; prices: {a.prices}")
    ohlcv = cache_prices(sorted(need)) if a.prices == "cache" else yahoo_prices(sorted(need))
    print(f"[dry-run] prices for {len(ohlcv)} of {len(need)} names; missing: {sorted(need - set(ohlcv))[:20]}")
    if "^GSPC" not in ohlcv:
        print("[dry-run] no ^GSPC — cannot run"); return
    spx = ohlcv["^GSPC"]["Close"]
    last_close = min(pd.Timestamp(spx.dropna().index[-1]).date(), end)
    if a.prices == "cache" and a.end:
        ohlcv = {t: d[d.index <= pd.Timestamp(end)] for t, d in ohlcv.items()}
        spx = ohlcv["^GSPC"]["Close"]

    gb.BOOK_PATH = out / "gc_book.json"
    gb.START_DEFAULT = start.isoformat()
    if gb.BOOK_PATH.exists():
        gb.BOOK_PATH.unlink()
    t0 = time.time()
    blocks = gb.build_sections(ec, meta, ohlcv, spx, last_close, name_of)
    book = blocks["book"]
    print(f"[dry-run] book {start} -> {book['as_of']} in {time.time() - t0:.0f}s: value {book['value'] - 1:+.1%}, {len(book['positions'])} positions, "
          f"{sum(1 for e in book['log'] if e['action'] == 'BUY')} buys, {sum(1 for e in book['log'] if e['action'] == 'SELL')} sells; lane on: {blocks.get('lane_on')}")

    md = ["# Live book — dry run\n", f"_as of {book['as_of']}, replay from {start}; prices: {a.prices}_\n", "## 1) Action & state\n",
          blocks["action_line"] + "\n", blocks["storm_line"] + "\n", (blocks.get("lane_line") or "") + "\n", blocks["book_line"] + "\n"]
    if blocks.get("warnings"):
        md.append("**Watch:**\n")
        md += [f"- {w}" for w in blocks["warnings"][:16]] + [""]
    md += ["## 5) The book\n", blocks["book_table"] + "\n", "## 6) The list\n", blocks["list_table"] + "\n", "**Candidates:**\n", blocks["cand_table"] + "\n",
           "**Cyclicals lane:**\n", (blocks.get("lane_table") or "_none_") + "\n", "## Log (last 60 entries)\n"]
    md += [f"- {e['date']} **{e['action']}** {e['ticker']} — {e['detail']}" for e in book["log"][-60:]]
    (out / "book.md").write_text("\n".join(md), encoding="utf-8")

    tr = paired_trades(book)
    tr.to_csv(out / "lane_trades.csv", index=False)

    # the lane's tape readings: breaker spells and the brands it made
    lane, err = gb.make_lane(ec, ohlcv, spx)
    lines = ["# Lane check\n"]
    if lane is None:
        lines.append(f"lane not built: {err}")
    else:
        on = lane.cx["on"].astype(int)
        grp = (on != on.shift()).cumsum()
        spells = [(g.index[0].date(), g.index[-1].date(), len(g), float(lane.cx["dd"].loc[g.index].min())) for _, g in on.groupby(grp) if g.iloc[0] == 1]
        sp = pd.DataFrame(spells, columns=["from", "to", "sessions", "deepest"])
        sp.to_csv(out / "breaker_spells.csv", index=False)
        lines.append(f"complex index: {int(lane.cx['n'].iloc[-1])} names today (of {len(lane.cyc_all)} cyclical names in the cache; left out for bad prints: {lane.glitch}); "
                     f"lane universe {len(lane.universe)} names; statements for {len(lane.feed)} ({lane.feed_meta})\n")
        lines.append("## Breaker spells (shock days excused) since 2024\n")
        lines.append(sp[sp["to"].astype(str) >= "2024-01-01"].to_string(index=False) + "\n")
        sh = lane.shock[lane.shock]
        lines.append(f"Days the S&P 500 was itself in a drawdown (the PCB's market test) since 2025: {len([d for d in sh.index if d.year >= 2025])}; "
                     f"since 2008: {len([d for d in sh.index if d.year >= 2008])}\n")
        lines.append("## Brands, excuses and PCB exits in the log\n")
        for e in book["log"]:
            if e["action"] in ("BRAND", "EXCUSED", "LAPSE", "BREAKER", "RULE") or (e["action"] == "SELL" and ("PCB" in e["detail"] or "breaker" in e["detail"])) \
                    or (e["action"] == "BUY" and ("re-buy" in e["detail"] or "gate" in e["detail"])):
                lines.append(f"- {e['date']} {e['action']} {e['ticker']} — {e['detail']}")
        lines.append("\n## Lane state per name\n")
        for t, st in sorted((book.get("lane") or {}).get("states", {}).items()):
            if st:
                lines.append(f"- {t}: " + ", ".join(f"{k}={v}" for k, v in st.items() if k not in ("pcb_exit",)))
        lines.append("\n## Gate readings today\n")
        for t in lane.universe:
            g = lane.gate(t, last_close)
            lines.append(f"- {t:10s} {'OPEN  ' if lane.gate_open(t, last_close) else 'closed'} {g['why']}")
    (out / "lane_check.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines)[:6000])

    # parity with the backtest's trade log for the canon
    if a.compare:
        ix_path = Path(a.compare) / "cyc_trades_index.csv"
        pm = ["# Parity: live lane code vs the backtest's trades\n"]
        try:
            ix = pd.read_csv(ix_path)
            f = ix.loc[ix["variant"] == a.variant, "file"].iloc[0]
            bt = pd.read_csv(Path(a.compare) / f)
            bt = bt[(bt["cyclical"] == True) & (bt["entry"] >= start.isoformat())].copy()          # noqa: E712
            bt["entry"] = bt["entry"].astype(str).str[:10]
            bt["exit"] = bt["exit"].astype(str).str[:10]
            cyc_set = set(cyc_all)
            lv = tr[tr["ticker"].isin(cyc_set)].copy() if len(tr) else pd.DataFrame(columns=["ticker", "entry", "exit", "ret", "why", "how"])
            m = bt.merge(lv, on=["ticker", "entry"], how="outer", suffixes=("_bt", "_live"), indicator=True)
            both = m[m["_merge"] == "both"]
            same_exit = both[(both["exit_bt"] == both["exit_live"].astype(str))]
            pm.append(f"Backtest variant: {a.variant}\n")
            pm.append(f"Cyclical trades entered from {start}: backtest {len(bt)}, live replay {len(lv)}; same ticker and entry day: {len(both)}; "
                      f"of those with the same exit day: {len(same_exit)}.\n")
            pm.append("## Same entry day\n")
            pm.append(both[["ticker", "entry", "exit_bt", "exit_live", "ret_bt", "ret_live", "channel", "why"]].to_string(index=False) + "\n")
            pm.append("## In the backtest only\n")
            pm.append(m[m["_merge"] == "left_only"][["ticker", "entry", "exit_bt", "ret_bt", "channel", "entry_channel"]].to_string(index=False) + "\n")
            pm.append("## In the live replay only\n")
            pm.append(m[m["_merge"] == "right_only"][["ticker", "entry", "exit_live", "ret_live", "how", "why"]].to_string(index=False) + "\n")
        except Exception as ex:  # noqa: BLE001
            pm.append(f"comparison failed: {ex!r}")
        (out / "parity.md").write_text("\n".join(pm), encoding="utf-8")
        print("\n".join(pm)[:12000])


if __name__ == "__main__":
    main()
