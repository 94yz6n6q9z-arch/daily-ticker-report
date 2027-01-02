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


def lever_check(out: Path, book_capped: Dict[str, Any], ec, meta, ohlcv, spx, last_close, name_of) -> None:
    """The leverage rules in the live book, checked day by day on three replays of the same period: without the rules, with
    them and no limit per name (exact arithmetic: twice the unlevered return inside a V-shape window, the same return outside
    every window, and inside an armed bear-recovery window exactly the names bought on or after its first day levered), and
    with the 25% limit per name as the email runs it (no levered name above the limit, nothing above 2x)."""
    import gc_leverage as gv  # noqa: PLC0415
    cap = gv.NAME_CAP

    def run(fname: str) -> Dict[str, Any]:
        gb.BOOK_PATH = out / fname
        if gb.BOOK_PATH.exists():
            gb.BOOK_PATH.unlink()
        return gb.build_sections(ec, meta, ohlcv, spx, last_close, name_of)["book"]
    gv.NAME_CAP = 0.0
    book_on = run("gc_book_nocap.json")
    gb.LEVERAGE_ON = False
    book_off = run("gc_book_nolev.json")
    gb.LEVERAGE_ON = True
    gv.NAME_CAP = cap
    gb.BOOK_PATH = out / "gc_book.json"
    on = pd.DataFrame(book_on["curve"]).set_index("date")
    off = pd.DataFrame(book_off["curve"]).set_index("date")
    capd = pd.DataFrame(book_capped["curve"]).set_index("date")
    df = on.join(off[["value", "exposure", "n"]], rsuffix="_off", how="inner")
    df["r_on"] = df["value"].pct_change()
    df["r_off"] = df["value_off"].pct_change()
    storm = gb.load_storm_full()
    lever, err = gb.make_lever(storm, ohlcv)
    lines = ["# Leverage check — the live book with and without the leverage rules\n"]
    if lever is None:
        lines.append(f"lever not built: {err}")
        (out / "leverage_check.md").write_text("\n".join(lines), encoding="utf-8")
        print("\n".join(lines)); return
    w = lever.w.copy()
    w.index = [d.date().isoformat() for d in w.index]
    w = w.reindex(df.index, method="ffill")
    df["v_prev"] = w["v_day"].shift(1).fillna(False).astype(bool)
    df["bear_prev"] = w["bear_on"].shift(1).fillna(False).astype(bool)
    df["bear_start"] = w["bear_start"]
    opened: Dict[str, Any] = {}                                    # name -> (entry date, bought by the initial fill)
    fresh_by_day: Dict[str, int] = {}
    log_by_day: Dict[str, List[Dict[str, Any]]] = {}
    for e in book_on["log"]:
        log_by_day.setdefault(e["date"], []).append(e)
    idx_dates = [d.date().isoformat() for d in lever.w.index]
    for d in df.index:
        for e in log_by_day.get(d, []):
            if e["action"] == "SELL":
                opened.pop(e["ticker"], None)
        for e in log_by_day.get(d, []):
            if e["action"] == "BUY":
                opened[e["ticker"]] = (d, e["detail"].startswith("initial fill"))
        bs = int(w.loc[d, "bear_start"]) if bool(w.loc[d, "bear_on"]) else -1
        fresh_by_day[d] = sum(1 for t, (ent, init_) in opened.items() if not init_ and ent >= idx_dates[bs]) if bs >= 0 else 0
    df["fresh_expected"] = pd.Series(fresh_by_day)
    tol = 2e-6
    v = df[df["v_prev"] & df["r_off"].notna()]
    quiet = df[~df["v_prev"] & ~df["bear_prev"] & df["r_off"].notna()]
    bear = df[df["bear_prev"] & df["r_off"].notna()]
    v_err = float((v["r_on"] - 2.0 * v["r_off"]).abs().max()) if len(v) else 0.0
    q_err = float((quiet["r_on"] - quiet["r_off"]).abs().max()) if len(quiet) else 0.0
    armed = df[w["bear_on"].astype(bool).values]
    n_mis = int((armed["n2x"] != armed["fresh_expected"]).sum()) if len(armed) else 0
    g_bad = int(((df["gross"] > 2.0 * df["exposure"].clip(lower=0) + 1e-6) | (df["gross"] > 2.0 + 1e-6)).sum())
    lines.append(f"Replay {df.index[0]} → {df.index[-1]}: {len(df)} sessions. Final value: without the rules {off['value'].iloc[-1] - 1:+.1%}; with them and no limit per name "
                 f"{on['value'].iloc[-1] - 1:+.1%}; with the {cap:.0%} limit per name (the live setting) {capd['value'].iloc[-1] - 1:+.1%}.\n")
    lines.append("**Arithmetic (no limit per name)**\n")
    lines.append(f"- V-shape window sessions: {len(v)} — largest gap between the levered return and twice the unlevered one: {v_err:.2e} ({'PASS' if v_err <= tol else 'FAIL'})")
    lines.append(f"- sessions outside every window: {len(quiet)} — largest gap between the two returns: {q_err:.2e} ({'PASS' if q_err <= tol else 'FAIL'})")
    lines.append(f"- armed bear-recovery sessions: {len(armed)} — days on which the levered names differ from the names bought on or after the window's first day: {n_mis} ({'PASS' if n_mis == 0 else 'FAIL'})")
    lines.append(f"- days with a gross exposure above 2x, or above twice the book exposure: {g_bad} ({'PASS' if g_bad == 0 else 'FAIL'})")
    if len(bear):
        extra = float((1 + bear["r_on"]).prod() / (1 + bear["r_off"]).prod() - 1)
        lines.append(f"- inside armed bear-recovery windows the rules added {extra:+.1%} ({len(bear)} sessions; gross exposure {bear['gross'].min():.2f}–{bear['gross'].max():.2f}, "
                     f"levered names {int(bear['n2x'].min())}–{int(bear['n2x'].max())}; largest single levered name {on['max_lev_name'].max():.0%} of the book)")
    if len(v):
        lines.append(f"- inside V-shape windows: book {float((1 + v['r_on']).prod() - 1):+.1%} with the rules, {float((1 + v['r_off']).prod() - 1):+.1%} without")
    lines.append(f"\n**With the {cap:.0%} limit per name (the live setting)**\n")
    c_bad = int((capd["max_lev_name"] > cap + 1e-5).sum()) if "max_lev_name" in capd.columns else -1
    c_g = int((capd["gross"] > 2.0 + 1e-6).sum())
    lev_days = capd[capd["gross"] > capd["exposure"].clip(upper=1.0) + 1e-6] if len(capd) else capd
    lines.append(f"- days on which a levered name carried more than {cap:.0%} of the book: {c_bad} ({'PASS' if c_bad == 0 else 'FAIL'}); largest {capd['max_lev_name'].max():.1%}")
    lines.append(f"- days with a gross exposure above 2x: {c_g} ({'PASS' if c_g == 0 else 'FAIL'}); levered days {len(lev_days)}, gross exposure on them {lev_days['gross'].min() if len(lev_days) else 0:.2f}–{lev_days['gross'].max() if len(lev_days) else 0:.2f} "
                 f"(median {lev_days['gross'].median() if len(lev_days) else 0:.2f}), positions {int(lev_days['n'].min()) if len(lev_days) else 0}–{int(lev_days['n'].max()) if len(lev_days) else 0}")
    lines.append("\n## Windows in the replay\n")
    for col, lab in (("v_day", "V-shape"), ("bear_on", "bear recovery, armed")):
        for a_, b_ in gv_spells(lever.w, col):
            if b_.date().isoformat() >= df.index[0] and a_.date().isoformat() <= df.index[-1]:
                lines.append(f"- {lab}: {a_.date()} → {b_.date()}")
    lines.append("\n## Leverage and exposure lines in the log (live setting)\n")
    lines += [f"- {e['date']} **{e['action']}** — {e['detail']}" for e in book_capped["log"] if e["action"] in ("LEVERAGE", "EXPOSURE")][:80]
    df.to_csv(out / "leverage_check.csv")
    capd.to_csv(out / "leverage_check_capped_curve.csv")
    (out / "leverage_check.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines)[:9000])


def gv_spells(w: pd.DataFrame, col: str):
    import gc_leverage as gv  # noqa: PLC0415
    return gv.spells(w, col)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--prices", choices=["yahoo", "cache"], default="yahoo")
    ap.add_argument("--feed", action="store_true")
    ap.add_argument("--compare", default=None)
    ap.add_argument("--variant", default="Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed")
    ap.add_argument("--no-leverage", action="store_true", help="run the book without the leverage rules (GC_LEVERAGE=0)")
    ap.add_argument("--lever-check", action="store_true", help="run the book twice, with and without the leverage rules, and check the "
                    "levered curve day by day against the windows (leverage_check.md)")
    a = ap.parse_args()
    if a.no_leverage:
        gb.LEVERAGE_ON = False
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
          blocks["action_line"] + "\n", blocks["storm_line"] + "\n", (blocks.get("lever_line") or "") + "\n", (blocks.get("lane_line") or "") + "\n",
          blocks["book_line"] + "\n"]
    if blocks.get("warnings"):
        md.append("**Watch:**\n")
        md += [f"- {w}" for w in blocks["warnings"][:16]] + [""]
    md += ["## 5) The book\n", blocks["book_table"] + "\n", "## 6) The list\n", blocks["list_table"] + "\n", "**Candidates:**\n", blocks["cand_table"] + "\n",
           "**Cyclicals lane:**\n", (blocks.get("lane_table") or "_none_") + "\n", "## Log (last 60 entries)\n"]
    md += [f"- {e['date']} **{e['action']}** {e['ticker']} — {e['detail']}" for e in book["log"][-60:]]
    (out / "book.md").write_text("\n".join(md), encoding="utf-8")

    tr = paired_trades(book)
    tr.to_csv(out / "lane_trades.csv", index=False)
    pd.DataFrame(book.get("curve") or []).to_csv(out / "book_curve.csv", index=False)

    if a.lever_check and not a.no_leverage:
        lever_check(out, book, ec, meta, ohlcv, spx, last_close, name_of)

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
        lines.append("## Breaker spells (only a real NASDAQ-100 crash is excused) since 2024\n")
        lines.append(sp[sp["to"].astype(str) >= "2024-01-01"].to_string(index=False) + "\n")
        sh = lane.shock[lane.shock]
        mf = lane.market_fall[lane.market_fall]
        cr = lane.crash[lane.crash]
        n08 = int((lane.us_days.year >= 2008).sum())
        lines.append(f"Sessions since 2008: {n08:,}. Market-fall days by the PCB's S&P test: {len([d for d in mf.index if d.year >= 2008]):,}. "
                     f"Real-crash days (NASDAQ-100 10%+ under its 250-session high, today or yesterday): {len([d for d in cr.index if d.year >= 2008]):,}, "
                     f"of which excused (no storm bear): {len([d for d in sh.index if d.year >= 2008]):,} "
                     f"({len([d for d in sh.index if d.year >= 2008]) / max(n08, 1):.1%} of sessions); since 2025: crash days {len([d for d in cr.index if d.year >= 2025])}, "
                     f"excused {len([d for d in sh.index if d.year >= 2025])}. Storm-bear sessions in the window: {int(lane.bear_prev.sum())} "
                     f"(regime on file: {lane.bear_known}; NASDAQ-100 on file: {lane.crash_known})\n")
        lines.append("## Brands, excuses and PCB exits in the log\n")
        for e in book["log"]:
            if e["action"] in ("BRAND", "EXCUSED", "GRACE", "LAPSE", "BREAKER", "RULE", "LEVERAGE") or (e["action"] == "SELL" and ("PCB" in e["detail"] or "breaker" in e["detail"])) \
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
