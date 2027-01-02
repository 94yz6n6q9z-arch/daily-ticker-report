"""How much room does a cyclical need on the way up?

Raul, 1 Jan 2027 (23:53 MTY): "10% is too shallow … their ATR is likely a lot higher … tolerating lower lows … I would have
thought we tolerate even a 25% drop, at least. But do the numbers and suggest what should be the number."

For every trade of a trade file (ticker, entry, exit, ret, cyclical): on the share's own tape between entry and exit,
  - the deepest pullback from the running highest close, in % and in ATRs (14 sessions),
  - the deepest pullback BEFORE the trade's highest close ("on the way up"),
  - where the exit sat against that highest close,
  - the share's ATR as a share of its price (median over the holding period),
  - what a trailing stop of X% (or k ATRs) under the running high would have realised, with no re-entry.
Tables are aggregates and per-trade statistics; no price history is written.

Usage (Actions, mode=tool):
  python backtest/cyclical_pullbacks.py --trades <csv> --out <dir> [--snapshot 2025-11-21 --tickers STX,INTC,LRCX]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backtest.run_backtest import load_prices  # noqa: E402

STOPS_PCT = (10, 15, 20, 25, 30, 35, 40)
STOPS_ATR = (3, 4, 5, 6, 8, 10)


def frame(px: pd.DataFrame) -> pd.DataFrame:
    d = px[["High", "Low", "Close"]].astype(float).dropna(subset=["Close"]).copy()
    pc = d["Close"].shift(1)
    tr = pd.concat([(d["High"] - d["Low"]), (d["High"] - pc).abs(), (d["Low"] - pc).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14).mean()
    d["sma50"] = d["Close"].rolling(50, min_periods=30).mean()
    d["hi250"] = d["Close"].rolling(250, min_periods=20).max()
    return d


def trade_stats(f: pd.DataFrame, entry: pd.Timestamp, exit_: pd.Timestamp) -> Dict[str, float]:
    w = f.loc[entry:exit_]
    if len(w) < 3:
        return {}
    c = w["Close"].values
    atr = w["atr"].values
    run = np.maximum.accumulate(c)
    dd = c / run - 1.0
    gap_atr = np.where(np.isfinite(atr) & (atr > 0), (run - c) / atr, np.nan)
    ipk = int(np.argmax(c))
    out = {"sessions": len(w), "ret_tape": c[-1] / c[0] - 1.0, "gain_to_peak": c[ipk] / c[0] - 1.0,
           "deepest": float(dd.min()), "deepest_atr": float(np.nanmax(gap_atr)) if np.isfinite(gap_atr).any() else np.nan,
           "before_peak": float(dd[:ipk + 1].min()), "before_peak_atr": float(np.nanmax(gap_atr[:ipk + 1])) if np.isfinite(gap_atr[:ipk + 1]).any() else np.nan,
           "exit_vs_peak": c[-1] / c[ipk] - 1.0, "atr_pct": float(np.nanmedian(atr / c)) if np.isfinite(atr).any() else np.nan,
           "peak_day": w.index[ipk]}
    for x in STOPS_PCT:
        hit = np.flatnonzero(dd <= -x / 100.0)
        out[f"stop{x}_ret"] = (c[hit[0]] / c[0] - 1.0) if len(hit) else out["ret_tape"]
        out[f"stop{x}_hit_before_peak"] = bool(len(hit) and hit[0] < ipk)
        out[f"stop{x}_hit"] = bool(len(hit))
    for k in STOPS_ATR:
        hit = np.flatnonzero(gap_atr >= k)
        out[f"atr{k}_ret"] = (c[hit[0]] / c[0] - 1.0) if len(hit) else out["ret_tape"]
        out[f"atr{k}_hit_before_peak"] = bool(len(hit) and hit[0] < ipk)
        out[f"atr{k}_hit"] = bool(len(hit))
    return out


def pct(x: float, d: int = 0) -> str:
    return "n/a" if not np.isfinite(x) else f"{x * 100:+.{d}f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--snapshot", default=None, help="a date: where the --tickers stood that day against their own high, 50-day and ATR")
    ap.add_argument("--tickers", default="")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(a.trades)
    tr["entry"] = pd.to_datetime(tr["entry"]); tr["exit"] = pd.to_datetime(tr["exit"])
    tr = tr.dropna(subset=["entry", "exit"])
    snap_t = [t for t in a.tickers.split(",") if t]
    names = sorted(set(tr["ticker"]) | set(snap_t))
    raw = load_prices(names, min_rows=60)
    frames = {t: frame(raw[t]) for t in raw}
    rows: List[Dict[str, object]] = []
    for r in tr.itertuples():
        f = frames.get(r.ticker)
        if f is None:
            continue
        st = trade_stats(f, r.entry, r.exit)
        if st:
            rows.append({"ticker": r.ticker, "entry": r.entry.date(), "exit": r.exit.date(), "ret": float(r.ret), "cyclical": bool(r.cyclical),
                         "channel": getattr(r, "channel", None), **st})
    d = pd.DataFrame(rows)
    L: List[str] = [f"# How much room does a cyclical need on the way up? — {Path(a.trades).parent.name}\n",
                    f"{len(d)} trades with prices ({int(d['cyclical'].sum())} cyclical). Pullbacks are measured on each share's own tape, from the highest close since entry. "
                    f"ATR = 14-session average true range.\n"]

    # 1. how volatile
    L.append("## 1. How volatile: ATR as a share of the price (median over the holding period)\n")
    L.append("| Group | Trades | Median ATR | Quartiles | 10% pullback in ATRs | 25% in ATRs |\n|---|---|---|---|---|---|")
    for lab, g in (("Cyclicals", d[d["cyclical"]]), ("All other names", d[~d["cyclical"]])):
        m = g["atr_pct"].median()
        L.append(f"| {lab} | {len(g)} | {m * 100:.1f}% | {g['atr_pct'].quantile(.25) * 100:.1f}% – {g['atr_pct'].quantile(.75) * 100:.1f}% | {0.10 / m:.1f} | {0.25 / m:.1f} |")
    cy = d[d["cyclical"]].copy()

    # 2. pullbacks on the way up, by outcome
    L.append("\n## 2. Cyclical trades: the deepest pullback before the trade's highest close (\"on the way up\")\n")
    L.append("| Outcome of the trade | Trades | Typical (median) | One in four deeper than | One in ten deeper than | Deepest | Median in ATRs |\n|---|---|---|---|---|---|---|")
    for lab, g in (("gained 100% or more", cy[cy["ret"] >= 1.0]), ("gained 50–100%", cy[(cy["ret"] >= 0.5) & (cy["ret"] < 1.0)]),
                   ("gained 0–50%", cy[(cy["ret"] >= 0) & (cy["ret"] < 0.5)]), ("lost", cy[cy["ret"] < 0]), ("all cyclical trades", cy)):
        if len(g):
            b = g["before_peak"]
            L.append(f"| {lab} | {len(g)} | {pct(b.median())} | {pct(b.quantile(.25))} | {pct(b.quantile(.10))} | {pct(b.min())} | {g['before_peak_atr'].median():.1f} |")
    oth = d[~d["cyclical"]]
    L.append("\nFor comparison, all other names: " + "; ".join(
        f"{lab} ({len(g)}): median {pct(g['before_peak'].median())}, one in ten deeper than {pct(g['before_peak'].quantile(.10))}"
        for lab, g in (("gained 100%+", oth[oth["ret"] >= 1.0]), ("gained 50–100%", oth[(oth["ret"] >= 0.5) & (oth["ret"] < 1.0)])) if len(g)) + ".\n")

    # 3. what a stop of X% would have done
    win = cy[cy["ret"] >= 0.5]
    L.append(f"## 3. A stop X% under the share's highest close, no re-entry — the {len(win)} cyclical winners (+50% or more) and all {len(cy)} cyclical trades\n")
    L.append("| Stop | Winners stopped before their peak | Winners' average return (actual " + pct(win["ret_tape"].mean()) + ") | All cyclical trades' average (actual " + pct(cy["ret_tape"].mean()) + ") | Losers' average (actual " + pct(cy[cy['ret'] < 0]['ret_tape'].mean()) + ") |\n|---|---|---|---|---|")
    for x in STOPS_PCT:
        L.append(f"| {x}% | {int(win[f'stop{x}_hit_before_peak'].sum())} of {len(win)} | {pct(win[f'stop{x}_ret'].mean())} | {pct(cy[f'stop{x}_ret'].mean())} | {pct(cy[cy['ret'] < 0][f'stop{x}_ret'].mean())} |")
    for k in STOPS_ATR:
        L.append(f"| {k} ATR | {int(win[f'atr{k}_hit_before_peak'].sum())} of {len(win)} | {pct(win[f'atr{k}_ret'].mean())} | {pct(cy[f'atr{k}_ret'].mean())} | {pct(cy[cy['ret'] < 0][f'atr{k}_ret'].mean())} |")

    # 4. the winners one by one
    L.append("\n## 4. The 25 best cyclical trades: how deep they pulled back on the way up\n")
    L.append("| Share | Bought | Sold | Return | Deepest pullback before its peak | … in ATRs | Sold this far under its peak | ATR |\n|---|---|---|---|---|---|---|---|")
    for r in cy.sort_values("ret", ascending=False).head(25).itertuples():
        L.append(f"| {r.ticker} | {r.entry} | {r.exit} | {pct(r.ret)} | {pct(r.before_peak)} | {r.before_peak_atr:.1f} | {pct(r.exit_vs_peak)} | {r.atr_pct * 100:.1f}% |")

    # 5. snapshot
    if a.snapshot and snap_t:
        day = pd.Timestamp(a.snapshot)
        L.append(f"\n## 5. {day.date()}: where these shares stood\n")
        L.append("| Share | Under its 250-session high | Against its 50-day | ATR | Under its high, in ATRs |\n|---|---|---|---|---|")
        for t in snap_t:
            f = frames.get(t)
            if f is None or not len(f.loc[:day]):
                L.append(f"| {t} | no prices | | | |"); continue
            r = f.loc[:day].iloc[-1]
            L.append(f"| {t} | {pct(r['Close'] / r['hi250'] - 1.0, 1)} | {pct(r['Close'] / r['sma50'] - 1.0, 1)} | {r['atr'] / r['Close'] * 100:.1f}% | {(r['hi250'] - r['Close']) / r['atr']:.1f} |")
    (out / "cyclical_pullbacks.md").write_text("\n".join(L) + "\n")
    keep = ["ticker", "entry", "exit", "ret", "cyclical", "channel", "sessions", "gain_to_peak", "deepest", "deepest_atr", "before_peak", "before_peak_atr", "exit_vs_peak", "atr_pct"]
    d[keep].round(4).to_csv(out / "cyclical_pullbacks_trades.csv", index=False)
    print("\n".join(L))


if __name__ == "__main__":
    main()
