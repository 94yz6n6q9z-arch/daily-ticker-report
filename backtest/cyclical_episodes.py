"""The cyclicals, name by name (Raul, 1 Jan 2027): how early the lane got in, whether it was in BEFORE the parabolic phase, how
much of the build-up and of the parabola it kept, how close to the peak it sold, and how reliable the re-entries are.

Reads a lane variant's trade log (cyc_trades_*.csv), the signal windows (cyclical_signals.csv) and the price cache; writes
cyclical_episodes.md / .csv into --results-dir.  Runs in Actions (the workspace holds smoke data).

A parabolic episode starts on the first close at or above `--arm-k` times the 150-day average (the lane's arming rule; the
alternative --arm m126 uses the close as a multiple of its level 126 sessions earlier), runs to its highest close ("the peak"),
and ends on the first close 30% under that running high, or when the close is back within 20% of the 150-day average, or
after 12 months.  Build-up = from the lane's entry to the episode start.
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backtest.run_backtest import _price_path  # noqa: E402


def closes(t: str) -> pd.Series | None:
    p = _price_path(t)
    if not p.exists():
        return None
    d = pd.read_parquet(p)
    c = d["Close"].astype("float64").dropna()
    c.index = pd.to_datetime(c.index)
    return c[~c.index.duplicated()].sort_index()


def episodes(c: pd.Series, arm: str, k: float, start_year: int) -> list[dict]:
    if arm == "x150":
        ratio = c / c.rolling(150).mean()
    elif arm == "pcb":
        # the memory project's brand: 4x in 126 sessions while within 5% of the 3-year high (Raul's definition of parabolic)
        ratio = (c / c.shift(126)).where(c >= 0.95 * c.rolling(756, min_periods=252).max())
    else:
        n = {"m63": 63, "m126": 126, "m252": 252}[arm]
        ratio = c / c.shift(n)
    s150 = c / c.rolling(150).mean()
    out = []
    i = 0
    vals, idx = c.values, c.index
    r = ratio.values
    st = s150.values
    n_ = len(c)
    while i < n_:
        if idx[i].year >= start_year and np.isfinite(r[i]) and r[i] >= k:
            start = i
            run_max, pk = vals[i], i
            j = i + 1
            while j < n_:
                if vals[j] > run_max:
                    run_max, pk = vals[j], j
                if vals[j] <= 0.70 * run_max or (np.isfinite(st[j]) and st[j] <= 1.2) or (j - start) > 252:
                    break
                j += 1
            end = min(j, n_ - 1)
            trough = float(vals[pk: min(pk + 252, n_)].min())
            out.append({"start": idx[start], "start_px": float(vals[start]), "peak": idx[pk], "peak_px": float(run_max),
                        "end": idx[end], "end_px": float(vals[end]), "fall_from_peak_1y": trough / run_max - 1.0,
                        "days_start_to_peak": (idx[pk] - idx[start]).days, "leg": run_max / vals[start] - 1.0})
            i = end + 1
        else:
            i += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--pattern", default="cyc_trades_*SAR_1_8x150d__re_entry*.csv")
    ap.add_argument("--arm", default="x150", choices=["x150", "m63", "m126", "m252", "pcb"])
    ap.add_argument("--arm-k", type=float, default=1.8)
    ap.add_argument("--start-year", type=int, default=2008)
    ap.add_argument("--names", default="", help="comma-separated tickers to restrict the table to (e.g. the memory names)")
    ap.add_argument("--min-leg", type=float, default=0.5)
    args = ap.parse_args()
    rd = ROOT / args.results_dir
    files = sorted(glob.glob(str(rd / args.pattern))) or sorted(glob.glob(str(rd / "cyc_trades_*SAR*.csv")))
    if not files:
        print("no cyc_trades file"); return
    tr = pd.read_csv(files[0], parse_dates=["entry", "exit"])
    tr = tr[tr["cyclical"] == True].copy()     # noqa: E712
    sig = pd.read_csv(rd / "cyclical_signals.csv", parse_dates=["from", "to"]) if (rd / "cyclical_signals.csv").exists() else pd.DataFrame()
    names = sorted(set(tr.ticker) | set(sig.ticker if len(sig) else []))
    if args.names:
        names = [t for t in args.names.split(",") if t]
    print(f"[cyc] {files[0]}: {len(tr)} cyclical trades, {len(names)} names")
    rows = []
    for t in names:
        c = closes(t)
        if c is None or len(c) < 300:
            continue
        eps = episodes(c, args.arm, args.arm_k, args.start_year)
        tt = tr[tr.ticker == t].sort_values("entry")
        up = sig[(sig.ticker == t) & (sig.signal == "upcycle")] if len(sig) else pd.DataFrame()
        brand = (c / c.shift(126) >= 4.0) & (c >= 0.95 * c.rolling(756, min_periods=252).max())
        for e in eps:
            # the lane's position around the episode
            held_at_start = tt[(tt.entry <= e["start"]) & ((tt.exit.isna()) | (tt.exit >= e["start"]))]
            entered_during = tt[(tt.entry > e["start"]) & (tt.entry <= e["end"])]
            gate_open = bool(((up["from"] <= e["start"]) & ((up["to"].isna()) | (up["to"] >= e["start"]))).any()) if len(up) else False
            # when the up-cycle gate first opened ahead of this episode (the latest window starting before the arming day)
            prior = up[up["from"] <= e["start"]].sort_values("from") if len(up) else up
            gate_opened = prior["from"].iloc[-1].date() if len(prior) else None
            bwin = brand[(brand.index >= e["start"] - pd.Timedelta(days=90)) & (brand.index <= e["end"])]
            brand_day = bwin[bwin].index[0].date() if bwin.any() else None
            row = {"ticker": t, "start": e["start"].date(), "start_px": e["start_px"], "peak": e["peak"].date(), "peak_px": e["peak_px"],
                   "leg": e["leg"], "days_start_to_peak": e["days_start_to_peak"], "fall_from_peak_1y": e["fall_from_peak_1y"],
                   "gate_open_at_start": gate_open, "gate_opened": gate_opened, "brand_day": brand_day, "status": "missed", "entry": None, "entry_px": np.nan, "days_in_before_start": np.nan,
                   "buildup_gain": np.nan, "exit": None, "exit_px": np.nan, "exit_vs_peak": np.nan, "days_exit_to_peak": np.nan,
                   "leg_captured": np.nan, "trade_ret": np.nan, "move_entry_to_peak": np.nan, "capture_of_move": np.nan, "exit_channel": None}
            pos = held_at_start.iloc[0] if len(held_at_start) else (entered_during.iloc[0] if len(entered_during) else None)
            if pos is not None:
                en_px = float(c.iloc[c.index.searchsorted(pos.entry, side="right") - 1])
                ex_px = float(c.iloc[c.index.searchsorted(pos.exit, side="right") - 1]) if pd.notna(pos.exit) else float(c.iloc[-1])
                row.update({"status": "in before" if len(held_at_start) else "entered during", "entry": pos.entry.date(), "entry_px": en_px,
                            "days_in_before_start": (e["start"] - pos.entry).days, "buildup_gain": e["start_px"] / en_px - 1.0,
                            "exit": (pos.exit.date() if pd.notna(pos.exit) else "open"), "exit_px": ex_px, "exit_vs_peak": ex_px / e["peak_px"] - 1.0,
                            "days_exit_to_peak": ((e["peak"] - pos.exit).days if pd.notna(pos.exit) else np.nan),
                            "leg_captured": ((ex_px - e["start_px"]) / (e["peak_px"] - e["start_px"])) if e["peak_px"] > e["start_px"] else np.nan,
                            "trade_ret": float(pos.ret), "move_entry_to_peak": e["peak_px"] / en_px - 1.0,
                            "capture_of_move": (ex_px / en_px - 1.0) / (e["peak_px"] / en_px - 1.0) if e["peak_px"] > en_px else np.nan,
                            "exit_channel": pos.get("channel")})
            rows.append(row)
    ep = pd.DataFrame(rows)
    if not len(ep):
        print("no episodes"); return
    ep.to_csv(rd / "cyclical_episodes.csv", index=False)
    big = ep[ep.leg >= args.min_leg]          # a real parabola: +50% or more from the arming day to the peak
    inb = big[big.status == "in before"]
    dur = big[big.status == "entered during"]
    mis = big[big.status == "missed"]
    md = [f"# Cyclicals, episode by episode ({Path(files[0]).name}; parabolic = {'close >= ' + str(args.arm_k) + 'x the 150-day average' if args.arm == 'x150' else ('the PCB brand: 4x in 126 sessions within 5% of the 3-year high' if args.arm == 'pcb' else 'close >= ' + str(args.arm_k) + 'x its level ' + args.arm[1:] + ' sessions earlier')})\n",
          f"{len(ep)} episodes on {ep.ticker.nunique()} names since {args.start_year}; {len(big)} with a leg of +50% or more from the arming day "
          f"(median leg {big.leg.median() * 100:+.0f}%, median {big.days_start_to_peak.median():.0f} days from arming to peak, median fall from the peak within a year {big.fall_from_peak_1y.median() * 100:.0f}%).\n",
          f"**Were we in before the parabola?** In before: {len(inb)} ({len(inb) / max(1, len(big)) * 100:.0f}%), entered during: {len(dur)}, missed: {len(mis)} "
          f"(up-cycle gate open at the start in {int(mis.gate_open_at_start.sum())} of the missed).\n"]
    if len(inb):
        md.append(f"**For the episodes we were in before:** median {inb.days_in_before_start.median():.0f} days in before the arming day, build-up gain to that day "
                  f"{inb.buildup_gain.median() * 100:+.0f}% (median), share of the parabolic leg kept {inb.leg_captured.median() * 100:.0f}% (median), "
                  f"exit {inb.exit_vs_peak.median() * 100:.0f}% from the peak (median; worst {inb.exit_vs_peak.min() * 100:.0f}%), "
                  f"capture of the whole move from entry to peak {inb.capture_of_move.median() * 100:.0f}% (median), median trade {inb.trade_ret.median() * 100:+.0f}%.\n")
    if len(dur):
        md.append(f"**Entered during the parabola:** {len(dur)} episodes, median entry {(dur.entry_px / dur.peak_px - 1).median() * 100:.0f}% below the peak, median trade {dur.trade_ret.median() * 100:+.0f}%.\n")
    md.append("| Ticker | Armed | Peak (date) | Leg | Days to peak | Fall 1y | Gate open | Status | Entry (date, px) | Days in before | Build-up | Exit (date, px) | Exit vs peak | Leg kept | Trade | Exit via |")
    md.append("|---|---|---|---:|---:|---:|---|---|---|---:|---:|---|---:|---:|---:|---|")
    f0 = lambda v: "" if pd.isna(v) else f"{v * 100:.0f}%"       # noqa: E731
    fs = lambda v: "" if pd.isna(v) else f"{v * 100:+.0f}%"      # noqa: E731
    fd = lambda v: "" if pd.isna(v) else f"{v:.0f}"              # noqa: E731
    for _, x in big.sort_values(["start"]).iterrows():
        md.append(f"| {x.ticker} | {x.start} | {x.peak_px:.2f} ({x.peak}) | {fs(x.leg)} | {x.days_start_to_peak} | {f0(x.fall_from_peak_1y)} | {'yes' if x.gate_open_at_start else 'no'} | {x.status} | "
                  f"{(str(x.entry) + ', ' + format(x.entry_px, '.2f')) if x.entry else ''} | {fd(x.days_in_before_start)} | {fs(x.buildup_gain)} | "
                  f"{(str(x.exit) + ', ' + format(x.exit_px, '.2f')) if x.exit else ''} | {f0(x.exit_vs_peak)} | {f0(x.leg_captured)} | {fs(x.trade_ret)} | {x.exit_channel or ''} |")
    if args.names:
        md.append("\n**Early detection, name by name:** when the up-cycle gate opened, when the lane bought, when the price went parabolic (1.8× the 150-day) and when it met the PCB brand (4× in 6 months near the 3-year high).\n")
        md.append("| Ticker | Gate opened | Lane entry (px) | Parabolic (1.8×150d) | PCB brand (4×/6m) | Months entry → parabolic | Peak (date) | Exit (px) | Exit vs peak | Trade |")
        md.append("|---|---|---|---|---|---:|---|---|---:|---:|")
        for _, x in big.sort_values(["ticker", "start"]).iterrows():
            months = "" if pd.isna(x.days_in_before_start) else f"{x.days_in_before_start / 30.4:.1f}"
            md.append(f"| {x.ticker} | {x.gate_opened or '—'} | {(str(x.entry) + ' (' + format(x.entry_px, '.2f') + ')') if x.entry else '— (' + x.status + ')'} | {x.start} | {x.brand_day or '—'} | {months} | "
                      f"{x.peak_px:.2f} ({x.peak}) | {(str(x.exit) + ' (' + format(x.exit_px, '.2f') + ')') if x.exit else ''} | {f0(x.exit_vs_peak)} | {fs(x.trade_ret)} |")
    # build-up (non-parabolic) cyclical trades and the re-entries
    para_t = set(zip(big.ticker, big.entry.astype(str)))
    ramp = tr[~tr.apply(lambda r: (r.ticker, str(r.entry.date())) in para_t, axis=1)]
    md.append(f"\n**Build-up trades (cyclical trades that never reached a parabola):** {len(ramp)}, win rate {(ramp.ret > 0).mean() * 100:.0f}%, "
              f"average {ramp.ret.mean() * 100:+.0f}%, median {ramp.ret.median() * 100:+.0f}%, median {ramp.days.median():.0f} days.\n")
    if "entry_channel" in tr.columns:
        re = tr[tr.entry_channel.astype(str) == "re-entry (new high)"]
        md.append(f"**Re-entries on a new high (the name had been sold by the parabolic stop, then closed above its pre-exit high):** {len(re)} trades, "
                  f"win rate {(re.ret > 0).mean() * 100:.0f}%, average {re.ret.mean() * 100:+.0f}%, median {re.ret.median() * 100:+.0f}%, "
                  f"{int((re.ret >= 0.3).sum())} made +30% or more, {int((re.ret <= -0.15).sum())} lost 15% or more.\n")
        if len(re):
            md.append("| Ticker | Entry | Exit | Days | Return | Exit via |\n|---|---|---|---:|---:|---|")
            for _, x in re.sort_values("entry").iterrows():
                md.append(f"| {x.ticker} | {x.entry.date()} | {'open' if pd.isna(x.exit) else x.exit.date()} | {x.days} | {x.ret * 100:+.0f}% | {x.channel if isinstance(x.channel, str) else ''} |")
    (rd / "cyclical_episodes.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
