"""How far from the peak did the parabolic stop sell? (Raul, 1 Jan 2027)

For every trade a cyclicals-lane variant closed through its parabolic stop (channel == "parabolic" in cyc_trades_*.csv), read the
stock's closes around the exit and report: the exit close, the highest close in the 6 and 9 months after the exit and when it came,
the exit as a share of that peak, the fall from that peak within the following year, and what holding to +3 / +6 months would have
given.  Writes parabolic_exits.md / .csv into --results-dir.  Runs in Actions on the price cache (the workspace holds smoke data).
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--pattern", default="cyc_trades_*SAR_1_8x___cap_max_4__25.csv", help="glob inside results-dir; first match is used")
    args = ap.parse_args()
    rd = ROOT / args.results_dir
    files = sorted(glob.glob(str(rd / args.pattern)))
    if not files:
        files = sorted(glob.glob(str(rd / "cyc_trades_*SAR_1_8x*.csv")))
    if not files:
        print("no cyc_trades file found"); return
    f = files[0]
    tr = pd.read_csv(f, parse_dates=["entry", "exit"])
    pe = tr[tr.get("channel", pd.Series(dtype=object)).astype(str) == "parabolic"].copy()
    print(f"[parabolic] {f}: {len(pe)} parabolic exits")
    rows = []
    for _, r in pe.iterrows():
        c = closes(r["ticker"])
        if c is None or pd.isna(r["exit"]):
            continue
        ex_i = c.index.searchsorted(r["exit"], side="right") - 1
        en_i = c.index.searchsorted(r["entry"], side="right") - 1
        if ex_i < 0 or en_i < 0:
            continue
        ex_px = float(c.iloc[ex_i])
        run_peak = float(c.iloc[en_i:ex_i + 1].max())
        after6 = c.iloc[ex_i + 1: ex_i + 1 + 126]
        after9 = c.iloc[ex_i + 1: ex_i + 1 + 189]
        pk9 = float(after9.max()) if len(after9) else np.nan
        pk9_day = after9.idxmax() if len(after9) else pd.NaT
        pk6 = float(after6.max()) if len(after6) else np.nan
        later_peak = max(run_peak, pk9 if np.isfinite(pk9) else run_peak)
        # the fall from the later peak within a year of it
        if pd.notna(pk9_day) and pk9 >= run_peak:
            pk_i = c.index.get_loc(pk9_day)
        else:
            pk_i = int(c.iloc[en_i:ex_i + 1].values.argmax()) + en_i
        tail = c.iloc[pk_i: pk_i + 252]
        fall = float(tail.min() / c.iloc[pk_i] - 1.0) if len(tail) else np.nan
        h3 = float(c.iloc[min(ex_i + 63, len(c) - 1)] / ex_px - 1.0) if ex_i + 1 < len(c) else np.nan
        h6 = float(c.iloc[min(ex_i + 126, len(c) - 1)] / ex_px - 1.0) if ex_i + 1 < len(c) else np.nan
        rows.append({"ticker": r["ticker"], "entry": r["entry"].date(), "exit": r["exit"].date(), "trade_ret": r["ret"], "exit_px": ex_px,
                     "peak_before_exit": run_peak, "exit_vs_peak_before": ex_px / run_peak - 1.0,
                     "peak_9m_after": pk9, "peak_9m_day": (pk9_day.date() if pd.notna(pk9_day) else None),
                     "exit_vs_later_peak": ex_px / later_peak - 1.0, "days_exit_to_peak": ((pk9_day - r["exit"]).days if pd.notna(pk9_day) and pk9 > run_peak else 0),
                     "more_upside_after_exit": (pk9 / ex_px - 1.0) if np.isfinite(pk9) else np.nan,
                     "fall_from_peak_within_1y": fall, "hold_3m_more": h3, "hold_6m_more": h6})
    out = pd.DataFrame(rows)
    if not len(out):
        print("nothing to report"); return
    out.to_csv(rd / "parabolic_exits.csv", index=False)
    md = [f"# Parabolic exits — how far from the peak ({Path(f).name})\n",
          f"{len(out)} exits. Exit vs the highest close of the run up to the exit: median {out.exit_vs_peak_before.median() * 100:.0f}% "
          f"(the stop gave back that much from the running high). Exit vs the eventual peak (the higher of the run's high and the highest close in the 9 months after): "
          f"median {out.exit_vs_later_peak.median() * 100:.0f}%, worst {out.exit_vs_later_peak.min() * 100:.0f}%. "
          f"Further upside after the exit before the peak: median {out.more_upside_after_exit.median() * 100:+.0f}%, in {int((out.days_exit_to_peak > 0).sum())} of {len(out)} cases, "
          f"median {int(out.days_exit_to_peak[out.days_exit_to_peak > 0].median()) if (out.days_exit_to_peak > 0).any() else 0} days later. "
          f"Fall from that peak within a year: median {out.fall_from_peak_within_1y.median() * 100:.0f}%. "
          f"Holding 3 / 6 more months after the exit: median {out.hold_3m_more.median() * 100:+.0f}% / {out.hold_6m_more.median() * 100:+.0f}%.\n",
          "| Ticker | Entry | Exit | Trade | Exit vs run high | Eventual peak (day) | Exit vs eventual peak | More upside after exit | Days to peak | Fall from peak, 1y | +3m hold | +6m hold |",
          "|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for _, x in out.sort_values("exit").iterrows():
        md.append(f"| {x.ticker} | {x.entry} | {x.exit} | {x.trade_ret * 100:+.0f}% | {x.exit_vs_peak_before * 100:.0f}% | "
                  f"{x.peak_9m_after:.2f} ({x.peak_9m_day}) | {x.exit_vs_later_peak * 100:.0f}% | {x.more_upside_after_exit * 100:+.0f}% | {x.days_exit_to_peak:.0f} | "
                  f"{x.fall_from_peak_within_1y * 100:.0f}% | {x.hold_3m_more * 100:+.0f}% | {x.hold_6m_more * 100:+.0f}% |")
    (rd / "parabolic_exits.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
