"""Earnings beats: do strong companies that start beating accelerate? (Raul, 1 Jan 2027)

Runs inside the backtest (`run_backtest.py --beats`), on the quarter records and the month-end panel the run has just built, so
it sees exactly the universe and the point-in-time dating of that run. One row per earnings report with an EPS estimate on file:

  beat        EPS surprise >= 5% and, where a revenue estimate is on file, revenue at or above it (gc_score.beat_flags — the
              definition the panel's beat_streak / beat_start columns use)
  state       starts beating (beat now, none at the report before) / 2 in a row / 3+ in a row / stops beating / keeps missing
  strength    the company's growth percentile and list membership at the last month-end before the report (point in time)
  outcomes    the next report (beat again?), year-on-year revenue growth 2 and 4 quarters later against growth at the report
              (acceleration), and the stock against the S&P 500 over the next 3 / 6 / 12 months from the first close after the report

Only aggregated tables are written: no estimate, actual or per-company row leaves the run.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

import gc_score as gs
import gc_selection as sel

STATES = ["starts beating", "2 in a row", "3+ in a row", "stops beating", "keeps missing"]
HORIZ = (("3m", 91), ("6m", 182), ("12m", 365))
CANON_SPEC = "G15.Q75.G67"


def _yoy(pe: List[dt.date], rev: List[Optional[float]]) -> List[Optional[float]]:
    out: List[Optional[float]] = [None] * len(rev)
    for j in range(4, len(rev)):
        a, b = rev[j], rev[j - 4]
        if a is None or b is None or b <= 0 or a <= 0:
            continue
        if not (330 <= (pe[j] - pe[j - 4]).days <= 400):
            continue
        out[j] = a / b - 1.0
    return out


def build_events(quarters: Dict[str, List[Dict[str, Any]]], panel: pd.DataFrame, closes: pd.DataFrame, spx: pd.Series) -> pd.DataFrame:
    core = panel[(panel["status"] == "scored") & (panel["lane"] == "core")].copy()
    S = core[sel.SUBS6].values.astype(float)
    dcodes = pd.factorize(core["date"])[0]
    A = np.isfinite(S)
    S0 = np.where(A, S, 0.0)
    core["g_pct"] = sel._pct(sel.composite(S0, A, sel.GROWTH_W), dcodes)
    core["on_list"] = sel.member_mask(S, dcodes, CANON_SPEC)
    strength = {k: v for k, v in zip(zip(core["ticker"], core["date"]), zip(core["g_pct"], core["on_list"]))}
    month_ends = np.array(sorted(pd.to_datetime(core["date"].unique())), dtype="datetime64[ns]")
    scored_any = set(core["ticker"].unique())
    cal = closes.index.values.astype("datetime64[ns]")
    spx_al = spx.reindex(closes.index).ffill().values.astype(float)
    rows: List[Dict[str, Any]] = []
    for t, qs in quarters.items():
        if t not in closes.columns or t not in scored_any:
            continue
        qs = sorted(qs, key=lambda q: q["period_end"])
        pe = [q["period_end"] for q in qs]
        yoy = _yoy(pe, [q.get("revenue") for q in qs])
        idx = [j for j, q in enumerate(qs) if q.get("eps_actual") is not None and (q.get("report_date") or q.get("avail_date_eps") or q.get("avail_date"))]
        if len(idx) < 3:
            continue
        rep = [qs[j] for j in idx]
        flags = gs.beat_flags(rep)                                   # the panel's definition
        f_eps = gs.beat_flags(rep, rev_min=None)                     # EPS alone
        f_any = gs.beat_flags(rep, eps_min=1e-9, rev_min=None)       # any positive EPS surprise
        px = closes[t].values.astype(float)
        streak = 0
        for k, j in enumerate(idx):
            q = qs[j]
            b = flags[k]
            if b is None:
                streak = 0
                continue
            prev = flags[k - 1] if k >= 1 else None
            streak = streak + 1 if b else 0
            if b:
                state = "starts beating" if prev is False else ("2 in a row" if streak == 2 else ("3+ in a row" if streak >= 3 else None))
            else:
                state = "stops beating" if prev else ("keeps missing" if prev is False else None)
            d = q.get("report_date") or q.get("avail_date_eps") or q.get("avail_date")
            d64 = np.datetime64(d)
            mi = int(np.searchsorted(month_ends, d64, side="left")) - 1          # last month-end strictly before the report
            if mi < 0:
                continue
            st = strength.get((t, pd.Timestamp(month_ends[mi])))
            e, a = q.get("eps_estimate"), q.get("eps_actual")
            s_eps = (a - e) / abs(e)
            re_, ra = q.get("revenue_estimate"), q.get("revenue_actual") or q.get("revenue")
            s_rev = (ra / re_ - 1.0) if (re_ is not None and ra is not None and re_ > 0) else np.nan
            rec = {"ticker": t, "date": pd.Timestamp(d), "year": d.year, "beat": bool(b), "beat_eps": f_eps[k], "beat_any": f_any[k], "state": state, "streak": streak,
                   "s_eps": float(np.clip(s_eps, -0.5, 0.5)), "s_rev": s_rev, "has_rev_est": bool(np.isfinite(s_rev)),
                   "scored": st is not None, "g_pct": st[0] if st is not None else np.nan, "on_list": bool(st[1]) if st is not None else False,
                   "g0": yoy[j] if yoy[j] is not None else np.nan,
                   "g_prev": yoy[j - 1] if (j >= 1 and yoy[j - 1] is not None) else np.nan,
                   "g2": yoy[j + 2] if (j + 2 < len(yoy) and yoy[j + 2] is not None) else np.nan,
                   "g4": yoy[j + 4] if (j + 4 < len(yoy) and yoy[j + 4] is not None) else np.nan,
                   "next_beat": (flags[k + 1] if k + 1 < len(flags) else None)}
            i0 = int(np.searchsorted(cal, d64, side="right"))                    # first close after the report day
            if i0 < len(cal) and np.isfinite(px[i0]) and px[i0] > 0:
                for lab, days in HORIZ:
                    i1 = int(np.searchsorted(cal, d64 + np.timedelta64(days, "D"), side="right")) - 1
                    if i1 > i0 and i1 < len(cal) and np.isfinite(px[i1]) and cal[i1] >= d64 + np.timedelta64(days - 7, "D"):
                        r = px[i1] / px[i0] - 1.0
                        m = spx_al[i1] / spx_al[i0] - 1.0 if (np.isfinite(spx_al[i0]) and spx_al[i0] > 0) else np.nan
                        rec[f"r_{lab}"] = r
                        rec[f"x_{lab}"] = r - m
            rows.append(rec)
    ev = pd.DataFrame(rows)
    if len(ev):
        for c in ("g0", "g_prev", "g2", "g4"):
            ev[c] = ev[c].clip(-0.9, 5.0)
        ev["acc2"] = ev["g2"] - ev["g0"]
        ev["acc4"] = ev["g4"] - ev["g0"]
        ev["next_beat"] = ev["next_beat"].map(lambda v: np.nan if v is None else float(bool(v)))
    return ev


def _group(ev: pd.DataFrame) -> pd.Series:
    g = pd.Series("not scored that month", index=ev.index)
    g[ev["scored"]] = "growth bottom 40%"
    g[ev["scored"] & (ev["g_pct"] >= 40)] = "growth 40–70th pct"
    g[ev["scored"] & (ev["g_pct"] >= 70)] = "growth 70–85th pct"
    g[ev["scored"] & (ev["g_pct"] >= 85)] = "growth top 15%"
    return g


def _tbl(x: pd.DataFrame, by: str, order: List[str]) -> pd.DataFrame:
    rows = []
    for k in order:
        s = x[x[by] == k]
        if len(s) < 15:
            rows.append({by: k, "reports": len(s)})
            continue
        rows.append({by: k, "reports": len(s), "companies": s["ticker"].nunique(),
                     "growth now (median)": s["g0"].median(),
                     "growth +2q − now (median)": s["acc2"].median(), "accelerated after 2q": (s["acc2"].dropna() > 0).mean() if s["acc2"].notna().sum() >= 10 else np.nan,
                     "growth +4q − now (median)": s["acc4"].median(), "accelerated after 4q": (s["acc4"].dropna() > 0).mean() if s["acc4"].notna().sum() >= 10 else np.nan,
                     "beats next report": s["next_beat"].mean(),
                     "vs S&P 3m (mean)": s.get("x_3m", pd.Series(dtype=float)).mean(), "vs S&P 6m (mean)": s.get("x_6m", pd.Series(dtype=float)).mean(),
                     "vs S&P 12m (mean)": s.get("x_12m", pd.Series(dtype=float)).mean(), "vs S&P 12m (median)": s.get("x_12m", pd.Series(dtype=float)).median(),
                     "beat the S&P over 12m": (s["x_12m"].dropna() > 0).mean() if "x_12m" in s and s["x_12m"].notna().sum() >= 10 else np.nan})
    return pd.DataFrame(rows)


def _md(df: pd.DataFrame, pct_cols: Optional[List[str]] = None) -> str:
    if df is None or not len(df):
        return "_no rows_\n"
    pct_cols = pct_cols if pct_cols is not None else [c for c in df.columns if c not in ("reports", "companies") and df[c].dtype.kind == "f"]
    out = ["| " + " | ".join(df.columns) + " |", "|" + "|".join(["---"] + ["---:"] * (len(df.columns) - 1)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if c in pct_cols:
                cells.append("" if pd.isna(v) else f"{v * 100:+.1f}%" if ("−" in c or "vs S&P" in c or "growth" in c) else f"{v * 100:.0f}%")
            elif isinstance(v, (int, np.integer)) or (isinstance(v, float) and float(v).is_integer() and c in ("reports", "companies")):
                cells.append(f"{int(v):,}")
            else:
                cells.append("" if (isinstance(v, float) and pd.isna(v)) else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def run_study(quarters: Dict[str, List[Dict[str, Any]]], panel: pd.DataFrame, closes: pd.DataFrame, spx: pd.Series, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    ev = build_events(quarters, panel, closes, spx)
    if not len(ev):
        print("[beats] no reports with estimates — nothing written")
        return
    ev["group"] = _group(ev)
    ev = ev[ev["date"] >= pd.Timestamp(panel["date"].min())]
    md: List[str] = []
    md.append("# Earnings beats — do strong companies that start beating accelerate?\n")
    md.append(f"_{len(ev):,} earnings reports with an EPS estimate on file, {ev['ticker'].nunique():,} companies, {ev['date'].min().date()} → {ev['date'].max().date()}. "
              "A **beat** = EPS 5% or more above the estimate and, where a revenue estimate is on file, revenue at or above it. "
              "Strength = the company's growth percentile at the month-end before the report. Growth = year-on-year revenue growth of the reported quarter. "
              "Returns run from the first close after the report and are measured against the S&P 500 (price only). Today's index members only: every level is flattered; compare rows, not levels._\n")
    # 1. coverage
    ev["period"] = pd.cut(ev["year"], [0, 2010, 2015, 2020, 2100], labels=["to 2010", "2011–15", "2016–20", "2021–26"])
    cov = ev.groupby("period", observed=True).agg(reports=("beat", "size"), companies=("ticker", "nunique"), with_revenue_estimate=("has_rev_est", "mean"),
                                                    beats=("beat", "mean"), eps_beats_5pct=("beat_eps", lambda s: s.dropna().astype(float).mean()),
                                                    any_positive_eps_surprise=("beat_any", lambda s: s.dropna().astype(float).mean())).reset_index()
    cov.columns = ["period", "reports", "companies", "with a revenue estimate", "beats (our definition)", "EPS 5%+ above", "any positive EPS surprise"]
    md.append("## 1. What is on file\n")
    md.append(_md(cov, ["with a revenue estimate", "beats (our definition)", "EPS 5%+ above", "any positive EPS surprise"]))
    # 2. the hypothesis, by strength
    md.append("\n## 2. By the company's strength and by where it is in a run of beats\n")
    md.append("Read across a block: the same kind of company, five situations at the report. “Starts beating” is Raul's case.\n")
    frames = []
    for gname in ["growth top 15%", "growth 70–85th pct", "growth 40–70th pct", "growth bottom 40%"]:
        t = _tbl(ev[ev["group"] == gname], "state", STATES)
        t.insert(0, "strength", gname)
        frames.append(t)
        md.append(f"\n**{gname}**\n")
        md.append(_md(t.drop(columns=["strength"])))
    lst = _tbl(ev[ev["on_list"]], "state", STATES)
    md.append(f"\n**On the list ({CANON_SPEC}) at the month-end before the report**\n")
    md.append(_md(lst))
    lst.insert(0, "strength", "on the list")
    frames.append(lst)
    allt = pd.concat(frames, ignore_index=True)
    allt.to_csv(out_dir / "beats_by_strength_and_state.csv", index=False)
    # 3. all reports of a strength group: beat vs no beat
    md.append("\n## 3. Beat or no beat at the report, by strength\n")
    rows = []
    for gname in ["growth top 15%", "growth 70–85th pct", "growth 40–70th pct", "growth bottom 40%"]:
        x = ev[ev["group"] == gname].assign(b=lambda d_: np.where(d_["beat"], "beat", "no beat"))
        t = _tbl(x, "b", ["beat", "no beat"])
        t.insert(0, "strength", gname)
        rows.append(t)
    t3 = pd.concat(rows, ignore_index=True)
    md.append(_md(t3))
    t3.to_csv(out_dir / "beats_beat_vs_not.csv", index=False)
    # 4. size of the surprise
    md.append("\n## 4. By the size of the EPS surprise (scored companies)\n")
    x = ev[ev["scored"]].copy()
    x["bucket"] = pd.cut(x["s_eps"], [-1, -0.10, 0.0, 0.05, 0.15, 1], labels=["miss by 10%+", "miss by 0–10%", "beat by 0–5%", "beat by 5–15%", "beat by 15%+"]).astype(str)
    t4 = _tbl(x, "bucket", ["miss by 10%+", "miss by 0–10%", "beat by 0–5%", "beat by 5–15%", "beat by 15%+"])
    md.append(_md(t4))
    t4.to_csv(out_dir / "beats_by_surprise_size.csv", index=False)
    # 5. two halves: is the "starts beating" row stable in time?
    md.append("\n## 5. “Starts beating”, growth top 15%: first half against second half of the window\n")
    s = ev[(ev["group"] == "growth top 15%")]
    mid = s["date"].sort_values().iloc[len(s) // 2] if len(s) else None
    if mid is not None:
        rows = []
        for lab, part in (("first half (to " + str(mid.date()) + ")", s[s["date"] <= mid]), ("second half", s[s["date"] > mid])):
            t = _tbl(part, "state", ["starts beating", "3+ in a row", "keeps missing"])
            t.insert(0, "half", lab)
            rows.append(t)
        t5 = pd.concat(rows, ignore_index=True)
        md.append(_md(t5))
        t5.to_csv(out_dir / "beats_halves.csv", index=False)
    # 6. growth already accelerating at the report?
    md.append("\n## 6. Is the beat telling us more than the growth numbers already do? (growth top 30%)\n")
    s = ev[ev["scored"] & (ev["g_pct"] >= 70)].copy()
    s["case"] = np.where(s["g0"] > s["g_prev"], "growth already accelerating", "growth flat or slowing") + np.where(s["beat"], " · beat", " · no beat")
    s.loc[s["g0"].isna() | s["g_prev"].isna(), "case"] = None
    t6 = _tbl(s.dropna(subset=["case"]), "case", ["growth already accelerating · beat", "growth already accelerating · no beat", "growth flat or slowing · beat", "growth flat or slowing · no beat"])
    md.append(_md(t6))
    t6.to_csv(out_dir / "beats_vs_acceleration.csv", index=False)
    (out_dir / "beats_study.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[beats] {len(ev):,} reports, {ev['ticker'].nunique():,} companies → {out_dir / 'beats_study.md'}")
