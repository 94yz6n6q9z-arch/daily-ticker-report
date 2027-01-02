"""Earnings beats, second look: the jump on the day against the drift afterwards (Raul, 1 Jan 2027, 21:43 MTY).

"When they beat expectations, normally they tend to go up. … But they might be only in the US. They might be only for one time.
Have a look." The first study (beats_study.py) measured every return from the first close AFTER the report, i.e. it left the
announcement jump out. This one separates the two things a beat does to a price:

  reaction    last close before the report day -> first close after it (covers reports before the open and after the close)
  drift       from that first close after the report: +1 / +3 / +6 / +12 months — the part a rule that buys after the news can earn

and cuts both by the size of the surprise, by where the company is in a run of beats (first, second, third or later), by listing
region (US listings against home listings abroad), by period, and — where FMP's dated rating actions are on file (US names, from
2012) — by what the analysts did in the ten days after the report (upgrade, nothing, downgrade).

Two yardsticks for every return: against the S&P 500 (price only, dollars), and against the average report of the same region in
the same calendar quarter ("vs peers that quarter"), which takes out the market, the currency and the fact that today's index
members beat the index on average.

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

CANON_SPEC = "G15.Q75.G67"
DRIFT = (("1m", 30), ("3m", 91), ("6m", 182), ("12m", 365))
BUCKETS = ["miss by 10%+", "miss by 0–10%", "beat by 0–5%", "beat by 5–15%", "beat by 15%+"]
STATES = ["first beat", "second in a row", "third or later", "stops beating", "keeps missing"]

_REGION = {"T": "Japan", "KS": "Korea and Taiwan", "KQ": "Korea and Taiwan", "TW": "Korea and Taiwan", "TWO": "Korea and Taiwan",
           "HK": "Hong Kong and China", "SS": "Hong Kong and China", "SZ": "Hong Kong and China", "NS": "India", "BO": "India",
           "L": "Europe", "PA": "Europe", "DE": "Europe", "F": "Europe", "AS": "Europe", "MI": "Europe", "MC": "Europe", "SW": "Europe", "ST": "Europe",
           "CO": "Europe", "HE": "Europe", "OL": "Europe", "BR": "Europe", "LS": "Europe", "VI": "Europe", "IR": "Europe",
           "TO": "Canada and Australia", "V": "Canada and Australia", "NE": "Canada and Australia", "AX": "Canada and Australia", "NZ": "Canada and Australia"}
REGIONS = ["US listings", "Europe", "Japan", "Korea and Taiwan", "Hong Kong and China", "Canada and Australia", "India", "Other emerging markets"]


def region_of(ticker: str) -> str:
    if "." not in ticker:
        return "US listings"
    suf = ticker.rsplit(".", 1)[1].upper()
    if len(suf) == 1 and suf in ("A", "B", "C"):                 # a US share class (BRK.B), not an exchange
        return "US listings"
    return _REGION.get(suf, "Other emerging markets")


def _grade_days(rec: Optional[Dict[str, Any]]) -> Optional[pd.DataFrame]:
    if not rec:
        return None
    g = pd.DataFrame([r for r in (rec.get("grades") or []) if isinstance(r, dict)])
    if not len(g) or "date" not in g or "action" not in g:
        return None
    g["date"] = pd.to_datetime(g["date"], errors="coerce")
    g = g.dropna(subset=["date"]).sort_values("date")
    act = g["action"].astype(str).str.lower()
    g["up"] = act.eq("upgrade").astype(int)
    g["down"] = act.eq("downgrade").astype(int)
    return g[["date", "up", "down"]] if len(g) else None


def build_events(quarters: Dict[str, List[Dict[str, Any]]], panel: pd.DataFrame, closes: pd.DataFrame, spx: pd.Series,
                 rev_raw: Optional[Dict[str, Dict[str, Any]]] = None, sym_of: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    core = panel[(panel["status"] == "scored") & (panel["lane"] == "core")].copy()
    S = core[sel.SUBS6].values.astype(float)
    dcodes = pd.factorize(core["date"])[0]
    A = np.isfinite(S)
    core["g_pct"] = sel._pct(sel.composite(np.where(A, S, 0.0), A, sel.GROWTH_W), dcodes)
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
        idx = [j for j, q in enumerate(qs) if q.get("eps_actual") is not None and q.get("eps_estimate") is not None and q.get("report_date")]
        if len(idx) < 3:
            continue
        rep = [qs[j] for j in idx]
        flags = gs.beat_flags(rep)
        px = closes[t].values.astype(float)
        grades = _grade_days((rev_raw or {}).get((sym_of or {}).get(t, t))) if rev_raw else None
        g_first = grades["date"].min() if grades is not None else None
        reg = region_of(t)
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
                state = "first beat" if prev is False else ("second in a row" if streak == 2 else ("third or later" if streak >= 3 else None))
            else:
                state = "stops beating" if prev else ("keeps missing" if prev is False else None)
            d = q["report_date"]
            d64 = np.datetime64(d)
            mi = int(np.searchsorted(month_ends, d64, side="left")) - 1
            if mi < 0:
                continue
            st = strength.get((t, pd.Timestamp(month_ends[mi])))
            if st is None:
                continue
            e, a = q["eps_estimate"], q["eps_actual"]
            if e is None or a is None or abs(e) < 1e-9:
                continue
            i_post = int(np.searchsorted(cal, d64, side="right"))                # first close after the report day
            i_pre = int(np.searchsorted(cal, d64, side="left")) - 1              # last close before the report day
            if i_pre < 0 or i_post >= len(cal) or not (np.isfinite(px[i_pre]) and np.isfinite(px[i_post]) and px[i_pre] > 0 and px[i_post] > 0):
                continue
            if (cal[i_post] - cal[i_pre]) > np.timedelta64(7, "D"):              # a gap in the tape around the report: skip
                continue
            mk = lambda i1, i0: (spx_al[i1] / spx_al[i0] - 1.0) if (np.isfinite(spx_al[i0]) and np.isfinite(spx_al[i1]) and spx_al[i0] > 0) else np.nan
            rec = {"ticker": t, "region": reg, "date": pd.Timestamp(d), "q": f"{d.year}Q{(d.month - 1) // 3 + 1}", "year": d.year, "beat": bool(b), "state": state, "streak": streak,
                   "s_eps": float(np.clip((a - e) / abs(e), -0.5, 0.5)), "g_pct": float(st[0]), "on_list": bool(st[1]),
                   "react": px[i_post] / px[i_pre] - 1.0 - mk(i_post, i_pre)}
            for lab, days in DRIFT:
                i1 = int(np.searchsorted(cal, d64 + np.timedelta64(days, "D"), side="right")) - 1
                if i1 > i_post and np.isfinite(px[i1]) and cal[i1] >= d64 + np.timedelta64(days - 7, "D"):
                    rec[f"d_{lab}"] = px[i1] / px[i_post] - 1.0 - mk(i1, i_post)
            if grades is not None and g_first is not None and pd.Timestamp(d) >= g_first + pd.Timedelta(days=30):
                w = grades[(grades["date"] > pd.Timestamp(d)) & (grades["date"] <= pd.Timestamp(d) + pd.Timedelta(days=10))]
                net = int(w["up"].sum() - w["down"].sum())
                rec["analysts"] = "upgrade" if net > 0 else ("downgrade" if net < 0 else "no rating change")
                i10 = int(np.searchsorted(cal, d64 + np.timedelta64(10, "D"), side="right"))     # first close after the ten days
                if i10 < len(cal) and np.isfinite(px[i10]) and px[i10] > 0:
                    rec["r10"] = px[i10] / px[i_pre] - 1.0 - mk(i10, i_pre)                       # what the price had done by then
                    for lab, days in (("3m", 91), ("6m", 182)):
                        i1 = int(np.searchsorted(cal, d64 + np.timedelta64(10 + days, "D"), side="right")) - 1
                        if i1 > i10 and np.isfinite(px[i1]) and cal[i1] >= d64 + np.timedelta64(10 + days - 7, "D"):
                            rec[f"a_{lab}"] = px[i1] / px[i10] - 1.0 - mk(i1, i10)
            rows.append(rec)
    ev = pd.DataFrame(rows)
    if not len(ev):
        return ev
    for c in [c for c in ev.columns if c in ("react", "r10") or c.startswith(("d_", "a_"))]:
        ev[c] = ev[c].clip(-0.9, 5.0)
    ev["bucket"] = pd.cut(ev["s_eps"], [-1, -0.10, 0.0, 0.05, 0.15, 1], labels=BUCKETS).astype(str)
    # against the average report of the same region in the same calendar quarter
    for c in [c for c in ev.columns if c == "react" or c.startswith(("d_", "a_"))]:
        ev[c + "_p"] = ev[c] - ev.groupby(["region", "q"])[c].transform("mean")
    return ev


def _row(s: pd.DataFrame, extra: Optional[Dict[str, Any]] = None, analysts: bool = False) -> Dict[str, Any]:
    r: Dict[str, Any] = dict(extra or {})
    r["reports"] = len(s)
    r["companies"] = s["ticker"].nunique() if len(s) else 0
    if len(s) < 25:
        return r
    r["reaction vs S&P (mean)"] = s["react"].mean()
    r["reaction vs S&P (median)"] = s["react"].median()
    r["up on the day"] = (s["react"] > 0).mean()
    for lab, _ in DRIFT:
        c = f"d_{lab}"
        if c in s:
            r[f"drift {lab} vs S&P (mean)"] = s[c].mean()
    for lab in ("1m", "3m", "6m", "12m"):
        c = f"d_{lab}_p"
        if c in s:
            r[f"drift {lab} vs peers (mean)"] = s[c].mean()
    if "d_3m_p" in s and s["d_3m_p"].notna().sum() >= 25:
        x = s["d_3m_p"].dropna()
        r["drift 3m vs peers (median)"] = x.median()
        r["drift 3m vs peers: share above zero"] = (x > 0).mean()
        r["drift 3m vs peers: standard error"] = x.std(ddof=1) / np.sqrt(len(x))
    if analysts:
        for c, lab in (("r10", "price by day 10 vs S&P (mean)"), ("a_3m", "next 3m vs S&P (mean)"), ("a_6m", "next 6m vs S&P (mean)"),
                       ("a_3m_p", "next 3m vs peers (mean)"), ("a_6m_p", "next 6m vs peers (mean)")):
            if c in s:
                r[lab] = s[c].mean()
    return r


def _md(df: pd.DataFrame) -> str:
    if df is None or not len(df):
        return "_no rows_\n"
    out = ["| " + " | ".join(df.columns) + " |", "|" + "|".join(["---"] * len(df.columns)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if isinstance(v, str):
                cells.append(v)
            elif v is None or (isinstance(v, float) and pd.isna(v)):
                cells.append("")
            elif c in ("reports", "companies"):
                cells.append(f"{int(v):,}")
            elif c in ("up on the day", "drift 3m vs peers: share above zero"):
                cells.append(f"{v * 100:.0f}%")
            elif "standard error" in c:
                cells.append(f"{v * 100:.2f}%")
            else:
                cells.append(f"{v * 100:+.1f}%")
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def run_study(quarters: Dict[str, List[Dict[str, Any]]], panel: pd.DataFrame, closes: pd.DataFrame, spx: pd.Series, out_dir: Path,
              rev_raw: Optional[Dict[str, Dict[str, Any]]] = None, sym_of: Optional[Dict[str, str]] = None) -> None:
    out_dir = Path(out_dir)
    ev = build_events(quarters, panel, closes, spx, rev_raw, sym_of)
    if not len(ev):
        print("[beats-reaction] no reports with estimates and report dates — nothing written")
        return
    ev = ev[ev["date"] >= pd.Timestamp(panel["date"].min())]
    md: List[str] = ["# Earnings beats — the jump on the day and the drift afterwards\n"]
    md.append(f"_{len(ev):,} earnings reports with an EPS estimate and a report date on file, {ev['ticker'].nunique():,} scored companies, "
              f"{ev['date'].min().date()} → {ev['date'].max().date()}. **Reaction** = last close before the report day to the first close after it. "
              "**Drift** = from that first close after the report. “vs S&P” = against the S&P 500 in dollars, price only. "
              "“vs peers” = against the average report of the same listing region in the same calendar quarter. "
              "Today's index members only, so levels against the S&P are flattered; read the rows against each other, and the peers columns first. "
              "Standard errors treat reports as independent; they cluster by quarter, so the true errors are larger._\n")

    def table(frame: pd.DataFrame, by: str, order: List[str], fname: str, title: str, note: str = "", analysts: bool = False, extra: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
        rows = [_row(frame[frame[by] == k], {**(extra or {}), by: k}, analysts) for k in order]
        t = pd.DataFrame(rows)
        md.append(f"\n## {title}\n")
        if note:
            md.append(note + "\n")
        md.append(_md(t))
        t.to_csv(out_dir / fname, index=False)
        return t

    us = ev[ev["region"] == "US listings"]
    table(ev, "bucket", BUCKETS, "reaction_by_surprise_all.csv", "1. By the size of the EPS surprise — every scored company")
    table(ev[ev["g_pct"] >= 85], "bucket", BUCKETS, "reaction_by_surprise_top_growth.csv", "2. By the size of the EPS surprise — growth top 15% (the rule's pond)")
    table(ev[ev["on_list"]], "bucket", BUCKETS, "reaction_by_surprise_on_list.csv", f"3. By the size of the EPS surprise — names on the list ({CANON_SPEC}) at the month-end before the report")
    # one time or every time
    table(ev, "state", STATES, "reaction_by_run.csv", "4. One time or every time — where the report sits in a run of beats (every scored company)",
          "A beat = EPS 5%+ above the estimate with revenue at or above its own estimate.")
    table(ev[ev["g_pct"] >= 85], "state", STATES, "reaction_by_run_top_growth.csv", "5. The same, growth top 15%")
    # regions
    frames = []
    md.append("\n## 6. Only in the US? — by listing region\n")
    md.append("Each region: all its reports split into big beats (EPS 15%+ above), other beats (0–15%) and misses. US listings include foreign companies' ADRs.\n")
    ev["size3"] = np.where(ev["s_eps"] >= 0.15, "beat by 15%+", np.where(ev["s_eps"] >= 0.0, "beat by 0–15%", "miss"))
    for reg in REGIONS:
        x = ev[ev["region"] == reg]
        if len(x) < 100:
            continue
        rows = [_row(x[x["size3"] == k], {"region": reg, "surprise": k}) for k in ("beat by 15%+", "beat by 0–15%", "miss")]
        frames.append(pd.DataFrame(rows))
    if frames:
        t6 = pd.concat(frames, ignore_index=True)
        md.append(_md(t6))
        t6.to_csv(out_dir / "reaction_by_region.csv", index=False)
    # periods
    frames = []
    md.append("\n## 7. Stable in time? — big beats against misses, by period\n")
    ev["period"] = pd.cut(ev["year"], [0, 2013, 2019, 2100], labels=["to 2013", "2014–19", "2020–26"]).astype(str)
    for scope, x0 in (("every scored company", ev), ("growth top 15%", ev[ev["g_pct"] >= 85])):
        for per in ("to 2013", "2014–19", "2020–26"):
            x = x0[x0["period"] == per]
            for k in ("beat by 15%+", "miss"):
                frames.append(_row(x[x["size3"] == k], {"scope": scope, "period": per, "surprise": k}))
    t7 = pd.DataFrame(frames)
    md.append(_md(t7))
    t7.to_csv(out_dir / "reaction_by_period.csv", index=False)
    # the reaction itself as the signal: did the market like it?
    md.append("\n## 8. Did the market like the report? — drift by the size of the reaction (growth top 15%)\n")
    md.append("The reaction is the market's own verdict on the report, estimate or no estimate. Reports sorted by it.\n")
    x = ev[ev["g_pct"] >= 85].copy()
    x["rx"] = pd.cut(x["react"], [-9, -0.08, -0.03, 0.03, 0.08, 9], labels=["fell 8%+", "fell 3–8%", "within ±3%", "rose 3–8%", "rose 8%+"]).astype(str)
    table(x, "rx", ["fell 8%+", "fell 3–8%", "within ±3%", "rose 3–8%", "rose 8%+"], "drift_by_reaction_top_growth.csv", "8b. table")
    x = ev.copy()
    x["rx"] = pd.cut(x["react"], [-9, -0.08, -0.03, 0.03, 0.08, 9], labels=["fell 8%+", "fell 3–8%", "within ±3%", "rose 3–8%", "rose 8%+"]).astype(str)
    table(x, "rx", ["fell 8%+", "fell 3–8%", "within ±3%", "rose 3–8%", "rose 8%+"], "drift_by_reaction_all.csv", "8c. The same, every scored company")
    # beat and reaction together
    md.append("\n## 9. Beat and reaction together (every scored company)\n")
    x = ev.copy()
    x["case"] = np.where(x["s_eps"] >= 0.05, "beat 5%+", "no beat") + np.where(x["react"] >= 0.03, " · stock rose 3%+", np.where(x["react"] <= -0.03, " · stock fell 3%+", " · stock flat"))
    order9 = [a + b for a in ("beat 5%+", "no beat") for b in (" · stock rose 3%+", " · stock flat", " · stock fell 3%+")]
    table(x, "case", order9, "beat_and_reaction.csv", "9b. table")
    # analysts
    if "analysts" in ev.columns and ev["analysts"].notna().sum() >= 200:
        a = ev[ev["analysts"].notna()].copy()
        md.append("\n## 10. Beat, then the analysts — rating actions in the ten days after the report (names with FMP rating history)\n")
        md.append(f"{len(a):,} reports of {a['ticker'].nunique():,} companies from {a['date'].min().date()}. “Price by day 10” runs from the close before the report; “next 3m / 6m” from the first close after the ten days.\n")
        a["case"] = np.where(a["s_eps"] >= 0.05, "beat 5%+", "no beat") + " · " + a["analysts"]
        order10 = [x_ + " · " + y_ for x_ in ("beat 5%+", "no beat") for y_ in ("upgrade", "no rating change", "downgrade")]
        rows = [_row(a[a["case"] == k], {"case": k}, analysts=True) for k in order10]
        t10 = pd.DataFrame(rows)
        keep = [c for c in t10.columns if c in ("case", "reports", "companies", "reaction vs S&P (mean)", "price by day 10 vs S&P (mean)", "next 3m vs S&P (mean)", "next 6m vs S&P (mean)", "next 3m vs peers (mean)", "next 6m vs peers (mean)")]
        t10 = t10[keep]
        md.append(_md(t10))
        t10.to_csv(out_dir / "beat_then_analysts.csv", index=False)
    (out_dir / "beats_reaction.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[beats-reaction] {len(ev):,} reports, {ev['ticker'].nunique():,} companies, regions {ev['region'].value_counts().to_dict()} → {out_dir / 'beats_reaction.md'}")
