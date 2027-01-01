"""Can the legends be named ex ante? (Raul, 31 Dec 2026, 22:45 MTY)

"I am okay weathering −40% if I know these are legends. The question is: can I identify that they are legends ex ante,
with a good level of accuracy? 5 to 10 stocks max, storm breaker only, let them run. And can we identify the exit?"

At every month-end, each candidate definition of "legend" ranks the scored universe on what was known that day and names
its top N. Three things are measured, all out of sample in time (the label is the *next* three years):
  1. Precision — how many of the names picked went on to compound ≥ 30% a year over the following 3 years, against the
     base rate of the same universe on the same dates (the universe is today's names, so every absolute rate is inflated
     by survivorship; the comparison with the base rate is the fair test).
  2. The sleeve — hold the list (enter at rank ≤ N, stay while rank ≤ exit rank), equal weight at each month-end,
     storm breaker only (the NDX storm-warning exposure), also without it and with the storm's 2× windows: CAGR, max DD,
     turnover, who was on the list when (the eyeball test), and how much of Raul's hindsight legends' runs it held.
  3. The exit — what the names did in the 12 months after the list dropped them (exits we would regret), and a
     "dethroned" exit (growth below the universe median for two quarters, or 2-year relative strength collapsed) against
     the plain rank exit.

  python backtest/legend_exante.py --results-dir backtest/results_2007
Needs backtest/cache/panel.parquet, the price cache and the storm regime file. Outputs legend_exante.md + csv files.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backtest"))
from legend_sleeve import LEGENDS, REGIME, load_close, stats, stock_breaker  # noqa: E402

LEGEND_CAGR = 0.30          # Raul: "+40% upside" as the reward for −40% drawdowns; a 3-year run at 30%+ is the label
SNAP_DATES = ["2009-12-31", "2011-06-30", "2012-12-31", "2014-06-30", "2015-12-31", "2017-06-30", "2018-12-31",
              "2020-06-30", "2021-12-31", "2023-06-30", "2024-12-31", "2026-11-30"]


# ----------------------------------------------------------------------------------------------------------------------
# features
# ----------------------------------------------------------------------------------------------------------------------
def prepare(p: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Scored rows with within-date percentile features and forward labels (from the panel's month-end closes)."""
    p = p.copy()
    p["date"] = pd.to_datetime(p["date"])
    px = p.pivot_table(index="date", columns="ticker", values="close", aggfunc="first").sort_index()
    f36 = (px.shift(-36) / px) ** (1 / 3) - 1.0
    f12 = px.shift(-12) / px - 1.0
    f60 = (px.shift(-60) / px) ** (1 / 5) - 1.0
    sc = p[p["status"] == "scored"].copy()
    sc["size_log_rev"] = np.log10(sc["ttm_revenue"].where(sc["ttm_revenue"] > 0))
    grp = sc.groupby(["date", "sector"])
    for c in ("g_ttm", "g_3y", "gm_ttm", "roic"):
        sc[f"{c}_vs_sector"] = sc[c] - grp[c].transform("median")
    by_date = sc.groupby("date")
    for c in ("ret504", "mom12_1", "g_3y", "g_ttm", "g_q", "growth_level", "growth_durability", "g_ttm_vs_sector", "g_3y_vs_sector",
              "gp_growth", "dual4", "sue4", "accel", "size_log_rev", "gm_ttm", "gm_ttm_vs_sector", "roic", "roic_vs_sector", "cash_conv"):
        if c in sc.columns:
            sc[f"{c}_pct"] = by_date[c].rank(pct=True)
    lookup = lambda f: [f.at[d, t] if (d in f.index and t in f.columns) else np.nan for d, t in zip(sc["date"], sc["ticker"])]  # noqa: E731
    sc["fwd36"] = lookup(f36)
    sc["fwd12"] = lookup(f12)
    sc["fwd60"] = lookup(f60)
    return sc, px


def _mean_pct(sc: pd.DataFrame, cols: List[str], min_n: int = 2) -> pd.Series:
    m = sc[[f"{c}_pct" for c in cols]]
    s = m.mean(axis=1)
    s[m.notna().sum(axis=1) < min_n] = np.nan
    return s


def persistence(sc: pd.DataFrame, score: pd.Series, q: float, months: int) -> pd.Series:
    """True where the name's score percentile has been ≥ q at each of the last `months` month-ends (proven, not a flash)."""
    pct = score.groupby(sc["date"]).rank(pct=True)
    w = _wide(sc, pct)
    ok = (w >= q).astype(float).where(w.notna())
    run = ok.rolling(months, min_periods=months).min()
    return pd.Series([run.at[d, t] if (d in run.index and t in run.columns) else np.nan for d, t in zip(sc["date"], sc["ticker"])], index=sc.index) >= 1.0


def definitions(sc: pd.DataFrame) -> Dict[str, Tuple[pd.Series, Optional[pd.Series]]]:
    """Each candidate definition of a legend: (score, entry gate). The score ranks the universe (higher = more legend-like) and
    decides entries and the rank exit; the gate (None = all) must hold on the day a name enters — it never forces an exit."""
    d: Dict[str, Tuple[pd.Series, Optional[pd.Series]]] = {}
    rsg = _mean_pct(sc, ["ret504", "g_3y", "g_ttm"])
    dom = _mean_pct(sc, ["ret504", "g_3y", "g_ttm_vs_sector", "gp_growth", "dual4"], min_n=3)
    d["2-year relative strength"] = (sc["ret504_pct"], None)
    d["RS + growth (3y, TTM)"] = (rsg, None)
    d["durable growth (8q share ≥15%, 3y CAGR)"] = (_mean_pct(sc, ["growth_durability", "g_3y"]), None)
    d["dominance: RS + growth vs peers + GP growth + beats (no margin)"] = (dom, None)
    d["dominance + margin & ROIC vs peers"] = (_mean_pct(sc, ["ret504", "g_3y", "g_ttm_vs_sector", "gp_growth", "dual4", "gm_ttm_vs_sector", "roic_vs_sector"], min_n=4), None)
    d["growth at scale (top-half revenue, then RS + growth)"] = (rsg, sc["size_log_rev_pct"] >= 0.5)
    d["already doubled in 2y and still growing 20%+ (ranked by growth)"] = (_mean_pct(sc, ["g_3y", "g_ttm"]), (sc["ret504"] >= 1.0) & (sc["g_ttm"] >= 0.20))
    d["dominance, proven 12 months in the top fifth"] = (dom, persistence(sc, dom, 0.8, 12))
    d["RS + growth, proven 12 months in the top fifth"] = (rsg, persistence(sc, rsg, 0.8, 12))
    d["dominance, proven 24 months in the top quarter"] = (dom, persistence(sc, dom, 0.75, 24))
    d["fundamental momentum: beats + SUE + acceleration + growth"] = (_mean_pct(sc, ["dual4", "sue4", "accel", "g_ttm"], min_n=3), None)
    return d


# ----------------------------------------------------------------------------------------------------------------------
# selection with hysteresis
# ----------------------------------------------------------------------------------------------------------------------
def _wide(sc: pd.DataFrame, v: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({"date": sc["date"], "ticker": sc["ticker"], "v": v}).pivot_table(index="date", columns="ticker", values="v", aggfunc="first").sort_index()


def select(sc: pd.DataFrame, score: pd.Series, n: int, exit_rank: int, gate: Optional[pd.Series] = None,
           dethrone: Optional[pd.Series] = None) -> pd.DataFrame:
    """Membership (date × ticker, bool): enter at rank ≤ n (and the gate true), stay while rank ≤ exit_rank, scored and not dethroned."""
    w = _wide(sc, score)
    rank = w.rank(axis=1, ascending=False, method="first")
    g = _wide(sc, gate.astype(float)).reindex_like(w).fillna(0.0) >= 1.0 if gate is not None else None
    deth = _wide(sc, dethrone.astype(float)).reindex_like(w).fillna(0.0) >= 1.0 if dethrone is not None else None
    held: set = set()
    rows = []
    for d in w.index:
        r = rank.loc[d]
        dd = deth.loc[d] if deth is not None else None
        stay = {t for t in held if (r.get(t, np.nan) <= exit_rank) and not (dd is not None and bool(dd.get(t, False)))}
        cand = r[r <= n].index
        if g is not None:
            gg = g.loc[d]
            cand = [t for t in cand if bool(gg.get(t, False))]
        enter = set(cand) - stay
        if dd is not None:
            enter = {t for t in enter if not bool(dd.get(t, False))}
        held = stay | enter
        rows.append(pd.Series({t: True for t in held}, name=d))
    mem = pd.DataFrame(rows).reindex(columns=w.columns).fillna(False).astype(bool)
    mem.index = w.index
    return mem


def spells(mem: pd.DataFrame) -> pd.DataFrame:
    out = []
    for t in mem.columns:
        m = mem[t].values
        dates = mem.index
        i = 0
        while i < len(m):
            if m[i]:
                j = i
                while j + 1 < len(m) and m[j + 1]:
                    j += 1
                out.append({"ticker": t, "entry": dates[i], "exit": dates[j] if j + 1 < len(m) else pd.NaT, "months": j - i + 1})
                i = j + 1
            else:
                i += 1
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------------------------------------------
# the sleeve, daily
# ----------------------------------------------------------------------------------------------------------------------
def daily_returns(tickers: List[str]) -> pd.DataFrame:
    cols = {}
    for t in tickers:
        c = load_close(t)
        if len(c):
            cols[t] = c
    px = pd.DataFrame(cols).sort_index()
    px = px[px.index.dayofweek < 5]
    return px


def simulate(mem: pd.DataFrame, px: pd.DataFrame, expo: pd.Series, stock_mask: Optional[pd.DataFrame] = None) -> pd.Series:
    """Month-end list → equal weight from the next trading day, weights drift within the month, reset at the next month-end.
    expo = market exposure (storm breaker: 1 / 0.5 / 0, or up to 2 in the leverage windows), applied with a one-day lag.
    stock_mask = per-name 1/0 (a stock-level breaker), one-day lag, applied to that name's weight (its share goes to cash)."""
    ret = px.pct_change()
    days = ret.index
    out = pd.Series(0.0, index=days)
    me = list(mem.index)
    for k, d in enumerate(me):
        members = [t for t in mem.columns[mem.loc[d].values] if t in px.columns]
        nxt = me[k + 1] if k + 1 < len(me) else days[-1] + pd.Timedelta(days=1)
        window = days[(days > d) & (days <= nxt)]
        if not len(window) or not members:
            continue
        r = ret.loc[window, members].fillna(0.0).values
        on = stock_mask.reindex(index=window, columns=members).fillna(1.0).values if stock_mask is not None else None
        w = np.ones(len(members)) / len(members)
        pr = np.zeros(len(window))
        for i in range(len(window)):
            rr = r[i]
            pr[i] = float(np.sum(w * (on[i] if on is not None else 1.0) * rr))
            w = w * (1 + rr)
            s = w.sum()
            w = w / s if s > 0 else w
        out.loc[window] = pr
    e = expo.reindex(days).ffill().fillna(1.0).shift(1).fillna(1.0)
    return out * e


def turnover(mem: pd.DataFrame) -> Dict[str, float]:
    sp = spells(mem)
    yrs = (mem.index[-1] - mem.index[0]).days / 365.25
    return {"names ever": int(mem.any().sum()), "avg held": float(mem.sum(axis=1).mean()), "entries / year": len(sp) / yrs if yrs else np.nan,
            "median spell (months)": float(sp["months"].median()) if len(sp) else np.nan, "spells ≥ 24 months": int((sp["months"] >= 24).sum())}


# ----------------------------------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default=str(ROOT / "backtest" / "cache" / "panel.parquet"))
    ap.add_argument("--results-dir", default=str(ROOT / "backtest" / "results_2007"))
    ap.add_argument("--n", default="5,8,10")
    args = ap.parse_args()
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = pd.read_parquet(args.panel)
    sc, px_m = prepare(p)
    dates = sorted(sc["date"].unique())
    reg = pd.read_csv(REGIME, parse_dates=["date"]).set_index("date").sort_index()
    lev = pd.to_numeric(reg["lev"], errors="coerce")
    storm, storm2, none = lev.clip(0, 1), lev.clip(0, 2), pd.Series(1.0, index=lev.index)
    ndx = pd.to_numeric(reg["ndx"], errors="coerce").dropna()
    defs = definitions(sc)
    ns = [int(x) for x in args.n.split(",")]
    md = ["# Can the legends be named ex ante? — every definition tried, top N at each month-end, judged on the next three years\n",
          f"Universe: the scored names (today's universe — survivorship inflates every absolute rate; the base rate is the fair yardstick). "
          f"Legend window = forward 3-year CAGR ≥ {LEGEND_CAGR:.0%} from the month-end. Rows with a 3-year forward window: "
          f"{int(sc['fwd36'].notna().sum()):,} of {len(sc):,}; base rate {float((sc['fwd36'] >= LEGEND_CAGR).mean()):.1%} "
          f"(≥ 20%: {float((sc['fwd36'] >= 0.20).mean()):.1%}; ≤ 0: {float((sc['fwd36'] <= 0).mean()):.1%}); median forward 3y CAGR "
          f"{float(sc['fwd36'].median()):.1%}.\n"]

    # 1. precision ---------------------------------------------------------------------------------------------------
    prec_rows = []
    for name, (score, gate) in defs.items():
        w = _wide(sc, score.where(gate) if gate is not None else score)
        rank = w.rank(axis=1, ascending=False, method="first")
        rk = pd.Series([rank.at[d, t] if (d in rank.index and t in rank.columns) else np.nan for d, t in zip(sc["date"], sc["ticker"])], index=sc.index)
        for n in ns:
            pick = sc[(rk <= n) & sc["fwd36"].notna()]
            same_dates = sc[sc["date"].isin(pick["date"].unique()) & sc["fwd36"].notna()]
            if len(pick) < 50:
                continue
            prec_rows.append({"definition": name, "N": n, "picks (name × month)": len(pick), "months": pick["date"].nunique(),
                              "legend rate (fwd 3y ≥ 30%)": float((pick["fwd36"] >= LEGEND_CAGR).mean()), "base rate same dates": float((same_dates["fwd36"] >= LEGEND_CAGR).mean()),
                              "≥ 20%": float((pick["fwd36"] >= 0.20).mean()), "base ≥ 20%": float((same_dates["fwd36"] >= 0.20).mean()),
                              "duds (fwd 3y ≤ 0)": float((pick["fwd36"] <= 0).mean()), "base duds": float((same_dates["fwd36"] <= 0).mean()),
                              "median fwd 3y CAGR": float(pick["fwd36"].median()), "base median": float(same_dates["fwd36"].median()),
                              "median fwd 12M": float(pick["fwd12"].median()), "base fwd 12M": float(same_dates["fwd12"].median()),
                              "mean fwd 3y CAGR": float(pick["fwd36"].mean()), "base mean": float(same_dates["fwd36"].mean())})
    prec = pd.DataFrame(prec_rows)
    prec.to_csv(out / "legend_exante_precision.csv", index=False)
    md.append("## 1. Precision — of the names each definition picked, how many were legends over the next 3 years\n")
    md.append("| Definition | N | Picks | Legend rate | Base rate | ≥ 20% | Base | Duds (≤ 0) | Base | Median fwd 3y CAGR | Base | Median fwd 12M | Base |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, x in prec.sort_values(["N", "legend rate (fwd 3y ≥ 30%)"], ascending=[True, False]).iterrows():
        md.append(f"| {x['definition']} | {x['N']} | {x['picks (name × month)']:,} | **{x['legend rate (fwd 3y ≥ 30%)']:.0%}** | {x['base rate same dates']:.0%} | {x['≥ 20%']:.0%} | {x['base ≥ 20%']:.0%} | "
                  f"{x['duds (fwd 3y ≤ 0)']:.0%} | {x['base duds']:.0%} | {x['median fwd 3y CAGR']:+.1%} | {x['base median']:+.1%} | {x['median fwd 12M']:+.1%} | {x['base fwd 12M']:+.1%} |")

    # 2. sleeves -------------------------------------------------------------------------------------------------------
    md.append("\n## 2. The sleeve — hold the list, storm breaker only\n")
    md.append("Enter at rank ≤ N, stay while rank ≤ 3N (so the list does not churn monthly), equal weight at each month-end, daily. "
              "'storm' = the NDX storm-warning exposure (1 / 0.5 / 0); '2×' = its leverage windows as well (up to 2×). "
              "Baseline: the whole scored universe equal weight under the same storm breaker (the survivorship-inflated 'market').\n")
    all_names = sorted(sc["ticker"].unique())
    px_d = daily_returns(all_names)
    px_d = px_d.loc[pd.Timestamp(dates[0]) - pd.Timedelta(days=5):]
    ew_mem = pd.DataFrame(True, index=pd.DatetimeIndex(dates), columns=all_names)
    scored_by_date = sc.groupby("date")["ticker"].apply(set)
    for d in ew_mem.index:
        s = scored_by_date.get(d, set())
        ew_mem.loc[d] = [t in s for t in all_names]
    base_curves = {"universe EW, storm": simulate(ew_mem, px_d, storm), "universe EW, no breaker": simulate(ew_mem, px_d, none)}
    ndx_r = ndx.pct_change().reindex(px_d.index).fillna(0.0)
    sleeve_rows, curves, rosters, spell_rows, recall_rows = [], {}, [], [], []
    for k, v in base_curves.items():
        st = stats(v.loc[pd.Timestamp(dates[0]):])
        sleeve_rows.append({"definition": k, "N": "", "exit": "", "breaker": "", **st})
        curves[k] = v
    st = stats(ndx_r.loc[pd.Timestamp(dates[0]):])
    sleeve_rows.append({"definition": "NASDAQ-100 buy & hold", "N": "", "exit": "", "breaker": "", **st})
    st = stats((ndx_r * storm.reindex(ndx_r.index).ffill().fillna(1.0).shift(1).fillna(1.0)).loc[pd.Timestamp(dates[0]):])
    sleeve_rows.append({"definition": "NASDAQ-100, storm breaker", "N": "", "exit": "", "breaker": "", **st})
    sb40 = None
    legends_df = pd.DataFrame(LEGENDS, columns=["ticker", "start", "end"])
    def _ret(t, a, b):
        try:
            return float(px_m.at[b, t] / px_m.at[a, t] - 1.0)
        except Exception:  # noqa: BLE001
            return np.nan

    def _fwd12(t: str, b) -> float:
        if pd.isna(b) or t not in px_m.columns:
            return np.nan
        s_ = px_m[t].loc[b:]
        if len(s_) <= 12 or pd.isna(s_.iloc[0]):
            return np.nan
        return float(s_.iloc[12] / s_.iloc[0] - 1.0)

    for name, (score, gate) in defs.items():
        for n in ns:
            for exit_mult, exit_label in ((3, "rank > 3N"),):
                mem = select(sc, score, n, n * exit_mult, gate)
                if not mem.any().any():
                    continue
                tv = turnover(mem)
                for brk_label, ex in (("storm", storm), ("none", none), ("storm + 2× windows", storm2)):
                    key = f"{name} | top {n} | {exit_label} | {brk_label}"
                    r = simulate(mem, px_d, ex)
                    st = stats(r.loc[pd.Timestamp(dates[0]):])
                    sleeve_rows.append({"definition": name, "N": n, "exit": exit_label, "breaker": brk_label, **st, **tv})
                    if brk_label == "storm":
                        curves[key] = r
                # stock breaker −40% on top of storm (Raul's tolerance), N = 8 only to keep it light
                if n == 8:
                    if sb40 is None:
                        sb40 = pd.DataFrame({t: stock_breaker(px_d[t].dropna(), -0.40).reindex(px_d.index).shift(1) for t in px_d.columns})
                    r = simulate(mem, px_d, storm, sb40)
                    st = stats(r.loc[pd.Timestamp(dates[0]):])
                    sleeve_rows.append({"definition": name, "N": n, "exit": exit_label, "breaker": "storm + stock breaker −40%", **st, **tv})
                # rosters, spells and recall for the N = 8 list
                if n == 8:
                    for d in SNAP_DATES:
                        dd = pd.Timestamp(d)
                        if dd in mem.index:
                            rosters.append({"definition": name, "date": d, "list": ", ".join(sorted(mem.columns[mem.loc[dd].values]))})
                    sp = spells(mem)
                    sp["definition"] = name
                    sp["spell return"] = [_ret(t, a, b if pd.notna(b) else px_m.index[-1]) for t, a, b in zip(sp["ticker"], sp["entry"], sp["exit"])]
                    sp["fwd 12M after exit"] = [_fwd12(t, b) for t, b in zip(sp["ticker"], sp["exit"])]
                    sp["NDX 12M after exit"] = [float(ndx.asof(b + pd.Timedelta(days=365)) / ndx.asof(b) - 1.0) if pd.notna(b) and b + pd.Timedelta(days=365) <= ndx.index[-1] else np.nan for b in sp["exit"]]
                    spell_rows.append(sp)
                    for _, L in legends_df.iterrows():
                        if L["ticker"] not in mem.columns:
                            continue
                        win = mem.loc[L["start"]:L["end"], L["ticker"]]
                        if not len(win):
                            continue
                        first = win[win].index.min() if win.any() else pd.NaT
                        recall_rows.append({"definition": name, "legend": f"{L['ticker']} {L['start'][:4]}–{L['end'][:4]}", "months in window": int(len(win)),
                                            "months on list": int(win.sum()), "share": float(win.mean()), "first on list": first,
                                            "spells": "; ".join(f"{a:%Y-%m}→{(b if pd.notna(b) else pd.Timestamp(L['end'])):%Y-%m}" for a, b in
                                                                zip(spells(win.to_frame())["entry"], spells(win.to_frame())["exit"])) if win.any() else ""})
    sl = pd.DataFrame(sleeve_rows)
    sl.to_csv(out / "legend_exante_sleeves.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "legend_exante_curves.csv")
    md.append("| Definition | N | Breaker | CAGR | Max DD | Names ever | Avg held | Entries / yr | Median spell (m) | Spells ≥ 24 m |\n|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for _, x in sl.iterrows():
        nm = lambda v, f: ("" if (v is None or (isinstance(v, float) and np.isnan(v)) or v == "") else f.format(v))  # noqa: E731
        md.append(f"| {x['definition']} | {x['N']} | {x['breaker']} | {x['CAGR']:.1%} | {x['MaxDD']:.0%} | {nm(x.get('names ever'), '{:.0f}')} | {nm(x.get('avg held'), '{:.1f}')} | "
                  f"{nm(x.get('entries / year'), '{:.1f}')} | {nm(x.get('median spell (months)'), '{:.0f}')} | {nm(x.get('spells ≥ 24 months'), '{:.0f}')} |")
    ro = pd.DataFrame(rosters)
    ro.to_csv(out / "legend_exante_rosters.csv", index=False)
    md.append("\n## 3. Who was on each top-8 list, when (the eyeball test)\n")
    for name in defs:
        sub = ro[ro["definition"] == name]
        if not len(sub):
            continue
        md.append(f"**{name}**\n")
        for _, x in sub.iterrows():
            md.append(f"- {x['date'][:7]}: {x['list']}")
        md.append("")
    sp_all = pd.concat(spell_rows, ignore_index=True) if spell_rows else pd.DataFrame()
    if len(sp_all):
        sp_all.to_csv(out / "legend_exante_spells.csv", index=False)
        md.append("\n## 4. The exit — what the names did after the top-8 list dropped them\n")
        md.append("| Definition | Exits | Median spell return | Median 12M after exit | NDX 12M after exit | Exits followed by +30% in 12M | by −20% in 12M |\n|---|---:|---:|---:|---:|---:|---:|")
        for name, g in sp_all.groupby("definition", sort=False):
            ex = g[g["exit"].notna() & g["fwd 12M after exit"].notna()]
            if not len(ex):
                continue
            md.append(f"| {name} | {len(ex)} | {g['spell return'].median():+.0%} | {ex['fwd 12M after exit'].median():+.1%} | {ex['NDX 12M after exit'].median():+.1%} | "
                      f"{(ex['fwd 12M after exit'] >= 0.30).mean():.0%} | {(ex['fwd 12M after exit'] <= -0.20).mean():.0%} |")
    rc = pd.DataFrame(recall_rows)
    if len(rc):
        rc.to_csv(out / "legend_exante_recall.csv", index=False)
        md.append("\n## 5. Recall — how much of Raul's hindsight legends' runs each top-8 list actually held\n")
        piv = rc.pivot_table(index="legend", columns="definition", values="share", aggfunc="first")
        cols = list(piv.columns)
        md.append("| Legend | " + " | ".join(f"{c[:28]}" for c in cols) + " |\n|---|" + "---:|" * len(cols))
        for leg, row in piv.iterrows():
            md.append(f"| {leg} | " + " | ".join(f"{v:.0%}" if pd.notna(v) else "" for v in row.values) + " |")
        md.append("\nFirst month on the list and the spells (dominance, no margin; proven-12-month variant):\n")
        for name in ("dominance: RS + growth vs peers + GP growth + beats (no margin)", "dominance, proven 12 months in the top fifth"):
            sub = rc[rc["definition"] == name]
            if len(sub):
                md.append(f"**{name}**\n")
                for _, x in sub.iterrows():
                    md.append(f"- {x['legend']}: {x['share']:.0%} of the window; first {x['first on list'] if pd.notna(x['first on list']) else '—'}; {x['spells']}")
                md.append("")

    # 6. dethroned exit on the best list ---------------------------------------------------------------------------------
    md.append("\n## 6. A 'dethroned' exit instead of the rank exit (top-8 lists)\n")
    md.append("Dethroned = revenue growth (TTM) below the universe median at six consecutive month-ends (two quarterly prints), or the 2-year relative "
              "strength below the 30th percentile. Out on either; back in only at rank ≤ N again. Storm breaker on.\n")
    g_pct = _wide(sc, sc["g_ttm_pct"])
    low6 = (g_pct < 0.5).astype(float).where(g_pct.notna()).rolling(6, min_periods=6).min() >= 1.0
    rs_low = _wide(sc, sc["ret504_pct"]) < 0.30
    deth_flag = (low6.reindex_like(g_pct).fillna(False) | rs_low.reindex_like(g_pct).fillna(False))
    deth_series = pd.Series([bool(deth_flag.at[d, t]) if (d in deth_flag.index and t in deth_flag.columns) else False for d, t in zip(sc["date"], sc["ticker"])], index=sc.index)
    md.append("| Definition | Exit | CAGR | Max DD | Names ever | Avg held | Entries / yr | Median spell (m) |\n|---|---|---:|---:|---:|---:|---:|---:|")
    deth_rows = []
    for name, (score, gate) in defs.items():
        for exit_label, exit_rank, deth in (("rank > 3N", 24, None), ("rank > 5N", 40, None), ("dethroned only (rank never)", 10 ** 6, deth_series), ("rank > 3N or dethroned", 24, deth_series)):
            mem = select(sc, score, 8, exit_rank, gate, deth)
            if not mem.any().any():
                continue
            r = simulate(mem, px_d, storm)
            st = stats(r.loc[pd.Timestamp(dates[0]):])
            tv = turnover(mem)
            deth_rows.append({"definition": name, "exit": exit_label, **st, **tv})
            md.append(f"| {name} | {exit_label} | {st['CAGR']:.1%} | {st['MaxDD']:.0%} | {tv['names ever']} | {tv['avg held']:.1f} | {tv['entries / year']:.1f} | {tv['median spell (months)']:.0f} |")
    pd.DataFrame(deth_rows).to_csv(out / "legend_exante_exits.csv", index=False)

    # 7. case files: the legends as the data saw them, month by month ---------------------------------------------------
    md.append("\n## 7. Case files — the legends as the data saw them (dominance rank, growth percentile, 2-year RS percentile)\n")
    md.append("For each hindsight legend: the months it was on the top-8 dominance list (no margin), the dates the 'dethroned' flag first came on in "
              "each episode (growth below the universe median for two quarterly prints, or 2-year RS under the 30th percentile), and what the stock "
              "did over the following 12 months — the NFLX-2018 question: does the data see the king losing the crown, and when.\n")
    dom_score = defs["dominance: RS + growth vs peers + GP growth + beats (no margin)"][0]
    dom_rank = _wide(sc, dom_score).rank(axis=1, ascending=False, method="first")
    mem_dom = select(sc, dom_score, 8, 24)
    case_rows = []
    for t in sorted({x[0] for x in LEGENDS}):
        if t not in dom_rank.columns:
            continue
        seq = pd.DataFrame({"rank": dom_rank[t], "g_pct": g_pct[t] if t in g_pct.columns else np.nan, "rs_pct": _wide(sc, sc["ret504_pct"])[t] if t in g_pct.columns else np.nan,
                            "on_list": mem_dom[t] if t in mem_dom.columns else False, "deth": deth_flag[t] if t in deth_flag.columns else False})
        seq["close"] = px_m[t].reindex(seq.index) if t in px_m.columns else np.nan
        seq["fwd12"] = seq["close"].shift(-12) / seq["close"] - 1.0
        seq["dd_from_high"] = seq["close"] / seq["close"].cummax() - 1.0
        seq.to_csv(out / f"legend_case_{t}.csv")
        # dethroned episodes: first month on after ≥ 1 month off
        on = seq["deth"].fillna(False).astype(bool)
        starts = seq.index[on & ~on.shift(1, fill_value=False)]
        for d in starts:
            x = seq.loc[d]
            case_rows.append({"ticker": t, "event": "dethroned", "date": d, "rank": x["rank"], "growth pct": x["g_pct"], "RS pct": x["rs_pct"],
                              "drawdown from high at the time": x["dd_from_high"], "next 12M": x["fwd12"]})
        sp = spells(mem_dom[[t]]) if t in mem_dom.columns else pd.DataFrame()
        for _, r in sp.iterrows():
            case_rows.append({"ticker": t, "event": "on the top-8 list", "date": r["entry"], "exit": r["exit"], "months": r["months"],
                              "spell return": _ret(t, r["entry"], r["exit"] if pd.notna(r["exit"]) else px_m.index[-1]), "next 12M": _fwd12(t, r["exit"])})
    cases = pd.DataFrame(case_rows).sort_values(["ticker", "date"]) if case_rows else pd.DataFrame()
    if len(cases):
        cases.to_csv(out / "legend_exante_cases.csv", index=False)
        for t, g in cases.groupby("ticker"):
            lines = []
            for _, x in g.iterrows():
                if x["event"] == "dethroned":
                    lines.append(f"dethroned {x['date']:%Y-%m} (rank {x['rank']:.0f}, growth pct {x['growth pct']:.2f}, RS pct {x['RS pct']:.2f}, {x['drawdown from high at the time']:+.0%} from its high) → next 12M {x['next 12M']:+.0%}"
                                 if pd.notna(x["next 12M"]) else f"dethroned {x['date']:%Y-%m} (rank {x['rank']:.0f}, {x['drawdown from high at the time']:+.0%} from its high)")
                else:
                    ex = f"{x['exit']:%Y-%m}" if pd.notna(x["exit"]) else "open"
                    lines.append(f"on list {x['date']:%Y-%m}→{ex} ({x['months']:.0f} m, {x['spell return']:+.0%}" + (f"; next 12M after exit {x['next 12M']:+.0%})" if pd.notna(x["next 12M"]) else ")"))
            md.append(f"- **{t}**: " + "; ".join(lines))
    (out / "legend_exante.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
