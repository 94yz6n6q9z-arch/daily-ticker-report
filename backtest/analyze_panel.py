#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
backtest/analyze_panel.py — second-stage analysis on the point-in-time panel
==========================================================================

Reads backtest/cache/panel.parquet (written by run_backtest.py) and answers:

  A. ACTIONS   Which entry trigger works — Breakout, Pullback-buy, Ignition, Confirmed-trend
               entry — as an event study and as event-driven "follow the email" portfolios
               (enter on the trigger, hold through Base/Confirmed, exit on a rule), with
               per-trade win rates.
  B. WEIGHTS   A sweep over the Compounder Score weights: the current vector, structured
               alternatives and random Dirichlet vectors.  North Star = CAGR, hit rate and
               max drawdown of "top decile ∩ buy state", with a walk-forward check (best on
               half A, tested on half B).
  C. EXCLUSIONS What the banks / insurers / REITs / energy / utilities / commodity names would
               have added or cost had they been scored (score_pct_nx = same score, exclusions off).
  D. BREAKER   Raul's Tape Circuit Breaker (TCB-lite, gc_score.tcb_levels) as a position exit
               and as a market-regime filter, against our Caution/Exit states.
  E. COVERAGE  Names with fundamentals / scored / in the top decile, by year.

Usage: python backtest/analyze_panel.py [--panel backtest/cache/panel.parquet]
                                        [--results-dir backtest/results] [--n-sweep 300] [--seed 7]
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gc_score as gs  # noqa: E402
import selection  # noqa: E402  (backtest/selection.py)

SUBS = ["growth_level", "growth_durability", "profitability", "returns_on_capital", "earnings_quality", "balance_sheet"]
CURRENT_W = np.array([gs.WEIGHTS[k] for k in SUBS], dtype=float)
BUY = set(gs.BUY_STATES)
EXIT_STATES = {"Caution", "Exit"}


# ──────────────────────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────────────────────
def _pct(x, d=1) -> str:
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x * 100:+.{d}f}%"


def _pct0(x) -> str:
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x * 100:.0f}%"


def _num(x, d=2) -> str:
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def monthly_stats(r: pd.Series, spx: pd.Series) -> Dict[str, float]:
    """r: monthly returns indexed by formation date (NaN = cash → 0)."""
    r = r.reindex(spx.index).fillna(0.0)
    r = r[spx.notna()]
    s = spx.dropna()
    if len(r) < 12:
        return {}
    eq = (1 + r).cumprod()
    yrs = len(r) / 12.0
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * math.sqrt(12)
    dd = (eq / eq.cummax() - 1).min()
    return {"CAGR": cagr, "Vol": vol, "Sharpe": (r.mean() * 12) / vol if vol > 0 else np.nan, "MaxDD": dd,
            "Calmar": cagr / abs(dd) if dd < 0 else np.nan, "Hit months": (r > 0).mean(),
            "Beat S&P months": (r - s > 0).mean(), "Months": len(r)}


def pick_stats(df: pd.DataFrame) -> Dict[str, float]:
    x12 = (df["fwd_12M"] - df["spx_12M"]).dropna()
    x3 = (df["fwd_3M"] - df["spx_3M"]).dropna()
    r12 = df["fwd_12M"].dropna()
    if len(r12) == 0:
        return {"n": 0}
    return {"n": len(r12), "12M excess mean": x12.mean(), "12M excess median": x12.median(), "12M beat S&P": (x12 > 0).mean(),
            "P(+50%)": (r12 >= 0.5).mean(), "P(+100%)": (r12 >= 1.0).mean(), "P(-30%)": (r12 <= -0.3).mean(),
            "3M excess mean": x3.mean()}


def ew_returns(df: pd.DataFrame, mask: pd.Series) -> Tuple[pd.Series, pd.Series]:
    sel = df[mask & df["fwd_1M"].notna()]
    return sel.groupby("date")["fwd_1M"].mean(), sel.groupby("date").size()


def md_table(rows: List[Dict], cols: List[str], fmt: Dict[str, str]) -> List[str]:
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---:" if fmt.get(c, "s") != "s" else "---" for c in cols]) + "|"]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c)
            f = fmt.get(c, "s")
            if f == "s":
                cells.append(str(v) if v is not None else "")
            elif f == "pct":
                cells.append(_pct(v))
            elif f == "pct0":
                cells.append(_pct0(v))
            elif f == "num":
                cells.append(_num(v))
            elif f == "int":
                cells.append("" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{int(v)}")
        out.append("| " + " | ".join(cells) + " |")
    return out


# ──────────────────────────────────────────────────────────────────────────────
# load
# ──────────────────────────────────────────────────────────────────────────────
def load_panel(path: Path) -> pd.DataFrame:
    p = pd.read_parquet(path)
    p["date"] = pd.to_datetime(p["date"])
    p = p.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = p.groupby("ticker", sort=False)
    p["prev_state"] = g["state"].shift(1)
    p["prev_date"] = g["date"].shift(1)
    gap = (p["date"] - p["prev_date"]).dt.days
    p.loc[gap > 40, "prev_state"] = np.nan
    p["buy"] = p["state"].isin(BUY)
    p["prev_buy"] = p["prev_state"].isin(BUY)
    p["prev_known"] = p["prev_state"].notna()
    if "lane" not in p.columns:
        p["lane"] = np.where(p["status"] == "scored", "core", None)
    p["lane"] = p["lane"].where(p["lane"].notna(), None)
    p["scored"] = (p["status"] == "scored") & (p["lane"] == "core")          # core lane = the Compounders list
    p["top10"] = p["scored"] & (p["score_pct"] >= 90)
    p["top20"] = p["scored"] & (p["score_pct"] >= 80)
    p["fin_scored"] = (p["status"] == "scored") & (p["lane"] == "financials")
    p["fin_top10"] = p["fin_scored"] & (p["score_pct"] >= 90)
    p["fin_top20"] = p["fin_scored"] & (p["score_pct"] >= 80)
    for c in ("tcb", "spx_tcb"):
        if c not in p.columns:
            p[c] = 0
    if "spx_above200" not in p.columns:
        p["spx_above200"] = True
    if "score_pct_nx" not in p.columns:
        p["score_pct_nx"] = p["score_pct"]
        p["status_nx"] = p["status"]
    p["excluded"] = p.get("excluded", pd.Series(index=p.index, dtype=object))
    return p


# ──────────────────────────────────────────────────────────────────────────────
# A. actions — event study + event-driven portfolios
# ──────────────────────────────────────────────────────────────────────────────
def entry_masks(p: pd.DataFrame) -> Dict[str, pd.Series]:
    fresh = p["prev_known"] & ~p["prev_buy"]
    return {
        "Breakout (new)": (p["state"] == "Breakout") & fresh,
        "Pullback-buy (new)": (p["state"] == "Pullback-buy") & fresh,
        "Ignition (new)": (p["state"] == "Ignition") & fresh,
        "Confirmed trend (entry from non-buy)": (p["state"] == "Confirmed trend") & fresh,
        "Any new buy state": p["buy"] & fresh,
        "Confirmed trend (persisting)": (p["state"] == "Confirmed trend") & p["prev_known"] & p["prev_buy"],
        "Breakout (any, incl. persisting)": p["state"] == "Breakout",
        "Any buy state (any month)": p["buy"],
        "Base": p["state"] == "Base",
        "Caution": p["state"] == "Caution",
        "Exit": p["state"] == "Exit",
    }


def event_study(p: pd.DataFrame) -> Tuple[List[str], pd.DataFrame]:
    md = ["\n## A. Actions — what each entry trigger delivered\n",
          "Event study: a 'new' state = the name was not in a buy state at the previous month-end. Forward returns are "
          "12-month buy-and-hold from the month-end, excess over the S&P 500; no exit rule applied here (see the "
          "event-driven portfolios below for that).\n"]
    unis = {"Score top decile": p["top10"], "Score top quintile": p["top20"], "Any score (all scored)": p["scored"],
            "All tickers": p["state"].notna()}
    rows_all = []
    for uname, um in unis.items():
        md.append(f"\n**{uname}**\n")
        rows = []
        for ename, em in entry_masks(p).items():
            st = pick_stats(p[um & em])
            st.update({"Entry / state": ename, "Universe": uname})
            rows.append(st)
            rows_all.append(st)
        md += md_table(rows, ["Entry / state", "n", "12M excess mean", "12M excess median", "12M beat S&P", "P(+50%)", "P(+100%)", "P(-30%)", "3M excess mean"],
                       {"n": "int", "12M excess mean": "pct", "12M excess median": "pct", "12M beat S&P": "pct0", "P(+50%)": "pct0",
                        "P(+100%)": "pct0", "P(-30%)": "pct0", "3M excess mean": "pct"})
    return md, pd.DataFrame(rows_all)


class Mats:
    """ticker × date matrices for the event-driven simulation."""

    def __init__(self, p: pd.DataFrame):
        self.dates = np.array(sorted(p["date"].unique()))
        piv = lambda col, fill=None: p.pivot_table(index="date", columns="ticker", values=col, aggfunc="first").reindex(self.dates)  # noqa: E731
        self.fwd1 = piv("fwd_1M")
        self.tickers = np.array(self.fwd1.columns)
        self.has_reg = "fwd_1M_ndxsw" in p.columns and p["fwd_1M_ndxsw"].notna().any()
        self.fwd1_reg = piv("fwd_1M_ndxsw").reindex(columns=self.tickers) if self.has_reg else self.fwd1
        self.spx_reg = p.groupby("date")["spx_1M_ndxsw"].first().reindex(self.dates) if self.has_reg else None
        self.expo = p.groupby("date")["expo_ndxsw"].first().reindex(self.dates) if self.has_reg else None
        self.state = piv("state").reindex(columns=self.tickers)
        self.tcb = piv("tcb").reindex(columns=self.tickers).fillna(0).astype(int)
        self.pct = piv("score_pct").reindex(columns=self.tickers)
        self.scored = piv("scored").reindex(columns=self.tickers).fillna(False).astype(bool)
        spx = p.groupby("date")["spx_1M"].first().reindex(self.dates)
        self.spx = spx
        self.spx_tcb = p.groupby("date")["spx_tcb"].first().reindex(self.dates).fillna(0).astype(int)
        self.spx_above200 = p.groupby("date")["spx_above200"].first().reindex(self.dates).fillna(True).astype(bool)

    def flag(self, p: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
        f = p.assign(_f=mask.astype(float)).pivot_table(index="date", columns="ticker", values="_f", aggfunc="max")
        return f.reindex(index=self.dates, columns=self.tickers).fillna(0).astype(bool)


EXIT_RULES = {
    "Caution or Exit (current)": lambda m, i, j: m.state.iat[i, j] in EXIT_STATES,
    "Exit only": lambda m, i, j: m.state.iat[i, j] == "Exit",
    "TCB L2 (de-risk)": lambda m, i, j: m.tcb.iat[i, j] >= 2,
    "TCB L3 (sell)": lambda m, i, j: m.tcb.iat[i, j] >= 3,
    "Caution/Exit or TCB L2": lambda m, i, j: (m.state.iat[i, j] in EXIT_STATES) or m.tcb.iat[i, j] >= 2,
    "Caution/Exit or score leaves top quintile": lambda m, i, j: (m.state.iat[i, j] in EXIT_STATES) or not (m.scored.iat[i, j] and m.pct.iat[i, j] >= 80),
    "Score leaves top quintile only (no tape exit)": lambda m, i, j: not (m.scored.iat[i, j] and m.pct.iat[i, j] >= 80),
}


def event_sim(m: Mats, entry: pd.DataFrame, exit_rule, regime_cash: Optional[pd.Series] = None,
              max_hold_months: Optional[int] = None, ret: str = "raw", positions_out: Optional[list] = None) -> Tuple[pd.Series, pd.DataFrame]:
    """Enter on the entry flag, hold until the exit rule fires (checked at each month-end), equal weight across
    open positions, monthly.  ret='ndxsw' uses the returns with the NDX storm-warning exposure applied day by day
    inside each month (the market-level circuit breaker).  Returns the monthly return series and the trade log."""
    n_d, n_t = m.fwd1.shape
    fwd = (m.fwd1_reg if ret == "ndxsw" else m.fwd1).values
    ent = entry.values
    open_pos: Dict[int, int] = {}     # ticker idx -> entry date idx
    rets = np.zeros(n_d)
    counts = np.zeros(n_d)
    trades = []
    for i in range(n_d):
        # exits first (evaluated on the state at this month-end)
        for j in list(open_pos.keys()):
            e = open_pos[j]
            dead = not np.isfinite(fwd[i, j])
            too_long = max_hold_months is not None and (i - e) >= max_hold_months
            if dead or too_long or exit_rule(m, i, j):
                seg = fwd[e:i, j]
                seg = seg[np.isfinite(seg)]
                sp = m.spx.values[e:i]
                sp = sp[np.isfinite(sp)]
                trades.append({"ticker": m.tickers[j], "entry": m.dates[e], "exit": m.dates[i], "months": i - e,
                               "ret": float(np.prod(1 + seg) - 1) if len(seg) else 0.0,
                               "spx_ret": float(np.prod(1 + sp) - 1) if len(sp) else 0.0})
                del open_pos[j]
        # entries
        for j in np.flatnonzero(ent[i]):
            if j not in open_pos and np.isfinite(fwd[i, j]):
                open_pos[j] = i
        if positions_out is not None:
            positions_out.append((m.dates[i], [m.tickers[j] for j in open_pos.keys()]))
        # month return
        if open_pos and not (regime_cash is not None and bool(regime_cash.iat[i])):
            vals = np.array([fwd[i, j] for j in open_pos.keys()])
            vals = vals[np.isfinite(vals)]
            rets[i] = vals.mean() if len(vals) else 0.0
            counts[i] = len(vals)
    # close what is still open at the end
    for j, e in open_pos.items():
        seg = fwd[e:, j]
        seg = seg[np.isfinite(seg)]
        sp = m.spx.values[e:]
        sp = sp[np.isfinite(sp)]
        trades.append({"ticker": m.tickers[j], "entry": m.dates[e], "exit": pd.NaT, "months": n_d - e,
                       "ret": float(np.prod(1 + seg) - 1) if len(seg) else 0.0,
                       "spx_ret": float(np.prod(1 + sp) - 1) if len(sp) else 0.0})
    r = pd.Series(rets, index=pd.DatetimeIndex(m.dates))
    r.attrs["avg_names"] = float(counts[counts > 0].mean()) if (counts > 0).any() else 0.0
    return r, pd.DataFrame(trades)


def trade_stats(tr: pd.DataFrame) -> Dict[str, float]:
    if tr.empty:
        return {"Trades": 0}
    closed = tr[tr["exit"].notna()]
    return {"Trades": len(tr), "Win rate": (tr["ret"] > 0).mean(), "Beat S&P": (tr["ret"] > tr["spx_ret"]).mean(),
            "Avg trade": tr["ret"].mean(), "Median trade": tr["ret"].median(),
            "P(trade +50%)": (tr["ret"] >= 0.5).mean(), "P(trade -30%)": (tr["ret"] <= -0.3).mean(),
            "Avg months held": closed["months"].mean() if len(closed) else np.nan}


def event_portfolios(p: pd.DataFrame, m: Mats) -> Tuple[List[str], pd.DataFrame, Dict[str, pd.Series]]:
    md = ["\n### A2. Event-driven 'follow the email' portfolios\n",
          "Enter a name at the month-end its trigger appears (among the names in the universe named), hold it through Base "
          "and Confirmed-trend months, exit at the first month-end the exit rule fires; equal weight across open positions; "
          "no costs; cash earns 0. 'Trades' are round trips; the win rate is the share of round trips with a positive return.\n"]
    em = entry_masks(p)
    entries = {
        "Any new buy state": em["Any new buy state"],
        "Breakout (new)": em["Breakout (new)"],
        "Pullback-buy (new)": em["Pullback-buy (new)"],
        "Breakout or Pullback-buy (new)": em["Breakout (new)"] | em["Pullback-buy (new)"],
        "Confirmed trend (entry from non-buy)": em["Confirmed trend (entry from non-buy)"],
        "Any buy state (enter whenever in one)": em["Any buy state (any month)"],
    }
    unis = {"Score top decile": p["top10"], "Score top quintile": p["top20"], "Inflection list": p["inflection"].fillna(False).astype(bool)}
    rows = []
    series: Dict[str, pd.Series] = {}
    spx = m.spx
    for uname, um in unis.items():
        for ename, emask in entries.items():
            if uname != "Score top decile" and ename not in ("Any new buy state", "Breakout or Pullback-buy (new)"):
                continue
            flag = m.flag(p, um & emask)
            for xname, xrule in EXIT_RULES.items():
                if uname != "Score top decile" and xname not in ("Caution or Exit (current)", "Caution/Exit or TCB L2"):
                    continue
                if ename not in ("Any new buy state", "Breakout or Pullback-buy (new)") and xname not in ("Caution or Exit (current)", "Exit only", "TCB L2 (de-risk)", "Caution/Exit or TCB L2"):
                    continue
                r, tr = event_sim(m, flag, xrule)
                st = monthly_stats(r, spx)
                st.update(trade_stats(tr))
                st.update({"Universe": uname, "Entry": ename, "Exit": xname, "Avg names": r.attrs.get("avg_names", np.nan)})
                rows.append(st)
                series[f"{uname} | {ename} | {xname}"] = r
                if m.has_reg and xname in ("Caution or Exit (current)", "TCB L3 (sell)", "Caution/Exit or TCB L2"):
                    rr, trr = event_sim(m, flag, xrule, ret="ndxsw")
                    st = monthly_stats(rr, spx)
                    st.update(trade_stats(trr))
                    st.update({"Universe": uname, "Entry": ename, "Exit": xname + " + NDX storm regime", "Avg names": rr.attrs.get("avg_names", np.nan)})
                    rows.append(st)
                    series[f"{uname} | {ename} | {xname} + NDX storm regime"] = rr
    # reference rows
    for name, mask in {"Monthly filter: top decile ∩ buy state (reference)": p["top10"] & p["buy"],
                       "Monthly filter: top decile, any state (reference)": p["top10"]}.items():
        r, n = ew_returns(p, mask)
        st = monthly_stats(r, spx)
        st.update({"Universe": "Score top decile", "Entry": name, "Exit": "monthly re-selection", "Avg names": n.mean()})
        rows.append(st)
        series[name] = r.reindex(spx.index).fillna(0.0)
        if m.has_reg:
            sel = p[mask & p["fwd_1M_ndxsw"].notna()]
            rr = sel.groupby("date")["fwd_1M_ndxsw"].mean()
            st = monthly_stats(rr, spx)
            st.update({"Universe": "Score top decile", "Entry": name, "Exit": "monthly re-selection + NDX storm regime", "Avg names": n.mean()})
            rows.append(st)
            series[name + " + NDX storm regime"] = rr.reindex(spx.index).fillna(0.0)
    st = monthly_stats(spx, spx)
    st.update({"Universe": "", "Entry": "S&P 500", "Exit": "", "Avg names": np.nan})
    rows.append(st)
    series["S&P 500"] = spx
    if m.has_reg and m.spx_reg is not None:
        st = monthly_stats(m.spx_reg.reindex(spx.index), spx)
        st.update({"Universe": "", "Entry": "S&P 500 + NDX storm regime", "Exit": "", "Avg names": np.nan})
        rows.append(st)
        series["S&P 500 + NDX storm regime"] = m.spx_reg.reindex(spx.index)
    cols = ["Universe", "Entry", "Exit", "CAGR", "MaxDD", "Sharpe", "Calmar", "Hit months", "Beat S&P months", "Avg names", "Trades", "Win rate", "Beat S&P", "Avg trade", "Median trade", "P(trade +50%)", "P(trade -30%)", "Avg months held"]
    fmt = {"CAGR": "pct", "MaxDD": "pct", "Sharpe": "num", "Calmar": "num", "Hit months": "pct0", "Beat S&P months": "pct0", "Avg names": "num",
           "Trades": "int", "Win rate": "pct0", "Beat S&P": "pct0", "Avg trade": "pct", "Median trade": "pct", "P(trade +50%)": "pct0", "P(trade -30%)": "pct0", "Avg months held": "num"}
    md += md_table(rows, cols, fmt)
    return md, pd.DataFrame(rows), series


# ──────────────────────────────────────────────────────────────────────────────
# B. weight sweep
# ──────────────────────────────────────────────────────────────────────────────
def weight_sweep(p: pd.DataFrame, m: "Mats", n_random: int, seed: int, dd_cap: float = -0.30) -> Tuple[List[str], pd.DataFrame]:
    """Weight search under Raul's rule: maximise CAGR subject to max drawdown no worse than dd_cap (overall and
    in each half).  Four structures are scored for every vector: monthly re-selection (top decile ∩ buy state),
    the same with the market-level TCB switch (S&P TCB ≥ L2 → cash), and — for a shortlist — the event-driven
    email rule (enter on a new buy state, hold, exit on Caution/Exit) with and without the market switch."""
    sc = p[p["scored"]].copy()
    if sc.empty:
        return ["\n## B. Weights — no scored rows\n"], pd.DataFrame()
    S = sc[SUBS].values.astype(float)
    A = np.isfinite(S)
    S0 = np.where(A, S, 0.0)
    date_codes, date_uniques = pd.factorize(sc["date"], sort=True)
    buy = sc["buy"].values
    new_buy = (sc["buy"] & sc["prev_known"] & ~sc["prev_buy"]).values
    fwd1 = sc["fwd_1M"].values
    has_reg = m.has_reg
    fwd1_reg = sc["fwd_1M_ndxsw"].values if has_reg else fwd1
    x12 = (sc["fwd_12M"] - sc["spx_12M"]).values
    r12 = sc["fwd_12M"].values
    spx = p.groupby("date")["spx_1M"].first().sort_index()
    all_dates = spx.index
    split = all_dates[len(all_dates) // 2]
    cash = (m.spx_tcb >= 2).reindex(spx.index).fillna(False).astype(bool)      # kept for reference only
    sc_dt = sc[["date", "ticker"]].reset_index(drop=True)
    series_cache: Dict[str, pd.Series] = {}

    def halves(r: pd.Series, tag: str, out: Dict[str, float]) -> None:
        a = monthly_stats(r[r.index < split], spx[spx.index < split])
        b = monthly_stats(r[r.index >= split], spx[spx.index >= split])
        out[f"CAGR_A{tag}"] = a.get("CAGR", np.nan)
        out[f"MaxDD_A{tag}"] = a.get("MaxDD", np.nan)
        out[f"CAGR_B{tag}"] = b.get("CAGR", np.nan)
        out[f"MaxDD_B{tag}"] = b.get("MaxDD", np.nan)

    def evaluate(w: np.ndarray, event: bool = False, keep: Optional[str] = None) -> Dict[str, float]:
        w = np.asarray(w, dtype=float)
        den = A @ w
        comp = np.where(den > 0, (S0 @ w) / np.where(den > 0, den, 1.0), np.nan)
        pct = pd.Series(comp).groupby(date_codes).rank(pct=True).values * 100.0
        top = pct >= 90
        out: Dict[str, float] = {}
        sel = top & buy & np.isfinite(fwd1)
        if sel.any():
            r = pd.Series(fwd1[sel]).groupby(date_codes[sel]).mean()
            r.index = date_uniques[r.index]
            r = r.reindex(spx.index).fillna(0.0)
            st = monthly_stats(r, spx)
            out.update({k: v for k, v in st.items() if k in ("CAGR", "MaxDD", "Sharpe", "Hit months")})
            halves(r, "", out)
            selr = top & buy & np.isfinite(fwd1_reg)
            rb = pd.Series(fwd1_reg[selr]).groupby(date_codes[selr]).mean()
            rb.index = date_uniques[rb.index]
            rb = rb.reindex(spx.index).fillna(0.0)
            stb = monthly_stats(rb, spx)
            out.update({"CAGR_brk": stb.get("CAGR"), "MaxDD_brk": stb.get("MaxDD"), "Sharpe_brk": stb.get("Sharpe")})
            halves(rb, "_brk", out)
            if keep:
                series_cache[keep] = r
                series_cache[keep + "_brk"] = rb
        selp = top & np.isfinite(x12)
        out["12M beat S&P"] = (x12[selp] > 0).mean() if selp.any() else np.nan
        out["P(+50%)"] = (r12[selp] >= 0.5).mean() if selp.any() else np.nan
        out["P(-30%)"] = (r12[selp] <= -0.3).mean() if selp.any() else np.nan
        if event:
            ev = sc_dt.assign(_f=(top & new_buy).astype(float))
            flag = ev.pivot_table(index="date", columns="ticker", values="_f", aggfunc="max").reindex(index=m.dates, columns=m.tickers).fillna(0).astype(bool)
            re_, tr = event_sim(m, flag, EXIT_RULES["Caution or Exit (current)"])
            re_ = re_.reindex(spx.index).fillna(0.0)
            ste = monthly_stats(re_, spx)
            out.update({"CAGR_ev": ste.get("CAGR"), "MaxDD_ev": ste.get("MaxDD"), "Sharpe_ev": ste.get("Sharpe"), "Avg names_ev": re_.attrs.get("avg_names", np.nan)})
            halves(re_, "_ev", out)
            ts = trade_stats(tr)
            out.update({"Trades_ev": ts.get("Trades"), "Win rate_ev": ts.get("Win rate"), "Avg trade_ev": ts.get("Avg trade")})
            reb, trb = event_sim(m, flag, EXIT_RULES["Caution or Exit (current)"], ret="ndxsw")
            reb = reb.reindex(spx.index).fillna(0.0)
            steb = monthly_stats(reb, spx)
            out.update({"CAGR_evb": steb.get("CAGR"), "MaxDD_evb": steb.get("MaxDD"), "Sharpe_evb": steb.get("Sharpe")})
            halves(reb, "_evb", out)
            tsb = trade_stats(trb)
            out.update({"Win rate_evb": tsb.get("Win rate"), "Avg trade_evb": tsb.get("Avg trade")})
            if keep:
                series_cache[keep + "_ev"] = re_
                series_cache[keep + "_evb"] = reb
        return out

    vectors: Dict[str, np.ndarray] = {"Current (20/15/15/10/15/10)": CURRENT_W, "Equal weights": np.ones(6)}
    for i, k in enumerate(SUBS):
        v = np.zeros(6)
        v[i] = 1.0
        vectors[f"Only {k}"] = v
    vectors["Growth only (level+durability)"] = np.array([1, 1, 0, 0, 0, 0], float)
    vectors["Quality only (profit+ROIC+balance)"] = np.array([0, 0, 1, 1, 0, 1], float)
    vectors["Growth + earnings quality"] = np.array([1, 1, 0, 0, 1, 0], float)
    vectors["Current without earnings quality"] = np.array([20, 15, 15, 10, 0, 10], float)
    vectors["Current, growth doubled"] = np.array([40, 30, 15, 10, 15, 10], float)
    vectors["Current, quality doubled"] = np.array([20, 15, 30, 20, 15, 20], float)
    # candidates proposed on 31 Dec 2026 (level / durability / profitability / ROIC / earnings quality / balance sheet)
    vectors["Proposed 30/30/10/0/20/10"] = np.array([30, 30, 10, 0, 20, 10], float)
    vectors["Proposed-lite 25/25/15/5/20/10"] = np.array([25, 25, 15, 5, 20, 10], float)
    vectors["Durability-heavy 20/40/10/0/20/10"] = np.array([20, 40, 10, 0, 20, 10], float)
    vectors["Proposed, ROIC kept 30/25/10/5/20/10"] = np.array([30, 25, 10, 5, 20, 10], float)
    # "every sub-score alive" candidates (Raul, 31 Dec 2026: the quality sub-scores are there for a reason)
    vectors["All-six floor 5: 22/35/24/6/7/6"] = np.array([22, 35, 24, 6, 7, 6], float)
    vectors["All-six floor 8: 20/23/21/11/13/11"] = np.array([20, 23, 21, 11, 13, 11], float)
    vectors["All-six, EQ-heavy: 34/11/7/11/23/13"] = np.array([34, 11, 7, 11, 23, 13], float)
    vectors["All-six, durability tilt: 20/40/10/5/15/10"] = np.array([20, 40, 10, 5, 15, 10], float)
    vectors["All-six, growth tilt: 30/30/10/5/15/10"] = np.array([30, 30, 10, 5, 15, 10], float)
    vectors["All-six, floor 10: 25/25/10/10/20/10"] = np.array([25, 25, 10, 10, 20, 10], float)
    vectors["All-six, durability 45: 20/45/10/5/10/10"] = np.array([20, 45, 10, 5, 10, 10], float)
    vectors["Best under cap (2007 run): 16/65/6/0/12/1"] = np.array([16, 65, 6, 0, 12, 1], float)
    vectors["Durability-led, all six: 15/50/10/5/15/5"] = np.array([15, 50, 10, 5, 15, 5], float)
    rng = np.random.default_rng(seed)
    rnd = rng.dirichlet(np.ones(6), size=n_random)
    rows = []
    t0 = time.time()
    for name, w in vectors.items():
        st = evaluate(w, event=True)
        st.update({"name": name, "kind": "structured"})
        st.update({f"w_{k}": float(w[i] / w.sum()) for i, k in enumerate(SUBS)})
        rows.append(st)
    for i, w in enumerate(rnd):
        st = evaluate(w)
        st.update({"name": f"random {i + 1}", "kind": "random"})
        st.update({f"w_{k}": float(w[j]) for j, k in enumerate(SUBS)})
        rows.append(st)
    df = pd.DataFrame(rows)
    print(f"[sweep] stage 1: {len(df)} vectors in {time.time() - t0:.0f}s")

    def feas(d: pd.DataFrame, tag: str) -> pd.Series:
        return (d[f"MaxDD{tag}"].fillna(-1) >= dd_cap) & (d[f"MaxDD_A{tag}"].fillna(-1) >= dd_cap) & (d[f"MaxDD_B{tag}"].fillna(-1) >= dd_cap)

    # refinement around the best feasible vectors of the monthly+breaker structure (and the raw one)
    seeds = pd.concat([df[feas(df, "_brk")].sort_values("CAGR_brk", ascending=False).head(4),
                       df[feas(df, "")].sort_values("CAGR", ascending=False).head(2)]).drop_duplicates("name")
    rng2 = np.random.default_rng(seed + 1)
    ref_rows = []
    for _, srow in seeds.iterrows():
        w0 = np.array([srow[f"w_{k}"] for k in SUBS], dtype=float)
        for j in range(30):
            w = np.clip(w0 + rng2.normal(0, 0.05, 6), 0, None)
            if w.sum() <= 0:
                continue
            w = w / w.sum()
            st = evaluate(w)
            st.update({"name": f"refined from {srow['name']} #{j + 1}", "kind": "refined"})
            st.update({f"w_{k}": float(w[i]) for i, k in enumerate(SUBS)})
            ref_rows.append(st)
    if ref_rows:
        df = pd.concat([df, pd.DataFrame(ref_rows)], ignore_index=True)
    # stage 2: event-driven structure for a shortlist (structured already done)
    short = pd.concat([df[(df["kind"] != "structured") & feas(df, "_brk")].sort_values("CAGR_brk", ascending=False).head(40),
                       df[(df["kind"] != "structured")].sort_values("CAGR", ascending=False).head(20),
                       df[(df["kind"] != "structured") & feas(df, "")].sort_values("CAGR", ascending=False).head(20)]).drop_duplicates("name")
    t1 = time.time()
    for idx, srow in short.iterrows():
        w = np.array([srow[f"w_{k}"] for k in SUBS], dtype=float)
        st = evaluate(w, event=True)
        for k, v in st.items():
            if k.endswith("_ev") or k.endswith("_evb"):
                df.loc[idx, k] = v
    print(f"[sweep] stage 2: event-driven for {len(short)} shortlisted vectors in {time.time() - t1:.0f}s")
    for tag in ("", "_brk", "_ev", "_evb"):
        df[f"feasible{tag}"] = feas(df, tag)

    def winner(tag: str) -> Optional[pd.Series]:
        d = df[df[f"feasible{tag}"] & df[f"CAGR{tag}"].notna()]
        if d.empty:
            return None
        return d.sort_values([f"CAGR{tag}", f"MaxDD{tag}"], ascending=[False, False]).iloc[0]

    cur = df[df["name"].str.startswith("Current (")].iloc[0]
    rnd_df = df[df["kind"] == "random"]
    Wm = df[[f"w_{k}" for k in SUBS]].values
    structures = [("", "Monthly re-selection (weights only)"), ("_brk", "Monthly re-selection + NDX storm-warning regime"),
                  ("_ev", "Event-driven email rule (new buy state → Caution/Exit)"), ("_evb", "Event-driven email rule + NDX storm-warning regime")]

    def wstr(row: pd.Series) -> str:
        return "/".join(f"{row[f'w_{k}'] * 100:.0f}" for k in SUBS)

    md = ["\n## B. Weights — is 20/15/15/10/15/10 the right vector?\n",
          f"**Rule (Raul, 31 Dec 2026): maximise CAGR subject to max drawdown no worse than {dd_cap:.0%} — overall and in each half of the sample; lower drawdown preferred.** "
          f"{n_random} random weight vectors, {len(vectors)} structured ones and {len(ref_rows)} refinements around the best feasible ones; the event-driven structure is "
          f"scored for the structured vectors and a shortlist of {len(short)}. 'NDX storm-warning regime' = Raul's locked NDX strategy exposure (clip 0–1) applied day by day. "
          f"Weights are level / durability / profitability / ROIC / earnings quality / balance sheet, "
          f"shares of 100. Estimate revisions are not in the backtest. Half A = before {pd.Timestamp(split).date()}, half B = after. {len(spx)} months.\n",
          "\n**Winner under the rule, by structure:**\n"]
    wrows = []
    for tag, label in structures:
        wrow = winner(tag)
        n_feas = int(df[f"feasible{tag}"].sum())
        n_eval = int(df[f"CAGR{tag}"].notna().sum())
        if wrow is None:
            wrows.append({"Structure": label, "Feasible vectors": f"0 of {n_eval}", "Winner": "none meets the cap", "Weights": "", "CAGR": np.nan, "MaxDD": np.nan,
                          "CAGR A / B": "", "MaxDD A / B": "", "Current weights: CAGR": cur.get(f"CAGR{tag}"), "Current weights: MaxDD": cur.get(f"MaxDD{tag}")})
            continue
        wv_ = np.array([wrow[f"w_{k}"] for k in SUBS], dtype=float)
        dist = np.abs(Wm - wv_).sum(axis=1)
        neigh = df[(dist < 0.20) & (dist > 0) & df[f"CAGR{tag}"].notna()]
        wrows.append({"Structure": label, "Feasible vectors": f"{n_feas} of {n_eval}", "Winner": wrow["name"], "Weights": wstr(wrow),
                      "CAGR": wrow[f"CAGR{tag}"], "MaxDD": wrow[f"MaxDD{tag}"],
                      "CAGR A / B": f"{_pct(wrow[f'CAGR_A{tag}'])} / {_pct(wrow[f'CAGR_B{tag}'])}", "MaxDD A / B": f"{_pct(wrow[f'MaxDD_A{tag}'])} / {_pct(wrow[f'MaxDD_B{tag}'])}",
                      "Neighbours feasible": (neigh[f"feasible{tag}"].mean() if len(neigh) else np.nan), "Neighbours CAGR mean": (neigh[f"CAGR{tag}"].mean() if len(neigh) else np.nan),
                      "Current weights: CAGR": cur.get(f"CAGR{tag}"), "Current weights: MaxDD": cur.get(f"MaxDD{tag}")})
    md += md_table(wrows, ["Structure", "Feasible vectors", "Winner", "Weights", "CAGR", "MaxDD", "CAGR A / B", "MaxDD A / B", "Neighbours feasible", "Neighbours CAGR mean", "Current weights: CAGR", "Current weights: MaxDD"],
                   {"CAGR": "pct", "MaxDD": "pct", "Neighbours feasible": "pct0", "Neighbours CAGR mean": "pct", "Current weights: CAGR": "pct", "Current weights: MaxDD": "pct"})
    md.append("\n_Neighbours = vectors within 20 points of the winner (flat-hill check: a robust optimum has feasible neighbours with similar CAGR)._\n")
    md.append(f"\nRange across all vectors (monthly, weights only): CAGR {_pct(df['CAGR'].min())} … {_pct(df['CAGR'].max())}; max DD {_pct(df['MaxDD'].min())} … {_pct(df['MaxDD'].max())}. "
              f"Current weights sit at the {(rnd_df['CAGR'] < cur['CAGR']).mean() * 100:.0f}th percentile on CAGR and the {(rnd_df['MaxDD'] < cur['MaxDD']).mean() * 100:.0f}th on drawdown among the random vectors.\n")
    wcols = [f"w_{k}" for k in SUBS]
    fmt_w = {k: "pct0" for k in wcols}
    for tag, label in structures:
        d = df[df[f"feasible{tag}"] & df[f"CAGR{tag}"].notna()].sort_values(f"CAGR{tag}", ascending=False).head(8)
        if d.empty:
            continue
        md.append(f"\n**{label} — top 8 by CAGR among vectors that respect the cap:**\n")
        cols = ["name", f"CAGR{tag}", f"MaxDD{tag}", f"CAGR_A{tag}", f"CAGR_B{tag}", f"MaxDD_A{tag}", f"MaxDD_B{tag}", "12M beat S&P", "P(-30%)"] + wcols
        fmt = {f"CAGR{tag}": "pct", f"MaxDD{tag}": "pct", f"CAGR_A{tag}": "pct", f"CAGR_B{tag}": "pct", f"MaxDD_A{tag}": "pct", f"MaxDD_B{tag}": "pct", "12M beat S&P": "pct0", "P(-30%)": "pct0", **fmt_w}
        md += md_table(d.to_dict("records"), cols, fmt)
    md.append("\n**Structured vectors and the proposed candidates, all four structures** (CAGR / max DD):\n")
    srows = []
    for _, r in df[df["kind"] == "structured"].sort_values("CAGR_evb", ascending=False).iterrows():
        srows.append({"name": r["name"], "weights": wstr(r), "Monthly": f"{_pct(r['CAGR'])} / {_pct(r['MaxDD'])}", "Monthly + regime": f"{_pct(r['CAGR_brk'])} / {_pct(r['MaxDD_brk'])}",
                      "Event-driven": f"{_pct(r.get('CAGR_ev'))} / {_pct(r.get('MaxDD_ev'))}", "Event-driven + regime": f"{_pct(r.get('CAGR_evb'))} / {_pct(r.get('MaxDD_evb'))}",
                      "Meets cap (ev + regime)": "yes" if r.get("feasible_evb") else "no", "Win rate (ev + regime)": r.get("Win rate_evb"), "Trades (ev)": r.get("Trades_ev")})
    md += md_table(srows, ["name", "weights", "Monthly", "Monthly + regime", "Event-driven", "Event-driven + regime", "Meets cap (ev + regime)", "Win rate (ev + regime)", "Trades (ev)"],
                   {"Win rate (ev + regime)": "pct0", "Trades (ev)": "int"})
    # calendar years for the recommended structure: winner vs current vs S&P
    wrow = winner("_evb")
    if wrow is not None:
        evaluate(np.array([wrow[f"w_{k}"] for k in SUBS], dtype=float), event=True, keep="winner")
        evaluate(CURRENT_W, event=True, keep="current")
        lab = (spx.index.to_period("M") + 1).year
        yr = pd.DataFrame({"Winner (ev + regime)": series_cache["winner_evb"], "Current weights (ev + regime)": series_cache["current_evb"],
                           "Current weights, monthly, no regime": series_cache["current"], "S&P 500": spx}).groupby(lab).apply(lambda d: (1 + d).prod() - 1)
        nmon = spx.groupby(lab).size()
        md.append("\n**Calendar years — recommended structure (event-driven + NDX storm-warning regime): winner vs current weights, and today's monthly rule, vs S&P:**\n")
        md += md_table([{"Year": int(y), **{c: r[c] for c in yr.columns}, "Months": int(nmon.loc[y])} for y, r in yr.iterrows()],
                       ["Year"] + list(yr.columns) + ["Months"], {**{c: "pct" for c in yr.columns}, "Months": "int"})
        full = nmon[nmon == 12].index
        md.append("\nYears ahead of the S&P (full years): " + ", ".join(f"{c} {int((yr.loc[full, c] > yr.loc[full, 'S&P 500']).sum())} of {len(full)}" for c in yr.columns if c != "S&P 500") + ".\n")
    # which weights matter (monthly, weights only)
    md.append("\n**Which sub-scores move the outcome** (Spearman correlation of a sub-score's weight with the outcome across the random vectors, monthly structure; positive = more weight helps):\n")
    imp = []
    for k in SUBS:
        imp.append({"Sub-score": k, "vs CAGR": rnd_df[f"w_{k}"].corr(rnd_df["CAGR"], method="spearman"),
                    "vs MaxDD (shallower)": rnd_df[f"w_{k}"].corr(rnd_df["MaxDD"], method="spearman"),
                    "vs beat rate": rnd_df[f"w_{k}"].corr(rnd_df["12M beat S&P"], method="spearman"),
                    "vs P(−30%) (fewer)": -rnd_df[f"w_{k}"].corr(rnd_df["P(-30%)"], method="spearman")})
    md += md_table(imp, ["Sub-score", "vs CAGR", "vs MaxDD (shallower)", "vs beat rate", "vs P(−30%) (fewer)"],
                   {"vs CAGR": "num", "vs MaxDD (shallower)": "num", "vs beat rate": "num", "vs P(−30%) (fewer)": "num"})
    return md, df


# ──────────────────────────────────────────────────────────────────────────────
# C. exclusions
# ──────────────────────────────────────────────────────────────────────────────
def _group(reason: Optional[str], sector: Optional[str], industry: Optional[str]) -> str:
    r = reason if isinstance(reason, str) else ""
    if r.startswith("sector:"):
        return r.split(":", 1)[1]
    if r.startswith("industry:"):
        i = r.split(":", 1)[1].lower()
        if "bank" in i:
            return "Banks"
        if "insur" in i:
            return "Insurance"
        if "reit" in i or "real estate" in i:
            return "REITs / real estate"
        if "airline" in i:
            return "Airlines"
        if "shipping" in i or "marine" in i:
            return "Marine shipping"
        if any(k in i for k in ("steel", "aluminum", "copper", "gold", "silver", "coal", "uranium", "metal", "mining")):
            return "Metals & mining"
        if "agri" in i:
            return "Agricultural inputs"
        if "tobacco" in i:
            return "Tobacco"
        if "chemical" in i:
            return "Chemicals"
        return f"Other excluded industry"
    return r or "not excluded"


def exclusions(p: pd.DataFrame) -> Tuple[List[str], pd.DataFrame]:
    md = ["\n## C. Exclusions — what the banks, insurers, REITs, energy, utilities and commodity names would have done\n",
          "Every name with fundamentals was scored a second time with the sector/industry exclusions switched off "
          "(size and history gates kept). 'In top decile (no exclusions)' = the excluded names that would have ranked in the top decile.\n"]
    nx_scored = p["status_nx"] == "scored"
    top_nx = nx_scored & (p["score_pct_nx"] >= 90)
    exc = p["excluded"].fillna("").astype(str)
    is_exc = exc.str.startswith("sector:") | exc.str.startswith("industry:")
    grp = [_group(r, s, i) for r, s, i in zip(p["excluded"], p["sector"], p["industry"])]
    p = p.assign(_grp=grp)
    rows = []
    n_dates = p["date"].nunique()
    for g, d in p[is_exc].groupby("_grp"):
        st = pick_stats(d[top_nx.loc[d.index]])
        st.update({"Group": g, "Names per month (excluded)": len(d) / n_dates,
                   "Share of months-rows in top decile": top_nx.loc[d.index].mean()})
        rows.append(st)
    rows = sorted(rows, key=lambda r: -r.get("Names per month (excluded)", 0))
    st = pick_stats(p[p["top10"]])
    st.update({"Group": "Included names in the top decile (current rule)", "Names per month (excluded)": np.nan, "Share of months-rows in top decile": np.nan})
    rows.append(st)
    st = pick_stats(p[is_exc & top_nx])
    st.update({"Group": "All excluded names that would rank top decile", "Names per month (excluded)": is_exc.sum() / n_dates, "Share of months-rows in top decile": top_nx[is_exc].mean()})
    rows.append(st)
    md += md_table(rows, ["Group", "Names per month (excluded)", "Share of months-rows in top decile", "n", "12M excess mean", "12M excess median", "12M beat S&P", "P(+50%)", "P(-30%)"],
                   {"Names per month (excluded)": "num", "Share of months-rows in top decile": "pct0", "n": "int", "12M excess mean": "pct", "12M excess median": "pct",
                    "12M beat S&P": "pct0", "P(+50%)": "pct0", "P(-30%)": "pct0"})
    # portfolios with and without exclusions
    spx = p.groupby("date")["spx_1M"].first().sort_index()
    prow = []
    for name, mask in {"Top decile ∩ buy state — exclusions ON (current)": p["top10"] & p["buy"],
                       "Top decile ∩ buy state — exclusions OFF": top_nx & p["buy"],
                       "Top decile, any state — exclusions ON": p["top10"],
                       "Top decile, any state — exclusions OFF": top_nx}.items():
        r, n = ew_returns(p, mask)
        st = monthly_stats(r, spx)
        st.update({"Portfolio": name, "Avg names": n.mean(), "Share excluded-group names": (is_exc & mask).sum() / max(mask.sum(), 1)})
        prow.append(st)
    md.append("\n**Portfolios:**\n")
    md += md_table(prow, ["Portfolio", "CAGR", "MaxDD", "Sharpe", "Hit months", "Avg names", "Share excluded-group names"],
                   {"CAGR": "pct", "MaxDD": "pct", "Sharpe": "num", "Hit months": "pct0", "Avg names": "num", "Share excluded-group names": "pct0"})
    return md, pd.DataFrame(rows + prow)


# ──────────────────────────────────────────────────────────────────────────────
# D. circuit breaker
# ──────────────────────────────────────────────────────────────────────────────
def breaker(p: pd.DataFrame, m: Mats, ev_series: Dict[str, pd.Series]) -> Tuple[List[str], pd.DataFrame]:
    md = ["\n## D. Circuit breaker — Raul's Tape Circuit Breaker (TCB-lite) as exit and as regime filter\n",
          "TCB-lite per stock: shock (≤ −8% / −3σ day in 15 sessions), drawdown ≤ −20% from the 250-day high, distribution "
          "(≥4 heavy-volume down days in 20), trend break (close < SMA50, SMA50 falling, SMA20 < SMA50); L2 = three components or "
          "shock+drawdown or ≤ −30%; L3 = L2 with trend break or stop-out; ratchets up, resets after 10 closes above SMA50 inside −15%. "
          "BREAKING and Distribution v2 are not replicated.\n"]
    spx = m.spx
    rows = []
    base = p["top10"] & p["buy"]
    for name, mask in {"Top decile ∩ buy state (current)": base,
                       "… and TCB < L2": base & (p["tcb"] < 2),
                       "… and TCB < L3": base & (p["tcb"] < 3),
                       "Top decile, not Caution/Exit (hold through Base)": p["top10"] & ~p["state"].isin(EXIT_STATES),
                       "Top decile, TCB < L2 instead of the states": p["top10"] & (p["tcb"] < 2),
                       "Top decile, TCB < L3 instead of the states": p["top10"] & (p["tcb"] < 3),
                       "Top decile, not Caution/Exit and TCB < L2": p["top10"] & ~p["state"].isin(EXIT_STATES) & (p["tcb"] < 2)}.items():
        r, n = ew_returns(p, mask)
        st = monthly_stats(r, spx)
        st.update({"Portfolio": name, "Avg names": n.mean()})
        rows.append(st)
    md.append("**Monthly re-selection with the breaker as an extra filter:**\n")
    md += md_table(rows, ["Portfolio", "CAGR", "MaxDD", "Sharpe", "Calmar", "Hit months", "Avg names"],
                   {"CAGR": "pct", "MaxDD": "pct", "Sharpe": "num", "Calmar": "num", "Hit months": "pct0", "Avg names": "num"})
    md.append("\n(The position-level comparison — exit on Caution/Exit vs TCB L2 vs TCB L3 vs both — is in table A2 above.)\n")
    # market regime
    reg_rows = []
    regimes = {"none": pd.Series(False, index=spx.index),
               "S&P TCB ≥ L2 → cash": (m.spx_tcb >= 2).reindex(spx.index).fillna(False),
               "S&P TCB ≥ L3 → cash": (m.spx_tcb >= 3).reindex(spx.index).fillna(False),
               "S&P below 200-DMA → cash": (~m.spx_above200).reindex(spx.index).fillna(False)}
    bases = {"Top decile ∩ buy state": ew_returns(p, base)[0].reindex(spx.index).fillna(0.0), "S&P 500": spx}
    key = next((k for k in ev_series if k == "Score top decile | Any new buy state | Caution or Exit (current)"), None)
    if key:
        bases["Event-driven: new buy state → Caution/Exit"] = ev_series[key]
    for bname, r in bases.items():
        for rname, cash in regimes.items():
            rr = r.where(~cash, 0.0)
            st = monthly_stats(rr, spx)
            st.update({"Portfolio": bname, "Regime rule": rname, "Months in cash": int(cash.sum())})
            reg_rows.append(st)
    if m.has_reg:
        n_out = int((m.expo.reindex(spx.index) <= 0).sum())
        for bname, rr in {"Top decile ∩ buy state": p[base & p["fwd_1M_ndxsw"].notna()].groupby("date")["fwd_1M_ndxsw"].mean().reindex(spx.index).fillna(0.0),
                          "S&P 500": m.spx_reg.reindex(spx.index),
                          "Event-driven: new buy state → Caution/Exit": ev_series.get("Score top decile | Any new buy state | Caution or Exit (current) + NDX storm regime")}.items():
            if rr is None:
                continue
            st = monthly_stats(rr, spx)
            st.update({"Portfolio": bname, "Regime rule": "NDX storm-warning strategy exposure, applied daily", "Months in cash": n_out})
            reg_rows.append(st)
        if "fwd_1M_ndxsw_bin" in p.columns:
            rr = p[base & p["fwd_1M_ndxsw_bin"].notna()].groupby("date")["fwd_1M_ndxsw_bin"].mean().reindex(spx.index).fillna(0.0)
            st = monthly_stats(rr, spx)
            st.update({"Portfolio": "Top decile ∩ buy state", "Regime rule": "NDX storm-warning, all-or-nothing, applied daily", "Months in cash": n_out})
            reg_rows.append(st)
    md.append("\n**Market-level breaker (whole portfolio to cash while the index breaker is on; the NDX storm-warning rows apply Raul's strategy exposure day by day):**\n")
    md += md_table(reg_rows, ["Portfolio", "Regime rule", "CAGR", "MaxDD", "Sharpe", "Hit months", "Months in cash"],
                   {"CAGR": "pct", "MaxDD": "pct", "Sharpe": "num", "Hit months": "pct0", "Months in cash": "int"})
    # how do our states and TCB levels overlap?
    ct = pd.crosstab(p["state"], p["tcb"], normalize="index")
    md.append("\n**Where the two systems agree** (share of month-rows in each of our states by TCB level):\n")
    ct_rows = [{"State": s, **{f"L{int(c)}": ct.loc[s, c] for c in ct.columns}} for s in gs.STATE_ORDER if s in ct.index]
    md += md_table(ct_rows, ["State"] + [f"L{int(c)}" for c in ct.columns], {f"L{int(c)}": "pct0" for c in ct.columns})
    return md, pd.DataFrame(rows + reg_rows)


# ──────────────────────────────────────────────────────────────────────────────
# F. financials lane (banks, insurers, brokers, mortgage finance)
# ──────────────────────────────────────────────────────────────────────────────
def financials_lane(p: pd.DataFrame, m: Mats) -> Tuple[List[str], pd.DataFrame]:
    md = ["\n## F. Financials lane — banks, insurers, brokers scored on growth, beats, returns on capital and dilution\n"]
    if not p["fin_scored"].any():
        md.append("No financials-lane rows in this panel (lane added 31 Dec 2026; re-run the backtest).\n")
        return md, pd.DataFrame()
    spx = m.spx
    n_dates = p["date"].nunique()
    md.append(f"Names scored in the lane: {p[p['fin_scored']].groupby('date').size().mean():.0f} per month-end on average; "
              f"{p[p['fin_top10'] & p['buy']].groupby('date').size().mean():.1f} in the top decile and a buy state.\n")
    rows = []
    for name, mask in {"Lane, all scored (base rate)": p["fin_scored"], "Lane top quintile": p["fin_top20"], "Lane top decile": p["fin_top10"],
                       "Lane top decile ∩ buy state": p["fin_top10"] & p["buy"], "Lane top quintile ∩ buy state": p["fin_top20"] & p["buy"],
                       "Core top decile ∩ buy state (reference)": p["top10"] & p["buy"]}.items():
        st = pick_stats(p[mask])
        st["Selection"] = name
        rows.append(st)
    md.append("**Per pick, 12 months, no exit rule:**\n")
    md += md_table(rows, ["Selection", "n", "12M excess mean", "12M excess median", "12M beat S&P", "P(+50%)", "P(+100%)", "P(-30%)"],
                   {"n": "int", "12M excess mean": "pct", "12M excess median": "pct", "12M beat S&P": "pct0", "P(+50%)": "pct0", "P(+100%)": "pct0", "P(-30%)": "pct0"})
    prow = []
    for name, mask in {"Lane top decile ∩ buy state": p["fin_top10"] & p["buy"], "Lane top quintile ∩ buy state": p["fin_top20"] & p["buy"],
                       "Lane top decile, not Caution/Exit": p["fin_top10"] & ~p["state"].isin(EXIT_STATES),
                       "Lane, all scored, equal weight": p["fin_scored"],
                       "Core top decile ∩ buy state (reference)": p["top10"] & p["buy"],
                       "Core + lane top deciles ∩ buy state (one portfolio)": (p["top10"] | p["fin_top10"]) & p["buy"]}.items():
        r, n = ew_returns(p, mask)
        st = monthly_stats(r, spx)
        st.update({"Portfolio": name, "Avg names": n.mean()})
        prow.append(st)
    em = entry_masks(p)
    for xname in ("Caution or Exit (current)", "Caution/Exit or TCB L2", "TCB L3 (sell)"):
        flag = m.flag(p, p["fin_top10"] & em["Any new buy state"])
        r, tr = event_sim(m, flag, EXIT_RULES[xname])
        st = monthly_stats(r, spx)
        st.update(trade_stats(tr))
        st.update({"Portfolio": f"Event-driven: lane top decile, new buy state → {xname}", "Avg names": r.attrs.get("avg_names", np.nan)})
        prow.append(st)
    md.append("\n**Portfolios:**\n")
    md += md_table(prow, ["Portfolio", "CAGR", "MaxDD", "Sharpe", "Hit months", "Avg names", "Trades", "Win rate", "Avg trade", "Avg months held"],
                   {"CAGR": "pct", "MaxDD": "pct", "Sharpe": "num", "Hit months": "pct0", "Avg names": "num", "Trades": "int", "Win rate": "pct0", "Avg trade": "pct", "Avg months held": "num"})
    # which names
    top = p[p["fin_top10"] & p["buy"]].groupby("ticker").agg(months=("date", "size"), first=("date", "min"), last=("date", "max"),
                                                              x12=("fwd_12M", "mean")).sort_values("months", ascending=False).head(20)
    md.append("\n**Most frequent lane names in the top decile and a buy state:**\n")
    md += md_table([{"Ticker": t, "Months": int(r["months"]), "First": pd.Timestamp(r["first"]).strftime("%Y-%m"), "Last": pd.Timestamp(r["last"]).strftime("%Y-%m"),
                     "Avg 12M return": r["x12"]} for t, r in top.iterrows()],
                   ["Ticker", "Months", "First", "Last", "Avg 12M return"], {"Months": "int", "Avg 12M return": "pct"})
    return md, pd.DataFrame(rows + prow)


# ──────────────────────────────────────────────────────────────────────────────
# E. coverage by year
# ──────────────────────────────────────────────────────────────────────────────
def coverage(p: pd.DataFrame) -> Tuple[List[str], pd.DataFrame]:
    y = p.groupby(p["date"].dt.year)
    df = pd.DataFrame({"Tickers with prices": y["ticker"].nunique(),
                       "With fundamentals (any status)": y.apply(lambda d: d.loc[d["status"] != "no fundamentals", "ticker"].nunique()),
                       "Scored": y.apply(lambda d: d.loc[d["scored"], "ticker"].nunique()),
                       "Avg scored per month-end": y.apply(lambda d: d[d["scored"]].groupby("date").size().mean()),
                       "Avg top decile ∩ buy per month-end": y.apply(lambda d: d[d["top10"] & d["buy"]].groupby("date").size().mean())})
    md = ["\n## E. Coverage by year\n"]
    rows = [{"Year": int(i), **r} for i, r in df.iterrows()]
    md += md_table(rows, ["Year", "Tickers with prices", "With fundamentals (any status)", "Scored", "Avg scored per month-end", "Avg top decile ∩ buy per month-end"],
                   {"Tickers with prices": "int", "With fundamentals (any status)": "int", "Scored": "int", "Avg scored per month-end": "num", "Avg top decile ∩ buy per month-end": "num"})
    return md, df


# ──────────────────────────────────────────────────────────────────────────────
# Breakdown of one weight vector in the recommended structure
# ──────────────────────────────────────────────────────────────────────────────
def _dd_episodes(r: pd.Series, floor: float = -0.10) -> List[Dict]:
    eq = (1 + r.fillna(0.0)).cumprod()
    peak = eq.cummax()
    dd = eq / peak - 1
    out, in_dd, start = [], False, None
    for d, v in dd.items():
        if not in_dd and v < 0:
            in_dd, start = True, d
        if in_dd and v >= 0:
            seg = dd.loc[start:d]
            if seg.min() <= floor:
                out.append({"Peak (month before)": (start - pd.offsets.MonthEnd(1)).strftime("%Y-%m"), "Trough": seg.idxmin().strftime("%Y-%m"),
                            "Depth": seg.min(), "Recovered": d.strftime("%Y-%m"),
                            "Months under water": len(seg)})
            in_dd = False
    if in_dd:
        seg = dd.loc[start:]
        if seg.min() <= floor:
            out.append({"Peak (month before)": (start - pd.offsets.MonthEnd(1)).strftime("%Y-%m"), "Trough": seg.idxmin().strftime("%Y-%m"), "Depth": seg.min(),
                        "Recovered": "not yet", "Months under water": len(seg)})
    return out


def breakdown(p: pd.DataFrame, m: Mats, weights: np.ndarray, label: str, out: Path) -> List[str]:
    """Everything about one weight vector in the recommended structure (event-driven, Caution/Exit, storm breaker)."""
    sc = p[p["scored"]].copy()
    S = sc[SUBS].values.astype(float)
    A = np.isfinite(S)
    S0 = np.where(A, S, 0.0)
    date_codes, date_uniques = pd.factorize(sc["date"], sort=True)
    w = np.asarray(weights, float)
    den = A @ w
    comp = np.where(den > 0, (S0 @ w) / np.where(den > 0, den, 1.0), np.nan)
    sc["pct_w"] = pd.Series(comp, index=sc.index).groupby(date_codes).rank(pct=True).values * 100.0
    top = sc["pct_w"] >= 90
    new_buy = sc["buy"] & sc["prev_known"] & ~sc["prev_buy"]
    spx = p.groupby("date")["spx_1M"].first().sort_index()
    flag = m.flag(p, pd.Series(False, index=p.index).where(~p.index.isin(sc.index[top & new_buy]), True))
    pos_log: list = []
    r_reg, tr_reg = event_sim(m, flag, EXIT_RULES["Caution or Exit (current)"], ret="ndxsw", positions_out=pos_log)
    r_raw, tr_raw = event_sim(m, flag, EXIT_RULES["Caution or Exit (current)"], ret="raw")
    r_reg = r_reg.reindex(spx.index).fillna(0.0)
    r_raw = r_raw.reindex(spx.index).fillna(0.0)
    cur_flag = None
    wt = "/".join(f"{v / w.sum() * 100:.0f}" for v in w)
    md = [f"\n## Breakdown — weights {wt} ({label}), event-driven + storm-warning breaker\n"]
    st = monthly_stats(r_reg, spx)
    st0 = monthly_stats(r_raw, spx)
    sts = monthly_stats(spx, spx)
    md.append(f"CAGR {_pct(st['CAGR'])}, max drawdown {_pct(st['MaxDD'])}, Sharpe {_num(st['Sharpe'])}, Calmar {_num(st['Calmar'])}, {_pct0(st['Hit months'])} of months positive, "
              f"{_pct0(st['Beat S&P months'])} of months ahead of the S&P; without the breaker {_pct(st0['CAGR'])} / {_pct(st0['MaxDD'])}; S&P {_pct(sts['CAGR'])} / {_pct(sts['MaxDD'])}. "
              f"{len(spx)} months.\n")
    # calendar years
    lab = (spx.index.to_period("M") + 1).year
    yr = pd.DataFrame({"Strategy": r_reg, "Without breaker": r_raw, "S&P 500": spx}).groupby(lab).apply(lambda d: (1 + d).prod() - 1)
    yr["Months out (breaker)"] = (m.expo.reindex(spx.index) <= 0).groupby(lab).sum() if m.has_reg else 0
    yr["Months at half"] = ((m.expo.reindex(spx.index) > 0) & (m.expo.reindex(spx.index) < 1)).groupby(lab).sum() if m.has_reg else 0
    ntr = pd.Series([pd.Timestamp(x).year for x in tr_reg["entry"]]).value_counts() if len(tr_reg) else pd.Series(dtype=int)
    yr["Entries"] = [int(ntr.get(y, 0)) for y in yr.index]
    md.append("**Calendar years:**\n")
    md += md_table([{"Year": int(y), "Strategy": r["Strategy"], "Without breaker": r["Without breaker"], "S&P 500": r["S&P 500"], "Months out (breaker)": int(r["Months out (breaker)"]),
                     "Months at half": int(r["Months at half"]), "Entries": int(r["Entries"])} for y, r in yr.iterrows()],
                   ["Year", "Strategy", "Without breaker", "S&P 500", "Months out (breaker)", "Months at half", "Entries"],
                   {"Strategy": "pct", "Without breaker": "pct", "S&P 500": "pct", "Months out (breaker)": "int", "Months at half": "int", "Entries": "int"})
    # drawdowns
    md.append("\n**Drawdowns deeper than 10% (strategy with breaker):**\n")
    md += md_table(_dd_episodes(r_reg), ["Peak (month before)", "Trough", "Depth", "Recovered", "Months under water"], {"Depth": "pct", "Months under water": "int"})
    md.append("\n**Drawdowns deeper than 10% without the breaker (same picks):**\n")
    md += md_table(_dd_episodes(r_raw), ["Peak (month before)", "Trough", "Depth", "Recovered", "Months under water"], {"Depth": "pct", "Months under water": "int"})
    # breaker periods
    if m.has_reg:
        ex = m.expo.reindex(spx.index)
        offm = (ex < 1)
        periods, start = [], None
        for d, v in offm.items():
            if v and start is None:
                start = d
            if (not v) and start is not None:
                seg = spx.loc[start:d].iloc[:-1]
                raw_seg = r_raw.loc[start:d].iloc[:-1]
                periods.append({"From (month-end)": start.strftime("%Y-%m"), "To": (d - pd.offsets.MonthEnd(1)).strftime("%Y-%m"), "Months": len(seg),
                                "Exposure": f"{ex.loc[start:d].iloc[:-1].mean() * 100:.0f}%", "S&P over the period": (1 + seg).prod() - 1,
                                "Picks unprotected would have done": (1 + raw_seg).prod() - 1})
                start = None
        if start is not None:
            seg = spx.loc[start:]
            periods.append({"From (month-end)": start.strftime("%Y-%m"), "To": "open", "Months": len(seg), "Exposure": f"{ex.loc[start:].mean() * 100:.0f}%",
                            "S&P over the period": (1 + seg).prod() - 1, "Picks unprotected would have done": (1 + r_raw.loc[start:]).prod() - 1})
        md.append("\n**Breaker periods (exposure below 100% at a month-end; the storm-warning strategy was in cash, short or at the 0.5× ladder step):**\n")
        md += md_table(periods, ["From (month-end)", "To", "Months", "Exposure", "S&P over the period", "Picks unprotected would have done"],
                       {"Months": "int", "S&P over the period": "pct", "Picks unprotected would have done": "pct"})
    # trades
    ts = trade_stats(tr_reg)
    md.append(f"\n**Trades:** {ts['Trades']} round trips, win rate {_pct0(ts['Win rate'])}, {_pct0(ts['Beat S&P'])} beat the S&P over their holding period, "
              f"average {_pct(ts['Avg trade'])}, median {_pct(ts['Median trade'])}, {_pct0(ts['P(trade +50%)'])} gained 50%+, {_pct0(ts['P(trade -30%)'])} lost 30%+, "
              f"average holding {_num(ts['Avg months held'], 1)} months.\n")
    t = tr_reg.copy()
    t["entry"] = pd.to_datetime(t["entry"]).dt.strftime("%Y-%m")
    t["exit"] = pd.to_datetime(t["exit"]).dt.strftime("%Y-%m").fillna("open")
    md.append("\n**Best 15 trades:**\n")
    md += md_table(t.sort_values("ret", ascending=False).head(15).rename(columns={"ticker": "Ticker", "entry": "Entry", "exit": "Exit", "months": "Months", "ret": "Return", "spx_ret": "S&P same period"}).to_dict("records"),
                   ["Ticker", "Entry", "Exit", "Months", "Return", "S&P same period"], {"Months": "int", "Return": "pct", "S&P same period": "pct"})
    md.append("\n**Worst 15 trades:**\n")
    md += md_table(t.sort_values("ret").head(15).rename(columns={"ticker": "Ticker", "entry": "Entry", "exit": "Exit", "months": "Months", "ret": "Return", "spx_ret": "S&P same period"}).to_dict("records"),
                   ["Ticker", "Entry", "Exit", "Months", "Return", "S&P same period"], {"Months": "int", "Return": "pct", "S&P same period": "pct"})
    # distribution of trade returns
    bins = [-1, -0.3, -0.1, 0, 0.1, 0.3, 0.5, 1.0, 100]
    labels = ["< −30%", "−30…−10%", "−10…0%", "0…10%", "10…30%", "30…50%", "50…100%", "> 100%"]
    dist = pd.cut(tr_reg["ret"], bins=bins, labels=labels).value_counts().reindex(labels)
    contrib = tr_reg.groupby(pd.cut(tr_reg["ret"], bins=bins, labels=labels), observed=False)["ret"].sum()
    md.append("\n**Where the return comes from (trade return buckets; contribution = sum of trade returns in the bucket, equal-weight basis):**\n")
    md += md_table([{"Bucket": k, "Trades": int(dist[k]), "Share of trades": dist[k] / len(tr_reg), "Sum of returns": contrib.get(k, 0.0)} for k in labels],
                   ["Bucket", "Trades", "Share of trades", "Sum of returns"], {"Trades": "int", "Share of trades": "pct0", "Sum of returns": "pct"})
    # holdings
    held = tr_reg.groupby("ticker").agg(trades=("ret", "size"), months=("months", "sum"), avg_ret=("ret", "mean"), total=("ret", "sum")).sort_values("months", ascending=False)
    md.append("\n**Names held most (months in the portfolio, all trades):**\n")
    md += md_table([{"Ticker": k, "Trades": int(r["trades"]), "Months held": int(r["months"]), "Avg trade": r["avg_ret"], "Sum of trade returns": r["total"]} for k, r in held.head(25).iterrows()],
                   ["Ticker", "Trades", "Months held", "Avg trade", "Sum of trade returns"], {"Trades": "int", "Months held": "int", "Avg trade": "pct", "Sum of trade returns": "pct"})
    if pos_log:
        last_d, last_pos = pos_log[-1]
        openp = tr_reg[tr_reg["exit"].isna()].set_index("ticker")
        md.append(f"\n**Open positions at the last month-end ({pd.Timestamp(last_d).date()}), {len(last_pos)} names:** " +
                  ", ".join(f"{tk} (since {pd.Timestamp(openp.loc[tk, 'entry']).strftime('%Y-%m') if tk in openp.index else '?'}, {_pct(openp.loc[tk, 'ret']) if tk in openp.index else ''})" for tk in sorted(last_pos)) + "\n")
        # names most often in the portfolio by year (one line per year)
        rows_y = []
        for d, names in pos_log:
            for n in names:
                rows_y.append((pd.Timestamp(d).year, n))
        py = pd.DataFrame(rows_y, columns=["year", "ticker"])
        topy = py.groupby("year")["ticker"].agg(lambda s: ", ".join(s.value_counts().head(8).index))
        md.append("\n**Most-held names by year:**\n")
        md += md_table([{"Year": int(y), "Names (most months first)": v} for y, v in topy.items()], ["Year", "Names (most months first)"], {})
    tag = label.replace(" ", "_").replace("/", "-")
    tr_reg.to_csv(out / f"breakdown_{tag}_trades.csv", index=False)
    pd.DataFrame({"strategy": r_reg, "without_breaker": r_raw, "spx": spx}).to_csv(out / f"breakdown_{tag}_monthly.csv")
    (out / f"breakdown_{tag}.md").write_text("\n".join(md), encoding="utf-8")
    return md


# ──────────────────────────────────────────────────────────────────────────────
# All-weather test: who falls less in a crash, and who comes back (Raul, 31 Dec 2026)
# ──────────────────────────────────────────────────────────────────────────────
def _crash_episodes(level: pd.Series, depth: float = -0.18) -> List[Dict]:
    hi = level.rolling(504, min_periods=100).max()
    dd = level / hi - 1
    out, i, n = [], 0, len(level)
    vals = dd.values
    while i < n:
        if vals[i] <= depth:
            j = i
            while j < n and vals[j] < 0:
                j += 1
            seg = dd.iloc[i:j]
            trough = seg.idxmin()
            peak_lvl = hi.loc[trough]
            peak = level.loc[:trough][level.loc[:trough] >= peak_lvl - 1e-9].index[-1]
            out.append({"peak": peak, "trough": trough, "depth": float(seg.min()), "recovered": level.index[j] if j < n else None})
            i = j + 1
        else:
            i += 1
    return out



def current_lists(p: pd.DataFrame, specs: List[str], out: Path) -> List[str]:
    """What each selection rule holds at the panel's last month-end: stage-by-stage counts, the names with their growth and
    quality standing and state, and the overlap between rules. Written to lists_latest.md / lists_latest.csv."""
    last = p["date"].max()
    sc = p[(p["date"] == last) & (p["status"] == "scored") & (p["lane"] == "core")].copy()
    S = sc[SUBS].values.astype(float)
    A = np.isfinite(S)
    S0 = np.where(A, S, 0.0)
    dc = np.zeros(len(sc), dtype=int)
    g = selection.composite(S0, A, selection.GROWTH_W)
    q = selection.composite(S0, A, selection.QUALITY_W)
    sc["growth_comp"] = g
    sc["quality_comp"] = q
    sc["growth_pct"] = pd.Series(g).rank(pct=True).values * 100.0
    sc["quality_pct"] = pd.Series(q).rank(pct=True).values * 100.0
    md = [f"\n## L. Current lists — what each rule holds at {pd.Timestamp(last).date()} (core lane, {len(sc)} scored names)\n",
          "Growth composite = level + durability (50/50); quality composite = profitability 25 / ROIC 5 / earnings quality 5 (the balance sheet left out). "
          "Percentiles are within the scored core universe at that date; a later stage re-ranks among the survivors of the previous one. "
          "'Positions' = the list's names that were in a buy state at that close (the daily engine then buys once the state has held five sessions).\n"]
    flags = {}
    extra = {c: pd.to_numeric(sc[c], errors="coerce").values.astype(float) if c in sc.columns else None for c in selection.EXTRA_COLS}
    names = {"G": "growth", "Q": "quality", "B": "30/30/25/5/5 blend", "M": "momentum", "V": "cheapness (EV/Sales)", "C": "cash conversion",
             "P": "gross-profit growth", "R": "revisions proxy", "H": "revision-boosted growth", "E": "growth incl. GP growth", "K": "quality w/ cash conversion", "S": "revisions, strong bonus"}
    for spec in specs:
        r = selection.parse(spec)
        keep = np.ones(len(sc), dtype=bool)
        stages = []
        if r["kind"] == "blend":
            keep = selection.member_mask(S, dc, spec, extra)
            stages.append(f"top decile of the {spec} blend → {keep.sum()}")
        elif r["op"] == "+":
            keep = selection.member_mask(S, dc, spec, extra)
            stages.append(f"intersection → {keep.sum()}")
        else:
            for metric, pct in r["stages"]:
                name = names.get(metric, metric)
                c = selection.metric_values(metric, S0, A, dc, extra)
                pc = np.full(len(c), np.nan)
                idx = np.flatnonzero(keep)
                pc[idx] = pd.Series(c[idx]).rank(pct=True).values * 100.0
                keep = np.isfinite(pc) & (pc >= 100.0 - pct)
                stages.append(f"{name} top {pct:.0f}% of {len(idx)} → {keep.sum()}")
        flags[spec] = keep
        sub = sc[keep].copy()
        sub["buy"] = sub["state"].isin(gs.BUY_STATES)
        md.append(f"\n**{spec}** — {' → '.join(stages)}; in a buy state: {int(sub['buy'].sum())}\n")
        md.append("| Ticker | Sector | State | Growth pct | Quality pct | Level | Durability | Profitability | ROIC | Earn. quality | Rev growth TTM | Gross margin | ROIC (raw) |\n|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for _, x in sub.sort_values("growth_pct", ascending=False).iterrows():
            f = lambda v, pct=True: ("" if pd.isna(v) else (f"{v:.0f}" if pct else f"{v * 100:+.0f}%"))  # noqa: E731
            md.append(f"| {x['ticker']} | {x.get('sector', '') or ''} | {x['state']}{' *' if x['buy'] else ''} | {x['growth_pct']:.0f} | {x['quality_pct']:.0f} | "
                      f"{f(x['growth_level'])} | {f(x['growth_durability'])} | {f(x['profitability'])} | {f(x['returns_on_capital'])} | {f(x['earnings_quality'])} | "
                      f"{f(x.get('g_ttm', np.nan), False)} | {f(x.get('gm_ttm', np.nan), False)} | {f(x.get('roic', np.nan), False)} |")
    # overlap matrix
    md.append("\n**Overlap between the rules (names in both):**\n")
    md.append("| | " + " | ".join(specs) + " |\n|---|" + "---:|" * len(specs))
    for a_ in specs:
        md.append(f"| {a_} | " + " | ".join(str(int((flags[a_] & flags[b_]).sum())) for b_ in specs) + " |")
    # names that differ between the first two gated specs
    if len(specs) >= 2:
        for a_, b_ in ((specs[0], specs[1]),) + (((specs[1], specs[2]),) if len(specs) >= 3 else ()):
            only_a = sorted(sc["ticker"][flags[a_] & ~flags[b_]])
            only_b = sorted(sc["ticker"][flags[b_] & ~flags[a_]])
            md.append(f"\nOnly in {a_}: {', '.join(only_a) or '—'}  \nOnly in {b_}: {', '.join(only_b) or '—'}")
    keep_cols = ["ticker", "sector", "industry", "state", "growth_pct", "quality_pct"] + SUBS + ["g_ttm", "g_q", "gm_ttm", "roic", "ttm_revenue", "close"]
    tab = sc[[c for c in keep_cols if c in sc.columns]].copy()
    for spec in specs:
        tab[spec] = flags[spec]
    tab.sort_values("growth_pct", ascending=False).to_csv(out / "lists_latest.csv", index=False)
    (out / "lists_latest.md").write_text("\n".join(md))
    return md



def legend_study(p: pd.DataFrame, out: Path) -> List[str]:
    """Raul (31 Dec, 22:14 MTY): among the names a franchise screen flags, which were the real legends — the highest CAGR over
    the following years — and what distinguished them at the time, so the screen can be trimmed from 20–40 names to ~5.
    Label = forward 3-year CAGR from the month-end (month-end closes). Features = everything the panel knows at that date,
    plus relative-to-sector versions. Reports: legend rate by feature quintile, medians legends vs rest, a greedy search for
    the best one- and two-condition trims among the relative-strength candidates, and the realised legends list."""
    md = ["\n## M. Legend study — what distinguished the decade-long compounders at the time\n"]
    sc = p[(p["status"] == "scored") & (p["lane"] == "core")].copy()
    if not len(sc) or "close" not in sc.columns:
        return md + ["No scored rows with prices.\n"]
    px = p.pivot_table(index="date", columns="ticker", values="close", aggfunc="first").sort_index()
    f36 = (px.shift(-36) / px) ** (1 / 3) - 1.0
    f60 = (px.shift(-60) / px) ** (1 / 5) - 1.0
    # forward max drawdown over the next 36 month-ends
    dd36 = pd.DataFrame(index=px.index, columns=px.columns, dtype=float)
    arr = px.values
    for i in range(len(px) - 1):
        seg = arr[i:i + 37]
        if len(seg) < 13:
            continue
        run = np.fmax.accumulate(np.where(np.isfinite(seg), seg, -np.inf), axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            dd36.iloc[i] = np.nanmin(seg / run - 1.0, axis=0)
    sc["fwd36_cagr"] = [f36.at[d, t] if (d in f36.index and t in f36.columns) else np.nan for d, t in zip(sc["date"], sc["ticker"])]
    sc["fwd60_cagr"] = [f60.at[d, t] if (d in f60.index and t in f60.columns) else np.nan for d, t in zip(sc["date"], sc["ticker"])]
    sc["fwd36_maxdd"] = [dd36.at[d, t] if (d in dd36.index and t in dd36.columns) else np.nan for d, t in zip(sc["date"], sc["ticker"])]
    sc = sc[sc["fwd36_cagr"].notna()].copy()
    if not len(sc):
        return md + ["No rows with a 3-year forward window.\n"]
    # relative-to-sector features
    grp = sc.groupby(["date", "sector"])
    for c in ("g_ttm", "g_3y", "gm_ttm", "roic", "ret504", "mom12_1"):
        if c in sc.columns:
            sc[f"{c}_vs_sector"] = sc[c] - grp[c].transform("median")
    if "ret504" in sc.columns:
        sc["ret504_pct"] = sc.groupby("date")["ret504"].rank(pct=True)
    sc["size_log_rev"] = np.log10(sc["ttm_revenue"].where(sc["ttm_revenue"] > 0))
    feats = [c for c in ("g_q", "g_ttm", "g_3y", "accel", "growth_level", "growth_durability", "profitability", "returns_on_capital", "earnings_quality",
                         "balance_sheet", "gm_ttm", "roic", "dual4", "sue4", "ret504", "ret504_pct", "mom12_1", "rs63", "dd252", "size_log_rev", "ev_sales",
                         "cash_conv", "gp_growth", "g_ttm_vs_sector", "g_3y_vs_sector", "gm_ttm_vs_sector", "roic_vs_sector", "ret504_vs_sector", "mom12_1_vs_sector",
                         "pt_rev_90", "grade_breadth_90") if c in sc.columns]
    legend = sc["fwd36_cagr"] >= 0.25
    md.append(f"Rows (scored core name × month-end with a 3-year forward window): {len(sc):,}; 'legend window' = forward 3-year CAGR ≥ 25%: "
              f"{legend.mean() * 100:.1f}% of rows; ≥ 35%: {(sc['fwd36_cagr'] >= 0.35).mean() * 100:.1f}%.\n")
    # 1. univariate: Spearman with forward CAGR, legend rate in top vs bottom quintile (quintiles within date)
    rows = []
    for c in feats:
        v = sc[c]
        ok = v.notna()
        if ok.sum() < 500:
            continue
        q = sc.loc[ok].groupby("date")[c].rank(pct=True)
        top, bot = legend[ok][q >= 0.8], legend[ok][q <= 0.2]
        rows.append({"feature": c, "rows": int(ok.sum()), "spearman": float(pd.Series(v[ok].values).corr(sc.loc[ok, "fwd36_cagr"], method="spearman")),
                     "legend rate top quintile": top.mean(), "legend rate bottom quintile": bot.mean(), "lift": (top.mean() / legend[ok].mean()) if legend[ok].mean() else np.nan,
                     "median (legends)": float(v[ok & legend].median()), "median (rest)": float(v[ok & ~legend].median())})
    uni = pd.DataFrame(rows).sort_values("lift", ascending=False)
    uni.to_csv(out / "legend_univariate.csv", index=False)
    md.append("**Which signals, measured at the time, foretold a legend window (all scored names):**\n")
    md.append("| Feature | Spearman vs fwd 3y CAGR | Legend rate, top quintile | bottom quintile | Lift | Median legends | Median rest |\n|---|---:|---:|---:|---:|---:|---:|")
    for _, x in uni.iterrows():
        md.append(f"| {x['feature']} | {x['spearman']:+.3f} | {x['legend rate top quintile'] * 100:.0f}% | {x['legend rate bottom quintile'] * 100:.0f}% | {x['lift']:.2f} | "
                  f"{x['median (legends)']:.3g} | {x['median (rest)']:.3g} |")
    # 2. among relative-strength candidates (2-year return top quartile of the universe), greedy trims
    cand = sc[sc.get("ret504_pct", pd.Series(0, index=sc.index)) >= 0.75].copy() if "ret504_pct" in sc.columns else sc.copy()
    base = (cand["fwd36_cagr"] >= 0.25).mean()
    md.append(f"\n**Trimming the relative-strength candidates** ({len(cand):,} rows; legend rate {base * 100:.0f}%, median forward 3y CAGR {cand['fwd36_cagr'].median() * 100:.1f}%, "
              f"median forward 3y max drawdown {cand['fwd36_maxdd'].median() * 100:.0f}%). Conditions = feature in the top half / top quarter within the date among candidates; "
              "the best single and paired conditions by median forward CAGR, requiring ≥ 8% of candidate rows:\n")
    conds = {}
    for c in feats:
        if c not in cand.columns or cand[c].notna().sum() < 300:
            continue
        r = cand.groupby("date")[c].rank(pct=True)
        conds[f"{c} top half"] = (r >= 0.5).fillna(False)
        conds[f"{c} top quarter"] = (r >= 0.75).fillna(False)
        if c in ("dd252", "ev_sales", "size_log_rev"):
            conds[f"{c} bottom half"] = (r <= 0.5).fillna(False)
    res = []
    for name, mask in conds.items():
        if mask.mean() < 0.08:
            continue
        sub = cand[mask]
        res.append({"rule": name, "share of candidates": mask.mean(), "rows": int(mask.sum()), "legend rate": (sub["fwd36_cagr"] >= 0.25).mean(),
                    "median fwd 3y CAGR": sub["fwd36_cagr"].median(), "median fwd 5y CAGR": sub["fwd60_cagr"].median(), "median fwd 3y max DD": sub["fwd36_maxdd"].median()})
    single = pd.DataFrame(res).sort_values("median fwd 3y CAGR", ascending=False)
    pairs = []
    top_names = single.head(12)["rule"].tolist()
    for i_, a_ in enumerate(top_names):
        for b_ in top_names[i_ + 1:]:
            mask = conds[a_] & conds[b_]
            if mask.mean() < 0.05:
                continue
            sub = cand[mask]
            pairs.append({"rule": f"{a_} & {b_}", "share of candidates": mask.mean(), "rows": int(mask.sum()), "legend rate": (sub["fwd36_cagr"] >= 0.25).mean(),
                          "median fwd 3y CAGR": sub["fwd36_cagr"].median(), "median fwd 5y CAGR": sub["fwd60_cagr"].median(), "median fwd 3y max DD": sub["fwd36_maxdd"].median()})
    pair_df = pd.DataFrame(pairs).sort_values("median fwd 3y CAGR", ascending=False) if pairs else pd.DataFrame()
    pd.concat([single, pair_df]).to_csv(out / "legend_trims.csv", index=False)
    _p5 = lambda v: "" if pd.isna(v) else f"{v * 100:+.1f}%"   # noqa: E731
    md.append("| Rule (among RS candidates) | Share of candidates | Legend rate | Median fwd 3y CAGR | Median fwd 5y CAGR | Median fwd 3y max DD |\n|---|---:|---:|---:|---:|---:|")
    for _, x in pd.concat([single.head(12), pair_df.head(10)]).iterrows():
        md.append(f"| {x['rule']} | {x['share of candidates'] * 100:.0f}% | {x['legend rate'] * 100:.0f}% | {x['median fwd 3y CAGR'] * 100:+.1f}% | "
                  f"{_p5(x['median fwd 5y CAGR'])} | {x['median fwd 3y max DD'] * 100:.0f}% |")
    # 3. the realised legends: best 5-year CAGR window per name, with its features at the start of that window
    best = []
    for t in px.columns:
        s_ = f60[t].dropna()
        if len(s_) < 12:
            continue
        d0 = s_.idxmax()
        row = sc[(sc["ticker"] == t) & (sc["date"] == d0)]
        best.append({"ticker": t, "window start": d0.date(), "5y CAGR": float(s_.max()),
                     **({c: float(row.iloc[0][c]) for c in ("g_ttm", "g_3y", "gm_ttm", "roic", "dual4", "ret504", "ret504_pct", "g_ttm_vs_sector", "gm_ttm_vs_sector", "size_log_rev") if len(row) and c in row.columns} if len(row) else {})})
    bd = pd.DataFrame(best).sort_values("5y CAGR", ascending=False)
    bd.to_csv(out / "legend_realised.csv", index=False)
    top = bd.head(25)
    md.append("\n**The realised legends** — each name's best 5-year window (CAGR) and what the panel saw at its start (blank = not scored then):\n")
    md.append("| Ticker | Window start | 5y CAGR | Rev growth TTM | 3y CAGR | vs sector | Gross margin | vs sector | ROIC | Dual beats | 2y return pct | log10 revenue |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    g = lambda x, c, pct=True: ("" if (c not in x or pd.isna(x[c])) else (f"{x[c] * 100:.0f}%" if pct else f"{x[c]:.2f}"))  # noqa: E731
    for _, x in top.iterrows():
        md.append(f"| {x['ticker']} | {x['window start']} | {x['5y CAGR'] * 100:.0f}% | {g(x, 'g_ttm')} | {g(x, 'g_3y')} | {g(x, 'g_ttm_vs_sector')} | {g(x, 'gm_ttm')} | "
                  f"{g(x, 'gm_ttm_vs_sector')} | {g(x, 'roic')} | {g(x, 'dual4')} | {g(x, 'ret504_pct')} | {g(x, 'size_log_rev', False)} |")
    leg_ok = bd[bd["5y CAGR"] >= 0.30]
    rest = bd[(bd["5y CAGR"] < 0.30) & bd["g_ttm"].notna()] if "g_ttm" in bd.columns else pd.DataFrame()
    if len(leg_ok) and len(rest):
        md.append(f"\nMedians at the window start — legends (5y CAGR ≥ 30%, n={len(leg_ok)}) vs the rest (n={len(rest)}): "
                  + "; ".join(f"{c}: {leg_ok[c].median():.3g} vs {rest[c].median():.3g}" for c in ("g_ttm", "g_3y", "g_ttm_vs_sector", "gm_ttm", "gm_ttm_vs_sector", "roic", "dual4", "ret504_pct", "size_log_rev") if c in bd.columns))
    return md


def crash_recovery(p: pd.DataFrame, m: Mats, vectors: Dict[str, np.ndarray], out: Path) -> List[str]:
    md = ["\n## G. All-weather test — what each weight mix held going into a crash, how far it fell, and who came back\n",
          "Crash = NASDAQ-100 close 18%+ below its 2-year high (from the storm-warning regime file); peak = the last high before the trough. "
          "'Holdings at the peak' = the names in the top decile of that weight mix at the last month-end before the peak (any state). "
          "Their fall = buy-and-hold from that month-end to the first month-end after the trough (no breaker, no exits: the stocks themselves). "
          "'Back within 12M' = the share of those names whose price, at some month-end within 12 months of the trough, was back above the pre-crash level. "
          "'12M from trough' = their buy-and-hold return over the 12 months after the trough month-end. "
          "Portfolio rows = the event-driven rule with the breaker over the same 12 months.\n"]
    rf = ROOT / "backtest" / "regimes" / "ndx_stormwarning_regime.csv"
    if not rf.exists():
        return md + ["Regime file missing — no crash episodes.\n"]
    reg = pd.read_csv(rf, parse_dates=["date"]).set_index("date").sort_index()
    eps = _crash_episodes(pd.to_numeric(reg["ndx"], errors="coerce").dropna(), -0.18)
    dates = pd.DatetimeIndex(m.dates)
    eps = [e for e in eps if e["trough"] >= dates[0] - pd.Timedelta(days=45) and e["trough"] <= dates[-1]]
    if not eps:
        return md + ["No crash episode inside the simulated window.\n"]
    fwd1 = m.fwd1
    fwd12 = p.pivot_table(index="date", columns="ticker", values="fwd_12M", aggfunc="first").reindex(index=m.dates, columns=m.tickers)
    spx = p.groupby("date")["spx_1M"].first().sort_index()
    spx12 = p.groupby("date")["spx_12M"].first().sort_index()
    sc = p[p["scored"]].copy()
    S = sc[SUBS].values.astype(float)
    A = np.isfinite(S)
    S0 = np.where(A, S, 0.0)
    date_codes, date_uniques = pd.factorize(sc["date"], sort=True)
    extra_cr = {c: pd.to_numeric(sc[c], errors="coerce").values.astype(float) if c in sc.columns else None for c in selection.EXTRA_COLS}
    new_buy = sc["buy"] & sc["prev_known"] & ~sc["prev_buy"]
    rows_stock, rows_port = [], []
    ep_labels = []
    for e in eps:
        pre = dates[dates <= e["peak"]]
        pre_me = pre[-1] if len(pre) else dates[0]
        post = dates[dates >= e["trough"]]
        tr_me = post[0] if len(post) else dates[-1]
        label = f"{e['peak'].strftime('%b %Y')} → {e['trough'].strftime('%b %Y')} ({e['depth'] * 100:.0f}%)"
        ep_labels.append(label)
        # S&P reference
        i0, i1 = dates.get_loc(pre_me), dates.get_loc(tr_me)
        spx_fall = (1 + spx.iloc[i0:i1]).prod() - 1 if i1 > i0 else np.nan
        spx_12 = spx12.get(tr_me, np.nan)
        for vname, w in vectors.items():
            topmask = pd.Series(selection.member_mask(S, date_codes, vname, extra_cr), index=sc.index)   # blend (top decile) or gated screen
            held = sc.index[topmask & (sc["date"] == pre_me)]
            tick = sc.loc[held, "ticker"].unique().tolist()
            tick = [t for t in tick if t in fwd1.columns]
            if not tick:
                continue
            path = (1 + fwd1.loc[pre_me:, tick].fillna(0.0)).cumprod()
            fall = path.loc[tr_me] - 1 if tr_me in path.index else pd.Series(np.nan, index=tick)
            # back above the pre-crash level at any month-end within 12 months of the trough
            end12 = dates[min(i1 + 12, len(dates) - 1)]
            back = (path.loc[tr_me:end12] >= 1.0).any()
            r12 = fwd12.loc[tr_me, tick] if tr_me in fwd12.index else pd.Series(np.nan, index=tick)
            rows_stock.append({"Episode": label, "Weights": vname, "Names held": len(tick), "Median fall": fall.median(), "Worst quartile fall": fall.quantile(0.25),
                               "Back within 12M": back.mean(), "Median 12M from trough": r12.median(), "Mean 12M from trough": r12.mean(),
                               "Positive 12M": (r12 > 0).mean(), "Beat S&P 12M": (r12 > spx_12).mean() if np.isfinite(spx_12) else np.nan,
                               "S&P fall": spx_fall, "S&P 12M": spx_12})
            # portfolio (event-driven + breaker) over the 12 months after the trough month-end
            flag = m.flag(p, pd.Series(False, index=p.index).where(~p.index.isin(sc.index[topmask & new_buy]), True))
            r_reg, _ = event_sim(m, flag, EXIT_RULES["Caution or Exit (current)"], ret="ndxsw")
            r_raw, _ = event_sim(m, flag, EXIT_RULES["Caution or Exit (current)"], ret="raw")
            seg_reg = r_reg.reindex(dates).fillna(0.0).iloc[i1:i1 + 12]
            seg_raw = r_raw.reindex(dates).fillna(0.0).iloc[i1:i1 + 12]
            crash_reg = r_reg.reindex(dates).fillna(0.0).iloc[i0:i1]
            rows_port.append({"Episode": label, "Weights": vname, "Portfolio in the crash (breaker on)": (1 + crash_reg).prod() - 1 if len(crash_reg) else np.nan,
                              "12M after trough, breaker on": (1 + seg_reg).prod() - 1 if len(seg_reg) >= 6 else np.nan,
                              "12M after trough, no breaker": (1 + seg_raw).prod() - 1 if len(seg_raw) >= 6 else np.nan, "S&P 12M": spx_12})
    ds = pd.DataFrame(rows_stock)
    dp = pd.DataFrame(rows_port)
    if ds.empty:
        return md + ["No scored names at the pre-crash month-ends.\n"]
    md.append("**The stocks each mix held at the peak:**\n")
    md += md_table(ds.to_dict("records"), ["Episode", "Weights", "Names held", "Median fall", "Worst quartile fall", "Back within 12M", "Median 12M from trough", "Mean 12M from trough", "Positive 12M", "Beat S&P 12M", "S&P fall", "S&P 12M"],
                   {"Names held": "int", "Median fall": "pct", "Worst quartile fall": "pct", "Back within 12M": "pct0", "Median 12M from trough": "pct", "Mean 12M from trough": "pct",
                    "Positive 12M": "pct0", "Beat S&P 12M": "pct0", "S&P fall": "pct", "S&P 12M": "pct"})
    md.append("\n**Average across the crashes (equal weight per crash):**\n")
    avg = ds.groupby("Weights")[["Median fall", "Back within 12M", "Median 12M from trough", "Mean 12M from trough", "Positive 12M", "Beat S&P 12M"]].mean().reset_index()
    avg["Crashes"] = ds.groupby("Weights").size().values
    md += md_table(avg.to_dict("records"), ["Weights", "Crashes", "Median fall", "Back within 12M", "Median 12M from trough", "Mean 12M from trough", "Positive 12M", "Beat S&P 12M"],
                   {"Crashes": "int", "Median fall": "pct", "Back within 12M": "pct0", "Median 12M from trough": "pct", "Mean 12M from trough": "pct", "Positive 12M": "pct0", "Beat S&P 12M": "pct0"})
    md.append("\n**The portfolio (event-driven rule) through and after each crash:**\n")
    md += md_table(dp.to_dict("records"), ["Episode", "Weights", "Portfolio in the crash (breaker on)", "12M after trough, breaker on", "12M after trough, no breaker", "S&P 12M"],
                   {"Portfolio in the crash (breaker on)": "pct", "12M after trough, breaker on": "pct", "12M after trough, no breaker": "pct", "S&P 12M": "pct"})
    avgp = dp.groupby("Weights")[["Portfolio in the crash (breaker on)", "12M after trough, breaker on", "12M after trough, no breaker"]].mean().reset_index()
    md.append("\n**Average across the crashes:**\n")
    md += md_table(avgp.to_dict("records"), ["Weights", "Portfolio in the crash (breaker on)", "12M after trough, breaker on", "12M after trough, no breaker"],
                   {"Portfolio in the crash (breaker on)": "pct", "12M after trough, breaker on": "pct", "12M after trough, no breaker": "pct"})
    ds.to_csv(out / "crash_recovery_stocks.csv", index=False)
    dp.to_csv(out / "crash_recovery_portfolio.csv", index=False)
    return md


# ──────────────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default=str(ROOT / "backtest" / "cache" / "panel.parquet"))
    ap.add_argument("--results-dir", default=str(ROOT / "backtest" / "results"))
    ap.add_argument("--n-sweep", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dd-cap", type=float, default=-0.30, help="max drawdown allowed in the weight rule (Raul: -0.30)")
    ap.add_argument("--focus", default="", help="comma-separated weight vectors to break down, e.g. 50/50/0/0/0/0,22/35/24/6/7/6")
    ap.add_argument("--lists", default="G10.Q75,G15.Q75.G67,G15.Q75.G50,G20.Q75.G50,50/50/0/0/0/0,20/15/15/10/15/10", help="rules to list at the last month-end (lists_latest.md)")
    ap.add_argument("--crash-vectors", default="20/15/15/10/15/10,50/50/0/0/0/0,30/30/25/5/5/0,30/30/20/10/10/0,35/35/25/2.5/2.5/0,22/35/24/6/7/6,0/0/33/33/0/33,G20.Q50,G15.Q50,G10.Q50,G20.Q33,G20+Q50,Q30.G33,G20,G20.Q50.G50,G25.Q50.G50,G20.Q50.B50,G10.Q75,G10.Q67,G15.Q75,G15.Q67,G20.Q75.G50,G15.Q75.G67,G15.Q75.G50",
                    help="weight vectors for the all-weather crash test")
    args = ap.parse_args()
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p = load_panel(Path(args.panel))
    dates = sorted(p["date"].unique())
    print(f"[panel] {len(p)} rows, {p['ticker'].nunique()} tickers, {len(dates)} month-ends {pd.Timestamp(dates[0]).date()} → {pd.Timestamp(dates[-1]).date()}")
    md = [f"# Panel analysis — actions, weights, exclusions, circuit breaker\n",
          f"Panel: {p['ticker'].nunique()} tickers × {len(dates)} month-ends ({pd.Timestamp(dates[0]).date()} → {pd.Timestamp(dates[-1]).date()}); "
          f"{int(p['scored'].sum())} scored month-rows. Same caveats as summary.md: today's universe (survivorship), no costs, US fundamentals only, monthly granularity.\n"]
    m = Mats(p)
    a_md, a_df = event_study(p)
    md += a_md
    a_df.to_csv(out / "actions_events.csv", index=False)
    a2_md, a2_df, ev_series = event_portfolios(p, m)
    md += a2_md
    a2_df.to_csv(out / "actions_portfolios.csv", index=False)
    print(f"[actions] done {time.time() - t0:.0f}s")
    b_md, b_df = weight_sweep(p, m, args.n_sweep, args.seed, args.dd_cap)
    md += b_md
    if len(b_df):
        b_df.to_csv(out / "weight_sweep.csv", index=False)
    print(f"[weights] done {time.time() - t0:.0f}s")
    c_md, c_df = exclusions(p)
    md += c_md
    c_df.to_csv(out / "exclusions.csv", index=False)
    d_md, d_df = breaker(p, m, ev_series)
    md += d_md
    d_df.to_csv(out / "circuit_breaker.csv", index=False)
    f_md, f_df = financials_lane(p, m)
    md += f_md
    if len(f_df):
        f_df.to_csv(out / "financials_lane.csv", index=False)
    e_md, e_df = coverage(p)
    md += e_md
    e_df.to_csv(out / "coverage_by_year.csv")
    pd.DataFrame(ev_series).to_csv(out / "event_monthly_returns.csv")
    try:
        try:
            md += current_lists(p, [x.strip() for x in args.lists.split(",") if x.strip()], out)
        except Exception as ex:                      # never let the listing stop the analysis
            print(f"[lists] failed: {ex!r}")
        try:
            t_l = time.time()
            md += legend_study(p, out)
            print(f"[legend] done in {time.time() - t_l:.0f}s")
        except Exception as ex:
            import traceback; traceback.print_exc()
            print(f"[legend] failed: {ex!r}")
        cv = {spec: spec for spec in [x.strip() for x in args.crash_vectors.split(",") if x.strip()]}   # labels; selection.member_mask parses them
        md += crash_recovery(p, m, cv, out)
        print(f"[crash] done {time.time() - t0:.0f}s")
    except Exception as ex:
        import traceback
        traceback.print_exc()
        md.append(f"\n## G. All-weather test — failed: {ex}\n")
    for spec in [x.strip() for x in args.focus.split(",") if x.strip()]:
        try:
            wv = np.array([float(x) for x in spec.split("/")], dtype=float)
            if len(wv) != 6:
                raise ValueError("six weights expected")
            md += breakdown(p, m, wv, spec, out)
            print(f"[breakdown] {spec} done {time.time() - t0:.0f}s")
        except Exception as ex:
            print(f"[breakdown] {spec} failed: {ex}")
    (out / "analysis.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[done] analysis.md written in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
