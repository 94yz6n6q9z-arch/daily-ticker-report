#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gc_report.py — Section 7 v2 for the daily report: ranked Compounder table + state machine
=======================================================================================

Replaces the "Three-Star" gate list with:
  1. a scoreboard (how the top-25 list of 1 / 3 / 6 months ago performed vs the S&P 500),
  2. the top-25 ranked by Compounder Score with technical state and reasons,
  3. state changes today among the top 150 (new buy states, new Caution/Exit) and
     Caution/Exit on watchlist names,
  4. a short evidence-based moat brief for the top names (weekly, cached).

Persists:
  docs/gc_scores_latest.json   full ranked table for the day (used for Δrank + state changes)
  docs/picks_history.jsonl     one line per day per top-50 name (date, rank, score, state, close, spx)
  docs/gc_moat_cache.json      moat rubric answers, refreshed every 30 days

All scoring comes from gc_score.py — the same code the backtest runs.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

import gc_score as gs

GC_REPORT_VERSION = "2.4.0"   # 2.4.0: section renumbered behind the book (gc_book.py); 2.3.0: financials lane table
TOP_TABLE = 25
FIN_TABLE = 10          # financials lane rows shown
TOP_TRACK = 50          # names persisted to picks_history.jsonl per day
TOP_WATCH = 150         # names whose state changes are reported
MOAT_TOP = 40
MOAT_TTL_DAYS = 30

_TBL_CSS = ("<style>table.tblauto{table-layout:auto;width:100%;border-collapse:collapse;margin:8px 0;}"
            "table.tblauto th,table.tblauto td{border:1px solid #e5e7eb;padding:5px 7px;vertical-align:top;font-size:13px;}"
            "table.tblauto th{background:#f6f8fa;font-weight:600;white-space:nowrap;}"
            "table.tblauto td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;}"
            "table.tblauto td.txt{white-space:nowrap;}</style>")


# ──────────────────────────────────────────────────────────────────────────────
def _fmt_pct(x, digits=0, sign=True) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    return f"{x * 100:{'+' if sign else ''}.{digits}f}%"


def _fmt_num(x, digits=0) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    return f"{x:.{digits}f}"


def _html_table(headers: List[str], rows: List[List[str]], numeric: Optional[set] = None) -> str:
    numeric = numeric or set()
    out = [_TBL_CSS, '<div style="overflow-x:auto"><table class="tblauto"><thead><tr>']
    out += [f"<th>{h}</th>" for h in headers]
    out.append("</tr></thead><tbody>")
    for r in rows:
        out.append("<tr>")
        for i, c in enumerate(r):
            cls = "num" if headers[i] in numeric else "txt"
            out.append(f'<td class="{cls}">{c}</td>')
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def _clean(v):
    """JSON-safe scalar: NaN/NaT -> None, numpy -> python."""
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except Exception:
        pass
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


def _load_json(p: Path, default):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default


def _spx_series(ohlcv: Dict[str, pd.DataFrame]) -> Optional[pd.Series]:
    for k in ("^GSPC", "SPY"):
        if k in ohlcv and ohlcv[k] is not None and not ohlcv[k].empty:
            return ohlcv[k]["Close"]
    try:
        import yfinance as yf
        d = yf.download("^GSPC", period="2y", interval="1d", auto_adjust=True, progress=False)
        if d is not None and not d.empty:
            c = d["Close"]
            if isinstance(c, pd.DataFrame):
                c = c.iloc[:, 0]
            c.index = pd.to_datetime(c.index).tz_localize(None)
            return c
    except Exception as ex:
        print(f"[gc_report] ^GSPC download failed: {ex}")
    return None


# ──────────────────────────────────────────────────────────────────────────────
# Moat rubric (evidence-based, cached)
# ──────────────────────────────────────────────────────────────────────────────
def _parse_json_text(raw: str) -> Optional[dict]:
    raw = (raw or "").strip().strip("`").strip()
    if raw.lower().startswith("json"):
        raw = raw[4:].strip()
    i, j = raw.find("{"), raw.rfind("}")
    if i >= 0 and j > i:
        raw = raw[i:j + 1]
    try:
        return json.loads(raw)
    except Exception:
        return None


def _openai_json(prompt: str, max_tokens: int = 260) -> Optional[dict]:
    """Moat rubric call. Model = GC_MOAT_MODEL, else OPENAI_MODEL (gpt-5.2 in the daily job), else gpt-4o-mini.
    Reasoning models go through the Responses API (same path scan.py uses for the executive summary);
    others through chat completions. Any failure returns None and the table shows '–'."""
    import urllib.request as _req
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    model = (os.environ.get("GC_MOAT_MODEL") or os.environ.get("OPENAI_MODEL") or "gpt-4o-mini").strip()
    model = model.lower().replace(" ", "-")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    try:
        if model.startswith(("gpt-5", "o1", "o3", "o4")):
            body = {"model": model, "instructions": "Answer with a single JSON object and nothing else.",
                    "input": prompt, "max_output_tokens": max_tokens * 6, "reasoning": {"effort": "low"},
                    "text": {"verbosity": "low"}}
            req = _req.Request("https://api.openai.com/v1/responses", data=json.dumps(body).encode("utf-8"), headers=headers)
            with _req.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read())
            text = data.get("output_text") or ""
            if not text:
                for item in data.get("output", []) or []:
                    for c in item.get("content", []) or []:
                        if c.get("type") in ("output_text", "text") and c.get("text"):
                            text += c["text"]
            return _parse_json_text(text)
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.1,
                   "max_tokens": max_tokens, "response_format": {"type": "json_object"}}
        req = _req.Request("https://api.openai.com/v1/chat/completions", data=json.dumps(payload).encode("utf-8"), headers=headers)
        with _req.urlopen(req, timeout=40) as resp:
            data = json.loads(resp.read())
        return _parse_json_text(data["choices"][0]["message"]["content"])
    except Exception as ex:
        print(f"  [gc_report/moat] {model}: {ex}")
        return None


def moat_rubric(row: pd.Series) -> Optional[dict]:
    """Ask for moat TYPE + evidence + best competitor + runway + confidence, from a fact sheet."""
    facts = (
        f"Company: {row.get('name')} ({row.name})\n"
        f"Sector / industry: {row.get('sector')} / {row.get('industry')}\n"
        f"Revenue growth: latest quarter {_fmt_pct(row.get('g_q'))}, TTM {_fmt_pct(row.get('g_ttm'))}, 3-year CAGR {_fmt_pct(row.get('g_3y'))}\n"
        f"Share of last 8 quarters with >=15% growth: {_fmt_pct(row.get('share15_8q'), sign=False)}\n"
        f"Gross margin TTM {_fmt_pct(row.get('gm_ttm'), 1, False)} (change vs prior year {_fmt_pct(row.get('gm_chg'), 1)}); "
        f"operating margin change {_fmt_pct(row.get('om_chg'), 1)}; FCF margin {_fmt_pct(row.get('fcf_margin'), 1, False)}; ROIC {_fmt_pct(row.get('roic'), 0, False)}\n"
        f"EPS surprise avg last 4Q {_fmt_pct(row.get('sue4'), 1)}; quarters beating both lines {_fmt_pct(row.get('dual4'), 0, False)}; "
        f"diluted share count change 1y {_fmt_pct(row.get('share_chg_1y'), 1)}\n"
        f"Market cap USD {_fmt_num((row.get('mcap_usd') or 0) / 1e9, 1)} bn\n"
    )
    prompt = (
        facts + "\n"
        "You are a sceptical equity analyst. Using ONLY the facts above plus your knowledge of the company's market, answer in JSON:\n"
        "{\"moat_type\": one of [\"network effects\",\"switching costs\",\"cost scale\",\"intangibles/IP\",\"efficient scale\",\"none\"],\n"
        " \"evidence\": [two short items, each citing a number from the facts],\n"
        " \"best_competitor\": \"name\", \"why_ahead\": \"<=20 words, or why NOT ahead\",\n"
        " \"runway\": \"<=20 words on how much larger the addressable market is than current revenue\",\n"
        " \"red_flags\": \"<=15 words (cyclical peak, customer concentration, dilution, margin decline) or 'none'\",\n"
        " \"confidence\": integer 0-5 (5 = durable moat with clear evidence, 0 = no moat)}\n"
        "Be stingy: a fast grower with falling gross margin or a cyclical at peak margins gets confidence <= 2."
    )
    return _openai_json(prompt)


def refresh_moat_cache(table: pd.DataFrame, cache_path: Path, today: dt.date, max_calls: int = MOAT_TOP) -> Dict[str, Any]:
    cache = _load_json(cache_path, {})
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        return cache
    calls = 0
    for t, row in table.head(MOAT_TOP).iterrows():
        ent = cache.get(t)
        if ent and ent.get("date"):
            try:
                if (today - dt.date.fromisoformat(ent["date"])).days < MOAT_TTL_DAYS:
                    continue
            except Exception:
                pass
        if calls >= max_calls:
            break
        res = moat_rubric(row)
        calls += 1
        if res:
            res["date"] = today.isoformat()
            cache[t] = res
    try:
        cache_path.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")
    except Exception as ex:
        print(f"[gc_report] moat cache write failed: {ex}")
    return cache


# ──────────────────────────────────────────────────────────────────────────────
# Scoreboard from picks_history.jsonl
# ──────────────────────────────────────────────────────────────────────────────
def _scoreboard(history_path: Path, today: dt.date, closes_today: Dict[str, float], spx_today: Optional[float]) -> str:
    lines = []
    try:
        for ln in history_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                lines.append(json.loads(ln))
    except Exception:
        return "_Scoreboard: no history yet — the list grades itself from the first month onwards._\n"
    if not lines:
        return "_Scoreboard: no history yet._\n"
    h = pd.DataFrame(lines)
    if "list" in h.columns:
        h = h[h["list"].isna()]
    h["date"] = pd.to_datetime(h["date"]).dt.date
    rows = []
    for label, days in (("1M", 30), ("3M", 91), ("6M", 182)):
        target = today - dt.timedelta(days=days)
        past_dates = sorted(d for d in h["date"].unique() if d <= target)
        if not past_dates:
            continue
        d0 = past_dates[-1]
        if (target - d0).days > 10:
            continue
        sel = h[(h["date"] == d0) & (h["rank"] <= TOP_TABLE)]
        rets, exc = [], []
        spx0 = sel["spx"].dropna().iloc[0] if sel["spx"].notna().any() else None
        for _, r in sel.iterrows():
            c1 = closes_today.get(r["ticker"])
            if c1 and r.get("close"):
                ret = c1 / r["close"] - 1.0
                rets.append(ret)
                if spx0 and spx_today:
                    exc.append(ret - (spx_today / spx0 - 1.0))
        if rets:
            rows.append([label, str(d0), str(len(rets)), _fmt_pct(float(np.median(rets)), 1),
                         f"{100 * np.mean([r > 0 for r in rets]):.0f}%",
                         _fmt_pct(float(np.median(exc)), 1) if exc else "–",
                         f"{100 * np.mean([e > 0 for e in exc]):.0f}%" if exc else "–"])
    if not rows:
        return "_Scoreboard: history too short for a 1-month read yet._\n"
    return ("**Scoreboard — how the top-25 list performed** (equal weight, price only):\n\n" +
            _html_table(["Horizon", "List date", "n", "Median return", "% up", "Median excess vs S&P", "% beat S&P"], rows,
                        numeric={"n", "Median return", "% up", "Median excess vs S&P", "% beat S&P"}) + "\n")


# ──────────────────────────────────────────────────────────────────────────────
# Main builder
# ──────────────────────────────────────────────────────────────────────────────
def build_section7_v2(
    gc_state_path: Path,
    ohlcv: Dict[str, pd.DataFrame],
    docs_dir: Path,
    name_resolver: Optional[Callable[[str], str]] = None,
    sector_resolver: Optional[Callable[[str], str]] = None,
    country_resolver: Optional[Callable[[str], str]] = None,
    watchlist: Optional[List[str]] = None,
    today: Optional[dt.date] = None,
) -> str:
    today = today or dt.date.today()
    gc_state = _load_json(Path(gc_state_path), {})
    ec = gc_state.get("earnings_cache", {})
    if not ec:
        return ""
    meta = {}
    for t in ec:
        meta[t] = {"name": name_resolver(t) if name_resolver else None,
                   "sector": sector_resolver(t) if sector_resolver else None}
    table = gs.score_gc_state(ec, asof=today, meta=meta)
    if table.empty:
        return ""
    for t in table.index:
        if not table.at[t, "name"] or table.at[t, "name"] == t:
            table.at[t, "name"] = (name_resolver(t) if name_resolver else t) or t

    # technical states from the OHLCV already downloaded by scan.py
    spx = _spx_series(ohlcv)
    states, extended, closes, dist_hi, rs63 = {}, {}, {}, {}, {}
    for t in table.index:
        d = ohlcv.get(t)
        if d is None or d.empty or len(d) < 60:
            continue
        try:
            dd = d.copy()
            dd.index = pd.to_datetime(dd.index).tz_localize(None) if getattr(dd.index, "tz", None) is not None else pd.to_datetime(dd.index)
            tf = gs.technical_frame(dd, spx)
            st, ext = gs.state_series(tf)
            states[t] = st.iloc[-1] if len(tf) >= 200 else "Base (short history)"
            extended[t] = bool(ext.iloc[-1])
            closes[t] = float(tf["close"].iloc[-1])
            dist_hi[t] = float(tf["dd252"].iloc[-1]) if np.isfinite(tf["dd252"].iloc[-1]) else None
            rs63[t] = float(tf["rs63"].iloc[-1]) if np.isfinite(tf["rs63"].iloc[-1]) else None
        except Exception as ex:
            print(f"[gc_report] tech {t}: {ex}")
    table["state"] = pd.Series(states, dtype=object).reindex(table.index)
    table["state"] = table["state"].where(table["state"].notna(), None)
    table["extended"] = pd.Series(extended).reindex(table.index)
    table["close"] = pd.Series(closes)
    table["dist_52w_high"] = pd.Series(dist_hi)
    table["rs63"] = pd.Series(rs63)
    spx_today = float(spx.dropna().iloc[-1]) if spx is not None and len(spx.dropna()) else None

    if "lane" not in table.columns:
        table["lane"] = "core"
    table["lane"] = table["lane"].fillna("core")
    scored_all = table[table["status"] == "scored"].sort_values("compounder_score", ascending=False)
    scored = scored_all[scored_all["lane"] == "core"]                      # the Compounders list (unchanged by the lane)
    fin = scored_all[scored_all["lane"] == "financials"]                   # banks / insurers / brokers, own ranking

    # previous day's table for Δrank and state changes
    latest_path = docs_dir / "gc_scores_latest.json"
    prev = _load_json(latest_path, {})
    prev_rank = {k: v.get("rank") for k, v in prev.get("rows", {}).items()}
    prev_state = {k: v.get("state") for k, v in prev.get("rows", {}).items()}

    # moat rubric (weekly cache)
    moat = refresh_moat_cache(scored, docs_dir / "gc_moat_cache.json", today)

    # ── persist today's table ──
    rows_out = {}
    for t, r in scored_all.iterrows():
        rows_out[t] = {"rank": int(r["rank"]), "lane": str(r.get("lane") or "core"), "score": round(float(r["compounder_score"]), 2),
                       "coverage": round(float(r["coverage"]), 2), "state": _clean(r.get("state")),
                       "close": _clean(r.get("close")), "name": _clean(r.get("name")), "sector": _clean(r.get("sector")),
                       "sub": {k: (None if pd.isna(r.get(k)) else round(float(r.get(k)), 1)) for k in gs.WEIGHTS}}
    try:
        latest_path.write_text(json.dumps({"date": today.isoformat(), "version": GC_REPORT_VERSION,
                                           "n_scored": int(len(scored_all)), "n_core": int(len(scored)), "n_financials": int(len(fin)),
                                           "n_total": int(len(table)), "spx": spx_today, "rows": rows_out}, ensure_ascii=False), encoding="utf-8")
        hist_path = docs_dir / "picks_history.jsonl"
        existing_today = False
        if hist_path.exists():
            with hist_path.open("r", encoding="utf-8") as fh:
                for ln in fh:
                    if ln.startswith('{"date": "%s"' % today.isoformat()):
                        existing_today = True
                        break
        if not existing_today:
            with hist_path.open("a", encoding="utf-8") as fh:
                for t, r in scored.head(TOP_TRACK).iterrows():
                    fh.write(json.dumps({"date": today.isoformat(), "ticker": t, "rank": int(r["rank"]),
                                         "score": round(float(r["compounder_score"]), 2), "state": _clean(r.get("state")),
                                         "close": _clean(r.get("close")), "spx": spx_today}) + "\n")
                for t, r in fin.head(FIN_TABLE).iterrows():
                    fh.write(json.dumps({"date": today.isoformat(), "ticker": t, "rank": int(r["rank"]), "list": "financials",
                                         "score": round(float(r["compounder_score"]), 2), "state": _clean(r.get("state")),
                                         "close": _clean(r.get("close")), "spx": spx_today}) + "\n")
    except Exception as ex:
        print(f"[gc_report] persist failed: {ex}")

    # ── render ──
    md: List[str] = []
    md.append("\n## 10) Compounder universe — ranked by Compounder Score (reference)\n")
    md.append(f"_Scored {len(scored)} of {len(table)} tickers with fundamentals in the core lane, {len(fin)} in the financials lane "
              f"({int((table['status'] == 'excluded').sum())} excluded: energy, utilities, REITs, airlines, shipping, commodity producers; "
              f"{int((table['status'] == 'insufficient data').sum())} with insufficient data). "
              f"Score = percentile-ranked growth level, growth durability, profitability trajectory, returns on capital, "
              f"earnings quality and balance sheet, weights renormalised over what is available (coverage). "
              f"State = technical timing only; it never adds a name to this list._\n")
    md.append(_scoreboard(docs_dir / "picks_history.jsonl", today, closes, spx_today))

    headers = ["#", "Δ", "Ticker", "Name", "Sector", "Score", "Cov", "Rev Q", "Rev TTM", "≥15% (8Q)", "SUE 4Q", "Moat", "State", "52w hi", "Fwd P/E"]
    rows = []
    for t, r in scored.head(TOP_TABLE).iterrows():
        pr_ = prev_rank.get(t)
        delta = "new" if pr_ is None else ("" if int(pr_) == int(r["rank"]) else f"{int(pr_) - int(r['rank']):+d}")
        m = moat.get(t) or {}
        moat_s = f"{m.get('moat_type', '–')} ({m.get('confidence', '–')})" if m else "–"
        st = _clean(r.get("state")) or "–"
        if _clean(r.get("extended")) is True:
            st += " (ext.)"
        rows.append([str(int(r["rank"])), delta, t, str(r.get("name"))[:28], str(r.get("sector_display") or r.get("sector") or "")[:18],
                     _fmt_num(r["compounder_score"], 0), _fmt_num(r["coverage"], 2), _fmt_pct(r.get("g_q")), _fmt_pct(r.get("g_ttm")),
                     _fmt_pct(r.get("share15_8q"), 0, False), _fmt_pct(r.get("sue4"), 1), moat_s, st,
                     _fmt_pct(r.get("dist_52w_high"), 0), _fmt_num(r.get("forward_pe"), 0)])
    md.append(_html_table(headers, rows, numeric={"#", "Δ", "Score", "Cov", "Rev Q", "Rev TTM", "≥15% (8Q)", "SUE 4Q", "52w hi", "Fwd P/E"}))
    md.append("_Δ = rank change vs previous report. Rev Q / TTM = revenue growth YoY. ≥15% (8Q) = share of the last 8 quarters "
              "growing ≥15%. SUE 4Q = average EPS surprise of the last 4 quarters. Moat = rubric type (confidence 0–5), refreshed monthly. "
              "State: Ignition / Pullback-buy / Breakout / Confirmed trend are buy states; Caution / Exit are not; (ext.) = extended above trend._\n")

    # financials lane: banks, insurers, brokers, mortgage finance — own ranking, held for a period, not forever
    if len(fin):
        md.append(f"\n**Financials lane — top {min(FIN_TABLE, len(fin))} of {len(fin)}** (banks, insurers, brokers; scored on growth, "
                  "beats, sector-relative returns on capital and dilution only; trend holdings — exit on Caution/Exit)\n")
        rows_f = []
        for t, r in fin.head(FIN_TABLE).iterrows():
            pr_ = prev_rank.get(t)
            delta = "new" if pr_ is None else ("" if int(pr_) == int(r["rank"]) else f"{int(pr_) - int(r['rank']):+d}")
            st = _clean(r.get("state")) or "–"
            if _clean(r.get("extended")) is True:
                st += " (ext.)"
            rows_f.append([str(int(r["rank"])), delta, t, str(r.get("name"))[:28], str(r.get("industry") or "")[:22],
                           _fmt_num(r["compounder_score"], 0), _fmt_num(r["coverage"], 2), _fmt_pct(r.get("g_q")), _fmt_pct(r.get("g_ttm")),
                           _fmt_pct(r.get("share15_8q"), 0, False), _fmt_pct(r.get("sue4"), 1), st, _fmt_pct(r.get("dist_52w_high"), 0)])
        md.append(_html_table(["#", "Δ", "Ticker", "Name", "Industry", "Score", "Cov", "Rev Q", "Rev TTM", "≥15% (8Q)", "SUE 4Q", "State", "52w hi"], rows_f,
                              numeric={"#", "Δ", "Score", "Cov", "Rev Q", "Rev TTM", "≥15% (8Q)", "SUE 4Q", "52w hi"}))

    # state changes among the top 150
    top150 = scored.head(TOP_WATCH)
    new_buy, new_risk = [], []
    for t, r in top150.iterrows():
        st, ps = _clean(r.get("state")), prev_state.get(t)
        if st in gs.BUY_STATES and ps not in gs.BUY_STATES and ps is not None:
            new_buy.append(f"{t} ({int(r['rank'])}) → {st}")
        if st in ("Caution", "Exit") and ps not in ("Caution", "Exit") and ps is not None:
            new_risk.append(f"{t} ({int(r['rank'])}) → {st}")
    md.append("**State changes today (top 150 by score):**\n")
    md.append(f"- New buy states: {', '.join(new_buy) if new_buy else '_none_'}")
    md.append(f"- New Caution / Exit: {', '.join(new_risk) if new_risk else '_none_'}")
    buy_now = top150[top150["state"].isin(gs.BUY_STATES)]
    md.append(f"- In a buy state now: {len(buy_now)} of {len(top150)} — "
              + ", ".join(f"{t} ({int(r['rank'])}, {r['state']})" for t, r in buy_now.head(30).iterrows()) + "\n")

    # ── Inflection candidates: growth turning sharply up AND the tape confirms ──
    # Backtest (2014–2026): this list caught 60% of doubling runs before half the move
    # vs 30% for the score-gated list; the two together 63%. No coverage requirement.
    try:
        tbl = table.copy()
        for c in ("g_q", "accel", "latest_surprise", "n_rev_quarters"):
            if c not in tbl.columns:
                tbl[c] = np.nan
            tbl[c] = pd.to_numeric(tbl[c], errors="coerce")
        infl = tbl[gs.inflection_mask(tbl)].copy()
        infl["_sort"] = infl["g_q"].fillna(0) + 0.5 * infl["accel"].fillna(0).clip(lower=0) + infl["latest_surprise"].fillna(0).clip(lower=0)
        infl = infl.sort_values("_sort", ascending=False)
        md.append(f"**Inflection candidates — buy state + accelerating growth ({len(infl)} names; shown: top 15):**\n")
        md.append("_Latest-quarter revenue growth ≥40%, or growth ≥15% and accelerating ≥15 pp vs the prior quarter, or growth ≥10% with a latest EPS "
                  "surprise ≥10%, with the stock in a buy state. This is the early-catch list: it includes names with too little history for a full score._\n")
        rows_i = []
        for t, r in infl.head(15).iterrows():
            sc_ = r.get("compounder_score")
            rows_i.append([t, str(r.get("name"))[:28], str(r.get("sector_display") or r.get("sector") or "")[:18], _fmt_pct(r.get("g_q")), _fmt_pct(r.get("accel")),
                           _fmt_pct(r.get("latest_surprise"), 1), (f"{sc_:.0f} (#{int(r['rank'])})" if pd.notna(sc_) else str(r.get("status"))),
                           _clean(r.get("state")) or "–", _fmt_pct(r.get("dist_52w_high"), 0), _fmt_num(r.get("forward_pe"), 0)])
        if rows_i:
            md.append(_html_table(["Ticker", "Name", "Sector", "Rev Q", "Accel", "EPS surprise", "Score (rank)", "State", "52w hi", "Fwd P/E"], rows_i,
                                  numeric={"Rev Q", "Accel", "EPS surprise", "52w hi", "Fwd P/E"}))
        else:
            md.append("_none today_\n")
        # persist inflection names in the history too (list = "inflection")
        try:
            hist_path = docs_dir / "picks_history.jsonl"
            already = False
            if hist_path.exists():
                with hist_path.open("r", encoding="utf-8") as fh:
                    for ln in fh:
                        if ln.startswith('{"date": "%s"' % today.isoformat()) and '"list": "inflection"' in ln:
                            already = True
                            break
            if not already:
                with hist_path.open("a", encoding="utf-8") as fh:
                    for t, r in infl.head(TOP_TRACK).iterrows():
                        fh.write(json.dumps({"date": today.isoformat(), "list": "inflection", "ticker": t,
                                             "rank": int(r["rank"]) if pd.notna(r.get("rank")) else None,
                                             "score": (None if pd.isna(r.get("compounder_score")) else round(float(r["compounder_score"]), 2)),
                                             "state": _clean(r.get("state")), "close": _clean(r.get("close")), "spx": spx_today}) + "\n")
        except Exception as ex:
            print(f"[gc_report] inflection persist failed: {ex}")
    except Exception as ex:
        print(f"[gc_report] inflection list failed: {ex}")

    # watchlist risk
    if watchlist:
        wl_rows = []
        for t in watchlist:
            d = ohlcv.get(t)
            if d is None or d.empty or len(d) < 200:
                continue
            try:
                dd = d.copy()
                dd.index = pd.to_datetime(dd.index).tz_localize(None) if getattr(dd.index, "tz", None) is not None else pd.to_datetime(dd.index)
                tf = gs.technical_frame(dd, spx)
                st, ext = gs.state_series(tf)
                s_now = st.iloc[-1]
                sc_ = table.loc[t]["compounder_score"] if t in table.index and pd.notna(table.loc[t].get("compounder_score")) else None
                rk = table.loc[t]["rank"] if t in table.index and pd.notna(table.loc[t].get("rank")) else None
                wl_rows.append([t, s_now + (" (ext.)" if bool(ext.iloc[-1]) else ""), _fmt_pct(float(tf["dd252"].iloc[-1])),
                                _fmt_pct(float(tf["rs63"].iloc[-1])) if np.isfinite(tf["rs63"].iloc[-1]) else "–",
                                (f"{sc_:.0f} (#{int(rk)})" if sc_ is not None else (table.loc[t]["status"] if t in table.index else "–"))])
            except Exception:
                continue
        if wl_rows:
            md.append("**Watchlist — technical state and score:**\n")
            md.append(_html_table(["Ticker", "State", "vs 52w high", "3M rel. S&P", "Compounder score (rank)"], wl_rows,
                                  numeric={"vs 52w high", "3M rel. S&P"}))

    # moat briefs for the top 10
    briefs = []
    for t, r in scored.head(10).iterrows():
        m = moat.get(t)
        if not m:
            continue
        ev = m.get("evidence")
        ev_s = "; ".join(ev) if isinstance(ev, list) else str(ev or "")
        briefs.append(f"- **{t} — {r.get('name')}**: {m.get('moat_type', '–')} (confidence {m.get('confidence', '–')}/5). "
                      f"{ev_s} Best competitor: {m.get('best_competitor', '–')} — {m.get('why_ahead', '')} "
                      f"Runway: {m.get('runway', '')} Red flags: {m.get('red_flags', 'none')}.")
    if briefs:
        md.append("\n**Moat briefs (top 10, evidence-based rubric):**\n")
        md.extend(briefs)
    md.append("")
    return "\n".join(md)
