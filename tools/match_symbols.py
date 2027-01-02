"""Match every universe name to its Yahoo and FMP symbols by identity — never by a string rule alone.

Raul, 1 Jan 2027 17:42 MTY: "matching the names from MSCI may not match directly FMP or Yahoo coding … cross check and do a
proper match … typical issues like points or letters at the end of tickers".

The universe comes from the iShares MSCI World / EM holdings files (config/msci_*_classification.csv): company name, ISIN,
exchange and the fund's raw ticker, turned into a Yahoo ticker by rules (universe.py). Rules fail quietly — a dot or a space in
a share-class ticker, a numeric local code, a renamed company — and a failed match either drops the name (no prices) or, worse,
points at a different company. This tool checks each name three ways and records the evidence:

  Yahoo   does the ticker have prices in the backtest's cache, and does Yahoo's own search for the ISIN return that ticker?
          When the ticker has no prices, the ISIN search's symbol on the home exchange is the suggested replacement.
  FMP     search by ISIN first; then the rule's symbol and its usual variants (dot / dash / nothing in share classes, leading
          zeros, sister suffixes). A candidate is accepted on identity: the same ISIN, or the same company name AND the same
          price as Yahoo on the same day. A candidate with another ISIN and another name is a conflict — the rule's symbol
          belongs to a different company — and is rejected.
  Data    the accepted FMP symbol must return quarterly income statements.

Run in Actions (backtest workflow, mode = tool; FMP and Yahoo are not reachable from the workspace):
    python tools/match_symbols.py --out backtest/results_symbol_match [--sample 6] [--per-min 500] [--no-yahoo-search]

Writes symbol_map.csv (one row per universe name, with the evidence), match_report.md, and raw samples of each endpoint's
answer (no key, no URL). Nothing under config/ is changed: the reviewed map is committed by hand.
"""
from __future__ import annotations

import argparse
import datetime as dt
import difflib
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backtest"))

import run_backtest as rb          # noqa: E402
import universe as U               # noqa: E402

STOP = set("LTD LIMITED INC INCORPORATED CORP CORPORATION CO COMPANY PLC SA AG NV SE ASA AB OYJ SPA HOLDINGS HOLDING GROUP GRP CLASS "
           "A B C ADR ADS GDR PREF PFD ORD REGISTERED REG SHS SHARES NON VOTING SUBORDINATE THE OF AND DE S BHD TBK PT PCL PUBLIC JSC "
           "PJSC KK N V R H UNITS UNIT TRUST REIT I T AS ABP SAB CV NPV ON PN NM FPO SW".split())
# sister suffixes: the same market under another code (Yahoo and FMP do not always agree)
SISTERS = {"AE": ["AE", "AD", "DU"], "AD": ["AD", "AE"], "DU": ["DU", "AE"], "NS": ["NS", "BO"], "BO": ["BO", "NS"], "KS": ["KS", "KQ"],
           "KQ": ["KQ", "KS"], "TW": ["TW", "TWO"], "TWO": ["TWO", "TW"], "L": ["L", "IL"], "TO": ["TO", "NE", "V"], "DE": ["DE", "F"],
           "SS": ["SS", "SZ"], "SZ": ["SZ", "SS"], "SR": ["SR", "SAU"], "CA": ["CA"], "SA": ["SA"], "MX": ["MX"]}


# columns that come from the vendor's company profile: used for the match, never written to the (public) repository
PUBLIC_DROP = ["fmp_name", "fmp_isin", "fmp_last_px", "yahoo_last"]

def tokens(x: Any) -> List[str]:
    x = unicodedata.normalize("NFKD", str(x or "")).encode("ascii", "ignore").decode().upper()
    x = re.sub(r"[^A-Z0-9 ]+", " ", x)
    return [t for t in x.split() if t not in STOP]


def name_score(a: Any, b: Any) -> float:
    """0 … 1: how alike two company names are, tolerant of cut-off names (the MSCI file cuts at 34 characters) and of legal
    suffixes. Abbreviations (ICBC, KEPCO) score low — which is why the ISIN is the first test and the name only the second."""
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0
    r = difflib.SequenceMatcher(None, " ".join(ta), " ".join(tb)).ratio()
    hit = sum(1 for x in ta if any(x == y or (len(x) >= 4 and len(y) >= 4 and (y.startswith(x) or x.startswith(y))) for y in tb))
    return float(max(r, min(1.0, hit / max(1, min(len(ta), len(tb))))))


def split(t: str) -> Tuple[str, str]:
    return tuple(t.rsplit(".", 1)) if "." in t else (t, "")          # type: ignore[return-value]


def isin_code(isin: str, sfx: str) -> Optional[str]:
    """The local exchange code that some ISINs carry inside them: Malaysia MYL1295OO004 -> 1295, Korea KR7005930003 -> 005930,
    Taiwan TW0002330008 -> 2330. None where the ISIN does not embed the code."""
    isin = (isin or "").upper()
    if sfx == "KL" and isin.startswith("MYL") and len(isin) == 12:
        return isin[3:7]
    if sfx in ("KS", "KQ") and isin.startswith("KR7") and len(isin) == 12:
        return isin[3:9]
    if sfx in ("TW", "TWO") and isin.startswith("TW000") and len(isin) == 12:
        return isin[5:9]
    return None


def fmp_candidates(ticker: str, isin: str = "") -> List[str]:
    """the rule's FMP symbol first, then the usual variants"""
    out: List[str] = []

    def add(x: str) -> None:
        x = x.strip()
        if x and x not in out:
            out.append(x)
    add(rb.backtest_fmp_symbol(ticker))
    base, sfx = split(ticker)
    base = base.replace(" ", "-")
    bases = [base]
    if "-" in base:
        bases += [base.replace("-", "."), base.replace("-", "")]
    if sfx == "HK" and base.isdigit():
        bases += [base.lstrip("0").zfill(4), base.lstrip("0"), base.zfill(5)]
    if sfx in ("KS", "KQ") and base.isdigit():
        bases += [base.zfill(6)]
    code = isin_code(isin, sfx)
    if code:
        bases.insert(0, code)
    for s in (SISTERS.get(sfx) or [sfx]):              # every spelling on the home suffix first, then the sister suffixes
        for b in bases:
            add(f"{b}.{s}" if s else b)
    return out[:9]


class Yahoo:
    """Yahoo's public symbol search, used with an ISIN. Best effort: a refusal is recorded, never fatal."""

    def __init__(self, gap: float = 0.35, budget_s: float = 1500.0):
        self.gap, self._last, self.ok, self.fail, self.blocked = gap, 0.0, 0, 0, False
        self.streak, self.spent, self.budget_s = 0, 0.0, budget_s        # consecutive refusals; seconds spent; the most this run may spend on Yahoo
        try:
            import requests  # noqa: PLC0415
            self.s = requests.Session()
            self.s.headers.update({"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
                                   "Accept": "application/json"})
        except Exception:  # noqa: BLE001
            self.s = None

    def search(self, q: str) -> Optional[List[Dict[str, Any]]]:
        """One try and one quick retry. Eight refusals in a row, or the time budget spent, switch the search off for the run:
        a refused search must never stall the match (the first run waited minutes per name on Yahoo's 429s)."""
        if self.s is None or self.blocked:
            return None
        t_in = time.time()
        code = None
        for attempt in range(2):
            wait = self.gap - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                r = self.s.get("https://query2.finance.yahoo.com/v1/finance/search",
                               params={"q": q, "quotesCount": 10, "newsCount": 0, "enableFuzzyQuery": "false"}, timeout=10)
                code = r.status_code
                if code == 200:
                    self.ok += 1
                    self.streak = 0
                    self.spent += time.time() - t_in
                    return [x for x in (r.json().get("quotes") or []) if isinstance(x, dict)]
                time.sleep(2.0 if code in (429, 999) else 1.0)
            except Exception:  # noqa: BLE001
                time.sleep(1.0)
        self.fail += 1
        self.streak += 1
        self.spent += time.time() - t_in
        if self.streak >= 8 or self.spent > self.budget_s:
            self.blocked = True
            print(f"[yahoo] ISIN search switched off for this run after {self.ok} answers and {self.fail} refusals "
                  f"(last status {code}; {self.spent:.0f}s spent)")
        return None


def first(body: Any) -> Dict[str, Any]:
    if isinstance(body, list) and body and isinstance(body[0], dict):
        return body[0]
    if isinstance(body, dict) and "_error" not in body:
        return body
    return {}


def yahoo_close(ticker: str) -> Optional[pd.Series]:
    p = rb._price_path(ticker)
    if not p.exists():
        return None
    try:
        d = pd.read_parquet(p)
        c = d["Close"].dropna().astype("float64")
        c.index = pd.to_datetime(c.index)
        return c if len(c) else None
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample", type=int, default=0, help="names per exchange suffix (0 = every name)")
    ap.add_argument("--per-min", type=int, default=240)
    ap.add_argument("--no-yahoo-search", action="store_true")
    ap.add_argument("--only-nonus", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    key = os.environ.get("FMP_API_KEY", "").strip()
    klass = os.environ.get("GC_FMP_KEY_CLASS", "default")
    fmp = rb.FMP(key, per_min=a.per_min) if key else None
    yh = None if a.no_yahoo_search else Yahoo()

    uni = U.load_universe()
    # the rows the loader dropped (dead-market suffixes, known-dead names) are kept in the report: a better code may revive them
    raw = pd.concat([pd.read_csv(U.MSCI_CSV, dtype=str), pd.read_csv(U.MSCI_EM_CSV, dtype=str)], ignore_index=True)
    dropped = raw[~raw["ISIN"].isin(set(uni["ISIN"]))].copy()
    uni = uni.assign(in_universe=True)
    dropped = dropped.assign(in_universe=False)
    rows_in = pd.concat([uni, dropped], ignore_index=True)
    if a.only_nonus:
        rows_in = rows_in[rows_in["Ticker"].astype(str).str.contains(r"\.")]
    if a.sample:
        rows_in = rows_in.assign(_s=[split(str(t))[1] or "US" for t in rows_in["Ticker"]])
        rows_in = pd.concat([g.iloc[:: max(1, len(g) // a.sample)].head(a.sample) for _, g in rows_in.groupby("_s")], ignore_index=True)
    try:
        ec = json.loads((ROOT / "docs" / "gc_state.json").read_text(encoding="utf-8")).get("earnings_cache", {})
    except Exception:  # noqa: BLE001
        ec = {}
    # the newest date in the price cache (names whose last bar is far behind it are stale)
    last_dates = []
    for t in ("^GSPC", "AAPL", "MSFT"):
        c = yahoo_close(t)
        if c is not None:
            last_dates.append(c.index[-1])
    cache_last = max(last_dates) if last_dates else pd.Timestamp(dt.date.today())
    print(f"[match] {len(rows_in)} names ({int(rows_in['in_universe'].sum())} in the universe); FMP key class: {klass}{'' if fmp else ' (NO KEY)'}; "
          f"price cache to {cache_last.date()}; Yahoo ISIN search: {'on' if yh else 'off'}")

    samples: Dict[str, str] = {}
    res: List[Dict[str, Any]] = []
    t0 = time.time()
    for n, r in enumerate(rows_in.itertuples(index=False)):
        tk, comp, isin = str(r.Ticker), str(r.Company), str(r.ISIN)
        base, sfx = split(tk)
        rec: Dict[str, Any] = {"Ticker": tk, "Company": comp, "ISIN": isin, "Exchange": getattr(r, "Exchange", ""), "RawTicker": getattr(r, "RawTicker", ""),
                               "Country": getattr(r, "Country", ""), "in_universe": bool(r.in_universe)}
        # ── Yahoo
        c = yahoo_close(tk)
        y_last = c.index[-1] if c is not None else None
        rec["yahoo_bars"] = int(len(c)) if c is not None else 0
        rec["yahoo_last"] = str(y_last.date()) if y_last is not None else ""
        rec["yahoo_has_prices"] = bool(c is not None and len(c) >= 60 and (cache_last - y_last).days <= 15)
        e = ec.get(tk) if isinstance(ec.get(tk), dict) else {}
        yname = (e.get("info") or {}).get("short_name")
        rec["yahoo_name"] = yname or ""
        rec["yahoo_name_score"] = round(name_score(comp, yname), 2) if yname else None
        rec["yahoo_isin_hit"], rec["yahoo_suggested"], rec["yahoo_search"] = None, "", ""
        if yh is not None:
            q = yh.search(isin)
            if q is not None:
                syms = [(str(x.get("symbol") or ""), str(x.get("quoteType") or ""), str(x.get("shortname") or x.get("longname") or "")) for x in q]
                rec["yahoo_search"] = "; ".join(f"{s_} ({qt})" for s_, qt, _ in syms)[:240]
                if "yahoo_search" not in samples and q:
                    samples["yahoo_search"] = json.dumps(q[0])[:600]
                rec["yahoo_isin_hit"] = any(s_ == tk for s_, _, _ in syms)
                if not rec["yahoo_isin_hit"]:
                    fam = SISTERS.get(sfx) or [sfx]
                    same = [s_ for s_, qt, _ in syms if qt in ("EQUITY", "") and split(s_)[1] in fam]
                    if same:
                        rec["yahoo_suggested"] = same[0]
        if rec["yahoo_has_prices"] and rec["yahoo_isin_hit"]:
            rec["yahoo_status"] = "confirmed by ISIN"
        elif rec["yahoo_has_prices"] and rec["yahoo_isin_hit"] is None:
            rec["yahoo_status"] = "prices, ISIN search unavailable"
        elif rec["yahoo_has_prices"] and rec["yahoo_suggested"]:
            rec["yahoo_status"] = "REVIEW: prices, but Yahoo files this ISIN under another symbol"
        elif rec["yahoo_has_prices"]:
            rec["yahoo_status"] = "prices, ISIN not in Yahoo's search"
        elif rec["yahoo_suggested"]:
            rec["yahoo_status"] = "NO PRICES — replacement found by ISIN"
        else:
            rec["yahoo_status"] = "NO PRICES — no replacement found"
        # ── FMP
        rec.update({"fmp_rule_symbol": rb.backtest_fmp_symbol(tk), "fmp_symbol": "", "fmp_how": "", "fmp_name": "", "fmp_isin": "", "fmp_name_score": None,
                    "fmp_price_ratio": None, "fmp_status": "no key" if fmp is None else "not found", "fmp_quarters": 0, "fmp_last_quarter": "",
                    "fmp_currency": "", "fmp_filing_dates": None, "fmp_isin_search": ""})
        if fmp is not None:
            cands: List[Tuple[str, str]] = []
            sr = fmp.get("/search-isin", {"isin": isin})
            sr_rows = [x for x in sr if isinstance(x, dict)] if isinstance(sr, list) else []
            if sr_rows and "search_isin" not in samples:
                samples["search_isin"] = json.dumps(sr_rows[0])[:600]
            if isinstance(sr, dict) and "_error" in sr and "search_isin_error" not in samples:
                samples["search_isin_error"] = str(sr["_error"])[:300]
            rec["fmp_isin_search"] = "; ".join(str(x.get("symbol")) for x in sr_rows)[:200]
            rule = rec["fmp_rule_symbol"]
            fam = SISTERS.get(sfx) or [sfx]
            by_isin = [str(x.get("symbol")) for x in sr_rows if x.get("symbol")]
            pick = [s_ for s_ in by_isin if s_ == rule] or [s_ for s_ in by_isin if split(s_)[1] in fam and (sfx or "." not in s_)]
            for s_ in pick[:2]:
                cands.append((s_, "ISIN search"))
            for k_, s_ in enumerate(fmp_candidates(tk, isin)):
                if s_ not in [x for x, _ in cands]:
                    cands.append((s_, "rule" if k_ == 0 else "variant"))
            best: Optional[Dict[str, Any]] = None
            for sym, how in cands[:7]:
                prof = first(fmp.get("/profile", {"symbol": sym}))
                if not prof:
                    continue
                if "profile" not in samples:
                    samples["profile"] = json.dumps(prof)[:900]
                p_isin = str(prof.get("isin") or "").strip().upper()
                p_name = str(prof.get("companyName") or prof.get("name") or "")
                ns = name_score(comp, p_name)
                ratio = None
                if c is not None and len(c):
                    hp = fmp.get("/historical-price-eod/light", {"symbol": sym, "from": str((y_last - pd.Timedelta(days=12)).date()), "to": str(y_last.date())})
                    hp_rows = [x for x in hp if isinstance(x, dict)] if isinstance(hp, list) else []
                    if hp_rows and "price" not in samples:
                        samples["price"] = json.dumps(hp_rows[0])[:300]
                    for x in sorted(hp_rows, key=lambda z: str(z.get("date")), reverse=True):
                        try:
                            d_ = pd.Timestamp(str(x.get("date"))[:10])
                            px = float(x.get("price") if x.get("price") is not None else x.get("close"))
                        except Exception:  # noqa: BLE001
                            continue
                        if d_ in c.index and c.loc[d_] > 0 and px > 0:
                            ratio = float(px / c.loc[d_])
                            break
                f_px, f_dt = None, ""
                if c is None:
                    # no Yahoo prices for the universe ticker: keep FMP's own last close, to test a replacement Yahoo symbol against later
                    hp = fmp.get("/historical-price-eod/light", {"symbol": sym, "from": str((cache_last - pd.Timedelta(days=12)).date()), "to": str(cache_last.date())})
                    hp_rows = sorted([x for x in hp if isinstance(x, dict)] if isinstance(hp, list) else [], key=lambda z: str(z.get("date")), reverse=True)
                    if hp_rows:
                        try:
                            f_px = float(hp_rows[0].get("price") if hp_rows[0].get("price") is not None else hp_rows[0].get("close"))
                            f_dt = str(hp_rows[0].get("date"))[:10]
                        except Exception:  # noqa: BLE001
                            pass
                price_ok = ratio is not None and abs(ratio - 1.0) <= 0.03
                unit = ratio is not None and (abs(ratio - 100.0) <= 3.0 or abs(ratio - 0.01) <= 0.0003)
                if p_isin and p_isin == isin.upper():
                    status = "verified: ISIN + price" if price_ok else ("verified: ISIN (price in another unit)" if unit else
                                                                       ("verified: ISIN" if ratio is None else "REVIEW: ISIN matches, price differs"))
                    rank = 0 if price_ok or unit or ratio is None else 2
                elif ns >= 0.6 and price_ok:
                    status, rank = ("verified: name + price" + (" (FMP carries no ISIN)" if not p_isin else " (another ISIN: a different line of the same company)")), 1
                elif ns >= 0.8:
                    status, rank = "same company by name only (another line, or no price to compare)", 3
                elif ns >= 0.4:
                    status, rank = "REVIEW: name only partly alike", 5
                else:
                    status, rank = "CONFLICT: another company under this symbol", 9
                cand = {"fmp_symbol": sym, "fmp_how": how, "fmp_name": p_name[:60], "fmp_isin": p_isin, "fmp_name_score": round(ns, 2),
                        "fmp_price_ratio": round(ratio, 4) if ratio is not None else None, "fmp_status": status, "_rank": rank,
                        "fmp_profile_currency": str(prof.get("currency") or ""), "fmp_last_px": f_px, "fmp_last_date": f_dt}
                if best is None or rank < best["_rank"]:
                    best = cand
                if how in ("rule",) and rank == 9:
                    rec["fmp_rule_conflict"] = f"{sym} is {p_name[:40]}"
                if rank <= 1:
                    break
            if best is not None:
                rec.update({k: v for k, v in best.items() if not k.startswith("_")})
                if best["_rank"] <= 3:
                    inc = fmp.get("/income-statement", {"symbol": best["fmp_symbol"], "period": "quarter", "limit": 8})
                    inc_rows = [x for x in inc if isinstance(x, dict)] if isinstance(inc, list) else []
                    rec["fmp_quarters"] = len(inc_rows)
                    if inc_rows:
                        rec["fmp_last_quarter"] = str(inc_rows[0].get("date"))[:10]
                        rec["fmp_currency"] = str(inc_rows[0].get("reportedCurrency") or "")
                        rec["fmp_filing_dates"] = bool(inc_rows[0].get("filingDate") or inc_rows[0].get("acceptedDate"))
                    elif isinstance(inc, dict) and "_error" in inc:
                        rec["fmp_statement_error"] = str(inc["_error"])[:80]
            rec["fmp_usable"] = bool(best is not None and best["_rank"] <= 3 and rec["fmp_quarters"] > 0)
            rec["fmp_rule_right"] = bool(rec["fmp_usable"] and rec["fmp_symbol"] == rec["fmp_rule_symbol"])
        res.append(rec)
        if (n + 1) % 100 == 0:
            print(f"[match] {n + 1}/{len(rows_in)} | FMP calls {fmp.calls if fmp else 0} | Yahoo searches ok {yh.ok if yh else 0}, failed {yh.fail if yh else 0} | {time.time() - t0:.0f}s")
            pd.DataFrame(res).drop(columns=PUBLIC_DROP, errors="ignore").to_csv(out / "symbol_map.csv", index=False)
    df = pd.DataFrame(res)
    # names without Yahoo prices whose identity FMP confirmed by ISIN: FMP's symbols follow Yahoo's style, so the matched FMP symbol
    # (or Yahoo's own ISIN hit) is the candidate Yahoo ticker. Download it from Yahoo and hold its close against FMP's.
    df["yahoo_candidate"], df["yahoo_candidate_ratio"], df["yahoo_candidate_ok"] = "", None, False
    if fmp is not None and len(df):
        need = df[(~df["yahoo_has_prices"]) & ((df["yahoo_suggested"].astype(str) != "") | df["fmp_status"].astype(str).str.startswith("verified"))]
        try:
            import yfinance as yf  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            yf = None
        for i_, r_ in need.iterrows():
            _b, _sfx = split(str(r_["Ticker"]))
            _code = isin_code(str(r_["ISIN"]), _sfx)
            cands_y = [x for x in [str(r_["yahoo_suggested"] or ""), str(r_["fmp_symbol"] or ""), (f"{_code}.{_sfx}" if _code else "")] if x and x != "nan"]
            for cy in dict.fromkeys(cands_y):
                if yf is None:
                    break
                try:
                    h = yf.download(cy, period="1mo", interval="1d", auto_adjust=False, progress=False, threads=False)
                    if h is None or h.empty:
                        continue
                    cl = h["Close"]
                    cl = cl.iloc[:, 0] if hasattr(cl, "columns") else cl
                    cl = cl.dropna()
                    cl.index = pd.to_datetime(cl.index).tz_localize(None) if getattr(cl.index, "tz", None) is not None else pd.to_datetime(cl.index)
                except Exception:  # noqa: BLE001
                    continue
                if not len(cl):
                    continue
                ratio_ = None
                if r_.get("fmp_last_px") and r_.get("fmp_last_date") and pd.Timestamp(r_["fmp_last_date"]) in cl.index:
                    ratio_ = float(r_["fmp_last_px"]) / float(cl.loc[pd.Timestamp(r_["fmp_last_date"])])
                df.at[i_, "yahoo_candidate"] = cy
                df.at[i_, "yahoo_candidate_ratio"] = round(ratio_, 4) if ratio_ is not None else None
                df.at[i_, "yahoo_candidate_ok"] = bool(ratio_ is not None and (abs(ratio_ - 1.0) <= 0.03 or abs(ratio_ - 100.0) <= 3.0 or abs(ratio_ - 0.01) <= 0.0003))
                if df.at[i_, "yahoo_candidate_ok"] or ratio_ is None:
                    break
    df.drop(columns=PUBLIC_DROP, errors="ignore").to_csv(out / "symbol_map.csv", index=False)

    # ── the report
    md = ["# Symbol match — the universe against Yahoo and FMP\n",
          f"_run {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}; FMP key class: {klass}; {len(df)} names "
          f"({int(df['in_universe'].sum())} in the universe, {int((~df['in_universe']).sum())} dropped by the loader){'; SAMPLE of ' + str(a.sample) + ' per exchange' if a.sample else ''}_\n"]
    md.append("## Yahoo side\n")
    md.append("| Status | Names |\n|---|---:|")
    for k, v in df["yahoo_status"].value_counts().items():
        md.append(f"| {k} | {v} |")
    bad_y = df[~df["yahoo_has_prices"]]
    if len(bad_y):
        md.append("\n**Names without Yahoo prices** (the rule's ticker is wrong, dead or renamed):\n")
        md.append("| Universe ticker | Company | ISIN | Exchange | Raw ticker | Yahoo's own ISIN hit | FMP symbol (by ISIN) | Replacement tested on Yahoo | Its close vs FMP's |\n|---|---|---|---|---|---|---|---|---|")
        for r in bad_y.itertuples():
            md.append(f"| {r.Ticker} | {r.Company} | {r.ISIN} | {r.Exchange} | {r.RawTicker} | {r.yahoo_suggested or '–'} | {r.fmp_symbol or '–'} ({r.fmp_status}) | "
                      f"{(r.yahoo_candidate + (' — CONFIRMED' if r.yahoo_candidate_ok else ' — not confirmed')) if r.yahoo_candidate else '–'} | {r.yahoo_candidate_ratio if r.yahoo_candidate_ratio is not None else '–'} |")
    fixes = df[df["yahoo_candidate_ok"].astype(bool)]
    if len(fixes):
        md.append(f"\n**Confirmed Yahoo replacements: {len(fixes)}** (the replacement has prices on Yahoo and its close equals FMP's close for the same ISIN):\n")
        md.append("| Universe ticker | Company | Replace with |\n|---|---|---|")
        for r in fixes.itertuples():
            md.append(f"| {r.Ticker} | {r.Company} | {r.yahoo_candidate} |")
    rev_y = df[df["yahoo_status"].astype(str).str.startswith("REVIEW")]
    if len(rev_y):
        md.append("\n**Names with prices that Yahoo files under another symbol for the same ISIN** (possible wrong line or wrong company):\n")
        md.append("| Universe ticker | Company | Yahoo name on file | Name score | Yahoo's symbol for this ISIN |\n|---|---|---|---:|---|")
        for r in rev_y.itertuples():
            md.append(f"| {r.Ticker} | {r.Company} | {r.yahoo_name} | {r.yahoo_name_score} | {r.yahoo_suggested} |")
    if fmp is not None:
        md.append("\n## FMP side\n")
        md.append("| Status | Names |\n|---|---:|")
        for k, v in df["fmp_status"].value_counts().items():
            md.append(f"| {k} | {v} |")
        md.append(f"\nUsable (identity accepted and statements returned): **{int(df['fmp_usable'].sum())} of {len(df)}**; "
                  f"of those the rule's symbol was right for {int(df['fmp_rule_right'].sum())}, and a different symbol was needed for "
                  f"{int((df['fmp_usable'] & ~df['fmp_rule_right']).sum())}.\n")
        df["_sfx"] = [split(str(t))[1] or "US" for t in df["Ticker"]]
        g = df.groupby("_sfx").agg(names=("Ticker", "count"), usable=("fmp_usable", "sum"), rule_right=("fmp_rule_right", "sum"),
                                   with_filing_dates=("fmp_filing_dates", lambda x: int(sum(bool(v) for v in x)))).sort_values("names", ascending=False)
        md.append("| Exchange | Names | Usable on FMP | Rule's symbol right | With filing dates |\n|---|---:|---:|---:|---:|")
        for sfx, r in g.iterrows():
            md.append(f"| {'US' if sfx == 'US' else '.' + sfx} | {int(r.names)} | {int(r.usable)} | {int(r.rule_right)} | {int(r.with_filing_dates)} |")
        fix = df[df["fmp_usable"] & ~df["fmp_rule_right"]]
        if len(fix):
            md.append("\n**Names whose FMP symbol differs from the rule's** (the rule would have missed or mismatched them):\n")
            md.append("| Universe ticker | Company | Rule's symbol | Matched symbol | How | Evidence |\n|---|---|---|---|---|---|")
            for r in fix.head(400).itertuples():
                md.append(f"| {r.Ticker} | {r.Company} | {r.fmp_rule_symbol} | {r.fmp_symbol} | {r.fmp_how} | {r.fmp_status}; name {r.fmp_name_score}; price ratio {r.fmp_price_ratio} |")
        if "fmp_rule_conflict" in df.columns:
            cf = df[df["fmp_rule_conflict"].notna()]
            if len(cf):
                md.append("\n**Conflicts: the rule's FMP symbol belongs to another company** (statements would have been someone else's):\n")
                md.append("| Universe ticker | Company | Rule's symbol is … | Matched instead |\n|---|---|---|---|")
                for r in cf.itertuples():
                    md.append(f"| {r.Ticker} | {r.Company} | {r.fmp_rule_conflict} | {r.fmp_symbol if r.fmp_usable else '–'} |")
        nf = df[~df["fmp_usable"]]
        if len(nf):
            md.append(f"\n**Not usable on FMP: {len(nf)}** (first 150):\n")
            md.append("| Universe ticker | Company | ISIN | Status | Best candidate | ISIN search gave |\n|---|---|---|---|---|---|")
            for r in nf.head(150).itertuples():
                md.append(f"| {r.Ticker} | {r.Company} | {r.ISIN} | {r.fmp_status} | {r.fmp_symbol or '–'} ({r.fmp_name or ''}) | {r.fmp_isin_search or '–'} |")
    md.append("\n## Raw samples (field names as returned)\n")
    for k, v in samples.items():
        md.append(f"- `{k}`: `{v}`")
    md.append(f"\n_FMP calls {fmp.calls if fmp else 0}, transport errors {fmp.errors if fmp else 0}; Yahoo searches ok {yh.ok if yh else 0}, failed {yh.fail if yh else 0}; "
              f"{time.time() - t0:.0f}s._")
    (out / "match_report.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md)[:20000])


if __name__ == "__main__":
    main()
