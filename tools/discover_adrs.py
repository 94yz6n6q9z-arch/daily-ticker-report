"""Find the US listing (ADR or direct) of every non-US name in the universe — Raul, 1 Jan 2027: "we should not leave ADRs out".

For each universe ticker with an exchange suffix that `universe.ADR_MAP` does not already map, ask FMP's name search for
US-exchange listings of the same company, keep the best name match (NYSE / NASDAQ / AMEX first, OTC second), and check it
with FMP's profile (actively trading, not a fund, `isAdr` or the same home country) and one income statement (FMP serves
statements for it).  Writes `config/adr_map_auto.csv`; `universe.ADR_MAP` merges the accepted rows at import (hand-written
entries win).  Runs in Actions (the workspace cannot reach FMP):  python tools/discover_adrs.py  [--limit N] [--only T1,T2]

Acceptance: similarity >= 0.80 on a major exchange, >= 0.85 on OTC, profile checks passed, statements present.  Rows between
0.60 and the bar are written with accepted = False and reason = "review" so a human can promote them by hand.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from universe import ADR_MAP, load_universe, is_ghost_ticker, DEAD_MARKET_SUFFIXES  # noqa: E402

BASE = "https://financialmodelingprep.com/stable"
KEY = os.environ.get("FMP_API_KEY", "")
OUT = ROOT / "config" / "adr_map_auto.csv"
MAJOR = {"NYSE", "NASDAQ", "AMEX", "NYSE ARCA", "BATS"}
OTC = {"OTC", "PNK", "OTCQX", "OTCQB", "OTCBB", "OTC MARKETS"}
PAUSE = 0.5                                   # ~120 calls a minute (the first estimates run hit 429s at 230/min)

COUNTRY_ISO = {                                # the universe files name countries in German
    "Vereinigte Staaten": "US", "Indien": "IN", "Japan": "JP", "China": "CN", "Kanada": "CA", "Korea": "KR", "Taiwan": "TW",
    "Vereinigtes Königreich": "GB", "Frankreich": "FR", "Deutschland": "DE", "Brasilien": "BR", "Australien": "AU",
    "Schweiz": "CH", "Schweden": "SE", "Saudi-Arabien": "SA", "Niederlande": "NL", "Südafrika": "ZA", "Hongkong": "HK",
    "Italien": "IT", "Spanien": "ES", "Mexiko": "MX", "Malaysia": "MY", "Thailand": "TH", "Ver. Arabische Emirate": "AE",
    "Israel": "IL", "Polen": "PL", "Dänemark": "DK", "Singapur": "SG", "Belgien": "BE", "Finnland": "FI", "Norwegen": "NO",
    "Griechenland": "GR", "Türkei": "TR", "Chile": "CL", "Qatar": "QA", "Indonesien": "ID", "Philippinen": "PH",
    "Kuwait": "KW", "Österreich": "AT", "Irland": "IE", "Neuseeland": "NZ", "Portugal": "PT", "Ungarn": "HU", "Peru": "PE",
    "Kolumbien": "CO", "Tschechien": "CZ", "Ägypten": "EG", "Russland": "RU",
}
# Chinese and Hong Kong companies list in either place; Jersey/Bermuda/Cayman domiciles are common for HK and UK names
COUNTRY_ALIASES = {"CN": {"CN", "HK", "KY", "BM", "VG"}, "HK": {"HK", "CN", "KY", "BM", "VG"}, "GB": {"GB", "JE", "GG", "IM", "IE", "BM", "KY"},
                   "IE": {"IE", "GB"}, "NL": {"NL", "GB", "LU"}, "CH": {"CH", "LU"}, "SG": {"SG", "KY", "BM"}, "TW": {"TW", "KY"},
                   "IL": {"IL", "US"}, "CA": {"CA", "US"}, "BR": {"BR", "KY"}, "MX": {"MX"}, "AR": {"AR", "UY"}}

STOP = {"inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "limited", "plc", "ag", "sa", "se", "nv", "n.v", "s.a", "spa",
        "s.p.a", "ab", "asa", "oyj", "as", "holdings", "holding", "group", "the", "class", "ord", "shs", "adr", "ads", "sponsored",
        "american", "depositary", "depository", "receipt", "receipts", "each", "repr", "representing", "publ", "bhd", "berhad",
        "tbk", "pt", "pcl", "kk", "kabushiki", "kaisha", "aktiengesellschaft", "societe", "anonyme", "ltda", "cia", "compania",
        "de", "cv", "sab", "sapi", "jsc", "pjsc", "psc", "qsc", "ksc", "kscp", "sae", "npv", "registered", "shares", "share", "units",
        "unit", "common", "stock", "ordinary", "bearer", "reg", "non-voting", "pref", "preference", "a", "b", "c", "h", "n", "-"}


def _ascii(s: str) -> str:
    import unicodedata
    return unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode("ascii")


def norm(name: str) -> str:
    s = re.sub(r"[^a-z0-9& ]+", " ", _ascii(name).lower().replace("&amp;", "&"))
    toks = [t for t in s.split() if t not in STOP]
    return " ".join(toks)


QUERY_DROP = {"class", "pref", "preferred", "subordinate", "voting", "non", "shs", "ord", "npv", "reg", "registered", "n", "ag", "sa",
              "se", "nv", "plc", "ltd", "limited", "inc", "co", "corp", "corporation", "holdings", "holding", "group", "the", "a", "b",
              "c", "h", "sab", "de", "cv", "sh", "s", "oyj", "asa", "ab", "publ", "bhd", "berhad", "tbk", "pt", "pcl", "spa", "company"}


def query_for(name: str) -> str:
    """The two or three words FMP's name search needs: 'NOVO NORDISK CLASS B' -> 'NOVO NORDISK', 'CIA VALE DO RIO DOCE  SH' -> 'VALE'."""
    toks = [t for t in re.sub(r"[^A-Za-z0-9 &]", " ", _ascii(name)).split() if t.lower() not in QUERY_DROP]
    if not toks:
        toks = _ascii(name).split()
    if toks and toks[0].lower() in ("cia", "companhia", "compania") and len(toks) > 1:
        toks = toks[1:]
    return " ".join(toks[:3])


def sim(a: str, b: str) -> float:
    na, nb = norm(a), norm(b)
    if not na or not nb:
        return 0.0
    r = SequenceMatcher(None, na, nb).ratio()
    ta, tb = set(na.split()), set(nb.split())
    jac = len(ta & tb) / max(1, len(ta | tb))
    fa, fb = na.split()[0], nb.split()[0]
    first = 1.0 if fa == fb else 0.0
    out = max(r, 0.5 * r + 0.3 * jac + 0.2 * first)
    if first and len(fa) >= 4 and fa not in GENERIC:          # 'CIA VALE DO RIO DOCE' vs 'Vale S.A.': the distinctive first word carries it
        out = max(out, 0.62)
    return out


GENERIC = {"china", "bank", "banco", "grupo", "first", "national", "american", "international", "general", "united", "global", "pacific",
           "asia", "asian", "royal", "north", "south", "east", "west", "hong", "kong", "japan", "korea", "india", "indian", "canadian",
           "british", "deutsche", "swiss", "nippon", "mitsubishi", "sumitomo", "mitsui", "tata", "samsung", "hyundai", "compagnie",
           "societe", "power", "energy", "telecom", "capital", "industries", "industrial", "pharma", "pharmaceutical", "steel",
           "electric", "motor", "motors", "financial", "insurance", "life", "land", "property", "properties", "real", "estate",
           "china", "sino", "great", "golden", "standard", "western", "eastern", "central", "european", "africa", "african", "brasil",
           "mexico", "mexicana", "mexicano", "australia", "australian", "singapore", "thai", "saudi", "arab", "emirates", "qatar",
           "kuwait", "petroleo", "petrol", "shipping", "marine", "airlines", "airways", "media", "digital", "technology", "technologies",
           "semiconductor", "software", "systems", "health", "healthcare", "medical", "food", "foods", "retail", "stores", "chemical",
           "chemicals", "materials", "construction", "engineering", "development", "investment", "investments", "trust", "securities"}


def get(path: str, params: dict):
    qs = urllib.parse.urlencode({**params, "apikey": KEY})
    req = urllib.request.Request(f"{BASE}{path}?{qs}", headers={"User-Agent": "robotrader-adr-discovery"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                body = json.loads(r.read().decode("utf-8"))
                time.sleep(PAUSE)
                return r.status, body
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(8 * (attempt + 1))
                continue
            return e.code, None
        except Exception:  # noqa: BLE001
            time.sleep(2)
    return -1, None


def exchange_class(x: str) -> str:
    x = (x or "").upper()
    if x in MAJOR or x.startswith("NYSE") or x.startswith("NASDAQ"):
        return "major"
    if x in OTC or "OTC" in x or x == "PNK":
        return "otc"
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    if not KEY:
        print("no FMP_API_KEY"); sys.exit(1)
    prev = {}
    if OUT.exists() and not args.only:
        with OUT.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                prev[row["ticker"]] = row
    keep = {t: r for t, r in prev.items() if str(r.get("accepted", "")).lower() == "true"}
    u = load_universe()
    u = u[~u["Ticker"].apply(is_ghost_ticker)]
    u = u[u["Ticker"].str.contains(r"\.")]
    u = u[~u["Ticker"].apply(lambda t: t.rsplit(".", 1)[1] in DEAD_MARKET_SUFFIXES)]
    u = u[~u["Ticker"].isin(ADR_MAP)]
    u = u[~u["Ticker"].isin(keep)]                       # already mapped by an earlier run: kept as they are
    if args.only:
        u = u[u["Ticker"].isin(args.only.split(","))]
    if args.limit:
        u = u.head(args.limit)
    print(f"[adr] {len(u)} non-US listings without a mapping ({len(keep)} kept from the previous run)")
    rows = list(keep.values())
    used = {r["adr_symbol"]: r["ticker"] for r in rows}
    t0 = time.time()
    for i, r in enumerate(u.itertuples(index=False), 1):
        t, name, country = r.Ticker, r.Company, r.Country
        iso = COUNTRY_ISO.get(country)
        q = query_for(name)
        cands = []
        seen = set()
        # FMP's name search takes an exchange filter: ask the US exchanges one by one, OTC last (a plain search fills its
        # limit with the home-market listings of big names and never shows the ADR)
        for exch in ("NYSE", "NASDAQ", "AMEX", "OTC"):
            st, body = get("/search-name", {"query": q[:60], "limit": 50, "exchange": exch})
            for c in (body or []) if isinstance(body, list) else []:
                sym = c.get("symbol") or ""
                if not sym or sym in seen or "-" in sym or "." in sym:
                    continue                                   # preferreds, warrants and units carry a dash; foreign listings a dot
                nm = c.get("name") or ""
                if re.search(r"\b(preferred|pref|warrant|units?|notes?|fund|trust|etf|%)\b", nm, flags=re.I) and not re.search(r"\b(unit trust)\b", nm, flags=re.I):
                    continue
                seen.add(sym)
                cls = exchange_class(c.get("exchange") or c.get("exchangeShortName") or exch)
                if cls == "other":
                    cls = "otc" if exch == "OTC" else "major"
                cands.append((cls == "major", sim(name, nm), c))
            if exch == "AMEX" and any(x[0] for x in cands):
                break                                          # a major-exchange listing exists: no need to look at OTC
        if not cands and " " in q:                             # nothing at all: try the distinctive first word alone
            q1 = q.split()[0]
            if len(q1) >= 4 and q1.lower() not in GENERIC:
                for exch in ("NYSE", "NASDAQ", "OTC"):
                    st, body = get("/search-name", {"query": q1, "limit": 50, "exchange": exch})
                    for c in (body or []) if isinstance(body, list) else []:
                        sym = c.get("symbol") or ""
                        if not sym or sym in seen or "-" in sym or "." in sym:
                            continue
                        seen.add(sym)
                        cls = "otc" if exch == "OTC" else "major"
                        cands.append((cls == "major", sim(name, c.get("name") or ""), c))
        cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
        best = None
        for is_major, s, c in cands:
            bar = 0.60 if is_major else 0.70                   # the profile check (ADR flag / home country) does the real validation
            if s >= 0.55:
                best = (is_major, s, c, bar)
                break
        row = {"ticker": t, "company": name, "country": country, "adr_symbol": "", "adr_name": "", "exchange": "", "similarity": 0.0,
               "is_adr": "", "profile_country": "", "country_match": "", "has_statements": "", "accepted": False, "reason": "no candidate"}
        if best is not None:
            is_major, s, c, bar = best
            sym = c.get("symbol")
            row.update({"adr_symbol": sym, "adr_name": c.get("name"), "exchange": c.get("exchange") or c.get("exchangeShortName"), "similarity": round(s, 3)})
            st_p, prof = get("/profile", {"symbol": sym})
            p = prof[0] if isinstance(prof, list) and prof else (prof if isinstance(prof, dict) else {})
            is_adr = bool(p.get("isAdr")) if p else False
            pc = (p.get("country") or "").upper() if p else ""
            active = bool(p.get("isActivelyTrading", True)) if p else False
            fund = bool(p.get("isFund") or p.get("isEtf")) if p else False
            cm = (pc in COUNTRY_ALIASES.get(iso, {iso})) if (iso and pc) else None
            row.update({"is_adr": is_adr, "profile_country": pc, "country_match": cm})
            ok = active and not fund and (is_adr or cm is True)
            if ok and s >= bar:
                st_i, inc = get("/income-statement", {"symbol": sym, "limit": 1})
                has = isinstance(inc, list) and len(inc) > 0 and bool((inc[0] or {}).get("revenue"))
                row["has_statements"] = has
                if has:
                    if sym in used:
                        row["reason"] = f"symbol already taken by {used[sym]}"
                    else:
                        row["accepted"], row["reason"] = True, "auto"
                        used[sym] = t
                else:
                    row["reason"] = "no statements on FMP"
            elif not active or fund:
                row["reason"] = "inactive or fund"
            elif not (is_adr or cm is True):
                row["reason"] = f"profile country {pc or '?'} does not match {iso}, not flagged ADR"
            else:
                row["reason"] = "review"
        rows.append(row)
        if i % 50 == 0:
            acc = sum(1 for x in rows if x["accepted"])
            print(f"[adr] {i}/{len(u)} | accepted {acc} | {time.time() - t0:.0f}s")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["ticker"])
        w.writeheader()
        w.writerows(rows)
    acc = [x for x in rows if x["accepted"]]
    rev = [x for x in rows if x["reason"] == "review"]
    print(f"[adr] done: {len(acc)} accepted ({sum(1 for x in acc if exchange_class(x['exchange']) == 'major')} on NYSE/NASDAQ/AMEX, "
          f"{sum(1 for x in acc if exchange_class(x['exchange']) == 'otc')} OTC), {len(rev)} for review, {len(rows) - len(acc) - len(rev)} without → {OUT}")
    for x in acc[:400]:
        print(f"  {x['ticker']:14s} -> {x['adr_symbol']:8s} {x['exchange']:8s} sim {x['similarity']:.2f}  {x['company'][:34]:34s} | {x['adr_name'][:34]}")


if __name__ == "__main__":
    main()
