"""Selection rules shared by the backtest engines: a flat weight blend (top decile of the composite) or a gated screen.

Spec grammar (one string per rule, used verbatim as the label; shell-safe — no > or &):
  "20/15/15/10/15/10"   flat blend of the six sub-scores (level / durability / profitability / ROIC / earnings quality / balance
                        sheet); membership = top decile of the composite within the date (and lane).
  "G20.Q50"             gate, then rank: growth composite in the top 20% of the universe, then the quality composite ranked among
                        the survivors only, top 50% kept. Stages chain: "G20.Q50.G50" ranks the curated set once more by growth
                        and keeps its top half (Raul, 31 Dec 2026: gate growth, gate quality, then lean the pick towards growth).
                        "Q30.G33": quality gate, growth rank.
  "G20+Q50"             intersection: growth top 20% AND quality top 50%, both on universe-level percentiles.
  "G20"                 a bare gate: growth top 20%, nothing else.
Metrics: G = growth composite (level + durability, 50/50); Q = quality composite (profitability 25 / ROIC 5 / earnings quality 5,
Raul's split, the balance sheet left out); B = Raul's blend 30/30/25/5/5/0. Percentiles are computed within each date among
the rows passed in (the universe for the first stage, the survivors for each later stage).
Extra metrics (need `extra` columns, 1 Jan 2027 factor tests): M = price momentum (12-1 return and 52-week-high proximity, 50/50);
V = cheapness (−EV/Sales); C = cash conversion (TTM FCF / net income); P = gross-profit growth (TTM y/y); R = revisions proxy
(change in the average price target over 90 days and upgrade/downgrade breadth, 50/50); H = revision-boosted growth
(75% G + 25% R); E = growth incl. gross-profit growth (level, durability, P equal); K = quality with cash conversion
(40% profitability, 30% C, 15% ROIC, 15% earnings quality); S = R with a bonus of 15 points when revisions were ≥5% two
quarters in a row ("strong").
Beats (Raul, 1 Jan 2027: "strong companies that start beating will accelerate"; columns beat_streak / beat_start from
gc_score.fund_features): U = the earnings-quality sub-score on its own (average surprise, dual beats, latest surprise);
W = beat-boosted growth (75% G + 25% U); J = growth with a bonus of 15 points for two or more beats in a row; N = growth with a
bonus of 15 points for a name that has just started beating (beat at the latest report, none at the one before).
A fixed bar instead of a quota (Raul, 2 Jan 2027: "move away from just 15% … define how the bar looks like, where in an average
time that lands into 20 to 30 stocks … if there's only 10 that are great, then I'll pick 10 … not more than 30 for sure"):
  A      = the growth composite on a fixed yardstick: each growth figure (latest quarter, trailing year, three-year rate,
           acceleration) is ranked against the reference universe's values of all dates pooled, not against the names of that
           month; the share of the last eight quarters growing 15%+ and the share growing at all enter as they are.
  "Ab10" = a bar: A at or above the value that the top 10% of the reference universe's company-months clear. More names clear it
           in a strong period, fewer in a weak one, and a name from any other market clears it or does not.
  "An30" = at most the 30 highest by A among the survivors of that date ("Gn30": by the ordinary growth composite).
  Example: "Ab10.Q75.An30" — clear the bar, drop the worst quarter by quality among those that did, never more than 30.
The reference universe is the `ref_universe` column (1 = a name of today's universe); without it every row is the reference.
International (Raul, 2 Jan 2027, 00:58 MTY: "adjust for inflation … the bar needs to be higher for international both on growth
and quality … we may only add a handful and that's ok"):
  D      = A with every growth figure measured on revenue converted to US dollars at each quarter's end (columns *_usd), so a
           company growing on its currency's inflation does not clear the bar; for a dollar reporter D equals A.
  "x"    = a second, stricter number for the names outside the reference universe: "Db10x4" — today's names clear the top-10%
           bar, every other name the top-4% bar; "Q100x50" — no quality cut for today's names, the others must be in the top
           half of the survivors by quality; "U75x50" likewise for the beat score; "U75x100" — the beats cut applies to today's
           names only (most foreign names have no analyst estimates on file, so a beat score would shut them all out).
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

SUBS6 = ["growth_level", "growth_durability", "profitability", "returns_on_capital", "earnings_quality", "balance_sheet"]
GROWTH_W = np.array([50.0, 50.0, 0.0, 0.0, 0.0, 0.0])
QUALITY_W = np.array([0.0, 0.0, 25.0, 5.0, 5.0, 0.0])
BLEND_W = np.array([30.0, 30.0, 25.0, 5.0, 5.0, 0.0])
METRICS = {"G": GROWTH_W, "Q": QUALITY_W, "B": BLEND_W}
_TOKEN = re.compile(r"^([GQBMVCPRHEKSUWJNAD])([bn]?)(\d+)(?:x(\d+))?$")
_GATE = re.compile(r"^[GQBMVCPRHEKSUWJNAD][bn]?\d+(?:x\d+)?(?:[.+][GQBMVCPRHEKSUWJNAD][bn]?\d+(?:x\d+)?)*$")
ABS_COLS = ("g_q", "g_ttm", "g_3y", "accel", "share15_8q", "consistency_8q", "ref_universe",
            "g_q_usd", "g_ttm_usd", "g_3y_usd", "accel_usd", "share15_8q_usd", "consistency_8q_usd")
EXTRA_COLS = ("mom12_1", "dd252", "ev_sales", "cash_conv", "gp_growth", "pt_rev_90", "grade_breadth_90", "rev_strong",
              "beat_streak", "beat_start") + ABS_COLS


def is_gated(spec: str) -> bool:
    return bool(_GATE.match(spec.strip()))


def parse(spec: str) -> Dict:
    s = spec.strip()
    if _GATE.match(s):
        if "+" in s and "." in s:
            raise ValueError(f"mix of . and + in {spec!r}")
        op = "+" if "+" in s else "."
        stages, modes, alts = [], [], []
        for tok in re.split(r"[.+]", s):
            mt = _TOKEN.match(tok)
            stages.append((mt.group(1), float(mt.group(3))))
            modes.append(mt.group(2) or "p")             # p = top p% among the rows ranked; b = a fixed bar; n = at most n names
            alts.append(float(mt.group(4)) if mt.group(4) else None)      # the stricter number for names outside the reference universe
        if op == "+" and (any(m_ != "p" for m_ in modes) or any(a_ is not None for a_ in alts)):
            raise ValueError(f"bars, caps and 'x' numbers chain with '.', not '+': {spec!r}")
        return {"kind": "gate", "op": op, "stages": stages, "modes": modes, "alts": alts}
    w = np.array([float(x) for x in s.split("/")], dtype=float)
    if len(w) != 6:
        raise ValueError(f"bad selection spec {spec!r}")
    return {"kind": "blend", "w": w}


def composite(S0: np.ndarray, A: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted average of the available sub-scores (weights renormalised over the sub-scores a row has)."""
    den = A @ w
    return np.where(den > 0, (S0 @ w) / np.where(den > 0, den, 1.0), np.nan)


def _pct(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    return pd.Series(values).groupby(groups).rank(pct=True).values * 100.0


def _pct_u(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Universe-level percentile (NaN stays NaN)."""
    return _pct(values, groups)


def _nanmean_rows(cols: List[np.ndarray]) -> np.ndarray:
    M = np.column_stack(cols)
    with np.errstate(invalid="ignore"):
        return np.nanmean(M, axis=1)


def ref_mask(extra: Optional[Dict[str, np.ndarray]], n: int) -> np.ndarray:
    """Rows of the reference universe (today's names); every row when the column is missing or empty."""
    v = (extra or {}).get("ref_universe")
    if v is None:
        return np.ones(n, dtype=bool)
    m = np.nan_to_num(np.asarray(v, dtype=float), nan=0.0) > 0
    return m if m.any() else np.ones(n, dtype=bool)


def _ecdf_ref(x: np.ndarray, ref: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Each value's percentile (0..100) in the reference rows' distribution, all dates pooled; NaN stays NaN."""
    x = np.clip(np.asarray(x, dtype=float), lo, hi)
    r = np.sort(x[ref & np.isfinite(x)])
    if not len(r):
        return np.full(len(x), np.nan)
    return np.where(np.isfinite(x), np.searchsorted(r, x, side="right") / len(r) * 100.0, np.nan)


def abs_growth(extra: Optional[Dict[str, np.ndarray]], n: int, suffix: str = "") -> np.ndarray:
    """The growth composite on a fixed yardstick (metric A; D with suffix "_usd"): gc_score's growth level and durability,
    50/50, with every within-month percentile replaced by the percentile in the reference universe's pooled distribution."""
    ex = extra or {}
    def col(name):
        v = ex.get(name + suffix)
        if v is None and suffix:
            v = ex.get(name)                              # no dollar column in this panel: the reported-currency figure
        return np.asarray(v, dtype=float) if v is not None else np.full(n, np.nan)
    ref = ref_mask(ex, n)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        lvl = np.nanmean(np.column_stack([_ecdf_ref(col("g_q"), ref, -0.6, 3.0), _ecdf_ref(col("g_ttm"), ref, -0.6, 3.0),
                                          _ecdf_ref(col("g_3y"), ref, -0.6, 2.0)]), axis=1)
        parts = np.column_stack([col("share15_8q") * 100.0, _ecdf_ref(col("accel"), ref, -1.0, 1.0), col("consistency_8q") * 100.0])
        w = np.array([0.5, 0.25, 0.25])
        ok = np.isfinite(parts)
        den = (ok * w).sum(axis=1)
        dur = np.where(den > 0, (np.where(ok, parts, 0.0) * w).sum(axis=1) / np.where(den > 0, den, 1.0), np.nan)
        return np.nanmean(np.column_stack([lvl, dur]), axis=1)


def bar_value(values: np.ndarray, ref: np.ndarray, p: float) -> float:
    """The bar 'top p% of the reference universe's company-months': the (100 - p)th percentile of the reference rows' values."""
    base = values[ref & np.isfinite(values)]
    return float(np.quantile(base, 1.0 - p / 100.0)) if len(base) else float("inf")


def metric_values(letter: str, S0: np.ndarray, A: np.ndarray, dc: np.ndarray, extra: Optional[Dict[str, np.ndarray]]) -> np.ndarray:
    """Raw metric per row (higher = better). Composite metrics are built from universe-level percentiles."""
    if letter in METRICS:
        return composite(S0, A, METRICS[letter])
    if letter == "A":
        return abs_growth(extra, len(S0))
    if letter == "D":
        return abs_growth(extra, len(S0), "_usd")
    ex = extra or {}
    def col(name):
        v = ex.get(name)
        return np.asarray(v, dtype=float) if v is not None else np.full(len(S0), np.nan)
    if letter == "M":
        return _nanmean_rows([_pct_u(col("mom12_1"), dc), _pct_u(col("dd252"), dc)])
    if letter == "V":
        return -col("ev_sales")
    if letter == "C":
        return col("cash_conv")
    if letter == "P":
        return col("gp_growth")
    if letter == "R":
        return _nanmean_rows([_pct_u(col("pt_rev_90"), dc), _pct_u(col("grade_breadth_90"), dc)])
    if letter == "S":
        r = metric_values("R", S0, A, dc, extra)
        strong = col("rev_strong")
        return np.where(np.isfinite(r), r + 15.0 * (strong > 0), np.nan)
    if letter == "H":
        g = _pct_u(composite(S0, A, GROWTH_W), dc)
        r = metric_values("R", S0, A, dc, extra)
        return np.where(np.isfinite(r), 0.75 * g + 0.25 * r, g)           # no revision data → plain growth
    if letter == "E":
        return _nanmean_rows([S0[:, 0].astype(float) * np.where(A[:, 0], 1, np.nan), S0[:, 1].astype(float) * np.where(A[:, 1], 1, np.nan),
                              _pct_u(col("gp_growth"), dc)])
    if letter == "K":
        prof = np.where(A[:, 2], S0[:, 2], np.nan); roic = np.where(A[:, 3], S0[:, 3], np.nan); eq = np.where(A[:, 4], S0[:, 4], np.nan)
        cc = _pct_u(col("cash_conv"), dc)
        parts = np.column_stack([prof, cc, roic, eq]); w = np.array([0.40, 0.30, 0.15, 0.15])
        ok = np.isfinite(parts)
        den = (ok * w).sum(axis=1)
        return np.where(den > 0, (np.where(ok, parts, 0.0) * w).sum(axis=1) / np.where(den > 0, den, 1.0), np.nan)
    if letter == "U":
        return np.where(A[:, 4], S0[:, 4].astype(float), np.nan)
    if letter in ("W", "J", "N"):
        g = _pct_u(composite(S0, A, GROWTH_W), dc)
        if letter == "W":
            u = np.where(A[:, 4], S0[:, 4].astype(float), np.nan)
            return np.where(np.isfinite(u), 0.75 * g + 0.25 * u, g)          # no estimates on file → plain growth
        flag = (col("beat_streak") >= 2) if letter == "J" else (col("beat_start") > 0)
        return g + 15.0 * np.where(flag, 1.0, 0.0)
    raise ValueError(f"unknown metric {letter}")


def member_mask(S: np.ndarray, date_codes: np.ndarray, spec: str, extra: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
    """Boolean mask over the rows of S (n × 6 sub-score matrix, NaN allowed) for the rule `spec`; `extra` holds the
    additional raw columns (EXTRA_COLS) for the extra metrics."""
    A = np.isfinite(S)
    S0 = np.where(A, S, 0.0)
    r = parse(spec)
    if r["kind"] == "blend":
        return _pct(composite(S0, A, r["w"]), date_codes) >= 90.0
    if r["op"] == "+":                                   # intersection on universe-level percentiles
        keep = np.ones(len(S), dtype=bool)
        for metric, p in r["stages"]:
            pc = _pct(metric_values(metric, S0, A, date_codes, extra), date_codes)
            keep &= np.isfinite(pc) & (pc >= 100.0 - p)
        return keep
    keep = np.ones(len(S), dtype=bool)                   # chain: each stage ranks among the survivors of the previous one
    modes = r.get("modes") or ["p"] * len(r["stages"])
    alts = r.get("alts") or [None] * len(r["stages"])
    ref = ref_mask(extra, len(S))
    for (metric, p), mode, alt in zip(r["stages"], modes, alts):
        c = metric_values(metric, S0, A, date_codes, extra)
        if mode == "b":                                  # a fixed bar: the same value on every date; a stricter one outside today's universe
            thr = np.full(len(c), bar_value(c, ref, p))
            if alt is not None:
                thr = np.where(ref, thr, bar_value(c, ref, alt))
            keep = keep & np.isfinite(c) & (c >= thr)
            continue
        if mode == "n":                                  # at most p names per date: the highest among the survivors
            if alt is not None:                          # "Dn30x5": of them at most 5 from outside today's universe (their highest)
                rk_o = pd.Series(np.where(keep & ~ref, c, np.nan)).groupby(date_codes).rank(ascending=False, method="first").values
                keep = keep & (ref | (np.isfinite(rk_o) & (rk_o <= alt)))
            rk = pd.Series(np.where(keep, c, np.nan)).groupby(date_codes).rank(ascending=False, method="first").values
            keep = keep & np.isfinite(rk) & (rk <= p)
            continue
        pc = np.full(len(c), np.nan)
        idx = np.flatnonzero(keep)
        if len(idx):
            pc[idx] = _pct(c[idx], date_codes[idx])
        cut = np.full(len(c), 100.0 - p) if alt is None else np.where(ref, 100.0 - p, 100.0 - alt)
        ok = np.isfinite(pc) & (pc >= cut)
        if alt is not None and alt >= 100.0:             # "x100": the stage does not apply to names outside today's universe,
            ok = ok | (keep & ~ref)                      # even where they have no value for it (no analyst estimates on file)
        keep = ok
    return keep


def slug(spec: str) -> str:
    return spec.replace("/", "-").replace(".", "_then_").replace("+", "_and_")
