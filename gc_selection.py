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
_TOKEN = re.compile(r"^([GQBMVCPRHEKSUWJN])(\d+)$")
_GATE = re.compile(r"^[GQBMVCPRHEKSUWJN]\d+(?:[.+][GQBMVCPRHEKSUWJN]\d+)*$")
EXTRA_COLS = ("mom12_1", "dd252", "ev_sales", "cash_conv", "gp_growth", "pt_rev_90", "grade_breadth_90", "rev_strong",
              "beat_streak", "beat_start")


def is_gated(spec: str) -> bool:
    return bool(_GATE.match(spec.strip()))


def parse(spec: str) -> Dict:
    s = spec.strip()
    if _GATE.match(s):
        if "+" in s and "." in s:
            raise ValueError(f"mix of . and + in {spec!r}")
        op = "+" if "+" in s else "."
        stages = []
        for tok in re.split(r"[.+]", s):
            mt = _TOKEN.match(tok)
            stages.append((mt.group(1), float(mt.group(2))))
        return {"kind": "gate", "op": op, "stages": stages}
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


def metric_values(letter: str, S0: np.ndarray, A: np.ndarray, dc: np.ndarray, extra: Optional[Dict[str, np.ndarray]]) -> np.ndarray:
    """Raw metric per row (higher = better). Composite metrics are built from universe-level percentiles."""
    if letter in METRICS:
        return composite(S0, A, METRICS[letter])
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
    for metric, p in r["stages"]:
        c = metric_values(metric, S0, A, date_codes, extra)
        pc = np.full(len(c), np.nan)
        idx = np.flatnonzero(keep)
        if len(idx):
            pc[idx] = _pct(c[idx], date_codes[idx])
        keep = np.isfinite(pc) & (pc >= 100.0 - p)
    return keep


def slug(spec: str) -> str:
    return spec.replace("/", "-").replace(".", "_then_").replace("+", "_and_")
