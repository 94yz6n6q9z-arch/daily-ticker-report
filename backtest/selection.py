"""Selection rules shared by the backtest engines: a flat weight blend (top decile of the composite) or a gated screen.

Spec grammar (one string per rule, used verbatim as the label):
  "20/15/15/10/15/10"   flat blend of the six sub-scores (level / durability / profitability / ROIC / earnings quality / balance
                        sheet); membership = top decile of the composite within the date (and lane).
  "G20>Q50"             gate first, rank second: growth composite in the top 20% of the universe, then the quality composite
                        ranked among the survivors only, top 50% kept.  "Q30>G33": quality gate, growth rank.
  "G20&Q50"             intersection: growth top 20% AND quality top 50%, both on universe-level percentiles.
  "G20"                 a bare gate: growth top 20%, nothing else.
Growth composite = level + durability (50/50). Quality composite = profitability 25 / ROIC 5 / earnings quality 5 (Raul's split,
31 Dec 2026; the balance sheet is left out). Percentiles are computed within each date among the rows passed in.
"""
from __future__ import annotations

import re
from typing import Dict

import numpy as np
import pandas as pd

SUBS6 = ["growth_level", "growth_durability", "profitability", "returns_on_capital", "earnings_quality", "balance_sheet"]
GROWTH_W = np.array([50.0, 50.0, 0.0, 0.0, 0.0, 0.0])
QUALITY_W = np.array([0.0, 0.0, 25.0, 5.0, 5.0, 0.0])
_GATE = re.compile(r"^([GQ])(\d+(?:\.\d+)?)(?:([>&])([GQ])(\d+(?:\.\d+)?))?$")


def is_gated(spec: str) -> bool:
    return bool(_GATE.match(spec.strip()))


def parse(spec: str) -> Dict:
    s = spec.strip()
    mt = _GATE.match(s)
    if mt:
        a, pa, op, b, pb = mt.groups()
        return {"kind": "gate", "first": a, "p1": float(pa), "op": op, "second": b, "p2": float(pb) if pb else None}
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


def member_mask(S: np.ndarray, date_codes: np.ndarray, spec: str) -> np.ndarray:
    """Boolean mask over the rows of S (n × 6 sub-score matrix, NaN allowed) for the rule `spec`."""
    A = np.isfinite(S)
    S0 = np.where(A, S, 0.0)
    r = parse(spec)
    if r["kind"] == "blend":
        return _pct(composite(S0, A, r["w"]), date_codes) >= 90.0
    wmap = {"G": GROWTH_W, "Q": QUALITY_W}
    c1 = composite(S0, A, wmap[r["first"]])
    p1 = _pct(c1, date_codes)
    gate = np.isfinite(p1) & (p1 >= 100.0 - r["p1"])
    if r["op"] is None:
        return gate
    c2 = composite(S0, A, wmap[r["second"]])
    if r["op"] == "&":
        p2 = _pct(c2, date_codes)
        return gate & np.isfinite(p2) & (p2 >= 100.0 - r["p2"])
    # ">" : rank the second composite among the gated rows only
    p2 = np.full(len(c2), np.nan)
    idx = np.flatnonzero(gate)
    if len(idx):
        p2[idx] = _pct(c2[idx], date_codes[idx])
    return np.isfinite(p2) & (p2 >= 100.0 - r["p2"])


def slug(spec: str) -> str:
    return spec.replace("/", "-").replace(">", "_then_").replace("&", "_and_")
