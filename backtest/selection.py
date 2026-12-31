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
"""
from __future__ import annotations

import re
from typing import Dict

import numpy as np
import pandas as pd

SUBS6 = ["growth_level", "growth_durability", "profitability", "returns_on_capital", "earnings_quality", "balance_sheet"]
GROWTH_W = np.array([50.0, 50.0, 0.0, 0.0, 0.0, 0.0])
QUALITY_W = np.array([0.0, 0.0, 25.0, 5.0, 5.0, 0.0])
BLEND_W = np.array([30.0, 30.0, 25.0, 5.0, 5.0, 0.0])
METRICS = {"G": GROWTH_W, "Q": QUALITY_W, "B": BLEND_W}
_TOKEN = re.compile(r"^([GQB])(\d+)$")
_GATE = re.compile(r"^[GQB]\d+(?:[.+][GQB]\d+)*$")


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


def member_mask(S: np.ndarray, date_codes: np.ndarray, spec: str) -> np.ndarray:
    """Boolean mask over the rows of S (n × 6 sub-score matrix, NaN allowed) for the rule `spec`."""
    A = np.isfinite(S)
    S0 = np.where(A, S, 0.0)
    r = parse(spec)
    if r["kind"] == "blend":
        return _pct(composite(S0, A, r["w"]), date_codes) >= 90.0
    if r["op"] == "+":                                   # intersection on universe-level percentiles
        keep = np.ones(len(S), dtype=bool)
        for metric, p in r["stages"]:
            pc = _pct(composite(S0, A, METRICS[metric]), date_codes)
            keep &= np.isfinite(pc) & (pc >= 100.0 - p)
        return keep
    keep = np.ones(len(S), dtype=bool)                   # chain: each stage ranks among the survivors of the previous one
    for metric, p in r["stages"]:
        c = composite(S0, A, METRICS[metric])
        pc = np.full(len(c), np.nan)
        idx = np.flatnonzero(keep)
        if len(idx):
            pc[idx] = _pct(c[idx], date_codes[idx])
        keep = np.isfinite(pc) & (pc >= 100.0 - p)
    return keep


def slug(spec: str) -> str:
    return spec.replace("/", "-").replace(".", "_then_").replace("+", "_and_")
