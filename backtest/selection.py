"""Shim: the selection grammar now lives in gc_selection.py at the repo root (the live scorer uses it too)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gc_selection import *  # noqa: F401,F403,E402
from gc_selection import _pct, _pct_u, _nanmean_rows  # noqa: F401,E402
