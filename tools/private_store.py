#!/usr/bin/env python3
"""The private working store for the backtests' data (Raul, 1 Jan 2027).

This repository is public, so vendor data never goes into it. The backtests keep what they download in the workflow's cache,
which GitHub drops after a week without use — so everything would be downloaded again. This script keeps a second copy in a
PRIVATE repository (Raul, 1 Jan 2027: the storm repo, 94yz6n6q9z-arch/ndx-stormwarning), as assets of one release named
"cache" — nothing in that repo's files or its nightly run is touched — and loads it back when the workflow cache comes up short.

Who does what: the download and the save run inside the storm repo (its workflow robotrader-data.yml checks this code out and
has the FMP key as its own secret; its built-in token may write its own releases). This repository only READS the store, with
the read-only NDXSW_TOKEN, and only in runs on the full-tier key.

    python tools/private_store.py restore --key-class default|full     # before a run: fill the gaps in backtest/cache from the store
    python tools/private_store.py save    --key-class default|full     # after a run: store what is new
    python tools/private_store.py purge                                # delete the whole store (when the FMP membership ends)

Rules
  - It is a working copy for the term of the FMP membership: when the membership ends, run `purge` (or delete the repository).
    FMP's terms require their data to be deleted when the subscription ends.
  - Three groups: `prices` (Yahoo price and FX files), `fmp_default` (statements fetched with the standing key) and `fmp_full`
    (the same folder as fetched with the full-tier key). A run on the standing key never restores `fmp_full`, so the canon
    never reads full-tier data.
  - A local file always wins over the stored one (`tar --skip-old-files`); a save packs the union, so the store only grows.
  - It needs the `gh` CLI and GH_TOKEN: a token that may read the private repository's releases (restore) or write them
    (save, purge). Without a token it does nothing. It prints counts and sizes only — never a token, a file's content or a URL.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "backtest" / "cache"
REPO = os.environ.get("GC_DATA_REPO", "94yz6n6q9z-arch/ndx-stormwarning")
TAG = "cache"
TITLE = "Working cache for the backtests — delete when the FMP membership ends"
NOTES = ("Vendor data downloaded by the Robotrader backtests, kept here so that it is not downloaded again for every run. "
         "It is a working copy for the term of the FMP membership: when the membership ends, delete this release "
         "(`python tools/private_store.py purge` from daily-ticker-report) or the whole repository.")
GROUPS: Dict[str, List[str]] = {"prices": ["prices", "fx"], "fmp_default": ["fmp", "fmp_rev"], "fmp_full": ["fmp", "fmp_rev"]}


def _gh(args: List[str], check: bool = True, quiet: bool = True) -> Tuple[int, str]:
    p = subprocess.run(["gh"] + args, capture_output=True, text=True)
    if check and p.returncode != 0:
        # gh's own message names the repository and the problem, never the token
        raise RuntimeError(f"gh {' '.join(args[:3])} failed: {(p.stderr or p.stdout).strip()[:300]}")
    return p.returncode, (p.stdout or "")


def _files(dirs: List[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for d in dirs:
        base = CACHE / d
        if not base.exists():
            continue
        for f in base.rglob("*"):
            if f.is_file():
                out[str(f.relative_to(CACHE))] = f.stat().st_size
    return out


def _pack(arc: Path, dirs: List[str], level: int) -> None:
    with tarfile.open(arc, "w:gz", compresslevel=level) as tf:
        for d in dirs:
            if (CACHE / d).exists():
                tf.add(CACHE / d, arcname=d)


def _unpack_missing(arc: Path) -> int:
    """Extract the files that are not here yet (a local file always wins). Plain relative paths inside the cache only."""
    n = 0
    with tarfile.open(arc, "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            parts = Path(m.name).parts
            if m.name.startswith("/") or ".." in parts:
                continue
            dst = CACHE / m.name
            if dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(m)
            if src is None:
                continue
            with src, open(dst, "wb") as out:
                shutil.copyfileobj(src, out)
            n += 1
    return n


def _release_exists() -> bool:
    rc, _ = _gh(["release", "view", TAG, "-R", REPO, "--json", "tagName"], check=False)
    return rc == 0


def _manifest() -> Dict[str, dict]:
    with tempfile.TemporaryDirectory() as td:
        rc, _ = _gh(["release", "download", TAG, "-R", REPO, "-p", "manifest.json", "-D", td, "--clobber"], check=False)
        f = Path(td) / "manifest.json"
        if rc != 0 or not f.exists():
            return {}
        try:
            return json.loads(f.read_text())
        except Exception:                                      # noqa: BLE001
            return {}


def _groups_for(key_class: str, saving: bool) -> List[str]:
    if saving:
        return ["prices", "fmp_full" if key_class == "full" else "fmp_default"]
    # a full-tier run takes the full-tier copy first: for a non-US symbol the standing key's record is an empty refusal
    return ["prices"] + (["fmp_full"] if key_class == "full" else []) + ["fmp_default"]


def restore(key_class: str) -> None:
    if not _release_exists():
        print(f"[store] nothing stored yet in {REPO} — nothing to restore")
        return
    man = _manifest()
    CACHE.mkdir(parents=True, exist_ok=True)
    for g in _groups_for(key_class, saving=False):
        stored = (man.get(g) or {}).get("names") or []
        if not stored:
            print(f"[store] {g}: not in the store")
            continue
        local = _files(GROUPS[g])
        missing = [n for n in stored if n not in local]
        if not missing:
            print(f"[store] {g}: all {len(stored):,} stored files are already here")
            continue
        with tempfile.TemporaryDirectory() as td:
            _gh(["release", "download", TAG, "-R", REPO, "-p", f"{g}.tar.gz", "-D", td, "--clobber"])
            n_ = _unpack_missing(Path(td) / f"{g}.tar.gz")
        after = _files(GROUPS[g])
        print(f"[store] {g}: {len(missing):,} of {len(stored):,} stored files were missing here — {n_:,} restored ({len(after):,} files now)")


def save(key_class: str) -> None:
    if not _release_exists():
        _gh(["release", "create", TAG, "-R", REPO, "--title", TITLE, "--notes", NOTES, "--latest=false"])
        print(f"[store] created the store in {REPO}")
    man = _manifest()
    changed = False
    for g in _groups_for(key_class, saving=True):
        local = _files(GROUPS[g])
        if not local:
            print(f"[store] {g}: nothing here to store")
            continue
        old = (man.get(g) or {})
        stored = set(old.get("names") or [])
        new = [n for n in local if n not in stored]
        resized = sum(1 for n, b in local.items() if n in stored and (old.get("sizes") or {}).get(n) not in (None, b))
        if not new and not resized:
            print(f"[store] {g}: nothing new ({len(local):,} files, all stored)")
            continue
        missing = [n for n in stored if n not in local]
        with tempfile.TemporaryDirectory() as td:
            if missing:                                        # keep what the store has and this run did not need
                _gh(["release", "download", TAG, "-R", REPO, "-p", f"{g}.tar.gz", "-D", td, "--clobber"])
                _unpack_missing(Path(td) / f"{g}.tar.gz")
                local = _files(GROUPS[g])
            arc = Path(td) / f"{g}.tar.gz"
            _pack(arc, GROUPS[g], 1 if g == "prices" else 6)   # price files are compressed already
            _gh(["release", "upload", TAG, str(arc), "-R", REPO, "--clobber"])
            mb = arc.stat().st_size / 1e6
        man[g] = {"names": sorted(local), "sizes": local, "files": len(local), "saved_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                  "archive_mb": round(mb, 1)}
        changed = True
        print(f"[store] {g}: stored {len(local):,} files ({len(new):,} new, {resized:,} changed) — {mb:,.0f} MB")
    if changed:
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "manifest.json"
            f.write_text(json.dumps(man))
            _gh(["release", "upload", TAG, str(f), "-R", REPO, "--clobber"])


def purge() -> None:
    if not _release_exists():
        print(f"[store] nothing stored in {REPO}")
        return
    _gh(["release", "delete", TAG, "-R", REPO, "--cleanup-tag", "--yes"])
    print(f"[store] the store in {REPO} is deleted")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["restore", "save", "purge"])
    ap.add_argument("--key-class", choices=["default", "full"], default="default")
    a = ap.parse_args()
    if not os.environ.get("GH_TOKEN", "").strip():
        print("[store] no token for the private store — it is not used")
        return 0
    try:
        {"restore": lambda: restore(a.key_class), "save": lambda: save(a.key_class), "purge": purge}[a.action]()
    except Exception as ex:                                    # noqa: BLE001 — the store must never stop a backtest
        print(f"[store] {a.action} failed: {str(ex)[:300]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
