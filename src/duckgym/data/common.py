"""Helpers shared by the database builders.

Every builder writes to ``<name>.building.duckdb`` next to the target and renames it at the end, so
an interrupted build never leaves a half-written base file. Each build also writes a small JSON
sidecar (``<db>.build.json``) with row counts and the sampling rules applied, for the data cards.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import zipfile
from collections.abc import Iterator
from pathlib import Path

import duckdb

MAX_ROWS = 500_000  # largest table in a base file (spec section 5)
MAX_BYTES = 40 * 1024 * 1024  # base file size cap
HASH_BUCKETS = 100

BUILD_CONFIG = {"threads": 1, "memory_limit": "1GB"}


@contextlib.contextmanager
def building(out: Path) -> Iterator[duckdb.DuckDBPyConnection]:
    """Open a fresh build file for ``out``; on success checkpoint, close and rename it over ``out``."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".building" + out.suffix)
    for p in (tmp, tmp.with_name(tmp.name + ".wal")):
        p.unlink(missing_ok=True)
    try:
        con = duckdb.connect(str(tmp), config=BUILD_CONFIG)
        try:
            yield con
            con.execute("CHECKPOINT")
        finally:
            con.close()
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
        tmp.with_name(tmp.name + ".wal").unlink(missing_ok=True)


def extract_members(zpath: Path, members: list[str], dest: Path) -> dict[str, Path]:
    """Extract the named members (matched by base name) of a zip into ``dest`` (flat)."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    out: dict[str, Path] = {}
    with zipfile.ZipFile(zpath) as z:
        by_base = {Path(n).name: n for n in z.namelist() if not n.endswith("/")}
        for m in members:
            if m not in by_base:
                raise RuntimeError(f"{zpath} has no member {m!r}")
            target = dest / m
            with z.open(by_base[m]) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            out[m] = target
    return out


def check_decimal_scale(con: duckdb.DuckDBPyConnection, relation: str, columns: list[str], scale: int) -> None:
    """Fail if any value of the VARCHAR ``columns`` has more fractional digits than ``scale``.

    CAST to DECIMAL rounds silently, so this check is what keeps the cast exact."""
    for c in columns:
        got = con.execute(
            f"SELECT max(length(split_part({c}, '.', 2))) FROM {relation} WHERE {c} IS NOT NULL").fetchone()[0]
        if got is not None and got > scale:
            raise ValueError(f"{relation}.{c} has values with {got} fractional digits, more than DECIMAL scale {scale}")


def choose_bucket_cut(bucket_counts: dict[int, int], cap: int) -> int:
    """Largest k in 0..HASH_BUCKETS such that rows in buckets < k number at most ``cap``.

    Returns HASH_BUCKETS (keep everything) when the total is already within the cap."""
    total = 0
    for k in range(HASH_BUCKETS):
        total += bucket_counts.get(k, 0)
        if total > cap:
            return k
    return HASH_BUCKETS


def table_counts(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    names = [r[0] for r in con.execute(
        "SELECT table_name FROM duckdb_tables() WHERE database_name = current_database() ORDER BY table_name"
    ).fetchall()]
    return {n: con.execute(f'SELECT count(*) FROM "{n}"').fetchone()[0] for n in names}


def write_build_info(out: Path, info: dict) -> Path:
    p = Path(out).with_suffix(".build.json")
    p.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    return p
