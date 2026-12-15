"""Cache locations. Everything fetched or built lives under one root, never in the repo.

The root is ``~/.cache/duckgym`` unless ``DUCKGYM_CACHE`` is set (tests point it at a temp dir).
"""

from __future__ import annotations

import os
from pathlib import Path

SUBDIRS = ("raw", "db", "inst", "work", "hf", "runs", "tasks")


def cache_root() -> Path:
    env = os.environ.get("DUCKGYM_CACHE")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "duckgym"


def cache_dir(name: str) -> Path:
    """Return (and create) one of the cache subdirectories."""
    if name not in SUBDIRS:
        raise ValueError(f"unknown cache subdir {name!r}; expected one of {SUBDIRS}")
    p = cache_root() / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def raw_dir(db: str) -> Path:
    p = cache_dir("raw") / db
    p.mkdir(parents=True, exist_ok=True)
    return p


def db_file(db: str) -> Path:
    """Path of the base DuckDB file for a database: ``db/<db>/<db>.duckdb``."""
    return cache_dir("db") / db / f"{db}.duckdb"


def work_dir() -> Path:
    return cache_dir("work")


def sibling_file(db: str) -> Path:
    """Base-format file of the same database for another real period: ``db/<db>/sibling/<db>.duckdb``."""
    return cache_dir("db") / db / "sibling" / f"{db}.duckdb"


def inst_file(db: str, name: str) -> Path:
    """Instance file ``inst/<db>/<name>/<db>.duckdb`` (same stem as the base, so catalog names match)."""
    return cache_dir("inst") / db / name / f"{db}.duckdb"
