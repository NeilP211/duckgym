"""Data cards: one record per database of where its data came from and what the build did to it.

``duckgym cards`` writes ``results/data_cards.json``. Every field comes from a file: the pinned
entries of ``sources.toml`` (url, bytes, sha256, retrieval date, license note), the base and sibling
files (table row counts, read back from the DuckDB files), the build sidecars (sampling rules and
cuts), ``roles.py`` (table roles) and the instance plan (``namespace_specs``). Paths are written relative
to the cache root, so the card holds no machine-specific path.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb

from duckgym import paths
from duckgym.data import fetch as fetch_mod
from duckgym.data.common import table_counts
from duckgym.data.harness import HARNESS_TABLE
from duckgym.data.instances import SIBLING_PERIOD, namespace_specs
from duckgym.data.roles import DB_SPLIT, ROLES
from duckgym.sandbox import SEALED_CONFIG

CARD_VERSION = 1
TEST_FALLBACK = "NHANES (spec section 5) replaces ghcn when the GHCN partitions cannot be listed"


class MissingBuild(RuntimeError):
    pass


def _rel(p: Path) -> str:
    return Path(p).relative_to(paths.cache_root()).as_posix()


def _rows(db_path: Path) -> dict[str, int]:
    con = duckdb.connect(str(db_path), read_only=True, config=SEALED_CONFIG)
    try:
        return {t: n for t, n in table_counts(con).items() if t != HARNESS_TABLE}
    finally:
        con.close()


def _build_info(db_path: Path) -> dict:
    p = Path(db_path).with_suffix(".build.json")
    return json.loads(p.read_text()) if p.exists() else {}


def _sources(entry: dict) -> list[dict]:
    out = []
    for f in entry.get("files", []):
        out.append({"name": f["name"], "url": f["url"], "bytes": f["bytes"], "sha256": f["sha256"],
                    "retrieved": f["retrieved"]})
    for li in entry.get("listings", []):
        out.append({"name": li["name"], "url": li["url"], "s3_prefix": li["prefix"], "objects": li["objects"],
                    "bytes": li["bytes"], "sha256": li["sha256"], "sha256_rule": "sha256 of the sorted per-object "
                    "sha256 hex digests, one per line (object names change when the publisher rewrites them)",
                    "retrieved": li["retrieved"]})
    return out


def card(db: str, sources: dict) -> dict:
    base = paths.db_file(db)
    if not base.exists():
        raise MissingBuild(f"{base} not built; run duckgym fetch/build first")
    entry = sources[db]
    fallbacks: list[str] = []
    unpinned = [f["name"] for f in entry.get("files", []) + entry.get("listings", []) if not f.get("sha256")]
    if unpinned:
        fallbacks.append(f"sources never fetched (not pinned): {unpinned}")
    info = _build_info(base)
    sibling = None
    if db in SIBLING_PERIOD:
        sib = paths.sibling_file(db)
        if sib.exists():
            sinfo = _build_info(sib)
            sibling = {"period": SIBLING_PERIOD[db], "file": _rel(sib), "bytes": sib.stat().st_size,
                       "rows": _rows(sib), "sampling": sinfo.get("sampling", {})}
        else:
            fallbacks.append(f"sibling period {SIBLING_PERIOD[db]} not built: a third subsample "
                             "(subsample70-1) replaces the sibling instance")
    instances = []
    for ns in ("eval", "train"):
        for spec in namespace_specs(db, ns):
            f = paths.inst_file(db, spec.name)
            instances.append({"name": spec.name, "namespace": ns, "kind": spec.kind, "seed": spec.seed,
                              "frac": spec.frac, "built": f.exists(), "rows": _rows(f) if f.exists() else None})
    rows = _rows(base)
    return {
        "db": db,
        "split": DB_SPLIT[db],
        "publisher": entry.get("publisher", ""),
        "license": entry.get("license", ""),
        "sources": _sources(entry),
        "source_bytes": sum(s["bytes"] for s in _sources(entry)),
        "base": {"file": _rel(base), "bytes": base.stat().st_size, "rows": rows},
        "roles": {t: ROLES[db][t] for t in sorted(rows)},
        "sampling": info.get("sampling", {}),
        "build": {k: v for k, v in info.items() if k not in ("sampling", "rows", "db")},
        "sibling": sibling,
        "global_instances": instances,
        "fallbacks": fallbacks,
    }


def make_cards(dbs: list[str] | None = None) -> dict:
    sources = fetch_mod.load_sources()
    dbs = dbs or list(DB_SPLIT)
    cards = {db: card(db, sources) for db in dbs}
    test_dbs = [db for db in dbs if DB_SPLIT[db] == "test"]
    return {
        "card_version": CARD_VERSION,
        "databases": cards,
        "train_databases": [db for db in dbs if DB_SPLIT[db] == "train"],
        "test_databases": test_dbs,
        "test_database_fallback": {"rule": TEST_FALLBACK, "taken": "ghcn" not in test_dbs},
    }


def write_cards(out: str | Path = "results/data_cards.json", dbs: list[str] | None = None) -> tuple[Path, dict]:
    cards = make_cards(dbs)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cards, indent=2, sort_keys=True) + "\n")
    return out, cards
