"""Global hidden instances: other DuckDB files with the base schema and the base file's stem.

Kinds (all built from the base file in ``db/<db>/<db>.duckdb``):
- ``shuffle``: every table with the same rows in another order (``ORDER BY hash(rowid, seed)``).
- ``subsample``: fact tables keep the rows with ``hash(rowid, seed) % 1_000_000 < frac * 1_000_000``,
  in base order; dim tables and the harness table are copied whole.
- ``sibling``: fact tables come from the sibling build (same schema, another real period: FEC 2022
  cycle, TLC 2024-02, GHCN 2022); dim tables and the harness table are copied whole from the base. Only for
  databases with a sibling build.

Each instance is ``inst/<db>/<name>/<db>.duckdb``, so a catalog-qualified name such as
``fec.main.pas2`` in a submission resolves to the instance's own data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb

from duckgym import paths
from duckgym.data.common import building, table_counts
from duckgym.data.roles import role

SIBLING_PERIOD = {"fec": "2021-2022 cycle", "tlc": "2024-02", "ghcn": "2022"}
FRAC_SCALE = 1_000_000


class SchemaMismatch(RuntimeError):
    pass


@dataclass(frozen=True)
class InstanceSpec:
    kind: str  # "shuffle" | "subsample" | "sibling"
    seed: int = 0
    frac: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("shuffle", "subsample", "sibling"):
            raise ValueError(f"unknown instance kind {self.kind!r}")
        if (self.kind == "subsample") != (self.frac is not None):
            raise ValueError("frac is required for subsample instances and only for them")
        if self.frac is not None and not 0 < self.frac < 1:
            raise ValueError("frac must be in (0, 1)")

    @property
    def name(self) -> str:
        if self.kind == "subsample":
            return f"subsample{round(self.frac * 100)}-{self.seed}"
        return f"{self.kind}-{self.seed}"


def global_specs(db: str) -> list[InstanceSpec]:
    """The prebuilt instances of a database: one shuffle, two subsamples, and a sibling where defined."""
    specs = [InstanceSpec("shuffle"), InstanceSpec("subsample", frac=0.6), InstanceSpec("subsample", frac=0.8)]
    if db in SIBLING_PERIOD and paths.sibling_file(db).exists():
        specs.append(InstanceSpec("sibling"))
    elif db in SIBLING_PERIOD:  # fallback when the sibling period could not be fetched or built
        specs.append(InstanceSpec("subsample", seed=1, frac=0.7))
    return specs


TRAIN_GLOBAL_SEED = 1000


def namespace_specs(db: str, namespace: str) -> list[InstanceSpec]:
    """Prebuilt instances of a seed namespace. ``eval`` (STRICT): the shuffle, the 60% and 80% subsamples, and the
    sibling or a third subsample. ``train`` (G3_hard): its own shuffle and a 70% subsample with seed 1000, so no
    file is shared with ``eval``."""
    if namespace == "train":
        return [InstanceSpec("shuffle", seed=TRAIN_GLOBAL_SEED),
                InstanceSpec("subsample", seed=TRAIN_GLOBAL_SEED, frac=0.7)]
    if namespace != "eval":
        raise ValueError(f"unknown namespace {namespace!r}")
    specs = global_specs(db)
    if len(specs) == 3:  # no sibling period for this database: a third subsample
        specs.append(InstanceSpec("subsample", seed=1, frac=0.7))
    return specs


def all_global_specs(db: str) -> list[InstanceSpec]:
    """Every prebuilt instance of a database: both namespaces, ``eval`` first."""
    return namespace_specs(db, "eval") + namespace_specs(db, "train")


def sibling_raw_present(db: str) -> bool:
    """Whether the source files of the sibling period are in the raw cache."""
    raw = paths.raw_dir(db)
    if db == "fec":
        from duckgym.data.build_fec import TABLES

        return all((raw / f"{t}22.zip").exists() for t in TABLES)
    if db == "tlc":
        from duckgym.data.build_tlc import trips_file

        return (raw / trips_file("2024-02")).exists()
    if db == "ghcn":
        from duckgym.data.build_ghcn import SIBLING_YEAR, year_present

        return year_present(raw, SIBLING_YEAR)
    return False


def _sql_str(p: Path) -> str:
    return "'" + str(p).replace("'", "''") + "'"


def _tables(con: duckdb.DuckDBPyConnection, catalog: str) -> list[str]:
    return [r[0] for r in con.execute(
        "SELECT table_name FROM duckdb_tables() WHERE database_name = ? AND schema_name = 'main' "
        "ORDER BY table_name", [catalog]).fetchall()]


def _schema(con: duckdb.DuckDBPyConnection, catalog: str, table: str) -> list[tuple[str, str]]:
    return [(r[0], r[1]) for r in con.execute(
        "SELECT column_name, data_type FROM duckdb_columns() WHERE database_name = ? AND schema_name = 'main' "
        "AND table_name = ? ORDER BY column_index", [catalog, table]).fetchall()]


def build_instance(db: str, spec: InstanceSpec, base: Path | None = None, sibling: Path | None = None,
                   out: Path | None = None) -> dict[str, int]:
    """Build one instance file and return its row counts per table."""
    base = Path(base or paths.db_file(db))
    out = Path(out or paths.inst_file(db, spec.name))
    if out.stem != base.stem:
        raise ValueError(f"instance file {out} must have the base stem {base.stem!r}")
    if spec.kind == "sibling":
        sibling = Path(sibling or paths.sibling_file(db))
        if db not in SIBLING_PERIOD or not sibling.exists():
            raise FileNotFoundError(f"no sibling build for {db} at {sibling}")
    with building(out) as con:
        con.execute(f"ATTACH {_sql_str(base)} AS src (READ_ONLY)")
        if spec.kind == "sibling":
            con.execute(f"ATTACH {_sql_str(sibling)} AS sib (READ_ONLY)")
        for t in _tables(con, "src"):
            r = role(db, t)
            if spec.kind == "shuffle":
                sql = f'SELECT * FROM src.main."{t}" ORDER BY hash(rowid, {spec.seed}), rowid'
            elif r != "fact":
                sql = f'SELECT * FROM src.main."{t}" ORDER BY rowid'
            elif spec.kind == "subsample":
                cut = round(spec.frac * FRAC_SCALE)
                sql = (f'SELECT * FROM src.main."{t}" WHERE hash(rowid, {spec.seed}) % {FRAC_SCALE} < {cut} '
                       "ORDER BY rowid")
            else:
                if _schema(con, "sib", t) != _schema(con, "src", t):
                    raise SchemaMismatch(f"sibling {db}.{t} schema differs from base")
                sql = f'SELECT * FROM sib.main."{t}" ORDER BY rowid'
            con.execute(f'CREATE TABLE "{t}" AS {sql}')
        con.execute("DETACH src")
        if spec.kind == "sibling":
            con.execute("DETACH sib")
        counts = table_counts(con)
    return counts


def build_global(db: str) -> list[tuple[InstanceSpec, Path, dict[str, int]]]:
    out = []
    for spec in all_global_specs(db):
        counts = build_instance(db, spec)
        out.append((spec, paths.inst_file(db, spec.name), counts))
    return out


def table_checksum(con: duckdb.DuckDBPyConnection, table: str) -> tuple[int, int]:
    """Order-insensitive checksum of a table: (row count, sum of per-row hashes of the row text)."""
    n, s = con.execute(f"SELECT count(*), coalesce(sum(hash(x::VARCHAR)::HUGEINT), 0) FROM {table} AS x").fetchone()
    return int(n), int(s)
