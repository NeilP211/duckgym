"""Build the NYC TLC yellow-taxi database for one month.

Tables: ``trips`` (a deterministic 10% hash sample of one month of yellow-taxi trip records) and
``zones`` (the taxi zone lookup), plus the harness table. Column names are the published parquet and
CSV names lowercased; types are the published parquet types (money columns are DOUBLE in the source
and stay DOUBLE). Source quirks are kept: trips whose pickup falls outside the month, non-positive
fares and distances, null passenger counts, unknown zone ids.

Sample rule: a source row is kept when ``hash(file_row_number) % 100 < 10``, where
``file_row_number`` is the row position in the parquet file. Kept rows keep file order.
"""

from __future__ import annotations

from pathlib import Path

from duckgym.data.common import MAX_ROWS, building, write_build_info
from duckgym.data.harness import canary_token, create_harness_table

SAMPLE_PCT = 10
ZONES_FILE = "taxi_zone_lookup.csv"

# Published parquet schema (2024 files). A drift fails the build instead of changing types silently.
TRIP_COLUMNS: list[tuple[str, str]] = [
    ("VendorID", "INTEGER"), ("tpep_pickup_datetime", "TIMESTAMP"), ("tpep_dropoff_datetime", "TIMESTAMP"),
    ("passenger_count", "BIGINT"), ("trip_distance", "DOUBLE"), ("RatecodeID", "BIGINT"),
    ("store_and_fwd_flag", "VARCHAR"), ("PULocationID", "INTEGER"), ("DOLocationID", "INTEGER"),
    ("payment_type", "BIGINT"), ("fare_amount", "DOUBLE"), ("extra", "DOUBLE"), ("mta_tax", "DOUBLE"),
    ("tip_amount", "DOUBLE"), ("tolls_amount", "DOUBLE"), ("improvement_surcharge", "DOUBLE"),
    ("total_amount", "DOUBLE"), ("congestion_surcharge", "DOUBLE"), ("Airport_fee", "DOUBLE"),
]
ZONE_COLUMNS: list[tuple[str, str]] = [
    ("LocationID", "INTEGER"), ("Borough", "VARCHAR"), ("Zone", "VARCHAR"), ("service_zone", "VARCHAR"),
]


class SchemaMismatch(RuntimeError):
    pass


def trips_file(month: str) -> str:
    return f"yellow_tripdata_{month}.parquet"


def build_tlc(raw: Path, out: Path, month: str = "2024-01", build_seed: int = 0,
              max_rows: int = MAX_ROWS) -> dict[str, int]:
    """Build ``out`` from ``raw/yellow_tripdata_<month>.parquet`` and the zone lookup. Returns row counts."""
    raw = Path(raw)
    pq = raw / trips_file(month)
    counts: dict[str, int] = {}
    with building(out) as con:
        got = [(r[0], r[1]) for r in con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(pq)]).fetchall()]
        if got != TRIP_COLUMNS:
            raise SchemaMismatch(f"{pq} schema {got} differs from the expected {TRIP_COLUMNS}")
        ddl = ", ".join(f"{c.lower()} {t}" for c, t in TRIP_COLUMNS)
        con.execute(f"CREATE TABLE trips ({ddl})")
        sel = ", ".join(f'"{c}"' for c, _ in TRIP_COLUMNS)
        con.execute(
            f"INSERT INTO trips SELECT {sel} FROM read_parquet(?, file_row_number=true) "
            f"WHERE hash(file_row_number) % 100 < {SAMPLE_PCT} ORDER BY file_row_number", [str(pq)])
        zddl = ", ".join(f"{c.lower()} {t}" for c, t in ZONE_COLUMNS)
        con.execute(f"CREATE TABLE zones ({zddl})")
        names = [c for c, _ in ZONE_COLUMNS]
        zsel = ", ".join(f"CAST({c} AS {t})" if t != "VARCHAR" else c for c, t in ZONE_COLUMNS)
        con.execute(
            f"INSERT INTO zones SELECT {zsel} FROM read_csv(?, header=true, names=?, all_varchar=true)",
            [str(raw / ZONES_FILE), names])
        create_harness_table(con, canary_token("tlc", build_seed))
        for t in ("trips", "zones"):
            counts[t] = con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
        if counts["trips"] > max_rows:
            raise ValueError(f"trips has {counts['trips']} rows, over the {max_rows} cap")
    write_build_info(out, {"db": "tlc", "month": month, "rows": counts, "sampling": {
        "trips": {"rule": f"hash(file_row_number) % 100 < {SAMPLE_PCT}", "source_file": pq.name}}})
    return counts
