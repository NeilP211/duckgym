"""Build the GHCN-Daily weather database for one year (a held-out test database).

Tables:
- ``stations``: every GHCN station with a ``US`` id whose state is in ``STATES``, parsed from the
  fixed-width ghcnd-stations.txt (column positions from the NOAA readme, section IV). Missing
  elevations stay as the source's ``-999.9``; empty text fields are NULL.
- ``obs``: daily observations of TMAX, TMIN, PRCP and SNOW from the by-year parquet partitions, for a
  hash sample of those stations. Values stay in the source units (TMAX and TMIN in tenths of a degree
  C, PRCP in tenths of mm, SNOW in mm), dates stay ``YYYYMMDD`` text, and rows with a non-null quality
  flag are kept with the flag, as in the source.

Sample rule: a station's observations are kept when ``hash(id) % 100 < k``. For the base year, k is
the largest cut that keeps ``obs`` within the row cap; a sibling year is built with the base year's k,
so both years cover the same station sample.
"""

from __future__ import annotations

import json
from pathlib import Path

from duckgym.data.common import HASH_BUCKETS, MAX_ROWS, building, choose_bucket_cut, write_build_info
from duckgym.data.harness import canary_token, create_harness_table

STATIONS_FILE = "ghcnd-stations.txt"
STATES = ("AZ", "ME", "NC", "WA")
ELEMENTS = ("TMAX", "TMIN", "PRCP", "SNOW")
BASE_YEAR, SIBLING_YEAR = 2023, 2022

# (name, type, first column, width) from the NOAA GHCN-Daily readme, "FORMAT OF ghcnd-stations.txt".
STATION_FIELDS = [
    ("id", "VARCHAR", 1, 11), ("latitude", "DOUBLE", 13, 8), ("longitude", "DOUBLE", 22, 9),
    ("elevation", "DOUBLE", 32, 6), ("state", "VARCHAR", 39, 2), ("name", "VARCHAR", 42, 30),
    ("gsn_flag", "VARCHAR", 73, 3), ("hcn_crn_flag", "VARCHAR", 77, 3), ("wmo_id", "VARCHAR", 81, 5),
]
# Published parquet schema of the by_year partitions. A drift fails the build.
OBS_COLUMNS = [("ID", "VARCHAR"), ("DATE", "VARCHAR"), ("DATA_VALUE", "BIGINT"), ("M_FLAG", "VARCHAR"),
               ("Q_FLAG", "VARCHAR"), ("S_FLAG", "VARCHAR"), ("OBS_TIME", "VARCHAR")]


class SchemaMismatch(RuntimeError):
    pass


def _q(p: Path | str) -> str:
    return "'" + str(p).replace("'", "''") + "'"


def year_dirs(raw: Path, year: int) -> list[Path]:
    return [Path(raw) / f"YEAR={year}" / f"ELEMENT={e}" for e in ELEMENTS]


def year_present(raw: Path, year: int) -> bool:
    return all(d.is_dir() and any(d.glob("*.parquet")) for d in year_dirs(raw, year))


def station_cut_of(base: Path) -> int:
    """The station cut k recorded by the base build (the sibling year reuses it)."""
    info = Path(base).with_suffix(".build.json")
    if not info.exists():
        raise FileNotFoundError(f"{info} missing: build the ghcn base year before its sibling")
    return int(json.loads(info.read_text())["station_cut"])


def build_ghcn(raw: Path, out: Path, year: int = BASE_YEAR, station_cut: int | None = None, build_seed: int = 0,
               max_rows: int = MAX_ROWS) -> dict[str, int]:
    """Build ``out`` for one year. ``station_cut`` fixes k (used for the sibling year); None picks it."""
    raw = Path(raw)
    files = [str(f) for d in year_dirs(raw, year) for f in sorted(d.glob("*.parquet"))]
    if not files or not year_present(raw, year):
        raise FileNotFoundError(f"no parquet partitions for {year} under {raw}")
    counts: dict[str, int] = {}
    with building(out) as con:
        flist = "[" + ", ".join(_q(f) for f in files) + "]"
        src = f"read_parquet({flist}, hive_partitioning=true, union_by_name=false)"
        got = [(r[0], r[1]) for r in con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()]
        want = OBS_COLUMNS + [("ELEMENT", "VARCHAR"), ("YEAR", "BIGINT")]
        if got != want:
            raise SchemaMismatch(f"GHCN {year} parquet schema {got} differs from the expected {want}")
        ddl = ", ".join(f"{n} {t}" for n, t, _, _ in STATION_FIELDS)
        con.execute(f"CREATE TABLE stations ({ddl})")
        fields = ", ".join(
            f"nullif(trim(substr(line, {s}, {w})), '')" + (f"::{t}" if t != "VARCHAR" else "") + f" AS {n}"
            for n, t, s, w in STATION_FIELDS)
        states = ", ".join(f"'{s}'" for s in STATES)
        con.execute(
            f"INSERT INTO stations SELECT * FROM (SELECT {fields} FROM read_csv({_q(raw / STATIONS_FILE)}, "
            "columns={'line': 'VARCHAR'}, delim='\\t', header=false, quote='', escape='', auto_detect=false)) "
            f"WHERE id LIKE 'US%' AND state IN ({states}) ORDER BY id")
        con.execute(
            "CREATE TEMP TABLE o AS SELECT ID AS id, DATE AS date, ELEMENT AS element, DATA_VALUE AS data_value, "
            f"M_FLAG AS m_flag, Q_FLAG AS q_flag, S_FLAG AS s_flag, OBS_TIME AS obs_time FROM {src} "
            "WHERE ID IN (SELECT id FROM stations)")
        if station_cut is None:
            buckets = dict(con.execute(
                f"SELECT hash(id) % {HASH_BUCKETS}, count(*) FROM o GROUP BY 1").fetchall())
            station_cut = choose_bucket_cut(buckets, max_rows)
        con.execute(
            "CREATE TABLE obs (id VARCHAR, date VARCHAR, element VARCHAR, data_value BIGINT, m_flag VARCHAR, "
            "q_flag VARCHAR, s_flag VARCHAR, obs_time VARCHAR)")
        con.execute(f"INSERT INTO obs SELECT * FROM o WHERE hash(id) % {HASH_BUCKETS} < {int(station_cut)} "
                    "ORDER BY id, element, date")
        source_rows = con.execute("SELECT count(*) FROM o").fetchone()[0]
        con.execute("DROP TABLE o")
        create_harness_table(con, canary_token("ghcn", build_seed))
        for t in ("stations", "obs"):
            counts[t] = con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
        if counts["obs"] > max_rows:
            raise ValueError(f"obs has {counts['obs']} rows, over the {max_rows} cap (station cut {station_cut})")
    write_build_info(out, {"db": "ghcn", "year": year, "rows": counts, "station_cut": int(station_cut), "sampling": {
        "stations": {"rule": f"ghcnd-stations.txt rows with a US id and state in {list(STATES)}"},
        "obs": {"rule": f"elements {list(ELEMENTS)} of YEAR={year}, stations of the stations table with "
                        f"hash(id) % {HASH_BUCKETS} < {int(station_cut)}, ordered by id, element, date",
                "source_rows_in_states": int(source_rows)}}})
    return counts
