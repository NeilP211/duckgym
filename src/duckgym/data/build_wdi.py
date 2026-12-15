"""Build the World Development Indicators database (a held-out test database).

Tables:
- ``country``: one row per entry of WDICountry.csv. Regional and income aggregates (for example
  ``AFE``, ``WLD``) are kept beside real countries, as in the source; they have a NULL ``region``.
- ``series``: the kept indicators with their metadata from WDISeries.csv.
- ``wdi_data``: long format (country_code, series_code, year, value), one row per non-empty cell of
  WDICSV.csv for the kept series and the years 2000 to 2023. Empty cells give no row, so missing years
  are absent rows, as in the source.

Kept series: coverage is the number of non-empty cells of a series over all WDICSV rows (countries and
aggregates) in 2000 to 2023. The best-covered series of each WDI topic (``PER_TOPIC``) is a candidate,
and the ``N_SERIES`` candidates with the highest coverage are kept (ties broken by indicator code).
Without the topic cap the 60 best-covered series are all complete population-structure series.
Values are DOUBLE: the source prints binary floating-point values with up to 17 significant digits,
not fixed-scale decimals.
"""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

from duckgym.data.common import MAX_ROWS, building, extract_members, write_build_info
from duckgym.data.harness import canary_token, create_harness_table

ZIP_NAME = "WDI_CSV.zip"
DATA_CSV = "WDICSV.csv"
COUNTRY_CSV = "WDICountry.csv"
SERIES_CSV = "WDISeries.csv"
FIRST_YEAR, LAST_YEAR = 2000, 2023
N_SERIES = 60
PER_TOPIC = 1

DATA_ID_COLUMNS = ["Country Name", "Country Code", "Indicator Name", "Indicator Code"]
# (source header, column name) of the kept columns; the builder fails if a source header is missing.
COUNTRY_COLUMNS = [
    ("Country Code", "country_code"), ("Short Name", "short_name"), ("Table Name", "table_name"),
    ("Long Name", "long_name"), ("2-alpha code", "alpha2_code"), ("Currency Unit", "currency_unit"),
    ("Region", "region"), ("Income Group", "income_group"), ("Lending category", "lending_category"),
]
SERIES_COLUMNS = [
    ("Series Code", "series_code"), ("Topic", "topic"), ("Indicator Name", "indicator_name"),
    ("Unit of measure", "unit_of_measure"), ("Periodicity", "periodicity"),
    ("Aggregation method", "aggregation_method"), ("License Type", "license_type"),
]


class HeaderMismatch(RuntimeError):
    pass


def _header(path: Path) -> list[str]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return next(csv.reader(f))


def _read_sql(path: Path, header: list[str]) -> str:
    """read_csv of a WDI file with every column VARCHAR, named by the header (BOM stripped)."""
    names = "[" + ", ".join("'" + h.replace("'", "''") + "'" for h in header) + "]"
    p = str(path).replace("'", "''")
    return f"read_csv('{p}', header=false, skip=1, names={names}, all_varchar=true, quote='\"', escape='\"')"


def _select(src: str, cols: list[tuple[str, str]], header: list[str], path: Path) -> str:
    missing = [h for h, _ in cols if h not in header]
    if missing:
        raise HeaderMismatch(f"{path} lacks columns {missing}")
    return ", ".join(f'nullif(trim("{h}"), \'\') AS {c}' for h, c in cols) + f" FROM {src}"


def build_wdi(raw: Path, out: Path, build_seed: int = 0, n_series: int = N_SERIES, per_topic: int = PER_TOPIC,
              max_rows: int = MAX_ROWS) -> dict[str, int]:
    """Build ``out`` from ``raw/WDI_CSV.zip``. Returns row counts."""
    raw = Path(raw)
    x = raw / "x_wdi"
    files = extract_members(raw / ZIP_NAME, [DATA_CSV, COUNTRY_CSV, SERIES_CSV], x)
    try:
        dh = _header(files[DATA_CSV])
        if dh[:4] != DATA_ID_COLUMNS:
            raise HeaderMismatch(f"{DATA_CSV} starts with {dh[:4]}, expected {DATA_ID_COLUMNS}")
        years = [str(y) for y in range(FIRST_YEAR, LAST_YEAR + 1)]
        if any(y not in dh for y in years):
            raise HeaderMismatch(f"{DATA_CSV} lacks some of the years {FIRST_YEAR} to {LAST_YEAR}")
        counts: dict[str, int] = {}
        with building(out) as con:
            con.execute(f"CREATE TEMP TABLE wide AS SELECT * FROM {_read_sql(files[DATA_CSV], dh)}")
            year_cols = ", ".join(f'"{y}"' for y in years)
            con.execute(
                "CREATE TEMP TABLE long AS SELECT \"Country Code\" AS country_code, \"Indicator Code\" AS series_code, "
                "CAST(yr AS INTEGER) AS year, val FROM (UNPIVOT wide ON " + year_cols + " INTO NAME yr VALUE val) "
                "WHERE val IS NOT NULL AND trim(val) <> ''")
            sh = _header(files[SERIES_CSV])
            sel = _select(_read_sql(files[SERIES_CSV], sh), SERIES_COLUMNS, sh, files[SERIES_CSV])
            con.execute(f"CREATE TEMP TABLE all_series AS SELECT {sel}")
            # Coverage = non-empty cells in the year range. The best-covered series of each topic, then the
            # n_series of those with the most cells (ties by code).
            kept = [r[0] for r in con.execute(
                "WITH cov AS (SELECT l.series_code, count(*) AS n, s.topic FROM long l "
                "JOIN all_series s USING (series_code) GROUP BY l.series_code, s.topic), "
                "best AS (SELECT *, row_number() OVER (PARTITION BY topic ORDER BY n DESC, series_code) AS rk "
                "FROM cov) "
                f"SELECT series_code FROM best WHERE rk <= {int(per_topic)} ORDER BY n DESC, series_code "
                f"LIMIT {int(n_series)}").fetchall()]
            con.execute("CREATE TEMP TABLE kept AS SELECT unnest(?::VARCHAR[]) AS series_code", [kept])
            ch = _header(files[COUNTRY_CSV])
            cddl = ", ".join(f"{c} VARCHAR" for _, c in COUNTRY_COLUMNS)
            con.execute(f"CREATE TABLE country ({cddl})")
            csel = _select(_read_sql(files[COUNTRY_CSV], ch), COUNTRY_COLUMNS, ch, files[COUNTRY_CSV])
            con.execute(f"INSERT INTO country SELECT {csel}")
            sddl = ", ".join(f"{c} VARCHAR" for _, c in SERIES_COLUMNS)
            con.execute(f"CREATE TABLE series ({sddl})")
            con.execute("INSERT INTO series SELECT * FROM all_series "
                        "WHERE series_code IN (SELECT series_code FROM kept) ORDER BY series_code")
            con.execute("CREATE TABLE wdi_data (country_code VARCHAR, series_code VARCHAR, year INTEGER, value DOUBLE)")
            # Explicit CAST (not TRY_CAST): a value that is not a number fails the build.
            con.execute(
                "INSERT INTO wdi_data SELECT country_code, series_code, year, CAST(val AS DOUBLE) FROM long "
                "WHERE series_code IN (SELECT series_code FROM kept) ORDER BY country_code, series_code, year")
            create_harness_table(con, canary_token("wdi", build_seed))
            for t in ("country", "series", "wdi_data"):
                counts[t] = con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
            if counts["wdi_data"] > max_rows:
                raise ValueError(f"wdi_data has {counts['wdi_data']} rows, over the {max_rows} cap")
            for t in ("wide", "long", "kept", "all_series"):
                con.execute(f"DROP TABLE {t}")
    finally:
        shutil.rmtree(x, ignore_errors=True)
    write_build_info(out, {"db": "wdi", "rows": counts, "sampling": {
        "wdi_data": {"rule": f"long format of {DATA_CSV}, years {FIRST_YEAR} to {LAST_YEAR}, non-empty cells only, "
                             f"the best-covered {per_topic} series per WDISeries topic, then the {n_series} "
                             "of those with the most non-empty cells in those years (ties by code)",
                     "series": kept},
        "series": {"rule": "only the kept series"},
        "country": {"rule": f"every row of {COUNTRY_CSV}, aggregates included"}}})
    return counts
