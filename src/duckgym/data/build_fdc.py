"""Build the USDA FoodData Central database from the full CSV release.

Tables: ``food``, ``food_category``, ``nutrient``, ``measure_unit`` (lookup and entity tables) and
``food_nutrient``, ``food_portion`` (facts), plus the harness table. Only foods of the data types
``foundation_food`` and ``sr_legacy_food`` are kept: these are the non-branded food records whose
``food_category_id`` refers to ``food_category`` (survey foods use WWEIA codes; the sample, sub-sample
and acquisition types are lab records, not foods). Column names are the published ones; ids and years
are integers, amounts DECIMAL(18,8) (checked to be exact), dates DATE. Source quirks are kept
(nutrient units that differ per nutrient, NULL statistics columns, free-text footnotes).

The kept foods have more than 500K nutrient rows, so foods are reduced by a deterministic hash
subsample on ``fdc_id``: a food is kept when ``hash(fdc_id) % 100 < k``, with ``k`` the largest cut
that keeps ``food_nutrient`` within the cap. Every table that carries ``fdc_id`` follows that food
set, so no row refers to a dropped food. The cut is recorded in ``fdc.build.json``.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from duckgym.data.common import (
    MAX_ROWS,
    building,
    check_decimal_scale,
    choose_bucket_cut,
    extract_members,
    write_build_info,
)
from duckgym.data.harness import canary_token, create_harness_table

RELEASE = "FoodData_Central_csv_2024-10-31"
DATA_TYPES = ("foundation_food", "sr_legacy_food")
DEC = "DECIMAL(18,8)"
DEC_SCALE = 8

# Published columns and the types they are cast to (anything not listed stays VARCHAR).
TABLES: dict[str, list[tuple[str, str]]] = {
    "food": [("fdc_id", "INTEGER"), ("data_type", "VARCHAR"), ("description", "VARCHAR"),
             ("food_category_id", "INTEGER"), ("publication_date", "DATE")],
    "food_category": [("id", "INTEGER"), ("code", "VARCHAR"), ("description", "VARCHAR")],
    "nutrient": [("id", "INTEGER"), ("name", "VARCHAR"), ("unit_name", "VARCHAR"), ("nutrient_nbr", "VARCHAR"),
                 ("rank", DEC)],
    "measure_unit": [("id", "INTEGER"), ("name", "VARCHAR")],
    "food_nutrient": [("id", "BIGINT"), ("fdc_id", "INTEGER"), ("nutrient_id", "INTEGER"), ("amount", DEC),
                      ("data_points", "INTEGER"), ("derivation_id", "INTEGER"), ("min", DEC), ("max", DEC),
                      ("median", DEC), ("loq", "VARCHAR"), ("footnote", "VARCHAR"),
                      ("min_year_acquired", "INTEGER"), ("percent_daily_value", DEC)],
    "food_portion": [("id", "INTEGER"), ("fdc_id", "INTEGER"), ("seq_num", "INTEGER"), ("amount", DEC),
                     ("measure_unit_id", "INTEGER"), ("portion_description", "VARCHAR"), ("modifier", "VARCHAR"),
                     ("gram_weight", DEC), ("data_points", "INTEGER"), ("footnote", "VARCHAR"),
                     ("min_year_acquired", "INTEGER")],
}
ORDER = ("food", "food_category", "nutrient", "measure_unit", "food_nutrient", "food_portion")
FACTS = ("food_nutrient", "food_portion")


class HeaderMismatch(RuntimeError):
    pass


def _q(c: str) -> str:
    return f'"{c}"'


def build_fdc(raw: Path, out: Path, zip_name: str = f"{RELEASE}.zip", build_seed: int = 0,
              max_rows: int = MAX_ROWS) -> dict[str, int]:
    """Build ``out`` from the FDC CSV zip in ``raw``. Returns row counts per table."""
    raw = Path(raw)
    xdir = raw / "x_fdc"
    counts: dict[str, int] = {}
    try:
        files = extract_members(raw / zip_name, [f"{t}.csv" for t in ORDER], xdir)
        with building(out) as con:
            types = ", ".join(f"'{d}'" for d in DATA_TYPES)
            for t in ORDER:  # food first: the fact tables are read only for foods of the kept data types
                cols = TABLES[t]
                csv = "read_csv(?, header=true, all_varchar=true, strict_mode=true)"
                got = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {csv}", [str(files[f"{t}.csv"])]).fetchall()]
                if got != [c for c, _ in cols]:
                    raise HeaderMismatch(f"{t}.csv has columns {got}, builder expects {[c for c, _ in cols]}")
                filt = " SEMI JOIN typed k ON s.fdc_id = k.fdc_id" if t in FACTS else ""
                if t == "food":
                    filt = f" WHERE s.data_type IN ({types})"
                con.execute(f"CREATE TEMP TABLE src_{t} AS SELECT s.* FROM {csv} s{filt}", [str(files[f"{t}.csv"])])
                check_decimal_scale(con, f"src_{t}", [_q(c) for c, ty in cols if ty == DEC], DEC_SCALE)
                if t == "food":
                    con.execute("CREATE TEMP TABLE typed AS SELECT fdc_id FROM src_food")
            con.execute("CREATE TEMP TABLE kept AS SELECT fdc_id FROM typed")
            buckets = dict(con.execute(
                "SELECT hash(fdc_id) % 100 AS b, count(*) FROM src_food_nutrient GROUP BY b").fetchall())
            n_kept_rows = sum(buckets.values())
            cut = choose_bucket_cut(buckets, max_rows)
            con.execute(f"DELETE FROM kept WHERE hash(fdc_id) % 100 >= {cut}")
            for t in ORDER:
                cols = TABLES[t]
                ddl = ", ".join(f"{_q(c)} {ty}" for c, ty in cols)
                con.execute(f"CREATE TABLE {t} ({ddl})")
                sel = ", ".join(f"CAST(s.{_q(c)} AS {ty})" if ty != "VARCHAR" else f"s.{_q(c)}" for c, ty in cols)
                filt = " SEMI JOIN kept k ON s.fdc_id = k.fdc_id" if any(c == "fdc_id" for c, _ in cols) else ""
                con.execute(f"INSERT INTO {t} SELECT {sel} FROM src_{t} s{filt}")
                con.execute(f"DROP TABLE src_{t}")
                counts[t] = con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
            create_harness_table(con, canary_token("fdc", build_seed))
    finally:
        shutil.rmtree(xdir, ignore_errors=True)
    write_build_info(out, {"db": "fdc", "release": RELEASE, "rows": counts, "sampling": {
        "food": {"rule": f"data_type IN {DATA_TYPES} AND hash(fdc_id) % 100 < {cut}", "cut": cut,
                 "food_nutrient_rows_before_cut": n_kept_rows},
        "food_nutrient": {"rule": "rows of kept foods"}, "food_portion": {"rule": "rows of kept foods"}}})
    return counts
