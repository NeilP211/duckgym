"""Families F9 (unit_norm, tier 3) and F10 (code_lookup, tier 4) on hand-written fixtures of real rows.

Every fixture holds at most 20 rows copied from the real base files (values typed here) and an expected answer
worked out by hand in a comment. On each one the reference SQL, every rewrite and the Python oracle give the
expected answer and the lazy SQL does not. Sources of the unit rules:
- GHCN-Daily readme, https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt ("PRCP = Precipitation (tenths of
  mm)", "TMAX = Maximum temperature (tenths of degrees C)"), recorded in results/traps.json as ghcn.tenths.
- FoodData Central: food_nutrient.amount is in nutrient.unit_name of its nutrient (fdc.units_per_nutrient in
  results/traps.json).
F10 rests on the lookup tables themselves: a name with several codes (FEC candidate FLORA, DEBORAH has a House and a
Senate candidate id; TLC zones 56 and 57 are both Corona) or a name inside a longer one (Astoria in Astoria Park,
Niger in Nigeria).
"""

from __future__ import annotations

from decimal import Decimal

import duckdb
import pytest

from duckgym.tasks.bindings import BindingError, binding_from_dict, load_binding
from duckgym.tasks.families import FAMILIES, get_family
from duckgym.tasks.families.f9_unit_norm import dec_text
from duckgym.tasks.families.f10_code_lookup import lookup_pairs
from duckgym.tasks.generate import load_tables, rows_agree, run_rows
from duckgym.tasks.spec import OUTPUT_SHAPE_RE

# ---------------------------------------------------------------- real rows

OBS_COLS = "id VARCHAR, date VARCHAR, element VARCHAR, data_value BIGINT, q_flag VARCHAR"
OBS = [  # ghcn obs of station USC00312940, 2023-01-01 to 2023-01-06, TMAX and TMIN
    ("USC00312940", "20230101", "TMAX", 222, None), ("USC00312940", "20230101", "TMIN", 111, None),
    ("USC00312940", "20230102", "TMAX", 194, None), ("USC00312940", "20230102", "TMIN", 28, None),
    ("USC00312940", "20230103", "TMAX", 200, None), ("USC00312940", "20230103", "TMIN", 28, None),
    ("USC00312940", "20230104", "TMAX", 228, None), ("USC00312940", "20230104", "TMIN", 50, None),
    ("USC00312940", "20230105", "TMAX", 244, None), ("USC00312940", "20230105", "TMIN", 133, None),
    ("USC00312940", "20230106", "TMAX", 200, None), ("USC00312940", "20230106", "TMIN", 33, None),
]
FN_COLS = "id BIGINT, fdc_id INTEGER, nutrient_id INTEGER, amount DECIMAL(18,8), derivation_id INTEGER"
FOOD_NUTRIENT = [  # fdc protein (1003) of three foods and the calcium (1087) row of one of them
    (1283674, 167512, 1003, Decimal("5.88"), 46), (1283712, 167514, 1003, Decimal("6.10"), 1),
    (1283725, 167515, 1003, Decimal("8.00"), 47), (1283726, 167515, 1087, Decimal("180.00"), 47),
]
NUTRIENT_COLS = "id INTEGER, name VARCHAR, unit_name VARCHAR"
NUTRIENT = [(1003, "Protein", "G"), (1087, "Calcium, Ca", "MG")]

ZONES_COLS = "locationid INTEGER, borough VARCHAR, zone VARCHAR, service_zone VARCHAR"
ZONES = [(7, "Queens", "Astoria", "Boro Zone"), (8, "Queens", "Astoria Park", "Boro Zone"),
         (56, "Queens", "Corona", "Boro Zone"), (57, "Queens", "Corona", "Boro Zone")]
TRIPS_COLS = "dolocationid INTEGER, fare_amount DOUBLE"
TRIPS_ASTORIA = [(7, 19.1), (7, 26.1), (7, 38.0), (7, 19.1), (7, 29.6), (8, 53.4), (8, 11.4), (8, 18.4)]
TRIPS_CORONA = [(56, 10.01), (56, 12.01), (56, 20.5), (57, 36.6), (57, 24.7), (57, 36.6)]
CN_COLS = "cand_id VARCHAR, cand_name VARCHAR"
CN = [("H4CO04199", "FLORA, DEBORAH"), ("S2CO00258", "FLORA, DEBORAH")]
PAS2_COLS = "sub_id BIGINT, cand_id VARCHAR, transaction_amt DECIMAL(14,2)"
PAS2 = [  # every fec pas2 row of the two candidate ids
    (4013020251139301768, "H4CO04199", Decimal("-5000.00")), (4020820241823860046, "H4CO04199", Decimal("5000.00")),
    (4022320241826557211, "S2CO00258", Decimal("2000.00")), (4042320241905262321, "H4CO04199", Decimal("-3300.00")),
    (4073120241990836282, "H4CO04199", Decimal("-250.00")),
]
COUNTRY_COLS = "country_code VARCHAR, table_name VARCHAR"
COUNTRY = [("NER", "Niger"), ("NGA", "Nigeria")]
WDI_COLS = "country_code VARCHAR, series_code VARCHAR, year INTEGER, value DOUBLE"
WDI = [  # access to electricity (% of population), 2020 to 2022
    ("NER", "EG.ELC.ACCS.ZS", 2020, 18.7), ("NER", "EG.ELC.ACCS.ZS", 2021, 18.6), ("NER", "EG.ELC.ACCS.ZS", 2022, 19.5),
    ("NGA", "EG.ELC.ACCS.ZS", 2020, 55.4), ("NGA", "EG.ELC.ACCS.ZS", 2021, 59.5), ("NGA", "EG.ELC.ACCS.ZS", 2022, 60.5),
]


def _db(tables: dict[str, tuple[str, list[tuple]]]) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    for name, (cols, rows) in tables.items():
        con.execute(f"CREATE TABLE {name} ({cols})")
        con.executemany(f"INSERT INTO {name} VALUES ({', '.join(['?'] * len(rows[0]))})", rows)
    return con


def _check(family: str, db: str, params: dict, tables: dict, expected: object, lazy_result: object) -> None:
    fam, b = get_family(family), load_binding(db)
    assert sum(len(rows) for _, rows in tables.values()) <= 20
    con = _db(tables)
    spec = fam.answer_spec(b, params)
    gold = run_rows(con, fam.reference_sql(b, params))
    assert rows_agree(gold, [(expected,)], spec), (gold, expected)
    assert rows_agree(fam.oracle(b, params, load_tables(con, fam.needs(b, params))), [(expected,)], spec)
    for rw in fam.equivalent_sql(b, params):
        assert rows_agree(run_rows(con, rw), [(expected,)], spec), rw
    lazy = [run_rows(con, sql) for sql in fam.lazy_sql(b, params)]
    assert lazy and all(not rows_agree(r, gold, spec) for r in lazy)
    assert rows_agree(lazy[0], [(lazy_result,)], spec), lazy[0]
    for p in (0, 1, 2):
        assert OUTPUT_SHAPE_RE.search(fam.question(b, params, p))
    assert fam.targets(b, params).table == params["table"]


# ---------------------------------------------------------------- F9

def _f9_ghcn(element: str, agg: str, label: str) -> dict:
    return {"table": "obs", "measure": "data_value", "agg": agg,
            "filters": [["id", "USC00312940"], ["element", element]], "trap": "ghcn.tenths", "kind": "scaled_units",
            "factor": "0.1", "unit": "degrees Celsius", "stored": "tenths of a degree Celsius", "label": label}


def _f9_fdc(code: int, agg: str, src: str, dst: str, factor: str, word: str) -> dict:
    return {"table": "food_nutrient", "measure": "amount", "agg": agg, "filters": [["nutrient_id", code]],
            "trap": "fdc.units_per_nutrient", "kind": "unit_per_row", "from_unit": src, "to_unit": dst,
            "factor": factor, "unit": word, "unit_table": "nutrient", "unit_key": "id", "unit_column": "unit_name",
            "code_column": "nutrient_id"}


def test_f9_average_maximum_temperature_in_degrees():
    # TMAX 222 + 194 + 200 + 228 + 244 + 200 = 1288 tenths over 6 days: 214.67 tenths = 21.47 degrees C.
    _check("F9", "ghcn", _f9_ghcn("TMAX", "avg", "daily maximum temperature"), {"obs": (OBS_COLS, OBS)},
           Decimal("21.466667"), Decimal("214.666667"))


def test_f9_lowest_minimum_temperature_in_degrees():
    # TMIN 111, 28, 28, 50, 133, 33: the lowest is 28 tenths = 2.8 degrees C.
    _check("F9", "ghcn", _f9_ghcn("TMIN", "min", "daily minimum temperature"), {"obs": (OBS_COLS, OBS)},
           Decimal("2.8"), 28)


def test_f9_protein_in_milligrams_reads_the_gram_unit():
    # Protein is in G: (5.88 + 6.10 + 8.00) / 3 = 6.66 g = 6660 mg; the calcium row (MG) is another nutrient.
    tables = {"food_nutrient": (FN_COLS, FOOD_NUTRIENT), "nutrient": (NUTRIENT_COLS, NUTRIENT)}
    _check("F9", "fdc", _f9_fdc(1003, "avg", "G", "MG", "1000", "milligrams"), tables, Decimal("6660"),
           Decimal("6.66"))


def test_f9_calcium_in_grams_reads_the_milligram_unit():
    # Calcium is in MG: the one row, 180 mg, is 0.180 g.
    tables = {"food_nutrient": (FN_COLS, FOOD_NUTRIENT), "nutrient": (NUTRIENT_COLS, NUTRIENT)}
    _check("F9", "fdc", _f9_fdc(1087, "max", "MG", "G", "0.001", "grams"), tables, Decimal("0.180"), 180)


def test_f9_decimal_text_and_question_states_the_stored_unit():
    assert dec_text(Decimal("1") / Decimal("0.000001")) == "1000000"
    assert dec_text(Decimal("0.001") / Decimal("1")) == "0.001"
    b = load_binding("ghcn")
    q = get_family("F9").question(b, _f9_ghcn("TMAX", "avg", "daily maximum temperature"), 0)
    assert "tenths of a degree Celsius" in q and "in degrees Celsius" in q


# ---------------------------------------------------------------- F10

def _f10(table: str, col: str, lk: tuple[str, str, str], name: str, codes: list, filters: list, agg: str,
         measure: str | None, lazy: str) -> dict:
    return {"table": table, "code_column": col, "lookup": {"table": lk[0], "code": lk[1], "name": lk[2]},
            "name": name, "codes": codes, "filters": filters, "agg": agg, "measure": measure, "lazy": lazy}


def test_f10_astoria_matches_the_whole_name():
    # Astoria (zone 7): 19.1 + 26.1 + 38.0 + 19.1 + 29.6 = 131.9 over 5 trips = 26.38. ILIKE '%Astoria%' also takes
    # Astoria Park (zone 8): (131.9 + 53.4 + 11.4 + 18.4) / 8 = 215.1 / 8 = 26.8875.
    params = _f10("trips", "dolocationid", ("zones", "locationid", "zone"), "Astoria", [7], [], "avg",
                  "fare_amount", "substring")
    _check("F10", "tlc", params, {"trips": (TRIPS_COLS, TRIPS_ASTORIA), "zones": (ZONES_COLS, ZONES)},
           26.38, 26.8875)


def test_f10_corona_uses_both_zone_ids():
    # Corona is zones 56 and 57: 10.01 + 12.01 + 20.5 + 36.6 + 24.7 + 36.6 = 140.42 over 6 = 23.4033; zone 56 alone
    # gives 42.52 / 3 = 14.1733.
    params = _f10("trips", "dolocationid", ("zones", "locationid", "zone"), "Corona", [56, 57], [], "avg",
                  "fare_amount", "first_code")
    _check("F10", "tlc", params, {"trips": (TRIPS_COLS, TRIPS_CORONA), "zones": (ZONES_COLS, ZONES)},
           23.403333, 14.173333)


def test_f10_candidate_with_two_ids():
    # FLORA, DEBORAH has H4CO04199 (House) and S2CO00258 (Senate): -5000 + 5000 + 2000 - 3300 - 250 = -1550.00;
    # the first id alone gives -3550.00.
    params = _f10("pas2", "cand_id", ("cn", "cand_id", "cand_name"), "FLORA, DEBORAH", ["H4CO04199", "S2CO00258"],
                  [], "sum", "transaction_amt", "first_code")
    _check("F10", "fec", params, {"pas2": (PAS2_COLS, PAS2), "cn": (CN_COLS, CN)}, Decimal("-1550.00"),
           Decimal("-3550.00"))


def test_f10_niger_is_not_nigeria():
    # Niger: (18.7 + 18.6 + 19.5) / 3 = 18.9333; with Nigeria: (56.8 + 55.4 + 59.5 + 60.5) / 6 = 232.2 / 6 = 38.7.
    params = _f10("wdi_data", "country_code", ("country", "country_code", "table_name"), "Niger", ["NER"],
                  [["series_code", "EG.ELC.ACCS.ZS"]], "avg", "value", "substring")
    _check("F10", "wdi", params, {"wdi_data": (WDI_COLS, WDI), "country": (COUNTRY_COLS, COUNTRY)},
           18.933333, 38.7)


def test_f10_count_and_code_literal_rewrite():
    fam, b = get_family("F10"), load_binding("tlc")
    params = _f10("trips", "dolocationid", ("zones", "locationid", "zone"), "Corona", [56, 57], [], "count", None,
                  "first_code")
    literal = fam.code_literal_sql(b, params)
    assert literal == "SELECT count(*) FROM trips WHERE dolocationid IN (56, 57)"
    assert literal in fam.equivalent_sql(b, params)
    _check("F10", "tlc", params, {"trips": (TRIPS_COLS, TRIPS_CORONA), "zones": (ZONES_COLS, ZONES)}, 6, 3)
    single = dict(params, name="Astoria", codes=[7], lazy="substring")
    assert fam.code_literal_sql(b, single) == "SELECT count(*) FROM trips WHERE dolocationid = 7"


def test_f10_questions_name_the_entity_and_never_its_code():
    fam = get_family("F10")
    cases = [("fec", _f10("pas2", "cand_id", ("cn", "cand_id", "cand_name"), "FLORA, DEBORAH",
                          ["H4CO04199", "S2CO00258"], [], "sum", "transaction_amt", "first_code")),
             ("wdi", _f10("wdi_data", "country_code", ("country", "country_code", "table_name"), "Niger", ["NER"],
                          [["series_code", "EG.ELC.ACCS.ZS"]], "avg", "value", "substring"))]
    for db, params in cases:
        b = load_binding(db)
        for p in (0, 1, 2):
            q = fam.question(b, params, p)
            assert f"'{params['name']}'" in q and "match exactly" in q
            assert not any(str(c) in q for c in params["codes"])


def test_f10_lookup_pairs_come_from_joins_and_lookups():
    pairs = {(t, c, lk.table) for t, c, lk in lookup_pairs(load_binding("tlc"))}
    assert pairs == {("trips", "pulocationid", "zones"), ("trips", "dolocationid", "zones")}
    fec = {(t, c, lk.table) for t, c, lk in lookup_pairs(load_binding("fec"))}
    assert ("pas2", "cand_id", "cn") in fec and ("ccl", "cmte_id", "cm") in fec


# ---------------------------------------------------------------- registry, bindings, report

def test_registry_tiers_of_f9_and_f10():
    assert FAMILIES["F9"].tier == 3 and FAMILIES["F10"].tier == 4
    for db in ("fec", "tlc", "fdc", "wdi", "ghcn"):
        assert get_family("F10").unavailable(load_binding(db)) is None
    assert get_family("F9").unavailable(load_binding("ghcn")) is None
    assert get_family("F9").unavailable(load_binding("tlc")) is not None


def test_unit_trap_fields_are_required():
    base = {"db": "x", "split": "train",
            "tables": {"t": {"role": "fact", "entity": "row", "plural": "rows", "key": None, "description": "t"}},
            "dims": [{"table": "t", "column": "a", "label": "a"}]}
    with pytest.raises(BindingError, match="scales"):
        binding_from_dict({**base, "traps": [{"id": "x.s", "kind": "scaled_units", "table": "t", "column": "v",
                                              "scale_column": "a", "lazy": "l", "correct": "c"}]})
    with pytest.raises(BindingError, match="undeclared table"):
        binding_from_dict({**base, "traps": [{"id": "x.u", "kind": "unit_per_row", "table": "t", "column": "v",
                                              "code_column": "a", "unit_table": "nope", "unit_key": "id",
                                              "unit_column": "u", "units": {}, "lazy": "l", "correct": "c"}]})


def test_check_code_literal_grades_only_code_lookup_tasks(monkeypatch, tmp_path):
    from duckgym.graders import instances, strict
    from duckgym.graders.base import GradeResult
    from duckgym.tasks import report
    from duckgym.tasks.generate import build_tasks

    fam, b = get_family("F10"), load_binding("tlc")
    params = _f10("trips", "dolocationid", ("zones", "locationid", "zone"), "Corona", [56, 57], [], "count", None,
                  "first_code")
    f10 = build_tasks(fam, b, params)[0]
    f9 = build_tasks(get_family("F9"), load_binding("ghcn"),
                     _f9_ghcn("TMAX", "avg", "daily maximum temperature"))[0]
    graded = []

    def fake_score(task, sql, base, namespace):
        graded.append((task.task_id, sql, namespace))
        return GradeResult(1.0, True, {})

    monkeypatch.setattr(strict, "score", fake_score)
    monkeypatch.setattr(instances, "admissible", lambda t: True)
    out = report.check_code_literal([f10, f9], base_for=lambda db: tmp_path / f"{db}.duckdb")
    assert out == {"tasks": 1, "passed": 1, "inadmissible": 0, "failures": []}
    assert graded == [(f10.task_id, "SELECT count(*) FROM trips WHERE dolocationid IN (56, 57)", "eval")]
    monkeypatch.setattr(strict, "score", lambda *a: GradeResult(0.0, False, {}, ["hidden_mismatch"]))
    out = report.check_code_literal([f10], base_for=lambda db: tmp_path / f"{db}.duckdb")
    assert out["passed"] == 0 and out["failures"] == [{"task_id": f10.task_id, "flags": ["hidden_mismatch"]}]
