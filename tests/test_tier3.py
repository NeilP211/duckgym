"""Tier 3 families F6 to F8: hand-written fixtures of real rows, the trap-active rule and binding traps.

Every fixture holds at most 20 rows copied from the real base files (values typed here, no data download
needed) and an expected answer worked out by hand. On each one the reference SQL, every rewrite and the
Python oracle give the expected answer and the lazy SQL does not. Each trap cites the publisher page that
states the rule:
- FEC candidate-committee links (F6, F8): https://www.fec.gov/campaign-finance-data/candidate-committee-linkage-file-description/
  ("LINKAGE_ID ... Unique link ID"; designation "J = Joint fundraiser"): one row per link, so a candidate with
  several committees, or a joint fundraiser with several candidates, occurs in several rows.
- TLC missing passenger counts (F7): https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf
  ("0 = Flex Fare trip"); in the January 2024 file every NULL passenger_count, ratecodeid and store_and_fwd_flag
  is on a payment_type 0 trip (the dictionary itself does not mention the missing values).
- WDI aggregates (F8): https://api.worldbank.org/v2/country?format=json&per_page=400 marks regional and income
  groups with region "Aggregates"; in the WDI country file they have no region.
"""

from __future__ import annotations

import json
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import duckdb
import pytest

from duckgym.tasks import oracle
from duckgym.tasks.bindings import BindingError, binding_from_dict, load_binding
from duckgym.tasks.families import FAMILIES, get_family
from duckgym.tasks.generate import load_tables, rows_agree, run_rows, trap_active
from duckgym.tasks.spec import OUTPUT_SHAPE_RE, AnswerSpec

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- real rows

CCL_COLS = ("cand_id VARCHAR, cand_election_yr INTEGER, cmte_id VARCHAR, cmte_tp VARCHAR, cmte_dsgn VARCHAR, "
            "linkage_id BIGINT")
CCL_CAND = [  # fec ccl rows of four House candidates
    ("H0CA25097", 2020, "C00700955", "H", "P", 248009),
    ("H0OR04107", 2022, "C00715854", "H", "P", 248083),
    ("H0GA10269", 2020, "C00721324", "H", "P", 248672),
    ("H0CA22102", 2024, "C00708479", "H", "A", 251515),
    ("H0OR04107", 2022, "C00775759", "H", "A", 251530),
    ("H0CA22102", 2024, "C00830505", "H", "P", 251679),
]
PAS2_COLS = ("sub_id BIGINT, cmte_id VARCHAR, cand_id VARCHAR, transaction_tp VARCHAR, state VARCHAR, "
             "transaction_amt DECIMAL(14,2)")
PAS2_CAND = [  # every fec pas2 row whose cand_id is one of the four candidates above
    (4011720241815705223, "C00109306", "H0GA10269", "24K", "GA", Decimal("1500.00")),
    (4011720251132859985, "C00749572", "H0OR04107", "24K", "OR", Decimal("-1000.00")),
    (4012920241817408944, "C00183962", "H0GA10269", "24K", "GA", Decimal("2500.00")),
    (4021220241824481000, "C90017492", "H0CA22102", "24E", "CA", Decimal("718.00")),
    (4081020231765042964, "C00401224", "H0CA22102", "24K", "CA", Decimal("-1719.00")),
    (4090120231801374068, "C00592089", "H0OR04107", "24K", "OR", Decimal("-5000.00")),
    (4111420241068857893, "C00630830", "H0CA25097", "24A", "CA", Decimal("376.00")),
    (4111620241069771007, "C00592303", "H0OR04107", "24E", "OR", Decimal("13.00")),
    (4112120241072120479, "C00630830", "H0CA25097", "24A", "CA", Decimal("1954.00")),
]
CCL_JOINT = [  # two joint fundraising committees (some of their links) and two principal committees
    ("S6FL00442", 2022, "C00771287", "H", "J", 251459),
    ("P40004574", 2024, "C00771287", "H", "J", 251460),
    ("H0FL10097", 2022, "C00771287", "H", "J", 251461),
    ("S2FL00524", 2022, "C00771287", "H", "J", 251462),
    ("H0AL02087", 2020, "C00493783", "H", "J", 246532),
    ("H0AR01083", 2024, "C00493783", "H", "J", 246533),
    ("H0FL02110", 2014, "C00493783", "H", "J", 246534),
    ("H0CA25097", 2020, "C00700955", "H", "P", 248009),
    ("H0OR04107", 2022, "C00715854", "H", "P", 248083),
]
TRIPS_COLS = ("vendorid INTEGER, pulocationid INTEGER, payment_type BIGINT, passenger_count BIGINT, ratecodeid BIGINT, "
              "store_and_fwd_flag VARCHAR")
TRIPS = [  # tlc trips of vendor 2 picked up in zones 56 and 124, in pickup order
    (2, 56, 0, None, None, None), (2, 56, 0, None, None, None), (2, 56, 2, 2, 2, "N"), (2, 56, 1, 1, 1, "N"),
    (2, 56, 1, 1, 2, "N"), (2, 56, 1, 2, 2, "N"), (2, 56, 0, None, None, None), (2, 56, 1, 2, 2, "N"),
    (2, 56, 1, 1, 2, "N"), (2, 56, 2, 1, 1, "N"),
    (2, 124, 0, None, None, None), (2, 124, 1, 1, 1, "N"), (2, 124, 0, None, None, None), (2, 124, 1, 2, 1, "N"),
    (2, 124, 2, 1, 1, "N"), (2, 124, 0, None, None, None), (2, 124, 1, 1, 5, "N"), (2, 124, 0, None, None, None),
]
WDI_DATA = [  # wdi surface area (sq. km), 2020, three aggregates and five economies
    ("WLD", "AG.SRF.TOTL.K2", 2020, 140588715.13), ("DEU", "AG.SRF.TOTL.K2", 2020, 357590.0),
    ("EUU", "AG.SRF.TOTL.K2", 2020, 4311826.901000001), ("FRA", "AG.SRF.TOTL.K2", 2020, 606410.0),
    ("HIC", "AG.SRF.TOTL.K2", 2020, 60822064.87100001), ("ITA", "AG.SRF.TOTL.K2", 2020, 302068.0),
    ("LUX", "AG.SRF.TOTL.K2", 2020, 2590.0), ("NLD", "AG.SRF.TOTL.K2", 2020, 41540.0),
]
COUNTRY = [("DEU", "Europe & Central Asia"), ("EUU", None), ("FRA", "Europe & Central Asia"), ("HIC", None),
           ("ITA", "Europe & Central Asia"), ("LUX", "Europe & Central Asia"), ("NLD", "Europe & Central Asia"),
           ("WLD", None)]


def _db(tables: dict[str, tuple[str, list[tuple]]]) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    for name, (cols, rows) in tables.items():
        con.execute(f"CREATE TABLE {name} ({cols})")
        if rows:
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


def _f6(bridge_filters: list, filters: list, agg: str, measure: str | None) -> dict:
    return {"table": "pas2", "key": "cand_id", "bridge": "ccl", "bridge_key": "cand_id",
            "bridge_filters": bridge_filters, "filters": filters, "agg": agg, "measure": measure,
            "trap": "fec.many_to_many_links"}


F6_TABLES = {"ccl": (CCL_COLS, CCL_CAND), "pas2": (PAS2_COLS, PAS2_CAND)}


def test_f6_count_counts_each_contribution_once():
    # All four candidates have an H link; H0OR04107 and H0CA22102 have two, so the join repeats their
    # 3 + 2 rows: 9 rows versus 2 + 3*2 + 2*2 + 2 = 14.
    _check("F6", "fec", _f6([["cmte_tp", "H"]], [], "count", None), F6_TABLES, 9, 14)


def test_f6_sum_over_a_candidate_with_two_links_in_one_year():
    # Only H0CA22102 has 2024 links (two), so its rows 718.00 and -1719.00 sum to -1001.00; the join doubles it.
    _check("F6", "fec", _f6([["cand_election_yr", 2024]], [], "sum", "transaction_amt"), F6_TABLES,
           Decimal("-1001.00"), Decimal("-2002.00"))


def test_f6_avg_with_a_scope_filter_weights_rows_by_links():
    # 24K rows: GA 1500, 2500 (one link); OR -1000, -5000 and CA -1719 (two links each).
    # Each row once: -3719 / 5 = -743.80. Join: (4000 - 12000 - 3438) / 8 = -1429.75.
    _check("F6", "fec", _f6([["cmte_tp", "H"]], [["transaction_tp", "24K"]], "avg", "transaction_amt"), F6_TABLES,
           Decimal("-743.80"), Decimal("-1429.75"))


def _f7(column: str, value: object, filters: list) -> dict:
    return {"table": "trips", "column": column, "value": value, "filters": filters, "trap": "tlc.null_passenger_count"}


F7_TABLES = {"trips": (TRIPS_COLS, TRIPS)}


def test_f7_passenger_share_leaves_missing_counts_out():
    # Zone 56: 10 trips, 3 Flex Fare trips without a passenger count; 4 of the 7 recorded are 1 passenger.
    # 4/7 = 57.142857... -> 57.14; over all 10 rows 40.00.
    _check("F7", "tlc", _f7("passenger_count", 1, [["pulocationid", 56]]), F7_TABLES, Decimal("57.14"),
           Decimal("40.00"))


def test_f7_rate_code_share():
    # Zone 124: 8 trips, 4 without a rate code; rate codes 1, 1, 1, 5 -> 3/4 = 75.00; over 8 rows 37.50.
    _check("F7", "tlc", _f7("ratecodeid", 1, [["pulocationid", 124]]), F7_TABLES, Decimal("75.00"), Decimal("37.50"))


def test_f7_flag_share_without_scope():
    # All 18 trips: 7 without a flag, the other 11 are N -> 100.00; over 18 rows 11/18 = 61.11.
    _check("F7", "tlc", _f7("store_and_fwd_flag", "N", []), F7_TABLES, Decimal("100.00"), Decimal("61.11"))


def test_f7_rounding_helpers():
    assert oracle.round_half_away(Fraction(400, 7), 2) == Decimal("57.14")
    assert oracle.round_half_away(Fraction(1, 200), 2) == Decimal("0.01")  # 0.005, half away from zero
    assert oracle.round_half_away(Fraction(-1, 200), 2) == Decimal("-0.01")
    assert oracle.is_rounding_tie(1, 20000)  # 100/20000 = 0.005
    assert not oracle.is_rounding_tie(4, 7) and not oracle.is_rounding_tie(1, 8)
    assert oracle.ratio_share([{"c": None}], "c", 1, []) == [(None,)]


def _f8(table: str, key: str, filters: list, members: dict | None, trap: str, plural: str) -> dict:
    return {"table": table, "key": key, "filters": filters, "members": members, "trap": trap, "key_plural": plural}


def test_f8_distinct_joint_fundraisers():
    # Seven J links belong to two committees (C00771287 four, C00493783 three); the P rows are out of scope.
    _check("F8", "fec", _f8("ccl", "cmte_id", [["cmte_dsgn", "J"]], None, "fec.many_to_many_links", "committees"),
           {"ccl": (CCL_COLS, CCL_JOINT)}, 2, 7)


def test_f8_distinct_candidates_with_house_committees():
    # Six H links, four candidates (H0OR04107 and H0CA22102 have two committees each).
    _check("F8", "fec", _f8("ccl", "cand_id", [["cmte_tp", "H"]], None, "fec.many_to_many_links", "candidates"),
           {"ccl": (CCL_COLS, CCL_CAND)}, 4, 6)


def test_f8_economies_exclude_aggregates():
    # Eight surface-area rows for 2020: WLD, EUU and HIC are aggregates (no region), five are economies.
    members = {"table": "country", "key": "country_code", "column": "region"}
    params = _f8("wdi_data", "country_code", [["series_code", "AG.SRF.TOTL.K2"], ["year", 2020]], members,
                 "wdi.aggregate_rows", "economies")
    tables = {"wdi_data": ("country_code VARCHAR, series_code VARCHAR, year INTEGER, value DOUBLE", WDI_DATA),
              "country": ("country_code VARCHAR, region VARCHAR", COUNTRY)}
    _check("F8", "wdi", params, tables, 5, 8)


# ---------------------------------------------------------------- trap-active rule, registry, bindings

def test_trap_active_needs_more_than_ten_tolerance_units():
    count = AnswerSpec(shape="scalar", ncols=1, ordered=False, float_digits=0)
    assert not trap_active([(110,)], [(100,)], count)
    assert trap_active([(111,)], [(100,)], count)
    money = AnswerSpec(shape="scalar", ncols=1, ordered=False, float_digits=2)
    assert not trap_active([(Decimal("1.10"),)], [(Decimal("1.00"),)], money)
    assert trap_active([(1.11,)], [(Decimal("1.00"),)], money)
    assert trap_active(None, [(1,)], count)  # an error differs
    assert trap_active([(1,), (2,)], [(1,)], count)  # so does another shape


def test_family_registry_has_tier_three():
    assert [FAMILIES[f].tier for f in ("F6", "F7", "F8")] == [3, 3, 3]
    for f in ("F6", "F7", "F8"):
        assert FAMILIES[f].lazy_sql is not None


def _binding_dict(traps: list) -> dict:
    return {"db": "x", "split": "train",
            "tables": {"t": {"role": "fact", "entity": "row", "plural": "rows", "key": None, "description": "t"},
                       "u": {"role": "fact", "entity": "link", "plural": "links", "key": None, "description": "u"}},
            "dims": [{"table": "t", "column": "a", "label": "a"}, {"table": "u", "column": "b", "label": "b"}],
            "traps": traps}


def test_binding_trap_validation():
    ok = {"id": "x.t", "kind": "fanout_join", "table": "t", "key": "k", "bridge": "u", "bridge_key": "k",
          "bridge_dims": ["b"], "lazy": "join", "correct": "semi-join"}
    assert binding_from_dict(_binding_dict([ok])).traps_of("fanout_join") == [ok]
    for bad in ({**ok, "kind": "made_up"}, {k: v for k, v in ok.items() if k != "lazy"},
                {**ok, "bridge_dims": ["a"]}, {**ok, "bridge": "missing"},
                {"id": "x.n", "kind": "null_dim", "table": "t", "column": "zz", "lazy": "l", "correct": "c"}):
        with pytest.raises(BindingError):
            binding_from_dict(_binding_dict([bad]))


def test_every_binding_trap_is_a_confirmed_trap_in_results():
    """The traps a binding declares must be confirmed (with data counts and a fetched document) in traps.json."""
    report = json.loads((ROOT / "results" / "traps.json").read_text())
    status = {c["id"]: c["status"] for c in report["candidates"]}
    for db in ("fec", "tlc", "fdc", "wdi", "ghcn"):
        for trap in load_binding(db).traps:
            assert status.get(trap["id"]) == "confirmed", (db, trap["id"])
    for c in report["candidates"]:
        assert c["status"] in ("confirmed", "rejected") and c["counts"] and c["reason"]
        if c["status"] == "confirmed":
            assert c["doc"]["url"].startswith("https://") and c["doc"]["quote"]


def test_verify_lazy_reports_inactive_traps(fixture_db, monkeypatch):
    """On the hand-made FEC fixture two candidates have two 2024 links each: 2 distinct versus 4 rows, a gap of 2,
    which is not more than 10 tolerance units (inactive) but is more than 1 (active with a factor of 1)."""
    from duckgym.tasks import generate
    from duckgym.tasks.generate import build_tasks
    from duckgym.tasks.report import verify_lazy

    params = _f8("ccl", "cand_id", [["cand_election_yr", 2024]], None, "fec.many_to_many_links", "candidates")
    tasks = build_tasks(get_family("F8"), load_binding("fec"), params)
    assert tasks and tasks[0].lazy_sql
    checked, failures = verify_lazy(tasks, base_for=lambda db: fixture_db)
    assert checked == len(tasks) and {f["kind"] for f in failures} == {"trap_inactive"}
    monkeypatch.setattr(generate, "TRAP_FACTOR", 1)
    assert verify_lazy(tasks, base_for=lambda db: fixture_db) == (len(tasks), [])
    no_lazy = [type(t)(**{**t.__dict__, "lazy_sql": []}) for t in tasks]
    assert {f["kind"] for f in verify_lazy(no_lazy, base_for=lambda db: fixture_db)[1]} == {"no_lazy"}
