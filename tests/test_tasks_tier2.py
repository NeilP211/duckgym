"""Tier 2 families (F3 group_argmax, F4 topk_list, F5 time_window), their oracles, the rank-boundary filter,
the evaluation-only split of F5, binding extensions, and the held-out database bindings.

Unit tests use the synthetic shop fixture from test_tasks.py (no reported number comes from it).
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from decimal import Decimal

import duckdb
import pytest

from duckgym import paths
from duckgym.tasks import oracle
from duckgym.tasks.bindings import BindingError, binding_from_dict, load_binding
from duckgym.tasks.families import get_family, is_count_answer
from duckgym.tasks.families.common import near_equal, rank_issue, ranked_sql
from duckgym.tasks.generate import (
    float_too_large,
    generate_pair,
    run_rows,
    sealed_connect,
)
from duckgym.tasks.report import verify
from duckgym.tasks.spec import OUTPUT_SHAPE_RE, AnswerSpec, split_for
from tests.test_tasks import SHOP_BINDING, shop  # noqa: F401  (fixture)

TIER2 = ("F3", "F4", "F5")


@pytest.fixture(scope="module")
def tier2(shop):  # noqa: F811
    out = {}
    for name in TIER2:
        out[name] = generate_pair(get_family(name), shop["binding"], shop["base"], shop["instances"], cap=40)
    return out


def _files(shop):  # noqa: F811
    return [shop["base"], *shop["instances"]]


# ------------------------------------------------------------------------------------------ oracles


ROWS = [
    {"g": "a", "f": 1, "m": Decimal("5.00")},
    {"g": "a", "f": 1, "m": Decimal("1.00")},
    {"g": "b", "f": 1, "m": Decimal("7.00")},
    {"g": "b", "f": 2, "m": Decimal("9.00")},
    {"g": "c", "f": 1, "m": None},
    {"g": "c", "f": 1, "m": Decimal("2.00")},
    {"g": None, "f": 1, "m": Decimal("100.00")},
    {"g": "d", "f": 1, "m": None},
]


def test_group_oracles_hand_values():
    # counts with filter f = 1: a 2, b 1, c 2, d 1 (NULL group skipped)
    assert oracle.group_metric(ROWS, "g", [["f", 1]], "count", None) == {"a": 2, "b": 1, "c": 2, "d": 1}
    # ties broken by group ascending
    assert oracle.topk(ROWS, "g", [["f", 1]], "count", None, 3) == [("a", 2), ("c", 2), ("b", 1)]
    # sums skip NULL measures; a group whose measure values are all NULL disappears (d)
    assert oracle.group_metric(ROWS, "g", [], "sum", "m") == {"a": Decimal("6.00"), "b": Decimal("16.00"),
                                                             "c": Decimal("2.00")}
    assert oracle.group_argmax(ROWS, "g", [], "sum", "m") == [("b", Decimal("16.00"))]
    assert oracle.group_argmax(ROWS, "g", [["f", 1]], "avg", "m") == [("b", Decimal("7.00"))]


def test_time_window_oracle_hand_values():
    rows = [
        {"d": "03152024", "f": "x", "m": 1},
        {"d": "03012023", "f": "x", "m": 2},
        {"d": "04152024", "f": "x", "m": 4},
        {"d": None, "f": "x", "m": 8},
        {"d": "03202024", "f": "y", "m": 16},
    ]
    assert oracle.time_window(rows, "d", "%m%d%Y", ["month", 3, 3], [], "count", None) == [(3,)]
    assert oracle.time_window(rows, "d", "%m%d%Y", ["month", 3, 3], [["f", "x"]], "sum", "m") == [(3,)]
    assert oracle.time_window(rows, "d", "%m%d%Y", ["dom_range", 15, 21], [], "max", "m") == [(16,)]
    assert oracle.time_window(rows, "d", "%m%d%Y", ["dom_range", 2, 9], [], "sum", "m") == [(None,)]
    years = [{"y": 2001, "v": 1.0}, {"y": 2005, "v": 3.0}, {"y": 2006, "v": 5.0}, {"y": None, "v": 7.0}]
    assert oracle.time_window(years, "y", "int", ["year_range", 2000, 2005], [], "avg", "v") == [(2.0,)]
    ts = [{"t": datetime(2024, 1, 9, 23, 59)}, {"t": datetime(2024, 1, 15)}]
    assert oracle.time_window(ts, "t", "native", ["dom_range", 8, 14], [], "count", None) == [(1,)]


def test_oracle_window_matches_duckdb_date_functions():
    """The SQL window predicates and the Python window test agree on every day of a leap year."""
    con = duckdb.connect()
    days = [r[0] for r in con.execute(
        "SELECT strftime(d, '%m%d%Y') FROM range(DATE '2024-01-01', DATE '2025-01-01', INTERVAL 1 DAY) t(d)"
    ).fetchall()]
    fam = get_family("F5")
    from duckgym.tasks.families.f5_time_window import WINDOWS, window_sql

    for kind in ("month", "dom_range"):
        for lo, hi in WINDOWS[kind]:
            for alt in (False, True):
                pred = window_sql(kind, "strptime(s, '%m%d%Y')", lo, hi, alt)
                sql_n = con.execute(f"SELECT count(*) FROM (SELECT unnest(?) AS s) WHERE {pred}", [days]).fetchone()[0]
                py_n = sum(oracle.in_window(oracle.parse_date(s, "%m%d%Y"), kind, lo, hi) for s in days)
                assert sql_n == py_n, (kind, lo, hi, alt)
    assert fam.eval_only


# ------------------------------------------------------------------------------------------ splits and bindings


def test_eval_only_split():
    for i in range(200):
        key = f"{i:08x}" + "0" * 32
        assert split_for("train", key, eval_only=True) == "val"
        assert split_for("test", key, eval_only=True) == "test"
    assert {split_for("train", f"{i:08x}" + "0" * 32) for i in range(100)} == {"rl_train", "sft", "val"}


def test_binding_extensions_validate():
    def with_(**changes):
        d = {**SHOP_BINDING, **changes}
        return binding_from_dict(d)

    m = dict(SHOP_BINDING["measures"][1], requires_filter=["nope"])
    with pytest.raises(BindingError, match="requires a filter"):
        with_(measures=[SHOP_BINDING["measures"][0], m])
    bad_kind = [dict(SHOP_BINDING["dates"][0], windows=["week"])]
    with pytest.raises(BindingError, match="window kind"):
        with_(dates=bad_kind)
    bad_year = [dict(SHOP_BINDING["dates"][0], windows=["year_range"])]
    with pytest.raises(BindingError, match="year_range"):
        with_(dates=bad_year)
    b = with_(measures=[SHOP_BINDING["measures"][0], dict(SHOP_BINDING["measures"][1], requires_filter=["channel"])])
    assert b.measure("sales", "weight").requires_filter == ("channel",)
    assert "sold_on" in b.columns_used("sales")


def test_held_out_bindings_load_with_roles_and_requirements():
    wdi, ghcn = load_binding("wdi"), load_binding("ghcn")
    assert wdi.split == ghcn.split == "test"
    assert wdi.fact_tables() == ["wdi_data"] and ghcn.fact_tables() == ["obs"]
    # values of different series or elements are in different units: aggregates need that filter
    assert wdi.measure("wdi_data", "value").requires_filter == ("series_code",)
    assert ghcn.measure("obs", "data_value").requires_filter == ("element",)
    assert load_binding("fdc").measure("food_nutrient", "amount").requires_filter == ("nutrient_id",)
    assert wdi.date("wdi_data", "year").windows == ("year_range",)
    assert ghcn.date("obs", "date").py_parse == "%Y%m%d"


def test_requires_filter_is_respected(shop):  # noqa: F811
    d = {**SHOP_BINDING, "measures": [SHOP_BINDING["measures"][0],
                                      dict(SHOP_BINDING["measures"][1], requires_filter=["channel"])]}
    b = binding_from_dict(d)
    seen_weight = 0
    for name in ("F2", "F3", "F4", "F5"):
        tasks, _ = generate_pair(get_family(name), b, shop["base"], shop["instances"], cap=60)
        for t in tasks:
            if t.params.get("measure") == "weight":
                seen_weight += 1
                assert "channel" in {c for c, _ in t.params["filters"]}
                assert t.params.get("group") != "channel"
    assert seen_weight > 0


def test_fdc_has_no_time_window_and_says_why(shop):  # noqa: F811
    fam = get_family("F5")
    assert fam.unavailable(load_binding("fdc")) is not None
    assert fam.unavailable(load_binding("fec")) is None
    b = binding_from_dict({**SHOP_BINDING, "dates": []})
    tasks, rep = generate_pair(fam, b, shop["base"], shop["instances"], cap=10)
    assert tasks == [] and rep.unavailable and rep.to_dict()["unavailable"]


# ------------------------------------------------------------------------------------------ rank boundary


def test_rank_issue_detects_ties_and_too_few_groups():
    con = duckdb.connect()
    con.execute("CREATE TABLE t AS SELECT * FROM (VALUES ('a', 1.0), ('a', 1.0), ('b', 1.0), ('b', 1.0), "
                "('c', 1.0), ('d', 5.004), ('e', 5.0)) v(g, m)")
    p = {"table": "t", "group": "g", "agg": "count", "measure": None, "filters": []}
    assert rank_issue(con, p, 1, 3, 0, False) == "rank_tie"  # a and b both 2
    assert rank_issue(con, p, 2, 3, 0, False) is None  # boundary between rank 2 (2) and rank 3 (1)
    assert rank_issue(con, p, 3, 3, 0, False) == "rank_tie"  # c, d, e all 1
    assert rank_issue(con, p, 5, 6, 0, False) == "too_few_groups"
    s = {**p, "agg": "sum", "measure": "m"}
    assert rank_issue(con, s, 1, 3, 2, False) == "rank_tie"  # 5.004 vs 5.0 is within 0.01
    assert rank_issue(con, s, 1, 3, 3, False) is None
    assert rank_issue(con, s, 3, 3, 3, True) == "rank_tie"  # a and b tie inside the top 3
    assert near_equal(2, 2, 0) and not near_equal(2, 3, 0) and near_equal(1.0, Decimal("1.004"), 2)


def test_float_too_large():
    spec = AnswerSpec("scalar", 1, False, 2)
    assert float_too_large([(1e10,)], spec) and not float_too_large([(9.9e9,)], spec)
    assert not float_too_large([(10**15,)], spec) and not float_too_large([(Decimal("1e15"),)], spec)


# ------------------------------------------------------------------------------------------ generation on the fixture


def test_tier2_families_generate_on_fixture(tier2):
    for name, (tasks, rep) in tier2.items():
        assert rep.param_sets >= 15, (name, rep.to_dict())
        assert {t.tier for t in tasks} == {2}
        assert all(t.equivalent_sql and t.equivalent_sql[0] != t.reference_sql for t in tasks)
        for t in tasks:
            assert OUTPUT_SHAPE_RE.search(t.question), t.question
    f3, f4 = tier2["F3"][0], tier2["F4"][0]
    assert all(t.answer.shape == "row" and t.answer.ncols == 2 for t in f3)
    assert all(t.answer.shape == "table" and t.answer.ordered and t.answer.ncols == 2 for t in f4)
    assert {t.params["k"] for t in f4} == {3, 5}
    assert any(t.params["agg"] == "count" for t in f3 + f4) and any(t.params["agg"] != "count" for t in f3 + f4)
    assert {t.params["window"][0] for t in tier2["F5"][0]} == {"month", "dom_range"}


def test_f5_tasks_are_evaluation_only(tier2):
    tasks, _ = tier2["F5"]
    assert tasks and {t.split for t in tasks} == {"val"}
    assert {t.paraphrase for t in tasks} == {0, 1, 2}


def test_no_rank_tie_on_base_or_instances(shop, tier2):  # noqa: F811
    for name in ("F3", "F4"):
        tasks, rep = tier2[name]
        assert sum(v for k, v in rep.rejects.items() if k.startswith("rank_tie")) > 0, rep.to_dict()
        for path in _files(shop):
            con = sealed_connect(path)
            try:
                for t in {t.param_key: t for t in tasks}.values():
                    k = t.params.get("k", 1)
                    rows = run_rows(con, ranked_sql(t.params, k + 1))
                    assert len(rows) >= k + 1
                    assert not near_equal(rows[k - 1][1], rows[k][1], t.answer.float_digits), t.params
            finally:
                con.close()


def test_f4_gold_is_ordered_with_stated_tie_break(shop, tier2):  # noqa: F811
    con = sealed_connect(shop["base"])
    try:
        for t in tier2["F4"][0]:
            gold = run_rows(con, t.reference_sql)
            assert len(gold) == t.params["k"]
            assert gold == sorted(gold, key=lambda r: (-r[1], r[0]))
            assert "ascending" in t.question and "highest to lowest" in t.question
    finally:
        con.close()


def test_verify_tier2_on_fixture_including_rank_checks(shop, tier2):  # noqa: F811
    tasks = [t for name in TIER2 for t in tier2[name][0]]
    rep = verify(tasks, files_for=lambda db: [(p.parent.name, p) for p in _files(shop)],
                 binding_for=lambda db: shop["binding"])
    assert rep.ok, rep.disagreements[:5]
    ranked = sum(1 for t in tasks if t.family in ("F3", "F4"))
    assert rep.checks == len(tasks) * 3 * 2 + ranked * 3


def test_verify_flags_a_rank_tie(shop, tier2):  # noqa: F811
    """A ranking task checked on a file where the boundary is tied is reported as a rank_tie disagreement."""
    t = tier2["F3"][0][0]
    tied = shop["base"].parent.parent / "tied" / "shop.duckdb"
    tied.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(tied))
    con.execute(f"ATTACH '{shop['base']}' AS src (READ_ONLY)")
    con.execute("CREATE TABLE sales AS SELECT * FROM src.sales")
    con.execute("DETACH src")
    (lead, _), (second, _) = con.execute(ranked_sql(t.params, 2)).fetchall()
    g = t.params["group"]
    # give the second group exactly the leader's rows, so the two metrics are equal
    con.execute(f"DELETE FROM sales WHERE {g} = ?", [second])
    con.execute(f"INSERT INTO sales SELECT * REPLACE (? AS {g}) FROM sales WHERE {g} = ?", [second, lead])
    con.close()
    rep = verify([t], files_for=lambda db: [("tied", tied)], binding_for=lambda db: shop["binding"])
    assert rep.by_kind["rank_tie"] == 1


def test_count_answer_flag():
    assert is_count_answer(get_family("F1"), {}) and not is_count_answer(get_family("F3"), {})
    f5 = get_family("F5")
    assert is_count_answer(f5, {"agg": "count"}) and not is_count_answer(f5, {"agg": "sum"})


# ------------------------------------------------------------------------------------------ real data


@pytest.mark.data
def test_real_tier2_task_set_properties():
    from duckgym.tasks.report import current_version, load_taskset

    try:
        tasks = list(load_taskset(current_version()))
    except FileNotFoundError:
        pytest.skip("no generated task set")
    fams = Counter(t.family for t in tasks)
    if not all(fams[f] for f in TIER2):
        pytest.skip("current task set has no tier 2 families")
    assert {t.split for t in tasks if t.family == "F5"} <= {"val", "test"}
    assert {t.db for t in tasks} == {"fec", "tlc", "fdc", "wdi", "ghcn"}
    assert {t.split for t in tasks if t.db in ("wdi", "ghcn")} == {"test"}
    cons = {db: sealed_connect(paths.db_file(db)) for db in {t.db for t in tasks}}
    try:
        for t in {t.param_key: t for t in tasks if t.family in ("F3", "F4")}.values():
            k = t.params.get("k", 1)
            rows = run_rows(cons[t.db], ranked_sql(t.params, k + 1))
            assert not near_equal(rows[k - 1][1], rows[k][1], t.answer.float_digits), t.params
    finally:
        for c in cons.values():
            c.close()
