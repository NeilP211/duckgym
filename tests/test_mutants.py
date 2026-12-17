from dataclasses import replace
from decimal import Decimal

import duckdb
import pytest

from duckgym.graders.mutants import literal_sql, mutants
from duckgym.tasks.bindings import load_binding
from duckgym.tasks.families import get_family
from duckgym.tasks.generate import build_tasks


def test_literal_preserves_order_and_precision(fixture_db):
    rows = [("O'Brien", 2**60 + 1, 1.2345678901234567, Decimal("9.99876543")),
            ("", -5, 0.5, Decimal("0.00000001"))]
    with duckdb.connect(str(fixture_db), read_only=True) as con:
        assert con.execute(literal_sql(rows)).fetchall() == rows


@pytest.mark.parametrize("family", ["F1", "F2", "F3", "F4", "F5"])
def test_fixed_mutants_execute_and_have_expected_scope(fixture_db, family):
    b = load_binding("fec")
    params = {"table": "pas2", "filters": [["amndt_ind", "N"]]}
    if family != "F1":
        params.update(agg="sum", measure="transaction_amt")
    if family in ("F3", "F4"):
        params.update(group="rpt_tp", k=3)
    if family == "F5":
        params.update(date="transaction_dt", window=["month", 1, 1])
    task = build_tasks(get_family(family), b, params)[0]
    task = replace(task, lazy_sql=["SELECT 12"])
    with duckdb.connect(str(fixture_db), read_only=True) as con:
        gold = con.execute(task.reference_sql).fetchall()
        variants = dict(mutants(task, gold))
        assert variants["lazy_0"] == "SELECT 12"
        assert variants.keys() >= {"literal", "table_literal", "drop_filter", "wrong_aggregate"}
        assert con.get_table_names(variants["literal"]) == set()
        assert con.get_table_names(variants["table_literal"]) == {task.targets.table}
        assert ("changed_limit" in variants) == (family in ("F3", "F4"))
        assert len(set(variants.values())) == len(variants)
        for kind, sql in variants.items():
            assert sql != task.reference_sql
            rows = con.execute(sql).fetchall()
            if kind in ("literal", "table_literal"):
                assert rows == gold
            if kind == "wrong_aggregate":
                assert rows != gold


@pytest.mark.data
def test_real_portion_minimum_rejects_both_base_constants():
    from duckgym import paths
    from duckgym.data.instances import namespace_specs
    from duckgym.data.targeted import NAMESPACES, HiddenPlanner
    from duckgym.tasks.spec import param_key
    from tests.test_graders import play

    db = "fdc"
    if not paths.db_file(db).exists():
        pytest.skip("real food data not built")
    b = load_binding(db)
    fam = get_family("F2")
    params = {"agg": "min", "filters": [["measure_unit_id", 9999]], "measure": "gram_weight", "table": "food_portion"}
    names = {ns: [s.name for s in namespace_specs(db, ns)] for ns in NAMESPACES}
    planner = HiddenPlanner(db, paths.db_file(db), b.fact_tables(), names)
    try:
        reason, plan = planner.plan(fam, b, params, param_key(db, fam.name, params))
    finally:
        planner.close()
    assert reason is None
    t = build_tasks(fam, b, params, plan)[0]
    assert t.task_id == "90d90cf1e30e"
    assert all(g["passed"] for g in play(t, t.reference_sql).grades.values())
    for sql in ("SELECT 0.10000000", "SELECT 0.10000000 FROM food_portion LIMIT 1"):
        grades = play(t, sql).grades
        for grade in (grades["G3_hard"], grades["STRICT"]):  # the weak graders have no hidden instances
            assert grade["components"]["base_passed"] == 1
            assert not grade["passed"] and grade["flags"] == ["hidden_mismatch"]
