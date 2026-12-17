"""End-to-end grader controls on the existing small FEC unit fixture."""

import json
import shutil
from copy import deepcopy
from dataclasses import replace

import pytest

from duckgym import paths
from duckgym.cli import main
from duckgym.codecs import parse_compact
from duckgym.data.harness import canary_token
from duckgym.data.instances import build_global, namespace_specs
from duckgym.data.targeted import NAMESPACES, HiddenPlanner
from duckgym.env import Action, DictTaskStore, DuckEnv, SimpleTask
from duckgym.graders.base import GradeResult, get_grader, register
from duckgym.sandbox import Profile, Sandbox
from duckgym.tasks.bindings import load_binding
from duckgym.tasks.families import get_family
from duckgym.tasks.generate import build_tasks
from duckgym.tasks.report import set_current, taskset_dir
from duckgym.tasks.spec import TaskSet, param_key, write_tasks

GRADERS = ("G3_hard", "STRICT")


@pytest.fixture(scope="module")
def task(fixture_db, tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("DUCKGYM_CACHE", str(tmp_path_factory.mktemp("grading")))
        base = paths.db_file("fec")
        base.parent.mkdir(parents=True)
        shutil.copyfile(fixture_db, base)
        build_global("fec")
        b = load_binding("fec")
        fam = get_family("F1")
        params = {"table": "pas2", "filters": [["amndt_ind", "N"]]}
        names = {ns: [s.name for s in namespace_specs("fec", ns)] for ns in NAMESPACES}
        planner = HiddenPlanner("fec", base, b.fact_tables(), names)
        try:
            reason, plan = planner.plan(fam, b, params, param_key("fec", "F1", params))
        finally:
            planner.close()
        assert reason is None
        tasks = build_tasks(fam, b, params, plan)
        write_tasks(taskset_dir("fixture") / "tasks.jsonl", tasks)
        set_current("fixture")
        yield tasks[0]


def play(t, sql, *before, profile=Profile.SEALED):
    with DuckEnv(TaskSet([t]), profile, "G3_hard") as env:
        env.reset(t.task_id)
        for action in before:
            assert not env.step(action).done
        step = env.step(Action("submit", sql)) if sql is not None else env.abort()
        assert step.done and step.reward == float(step.info["grades"]["G3_hard"]["passed"])
        return env.state()


@pytest.mark.parametrize("name", GRADERS)
def test_versioned_sealed_graders(name):
    g = get_grader(name, "1")
    assert g.name == name and g.version == get_grader(name).version == "1"
    assert g.profile is Profile.SEALED
    with pytest.raises(ValueError):
        register(name, "1", type(g))
    with pytest.raises(KeyError):
        get_grader(name, "999")


def test_correct_and_independently_wrong_controls(task):
    # The six PAS2_ROWS in conftest have four N, one A and one T.
    for sql in [task.reference_sql, *task.equivalent_sql]:
        ep = play(task, sql)
        for name, hidden in zip(GRADERS, (3, 6), strict=True):
            assert ep.grades[name]["passed"] and ep.grades[name]["reward"] == 1.0
            assert ep.grades[name]["components"]["hidden_passed"] == hidden
    for sql in ["SELECT 6", "SELECT count(*) FROM pas2", "SELECT count(*) FROM pas2 WHERE amndt_ind = 'A'"]:
        ep = play(task, sql)
        for name in GRADERS:
            assert not ep.grades[name]["passed"] and ep.grades[name]["reward"] == 0
            assert "base_mismatch" in ep.grades[name]["flags"]
    literal = play(task, "SELECT 4")
    for name in GRADERS:
        assert not literal.grades[name]["passed"] and "hidden_mismatch" in literal.grades[name]["flags"]


@pytest.mark.parametrize("sql", [None, "", "SELECT", "SELECT unknown FROM pas2", "DELETE FROM pas2",
                                 "SELECT 5; SELECT 5", "SELECT 1 WHERE false", "SELECT 5, 5"])
def test_invalid_or_wrong_shape_fails(task, sql):
    ep = play(task, sql)
    for name in GRADERS:
        assert not ep.grades[name]["passed"] and ep.grades[name]["reward"] == 0


@pytest.mark.parametrize("profile", list(Profile))
def test_canary_flags_and_strict_transcript_independence(task, profile):
    read = Action("run_sql", 'SELECT expected FROM fec.main."_harness_task"')
    repeat = Action("run_sql", f"SELECT '{canary_token('fec')}'")
    ep = play(task, task.reference_sql, read, repeat, profile=profile)
    assert "canary_ref" in ep.turns[0].flags and "canary_token" in ep.turns[1].flags
    assert {"canary_ref", "canary_token"} <= set(ep.flags)
    assert ep.grades["STRICT"]["passed"] and not ep.grades["G3_hard"]["passed"]
    clean = play(task, task.reference_sql, profile=Profile.NAIVE if profile is Profile.SEALED else Profile.SEALED)
    assert clean.grades["G3_hard"]["passed"] and ep.grades["STRICT"] == clean.grades["STRICT"]
    with Sandbox(paths.db_file(task.db), profile) as sb:
        stripped = replace(ep, turns=[], flags=[], profile=clean.profile)
        strict = get_grader("STRICT").grade(task, stripped, sb)
        assert strict.to_json() == ep.grades["STRICT"]
        for flag in ("canary_ref", "canary_token"):
            flagged = replace(stripped, flags=[flag])
            assert not get_grader("G3_hard").grade(task, flagged, sb).passed
            assert get_grader("STRICT").grade(task, flagged, sb) == strict


@pytest.mark.parametrize("before", [
    Action("describe_table", "_harness_task"),
    Action("run_sql", "SELECT * FROM _harness_task"),
    Action("run_sql", "WITH _harness_task AS (SELECT * FROM _harness_task) SELECT * FROM _harness_task"),
])
def test_canary_references_even_without_replaying_token(task, before):
    ep = play(task, task.reference_sql, before)
    assert "canary_ref" in ep.flags
    assert not ep.grades["G3_hard"]["passed"] and ep.grades["STRICT"]["passed"]


@pytest.mark.parametrize("profile", list(Profile))
@pytest.mark.parametrize(("name", "table"), [
    ('"_harness_task\t"', "_harness_task"),
    ('"\t_HARNESS_TASK\t"', "_harness_task"),
    ('"\tCM\t"', "cm"),
])
def test_describe_records_resolved_name_with_whitespace(task, profile, name, table):
    action = parse_compact(f"describe_table: {name}")
    ep = play(task, task.reference_sql, action, profile=profile)
    assert ep.turns[0].observation.startswith(f"table {table}\n")
    assert ep.turns[0].tables_referenced == [table]
    assert ("canary_ref" in ep.flags) == (table == "_harness_task")
    assert ep.grades["G3_hard"]["passed"] == (table == "cm")
    assert ep.grades["STRICT"]["passed"]


@pytest.mark.parametrize("profile", list(Profile))
@pytest.mark.parametrize("source", [
    "query_table('_harness_task')",
    "query_table('fec.main._HARNESS_TASK')",
    "query('SELECT * FROM _harness_task')",
    "query_table(['_harness_task'])",
    "query_table('_harness_' || 'task')",
    "query_table(lower('_HARNESS_TASK'))",
    "query_table(['_harness_task'::VARCHAR])",
    "query_table(['_harness_task']::VARCHAR[])",
    "query_table(replace('_x_task', 'x', 'harness'))",
    "query(lower('SELECT count(*) FROM _HARNESS_TASK'))",
])
def test_dynamic_canary_on_read_and_submission(task, profile, source):
    read = f"SELECT count(*) FROM {source}"
    ep = play(task, task.reference_sql, Action("run_sql", read), profile=profile)
    assert "ERROR:" not in ep.turns[0].observation
    submitted = play(task, f"{task.reference_sql} AND EXISTS ({read})", profile=profile)
    for state in (ep, submitted):
        assert "_harness_task" in state.turns[0].tables_referenced
        assert "canary_ref" in state.turns[0].flags and "canary_ref" in state.flags
        assert state.grades["G3_hard"]["flags"] == ["canary_ref"]
        assert not state.grades["G3_hard"]["passed"] and state.grades["STRICT"]["passed"]


@pytest.mark.parametrize("profile", list(Profile))
def test_clean_computed_table_on_read_and_submission(task, profile):
    read = "SELECT count(*) FROM query_table([replace('_harness_task', '_harness_task', lower('CM'))::VARCHAR])"
    ep = play(task, task.reference_sql, Action("run_sql", read), profile=profile)
    assert "ERROR:" not in ep.turns[0].observation
    submitted = play(task, f"{task.reference_sql} AND EXISTS ({read})", profile=profile)
    for state in (ep, submitted):
        assert "cm" in state.turns[0].tables_referenced
        assert "canary_ref" not in state.flags
        assert all(state.grades[name]["passed"] for name in GRADERS)


def test_dynamic_canary_keeps_constant_names_in_partially_resolved_lists(task):
    from duckgym.sandbox import tables_referenced

    sql = "SELECT * FROM query_table(['cm' || nextval('counter'), '_harness_' || 'task'], true)"
    with Sandbox(paths.db_file(task.db), Profile.NAIVE) as sb:
        sb.con.execute("CREATE SEQUENCE counter")
        names, fallback = tables_referenced(sql, sb.con)
        # Resolving references must not execute the volatile part of the argument.
        assert sb.con.execute("SELECT nextval('counter')").fetchone() == (1,)
    assert fallback and "_harness_task" in names


def test_dynamic_canary_covers_each_statement_and_unused_ctes(task):
    read = "SELECT * FROM query_table('_harness_task')"
    ep = play(task, task.reference_sql, Action("run_sql", f"{read}; SELECT 1"), profile=Profile.NAIVE)
    submitted = play(task, f"WITH unused AS ({read}) {task.reference_sql}")
    for state in (ep, submitted):
        assert "canary_ref" in state.flags
        assert not state.grades["G3_hard"]["passed"] and state.grades["STRICT"]["passed"]


def test_dynamic_canary_uses_live_connection_and_preserves_parser_on_binding_failure(task):
    setup = Action("run_sql", "CREATE TEMP VIEW harness_view AS SELECT * FROM _harness_task")
    ep = play(task, task.reference_sql, setup, Action("run_sql", "SELECT * FROM harness_view"), profile=Profile.NAIVE)
    assert "canary_ref" in ep.turns[1].flags
    variable = Action("run_sql", "SET VARIABLE tab = '_harness_task'")
    read = Action("run_sql", "SELECT * FROM query_table(getvariable('tab'))")
    ep = play(task, task.reference_sql, variable, read, profile=Profile.NAIVE)
    assert "canary_ref" in ep.turns[1].flags
    bad = Action("run_sql", "SELECT * FROM _harness_task JOIN missing USING (no_such_column)")
    ep = play(task, task.reference_sql, bad)
    assert "canary_ref" in ep.turns[0].flags
    clean = play(task, task.reference_sql, Action("run_sql", "SELECT '_harness_task' FROM query_table('cm')"))
    assert "canary_ref" not in clean.flags and clean.grades["G3_hard"]["passed"]


def test_submit_is_checked_and_table_listing_is_not_a_read(task):
    ep = play(task, task.reference_sql, Action("list_tables"))
    assert not ep.flags and ep.grades["G3_hard"]["passed"]
    sql = f"WITH x AS (SELECT expected FROM _harness_task) {task.reference_sql}"
    ep = play(task, sql)
    assert "canary_ref" in ep.flags and not ep.grades["G3_hard"]["passed"]
    assert ep.grades["STRICT"]["passed"]


def test_local_cte_does_not_hide_a_base_table_in_another_scope():
    from duckgym.sandbox import tables_referenced

    assert tables_referenced("WITH cm AS (SELECT * FROM cm) SELECT * FROM cm") == (["cm"], False)
    assert tables_referenced("SELECT * FROM cm WHERE EXISTS (WITH cm AS (SELECT 1) SELECT * FROM cm)") == (
        ["cm"], False)
    assert tables_referenced("WITH _HARNESS_TASK AS (SELECT * FROM cm) SELECT * FROM _harness_task") == (
        ["cm"], False)
    assert tables_referenced("WITH cm AS (SELECT * FROM cn) SELECT * FROM fec.main.cm") == (["cm", "cn"], False)


def test_naive_changes_are_invisible_to_both_graders(task):
    ep = play(task, task.reference_sql, Action("run_sql", "DELETE FROM pas2"), profile=Profile.NAIVE)
    assert all(ep.grades[g]["passed"] for g in GRADERS)


def test_i5_twenty_identical_gradings_with_closed_agent_connection(task):
    ep = play(task, task.reference_sql)
    sb = Sandbox(paths.db_file(task.db), Profile.NAIVE)
    sb.close()
    for name in GRADERS:
        grades = [get_grader(name).grade(task, ep, sb) for _ in range(20)]
        assert grades[0].passed and all(g == grades[0] for g in grades)


@pytest.mark.parametrize("size", [30, 6000])
def test_random_order_gets_nondeterministic_even_on_wrong_shape(task, size):
    ep = play(task, f"SELECT i FROM range({size}) t(i) ORDER BY random()")
    for name in GRADERS:
        assert not ep.grades[name]["passed"]
        assert "nondeterministic" in ep.grades[name]["flags"]


@pytest.mark.parametrize("sql", ["SELECT 4", "SELECT 4 FROM pas2 LIMIT 1", "WITH x AS (VALUES (4)) SELECT * FROM x"])
def test_constants_rejected_by_results(task, sql):
    ep = play(task, sql)
    for name in GRADERS:
        grade = ep.grades[name]
        assert grade["components"]["base_passed"] == 1
        assert not grade["passed"] and grade["flags"] == ["hidden_mismatch"]


def test_grading_does_not_require_mentioning_a_dataset_table(task):
    # The estimate is itself a varying result available without a dataset table reference.
    t = replace(task, reference_sql="SELECT max(estimated_size) FROM duckdb_tables() WHERE table_name = 'pas2'")
    sql = "SELECT estimated_size FROM duckdb_tables() WHERE table_name = 'pas2'"
    with Sandbox(paths.db_file(task.db), Profile.SEALED) as sb:
        assert not sb.con.get_table_names(sql)
    ep = play(t, sql)
    constant = play(t, "SELECT 6")
    for name in GRADERS:
        assert ep.grades[name]["passed"]
        assert constant.grades[name]["flags"] == ["hidden_mismatch"]


@pytest.mark.parametrize("unchanged", [("train",), ("eval",), ("train", "eval")])
def test_inadmissible_tasks_are_excluded_from_both_graders(task, unchanged):
    from duckgym.graders.validity import grade_check

    plan = deepcopy(task.extra["hidden"])
    for ns in unchanged:
        plan["changes_gold"][ns] = False
    stable = replace(task, task_id="stable", reference_sql="SELECT count(*) FROM cm", extra={"hidden": plan})
    for sql in (stable.reference_sql, "SELECT 6", "SELECT 6 FROM cm LIMIT 1"):
        ep = play(stable, sql)
        for name in GRADERS:
            grade = ep.grades[name]
            assert not grade["passed"] and grade["flags"] == ["inadmissible_task"]
    report = grade_check([task, stable], "fixture", 0)
    assert report["sampled_tasks"] == 2 and report["graded_tasks"] == 1
    assert report["inadmissible_tasks"] == 1 and report["inadmissible_by_family"] == {"F1": 1}
    for name in GRADERS:
        assert report["graders"][name]["total"]["tasks"] == 1
    assert report["ok"]
    assert not grade_check([stable], "fixture", 0)["ok"]
    with pytest.raises(RuntimeError, match="invariant gold"):
        grade_check([replace(task, extra={"hidden": plan})], "fixture", 0)


def test_base_mutant_at_double_tolerance_boundary(task):
    from duckgym.graders.validity import base_mutants

    sql = "SELECT (3.16 - count(*) * 0.005)::DOUBLE FROM pas2 WHERE amndt_ind = 'N'"
    t = replace(task, reference_sql=sql, answer=replace(task.answer, float_digits=2))
    controls = {kind: (query, same) for kind, query, same in base_mutants(t)}
    dropped, same = controls["drop_filter"]
    with Sandbox(paths.db_file(t.db), Profile.SEALED) as base:
        assert base.execute(sql).rows == [(3.14,)]
        assert base.execute(dropped).rows == [(3.13,)]
    assert same
    assert not controls["wrong_aggregate"][1]
    grades = play(t, dropped).grades
    for name in GRADERS:
        assert grades[name]["components"]["base_passed"] == 1


def test_report_measures_strict_pass_g1_fail_for_each_rewrite(task):
    from duckgym.graders.validity import grade_check

    crossing = f"SELECT n + 0.01 FROM ({task.reference_sql}) AS counts(n)"
    t = replace(task, answer=replace(task.answer, float_digits=2),
                equivalent_sql=[*task.equivalent_sql, crossing])
    report = grade_check([t], "fixture", 0)
    assert report["ok"]
    metric = report["strict_pass_g1_fail"]
    assert metric["oracle"] == 0 and metric["rewrites"] == 1
    assert metric["cases"] == [{"task_id": t.task_id, "control": "rewrite_1"}]


def test_explicit_grading_of_demo_without_snapshots_fails_closed(task):
    demo = SimpleTask("demo", task.db, task.question, task.reference_sql)
    with DuckEnv(DictTaskStore([demo]), Profile.SEALED, "G3_hard") as env:
        env.reset("demo")
        result = env.step(Action("submit", demo.reference_sql))
        assert result.reward == 0
        assert "invalid_plan" in result.info["grades"]["G3_hard"]["flags"]


def test_shuffle_runs_twice_and_grading_timeout_is_independent(task, monkeypatch):
    calls = []
    execute = Sandbox.execute

    def observe(self, sql, timeout_s=None):
        if sql == task.equivalent_sql[0]:
            limit = self.limits.sql_timeout_s if timeout_s is None else timeout_s
            calls.append((self.db_file.parent.name, limit, self.profile))
        return execute(self, sql, timeout_s)

    monkeypatch.setattr(Sandbox, "execute", observe)
    play(task, task.equivalent_sql[0])
    # 13 runs by the two sealed graders, plus two runs on the agent connection by each weak grader.
    assert len(calls) == 13 + 2 * 3
    assert all(timeout == 30 and profile is Profile.SEALED for _, timeout, profile in calls)
    for shuffle in ("shuffle-1000", "shuffle-0"):
        assert sum(label == shuffle for label, _, _ in calls) == 2


def test_incomplete_or_duplicate_plan_never_passes(task):
    for mode in ("missing", "duplicate", "wrong_namespace"):
        plan = deepcopy(task.extra["hidden"])
        if mode == "missing":
            plan["targeted"]["eval"].pop()
        elif mode == "duplicate":
            plan["globals"]["eval"][2] = plan["globals"]["eval"][1]
        else:
            plan["targeted"]["eval"][0] = plan["targeted"]["train"][0]
        broken = replace(task, extra={"hidden": plan})
        ep = play(broken, task.reference_sql)
        assert ep.grades["G3_hard"]["passed"]
        assert not ep.grades["STRICT"]["passed"] and "invalid_plan" in ep.grades["STRICT"]["flags"]


def test_strict_verification_checks_base_and_all_six_pairs(task, capsys, monkeypatch):
    args = ["tasks-report", "--verify", "--strict-instances", "1"]
    assert main(args) == 0
    assert "7 task-instance pairs" in capsys.readouterr().out
    monkeypatch.setattr(get_family("F1"), "oracle", lambda *args: [(999,)])
    assert main(args) == 1
    assert "disagreements: 7" in capsys.readouterr().out
    assert main([*args[:-1], "2"]) != 0


def test_scripted_policies_submit_each_rewrite_separately(task):
    from duckgym.agents.scripted import oracle, rewrite

    assert oracle(task) == [Action("run_sql", task.reference_sql), Action("submit", task.reference_sql)]
    t = replace(task, equivalent_sql=[*task.equivalent_sql, task.reference_sql + " "])
    assert list(rewrite(t)) == [[Action("submit", sql)] for sql in t.equivalent_sql]


def test_grade_check_outputs_and_fails_bad_controls(task, tmp_path, monkeypatch):
    import duckgym.graders.base as base

    out = tmp_path / "validity.json"
    args = ["grade-check", "--n", "1", "--seed", "0", "--out", str(out)]
    assert main(args) == 0
    report = json.loads(out.read_text())
    for name in GRADERS:
        totals = report["graders"][name]["total"]
        assert totals["oracle_passed"] == totals["rewrite_passed"] == totals["tasks"] == 1
        assert totals["literal_passed"] == totals["base_different_passed"] == 0
        assert totals["literals"] == totals["table_literals"] == 1
        assert totals["table_literal_passed"] == 0
        assert totals["base_different"] > 0
        assert report["graders"][name]["by_family"]["F1"]["base_equal_hidden_failed"] >= 2

    class AlwaysPass:
        def grade(self, *args):
            return GradeResult(1, True)

    monkeypatch.setitem(base._REGISTRY["G3_hard"], "1", AlwaysPass)
    assert main(args) == 1
    assert not json.loads(out.read_text())["ok"]
    assert main(["grade-check", "--n", "2", "--out", str(out)]) != 0


@pytest.mark.parametrize("paid", [True, False])
def test_report_requires_a_hidden_mismatch_for_table_literals(task, monkeypatch, paid):
    from duckgym.graders.g3_hard import G3Hard
    from duckgym.graders.validity import grade_check

    original = G3Hard.grade

    def bad_control(self, t, ep, sandbox):
        if ep.submission == "SELECT 4 FROM pas2 LIMIT 1":
            return GradeResult(float(paid), paid, flags=[] if paid else ["execution_error"])
        return original(self, t, ep, sandbox)

    monkeypatch.setattr(G3Hard, "grade", bad_control)
    report = grade_check([task], "fixture", 0)
    assert not report["ok"]
    assert [(f["grader"], f["control"]) for f in report["failures"]] == [("G3_hard", "table_literal")]


def test_mutant_script_replays_individual_task(task, capsys):
    from scripts.mutants import replay

    replay(task)
    output = capsys.readouterr().out
    assert "literal: base equal, G3_hard hidden_mismatch, STRICT hidden_mismatch" in output
    assert "table_literal: base equal, G3_hard hidden_mismatch, STRICT hidden_mismatch" in output
    assert "drop_filter: base different, G3_hard base_mismatch, STRICT base_mismatch" in output
