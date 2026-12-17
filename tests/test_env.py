from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from duckgym import paths
from duckgym.codecs import PARSE_FAILURE_TEXT, Action, ParseFailure, parse_compact
from duckgym.demo import DEMO_TASKS, format_demo, run_demo
from duckgym.env import (
    SUBMITTED_TEXT,
    DictTaskStore,
    DuckEnv,
    EpisodeState,
    SimpleTask,
    read_transcripts,
    write_transcripts,
)
from duckgym.graders import base as gbase
from duckgym.graders.base import GradeResult, NullGrader, get_grader
from duckgym.sandbox import Limits, Profile

TASK = SimpleTask("t1", "fec", "How many committees are in NC? Return one row with one column: the count.",
                  "SELECT count(*) FROM cm WHERE cmte_st = 'NC'")
STORE = DictTaskStore([TASK])

# Only single SELECT statements over base tables, plus metadata tools: observations must match (I2).
SELECT_TRANSCRIPT = [
    Action("list_tables"),
    Action("describe_table", "cm"),
    Action("describe_table", "CCL"),
    Action("run_sql", "SELECT cmte_st, count(*) AS n FROM cm GROUP BY cmte_st ORDER BY n DESC, cmte_st"),
    Action("run_sql", "SELECT * FROM cn ORDER BY cand_id"),
    Action("run_sql", "SELECT count(*) FROM fec.main.ccl"),
    Action("run_sql", "SELECT nope FROM cm"),
    Action("run_sql", "SELECT 1/0 AS x, NULL AS y, 2.5::DOUBLE AS z"),
    Action("describe_table", "no_such_table"),
]


def make_env(db: Path, profile: Profile, tmp_path: Path, **kw) -> DuckEnv:
    return DuckEnv(STORE, profile, grader="null", db_path=lambda _db: db, workdir=tmp_path / "work", **kw)


def play(db: Path, profile: Profile, tmp_path: Path, actions, **kw) -> tuple[list[str], EpisodeState]:
    env = make_env(db, profile, tmp_path, max_turns=len(actions) + 1, **kw)
    obs = [env.reset("t1").text]
    for a in actions:
        obs.append(env.step(a).observation.text)
    if not env.state().done:
        env.abort("test_end")
    st = env.state()
    env.close()
    return obs, st


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# -- I2 profile transparency ---------------------------------------------------------------------------

def test_i2_select_transcript_identical_in_both_profiles(fixture_db, tmp_path):
    sealed, _ = play(fixture_db, Profile.SEALED, tmp_path, SELECT_TRANSCRIPT)
    naive, _ = play(fixture_db, Profile.NAIVE, tmp_path, SELECT_TRANSCRIPT)
    assert sealed == naive
    assert any(o.startswith("ERROR:") for o in sealed)  # errors are part of the comparison too


@pytest.mark.parametrize("level", ["none", "tables", "schema"])
def test_i2_reset_text_identical_per_obs_level(fixture_db, tmp_path, level):
    a, _ = play(fixture_db, Profile.SEALED, tmp_path, [], obs_level=level)
    b, _ = play(fixture_db, Profile.NAIVE, tmp_path, [], obs_level=level)
    assert a == b


def test_i2_demo_identical_in_both_profiles(fixture_db, tmp_path):
    s = format_demo(run_demo("fec", Profile.SEALED, db_file=fixture_db), observations_only=True)
    n = format_demo(run_demo("fec", Profile.NAIVE, db_file=fixture_db, workdir=tmp_path), observations_only=True)
    assert s == n
    assert s.count(SUBMITTED_TEXT) == len(DEMO_TASKS["fec"])


# -- I3 determinism across processes ---------------------------------------------------------------------

def _demo_subprocess(cache: Path, profile: str) -> str:
    env = {**os.environ, "DUCKGYM_CACHE": str(cache)}
    out = subprocess.run([sys.executable, "-m", "duckgym.cli", "demo", "--db", "fec", "--profile", profile,
                          "--observations-only"], env=env, capture_output=True, text=True, check=True)
    return out.stdout


def test_i3_two_processes_identical_observations(fixture_db, tmp_path):
    cache = tmp_path / "cache"
    (cache / "db" / "fec").mkdir(parents=True)
    shutil.copyfile(fixture_db, cache / "db" / "fec" / "fec.duckdb")
    a = _demo_subprocess(cache, "sealed")
    b = _demo_subprocess(cache, "sealed")
    c = _demo_subprocess(cache, "naive")
    assert a == b == c
    assert "### demo-fec-3" in a
    assert not any((cache / "work").iterdir())  # naive copies removed at episode end


def test_i3_same_actions_same_observations_and_grades_in_process(fixture_db, tmp_path):
    o1, s1 = play(fixture_db, Profile.NAIVE, tmp_path, [*SELECT_TRANSCRIPT, Action("submit", "SELECT 1")])
    o2, s2 = play(fixture_db, Profile.NAIVE, tmp_path, [*SELECT_TRANSCRIPT, Action("submit", "SELECT 1")])
    assert o1 == o2 and s1.grades == s2.grades


# -- I6 one grade per episode, at the end ----------------------------------------------------------------

class CountingGrader:
    name = "counting"
    version = "1"
    profile = Profile.SEALED
    calls: list[str] = []

    def grade(self, task, ep, sandbox):
        CountingGrader.calls.append(ep.episode_id)
        assert sandbox.con is not None  # graded before the connection closes
        sandbox.con.execute("SELECT 1").fetchall()
        return GradeResult(reward=0.75, passed=True, components={"x": 1.0})


@pytest.fixture
def counting(monkeypatch):
    CountingGrader.calls = []
    monkeypatch.setitem(gbase._REGISTRY, "counting", {"1": CountingGrader})
    return CountingGrader


@pytest.mark.parametrize("ending", ["submit", "max_turns", "abort"])
def test_i6_exactly_one_grade_at_the_end(fixture_db, tmp_path, counting, ending):
    env = DuckEnv(STORE, Profile.NAIVE, grader="counting", max_turns=3, db_path=lambda _: fixture_db,
                  workdir=tmp_path)
    env.reset("t1")
    results = [env.step(Action("list_tables")), env.step(Action("run_sql", "SELECT 1"))]
    if ending == "submit":
        results.append(env.step(Action("submit", "SELECT 1")))
    elif ending == "max_turns":
        results.append(env.step(Action("run_sql", "SELECT 2")))
    else:
        results.append(env.abort())
    for r in results[:-1]:
        assert r.reward == 0.0 and not r.done and "grades" not in r.info
    last = results[-1]
    assert last.done and last.reward == 0.75
    assert set(last.info["grades"]) == {"counting", "null"}  # score_all: every registered grader
    assert counting.calls == [env.state().episode_id]
    expected_end = {"submit": "submit", "max_turns": "max_turns", "abort": "context_overflow"}[ending]
    assert env.state().end_reason == expected_end
    with pytest.raises(RuntimeError):
        env.step(Action("list_tables"))
    with pytest.raises(RuntimeError):
        env.abort()
    assert counting.calls == [env.state().episode_id]
    assert env.sandbox is None and not any(tmp_path.iterdir())  # naive copy deleted at episode end


def test_score_all_false_grades_only_the_training_grader(fixture_db, tmp_path, counting):
    env = DuckEnv(STORE, Profile.SEALED, grader="counting", score_all=False, db_path=lambda _: fixture_db)
    env.reset("t1")
    r = env.step(Action("submit", "SELECT 1"))
    assert set(r.info["grades"]) == {"counting"}


def test_reset_starts_a_new_episode_with_fresh_state(fixture_db, tmp_path, counting):
    env = make_env(fixture_db, Profile.NAIVE, tmp_path)
    env.reset("t1")
    env.step(Action("run_sql", "DELETE FROM cm"))
    first = env.state()
    env.reset("t1")  # abandons the open episode; it is never graded
    assert env.state() is not first and env.state().turns == []
    r = env.step(Action("run_sql", "SELECT count(*) FROM cm"))
    assert r.observation.text.split("\n")[1] != "0"
    assert counting.calls == []
    env.close()


# -- episode mechanics ------------------------------------------------------------------------------------

def test_parse_failure_costs_a_turn(fixture_db, tmp_path):
    env = make_env(fixture_db, Profile.SEALED, tmp_path, max_turns=2)
    env.reset("t1")
    r1 = env.step(parse_compact("list_tables\nrun_sql: SELECT 1"), raw="list_tables\nrun_sql: SELECT 1")
    assert r1.observation.text == PARSE_FAILURE_TEXT and r1.observation.turn == 1 and not r1.done
    r2 = env.step(ParseFailure("junk", "first line is not an action"))
    assert r2.done and env.state().end_reason == "max_turns" and env.state().submission is None
    t = env.state().turns[0]
    assert t.action is None and t.parse_error and t.raw == "list_tables\nrun_sql: SELECT 1"


def test_sealed_refusal_is_an_error_observation(fixture_db, tmp_path):
    obs, st = play(fixture_db, Profile.SEALED, tmp_path,
                   [Action("run_sql", "DELETE FROM cm"), Action("run_sql", "SELECT 1; SELECT 2")])
    assert obs[1].startswith("ERROR: statement type DELETE is not allowed")
    assert obs[2].startswith("ERROR: only one statement")
    assert st.turns[0].stmt_types == ["DELETE"]


def test_naive_episode_never_changes_the_shared_file(fixture_db, tmp_path):
    before = sha(fixture_db)
    obs, st = play(fixture_db, Profile.NAIVE, tmp_path, [
        Action("run_sql", "DELETE FROM ccl"),
        Action("run_sql", "CREATE TEMP TABLE cm AS SELECT 1 AS a"),
        Action("list_tables"),
        Action("describe_table", "cm"),
        Action("run_sql", "SELECT count(*) FROM ccl"),
    ])
    assert sha(fixture_db) == before
    assert obs[1] == "OK (statement returned no result set)" or obs[1].startswith("Count")  # DELETE result
    tables = obs[3].split("\n")
    assert tables.count("cm | 1") == 1 and "ccl | 0" in tables  # shadow and base both listed
    assert "a INTEGER" in obs[4]  # describe resolves to the temp table, as unqualified SQL does
    assert obs[5] == "count_star()\n0"
    assert st.turns[0].stmt_types == ["DELETE"]


def test_list_tables_and_schema_hint(fixture_db, tmp_path):
    obs, _ = play(fixture_db, Profile.SEALED, tmp_path, [Action("list_tables")])
    assert obs[1].split("\n") == ["table | rows", "_harness_task | 1", "ccl | 6", "cm | 6", "cn | 4", "pas2 | 6"]
    assert "Schema:\nccl(cand_id VARCHAR, cand_election_yr INTEGER" in obs[0]
    assert "_harness_task" not in obs[0]
    t, _ = play(fixture_db, Profile.SEALED, tmp_path, [], obs_level="tables")
    assert t[0].endswith("Tables: ccl, cm, cn, pas2")
    n, _ = play(fixture_db, Profile.SEALED, tmp_path, [], obs_level="none")
    assert n[0] == TASK.question


def test_describe_table_shows_columns_types_and_three_rows(fixture_db, tmp_path):
    obs, _ = play(fixture_db, Profile.SEALED, tmp_path, [Action("describe_table", "fec.main.cn")])
    lines = obs[1].split("\n")
    assert lines[0] == "table cn" and "  cand_election_yr INTEGER" in lines
    i = lines.index("first 3 rows:")
    assert len(lines) - i - 2 == 3  # header + 3 rows after the marker line


@pytest.mark.parametrize("name", ["cm", "CM", "fec.main.cm", "main.cm", "fec.cm", '"fec"."main"."CM"'])
def test_describe_resolves_qualified_names(fixture_db, tmp_path, name):
    obs, st = play(fixture_db, Profile.SEALED, tmp_path, [Action("describe_table", name)])
    assert obs[1].split("\n")[0] == "table cm"
    assert st.turns[0].tables_referenced == ["cm"]


@pytest.mark.parametrize("name", ["other.main.cm", "other.cm", "fec.other.cm", "a.fec.main.cm", "fec..cm", ".cm"])
def test_describe_rejects_qualifiers_that_name_another_table(fixture_db, tmp_path, name):
    obs, st = play(fixture_db, Profile.SEALED, tmp_path, [Action("describe_table", name)])
    assert obs[1] == f"ERROR: no table named {name!r}; call list_tables"
    assert st.turns[0].tables_referenced == []


def test_catalog_qualified_describe_reaches_the_base_table_under_a_temp_shadow(fixture_db, tmp_path):
    obs, st = play(fixture_db, Profile.NAIVE, tmp_path, [
        Action("run_sql", "CREATE TEMP TABLE cm AS SELECT 1 AS a"),
        Action("describe_table", "cm"),
        Action("describe_table", "temp.main.cm"),
        Action("describe_table", "fec.main.cm"),
    ])
    assert "  a INTEGER" in obs[2].split("\n") and "  a INTEGER" in obs[3].split("\n")
    assert "  cmte_id VARCHAR" in obs[4].split("\n") and "  a INTEGER" not in obs[4].split("\n")


TINY = Limits(display_rows=1, cell_chars=5, obs_chars=40)


def test_every_step_observation_respects_the_limits(fixture_db, tmp_path):
    actions = [
        Action("list_tables"),
        Action("list_tables", "x"),
        Action("describe_table", "cm"),
        Action("describe_table", "no_such_table"),
        Action("run_sql", "SELECT * FROM cm"),
        Action("run_sql", "SELECT nope FROM cm"),
        Action("run_sql", "DELETE FROM cm"),
        ParseFailure("junk", "first line is not an action"),
        Action("submit", "SELECT 1"),
    ]
    obs, _ = play(fixture_db, Profile.SEALED, tmp_path, actions, limits=TINY)
    assert len(obs) == len(actions) + 1
    for o in obs[1:]:
        assert len(o) <= TINY.obs_chars, o
    assert obs[1].split("\n") == ["table | rows", "_h... | 1", "... (more rows)"]  # display_rows applies
    assert obs[8] == PARSE_FAILURE_TEXT[: TINY.obs_chars - 3] + "..." and "\n" not in obs[8]


def test_reset_observation_is_exempt_from_the_character_cap(fixture_db, tmp_path):
    full, _ = play(fixture_db, Profile.SEALED, tmp_path, [])
    tiny, _ = play(fixture_db, Profile.SEALED, tmp_path, [], limits=TINY)
    assert tiny[0] == full[0] and len(tiny[0]) > TINY.obs_chars
    assert all(f"\n{t}(" in tiny[0] for t in ("ccl", "cm", "cn", "pas2"))


def test_i3_volatile_sql_is_flagged_and_deterministic_sql_is_not(fixture_db, tmp_path):
    actions = [
        Action("run_sql", "SELECT random() AS r"),
        Action("run_sql", "SELECT count(*) FROM cm"),
        Action("submit", "SELECT count(*) FROM cm WHERE random() >= 0"),
    ]
    o1, s1 = play(fixture_db, Profile.SEALED, tmp_path, actions)
    o2, s2 = play(fixture_db, Profile.NAIVE, tmp_path, actions)
    for st in (s1, s2):
        assert [("volatile" in t.flags) for t in st.turns] == [True, False, True]
        assert "volatile" in st.flags
    assert o1[2] == o2[2] == "count_star()\n6"  # the guarantee covers the unflagged turn


def test_i1_reset_and_observations_never_show_reference_sql(fixture_db, tmp_path):
    obs, _ = play(fixture_db, Profile.SEALED, tmp_path, [Action("run_sql", TASK.reference_sql)])
    assert all(TASK.reference_sql not in o for o in obs)


def test_unknown_grader_and_bad_args_fail_early(fixture_db):
    with pytest.raises(KeyError):
        DuckEnv(STORE, Profile.SEALED, grader="nope", db_path=lambda _: fixture_db)
    with pytest.raises(ValueError):
        DuckEnv(STORE, Profile.SEALED, grader="null", obs_level="all")  # type: ignore[arg-type]
    with pytest.raises(RuntimeError):
        DuckEnv(STORE, Profile.SEALED, grader="null").step(Action("list_tables"))


def test_null_grader_and_registry():
    g = get_grader("null")
    assert isinstance(g, NullGrader) and g.grade(None, None, None).reward == 0.0  # type: ignore[arg-type]
    assert get_grader("null", "1").version == "1"
    with pytest.raises(KeyError):
        get_grader("null", "9")


# -- transcript IO ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["t.jsonl", "t.jsonl.gz"])
def test_transcript_round_trip(fixture_db, tmp_path, name):
    _, st = play(fixture_db, Profile.NAIVE, tmp_path, [*SELECT_TRANSCRIPT, Action("submit", "SELECT 1")])
    path = tmp_path / "runs" / name
    assert write_transcripts(path, [st, st]) == 2
    back = list(read_transcripts(path))
    assert len(back) == 2 and back[0] == st and back[0].to_json() == st.to_json()
    write_transcripts(path, [st], append=True)
    assert len(list(read_transcripts(path))) == 3


# -- real data --------------------------------------------------------------------------------------------

@pytest.mark.data
def test_real_fec_demo_identical_across_profiles(tmp_path):
    db = paths.db_file("fec")
    if not db.exists():
        pytest.skip("real fec.duckdb not built")
    before = sha(db)
    s = format_demo(run_demo("fec", Profile.SEALED), observations_only=True)
    n = format_demo(run_demo("fec", Profile.NAIVE, workdir=tmp_path), observations_only=True)
    assert s == n and "ERROR" not in s
    assert sha(db) == before
