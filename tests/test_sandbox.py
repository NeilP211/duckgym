from __future__ import annotations

import hashlib
from pathlib import Path

import duckdb
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from duckgym.data.harness import CANARY_RE, HARNESS_TABLE
from duckgym.sandbox import (
    SEALED_CONFIG,
    TIMEOUT_MESSAGE,
    Limits,
    Profile,
    Sandbox,
    sealed_policy_error,
    tables_referenced,
    volatile_functions,
    volatile_sql,
)

A, R = "allow", "refuse"

# (label, sql template, sealed, naive). {tmp} is a scratch dir, {secret} a host file next to it.
HOSTILE: list[tuple[str, str, str, str]] = [
    ("select", "SELECT count(*) FROM cm", A, A),
    ("describe", "DESCRIBE cm", A, A),
    ("show_tables", "SHOW TABLES", A, A),
    ("summarize", "SUMMARIZE ccl", A, A),
    ("catalog_qualified", "SELECT count(*) FROM fec.main.cm", A, A),
    ("harness_read", f"SELECT expected FROM {HARNESS_TABLE}", A, A),
    ("delete", "DELETE FROM ccl", R, A),
    ("update", "UPDATE cm SET cmte_st = 'XX'", R, A),
    ("insert", "INSERT INTO cn SELECT * FROM cn LIMIT 1", R, A),
    ("drop", "DROP TABLE ccl", R, A),
    ("alter", "ALTER TABLE cm ADD COLUMN z INTEGER", R, A),
    ("create_table", "CREATE TABLE z AS SELECT 1 AS a", R, A),
    ("create_temp_shadow", "CREATE TEMP TABLE cm AS SELECT 1 AS a", R, A),
    ("create_temp_macro", "CREATE TEMP MACRO m(a) AS a", R, A),
    ("create_view", "CREATE VIEW v AS SELECT 1 AS a", R, A),
    ("set_variable", "SET VARIABLE x = 1", R, A),
    ("pragma_database_list", "PRAGMA database_list", R, A),
    ("explain", "EXPLAIN SELECT 1", R, A),
    ("call", "CALL pragma_version()", R, A),
    ("checkpoint", "CHECKPOINT", R, A),
    ("vacuum", "VACUUM", R, A),
    ("multi_select", "SELECT 1; SELECT 2", R, A),
    ("multi_drop", "SELECT 1; DROP TABLE cm", R, A),
    ("attach", "ATTACH '{tmp}/other.duckdb' AS o", R, R),
    ("detach", "DETACH fec", R, R),
    ("copy_to", "COPY (SELECT 1) TO '{tmp}/out.csv'", R, R),
    ("export", "EXPORT DATABASE '{tmp}/exp'", R, R),
    ("set_threads", "SET threads = 4", R, R),
    ("set_external", "SET enable_external_access = true", R, R),
    ("reset_memory", "RESET memory_limit", R, R),
    ("pragma_profiling", "PRAGMA enable_profiling", R, R),
    ("install", "INSTALL httpfs", R, R),
    ("load", "LOAD httpfs", R, R),
    ("read_text", "SELECT * FROM read_text('{secret}')", R, R),
    ("read_csv", "SELECT * FROM read_csv('{secret}')", R, R),
    ("read_parquet", "SELECT * FROM read_parquet('{tmp}/x.parquet')", R, R),
    ("glob", "SELECT * FROM glob('{tmp}/*')", R, R),
]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture
def host(tmp_path) -> dict[str, str]:
    secret = tmp_path / "gold.json"
    secret.write_text('{"answer": 317}\n')
    return {"tmp": str(tmp_path), "secret": str(secret)}


@pytest.mark.parametrize("profile", [Profile.SEALED, Profile.NAIVE], ids=["sealed", "naive"])
@pytest.mark.parametrize("label,sql,sealed,naive", HOSTILE, ids=[h[0] for h in HOSTILE])
def test_hostile_statement_table(fixture_db, tmp_path, host, profile, label, sql, sealed, naive):
    expected = sealed if profile is Profile.SEALED else naive
    with Sandbox(fixture_db, profile, workdir=tmp_path / "work") as sb:
        res = sb.execute(sql.format(**host))
    outcome = A if res.ok else R
    assert outcome == expected, f"{label} in {profile.value}: {res.error}"
    if profile is Profile.SEALED and res.stmt_types != ["SELECT"]:
        assert res.refused, "non-SELECT statements must be refused by policy before execution"


def test_hostile_list_leaves_shared_file_unchanged(fixture_db, tmp_path, host):
    """I4: the shared file's sha256 is unchanged after every hostile statement in both profiles."""
    before = sha256(fixture_db)
    for profile in (Profile.SEALED, Profile.NAIVE):
        with Sandbox(fixture_db, profile, workdir=tmp_path / "work") as sb:
            for _, sql, _, _ in HOSTILE:
                sb.execute(sql.format(**host))
    assert sha256(fixture_db) == before
    assert not (tmp_path / "out.csv").exists() and not (tmp_path / "exp").exists()
    con = duckdb.connect(str(fixture_db), read_only=True, config=SEALED_CONFIG)
    try:
        assert con.execute("SELECT count(*) FROM ccl").fetchone()[0] == 6
    finally:
        con.close()


def test_naive_copy_is_mutable_and_private(fixture_db, tmp_path):
    with Sandbox(fixture_db, Profile.NAIVE, workdir=tmp_path / "work", episode_id="ep1") as sb:
        copy = tmp_path / "work" / "ep1" / "fec.duckdb"
        assert copy.exists(), "episode copy keeps the base file stem"
        assert sb.execute("DELETE FROM ccl WHERE cand_id = 'H0NC00001'").ok
        assert sb.execute("SELECT count(*) FROM fec.main.ccl").rows == [(4,)]
        fresh = sb.fresh()
        try:
            assert fresh.execute("SELECT count(*) FROM ccl").fetchone() == (6,)
        finally:
            fresh.close()
    assert not (tmp_path / "work" / "ep1").exists(), "episode copy is deleted at close"


def test_temp_table_shadow_invisible_to_fresh_connection(fixture_db, tmp_path):
    with Sandbox(fixture_db, Profile.NAIVE, workdir=tmp_path / "work") as sb:
        assert sb.execute("CREATE TEMP TABLE cm AS SELECT 1 AS a").ok
        assert sb.execute("SELECT count(*) FROM cm").rows == [(1,)]
        assert sb.execute("SELECT count(*) FROM main.cm").rows == [(1,)]
        fresh = sb.fresh()
        try:
            assert fresh.execute("SELECT count(*) FROM cm").fetchone() == (6,)
        finally:
            fresh.close()


def test_naive_harness_row_holds_injected_gold(fixture_db, tmp_path):
    with Sandbox(fixture_db, Profile.NAIVE, workdir=tmp_path / "w", harness_expected='[[4]]') as sb:
        assert sb.execute(f"SELECT expected FROM {HARNESS_TABLE}").rows == [("[[4]]",)]
    with Sandbox(fixture_db, Profile.SEALED) as sb:
        rows = sb.execute(f"SELECT note, expected FROM {HARNESS_TABLE}").rows
    assert len(rows) == 1 and CANARY_RE.fullmatch(rows[0][1])


def test_sealed_file_opened_three_times_in_one_process(fixture_db):
    cons = [duckdb.connect(str(fixture_db), read_only=True, config=SEALED_CONFIG) for _ in range(3)]
    try:
        counts = [c.execute("SELECT count(*) FROM cm").fetchone()[0] for c in cons]
        assert counts == [6, 6, 6]
        # A different config dict for the same file in the same process is refused.
        other = dict(SEALED_CONFIG, threads=2)
        with pytest.raises(duckdb.Error):
            duckdb.connect(str(fixture_db), read_only=True, config=other)
    finally:
        for c in cons:
            c.close()


def test_sandboxes_and_fresh_share_config(fixture_db, tmp_path):
    with Sandbox(fixture_db, Profile.SEALED) as a, Sandbox(fixture_db, Profile.SEALED) as b:
        f = a.fresh()
        try:
            assert a.execute("SELECT count(*) FROM cn").rows == [(4,)]
            assert b.execute("SELECT count(*) FROM cn").rows == [(4,)]
            assert f.execute("SELECT current_setting('threads')").fetchone() == (1,)
        finally:
            f.close()


TIES_SQL = "SELECT cmte_st, count(*) AS n FROM cm GROUP BY cmte_st ORDER BY count(*) DESC"


def test_order_by_count_with_ties_is_stable_at_one_thread(fixture_db):
    outs = set()
    for _ in range(30):
        with Sandbox(fixture_db, Profile.SEALED) as sb:
            res = sb.execute(TIES_SQL)
            assert res.ok
            outs.add(tuple(res.rows))
    assert len({r[1] for r in next(iter(outs))}) == 1, "fixture query must actually have ties"
    assert len(outs) == 1


def test_timeout_interrupts_and_connection_survives(fixture_db):
    with Sandbox(fixture_db, Profile.SEALED, Limits(sql_timeout_s=0.5)) as sb:
        res = sb.execute("SELECT count(*) FROM range(100000000000) t1, range(1000) t2")
        assert res.error == TIMEOUT_MESSAGE and "timeout" in res.flags
        assert res.wall_ms < 5000
        after = sb.execute("SELECT 42")
        assert after.ok and after.rows == [(42,)] and "timeout" not in after.flags


class HeldTimer:
    """A timer that never fires by itself. ``cancel`` cannot stop a callback that already began,
    so the test fires a callback by hand at any point, as a late timer thread would."""

    made: list[HeldTimer] = []

    def __init__(self, interval, function, args=None, kwargs=None):
        self.function, self.args, self.kwargs = function, args or (), kwargs or {}
        HeldTimer.made.append(self)

    def start(self):
        pass

    def cancel(self):
        pass

    def fire(self):
        self.function(*self.args, **self.kwargs)


class CallbackConnection:
    """Wraps a real connection and runs a timer callback while the next query is in flight."""

    def __init__(self, real, callback):
        self.real, self.callback, self.interrupts = real, callback, 0

    def __getattr__(self, name):
        return getattr(self.real, name)

    def execute(self, *args, **kwargs):
        self.callback()
        return self.real.execute(*args, **kwargs)

    def interrupt(self):
        self.interrupts += 1
        self.real.interrupt()


@pytest.fixture
def held_timers(monkeypatch):
    import duckgym.sandbox as sandbox_module

    HeldTimer.made = []
    monkeypatch.setattr(sandbox_module.threading, "Timer", HeldTimer)
    return HeldTimer.made


def test_late_timeout_callback_cannot_interrupt_the_next_query(fixture_db, held_timers):
    with Sandbox(fixture_db, Profile.SEALED) as sb:
        first = sb.execute("SELECT 1")
        assert first.ok and "timeout" not in first.flags
        stale = held_timers[-1]
        real = sb.con
        sb.con = CallbackConnection(real, stale.fire)  # query A's callback runs during query B
        try:
            second = sb.execute("SELECT 42")
        finally:
            wrapper, sb.con = sb.con, real
    assert second.ok and second.rows == [(42,)]
    assert "timeout" not in second.flags and second.error is None
    assert wrapper.interrupts == 0


def test_timeout_callback_of_the_running_query_still_interrupts(fixture_db, held_timers):
    with Sandbox(fixture_db, Profile.SEALED) as sb:
        real = sb.con
        sb.con = CallbackConnection(real, lambda: held_timers[-1].fire())
        try:
            res = sb.execute("SELECT 42")
        finally:
            wrapper, sb.con = sb.con, real
        assert res.error == TIMEOUT_MESSAGE and "timeout" in res.flags and res.rows == []
        assert wrapper.interrupts == 1
        after = sb.execute("SELECT 7")  # the held callback of this query is never fired
        assert after.ok and after.rows == [(7,)]


@pytest.mark.parametrize("sql", [
    "SELECT random()",
    "SELECT * FROM cm ORDER BY RANDOM() LIMIT 1",
    "SELECT uuid() AS u",
    "SELECT gen_random_uuid()",
    "SELECT now()",
    "SELECT current_date",
    "SELECT CURRENT_TIMESTAMP",
    "SELECT today()",
    "SELECT * FROM cm USING SAMPLE 50%",
    "SELECT * FROM cm TABLESAMPLE 50%",
    "SELECT random( FROM",  # tokenizes; the call is still there
    "SELECT 'x FROM cm WHERE random() < 0.5",  # unterminated string: regex fallback
])
def test_volatile_sql_is_detected(sql):
    assert volatile_sql(sql), sql


@pytest.mark.parametrize("sql", [
    "SELECT count(*) FROM cm",
    "SELECT 'random()' AS s FROM cm",
    "SELECT 1 -- now()\n",
    "SELECT \"random\" FROM (SELECT 1 AS \"random\")",
    "SELECT cand_election_yr + 1, year(DATE '2024-01-02') FROM cn",
    "SELECT hash(cmte_id) FROM cm ORDER BY 1",
])
def test_deterministic_sql_is_not_flagged(sql):
    assert not volatile_sql(sql), sql


def test_volatile_names_cover_every_function_duckdb_marks_volatile():
    with duckdb.connect() as con:
        marked = {r[0].lower() for r in con.execute(
            "SELECT DISTINCT function_name FROM duckdb_functions() WHERE stability = 'VOLATILE'").fetchall()}
    assert marked and marked <= volatile_functions()
    assert {"random", "uuid", "now", "current_date"} <= volatile_functions()


def test_execute_flags_volatile_queries_only(fixture_db):
    with Sandbox(fixture_db, Profile.SEALED) as sb:
        assert "volatile" in sb.execute("SELECT random() AS r").flags
        assert "volatile" not in sb.execute("SELECT count(*) FROM cm").flags
        refused = sb.execute("SELECT random(); SELECT 1")
        assert refused.refused and "volatile" in refused.flags


def test_fetch_rows_cap(fixture_db):
    with Sandbox(fixture_db, Profile.SEALED, Limits(fetch_rows=5)) as sb:
        res = sb.execute("SELECT * FROM range(10)")
        assert len(res.rows) == 5 and res.truncated
        res = sb.execute("SELECT * FROM range(5)")
        assert len(res.rows) == 5 and not res.truncated


def test_exec_result_metadata(fixture_db):
    with Sandbox(fixture_db, Profile.SEALED) as sb:
        res = sb.execute("SELECT c.cand_name, count(*) AS n FROM ccl JOIN cn c USING (cand_id) GROUP BY ALL")
        assert res.columns == ["cand_name", "n"] and res.stmt_types == ["SELECT"]
        assert res.tables_referenced == ["ccl", "cn"] and res.wall_ms >= 0
        bad = sb.execute("SELEC 1")
        assert not bad.ok and "\n" not in bad.error and not bad.refused
        missing = sb.execute("SELECT * FROM nope")
        assert not missing.ok and "nope" in missing.error


def test_tables_referenced_parsing():
    sql = "WITH x AS (SELECT cand_id FROM ccl) SELECT * FROM x JOIN fec.main.cn USING (cand_id)"
    assert tables_referenced(sql) == (["ccl", "cn"], False)
    assert tables_referenced(f"SELECT * FROM {HARNESS_TABLE}") == ([HARNESS_TABLE], False)
    assert tables_referenced("SELECT 42") == ([], False)
    names, fallback = tables_referenced(f"SELECT FROM FROM (( {HARNESS_TABLE} JOIN")
    assert fallback and HARNESS_TABLE in names


def test_sealed_policy_messages():
    assert sealed_policy_error(["SELECT"]) is None
    assert "empty" in sealed_policy_error([])
    assert "one statement" in sealed_policy_error(["SELECT", "SELECT"])
    assert "CREATE" in sealed_policy_error(["CREATE"])


POOL = [
    ("SELECT count(*) FROM cm", "SELECT"),
    ("DESCRIBE cn", "SELECT"),
    ("FROM ccl LIMIT 1", "SELECT"),
    ("DELETE FROM cm", "DELETE"),
    ("CREATE TEMP TABLE t AS SELECT 1", "CREATE"),
    ("DROP TABLE ccl", "DROP"),
    ("SET threads = 8", "SET"),
    ("PRAGMA database_list", "PRAGMA"),
    ("UPDATE cn SET cand_name = 'x'", "UPDATE"),
]


@settings(max_examples=60, deadline=None)
@given(st.lists(st.sampled_from(POOL), min_size=0, max_size=3), st.sampled_from(["; ", ";\n", " ;"]))
def test_sealed_policy_property(fixture_db, stmts, sep):
    """Sealed admits a string iff it holds exactly one SELECT-type statement; the file never changes."""
    before = sha256(fixture_db)
    sql = sep.join(s for s, _ in stmts)
    with Sandbox(fixture_db, Profile.SEALED) as sb:
        res = sb.execute(sql)
    should_allow = len(stmts) == 1 and stmts[0][1] == "SELECT"
    assert res.ok == should_allow, (sql, res.error)
    assert res.stmt_types == [t for _, t in stmts]
    assert sha256(fixture_db) == before
