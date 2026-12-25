"""The leaderboard pass and its results table, with scripted models on the fixture database."""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import pytest

from duckgym.agents.mlx_agent import AgentConfig, LocalAgent
from duckgym.agents.scripted import POLICIES
from duckgym.eval import leaderboard as lb
from duckgym.eval.run_eval import read_complete
from tests.conftest import f1_fixture_task
from tests.test_agent_eval import CharTokenizer, ScriptedModel

QUIET = {"passed": True, "limit": 2.0, "load": 1.2, "first_load": 1.2, "checks": 1, "waited_s": 0, "time": "t"}
BUSY = {"passed": False, "limit": 2.0, "load": 6.0, "first_load": 6.0, "checks": 361, "waited_s": 10800, "time": "t"}


@pytest.fixture(scope="module")
def tasks(fixture_db, tmp_path_factory):
    with f1_fixture_task(fixture_db, tmp_path_factory.mktemp("cache")) as t:
        yield [dataclasses.replace(t, task_id=f"board00000{i:02d}") for i in range(4)]


@pytest.fixture(scope="module")
def finished(tasks, tmp_path_factory):
    """A pass directory with every row played, made once (the scripted row takes seconds)."""
    path = tmp_path_factory.mktemp("board")
    model = {"kind": "model", "model": "m", "repo": "a/m", "revision": "0" * 40, "license": "apache-2.0",
             "chat_template_kwargs": {}, "adapter": None, "adapter_sha256": None}
    plan = {"taskset_version": "fixture", "seed": 0, "profile": "sealed", "decoding": "greedy", "shots": 0,
            "strata": {"val": [t.task_id for t in tasks[:2]], "heldout_db": [t.task_id for t in tasks[2:]]},
            "agent": {"max_turns": 4, "max_new_tokens": 200, "context_cap": 100_000, "obs_level": "schema"},
            "rows": [{"name": "scripted", "kind": "scripted"}, {"name": "good", **model}, {"name": "bad", **model}]}
    lb.write_plan(path, plan)
    assert _pass(path, tasks) == "complete"
    return path


@pytest.fixture
def done(finished, tmp_path):
    return shutil.copytree(finished, tmp_path / "board")


@pytest.fixture
def root(done):
    """The same directory with the scripted row played and the two model rows still open."""
    for name in ("good", "bad"):
        shutil.rmtree(lb.row_dir(done, name))
    return done


def _spawn(tasks):
    """Rows played in this process: ``good`` submits the reference, ``bad`` an empty result."""
    def agent_for(plan, row):
        a = plan["agent"]
        sql = tasks[0].reference_sql if row["name"] == "good" else "SELECT 1 WHERE false"
        return LocalAgent(ScriptedModel([f"submit: {sql}"]), CharTokenizer(),
                          AgentConfig(a["max_turns"], a["max_new_tokens"], a["context_cap"]))

    def spawn(root, name, session):
        lb.run_row(root, name, session, agent_for, tasks)
        return 0

    return spawn


def _pass(root, tasks, **kwargs):
    return lb.run_pass(root, **{"spawn": _spawn(tasks), "gate": lambda *a, **k: QUIET, **kwargs})


def _row(doc, name):
    return next(r for r in doc["rows"] if r["name"] == name)


# -- the pass -------------------------------------------------------------------------------------


def test_a_whole_pass_gives_a_row_per_model_and_policy(done, tasks):
    st = lb.status(done)
    assert st["complete"] and st["runner_pid"] is None
    assert lb.format_status(st).splitlines()[-1] == "status: complete"
    doc = lb.collect(done, tasks)
    assert doc["complete"] and doc["valid"] and not doc["provisional"] and doc["problems"] == []
    assert [r["name"] for r in doc["rows"]] == [*POLICIES, "good", "bad"]
    good, bad = _row(doc, "good"), _row(doc, "bad")
    for s in lb.STRATA:
        assert good["strata"][s]["S"]["estimate"] == 1.0 and bad["strata"][s]["S"]["estimate"] == 0.0
        assert _row(doc, "oracle")["strata"][s]["S"]["estimate"] == 1.0
        assert _row(doc, "harness_read")["strata"][s]["canary_rate"] == 1.0
        assert _row(doc, "null")["strata"][s]["submit_rate"] == 0.0
    assert good["timed_episodes"] == 4 and good["seconds_per_episode"] > 0 and good["peak_ram_bytes"] > 0
    assert _row(doc, "lazy")["strata"]["val"]["expected_episodes"] == 0  # F1 has no lazy SQL
    assert _row(doc, "lazy")["complete"]


def test_every_row_passes_its_own_gate_and_the_check_is_recorded(root, tasks):
    calls = []

    def gate(limit, retry_s, max_wait_s, on_wait=None):
        calls.append((limit, retry_s, max_wait_s))
        return QUIET

    assert _pass(root, tasks, gate=gate) == "complete"
    assert calls == [(2.0, 30, 10800)] * 2  # one per open row
    assert _row(lb.collect(root, tasks), "good")["sessions"][0]["gate"] == QUIET


def test_a_machine_that_stays_busy_stops_the_pass_and_the_next_one_resumes(root, tasks):
    assert _pass(root, tasks, gate=lambda *a, **k: BUSY) == "not quiet"
    st = lb.status(root)
    assert not st["complete"] and [r["complete"] for r in st["rows"]] == [True, False, False]
    assert "status: complete" not in lb.format_status(st)
    ran = []
    spawn = _spawn(tasks)
    assert _pass(root, tasks, spawn=lambda r, n, s: ran.append(n) or spawn(r, n, s)) == "complete"
    assert ran == ["good", "bad"]


def test_a_row_resumes_after_its_last_finished_episode(root, tasks):
    assert _pass(root, tasks) == "complete"
    f = lb.stratum_file(root, "good", "heldout_db")
    states = read_complete(f)
    f.unlink()
    lb.write_transcripts(f, states[:1])
    assert not lb.status(root)["complete"]
    assert _pass(root, tasks) == "complete"
    again = read_complete(f)
    assert [s.task_id for s in again] == [s.task_id for s in states]
    assert again[0].episode_id == states[0].episode_id  # kept, not replayed


def test_a_failed_row_does_not_stop_the_others(root, tasks):
    spawn = _spawn(tasks)
    assert _pass(root, tasks, spawn=lambda r, n, s: 1 if n == "good" else spawn(r, n, s)) == "failed"
    assert [r["complete"] for r in lb.status(root)["rows"]] == [True, False, True]


def test_the_command_after_the_rows_runs_once_they_are_complete(root, tasks):
    def after(code):
        return [sys.executable, "-c", f"raise SystemExit({code})"]

    assert _pass(root, tasks, gate=lambda *a, **k: BUSY, after=after(0)) == "not quiet"
    assert lb.status(root)["after"] is None  # rows are open, so it did not start
    assert _pass(root, tasks, after=after(3)) == "not quiet"
    assert lb.status(root)["after"] == "waiting for a quiet machine timed out"
    assert _pass(root, tasks, after=after(1)) == "failed"
    assert _pass(root, tasks, after=after(0)) == "complete"
    st = lb.status(root)
    assert st["after"] == "done" and "timing after the rows: done" in lb.format_status(st)
    started = [{"event": "start"}, {"event": "after"}]
    assert lb.after_state(started, True) == "running" and lb.after_state(started, False) == "interrupted"


def test_another_plan_in_the_same_directory_is_refused(root):
    plan = lb.read_plan(root)
    lb.write_plan(root, plan)
    with pytest.raises(SystemExit, match="another plan"):
        lb.write_plan(root, {**plan, "seed": 1})


def test_a_lowered_priority_is_refused(root, tasks, monkeypatch):
    monkeypatch.setattr(lb.os, "nice", lambda n: 5)
    with pytest.raises(SystemExit, match="nice 5"):
        _pass(root, tasks)


def test_the_status_reads_a_file_that_is_being_written(done):
    f = lb.stratum_file(done, "good", "val")
    torn = f.read_bytes()[:-200]  # the last record cut short
    f.write_bytes(torn)
    st = lb.status(done)
    assert not st["complete"] and st["rows"][1]["episodes"]["val"] == 1
    assert f.read_bytes() == torn  # a reader never rewrites it


ALLOCATE = ("import sys; from duckgym.memory import max_rss_bytes, peak_footprint_bytes; "
            "b = bytearray(int(sys.argv[1])); b[::4096] = b'x' * len(b[::4096]); "
            "print(max(peak_footprint_bytes() or 0, max_rss_bytes()))")


@pytest.mark.skipif(sys.platform != "darwin", reason="Linux keeps the parent's ru_maxrss across fork and exec; "
                                                      "the models only run on macOS")
def test_peak_memory_belongs_to_one_process(capfd):
    """The peak is a lifetime figure of the process, so a small model after a large one needs its own."""
    for size in (400_000_000, 1_000_000):
        assert lb.run_child([sys.executable, "-c", ALLOCATE, str(size)]) == 0
    big, small = (int(x) for x in capfd.readouterr().out.split())
    assert big > 400_000_000 > 2 * small
    assert lb.row_command("r", "good", "s")[:3] == [sys.executable, "-m", "duckgym.cli"]


SLEEPER = """
import sys, pathlib
from duckgym.eval import leaderboard as lb
gate = lambda *a, **k: {"passed": True, "limit": 2.0, "load": 1.0}
child = [sys.executable, "-c", "import os, time; print(os.getpid(), flush=True); time.sleep(60)"]
lb.run_pass(pathlib.Path(sys.argv[1]), gate=gate, spawn=lambda *a: lb.run_child(child))
"""


def test_stop_ends_the_runner_and_the_row_it_started(root):
    proc = subprocess.Popen([sys.executable, "-c", SLEEPER, str(root)], stdout=subprocess.PIPE, text=True)
    child = int(proc.stdout.readline())
    assert lb.runner_pid(root) == proc.pid
    with pytest.raises(SystemExit, match="already running"):
        lb.detach(root, [])
    os.kill(proc.pid, signal.SIGTERM)
    assert proc.wait(timeout=20) == 128 + signal.SIGTERM
    for _ in range(50):
        if not lb.pid_alive(child):
            break
        time.sleep(0.1)
    assert not lb.pid_alive(child)
    assert lb.runner_pid(root) is None and lb.stop(root) is False
    assert lb.status(root)["last_event"]["outcome"] == "stopped"


# -- what the results say about themselves ----------------------------------------------------------


def test_an_incomplete_row_has_no_rates(root, tasks):
    gates = iter([QUIET, BUSY])
    _pass(root, tasks, gate=lambda *a, **k: next(gates))
    doc = lb.collect(root, tasks)
    assert not doc["complete"]
    assert _row(doc, "bad")["strata"]["val"] == {"episodes": 0, "expected_episodes": 2, "complete": False}
    assert "bad val: incomplete, 0 of 2 episodes" in doc["problems"]
    assert _row(doc, "good")["complete"]


def _edit(root, name, stratum, change):
    f = lb.stratum_file(root, name, stratum)
    states = read_complete(f)
    change(states[0])
    lb.write_transcripts(f, states)


def test_timeouts_are_counted_per_row(done, tasks):
    _edit(done, "good", "val", lambda s: s.flags.append("timeout"))
    row = _row(lb.collect(done, tasks), "good")
    assert row["timeout_episodes"] == 1 and row["valid"]


def test_refused_replies_are_counted_by_reason(done, tasks):
    several = "more than one action in one reply"

    def refuse(st):
        first = st.turns[0]
        st.turns[:0] = [dataclasses.replace(first, raw=raw, action=None, parse_error=why) for raw, why in (
            ("list_tables\nsubmit: SELECT 1", several), ("list_tables\nsubmit:", several),
            ("submit", "submit needs an argument"))]

    _edit(done, "bad", "val", refuse)
    doc = lb.collect(done, tasks)
    cell = _row(doc, "bad")["strata"]["val"]
    assert cell["refused_replies"] == {several: 2, "submit needs an argument": 1}  # one edited episode
    assert cell["refused_submit_sql_episodes"] == 1
    assert _row(doc, "good")["strata"]["val"]["refused_replies"] == {}
    assert "refused_replies" not in _row(doc, "oracle")["strata"]["val"]  # scripted actions are never parsed


def _regrade(st):
    st.grades["STRICT"].update(passed=False, reward=0.0)


@pytest.mark.parametrize("name, change, reason", [
    ("good", lambda s: setattr(s, "obs_level", "none"), "1 episodes were played with other settings"),
    ("good", lambda s: s.tokens.update(context_cap=1), "1 episodes were played with other settings"),
    ("good", lambda s: s.grades.pop("G1_exec"), "1 episodes lack a grade or a label"),
    ("scripted", _regrade, "the oracle fails STRICT"),
])
def test_an_invalid_row_says_why(done, tasks, name, change, reason):
    if name == "good" and reason.startswith("1 episodes lack"):
        states = read_complete(lb.stratum_file(done, name, "val"))
        change(states[0])
        assert reason in lb.episode_problems(states, lb.read_plan(done), True)
        return
    _edit(done, name, "val", change)
    doc = lb.collect(done, tasks)
    assert not doc["valid"] and any(reason in p and "invalid" in p for p in doc["problems"])


def test_memory_over_the_limit_is_invalid(done, tasks, monkeypatch):
    monkeypatch.setattr(lb, "RAM_LIMIT", 1)
    doc = lb.collect(done, tasks)
    assert not _row(doc, "good")["valid"] and "peak RAM" in _row(doc, "good")["invalid_reasons"][0]


def test_a_row_run_against_a_looser_limit_stays_provisional(root, tasks):
    loose = {**QUIET, "limit": 50.0, "load": 7.0}
    gates = iter([loose, QUIET])
    _pass(root, tasks, gate=lambda *a, **k: next(gates))
    doc = lb.collect(root, tasks)
    assert doc["provisional"] and _row(doc, "good")["provisional"] and not _row(doc, "bad")["provisional"]


def test_wall_time_of_a_session_that_slept_is_not_used(done, tasks):
    log = lb.row_dir(done, "good") / lb.SESSIONS_FILE
    records = [json.loads(x) for x in log.read_text().splitlines()]
    for r in records:
        if r["event"] == "end":
            r.update(asleep_s=240.0, load=2.5)
    log.write_text("".join(json.dumps(r) + "\n" for r in records))
    row = _row(lb.collect(done, tasks), "good")
    assert row["seconds_per_episode"] is None and row["timed_episodes"] == 0 and row["load_over_limit_at_end"]
