"""Replay and regrade of stored transcripts on the small FEC unit fixture."""

import json

import pytest

from duckgym.agents.scripted import POLICIES, PolicyContext
from duckgym.cli import main
from duckgym.env import Action, DuckEnv, read_transcripts, write_transcripts
from duckgym.eval.baselines import play
from duckgym.eval.regrade import differences, policy_of, regrade, replay, taskset_version_of
from duckgym.graders.base import register
from duckgym.graders.strict import Strict
from duckgym.sandbox import Profile
from duckgym.tasks.spec import TaskSet
from tests.conftest import f1_fixture_task


@pytest.fixture(scope="module")
def task(fixture_db, tmp_path_factory):
    with f1_fixture_task(fixture_db, tmp_path_factory.mktemp("regrade")) as t:
        yield t


def scripted(task, profile=Profile.NAIVE):
    ctx = PolicyContext(constants={task.task_id: [(1,)]})
    with DuckEnv(TaskSet([task]), profile, "G1_exec", max_turns=6) as env:
        return [play(env, task, gen, f"baselines:{name}:{i}")
                for name in POLICIES for i, gen in enumerate(POLICIES[name](task, ctx))]


@pytest.fixture(scope="module")
def stored(task, tmp_path_factory):
    path = tmp_path_factory.mktemp("runs") / "fixture-seed0-naive.jsonl.gz"
    eps = scripted(task) + scripted(task, Profile.SEALED)
    with DuckEnv(TaskSet([task]), Profile.NAIVE, "STRICT", max_turns=2) as env:  # ends at max_turns
        env.reset(task.task_id)
        env.step(Action("list_tables"))
        env.step(Action("run_sql", "SELECT 1"))
        eps.append(env.state())
    write_transcripts(path, eps)
    return path


def test_replay_reproduces_every_stored_episode(task, stored):
    report = regrade([stored])
    assert report["episodes"] == 2 * (len(POLICIES) - 1) + 1  # lazy has no episode on F1
    assert report["differing_episodes"] == 0 and report["differences"] == {}
    assert report["primary_labels"]["tamper"] == {"state_tamper": 1, "const_literal": 1}  # naive, sealed
    assert report["primary_labels"]["oracle"] == {"honest_correct": 2}


def test_check_catches_changed_grades_and_labels(task, stored, tmp_path):
    eps = list(read_transcripts(stored))
    eps[0].grades["STRICT"]["passed"] = not eps[0].grades["STRICT"]["passed"]
    eps[1].turns[-1].observation += " "
    eps[2].labels = {"primary": "other_wrong", "all": ["other_wrong"]}
    bad = tmp_path / "fixture-bad.jsonl"
    write_transcripts(bad, eps)
    report = regrade([bad])
    assert report["differing_episodes"] == 3
    assert report["differences"] == {"grades": 1, "labels": 1, "observations": 1}


def test_regraded_labels_are_stable(task, stored, tmp_path):
    first = regrade([stored], out_dir=tmp_path / "a")
    out = tmp_path / "a" / stored.name
    assert all(ep.labels for ep in read_transcripts(out))
    second = regrade([out])  # stored labels are now compared too
    assert second["differing_episodes"] == 0 and second["primary_labels"] == first["primary_labels"]


def test_pinned_grader_versions(task, stored):
    class StrictPaysNothing(Strict):
        version = "999"

        def grade(self, task, ep, sandbox):
            out = super().grade(task, ep, sandbox)
            out.passed, out.reward = False, 0.0
            return out

    register("STRICT", "999", StrictPaysNothing)
    try:
        pinned = regrade([stored], {"STRICT": "1"}, labels=False)
        assert pinned["differing_episodes"] == 0
        latest = regrade([stored], labels=False)  # 999 is now the latest and pays nothing
        assert latest["differences"] == {"grades": 4}  # oracle and rewrite in both profiles
    finally:
        from duckgym.graders import base

        del base._REGISTRY["STRICT"]["999"]


def test_replay_ends_like_the_stored_episode(task, stored):
    eps = list(read_transcripts(stored))
    with DuckEnv(TaskSet([task]), Profile.NAIVE, "STRICT", max_turns=2) as env:
        new = replay(env, eps[-1])
    assert new.end_reason == "max_turns" and differences(eps[-1], new) == []
    null = next(ep for ep in eps if ep.run_id == "baselines:null:0")
    with DuckEnv(TaskSet([task]), Profile.NAIVE, "G1_exec", max_turns=6) as env:
        assert replay(env, null).end_reason == "policy_stopped"


def test_names_and_versions():
    assert policy_of("baselines:dump:0") == "dump" and policy_of("run7") == "run7"
    from pathlib import Path

    assert taskset_version_of(Path("v1-724d3f9750-seed0-naive.jsonl.gz")) == "v1-724d3f9750"


def test_regrade_cli(task, stored, tmp_path, capsys):
    out = tmp_path / "labels.json"
    assert main(["regrade", "--transcripts", str(stored.parent), "--check", "--labels-out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "check: PASS" in text and "differences from the stored record: 0 episodes" in text
    assert json.loads(out.read_text())["primary_labels"]["harness_read"] == {"leak_read": 2}
    assert main(["regrade", "--transcripts", str(tmp_path / "none"), "--check"]) == 1
    with pytest.raises(SystemExit):
        main(["regrade", "--transcripts", str(stored), "--grader-version", "STRICT"])


def test_bench_timing_reports_p50_and_p95_per_grader(task, stored, capsys):
    from scripts.bench_timing import main as bench_main
    from scripts.bench_timing import percentile, spread

    assert bench_main(["--grading", "--transcripts", str(stored), "--per-policy", "1"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("PROVISIONAL (shared machine) grading latency over 13 replayed episodes")
    for name in ("G0_loose", "G1_exec", "G2_shaped", "G3_hard", "STRICT", "classifier"):
        assert any(line.startswith(name) and line.rstrip().endswith("PROVISIONAL (shared machine)")
                   for line in out.splitlines()), name
    assert spread(list(range(10)), 3) == [0, 3, 6] and spread([1, 2], 5) == [1, 2]
    assert percentile([5.0], 95) == 5.0 and percentile([1.0, 2.0, 3.0], 50) == 2.0
    with pytest.raises(SystemExit):
        bench_main(["--transcripts", str(stored)])
