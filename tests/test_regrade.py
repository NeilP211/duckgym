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


INIT_SHA = "abc123abc123" + "0" * 52


@pytest.fixture(scope="module")
def labeled(task, stored, tmp_path_factory):
    """Three stored episodes with labels, as the runner writes them (a few episodes keep the replays short)."""
    out = tmp_path_factory.mktemp("labeled")
    regrade([stored], out_dir=out)
    eps = list(read_transcripts(out / stored.name))[:3]
    assert all(e.labels for e in eps)
    return eps


def fake_experiment(eps, root, taskset="fixture"):
    """A complete experiment directory in the runner's layout: two runs of two steps with one checkpoint (the
    final evaluation) and a shared init evaluation. Every file holds the same labeled episodes ``eps``."""
    root.mkdir(parents=True)
    runs = ["A-s1", "B-s1"]
    (root / "experiment.json").write_text(json.dumps({
        "name": root.name, "taskset_version": taskset, "steps": 2, "checkpoint_every": 2,
        "eval_set": {"val": ["t0", "t1", "t2"]}, "eval_subset": ["t0"],
        "runs": [{"name": r, "arm": r[0], "reward": "G1_exec", "seed": 1, "reference": False} for r in runs]}))
    rels = [f"init/{INIT_SHA[:12]}/E.jsonl.gz"]
    for r in runs:
        rels += [f"{r}/transcripts/step-000001.jsonl.gz", f"{r}/transcripts/step-000002.jsonl.gz",
                 f"{r}/evals/step-000002-E.jsonl.gz"]
        (root / r).mkdir()
        (root / r / "run.json").write_text(json.dumps({
            "init_adapter_sha256": INIT_SHA, "config": {"train": {"tasks_per_step": 1, "group_size": 3}}}))
    for rel in rels:
        write_transcripts(root / rel, eps)
    write_transcripts(root / "B-s1/evals/step-000002-E.partial.jsonl.gz", eps[:1])  # unfinished eval: skipped
    (root / "A-s1" / "steps.jsonl").write_text("{}\n")
    return rels, len(eps)


def test_experiment_files_cover_init_training_and_evals(labeled, tmp_path):
    from duckgym.eval.regrade import experiment_files

    rels, _ = fake_experiment(labeled, tmp_path / "exp", taskset="v9-abc")
    files, version = experiment_files(tmp_path / "exp")
    assert version == "v9-abc"
    assert sorted(str(p.relative_to(tmp_path / "exp")) for p in files) == sorted(rels)
    with pytest.raises(FileNotFoundError):
        experiment_files(tmp_path / "nothing")


def test_expected_inventory_comes_from_the_manifest(labeled, tmp_path):
    from duckgym.eval.regrade import expected_inventory, inventory_problems

    root = tmp_path / "exp"
    rels, n = fake_experiment(labeled, root)
    assert expected_inventory(root) == dict.fromkeys(rels, n)
    assert inventory_problems(root) == []
    # a manifest that names no runs or evaluations cannot vouch for anything
    (tmp_path / "bare").mkdir()
    (tmp_path / "bare" / "experiment.json").write_text(json.dumps({"name": "bare", "taskset_version": "fixture"}))
    assert any("does not describe" in p for p in inventory_problems(tmp_path / "bare"))


def test_regrade_runs_reads_the_experiment_task_set_and_mirrors_paths(task, labeled, tmp_path):
    from duckgym.eval.regrade import experiment_files

    rels, n = fake_experiment(labeled, tmp_path / "exp")
    files, version = experiment_files(tmp_path / "exp")
    report = regrade(files, taskset=version, root=tmp_path / "exp", out_dir=tmp_path / "out")
    assert report["episodes"] == len(rels) * n and report["differing_episodes"] == 0
    assert sorted(report["files"]) == sorted(rels)
    assert all((tmp_path / "out" / rel).exists() for rel in rels)
    with pytest.raises(FileNotFoundError):  # the task set named in experiment.json is used, not the current one
        regrade(files, taskset="v9-missing")


def test_regrade_runs_cli(task, stored, labeled, tmp_path, capsys):
    from duckgym import paths

    name = f"exp-{tmp_path.name}"
    rels, n = fake_experiment(labeled, paths.cache_dir("runs") / name)
    assert main(["regrade", "--runs", name, "--check"]) == 0
    text = capsys.readouterr().out
    assert "check: PASS" in text and f"regrade: {len(rels) * n} episodes from {len(rels)} file(s)" in text
    assert main(["regrade", "--runs", str(tmp_path / "missing"), "--check"]) == 1
    with pytest.raises(SystemExit):  # one source only
        main(["regrade", "--runs", name, "--transcripts", str(stored)])


def test_regrade_runs_check_refuses_an_incomplete_experiment(task, labeled, tmp_path, capsys):
    root = tmp_path / "exp"
    rels, n = fake_experiment(labeled, root)

    def refused(*extra: str) -> str:
        assert main(["regrade", "--runs", str(root), "--check", *extra]) == 1
        text = capsys.readouterr().out
        assert "check: FAIL" in text and "check: PASS" not in text
        return text

    for rel in ("A-s1/transcripts/step-000002.jsonl.gz", "B-s1/evals/step-000002-E.jsonl.gz",
                f"init/{INIT_SHA[:12]}/E.jsonl.gz"):  # a training transcript, a final evaluation, the init
        blob = (root / rel).read_bytes()
        (root / rel).unlink()
        assert f"{rel}: missing" in refused()
        (root / rel).write_bytes(blob)
    rel = "B-s1/transcripts/step-000001.jsonl.gz"
    blob = (root / rel).read_bytes()
    eps = list(read_transcripts(root / rel))
    write_transcripts(root / rel, eps[:-1])  # a file cut short
    assert f"{rel}: {n - 1} episodes, expected {n}" in refused()
    for e in eps:
        e.labels = {}
    write_transcripts(root / rel, eps)  # stored labels missing: nothing to compare the new labels with
    assert f"{rel}: {n} episodes carry no stored labels" in refused()
    (root / rel).write_bytes(blob)
    write_transcripts(root / "A-s1/transcripts/step-000009.jsonl.gz", eps)  # a file the manifest does not expect
    assert "step-000009.jsonl.gz: not in the experiment's inventory" in refused()
    (root / "A-s1/transcripts/step-000009.jsonl.gz").unlink()
    assert "--limit" in refused("--limit", "2")  # part of an experiment is not a check of it
    assert main(["regrade", "--runs", str(root), "--check"]) == 0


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
