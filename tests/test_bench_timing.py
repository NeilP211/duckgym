"""scripts/bench_timing.py: report files, the quiet check and the PROVISIONAL label, with fake benchmarks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_timing as bt  # noqa: E402

GRADING = {"episodes": 20, "timeout_episodes": 0, "graders": {"STRICT": {"n": 20, "p50_ms": 1.0, "p95_ms": 2.0}}}
TRAIN = {"steps": 3, "steps_done": 3, "complete": True, "timeout_episodes": 0, "seconds": {"total": {"mean": 9.0}}}


def _gate(passed: bool, load: float = 1.3, limit: float = 2.0) -> dict:
    return {"passed": passed, "limit": limit, "load": load, "first_load": load, "checks": 1, "waited_s": 0, "time": "t"}


@pytest.fixture
def bench(monkeypatch, tmp_path):
    """Fake benchmarks run in this process; ``ran`` lists them. Children of --all are calls of ``main``."""
    ran = []

    def fake(name, report):
        def run(args, label):
            ran.append(name)
            return dict(report)
        return run

    monkeypatch.setattr(bt, "BLOCKS", {"grading": fake("grading", GRADING), "train": fake("train", TRAIN)})
    monkeypatch.setattr(bt, "wait_for_quiet", lambda *a, **k: _gate(True))
    monkeypatch.setattr(bt, "run_child", lambda cmd: bt.main(list(cmd[2:])))
    return ran, tmp_path / "timing.json"


def _blocks(out: Path) -> dict:
    return json.loads(out.read_text())["blocks"]


def test_train_and_grading_into_one_file_keep_both_reports(bench):
    ran, out = bench
    assert bt.main(["--train", "--grading", "--out", str(out)]) == 0
    assert ran == ["grading", "train"]
    assert _blocks(out)["train"]["seconds"] == TRAIN["seconds"]
    assert _blocks(out)["grading"]["graders"] == GRADING["graders"]


def test_without_the_quiet_check_every_number_is_provisional(bench, capsys):
    _, out = bench
    assert bt.main(["--grading", "--out", str(out)]) == 0
    block = _blocks(out)["grading"]
    assert block["provisional"] is True and block["gate"] is None and block["load_average_at_start"] >= 0
    with pytest.raises(SystemExit):  # the bare statement that dropped the label is gone
        bt.main(["--grading", "--quiet-machine"])


def test_a_recorded_passing_check_drops_the_label(bench):
    _, out = bench
    assert bt.main(["--all", "--quiet-check", "--out", str(out)]) == 0
    assert [b["provisional"] for b in _blocks(out).values()] == [False, False]
    assert _blocks(out)["train"]["gate"] == _gate(True)


def test_all_behind_the_quiet_check_reports_to_the_results_file_by_default(bench, monkeypatch):
    ran, out = bench
    monkeypatch.setattr(bt, "TIMING_JSON", out)
    assert bt.main(["--all"]) == 0 and not out.exists()  # a provisional run stores nothing unasked
    assert bt.main(["--all", "--quiet-check"]) == 0
    assert sorted(_blocks(out)) == ["grading", "train"]
    assert bt.main(["--all", "--quiet-check"]) == 0  # both are measured: nothing runs again
    assert ran == ["grading", "train"] * 2


def test_a_looser_limit_keeps_the_label(bench, monkeypatch):
    _, out = bench
    monkeypatch.setattr(bt, "wait_for_quiet", lambda limit, *a, **k: _gate(True, load=7.0, limit=limit))
    assert bt.main(["--grading", "--quiet-check", "--load-limit", "50", "--out", str(out)]) == 0
    assert _blocks(out)["grading"]["provisional"] is True


def test_a_busy_machine_stops_with_the_finished_blocks_kept_and_resumes(bench, monkeypatch):
    ran, out = bench
    gates = iter([_gate(True), _gate(False, load=6.0)])
    monkeypatch.setattr(bt, "wait_for_quiet", lambda *a, **k: next(gates))
    assert bt.main(["--all", "--quiet-check", "--out", str(out)]) == 3
    assert ran == ["grading"] and list(_blocks(out)) == ["grading"]
    monkeypatch.setattr(bt, "wait_for_quiet", lambda *a, **k: _gate(True))
    assert bt.main(["--all", "--quiet-check", "--out", str(out)]) == 0
    assert ran == ["grading", "train"]


def test_a_provisional_block_is_measured_again(bench):
    ran, out = bench
    assert bt.main(["--all", "--out", str(out)]) == 0
    assert bt.main(["--all", "--quiet-check", "--out", str(out)]) == 0
    assert ran == ["grading", "train"] * 2 and not _blocks(out)["grading"]["provisional"]


def test_an_unfinished_benchmark_is_not_reported(bench, monkeypatch, capsys):
    _, out = bench
    short = {**TRAIN, "steps_done": 2, "complete": False}
    monkeypatch.setitem(bt.BLOCKS, "train", lambda args, label: short)
    assert bt.main(["--train", "--quiet-check", "--out", str(out)]) == 1
    assert not out.exists() and "INCOMPLETE" in capsys.readouterr().out


def test_memory_over_the_limit_is_marked_invalid(bench, monkeypatch, capsys):
    _, out = bench
    monkeypatch.setitem(bt.BLOCKS, "train", lambda args, label: {**TRAIN, "peak_ram_bytes": 4_700_000_000})
    assert bt.main(["--train", "--quiet-check", "--out", str(out)]) == 1
    assert _blocks(out)["train"]["valid"] is False and "INVALID" in capsys.readouterr().out


def test_a_machine_that_slept_keeps_the_label(bench, monkeypatch):
    _, out = bench
    monkeypatch.setattr(bt.SleepWatch, "asleep_s", lambda self: 90.0)
    assert bt.main(["--grading", "--quiet-check", "--out", str(out)]) == 0
    assert _blocks(out)["grading"]["provisional"] is True and _blocks(out)["grading"]["asleep_s"] == 90.0


def test_train_accepts_an_experiment_config():
    cfg = bt.train_config(ROOT / "configs" / "pilot.toml")
    assert (cfg.train.tasks_per_step, cfg.train.group_size, cfg.agent.obs_level) == (4, 6, "tables")
    assert bt.train_config(ROOT / "configs" / "smoke.toml").name == "smoke"
