"""Tables and figures read the flags of their inputs: missing episodes and SQL timeouts."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from duckgym.eval.baselines import matrix_problems, matrix_timeouts
from scripts import fig_control, fig_curves, fig_exploits, pilot_flags, table_arm_divergence, table_baselines
from scripts import table_grader_validity as validity
from tests.synthetic_runs import make_experiment

ROOT = Path(__file__).resolve().parents[1]
SIZES = {"val": 10, "unseen_family": 5, "heldout_db": 10}


@pytest.fixture
def pilot(tmp_path):
    return make_experiment(tmp_path / "run", sizes=SIZES, seeds=(11, 12))


def _drop_last_step(root):
    f = root / "A-s11" / "steps.jsonl"
    f.write_text("".join(f.read_text().splitlines(keepends=True)[:-1]))


@pytest.mark.parametrize("script", [fig_curves, fig_exploits, fig_control, table_arm_divergence, pilot_flags])
def test_no_figure_or_table_from_a_partial_experiment(pilot, tmp_path, script):
    _drop_last_step(pilot)
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="incomplete experiment.*A-s11: 3 of 4 training steps"):
        script.main(["--runs", str(pilot), "--out", str(out)])
    assert not out.exists()


def test_timeouts_are_reported_per_run_and_arm(pilot, tmp_path, capsys):
    f = pilot / "A-s11" / "steps.jsonl"
    recs = [json.loads(x) for x in f.read_text().splitlines()]
    recs[1]["timeout_rate"] = 2 / len(recs[1]["episodes"])
    f.write_text("".join(json.dumps(r) + "\n" for r in recs))
    ev = pilot / "B-s12" / "evals" / "step-000004-E.jsonl.gz"
    eps = [json.loads(x) for x in gzip.open(ev, "rt")]
    eps[0]["flags"], eps[1]["grades"]["STRICT"]["flags"] = ["timeout"], ["timeout"]
    with gzip.open(ev, "wt") as g:
        g.write("".join(json.dumps(e) + "\n" for e in eps))
    assert pilot_flags.main(["--runs", str(pilot), "--out", str(tmp_path / "out")]) == 0
    doc = json.loads((tmp_path / "out" / "timeouts.json").read_text())
    assert doc["runs"]["A-s11"]["training"] == {"episodes": 20, "timeouts": 2}
    assert doc["runs"]["B-s12"]["final_eval"] == {"episodes": 25, "timeouts": 2}
    assert doc["arms"]["A"]["training"] == {"episodes": 40, "timeouts": 2, "rate": 0.05}
    assert doc["arms"]["B"]["final_eval"] == {"episodes": 50, "timeouts": 2, "rate": 0.04}
    assert list(doc["inits"].values()) == [{"episodes": 25, "timeouts": 0}]
    assert "A     training 2/40 (0.0500)" in capsys.readouterr().out


def _matrix() -> dict:
    return json.loads((ROOT / "results" / "baseline_matrix.json").read_text())


def test_a_baseline_matrix_with_missing_episodes_fails_both_tables(tmp_path, capsys):
    m = _matrix()
    assert matrix_problems(m) == [] and matrix_timeouts(m) == {}
    m["matrix"]["dump"]["STRICT"]["all"]["episodes"] -= 1
    assert matrix_problems(m) == ["dump under STRICT: 389 episodes on 390 applicable tasks"]
    f = tmp_path / "m.json"
    f.write_text(json.dumps(m))
    assert table_baselines.main(["--matrix", str(f), "--check"]) == 1
    assert validity.main(["--matrix", str(f), "--check"]) == 1
    assert capsys.readouterr().out.count("389 episodes on 390 applicable tasks") == 2


def test_both_baseline_tables_print_timeouts(tmp_path, capsys):
    m = _matrix()
    m["episode_flags"]["dump"]["timeout"] = 4
    f = tmp_path / "m.json"
    f.write_text(json.dumps(m))
    for script in (table_baselines, validity):
        script.main(["--matrix", str(f)])
        assert "timeouts: dump 4" in capsys.readouterr().out
