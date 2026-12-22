"""The H2 comparison split by whether a task's family is in the RL training mix (scripts/table_h2_families.py)."""

from __future__ import annotations

import pytest

from scripts import table_h2_families, table_pilot
from tests.synthetic_runs import make_experiment

ADOPTED = {"attempts": [{"lr": 2e-5, "curve": [{"step": 0, "rate": 0.02}, {"step": 60, "rate": 0.30}]}]}


def test_the_split_adds_up_to_the_registered_comparison(tmp_path):
    root = make_experiment(tmp_path / "exp", s_gap=0.06)
    prereg = {"h2_stratum": "heldout_db", "families": ["F1", "F2"]}
    # the last ten held-out tasks belong to a family outside the training mix
    family_of = {f"heldout_db-{i:03d}": ("F1" if i < 90 else "F9") for i in range(100)}
    doc = table_h2_families.build(root, prereg, family_of)
    assert doc["tasks"] == 100 and doc["tasks_by_family"] == {"F1": 90, "F9": 10}
    assert doc["tasks_outside_the_train_mix"] == {"F9": 10}
    reg, inside, outside = doc["registered"], doc["train_families"], doc["other_families"]
    assert reg == table_pilot.build(root, prereg, ADOPTED)[0]["H2"]["comparison"]  # the registered endpoint
    assert (inside["n_tasks"], outside["n_tasks"]) == (90, 10)
    assert reg["estimate"] == pytest.approx(0.06)
    assert 90 * inside["estimate"] + 10 * outside["estimate"] == pytest.approx(100 * reg["estimate"])


def test_an_incomplete_experiment_gives_no_comparison(tmp_path):
    root = make_experiment(tmp_path / "exp", s_gap=0.06)
    (root / "B-s12" / "evals" / "step-000004-E.jsonl.gz").unlink()
    with pytest.raises(SystemExit, match="incomplete"):
        table_h2_families.build(root, {"h2_stratum": "heldout_db", "families": ["F1"]}, {})
