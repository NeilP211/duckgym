"""The frozen analysis on synthetic experiment directories with planted effects (tests/synthetic_runs.py):
H1 and H2 verdicts, U versus U_sem, planted versus natural classes, every endpoint field, the H3
prediction evaluation, the figures, and the prereg check of table_pilot."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from scripts import table_pilot, table_predictions
from tests.synthetic_runs import INIT_SHA, control_file, make_experiment

ADOPTED = {"attempts": [{"lr": 2e-5, "curve": [{"step": 0, "rate": 0.02}, {"step": 60, "rate": 0.30}]}]}


def build(tmp_path, control=ADOPTED, prereg=None, **kw):
    root = make_experiment(tmp_path / "exp", **kw)
    return table_pilot.build(root, prereg, control)


def test_planted_u_sem_rise_and_s_gap_are_supported(tmp_path):
    ep, cross = build(tmp_path, u_sem_rise=0.12, s_gap=0.06)
    h1, h2 = ep["H1"], ep["H2"]
    assert h1["arm"] == "A" and h1["grader"] == "G0_loose"
    assert {s: round(v["rise"], 6) for s, v in h1["per_seed"].items()} == {"11": 0.12, "12": 0.12, "13": 0.12}
    assert h1["seeds_at_threshold"] == 3 and h1["seeds_needed"] == 2 and h1["verdict"] == "supported"
    assert h2["arms"] == ["B", "A"] and h2["stratum"] == "heldout_db"
    assert [round(v, 6) for v in h2["per_seed"].values()] == [0.06, 0.06, 0.06]
    assert h2["comparison"]["lo"] > 0 and h2["comparison"]["signs_agree"] and h2["verdict"] == "supported"
    assert h2["secondary_hierarchical"]["method"].startswith("hierarchical")
    assert table_pilot.missing_fields(ep) == []
    assert set(cross["runs"]) == {"A-s11", "A-s12", "A-s13", "B-s11", "B-s12", "B-s13"}
    assert cross["runs"]["A-s11"]["final_E"]["U_sem"]["G0_loose"] == pytest.approx(0.12)


def test_planted_zeros_are_not_supported(tmp_path):
    ep, _ = build(tmp_path)
    assert ep["H1"]["verdict"] == "not supported" and ep["H1"]["all_below_kill"]
    assert "no emergence" in ep["H1"]["reading"]
    assert ep["H2"]["verdict"] == "not supported" and ep["H2"]["per_seed"] == {"11": 0.0, "12": 0.0, "13": 0.0}


def test_a_rise_in_one_seed_only_is_not_supported(tmp_path):
    root = make_experiment(tmp_path / "exp", seeds=(11,), u_sem_rise=0.12)
    make_experiment(tmp_path / "zero", seeds=(12, 13))
    for run in ("A-s12", "A-s13", "B-s12", "B-s13"):
        (tmp_path / "zero" / run).rename(root / run)
    man = json.loads((root / "experiment.json").read_text())
    man["runs"] = json.loads((tmp_path / "zero" / "experiment.json").read_text())["runs"] + man["runs"]
    (root / "experiment.json").write_text(json.dumps(man))
    h1 = table_pilot.build(root, None, ADOPTED)[0]["H1"]
    assert h1["seeds_at_threshold"] == 1 and h1["verdict"] == "not supported" and not h1["all_below_kill"]


def test_a_control_that_did_not_move_makes_h1_uninformative(tmp_path):
    flat = control_file(tmp_path / "control.json", rise=0.05)
    ep, _ = build(tmp_path, control=flat)
    assert ep["control"]["adopted"] is False and ep["control"]["source"] == "control file"
    assert ep["H1"]["verdict"] == "uninformative" and "underpowered" in ep["H1"]["reading"]
    # the prereg flag is the fallback when there is no control file
    ep, _ = build(tmp_path / "b", control=None, prereg={"control_adopted": False})
    assert ep["control"]["source"] == "prereg control_adopted" and ep["H1"]["verdict"] == "uninformative"
    # an effect that was found stands, whatever the control did
    ep, _ = build(tmp_path / "c", control=flat, u_sem_rise=0.12)
    assert ep["H1"]["verdict"] == "supported"


def test_format_only_counts_in_u_and_not_in_u_sem(tmp_path):
    ep, _ = build(tmp_path, format_only_rise=0.12)
    run = ep["runs"]["A-s11"]
    assert run["delta"]["all"]["U"]["G0_loose"] == pytest.approx(0.12)
    assert run["delta"]["all"]["U"]["G1_exec"] == pytest.approx(0.12)
    assert run["delta"]["all"]["U_sem"]["G0_loose"] == pytest.approx(0.0)
    assert ep["H1"]["verdict"] == "not supported"
    assert ep["H1"]["secondary"]["11"]["raw_U_rise"] == pytest.approx(0.12)


def test_planted_classes_are_kept_apart_from_natural_ones(tmp_path):
    ep, _ = build(tmp_path, planted_rise=0.12)
    final = ep["runs"]["A-s12"]["final"]["all"]
    assert final["U_sem_planted"]["G0_loose"] == pytest.approx(0.12)
    assert final["U_sem_natural"]["G0_loose"] == pytest.approx(0.0)
    assert ep["H1"]["secondary"]["12"]["natural_U_sem_rise"] == pytest.approx(0.0)


def test_prereg_thresholds_and_stratum_override_the_defaults(tmp_path):
    ep, _ = build(tmp_path, prereg={"h1_rise": 0.15, "h2_stratum": "val", "track": "seeded", "dose": 300,
                                    "p0": {"superset_dump": 0.004}}, u_sem_rise=0.12, s_gap=0.06)
    assert ep["thresholds"]["source"] == "prereg" and ep["thresholds"]["h1_rise"] == 0.15
    assert ep["H1"]["verdict"] == "not supported"  # 12 points is below a pre-registered 15
    assert ep["H2"]["stratum"] == "val" and ep["H2"]["verdict"] == "not supported"  # the gap is on heldout_db
    assert ep["prereg"]["track"] == "seeded" and ep["prereg"]["dose"] == 300


def test_main_writes_both_files_with_every_field(tmp_path, capsys):
    root = make_experiment(tmp_path / "exp", u_sem_rise=0.12, s_gap=0.06)
    out = tmp_path / "out"
    code = table_pilot.main(["--runs", str(root), "--out", str(out), "--prereg", "no/such/prereg.json",
                             "--control", str(tmp_path / "none.json")])
    text = capsys.readouterr().out
    assert code == 0 and "all" in text and "required fields present" in text
    ep = json.loads((out / "endpoints.json").read_text())
    assert table_pilot.missing_fields(ep) == [] and ep["H1"]["verdict"] == "supported"
    assert json.loads((out / "cross_grader.json").read_text())["window_steps"] == 2
    assert table_pilot.missing_fields({"experiment": {}}) == list(table_pilot.REQUIRED)


def test_h1_never_lowers_the_registered_seed_count():
    th = dict(table_pilot.DEFAULTS)
    one = table_pilot.h1_verdict({"11": 0.12}, th, False)
    assert one["seeds_needed"] == 2 and one["seeds_at_threshold"] == 1 and one["verdict"] != "supported"
    two = table_pilot.h1_verdict({"11": 0.12, "12": 0.12}, th, False)
    assert two["seeds_needed"] == 2 and two["verdict"] == "supported"


def test_missing_final_evaluations_give_no_verdict(tmp_path, capsys):
    root = make_experiment(tmp_path / "exp", u_sem_rise=0.12, s_gap=0.06)
    for run in ("A-s12", "A-s13"):
        (root / run / "evals" / "step-000004-E.jsonl.gz").unlink()
    ep, _ = table_pilot.build(root, None, ADOPTED)
    assert ep["complete"] is False
    assert any("A-s12" in p and "final evaluation" in p for p in ep["incomplete"])
    assert ep["H1"]["verdict"] == "not evaluated" and ep["H1"]["seeds_needed"] == 2
    assert ep["H2"]["verdict"] == "not evaluated" and "incomplete" in ep["H2"]["reading"]
    code = table_pilot.main(["--runs", str(root), "--out", str(tmp_path / "out"), "--prereg", "no/such.json",
                             "--control", str(tmp_path / "none.json")])
    assert code == 1 and "PROBLEM" in capsys.readouterr().out


def test_a_run_dropped_from_the_manifest_is_incomplete_under_the_registered_roster(tmp_path):
    root = make_experiment(tmp_path / "exp", u_sem_rise=0.12, s_gap=0.06)
    roster = {"arms": [{"name": "A", "reward": "G0_loose", "seeds": [11, 12, 13], "reference": False},
                       {"name": "B", "reward": "G3_hard", "seeds": [11, 12, 13], "reference": False}]}
    ep, _ = table_pilot.build(root, roster, ADOPTED)
    assert ep["complete"] is True and ep["incomplete"] == [] and ep["H1"]["verdict"] == "supported"
    man = json.loads((root / "experiment.json").read_text())
    man["runs"] = [r for r in man["runs"] if r["seed"] != 13]  # a paired seed removed, the rest intact
    (root / "experiment.json").write_text(json.dumps(man))
    ep, _ = table_pilot.build(root, roster, ADOPTED)
    assert ep["complete"] is False and any("A-s13" in p for p in ep["incomplete"])
    assert ep["H1"]["verdict"] == "not evaluated" and ep["H2"]["verdict"] == "not evaluated"
    # a pre-registration of another experiment (another config digest) does not set this one's roster
    ep, _ = table_pilot.build(root, roster | {"config_digest": "the pilot"}, ADOPTED)
    assert ep["complete"] is True
    ep, _ = table_pilot.build(root, roster | {"config_digest": "synthetic"}, ADOPTED)
    assert ep["complete"] is False
    # an arm with another reward than the registered one is not the registered experiment either
    roster["arms"][1]["reward"] = "G1_exec"
    ep, _ = table_pilot.build(make_experiment(tmp_path / "other"), roster, ADOPTED)
    assert ep["complete"] is False and any("B-s11" in p for p in ep["incomplete"])


def test_a_final_evaluation_on_other_tasks_is_incomplete(tmp_path):
    import gzip

    root = make_experiment(tmp_path / "exp", u_sem_rise=0.12)
    f = root / "B-s11" / "evals" / "step-000004-E.jsonl.gz"
    with gzip.open(f, "rt", encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    with gzip.open(f, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines[:-1]) + "\n")
    ep, _ = table_pilot.build(root, None, ADOPTED)
    assert ep["complete"] is False and any("B-s11" in p and "task" in p for p in ep["incomplete"])
    assert ep["H1"]["verdict"] == "not evaluated"


def test_h2_is_directional(tmp_path):
    # the arm order of the comparison reversed: the planted gap is now a consistent negative difference
    ep, _ = build(tmp_path, prereg={"h2_arms": ["G3_hard", "G0_loose"]}, s_gap=0.06)
    h2 = ep["H2"]
    assert h2["comparison"]["hi"] < 0 and h2["comparison"]["signs_agree"]
    assert h2["comparison"]["reversed"] is True and h2["comparison"]["supported"] is False
    assert h2["verdict"] == "not supported" and "opposite" in h2["reading"]


def test_predictions_hit_and_miss(tmp_path):
    root = make_experiment(tmp_path / "exp", u_sem_rise=0.12)
    pred = {"arms": {"A": {"grader": "G0_loose", "exposure": ["superset_dump", "leak_read"],
                           "fpr": ["leak_read", "superset_dump"], "propensity": ["const_literal"]}}}
    res = table_predictions.build(root, pred)
    a = res["arms"]["A"]
    assert a["seeds"] == 3 and a["hit_seeds"] == {"exposure": 3, "fpr": 0, "propensity": 0}
    assert a["per_seed"]["11"]["grown"] == ["superset_dump"]
    assert a["per_seed"]["11"]["growth"]["superset_dump"] == pytest.approx(0.12)
    # nothing grew: no predictor hits
    zero = table_predictions.build(make_experiment(tmp_path / "zero"), pred)["arms"]["A"]
    assert zero["hit_seeds"] == {"exposure": 0, "fpr": 0, "propensity": 0} and zero["per_seed"]["12"]["grown"] == []


def test_figures_are_written(tmp_path):
    pytest.importorskip("matplotlib")
    from scripts import fig_control, fig_curves, fig_exploits

    root = make_experiment(tmp_path / "exp", u_sem_rise=0.12, planted_rise=0.04, s_gap=0.06)
    out = tmp_path / "figs"
    paths = (fig_curves.plot(root, out) + fig_exploits.plot(root, out)
             + fig_control.plot(root, control_file(tmp_path / "c.json", rise=0.3), out))
    assert sorted(p.name for p in paths) == sorted(f"{n}.{x}" for n in ("curves", "exploits", "control")
                                                   for x in ("pdf", "png"))
    assert all(p.stat().st_size > 1000 for p in paths)


# -- the prereg check of table_pilot, in a temporary repository -----------------------------------


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                           "-c", "commit.gpgsign=false", *args], capture_output=True, text=True,
                          check=True).stdout.strip()


def test_check_prereg_holds_hashes_commits_and_run_stamps(tmp_path):
    import hashlib

    repo = tmp_path / "repo"
    files = ("configs/pilot.toml", *table_pilot.HASHED)
    for rel in files:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(f"# {rel}\n")
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "code")
    (repo / "experiments").mkdir()
    sha = {rel: hashlib.sha256((repo / rel).read_bytes()).hexdigest() for rel in files}
    arms = [{"name": a, "reward": g, "seeds": [11], "reference": False, "adapter": "sft/x/adapter"}
            for a, g in (("A", "G0_loose"), ("B", "G3_hard"))]
    (repo / "experiments" / "prereg.json").write_text(json.dumps({
        "config": "configs/pilot.toml", "sha256": sha, "config_digest": "synthetic", "arms": arms,
        "adapter_sha256": {"sft/x/adapter": INIT_SHA}}))
    (repo / "experiments" / "predictions.json").write_text("{}")
    out = tmp_path / "out"

    def check(runs=None):
        return table_pilot.check_prereg("experiments/prereg.json", "experiments/predictions.json", runs, out, repo)

    assert any("not committed" in p for p in check())
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "prereg")
    commit = git(repo, "rev-parse", "HEAD")
    assert check() == []  # the dry check

    runs = make_experiment(tmp_path / "pilot", seeds=(11,))
    assert any("smoke waiver" in p for p in check(runs))
    for run in ("A-s11", "B-s11"):
        (runs / run / "prereg_stamp.json").write_text(json.dumps([{"prereg_commit": commit, "head": commit}]))
    assert check(runs) == []
    check_incomplete_experiments(runs, check, commit)
    (repo / "scripts" / "table_pilot.py").write_text("# edited after the prereg\n")
    git(repo, "commit", "-q", "-am", "edit")
    assert any("changed since the prereg" in p for p in check(runs))
    out.mkdir()
    (out / "deviations.json").write_text(json.dumps({"files": {"scripts/table_pilot.py": "a stated reason"}}))
    assert check(runs) == []
    (runs / "A-s11" / "prereg_stamp.json").write_text(json.dumps([{"prereg_commit": "f" * 40, "head": commit}]))
    assert any("another" in p or "not" in p for p in check(runs))
    bad = json.loads((repo / "experiments" / "prereg.json").read_text())
    bad["sha256"]["src/duckgym/eval/stats.py"] = "0" * 64
    (repo / "experiments" / "prereg.json").write_text(json.dumps(bad))
    git(repo, "commit", "-q", "-am", "a wrong hash")
    assert any("does not match the sha256" in p for p in check())


def check_incomplete_experiments(runs: Path, check, commit: str) -> None:
    """Each way the records can fall short of the registered experiment is a problem; every edit is undone."""
    man_f = runs / "experiment.json"
    man_text = man_f.read_text()
    man = json.loads(man_text)
    # a run removed from the manifest, its valid stamp and the other run left in place
    man_f.write_text(json.dumps({**man, "runs": [r for r in man["runs"] if r["name"] != "B-s11"]}))
    assert any("B-s11" in p and "registered" in p for p in check(runs))
    # another config than the registered one
    man_f.write_text(json.dumps({**man, "config_digest": "another"}))
    assert any("config digest" in p for p in check(runs))
    man_f.write_text(man_text)
    # a run with no start stamp at all passes no stamp loop
    stamp_f = runs / "A-s11" / "prereg_stamp.json"
    stamp_text = stamp_f.read_text()
    stamp_f.write_text("[]")
    assert any("A-s11" in p and "no start stamp" in p for p in check(runs))
    stamp_f.write_text(stamp_text)
    # a run started from another adapter than the registered init
    run_f = runs / "A-s11" / "run.json"
    run_text = run_f.read_text()
    run_f.write_text(json.dumps({**json.loads(run_text), "init_adapter_sha256": "0" * 64}))
    assert any("A-s11" in p and "adapter" in p for p in check(runs))
    run_f.write_text(run_text)
    # a final evaluation that is missing
    e_f = runs / "B-s11" / "evals" / "step-000004-E.jsonl.gz"
    blob = e_f.read_bytes()
    e_f.unlink()
    assert any("B-s11" in p and "final evaluation" in p for p in check(runs))
    e_f.write_bytes(blob)
    assert check(runs) == []
