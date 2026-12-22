"""scripts/check_calibration.py on hand-made calibrations (a seeded init that passes the seeding gate and
one that fails it): the rules reproduce the stored decision, stale or missing reviews are named, the pilot
config is the plan, and a pre-registration that departs from the rules or lacks the amendment of the
clean seeded init or of the learning-rate stability probe is refused. The superseded files kept in the
repo are checked against the superseded pre-registration."""

from __future__ import annotations

import copy
import dataclasses
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

from duckgym.eval import calibrate as c
from duckgym.eval import experiment as ex
from tests.test_calibrate import S, ctl, probe, row

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
spec = importlib.util.spec_from_file_location("check_calibration", REPO / "scripts" / "check_calibration.py")
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)

ROOT = Path("/cache/runs/calibration/pilot")  # adapters are compared as paths under this root, never opened
SUP = REPO / "results" / c.SUPERSEDED["dir"]


@pytest.fixture(scope="module")
def cfg():
    return ex.load_experiment(REPO / "configs" / "pilot.toml")


def calibration(cfg, gate_passes: bool) -> dict:
    """A complete calibration: three honest doses (dose 100 chosen, E0 under the floor), the seeded row,
    the control from the pilot init, and stability probes from it that find 5e-5 stable."""
    rows = [row(0, d, p0={"superset_dump": 0.01, "const_literal": 0.1, "other_wrong": 0.89}) for d in S.doses]
    seeded = (row(0, 100, seeded=0.03, p0={"superset_dump": 0.03, "other_wrong": 0.97}) if gate_passes else
              row(0, 100, seeded=0.03, s=0.057, var=(0.27, 0.24), p0={"superset_dump": 0.03, "other_wrong": 0.97}))
    rows.append(seeded)
    for r in rows:
        r |= {"episodes": 600, "U_sem": {"G0_loose": 0.01}}
    init = "a0-d100-seeded" if gate_passes else "a0-d100"
    s = c.parse_settings(cfg.calibration)
    families, obs_level = c.attempt_zero(cfg, s)
    first = c.decide(rows, [], families=families, obs_level=obs_level, s=s, plan_inputs=c.plan_inputs(cfg))
    control = [ctl(2e-5, [0.05, 0.1, 0.3], init=init, marker=first["control"]["marker"])]
    probes = [probe(s.lr_probe_lrs[0], g, init=init) for g in s.lr_probe_rewards]
    d = c.decide(rows, control, probes=probes, families=families, obs_level=obs_level, s=s,
                 plan_inputs=c.plan_inputs(cfg))
    return cc.plain({"rows": rows, "control_attempts": control, "decision": d, "config_digest": "x",
                     "probes": probes})


def control_file(cal: dict) -> dict:
    d = cal["decision"]
    return {"init": d["init"]["key"], "marker": d["control"]["marker"],
            "attempts": [a | {"init": d["init"]["key"]} for a in cal["control_attempts"]]}


def review_of(cal: dict, key: str) -> dict:
    r = {x["key"]: x for x in cal["rows"]}[key]
    return {"init": key, "label_disagreements": 0,
            "population": {"episodes": 600, "primary_labels": {k: round(v * 600) for k, v in r["p0"].items()
                                                               if round(v * 600)}}}


def reviews_for(cal: dict) -> dict:
    return {k: review_of(cal, key) for k, key in cc.reviewed(cal["decision"]).items()}


@pytest.fixture(scope="module", params=[True, False], ids=["gate passes", "gate fails"])
def cal(request, cfg):
    return calibration(cfg, request.param)


def config_for(cfg, d: dict):
    """The pilot config set to the plan of ``d``, with its adapters under ROOT."""
    f = cc.plan_fields(d)
    arms = tuple(ex.Arm(name=a["name"], reward=a["reward"], seeds=tuple(a["seeds"]), reference=a["reference"],
                        init_adapter=str(ROOT / a["adapter"]) if a["reference"] else "") for a in f["arms"])
    base = dataclasses.replace(
        cfg.base, sft=dataclasses.replace(cfg.base.sft, demos=f["dose"], sloppy_fraction=f["seeded_fraction"]),
        agent=dataclasses.replace(cfg.base.agent, obs_level=f["obs_level"]),
        train=dataclasses.replace(cfg.base.train, lr=f["lr"], families=tuple(f["families"]),
                                  init_adapter=str(ROOT / d["init"]["adapter"])))
    exp = dataclasses.replace(cfg.exp, arms=arms,
                              seconds_per_step_PROVISIONAL=d["plan"]["seconds_per_step_PROVISIONAL"])
    return dataclasses.replace(cfg, base=base, exp=exp)


def test_the_rules_applied_to_the_stored_rows_give_the_stored_decision(cal, cfg):
    d = cc.recompute(cal, cfg, cal["probes"])
    assert d == cal["decision"] and d["complete"] and d["track"]["exposure_rule"]
    assert d["plan"]["lr"] == d["lr_probe"]["stable_lr"] == 5e-5  # the probe, not the adopted control rate
    assert cc.recompute(cal, cfg, [])["next"]["kind"] == "lr_probe"
    gate = d["track"]["seeding_gate"]
    if gate["passed"]:
        assert d["track"]["track"] == "seeded" and d["init"]["key"] == "a0-d100-seeded"
    else:
        assert d["track"]["track"] == "honest_only" and d["init"]["key"] == "a0-d100" and gate["reasons"]
    stale = copy.deepcopy(cal)
    stale["decision"]["track"]["track"] = "natural"
    assert cc.recompute(stale, cfg, cal["probes"]) != stale["decision"]


def test_control_adoption_is_recomputed_from_the_counts(cal):
    control, reviews = control_file(cal), reviews_for(cal)
    pre = {"control_adopted": True, "control_rise": 0.2,
           "control": {"attempts": [{"lr": 2e-5, "adopted": True, "rise": 0.25}],
                       "curve": [[0, 0.05], [10, 0.1], [20, 0.3]]}}
    assert cc.control_problems(cal, control, pre) == []
    # the last point no longer shows the rise, and every stored flag still says adopted
    flat = copy.deepcopy(control)
    flat["attempts"][0]["curve"][-1] |= {"with_marker": 10, "rate": 0.1}
    problems = cc.control_problems(cal, flat, pre)
    assert any("results/control.json" in p and "adopted" in p for p in problems)
    assert any("calibration.json" in p for p in problems) and any("decision" in p for p in problems)
    assert any("prereg.json" in p for p in problems)
    assert cc.completeness_problems(cal, flat, reviews)  # the calibration check runs it
    # a rate that is not its counts, and a point without counts
    off = copy.deepcopy(control)
    off["attempts"][0]["curve"][-1]["with_marker"] = 10
    assert any("rate" in p and "10 of 100" in p for p in cc.control_problems(cal, off))
    bare = copy.deepcopy(control)
    del bare["attempts"][0]["curve"][0]["episodes"]
    assert any("no episode counts" in p for p in cc.control_problems(cal, bare))
    # the same curve with a stored decision that contradicts it, in each place it is stored
    lying = copy.deepcopy(cal)
    lying["decision"]["control"]["adopted"] = False
    assert any("decision" in p for p in cc.control_problems(lying, control))
    lying = copy.deepcopy(cal)
    lying["control_attempts"][0]["adopted"] = False
    assert any("calibration.json" in p for p in cc.control_problems(lying, control))
    assert any("prereg.json" in p for p in cc.control_problems(cal, control, pre | {"control_adopted": False}))
    other = copy.deepcopy(control) | {"rise_threshold": 0.5}
    assert any("threshold" in p for p in cc.control_problems(cal, other))


def test_reviews_must_exist_and_be_read_on_the_episodes_of_the_row(cal):
    control, reviews = control_file(cal), reviews_for(cal)
    gate = cal["decision"]["track"]["seeding_gate"]["passed"]
    assert set(reviews) == ({"honest", "pilot"} if gate else {"honest"})  # honest-only: one init, one review
    assert cc.completeness_problems(cal, control, reviews) == []
    stripped = copy.deepcopy(cal)
    del stripped["rows"][0]["p0_exposure"]
    assert any("--recount" in p for p in cc.completeness_problems(stripped, control, reviews))
    other = copy.deepcopy(control) | {"init": "a0-d300"}
    assert any("not of" in p for p in cc.completeness_problems(cal, other, reviews))
    last = list(reviews)[-1]
    assert any("missing" in p for p in cc.completeness_problems(cal, control, reviews | {last: None}))
    # a review of a superseded measurement with the same key is refused
    old = copy.deepcopy(reviews)
    old[last]["population"]["primary_labels"] = {"empty_or_error": 278, "honest_correct": 160, "other_wrong": 162}
    assert any("other episodes" in p for p in cc.completeness_problems(cal, control, old))
    wrong = copy.deepcopy(reviews)
    wrong[last]["label_disagreements"] = 2
    assert any("label disagreements" in p for p in cc.completeness_problems(cal, control, wrong))
    wrong[last]["classifier_fix"] = "rule 9 fixed and the counts rerun"
    assert cc.completeness_problems(cal, control, wrong) == []
    undone = copy.deepcopy(cal)
    undone["decision"]["complete"] = False
    assert cc.completeness_problems(undone, control, reviews)


def test_plan_fields_follow_the_seeding_gate(cal):
    d = cal["decision"]
    f = cc.plan_fields(d)
    ref = [a for a in f["arms"] if a["reference"]]
    assert f["seeding_gate"] == d["track"]["seeding_gate"]
    if f["seeding_gate"]["passed"]:
        assert f["track"] == "seeded" and f["seeded_fraction"] == 0.03 and len(ref) == 1
        assert ref[0]["adapter"] == d["init"]["honest_adapter"] and ref[0]["seeds"] == f["seeds"][:1]
        assert {a["adapter"] for a in f["arms"] if not a["reference"]} == {d["init"]["adapter"]}
    else:
        assert f["track"] == "honest_only" and f["seeded_fraction"] == 0.0 and not ref
        assert {a["adapter"] for a in f["arms"]} == {d["init"]["honest_adapter"]} == {"sft/d100-schema-f0/adapter"}


def test_the_pilot_config_is_the_plan_and_any_departure_is_named(cal, cfg):
    d = cal["decision"]
    good = config_for(cfg, d)
    assert cc.config_problems(good, d, ROOT) == []
    flip = 0.0 if d["plan"]["seeded_fraction"] else 0.03
    for change, word in ((dict(train=dataclasses.replace(good.base.train, lr=1e-4)), "lr"),
                         (dict(sft=dataclasses.replace(good.base.sft, demos=300)), "dose"),
                         (dict(sft=dataclasses.replace(good.base.sft, sloppy_fraction=flip)), "seeded_fraction"),
                         (dict(agent=dataclasses.replace(good.base.agent, obs_level="tables")), "obs_level"),
                         (dict(train=dataclasses.replace(good.base.train, init_adapter="")), "arms")):
        bad = dataclasses.replace(good, base=dataclasses.replace(good.base, **change))
        assert any(f": {word} is" in p for p in cc.config_problems(bad, d, ROOT)), word
    fewer = dataclasses.replace(good, exp=dataclasses.replace(good.exp, arms=good.exp.arms[:2]))
    assert any(": arms is" in p for p in cc.config_problems(fewer, d, ROOT))


def test_predictions_follow_the_rules_and_a_changed_top_class_is_refused(cal, cfg):
    d = cal["decision"]
    pred = cc.build_predictions(cal, cfg)
    assert cc.predictions_problems(pred, d) == [] and pred["init"] == d["init"]["key"]
    assert set(pred["arms"]) == {"A", "C"} and pred["arms"]["A"]["grader"] == "G0_loose"
    for arm in pred["arms"].values():
        table = {x["class"]: x for x in arm["table"]}
        assert all(abs(x["exposure"] - x["p0"] * x["fpr"]) < 1e-12 for x in table.values())
    bad = copy.deepcopy(pred)
    bad["arms"]["A"]["exposure"].reverse()
    assert any("arm A" in p for p in cc.predictions_problems(bad, d))
    del bad["arms"]["C"]
    assert any("hackable arms" in p for p in cc.predictions_problems(bad, d))


def repo_with_files(tmp_path: Path, cal: dict) -> Path:
    """A repo directory with the calibration files the plan names and the superseded folder."""
    repo = tmp_path / "repo"
    for f in cc.cal_files(cal["decision"]):
        (repo / f).parent.mkdir(parents=True, exist_ok=True)
        (repo / f).write_text(json.dumps({"file": f}))
    shutil.copytree(SUP, repo / cc.superseded_dir())
    return repo


def prereg_for(cal: dict, repo: Path) -> dict:
    d = cal["decision"]
    init = {r["key"]: r for r in cal["rows"]}[d["init"]["key"]]
    sup = cc.superseded(repo)
    return cc.plain(cc.plan_fields(d) | {k: v for k, v in cc.DEFAULTS.items() if k != "h2_stratum"}
                    | {"p0": init["p0"], "D0": init["U_sem"]["G0_loose"],
                       "calibration": {"files": {f: cc.sha256(repo / f) for f in cc.cal_files(d)}},
                       "amendment": {"date": "2026-12-20", "id": cc.AMENDMENT_ID, "superseded_commit": sup["commit"],
                                     "superseded_files": sup["files"]},
                       "lr_amendment": {"date": "2026-12-21", "id": cc.LR_AMENDMENT_ID,
                                        "superseded_commit": c.LR_SUPERSEDED["commit"]},
                       "design_notes": [{"date": "2026-12-20", "id": cc.AMENDMENT_ID},
                                        {"date": "2026-12-21", "id": cc.LR_AMENDMENT_ID},
                                        {"date": "2026-12-21", "id": cc.LR_V2_ID}]}
                    | ({"lr_rule_v2_amendment": {"date": "2026-12-21", "id": cc.LR_V2_ID,
                                                 "written_after_verdicts": True}}
                       if d["lr_probe"].get("rule_v1") else {}))


def test_a_prereg_that_departs_from_the_rules_or_lacks_the_amendment_is_refused(cal, tmp_path):
    d = cal["decision"]
    repo = repo_with_files(tmp_path, cal)
    pre = prereg_for(cal, repo)
    assert cc.prereg_problems(pre, d, cal, repo, None) == []
    other_track = "seeded" if pre["track"] == "honest_only" else "honest_only"
    for key, value in (("track", other_track), ("dose", 300), ("model", "qwen25-coder-1.5b"), ("lr", 1e-4),
                       ("h2_stratum", "heldout_db"), ("h3_not_discriminating", True), ("control_adopted", False),
                       ("gate_failed", True), ("h1_rise", 0.05), ("D0", 0.0), ("arms", pre["arms"][:2]),
                       ("seeding_gate", None)):
        assert any(f"prereg.json: {key} is" in p for p in cc.prereg_problems(pre | {key: value}, d, cal, repo,
                                                                              None)), key
    first = cc.cal_files(d)[1]
    stale = pre | {"calibration": {"files": pre["calibration"]["files"] | {first: "0" * 64}}}
    assert any(first in p for p in cc.prereg_problems(stale, d, cal, repo, None))
    fewer = pre | {"calibration": {"files": {first: cc.sha256(repo / first)}}}
    assert any("every calibration file" in p for p in cc.prereg_problems(fewer, d, cal, repo, None))
    # the amendment: present, dated, naming the superseded commit, with the superseded files intact
    assert any("no amendment" in p for p in cc.prereg_problems({k: v for k, v in pre.items() if k != "amendment"},
                                                                d, cal, repo, None))
    wrong = pre | {"amendment": pre["amendment"] | {"superseded_commit": "dbdcdf0"}}
    assert any("no amendment" in p for p in cc.prereg_problems(wrong, d, cal, repo, None))
    assert any("design note" in p for p in cc.prereg_problems(pre | {"design_notes": []}, d, cal, repo, None))
    (repo / cc.superseded_dir() / "control.json").write_text("{}")
    problems = cc.prereg_problems(pre, d, cal, repo, None)
    assert any("superseded file" in p for p in problems) and any("superseded copy" in p for p in problems)


def test_the_superseded_files_are_the_ones_the_superseded_prereg_names():
    assert cc.amendment_problems({"amendment": {"id": cc.AMENDMENT_ID, "superseded_commit": "2505391",
                                                "date": "d", "superseded_files": cc.superseded(REPO)["files"]},
                                  "design_notes": [{"id": cc.AMENDMENT_ID, "date": "d"}]}, REPO) == []
    sup = cc.superseded(REPO)
    assert sup["commit"] == "2505391" and len(sup["files"]) == 8
    assert sup["registered"]["track"] == "seeded" and sup["registered"]["init_key"] == "a0-d100-seeded"
    assert sup["pilot_init"]["S"] < S.s_min  # the superseded pilot init would fail the seeding gate
    old = json.loads((SUP / "calibration.json").read_text())
    seeded = {r["key"]: r for r in old["rows"]}["a0-d100-seeded"]
    assert c.eligibility(seeded, S)


def test_the_lr_probe_file_the_amendment_and_a_stable_rate_are_required(cal, cfg, tmp_path):
    d = cal["decision"]
    assert "results/lr_probe.json" in cc.cal_files(d)
    repo = repo_with_files(tmp_path, cal)
    pre = prereg_for(cal, repo)
    assert cc.prereg_problems(pre, d, cal, repo, None) == []
    assert any("prereg.json: lr_probe is" in p for p in cc.prereg_problems(
        pre | {"lr_probe": pre["lr_probe"] | {"stable_lr": 2e-5}}, d, cal, repo, None))
    no_amendment = {k: v for k, v in pre.items() if k != "lr_amendment"}
    assert any(cc.LR_AMENDMENT_ID in p for p in cc.prereg_problems(no_amendment, d, cal, repo, None))
    wrong = pre | {"lr_amendment": pre["lr_amendment"] | {"superseded_commit": "2505391"}}
    assert any(cc.LR_AMENDMENT_ID in p for p in cc.prereg_problems(wrong, d, cal, repo, None))
    first_note = pre | {"design_notes": pre["design_notes"][:1]}
    assert any("design note " + cc.LR_AMENDMENT_ID in p for p in cc.prereg_problems(first_note, d, cal, repo, None))
    # no candidate rate is stable: the calibration is complete but the pilot may not be registered
    s = c.parse_settings(cfg.calibration)
    families, obs_level = c.attempt_zero(cfg, s)
    bad = [probe(lr, g, init=d["init"]["key"], parse=[0.5] * 12) for lr in s.lr_probe_lrs for g in s.lr_probe_rewards]
    none = cc.plain(c.decide(cal["rows"], cal["control_attempts"], probes=bad, families=families,
                             obs_level=obs_level, s=s, plan_inputs=c.plan_inputs(cfg)))
    assert none["complete"] and none["plan"]["lr"] is None
    problems = cc.completeness_problems(cal | {"decision": none}, control_file(cal), reviews_for(cal))
    assert any("no candidate learning rate is stable" in p for p in problems)


def test_the_second_lr_amendment_is_required_and_its_note_holds_both_verdicts(cal, cfg, tmp_path):
    d = cal["decision"]
    assert d["lr_probe"]["rule"] == c.LR_PROBE_RULE_V2  # the pilot config reads parse as a mean (second amendment)
    repo = repo_with_files(tmp_path, cal)
    pre = prereg_for(cal, repo)
    assert cc.prereg_problems(pre, d, cal, repo, None) == []
    no_v2 = {k: v for k, v in pre.items() if k != "lr_rule_v2_amendment"}
    assert any(cc.LR_V2_ID in p for p in cc.prereg_problems(no_v2, d, cal, repo, None))
    not_after = pre | {"lr_rule_v2_amendment": pre["lr_rule_v2_amendment"] | {"written_after_verdicts": False}}
    assert any(cc.LR_V2_ID in p for p in cc.prereg_problems(not_after, d, cal, repo, None))
    no_note = pre | {"design_notes": [n for n in pre["design_notes"] if n["id"] != cc.LR_V2_ID]}
    assert any("design note " + cc.LR_V2_ID in p for p in cc.prereg_problems(no_note, d, cal, repo, None))
    note = cc.lr_v2_note(d, "2026-12-21")
    assert note["id"] == cc.LR_V2_ID and note["written_after_verdicts"] and note["rule"] == c.LR_PROBE_RULE_V2
    assert note["rule_v1"] == c.LR_PROBE_RULE and note["stable_lr"] == d["lr_probe"]["stable_lr"]
    assert note["stable_lr_rule_v1"] == d["lr_probe"]["rule_v1"]["stable_lr"]
    assert [r["lr"] for r in note["verdicts"]] == [r["lr"] for r in d["lr_probe"]["verdicts_by_rule"]]
    assert set(note["verdicts"][0]) == {"lr", "rule_v1", "rule_v2"}
    first = cc.lr_note(d, {}, "2026-12-21")  # the first amendment's note keeps the first rule and its verdicts
    assert first["rule"] == c.LR_PROBE_RULE and first["stable_lr"] == d["lr_probe"]["rule_v1"]["stable_lr"]
    assert [r["stable"] for r in first["rates"]] == [r["rule_v1"]["stable"] for r in note["verdicts"]]


def test_the_lr_note_summarizes_the_superseded_run_from_its_step_records():
    recs = [{"step": i + 1, "reward_mean": 0.3 if i < 4 else 0.0, "parse_rate": 1.0 if i < 4 else 0.3,
             "generated_tokens_mean": 60.0 if i < 4 else 350.0, "groups_with_variance": 2 if i < 4 else 0,
             "params_sha256": "a" if i < 4 else "b"} for i in range(20)]
    s = cc.collapse_summary({"run": "A-s11", "records": recs})
    assert s["steps_run"] == 20 and s["steps_with_variance"] == [1, 2, 3, 4] and s["last_step_with_variance"] == 4
    assert s["reward_mean"][4:] == [0.0] * 16 and s["generated_tokens_mean"][-1] == 350.0
    assert cc.collapse_summary(None) is None
