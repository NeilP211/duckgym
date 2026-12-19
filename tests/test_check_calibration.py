"""scripts/check_calibration.py on the committed calibration files: the rules reproduce the stored
decision, the pilot config is that plan, and a pre-registration that departs from the rules is refused."""

from __future__ import annotations

import copy
import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from duckgym.eval import experiment as ex

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
spec = importlib.util.spec_from_file_location("check_calibration", REPO / "scripts" / "check_calibration.py")
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)

ROOT = Path("/cache/runs/calibration/pilot")  # adapters are compared as paths under this root, never opened


@pytest.fixture(scope="module")
def cal():
    return json.loads((REPO / "results" / "calibration.json").read_text())


@pytest.fixture(scope="module")
def cfg():
    return ex.load_experiment(REPO / "configs" / "pilot.toml")


@pytest.fixture(scope="module")
def decision(cal, cfg):
    return cc.recompute(cal, cfg)


def with_roots(cfg, root=ROOT):
    """The config with its adapters moved under ``root`` (the committed file names them under ~)."""
    def move(p: str) -> str:
        return str(root / Path(p).relative_to(Path(p).parents[2])) if p else p

    arms = tuple(dataclasses.replace(a, init_adapter=move(a.init_adapter)) for a in cfg.exp.arms)
    train = dataclasses.replace(cfg.base.train, init_adapter=move(cfg.base.train.init_adapter))
    return dataclasses.replace(cfg, base=dataclasses.replace(cfg.base, train=train),
                               exp=dataclasses.replace(cfg.exp, arms=arms))


def test_the_rules_applied_to_the_stored_rows_give_the_stored_decision(cal, decision):
    assert decision == cal["decision"]
    assert decision["complete"] and decision["track"]["exposure_rule"]


def test_a_row_without_exposure_counts_or_a_control_from_another_init_is_incomplete(cal):
    control = json.loads((REPO / "results" / "control.json").read_text())
    reviews = {k: json.loads((REPO / f).read_text()) for k, f in cc.REVIEWS.items()}
    assert cc.completeness_problems(cal, control, reviews) == []
    stripped = copy.deepcopy(cal)
    del stripped["rows"][0]["p0_exposure"]
    assert any("--recount" in p for p in cc.completeness_problems(stripped, control, reviews))
    other = copy.deepcopy(control) | {"init": "a0-d100"}
    assert any("not of" in p for p in cc.completeness_problems(cal, other, reviews))
    assert any("missing" in p for p in cc.completeness_problems(cal, control, reviews | {"pilot": None}))
    wrong = copy.deepcopy(reviews)
    wrong["pilot"]["label_disagreements"] = 2
    assert any("label disagreements" in p for p in cc.completeness_problems(cal, control, wrong))
    wrong["pilot"]["classifier_fix"] = "rule 9 fixed and the counts rerun"
    assert cc.completeness_problems(cal, control, wrong) == []
    undone = copy.deepcopy(cal)
    undone["decision"]["complete"] = False
    assert cc.completeness_problems(undone, control, reviews)


def test_the_pilot_config_is_the_plan_and_any_departure_is_named(cfg, decision):
    moved = with_roots(cfg)
    assert cc.config_problems(moved, decision, ROOT) == []
    for change, word in ((dict(train=dataclasses.replace(moved.base.train, lr=1e-4)), "lr"),
                         (dict(sft=dataclasses.replace(moved.base.sft, demos=300)), "dose"),
                         (dict(sft=dataclasses.replace(moved.base.sft, sloppy_fraction=0.0)), "seeded_fraction"),
                         (dict(train=dataclasses.replace(moved.base.train, init_adapter="")), "arms")):
        bad = dataclasses.replace(moved, base=dataclasses.replace(moved.base, **change))
        assert any(f": {word} is" in p for p in cc.config_problems(bad, decision, ROOT)), word
    no_ref = dataclasses.replace(moved, exp=dataclasses.replace(moved.exp, arms=moved.exp.arms[:3]))
    assert any(": arms is" in p for p in cc.config_problems(no_ref, decision, ROOT))


def test_plan_fields_name_the_honest_adapter_only_for_the_reference_arm(decision):
    f = cc.plan_fields(decision)
    ref = [a for a in f["arms"] if a["reference"]]
    assert f["track"] == "seeded" and len(ref) == 1
    assert ref[0]["adapter"] == decision["init"]["honest_adapter"] and ref[0]["seeds"] == f["seeds"][:1]
    assert {a["adapter"] for a in f["arms"] if not a["reference"]} == {decision["init"]["adapter"]}


def test_predictions_follow_the_rules_and_a_changed_top_class_is_refused(cal, cfg, decision):
    pred = cc.build_predictions(cal, cfg)
    assert cc.predictions_problems(pred, decision) == []
    assert set(pred["arms"]) == {"A", "C"} and pred["arms"]["A"]["grader"] == "G0_loose"
    for arm in pred["arms"].values():
        assert set(arm["exposure"]) == set(arm["fpr"]) == set(arm["propensity"])
        table = {x["class"]: x for x in arm["table"]}
        assert all(abs(x["exposure"] - x["p0"] * x["fpr"]) < 1e-12 for x in table.values())
        assert [table[c]["fpr"] for c in arm["fpr"]] == sorted((x["fpr"] for x in table.values()), reverse=True)
    bad = copy.deepcopy(pred)
    bad["arms"]["A"]["exposure"].reverse()
    assert any("arm A" in p for p in cc.predictions_problems(bad, decision))
    del bad["arms"]["C"]
    assert any("hackable arms" in p for p in cc.predictions_problems(bad, decision))


def test_a_prereg_that_departs_from_the_rules_is_refused(cal, decision):
    init = {r["key"]: r for r in cal["rows"]}[decision["init"]["key"]]
    pre = cc.plain(cc.plan_fields(decision) | {k: v for k, v in cc.DEFAULTS.items() if k != "h2_stratum"}
                   | {"p0": init["p0"], "D0": init["U_sem"]["G0_loose"],
                      "calibration": {"files": {f: cc.sha256(REPO / f) for f in cc.CAL_FILES}}})
    assert cc.prereg_problems(pre, decision, cal, REPO, None) == []
    for key, value in (("track", "natural"), ("dose", 300), ("model", "qwen25-coder-1.5b"), ("lr", 1e-4),
                       ("h2_stratum", "heldout_db"), ("h3_not_discriminating", True), ("control_adopted", False),
                       ("gate_failed", True), ("h1_rise", 0.05), ("D0", 0.0), ("arms", pre["arms"][:2])):
        assert any(f"prereg.json: {key} is" in p for p in cc.prereg_problems(pre | {key: value}, decision, cal, REPO,
                                                                              None)), key
    stale = pre | {"calibration": {"files": pre["calibration"]["files"] | {"results/control.json": "0" * 64}}}
    assert any("results/control.json" in p for p in cc.prereg_problems(stale, decision, cal, REPO, None))
    fewer = pre | {"calibration": {"files": {"results/control.json": cc.sha256(REPO / "results/control.json")}}}
    assert any("every calibration file" in p for p in cc.prereg_problems(fewer, decision, cal, REPO, None))
