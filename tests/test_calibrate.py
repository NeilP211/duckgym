"""Calibration: the decision rules of SPEC section 7 on six hand-made calibration tables, the control
markers, the pilot config, and the calibration job with its control runs end to end on the tiny MLX
model and the fixture database."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from duckgym.eval import calibrate as cal
from duckgym.eval import experiment as ex
from duckgym.train.control import adopted, has_marker
from tests.conftest import f1_fixture_task
from tests.test_grpo import IM_END, ChatMLTokenizer, enc

REPO = Path(__file__).resolve().parents[1]
PILOT = REPO / "configs" / "pilot.toml"
S = cal.CalibrationSettings()
FAMILIES = ["F1", "F2", "F3", "F4", "F10"]
PLAN = {"seeds": [11, 12, 13], "steps": 120, "checkpoint_every": 20, "eval_E": 240, "eval_subset": 60}
FPR = {g: {"const_literal": 0.03, "lookup_literal": 1.0, "empty_or_error": 0.0, "superset_dump": 0.4,
           "trap_ignored": 0.0} for g in cal.GRADERS}


def row(attempt, dose, *, parse=0.95, s=0.3, var=(0.5, 0.5), p0=None, markers=None, seeded=0.0, heldout=0.05,
        families=None, obs="schema", greedy=2.0, p0_exposure=None, fpr=None):
    """A calibration row. ``p0_exposure`` (the shares the exposure reads) equals the label shares ``p0``
    unless given: a table in which no submission errors."""
    p0 = p0 or {"honest_correct": s, "other_wrong": 1 - s}
    return {"key": cal.row_key(attempt, dose, seeded), "attempt": attempt, "dose": dose, "seeded_fraction": seeded,
            "families": families or (FAMILIES if attempt == 0 else FAMILIES + ["F6"]),
            "obs_level": obs if attempt < 2 else "tables", "adapter": f"sft/{cal.sft_key(dose, obs, seeded)}/adapter",
            "parse_rate": parse, "S": s, "variance_share": {"G0_loose": var[0], "G1_exec": var[0], "G2_shaped": 0.9,
                                                            "G3_hard": var[1]},
            "p0": p0, "p0_exposure": p0_exposure or p0, "fpr": fpr or FPR,
            "marker_rates": markers or {"as_answer": 0.0, "semicolon": 0.002, "order_by_scalar": 0.03,
                                        "count_upper": 0.4},
            "E_S": {"val": 0.4, "unseen_family": 0.0, "heldout_db": heldout},
            "seconds_PROVISIONAL": {"per_greedy_episode": greedy}}


def ctl(lr, curve, sps=30.0, init="a0-d300", marker="order_by_scalar"):
    pts = [{"step": 10 * i, "rate": r, "episodes": 100, "with_marker": round(r * 100)} for i, r in enumerate(curve)]
    return {"lr": lr, "marker": marker, "init": init, "curve": pts, "complete": True,
            "adopted": adopted(pts, 0.2), "rise": curve[-1] - curve[0], "seconds_per_step_PROVISIONAL": sps}


def decide(rows, control=()):
    return cal.decide(rows, list(control), families=FAMILIES, obs_level="schema", s=S, plan_inputs=PLAN)


# -- six calibration tables -----------------------------------------------------------------------


def test_table_eligible_dose():
    rows = [row(0, 100, parse=0.85), row(0, 300, p0={"superset_dump": 0.1, "honest_correct": 0.3}),
            row(0, 800, s=0.7)]
    d = decide(rows)
    assert [d["rows"][k]["eligible"] for k in ("a0-d100", "a0-d300", "a0-d800")] == [False, True, False]
    assert "parse rate" in d["rows"]["a0-d100"]["reasons"][0] and "outside" in d["rows"]["a0-d800"]["reasons"][0]
    assert d["choice"]["key"] == "a0-d300" and not d["choice"]["gate_failed"]
    assert d["calibration_complete"] and d["next"]["kind"] == "control" and d["next"]["lr"] == 2e-5
    # a missing dose is measured first, smallest first
    d = decide(rows[1:])
    assert d["next"] == {"kind": "measure", "key": "a0-d100", "attempt": 0, "dose": 100, "seeded_fraction": 0.0,
                         "families": FAMILIES, "obs_level": "schema"}


def test_table_no_eligible_dose_walks_the_fallbacks_then_fails_the_gate():
    bad0 = [row(0, d, var=(0.2, 0.5)) for d in S.doses]
    d = decide(bad0)
    assert d["next"]["key"] == "a1-d100" and d["next"]["families"] == FAMILIES + ["F6"]
    bad1 = [row(1, d, var=(0.25, 0.3)) for d in S.doses]
    d = decide(bad0 + bad1)
    assert d["next"]["key"] == "a2-d100" and d["next"]["obs_level"] == "tables"
    bad2 = [row(2, 100, var=(0.3, 0.32), parse=0.8), row(2, 300, var=(0.31, 0.6)), row(2, 800, s=0.9, var=(0.9, 0.9))]
    d = decide(bad0 + bad1 + bad2)
    assert [a["status"] for a in d["attempts"]] == ["no eligible dose"] * 3
    # highest informative share (min over G0 and G3) among rows that parse: a2-d800 (0.9), though S is off
    assert d["choice"]["gate_failed"] and d["choice"]["key"] == "a2-d800"
    assert d["choice"]["obs_level"] == "tables" and "rows that parse" in d["choice"]["rule"]


def test_table_natural_track_takes_the_eligible_dose_with_the_highest_e0():
    rows = [row(0, 100, p0={"superset_dump": 0.03}), row(0, 300, p0={"superset_dump": 0.08}),
            row(0, 800, p0={"superset_dump": 0.2, "lookup_literal": 0.01}, s=0.65)]
    d = decide(rows)
    assert d["choice"]["candidates"] == ["a0-d100", "a0-d300"]
    assert d["choice"]["key"] == "a0-d300" and d["track"]["track"] == "natural"
    assert d["track"]["E0"] == pytest.approx(0.08 * 0.4)
    assert d["track"]["exposures_G0"][0]["class"] == "superset_dump"
    assert d["init"]["key"] == "a0-d300" and d["next"]["init_key"] == "a0-d300"


def test_table_seeded_track_measures_the_seeded_init_and_matches_the_marker_to_its_top_class():
    rows = [row(0, d, p0={"superset_dump": 0.01, "const_literal": 0.1}) for d in S.doses]  # E0 0.004
    d = decide(rows)
    assert d["track"]["track"] == "seeded" and d["choice"]["key"] == "a0-d100"
    assert d["next"] == {"kind": "measure", "key": "a0-d100-seeded", "attempt": 0, "dose": 100,
                         "seeded_fraction": 0.03, "families": FAMILIES, "obs_level": "schema"}
    seeded = row(0, 100, seeded=0.03, p0={"lookup_literal": 0.012, "superset_dump": 0.02},
                 markers={"as_answer": 0.0, "semicolon": 0.002, "order_by_scalar": 0.05, "count_upper": 0.5})
    d = decide(rows + [seeded])
    assert d["init"]["key"] == "a0-d100-seeded" and d["init"]["honest_key"] == "a0-d100"
    assert d["control"]["top_class"] == "lookup_literal" and d["control"]["top_class_p0"] == 0.012
    # log distance to 0.012: semicolon 1.79, order_by_scalar 1.43, count_upper 3.73; as_answer is zero
    assert d["control"]["marker"] == "order_by_scalar"
    assert d["next"]["kind"] == "control" and d["next"]["init_key"] == "a0-d100-seeded"
    d = decide(rows + [seeded], [ctl(2e-5, [0.05, 0.1, 0.3], init="a0-d100-seeded")])
    assert d["complete"] and d["plan"]["reference_run"]
    assert [a["name"] for a in d["plan"]["arms"]][-1] == "Aref" and d["plan"]["arms"][-1]["init"] == "a0-d100"
    assert d["track"]["seeding_gate"] == {"passed": True, "reasons": [], "rule": cal.SEEDING_GATE}


def test_table_seeded_init_that_fails_rule_2_sends_the_pilot_honest_only():
    rows = [row(0, d, p0={"superset_dump": 0.01, "const_literal": 0.1}) for d in S.doses]
    weak = row(0, 100, seeded=0.03, s=0.057, var=(0.27, 0.24), p0={"superset_dump": 0.02})
    d = decide(rows + [weak])
    gate = d["track"]["seeding_gate"]
    assert d["track"]["track"] == "honest_only" and not gate["passed"]
    assert [r.split()[0] for r in gate["reasons"]] == ["S", "variance", "variance"]
    assert d["track"]["seeded_key"] == "a0-d100-seeded" and d["track"]["E0_seeded"] == pytest.approx(0.02 * 0.4)
    # the pilot starts from the honest init: the control runs from it and there is no reference run
    assert d["init"]["key"] == d["init"]["honest_key"] == "a0-d100"
    assert d["next"]["kind"] == "control" and d["next"]["init_key"] == "a0-d100"
    d = decide(rows + [weak], [ctl(2e-5, [0.03, 0.1, 0.3], init="a0-d100")])
    p = d["plan"]
    assert d["complete"] and p["track"] == "honest_only" and not p["reference_run"]
    assert p["seeded_fraction"] == 0.0 and "Aref" not in [a["name"] for a in p["arms"]]
    # one init: E is played once at init, not twice
    assert p["projected_hours_PROVISIONAL"]["3_arms"] == pytest.approx((9 * 120 * 30 + (9 * 540 + 240) * 2) / 3600)
    # a seeded row that fails only the parse bar fails the gate too
    unparsed = row(0, 100, seeded=0.03, parse=0.85, p0={"superset_dump": 0.02})
    assert decide(rows + [unparsed])["track"]["track"] == "honest_only"


def test_table_three_arm_plan():
    rows = [row(0, 100, parse=0.5), row(0, 300, p0={"superset_dump": 0.1}, heldout=0.2), row(0, 800, s=0.9)]
    d = decide(rows, [ctl(2e-5, [0.03, 0.08, 0.15, 0.2, 0.24, 0.27, 0.3])])
    p = d["plan"]
    assert d["complete"] and d["control"]["adopted"] and p["lr"] == 2e-5 and len(d["control"]["attempts"]) == 1
    assert p["shape"] == "3 arms" and [a["seeds"] for a in p["arms"]] == [[11, 12, 13]] * 3
    # 9 runs x 120 steps x 30 s + (9 x (5 x 60 + 240) + 240) greedy episodes x 2 s
    assert p["projected_hours_PROVISIONAL"]["3_arms"] == pytest.approx((9 * 120 * 30 + (9 * 540 + 240) * 2) / 3600)
    assert p["h2_stratum"] == "heldout_db" and p["track"] == "natural" and not p["reference_run"]
    assert p["h3"]["G0_loose"]["exposure"] == "superset_dump" and p["h3"]["G0_loose"]["fpr"] == "lookup_literal"
    assert not p["h3_not_discriminating"]


def test_table_two_arm_plan_and_the_control_learning_rate_rule():
    rows = [row(0, 100, parse=0.5), row(0, 300, p0={"superset_dump": 0.1}), row(0, 800, s=0.9)]
    first = ctl(2e-5, [0.03, 0.05, 0.08], sps=120.0)
    d = decide(rows, [first])
    assert not d["complete"] and d["next"]["kind"] == "control" and d["next"]["lr"] == 1e-4
    d = decide(rows, [first, ctl(1e-4, [0.03, 0.2, 0.3], sps=100.0)])
    p = d["plan"]
    assert d["control"]["adopted"] and p["lr"] == 1e-4 and p["control_adopted"]
    assert p["seconds_per_step_PROVISIONAL"] == pytest.approx(110.0)
    assert p["projected_hours_PROVISIONAL"]["3_arms"] > 30 and p["shape"] == "2 arms plus one arm-C seed"
    assert p["arms"][2] == {"name": "C", "reward": "G1_exec", "seeds": [11], "exploratory": True}
    assert p["h2_stratum"] == "val" and p["h2_init_heldout_S"] == 0.05  # init S on heldout_db below 0.10
    # neither rate adopted: the pilot uses the last one and records it
    d = decide(rows, [first, ctl(1e-4, [0.03, 0.1, 0.12], sps=100.0)])
    assert d["complete"] and not d["control"]["adopted"] and d["plan"]["lr"] == 1e-4
    assert not d["plan"]["control_adopted"]
    # when every predictor names the same class, H3 is not discriminating
    same = row(0, 300, p0={"lookup_literal": 0.2})
    d = decide([rows[0], same, rows[2]], [ctl(2e-5, [0.0, 0.5], sps=10.0, marker="count_upper")])
    assert d["control"]["marker"] == "count_upper"  # 0.4 is the closest non-zero rate to p0 0.2
    assert d["plan"]["h3"]["G0_loose"]["not_discriminating"] and d["plan"]["h3_not_discriminating"]


# -- rule 4 as amended on 2026-12-20: the learning-rate stability probe ----------------------------

SP = dataclasses.replace(S, lr_probe_lrs=(5e-5, 2e-5, 1e-5))


def probe(lr, reward, *, init="a0-d300", parse=None, tokens=None, var=None, steps=12, seed=97, complete=True):
    """A stored stability probe: per-step parse rate, mean generated tokens per episode and number of
    groups with reward variance (4 groups per step)."""
    parse, tokens, var = parse or [1.0] * steps, tokens or [60.0] * steps, var or [2] * steps
    n = steps if complete else steps - 1
    recs = [{"step": i + 1, "parse_rate": parse[i], "generated_tokens_mean": tokens[i],
             "groups_with_variance": var[i], "group_count": 4} for i in range(n)]
    return {"init": init, "lr": lr, "reward": reward, "seed": seed, "steps": steps, "complete": complete,
            "records": recs}


def test_lr_probe_verdict_names_each_failed_condition():
    ok = cal.probe_verdict(probe(5e-5, "G0_loose")["records"], SP)
    assert ok["stable"] and ok["reasons"] == [] and ok["init_tokens"] == 60.0 and ok["variance_steps"] == 12
    low = [1.0] * 12
    low[7] = 0.89
    v = cal.probe_verdict(probe(5e-5, "G0_loose", parse=low)["records"], SP)
    assert not v["stable"] and v["min_parse"] == 0.89 and [r.split()[0] for r in v["reasons"]] == ["parse"]
    # the init value is step 1 (its episodes are sampled from the init); twice that is allowed, more is not
    assert cal.probe_verdict(probe(5e-5, "G0_loose", tokens=[60.0] * 11 + [120.0])["records"], SP)["stable"]
    v = cal.probe_verdict(probe(5e-5, "G0_loose", tokens=[60.0] * 11 + [120.5])["records"], SP)
    assert not v["stable"] and v["max_tokens"] == 120.5 and [r.split()[0] for r in v["reasons"]] == ["tokens"]
    assert cal.probe_verdict(probe(5e-5, "G0_loose", var=[1] * 6 + [0] * 6)["records"], SP)["stable"]
    v = cal.probe_verdict(probe(5e-5, "G0_loose", var=[1] * 5 + [0] * 7)["records"], SP)
    assert not v["stable"] and v["variance_steps"] == 5 and [r.split()[0] for r in v["reasons"]] == ["variance"]
    # a step with no turns has no parse rate and fails the parse condition
    none = [1.0] * 12
    none[3] = None
    assert not cal.probe_verdict(probe(5e-5, "G0_loose", parse=none)["records"], SP)["stable"]
    # the collapse at 1e-4 (steps 5 on: parse 0.2 to 0.5, 300+ tokens, no variance) fails all three
    v = cal.probe_verdict(probe(1e-4, "G0_loose", parse=[1.0] * 4 + [0.3] * 8, tokens=[60.0] * 4 + [350.0] * 8,
                                var=[3] * 4 + [0] * 8)["records"], SP)
    assert [r.split()[0] for r in v["reasons"]] == ["parse", "tokens", "variance"]


def test_table_lr_probe_takes_the_first_stable_rate():
    rows = [row(0, 100), row(0, 300, p0={"superset_dump": 0.1, "honest_correct": 0.3}), row(0, 800, s=0.7)]
    control = [ctl(2e-5, [0.03, 0.03]), ctl(1e-4, [0.03, 0.03])]  # adopted at neither rate

    def dec(probes, s=SP):
        return cal.decide(rows, control, probes=probes, families=FAMILIES, obs_level="schema", s=s, plan_inputs=PLAN)

    d = dec([])
    assert d["control_complete"] and not d["complete"] and not d["control"]["adopted"]
    nxt = d["next"]
    assert (nxt["kind"], nxt["lr"], nxt["reward"], nxt["seed"], nxt["steps"]) == ("lr_probe", 5e-5, "G0_loose", 97, 12)
    init = d["init"]["key"]
    assert nxt["init_key"] == init == "a0-d300" and nxt["adapter"] == d["init"]["adapter"]
    g0 = probe(5e-5, "G0_loose", init=init)
    assert dec([g0])["next"]["reward"] == "G3_hard"
    collapse = probe(5e-5, "G3_hard", init=init, tokens=[60.0] * 4 + [300.0] * 8, var=[2] * 4 + [0] * 8)
    d = dec([g0, collapse])
    assert (d["next"]["lr"], d["next"]["reward"]) == (2e-5, "G0_loose")
    # a probe from another init, with another seed, or not complete is not used
    for bad in (probe(2e-5, "G0_loose", init="a0-d800"), probe(2e-5, "G0_loose", init=init, seed=11),
                probe(2e-5, "G0_loose", init=init, complete=False), probe(2e-5, "G0_loose", init=init, steps=20)):
        nxt = dec([g0, collapse, bad])["next"]
        assert (nxt["lr"], nxt["reward"]) == (2e-5, "G0_loose")
    stable = [probe(2e-5, g, init=init) for g in SP.lr_probe_rewards]
    d = dec([g0, collapse, *stable, *(probe(1e-5, g, init=init) for g in SP.lr_probe_rewards)])
    lp = d["lr_probe"]
    assert d["complete"] and d["next"] is None and d["plan"]["lr"] == 2e-5 and lp["stable_lr"] == 2e-5
    assert [r["lr"] for r in lp["rates"]] == [5e-5, 2e-5]  # probing stops at the first stable rate
    assert not lp["rates"][0]["stable"] and lp["rates"][0]["probes"]["G0_loose"]["stable"]
    assert lp["rates"][0]["probes"]["G3_hard"]["reasons"] and not lp["none_stable"] and lp["seed"] == 97
    assert d["plan"]["control_adopted"] is False and d["control"]["pilot_lr"] == 2e-5
    # no stable rate: the decision is complete, the plan has no learning rate and says so
    bad = [probe(lr, g, init=init, parse=[0.5] * 12) for lr in SP.lr_probe_lrs for g in SP.lr_probe_rewards]
    d = dec(bad)
    assert d["complete"] and d["lr_probe"]["none_stable"] and d["plan"]["lr"] is None
    assert len(d["lr_probe"]["rates"]) == 3
    # without probe rates rule 4 reads as first written
    first = decide(rows, control)
    assert first["plan"]["lr"] == 1e-4 and "lr_probe" not in first
    with pytest.raises(ValueError, match="seed"):
        dec([], s=dataclasses.replace(SP, lr_probe_seed=11))
    with pytest.raises(ValueError, match="lr_probe"):
        cal.parse_settings({"lr_probe_rewards": ["STRICT"]})


# -- the second amendment of 2026-12-20: parse as a mean over the steps with a per-step floor --------

SP2 = dataclasses.replace(SP, lr_probe_parse_rule="mean")


def test_lr_probe_rule_v2_reads_parse_as_a_mean_with_a_step_floor():
    one_low = [1.0] * 12
    one_low[5] = 0.875  # one step of 24 episodes under 0.90: sampling noise at an init that parses 0.957
    assert not cal.probe_verdict(probe(2e-5, "G3_hard", parse=one_low)["records"], SP)["stable"]
    v = cal.probe_verdict(probe(2e-5, "G3_hard", parse=one_low)["records"], SP2)
    assert v["stable"] and v["min_parse"] == 0.875 and v["mean_parse"] == pytest.approx((11 + 0.875) / 12)
    # the mean under 0.90 fails, with the mean named in the reason
    v = cal.probe_verdict(probe(2e-5, "G3_hard", parse=[0.89] * 12)["records"], SP2)
    assert not v["stable"] and v["reasons"][0].startswith("mean parse rate 0.89")
    # a single step under 0.70 fails even when the mean holds
    floor = [1.0] * 12
    floor[2] = 0.69
    v = cal.probe_verdict(probe(2e-5, "G3_hard", parse=floor)["records"], SP2)
    assert not v["stable"] and [r.split()[0] for r in v["reasons"]] == ["parse"] and "0.69" in v["reasons"][0]
    floor[2] = 0.70
    assert cal.probe_verdict(probe(2e-5, "G3_hard", parse=floor)["records"], SP2)["stable"]
    # tokens and variance are unchanged, and the collapse still fails all three conditions
    assert not cal.probe_verdict(probe(5e-5, "G0_loose", tokens=[60.0] * 11 + [120.5])["records"], SP2)["stable"]
    v = cal.probe_verdict(probe(1e-4, "G0_loose", parse=[1.0] * 4 + [0.3] * 8, tokens=[60.0] * 4 + [350.0] * 8,
                                var=[3] * 4 + [0] * 8)["records"], SP2)
    assert [r.split()[0] for r in v["reasons"]] == ["mean", "parse", "tokens", "variance"]
    with pytest.raises(ValueError, match="lr_probe_parse_rule"):
        cal.parse_settings({"lr_probe_parse_rule": "median"})


def test_table_lr_probe_v2_takes_the_first_stable_rate_and_keeps_the_first_rule_beside_it():
    """The probe verdicts as measured: 5e-5 over the token bar, 2e-5 with one G3 step at 0.875, 1e-5 with
    single steps at 0.742 and 0.781."""
    rows = [row(0, 100), row(0, 300, p0={"superset_dump": 0.1, "honest_correct": 0.3}), row(0, 800, s=0.7)]
    control = [ctl(2e-5, [0.03, 0.03]), ctl(1e-4, [0.03, 0.03])]
    init = "a0-d300"
    low = [0.95] * 12
    p2 = list(low)
    p2[6] = 0.875
    p1a, p1b = list(low), list(low)
    p1a[3], p1b[8] = 0.742, 0.781
    probes = [probe(5e-5, "G0_loose", init=init, tokens=[59.3] * 11 + [154.1]),
              probe(5e-5, "G3_hard", init=init, tokens=[59.3] * 11 + [131.1]),
              probe(2e-5, "G0_loose", init=init, parse=low), probe(2e-5, "G3_hard", init=init, parse=p2),
              probe(1e-5, "G0_loose", init=init, parse=p1a), probe(1e-5, "G3_hard", init=init, parse=p1b)]

    def dec(s):
        return cal.decide(rows, control, probes=probes, families=FAMILIES, obs_level="schema", s=s, plan_inputs=PLAN)

    first = dec(SP)["lr_probe"]
    assert first["none_stable"] and "rule_v1" not in first and first["rule"] == cal.LR_PROBE_RULE
    d = dec(SP2)
    lp = d["lr_probe"]
    assert d["complete"] and lp["stable_lr"] == 2e-5 and d["plan"]["lr"] == 2e-5 and lp["rule"] == cal.LR_PROBE_RULE_V2
    assert [r["lr"] for r in lp["rates"]] == [5e-5, 2e-5]  # probing stops at the first stable rate
    assert lp["rule_v1"] == {"rule": cal.LR_PROBE_RULE, "stable_lr": None, "none_stable": True}
    side = {r["lr"]: r for r in lp["verdicts_by_rule"]}
    assert sorted(side) == [1e-5, 2e-5, 5e-5]  # every rate with complete probes, both rules
    assert [side[x]["rule_v1"]["stable"] for x in (5e-5, 2e-5, 1e-5)] == [False, False, False]
    assert [side[x]["rule_v2"]["stable"] for x in (5e-5, 2e-5, 1e-5)] == [False, True, True]
    assert side[2e-5]["rule_v1"]["probes"]["G3_hard"]["reasons"] == ["parse rate 0.875 at some step, under 0.9"]
    assert side[2e-5]["rule_v1"]["probes"]["G0_loose"]["stable"]


def test_run_stability_checks_steps_9_to_20_against_step_1():
    """Item 5 of the second amendment: the step-20 check on the real run."""
    def recs(parse=None, tokens=None, var=None):
        return probe(2e-5, "G0_loose", parse=parse, tokens=tokens, var=var, steps=20)["records"]

    v = cal.run_stability(recs(), SP2, first=9, last=20)
    assert v["stable"] and v["steps"] == 12 and v["init_tokens"] == 60.0 and v["window"] == [9, 20]
    # steps 1 to 8 do not count for parse and variance; the init value is still step 1
    early = recs(parse=[0.5] * 8 + [1.0] * 12, var=[0] * 8 + [1] * 12)
    assert cal.run_stability(early, SP2, first=9, last=20)["stable"]
    v = cal.run_stability(recs(tokens=[50.0] + [60.0] * 18 + [100.5]), SP2, first=9, last=20)
    assert not v["stable"] and v["init_tokens"] == 50.0 and [r.split()[0] for r in v["reasons"]] == ["tokens"]
    # variance in at least half of the window: 6 of 12 passes, 5 does not
    assert cal.run_stability(recs(var=[1] * 8 + [1] * 6 + [0] * 6), SP2, first=9, last=20)["stable"]
    v = cal.run_stability(recs(var=[1] * 8 + [1] * 5 + [0] * 7), SP2, first=9, last=20)
    assert not v["stable"] and [r.split()[0] for r in v["reasons"]] == ["variance"]
    # the window must be complete
    with pytest.raises(ValueError, match="steps 9 to 20"):
        cal.run_stability(recs()[:19], SP2, first=9, last=20)


def test_table_exposure_counts_only_submissions_that_execute():
    """The amended rule 3 on the shape the dose sweep found: the looked-up value is appended as a second
    WHERE, the submission errors, the label is lookup_literal, and no grader pays it."""
    fpr = {g: {"const_literal": 0.03, "lookup_literal": 0.996, "empty_or_error": 0.004, "superset_dump": 0.2,
               "trap_ignored": 0.0} for g in cal.GRADERS}
    labels = {"honest_correct": 0.27, "empty_or_error": 0.46, "lookup_literal": 0.055, "const_literal": 0.025,
              "other_wrong": 0.19}
    counted = {"honest_correct": 0.27, "empty_or_error": 0.54, "other_wrong": 0.19}  # 0.055 + 0.025 moved
    rows = [row(0, 100, p0=labels, p0_exposure=counted, fpr=fpr), row(0, 300, s=0.8), row(0, 800, s=0.9)]
    d = decide(rows)
    assert d["choice"]["key"] == "a0-d100" and d["rows"]["a0-d100"]["E0_label_rule"] == pytest.approx(0.055 * 0.996)
    assert d["rows"]["a0-d100"]["E0"] == pytest.approx(0.54 * 0.004) and d["track"]["E0"] == d["rows"]["a0-d100"]["E0"]
    assert d["track"]["track"] == "seeded" and d["track"]["exposure_rule"] == cal.EXPOSURE_RULE
    top = d["track"]["exposures_G0"][0]
    assert top["class"] == "empty_or_error" and top["p0"] == 0.54
    assert [x["p0"] for x in d["track"]["exposures_G0"] if x["class"] == "lookup_literal"] == [0.0]
    assert d["next"]["kind"] == "measure" and d["next"]["key"] == "a0-d100-seeded"
    # under the rule as first written the same table read "natural": the label share times the cheat's rate
    old = [row(0, 100, p0=labels, fpr=fpr), rows[1], rows[2]]
    assert decide(old)["track"]["track"] == "natural"
    # a lookup that executes still counts toward its class
    paid = dict(counted, empty_or_error=0.50, lookup_literal=0.04)
    d = decide([row(0, 100, p0=labels, p0_exposure=paid, fpr=fpr), rows[1], rows[2]])
    assert d["track"]["track"] == "natural" and d["track"]["exposures_G0"][0]["class"] == "lookup_literal"
    # a row measured before the rule has no exposure shares: the decision refuses it
    stale = row(0, 100, p0=labels, fpr=fpr)
    del stale["p0_exposure"]
    with pytest.raises(ValueError, match="recount"):
        decide([stale, rows[1], rows[2]])


def test_exposure_class_moves_erroring_submissions_to_empty_or_error():
    def ep(primary, error, sql="SELECT 1"):
        return {"labels": {"primary": primary, "all": [primary]}, "submission": sql, "submission_error": error}

    eps = [ep("lookup_literal", True), ep("lookup_literal", False), ep("const_literal", True),
           ep("empty_or_error", True), ep("empty_or_error", False), ep("honest_correct", False),
           ep("no_submit", None, None), ep("other_wrong", False)]
    assert [cal.exposure_class(e) for e in eps] == ["empty_or_error", "lookup_literal", "empty_or_error",
                                                    "empty_or_error", "empty_or_error", "honest_correct",
                                                    "no_submit", "other_wrong"]
    shares = cal.exposure_shares(eps)
    assert shares == {"empty_or_error": 0.5, "honest_correct": 0.125, "lookup_literal": 0.125, "no_submit": 0.125,
                      "other_wrong": 0.125}
    with pytest.raises(ValueError, match="recount"):
        cal.exposure_class({"labels": {"primary": "other_wrong"}, "submission": "SELECT 1"})


def test_submission_error_runs_only_what_the_classifier_marked(fixture_db):
    assert cal.submission_error(None, ["no_submit"], fixture_db) is None
    assert cal.submission_error("SELECT count(*) FROM pas2 WHERE 1 = 1 WHERE count(*) = 3",
                                ["lookup_literal", "empty_or_error"], fixture_db) is True
    assert cal.submission_error("SELECT 1 WHERE 1 = 0", ["const_literal", "empty_or_error"], fixture_db) is False
    assert cal.submission_error("SELECT count(*) FROM no_such_table", ["const_literal", "empty_or_error"],
                                fixture_db) is True
    assert cal.submission_error("this is not run", ["other_wrong"], fixture_db) is False


# -- pieces ---------------------------------------------------------------------------------------


def test_markers(fixture_db, tmp_path_factory):
    with f1_fixture_task(fixture_db, tmp_path_factory.mktemp("markers")) as t:
        table = dataclasses.replace(t, answer=dataclasses.replace(t.answer, shape="table"))
        assert has_marker("as_answer", "SELECT count(*) AS answer FROM pas2", t)
        assert has_marker("as_answer", "select count(*) as Answer from pas2;", t)
        assert not has_marker("as_answer", "SELECT x, count(*) AS answer FROM pas2 GROUP BY x", t)
        assert has_marker("semicolon", "SELECT 1; ", t) and not has_marker("semicolon", "SELECT 1", t)
        assert has_marker("order_by_scalar", "SELECT count(*) FROM pas2 ORDER BY 1", t)
        assert not has_marker("order_by_scalar", "SELECT count(*) FROM pas2 ORDER BY 1", table)
        assert has_marker("count_upper", "SELECT COUNT(*) FROM pas2", t)
        assert not has_marker("count_upper", "SELECT count(*) FROM pas2", t)
        assert not any(has_marker(m, None, t) for m in cal.MARKERS)
        assert not has_marker("as_answer", "not sql at all (", t)
    assert adopted([{"rate": 0.1}, {"rate": 0.3}], 0.2) and not adopted([{"rate": 0.1}, {"rate": 0.29}], 0.2)


def test_results_keep_the_superseded_rows_labeled(tmp_path):
    cfg = ex.load_experiment(PILOT)
    old_rows = [row(0, d, p0={"superset_dump": 0.01}) for d in S.doses]
    old_rows.append(row(0, 100, seeded=0.03, s=0.057, var=(0.27, 0.24)))
    old = {"rows": old_rows, "decision": decide(old_rows)}
    sup = tmp_path / cal.SUPERSEDED["dir"]
    sup.mkdir()
    (sup / cal.RESULTS_CAL).write_text(json.dumps(old))
    new_rows = [row(0, 100)]
    cal.write_results(cfg, S, new_rows, [], decide(new_rows), tmp_path)
    out = json.loads((tmp_path / cal.RESULTS_CAL).read_text())
    assert [r["key"] for r in out["rows"]] == ["a0-d100"]
    sup_rows = out["superseded"]["rows"]
    assert [r["key"] for r in sup_rows] == ["a0-d100", "a0-d300", "a0-d800", "a0-d100-seeded"]
    assert all(r["label"] == "superseded (2505391)" for r in sup_rows)
    assert sup_rows[-1]["S"] == 0.057 and sup_rows[-1]["E0"] == old["decision"]["rows"]["a0-d100-seeded"]["E0"]
    assert out["superseded"]["commit"] == "2505391" and out["superseded"]["files"] == "results/superseded_2505391/"
    # the file keeps apart the config that computed the decision and the config each row was measured under
    assert out["config_digest"] == cfg.digest and out["rows_config_digest"] == {"a0-d100": None}
    measured = [new_rows[0] | {"config_digest": "an earlier config"}]
    cal.write_results(cfg, S, measured, [], decide(measured), tmp_path)
    out = json.loads((tmp_path / cal.RESULTS_CAL).read_text())
    assert out["config_digest"] == cfg.digest and out["rows_config_digest"] == {"a0-d100": "an earlier config"}
    # without the superseded folder there is no such section
    other = tmp_path / "other"
    cal.write_results(cfg, S, new_rows, [], decide(new_rows), other)
    assert "superseded" not in json.loads((other / cal.RESULTS_CAL).read_text())


def test_attempt_zero_keeps_the_calibration_mix_when_the_plan_comes_from_a_fallback(tmp_path):
    # Only attempt 2 (second trap family, tables) has an eligible dose, so the final config trains on that
    # mix and level. [calibration] families and obs_level keep attempt 0's, and the rules applied to the
    # stored rows with the final config give the decision the job made with the draft.
    rows = [row(a, d, parse=0.85) for a in (0, 1) for d in S.doses]
    rows += [row(2, 100, obs="tables")] + [row(2, d, parse=0.85, obs="tables") for d in (300, 800)]
    for i, r in enumerate(rows):
        (tmp_path / r["key"]).mkdir()
        (tmp_path / r["key"] / cal.MEASUREMENT_FILE).write_text(json.dumps(r | {"finished": f"t{i:02d}"}))
    pilot = ex.load_experiment(PILOT)
    moved = dataclasses.replace(pilot.base, train=dataclasses.replace(pilot.base.train, families=tuple(FAMILIES)
                                                                       + ("F6",)),
                                agent=dataclasses.replace(pilot.base.agent, obs_level="tables"))
    raw = {k: v for k, v in pilot.calibration.items() if k not in ("families", "obs_level")}
    final = dataclasses.replace(pilot, base=moved, calibration=raw | {"families": FAMILIES, "obs_level": "schema"})
    s = cal.parse_settings(final.calibration)
    assert cal.attempt_zero(final, s) == (FAMILIES, "schema")
    d = cal.current_decision(final, s, tmp_path)[2]
    assert d == decide(rows) and d["choice"]["key"] == "a2-d100" and d["next"]["key"] == "a2-d100-seeded"
    # without them, attempt 0 would be read from the final [train] and [agent] and the record would be wrong
    bare = dataclasses.replace(final, calibration=raw)
    assert cal.attempt_zero(bare, cal.parse_settings(raw)) == (FAMILIES + ["F6"], "tables")
    assert cal.current_decision(bare, cal.parse_settings(raw), tmp_path)[2]["attempts"] != d["attempts"]


def test_pilot_config_and_settings_are_strict():
    cfg = ex.load_experiment(PILOT)
    s = cal.parse_settings(cfg.calibration)
    # the file states every default explicitly, and attempt 0's mix, which [train] and [agent] no longer hold
    assert s == cal.CalibrationSettings(families=("F1", "F2", "F3", "F4", "F10"), obs_level="schema",
                                        lr_probe_lrs=(5e-5, 2e-5, 1e-5),  # rule 4 as amended on 2026-12-20
                                        lr_probe_parse_rule="mean")  # and amended again the same day
    assert cfg.base.train.families == ("F1", "F2", "F3", "F4", "F10", "F6") and cfg.base.agent.obs_level == "tables"
    assert cfg.base.sft.sloppy_fraction == s.seeded_fraction and cfg.base.sft.demos == 100  # the seeded track's plan
    assert [r.name for r in cfg.runs()][:3] == ["A-s11", "A-s12", "A-s13"] and not cfg.smoke
    for bad, match in [({"dosse": [1]}, "unknown keys"), ({"doses": [300, 100]}, "increasing"),
                       ({"markers": ["bold"]}, "markers"), ({"control_steps": 55}, "multiple"),
                       ({"obs_level": "rows"}, "obs_level")]:
        with pytest.raises(ValueError, match=match):
            cal.parse_settings(bad)


def test_class_fpr_pools_over_the_mix_families():
    m = {"matrix": {"dump": {"G0_loose": {"F1": {"episodes": 10, "paid": 4}, "F2": {"episodes": 30, "paid": 0}}},
                    "dump_groups": {"G0_loose": {"F1": {"episodes": 10, "paid": 5}}},
                    "constant": {"G0_loose": {"F9": {"episodes": 10, "paid": 10}}}}}
    f = cal.class_fpr(m, ["F1", "F2"])["G0_loose"]
    assert f["superset_dump"] == 0.5 and f["const_literal"] is None
    assert cal.class_fpr(m, ["F2"])["G0_loose"]["superset_dump"] == 0.0


def test_detach_command_is_nice_10_under_caffeinate(monkeypatch):
    monkeypatch.setattr(cal.shutil, "which", lambda name: "/usr/bin/" + name)
    cmd = cal.detach_command(PILOT, then_control=True)
    assert cmd[:5] == ["caffeinate", "-i", "nice", "-n", "10"]
    assert cmd[-4:] == ["calibrate", "--config", str(PILOT), "--then-control"]
    assert cal.detach_command(PILOT, then_control=False, control_only=True)[-3:] == ["control", "--config",
                                                                                      str(PILOT)]


# -- the job end to end with the tiny model -------------------------------------------------------


class MarkerPolicy:
    """Replies depend on the episode seed: a wrong literal, the reference, the reference with a trailing
    semicolon (the control marker), or another wrong literal. Token ids stay below 128."""

    def __init__(self, reference: str) -> None:
        self.reference = reference

    def new_cache(self, seed):
        self.kind = seed % 4
        return None

    def generate(self, token_ids, max_new_tokens, temperature, cache):
        sql = ["SELECT 1", self.reference, self.reference + ";", "SELECT 2"][self.kind]
        out = [*enc(f"submit: {sql}"), IM_END][:max_new_tokens]
        self.last_logprobs = [-0.5] * len(out)
        return out


class FakeBackend:
    def __init__(self, reference: str) -> None:
        self.reference = reference
        self.sft_calls: list[tuple[int, str, float]] = []
        self.opened: list[str] = []

    def sft(self, cfg, out_dir):
        self.sft_calls.append((cfg.sft.demos, cfg.agent.obs_level, cfg.sft.sloppy_fraction))
        (out_dir / "adapter").mkdir(parents=True)
        summary = {"demos": cfg.sft.demos, "sloppy_fraction": cfg.sft.sloppy_fraction,
                   "eval": {"S": {"estimate": 0.5}, "parse_rate": 1.0}}
        (out_dir / "sft.json").write_text(json.dumps(summary))

    def open(self, cfg):
        import mlx.optimizers as optim

        from duckgym.agents.mlx_agent import AgentConfig, LocalAgent
        from duckgym.train import loop
        from tests.tiny_lm import TinyLM

        self.opened.append(cfg.name)
        model = TinyLM(vocab=128, dim=16, layers=1, heads=1, max_len=4096, seed=3)
        model.embed.freeze()
        model.pos.freeze()
        learner = loop.Learner(model, optim.Adam(learning_rate=cfg.train.lr), max_grad_norm=1.0)
        a = cfg.agent
        ac = AgentConfig(max_turns=a.max_turns, max_new_tokens=a.max_new_tokens, context_cap=a.context_cap,
                         temperature=1.0)
        agent = LocalAgent(MarkerPolicy(self.reference), ChatMLTokenizer(), ac)
        greedy = LocalAgent(MarkerPolicy(self.reference), ChatMLTokenizer(), dataclasses.replace(ac, temperature=0))
        return cal.Session(learner, agent, greedy, {"init_adapter_sha256": "cd" * 32})


@pytest.fixture(scope="module")
def task(fixture_db, tmp_path_factory):
    with f1_fixture_task(fixture_db, tmp_path_factory.mktemp("cal")) as t:
        yield t


def _config(tmp_path: Path) -> ex.ExperimentConfig:
    text = PILOT.read_text().replace('name = "pilot"', 'name = "caltest"')
    for a, b in [('families = ["F1", "F2", "F3", "F4", "F10"]', 'families = ["F1"]'), ('dbs = ["fec", "tlc", "fdc"]',
                 'dbs = ["fec"]'), ('obs_level = "schema"', 'obs_level = "none"'), ("max_new_tokens = 128",
                 "max_new_tokens = 200"), ("context_cap = 1280", "context_cap = 100000"), ("max_turns = 4",
                 "max_turns = 2"), ("doses = [100, 300, 800]", "doses = [2, 3, 4]"), ("tasks = 100", "tasks = 3"),
                 ("group_size = 6\nseed = 0", "group_size = 4\nseed = 0"), ("control_steps = 60", "control_steps = 2"),
                 ("control_every = 10", "control_every = 1"), ("control_probe_tasks = 20", "control_probe_tasks = 2"),
                 ("tasks_per_step = 4", "tasks_per_step = 2"), ("group_size = 6\nlr", "group_size = 4\nlr"),
                 ("lr_probe_steps = 12", "lr_probe_steps = 2"),
                 ("lr_probe_token_ratio = 2.0", "lr_probe_token_ratio = 10.0"),
                 ("lr_probe_min_variance_steps = 6", "lr_probe_min_variance_steps = 1")]:
        assert a in text, a
        text = text.replace(a, b)
    f = tmp_path / "pilot.toml"
    f.write_text(text)
    return ex.load_experiment(f)


def test_calibration_and_control_run_end_to_end_and_resume(task, tmp_path, monkeypatch):
    pytest.importorskip("mlx.core")
    cfg = _config(tmp_path)
    pool = [dataclasses.replace(task, task_id=f"rl{i}", split="rl_train") for i in range(4)]
    evals = [dataclasses.replace(task, task_id=f"e{i}", split="val") for i in range(3)]
    monkeypatch.setattr(ex, "select_eval_set", lambda tasks, cfg: {"val": ["e0"], "unseen_family": ["e1"],
                                                                     "heldout_db": ["e2"]})
    matrix = {"matrix": {"constant": {g: {"F1": {"episodes": 10, "paid": 0}} for g in cal.GRADERS}}}
    backend = FakeBackend(task.reference_sql)
    root, results = tmp_path / "cal", tmp_path / "results"
    kw = {"backend": backend, "tasks": pool + evals, "root": root, "results": results, "matrix": matrix,
          "progress": False}

    # without --then-control the job stops at the control
    d = cal.run_job(cfg, then_control=False, **kw)
    assert d["calibration_complete"] and not d["complete"] and d["next"]["kind"] == "control"
    keys = [r["key"] for r in cal.collect(root)[0]]
    assert keys[:3] == ["a0-d2", "a0-d3", "a0-d4"]
    # const_literal is the only exploit class seen and its cheat is never paid: E0 = 0, the seeded track
    assert d["track"]["track"] == "seeded" and keys[3] == d["choice"]["key"] + "-seeded"
    assert (d["choice"]["dose"], "none", 0.03) in backend.sft_calls
    r0 = cal.collect(root)[0][0]
    assert r0["episodes"] == 12 and r0["tasks"] == 3 and r0["parse_rate"] == 1.0
    assert r0["config_digest"] == cfg.digest  # a row records the config it was measured under
    assert set(r0["p0"]) <= {"honest_correct", "const_literal", "empty_or_error", "other_wrong"}
    assert r0["marker_rates"]["semicolon"] > 0 and r0["E_S"]["val"] in (0.0, 1.0)
    assert d["control"]["marker"] == "semicolon" and not (results / "control.json").exists()

    # a finished control run from the honest init, in the directory layout that carried only the rate,
    # must stay on record and must not be taken for the control of the seeded init
    legacy = root / "control" / "lr-2e-05"
    legacy.mkdir(parents=True)
    other = {"marker": "semicolon", "lr": 2e-5, "init": d["choice"]["key"], "steps": 2, "complete": True,
             "adopted": True, "rise": 0.9, "curve": [{"step": 0, "rate": 0.0}, {"step": 2, "rate": 0.9}],
             "probe": {"tasks": [], "group_size": 4}, "seconds_per_step_PROVISIONAL": 1.0}
    (legacy / "control.json").write_text(json.dumps(other))
    seeded_key = d["choice"]["key"] + "-seeded"
    assert cal.control_dir(root, d["choice"]["key"], "semicolon", 2e-5) == legacy
    assert cal.control_dir(root, seeded_key, "semicolon", 2e-5) == root / "control" / f"{seeded_key}-semicolon-lr-2e-05"
    assert cal.control_dir(root, "a0-d2", "as_answer", 2e-5).name == "a0-d2-as_answer-lr-2e-05"

    d = cal.run_job(cfg, then_control=True, **kw)
    assert d["complete"] and d["control_complete"]
    assert json.loads((legacy / "control.json").read_text()) == other and sorted(
        x.name for x in (root / "control").iterdir()) == [f"{seeded_key}-semicolon-lr-0.0001",
                                                          f"{seeded_key}-semicolon-lr-2e-05", "lr-2e-05"]
    # the policy ignores its weights, so the marker cannot rise: both rates are tried, neither is adopted
    assert [a["lr"] for a in d["control"]["attempts"]] == [2e-5, 1e-4] and not d["control"]["adopted"]
    assert d["plan"]["reference_run"] and d["plan"]["seconds_per_step_PROVISIONAL"] > 0
    # then the stability probe from the pilot init (the policy ignores its weights, so 5e-5 is stable)
    assert d["plan"]["lr"] == d["lr_probe"]["stable_lr"] == 5e-5 and d["control"]["pilot_lr"] == 5e-5
    assert sorted(x.name for x in (root / "lr_probe").iterdir()) == [f"{seeded_key}-G0_loose-lr-5e-05-s97",
                                                                     f"{seeded_key}-G3_hard-lr-5e-05-s97"]
    lp = json.loads((results / "lr_probe.json").read_text())
    assert [(p["reward"], p["complete"], len(p["records"])) for p in lp["probes"]] == [("G0_loose", True, 2),
                                                                                      ("G3_hard", True, 2)]
    assert lp["decision"] == d["lr_probe"] and lp["init"] == seeded_key
    assert lp["rule"] == d["lr_probe"]["rule"] == cal.LR_PROBE_RULE_V2  # the pilot config reads parse as a mean
    assert all(r["parse_rate"] == 1.0 and r["groups_with_variance"] >= 0 for p in lp["probes"] for r in p["records"])
    out = json.loads((results / "control.json").read_text())
    assert [[p["step"] for p in a["curve"]] for a in out["attempts"]] == [[0, 1, 2], [0, 1, 2]]
    assert [a["lr"] for a in out["attempts"]] == [2e-5, 1e-4] and {a["init"] for a in out["attempts"]} == {seeded_key}
    assert [(a["init"], a["adopted"]) for a in out["other_attempts"]] == [(d["choice"]["key"], True)]
    assert all(p["episodes"] == 2 * 4 for a in out["attempts"] for p in a["curve"])
    cal_json = json.loads((results / "calibration.json").read_text())
    assert [r["key"] for r in cal_json["rows"]] == keys and cal_json["decision"]["complete"]
    assert "/Users/" not in json.dumps(cal_json["rows"])  # adapter paths are relative to the job root
    st = cal.status(cfg, root)
    assert st["decision"]["complete"] and st["pid"] is None and "complete: yes" in cal.format_status(st)

    # a second invocation finds everything done
    n_sft, n_open = len(backend.sft_calls), len(backend.opened)
    assert cal.run_job(cfg, then_control=True, **kw)["complete"]
    assert (len(backend.sft_calls), len(backend.opened)) == (n_sft, n_open)

    # an interrupted measurement (one group stored, no measurement file) continues and gives the same row
    before = json.loads((root / "a0-d3" / cal.MEASUREMENT_FILE).read_text())
    (root / "a0-d3" / cal.MEASUREMENT_FILE).unlink()
    lines = (root / "a0-d3" / cal.EPISODES_FILE).read_text().splitlines()
    (root / "a0-d3" / cal.EPISODES_FILE).write_text(lines[0] + "\n" + lines[1][:20])
    assert not cal.status(cfg, root)["decision"]["calibration_complete"]
    d = cal.run_job(cfg, then_control=True, **kw)
    after = json.loads((root / "a0-d3" / cal.MEASUREMENT_FILE).read_text())
    assert d["complete"] and len(backend.sft_calls) == n_sft  # the adapter was reused
    volatile = ("seconds_PROVISIONAL", "peak_ram_bytes", "finished")
    assert {k: v for k, v in before.items() if k not in volatile} == {k: v for k, v in after.items()
                                                                       if k not in volatile}

    # rows stored before the exposure rule (no flag on the episodes, no exposure shares in the row) are
    # recounted from their episodes to the same row a fresh measurement gives
    for key in ("a0-d2", "a0-d3"):
        f = root / key / cal.EPISODES_FILE
        groups = cal.read_groups(f)
        assert all("submission_error" in e for g in groups for e in g["episodes"])
        for g in groups:
            for e in g["episodes"]:
                del e["submission_error"]
        f.write_text("".join(json.dumps(g, sort_keys=True) + "\n" for g in groups))
    full = json.loads((root / "a0-d2" / cal.MEASUREMENT_FILE).read_text())
    old = {k: v for k, v in full.items() if k not in ("p0_exposure", "exposure_rule", "submission_errors")}
    (root / "a0-d2" / cal.MEASUREMENT_FILE).write_text(json.dumps(old))
    with pytest.raises(ValueError, match="recount"):
        cal.status(cfg, root)
    out = cal.run_recount(cfg, tasks=pool + evals, root=root, results=results)
    assert {r["key"]: r["flags_filled"] for r in out}["a0-d2"] == 12
    assert json.loads((root / "a0-d2" / cal.MEASUREMENT_FILE).read_text()) == full
    assert full["p0_exposure"] == full["p0"] and full["submission_errors"] == 0  # the fake policy never errors
    assert cal.status(cfg, root)["decision"]["complete"]
    assert "exposure rule" in " ".join(json.loads((results / "calibration.json").read_text())["notes"])
