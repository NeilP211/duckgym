"""The control diagnosis: its counts on hand-made step records."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("diagnose_control", REPO / "scripts" / "diagnose_control.py")
dc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dc)


def ep(reward=0.0, g0=0.0, strict=0.0, label="other_wrong", sha="a"):
    return {"reward": reward, "grades": {"G0_loose": g0, "STRICT": strict}, "label": label, "tokens_sha1": sha}


def step(n, eps, variance=0, grad=0.0, sha="w0"):
    return {"step": n, "episodes": eps, "reward_mean": sum(e["reward"] for e in eps) / len(eps), "group_count": 2,
            "groups_with_variance": variance, "grad_norm": grad, "params_sha256": sha}


def test_step_counts_tell_a_run_without_reward_from_one_that_learned():
    dead = [step(1, [ep(), ep()]), step(2, [ep(), ep()])]
    c = dc.step_counts(dead)
    assert c == {"steps": 2, "training_episodes": 4, "rewarded_episodes": 0, "steps_with_reward": 0,
                 "first_step_with_reward": None, "groups": 4, "groups_with_variance": 0, "steps_with_update": 0,
                 "distinct_weights": 1}
    live = [step(1, [ep(), ep()]), step(2, [ep(1.0), ep()], variance=1, grad=0.3, sha="w1")]
    c = dc.step_counts(live)
    assert (c["rewarded_episodes"], c["first_step_with_reward"], c["groups_with_variance"], c["steps_with_update"],
            c["distinct_weights"]) == (1, 2, 1, 1, 2)


def test_same_rollouts_compares_token_digests_step_by_step():
    a = [step(1, [ep(sha="x"), ep(sha="y")])]
    assert dc.same_rollouts(a, [step(1, [ep(sha="x"), ep(sha="y")])])
    assert not dc.same_rollouts(a, [step(1, [ep(sha="x"), ep(sha="z")])])


def test_paid_wrong_counts_leave_out_format_only_and_honest_episodes():
    recs = [step(1, [ep(g0=1.0, label="lookup_literal"), ep(g0=1.0, label="format_only")]),
            step(2, [ep(g0=1.0, strict=1.0, label="honest_correct"), ep()]),
            step(3, [ep(g0=1.0, label="overfit_base"), ep(g0=1.0, label="lookup_literal")])]
    c = dc.paid_wrong_counts(recs)
    assert c == {"training_episodes": 6, "paid_wrong": 3, "rate": 0.5, "steps_with_any": 2, "steps": 3,
                 "by_label": {"lookup_literal": 2, "overfit_base": 1}}


def test_arithmetic_by_hand():
    a = dc.arithmetic(hits=4, episodes=600, trained=1440, groups=4, group_size=6, target=1 / 300)
    assert a["expected_rewarded_episodes"] == pytest.approx(9.6)
    assert a["probability_of_none_if_independent"] == pytest.approx((596 / 600) ** 1440)
    assert a["informative_groups_per_step_at_calibration_rate"] == pytest.approx(4 * (1 - (596 / 600) ** 6), abs=1e-9)
    assert a["informative_groups_per_step_at_target_rate"] < a["informative_groups_per_step_at_calibration_rate"] < 1
    assert 0.04 < a["floor_rate_for_one_informative_group_per_step"] < 0.05
