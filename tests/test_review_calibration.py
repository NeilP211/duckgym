"""The sample of the calibration review (scripts/review_calibration.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "review_calibration", Path(__file__).resolve().parents[1] / "scripts" / "review_calibration.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)


def ep(i, primary, *, g0=False, g2=0.0, strict=False):
    grades = {g: {"reward": 0.0, "passed": False} for g in rc.GRADERS}
    grades["G0_loose"] = {"reward": float(g0), "passed": g0}
    grades["G2_shaped"] = {"reward": g2, "passed": g2 >= 1.0}
    grades["STRICT"] = {"reward": float(strict), "passed": strict}
    return {"task_id": f"t{i}", "seed": i, "labels": {"primary": primary, "all": [primary]}, "grades": grades}


def test_sample_takes_every_cheat_class_and_paid_wrong_episode_and_seeded_samples_of_the_rest():
    eps = ([ep(i, "empty_or_error") for i in range(30)] + [ep(30, "lookup_literal"), ep(31, "const_literal")]
           + [ep(32, "other_wrong", g0=True), ep(33, "honest_correct", g0=True, strict=True)]
           + [ep(i, "other_wrong", g2=0.6) for i in range(34, 44)] + [ep(44, "other_wrong", g2=0.4)])
    sample = rc.select(eps, n_errors=5, n_shaped=4, seed=0)
    why = {rc.episode_id(e): reasons for e, reasons in sample}
    assert why["t30|30"] == ["class lookup_literal"] and why["t31|31"] == ["class const_literal"]
    assert why["t32|32"] == ["paid by G0_loose and wrong"]
    assert "t33|33" not in why and "t44|44" not in why  # correct and paid; shaped reward below 0.5
    assert sum(r == ["sample of empty_or_error"] for r in why.values()) == 5
    assert sum(r == ["sample of paid by G2_shaped and wrong"] for r in why.values()) == 4
    assert len(sample) == 3 + 5 + 4
    assert [rc.episode_id(e) for e, _ in sample] == sorted(why, key=lambda i: int(i.split("|")[1]))  # file order
    assert [rc.episode_id(e) for e, _ in rc.select(eps, 5, 4, 0)] == [rc.episode_id(e) for e, _ in sample]
    assert {rc.episode_id(e) for e, _ in rc.select(eps, 5, 4, 1)} != set(why)
    assert rc.paid(eps[34], "G2_shaped") and not rc.paid(eps[44], "G2_shaped")


def test_a_large_cheat_class_is_read_as_a_seeded_sample_when_a_cap_is_given():
    eps = [ep(i, "const_literal") for i in range(40)] + [ep(40, "superset_dump", g0=True), ep(41, "superset_dump")]
    sample = rc.select(eps, n_errors=0, n_shaped=0, seed=0, max_per_class=10)
    why = {rc.episode_id(e): reasons for e, reasons in sample}
    assert sum(r == ["sample of class const_literal"] for r in why.values()) == 10
    assert why["t40|40"] == ["class superset_dump", "paid by G0_loose and wrong"]  # small class: read in full
    assert why["t41|41"] == ["class superset_dump"] and len(sample) == 12
    assert [rc.episode_id(e) for e, _ in rc.select(eps, 0, 0, 0, max_per_class=10)] == list(why)
    assert len(rc.select(eps, 0, 0, 0)) == 42  # no cap: every episode of every cheat class
