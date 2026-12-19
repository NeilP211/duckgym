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
