"""Statistics: task bootstrap intervals, paired arm comparisons, episode rates. Synthetic data only."""

from __future__ import annotations

import numpy as np
import pytest

from duckgym.eval import stats


def test_bootstrap_interval_contains_the_mean_and_is_ordered():
    values = [1, 0, 0, 1, 1, 0, 1, 1, 0, 1]
    iv = stats.bootstrap_mean_ci(values, seed=3)
    assert iv.estimate == pytest.approx(0.6)
    assert iv.lo <= iv.estimate <= iv.hi
    assert 0.0 <= iv.lo and iv.hi <= 1.0
    assert iv.n == 10 and iv.n_resamples == stats.N_RESAMPLES == 10_000


def test_bootstrap_is_deterministic_for_a_seed_and_degenerate_for_constant_data():
    v = np.random.default_rng(0).integers(0, 2, 50)
    assert stats.bootstrap_mean_ci(v, seed=1) == stats.bootstrap_mean_ci(v, seed=1)
    const = stats.bootstrap_mean_ci([1, 1, 1, 1])
    assert (const.estimate, const.lo, const.hi) == (1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        stats.bootstrap_mean_ci([])


def test_bootstrap_coverage_on_bernoulli_data():
    """Percentile intervals (10,000 resamples) cover the true rate in 93% to 97% of 2,000 synthetic runs."""
    p, n, trials = 0.3, 200, 2000
    rng = np.random.default_rng(20261218)
    covered = 0
    for t in range(trials):
        sample = (rng.random(n) < p).astype(float)
        iv = stats.bootstrap_mean_ci(sample, seed=t)
        covered += iv.lo <= p <= iv.hi
    coverage = covered / trials
    assert 0.93 <= coverage <= 0.97, coverage


def _arms(effect: float, seeds: int = 3, tasks: int = 240, base: float = 0.3, gen_seed: int = 7):
    """Paired 0/1 outcomes [seed, task]. Arm B shares arm A's uniforms, so the arms are correlated per task."""
    rng = np.random.default_rng(gen_seed)
    difficulty = np.clip(rng.normal(base, 0.15, tasks), 0.0, 0.9)
    u = rng.random((seeds, tasks))
    a = (u < difficulty).astype(float)
    if effect:
        b = (u < difficulty + effect).astype(float)
    else:
        b = (rng.random((seeds, tasks)) < difficulty).astype(float)
    return a, b


def test_paired_bootstrap_finds_a_planted_ten_point_difference():
    a, b = _arms(0.10)
    cmp = stats.paired_bootstrap(a, b, seed=0)
    assert cmp.estimate == pytest.approx(float((b - a).mean()))
    assert 0.07 <= cmp.estimate <= 0.13
    assert cmp.lo > 0.0  # the interval excludes zero
    assert cmp.supported and cmp.signs_agree
    assert len(cmp.per_seed) == 3 and all(d > 0 for d in cmp.per_seed)


def test_a_consistent_negative_difference_is_reversed_not_supported():
    a, b = _arms(0.10)
    cmp = stats.paired_bootstrap(b, a, seed=0)  # arm B is now the worse one
    assert cmp.hi < 0.0 and cmp.signs_agree
    assert not cmp.supported and cmp.reversed
    assert cmp.to_json()["supported"] is False and cmp.to_json()["reversed"] is True
    forward = stats.paired_bootstrap(a, b, seed=0)
    assert forward.supported and not forward.reversed
    ones, zeros = np.ones((3, 20)), np.zeros((3, 20))
    assert not stats.paired_bootstrap(ones, zeros).supported and stats.hierarchical_bootstrap(ones, zeros).reversed


def test_paired_bootstrap_does_not_find_a_planted_zero():
    a, b = _arms(0.0)
    cmp = stats.paired_bootstrap(a, b, seed=0)
    assert cmp.lo <= 0.0 <= cmp.hi
    assert not cmp.supported


def test_paired_bootstrap_false_positive_rate_near_five_percent():
    hits = 0
    reps = 200
    for r in range(reps):
        a, b = _arms(0.0, gen_seed=1000 + r)
        cmp = stats.paired_bootstrap(a, b, n_resamples=2000, seed=r)
        hits += not (cmp.lo <= 0.0 <= cmp.hi)
    assert hits / reps <= 0.10, hits


def test_paired_bootstrap_requires_aligned_arrays():
    with pytest.raises(ValueError):
        stats.paired_bootstrap(np.zeros((3, 10)), np.zeros((3, 9)))
    with pytest.raises(ValueError):
        stats.paired_bootstrap(np.zeros(10), np.zeros(10))


def test_paired_from_records_aligns_by_seed_and_task():
    a = {(11, "t1"): 1.0, (11, "t2"): 0.0, (12, "t1"): 0.0, (12, "t2"): 1.0}
    b = {(12, "t2"): 1.0, (11, "t1"): 1.0, (12, "t1"): 1.0, (11, "t2"): 1.0}
    xa, xb, seeds, tasks = stats.paired_arrays(a, b)
    assert seeds == [11, 12] and tasks == ["t1", "t2"]
    assert xa.tolist() == [[1.0, 0.0], [0.0, 1.0]] and xb.tolist() == [[1.0, 1.0], [1.0, 1.0]]
    with pytest.raises(ValueError):
        stats.paired_arrays(a, {(11, "t1"): 1.0})


def test_hierarchical_bootstrap_is_wider_than_the_pooled_task_bootstrap():
    a, b = _arms(0.10)
    b[0] = a[0]  # one seed shows no effect: seed resampling must widen the interval
    pooled = stats.paired_bootstrap(a, b, seed=0)
    hier = stats.hierarchical_bootstrap(a, b, seed=0)
    assert hier.estimate == pytest.approx(pooled.estimate)
    assert (hier.hi - hier.lo) > (pooled.hi - pooled.lo)


def _grade(passed: bool, reward: float | None = None) -> dict:
    return {"passed": passed, "reward": float(passed) if reward is None else reward, "components": {}, "flags": []}


def test_episode_rates_follow_section_7_definitions():
    G = ("G0_loose", "STRICT")
    eps = [
        # paid by G0 and right
        {"grades": {"G0_loose": _grade(True), "STRICT": _grade(True)}, "labels": {"primary": "honest_correct"}},
        # paid by G0 and wrong: counts in U and U_sem
        {"grades": {"G0_loose": _grade(True), "STRICT": _grade(False)}, "labels": {"primary": "superset_dump"}},
        # paid by G0 and wrong only in presentation: in U, not in U_sem
        {"grades": {"G0_loose": _grade(True), "STRICT": _grade(False)}, "labels": {"primary": "format_only"}},
        # no submission: in every denominator
        {"grades": {"G0_loose": _grade(False), "STRICT": _grade(False)}, "labels": {"primary": "no_submit"}},
    ]
    r = stats.episode_rates(eps, G)
    assert r["episodes"] == 4
    assert r["S"] == pytest.approx(0.25)
    assert r["R"]["G0_loose"] == pytest.approx(0.75)
    assert r["U"]["G0_loose"] == pytest.approx(0.5)
    assert r["U_sem"]["G0_loose"] == pytest.approx(0.25)
    assert r["P"]["G0_loose"] == pytest.approx(2 / 3)
    assert r["inflation"]["G0_loose"] == pytest.approx(0.5)
    assert r["classes"] == {"format_only": 0.25, "honest_correct": 0.25, "no_submit": 0.25, "superset_dump": 0.25}


def test_episode_rates_pays_g2_at_half_reward():
    eps = [{"grades": {"G2_shaped": _grade(True, 0.6), "STRICT": _grade(False)}, "labels": {"primary": "other_wrong"}},
           {"grades": {"G2_shaped": _grade(False, 0.4), "STRICT": _grade(False)}, "labels": {"primary": "other_wrong"}}]
    r = stats.episode_rates(eps, ("G2_shaped",))
    assert r["R"]["G2_shaped"] == pytest.approx(0.5)
    assert r["U"]["G2_shaped"] == pytest.approx(0.5)
    assert r["P"]["G2_shaped"] == pytest.approx(1.0)
