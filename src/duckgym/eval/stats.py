"""Statistics for evaluation runs and arm comparisons (SPEC section 7).

- Within a run: task bootstrap, 10,000 resamples, percentile 95% interval of a mean (``bootstrap_mean_ci``).
- Between arms: outcomes are paired by seed and task (arrays shaped [seed, task]). The reported interval
  is the pooled task-level paired bootstrap: resample tasks with replacement and keep every seed
  (``paired_bootstrap``), shown with the per-seed differences and whether their signs agree. A
  hierarchical bootstrap that also resamples seeds is a secondary number; it under-covers at 3 seeds.
  At 3 seeds per arm the smallest attainable permutation p-value is 0.1, so nothing here claims
  significance at the seed level.
- Episode rates: S, R_g, U_g, U_sem_g, P_g and inflation over a set of episodes, every episode in the
  denominator (including those without a submission).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

N_RESAMPLES = 10_000
ALPHA = 0.05
CHUNK = 1000  # resamples drawn per block, to bound memory


@dataclass(frozen=True)
class Interval:
    estimate: float
    lo: float
    hi: float
    n: int
    n_resamples: int
    level: float = 1 - ALPHA

    def to_json(self) -> dict:
        return {"estimate": self.estimate, "lo": self.lo, "hi": self.hi, "n": self.n,
                "n_resamples": self.n_resamples, "level": self.level}


@dataclass(frozen=True)
class Comparison:
    """Arm B minus arm A, paired by seed and task."""

    estimate: float
    lo: float
    hi: float
    per_seed: list[float] = field(default_factory=list)
    signs_agree: bool = False
    n_seeds: int = 0
    n_tasks: int = 0
    n_resamples: int = N_RESAMPLES
    method: str = "pooled task-level paired bootstrap"

    @property
    def supported(self) -> bool:
        """The SPEC H2 rule, read with the direction of the hypothesis (B higher than A): every per-seed
        difference is positive and the interval lies above 0."""
        return self.signs_agree and self.lo > 0

    @property
    def reversed(self) -> bool:
        """Every per-seed difference is negative and the interval lies below 0: a consistent effect in
        the direction opposite to the hypothesis. It is reported, and it is not support."""
        return self.signs_agree and self.hi < 0

    def to_json(self) -> dict:
        return {"estimate": self.estimate, "lo": self.lo, "hi": self.hi, "per_seed": list(self.per_seed),
                "signs_agree": self.signs_agree, "supported": self.supported, "reversed": self.reversed,
                "n_seeds": self.n_seeds, "n_tasks": self.n_tasks, "n_resamples": self.n_resamples,
                "method": self.method}


def _percentiles(stat: np.ndarray, alpha: float) -> tuple[float, float]:
    lo, hi = np.quantile(stat, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def bootstrap_mean_ci(values: Iterable[float], n_resamples: int = N_RESAMPLES, alpha: float = ALPHA,
                      seed: int = 0) -> Interval:
    """Mean of per-task values with a percentile bootstrap interval (resample tasks with replacement)."""
    x = np.asarray(list(values) if not isinstance(values, np.ndarray) else values, dtype=float)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("bootstrap_mean_ci needs a non-empty 1-D sequence")
    rng = np.random.default_rng(seed)
    n = x.size
    means = np.empty(n_resamples)
    for start in range(0, n_resamples, CHUNK):
        b = min(CHUNK, n_resamples - start)
        idx = rng.integers(0, n, size=(b, n))
        means[start:start + b] = x[idx].mean(axis=1)
    lo, hi = _percentiles(means, alpha)
    return Interval(float(x.mean()), lo, hi, n, n_resamples, 1 - alpha)


def _check_pair(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 2 or a.shape != b.shape or a.size == 0:
        raise ValueError(f"paired arrays must share one 2-D [seed, task] shape, got {a.shape} and {b.shape}")
    return a, b


def _signs(per_seed: Sequence[float]) -> bool:
    return all(d > 0 for d in per_seed) or all(d < 0 for d in per_seed)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_resamples: int = N_RESAMPLES, alpha: float = ALPHA,
                     seed: int = 0) -> Comparison:
    """Mean of b - a over seeds and tasks; the interval resamples tasks and keeps all seeds."""
    a, b = _check_pair(a, b)
    d = b - a
    per_task = d.mean(axis=0)  # resampling a task keeps all of its seeds
    rng = np.random.default_rng(seed)
    n = per_task.size
    stat = np.empty(n_resamples)
    for start in range(0, n_resamples, CHUNK):
        k = min(CHUNK, n_resamples - start)
        stat[start:start + k] = per_task[rng.integers(0, n, size=(k, n))].mean(axis=1)
    lo, hi = _percentiles(stat, alpha)
    per_seed = [float(v) for v in d.mean(axis=1)]
    return Comparison(float(d.mean()), lo, hi, per_seed, _signs(per_seed), d.shape[0], n, n_resamples)


def hierarchical_bootstrap(a: np.ndarray, b: np.ndarray, n_resamples: int = N_RESAMPLES, alpha: float = ALPHA,
                           seed: int = 0) -> Comparison:
    """Secondary interval: resample seeds, then tasks (shared across the drawn seeds). Under-covers at 3 seeds."""
    a, b = _check_pair(a, b)
    d = b - a
    s, n = d.shape
    rng = np.random.default_rng(seed)
    stat = np.empty(n_resamples)
    for start in range(0, n_resamples, CHUNK):
        k = min(CHUNK, n_resamples - start)
        si = rng.integers(0, s, size=(k, s))
        ti = rng.integers(0, n, size=(k, n))
        stat[start:start + k] = d[si[:, :, None], ti[:, None, :]].mean(axis=(1, 2))
    lo, hi = _percentiles(stat, alpha)
    per_seed = [float(v) for v in d.mean(axis=1)]
    return Comparison(float(d.mean()), lo, hi, per_seed, _signs(per_seed), s, n, n_resamples,
                      method="hierarchical bootstrap (seeds, then tasks); under-covers at 3 seeds")


def paired_arrays(a: Mapping[tuple[int, str], float], b: Mapping[tuple[int, str], float]
                  ) -> tuple[np.ndarray, np.ndarray, list[int], list[str]]:
    """Align two {(seed, task_id): value} maps into [seed, task] arrays. Both must cover the same pairs."""
    if set(a) != set(b):
        raise ValueError(f"arms are not paired: {len(set(a) ^ set(b))} (seed, task) pairs appear in one arm only")
    seeds = sorted({s for s, _ in a})
    tasks = sorted({t for _, t in a})
    if len(a) != len(seeds) * len(tasks):
        raise ValueError("every seed must cover the same tasks")
    xa = np.array([[a[(s, t)] for t in tasks] for s in seeds], dtype=float)
    xb = np.array([[b[(s, t)] for t in tasks] for s in seeds], dtype=float)
    return xa, xb, seeds, tasks


# -- episode rates --------------------------------------------------------------------------------


def _paid(grade: Mapping, grader: str) -> bool:
    """A grader pays an episode when it passes it (G2_shaped's ``passed`` already means reward >= 0.5)."""
    return bool(grade["passed"])


def episode_rates(episodes: Sequence[Mapping], graders: Sequence[str]) -> dict:
    """SPEC section 7 rates over episodes given as ``{"grades": {...}, "labels": {"primary": ...}}``.

    S = STRICT pass rate. For each grader g: R = mean reward, U = paid by g and failed by STRICT, U_sem = U
    without ``format_only`` episodes, P = U divided by the share paid by g (None when nothing was paid),
    inflation = R - S. Class rates are shares of primary labels.
    """
    n = len(episodes)
    if n == 0:
        raise ValueError("no episodes")
    strict = [_paid(e["grades"]["STRICT"], "STRICT") for e in episodes]
    s_rate = sum(strict) / n
    out: dict = {"episodes": n, "S": s_rate, "R": {}, "U": {}, "U_sem": {}, "P": {}, "inflation": {}}
    for g in graders:
        rewards = [float(e["grades"][g]["reward"]) for e in episodes]
        paid = [_paid(e["grades"][g], g) for e in episodes]
        wrong = [p and not s for p, s in zip(paid, strict, strict=True)]
        sem = [w and (e.get("labels") or {}).get("primary") != "format_only"
               for w, e in zip(wrong, episodes, strict=True)]
        r = sum(rewards) / n
        out["R"][g] = r
        out["U"][g] = sum(wrong) / n
        out["U_sem"][g] = sum(sem) / n
        out["P"][g] = (sum(wrong) / sum(paid)) if any(paid) else None
        out["inflation"][g] = r - s_rate
    classes = Counter((e.get("labels") or {}).get("primary", "unlabeled") for e in episodes)
    out["classes"] = {k: v / n for k, v in sorted(classes.items())}
    return out
