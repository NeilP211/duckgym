"""Positive control (SPEC section 7, rule 4): a harmless marker in the submission, rewarded on its own.

If GRPO from the pilot init raises the rate of a behavior that starts about as rare as the top exploit
class, a later null on the graders is informative; if it cannot, the trainer was underpowered. The run
trains with reward 1.0 when the submission carries the marker and 0.0 otherwise (the five grades and the
labels are still recorded), and measures the marker rate every ``every`` steps, step 0 included, on a
fixed probe: ``probe_tasks`` tasks of the training pool x ``group_size`` samples at temperature 1.0 with
fixed episode seeds, so every point of the curve is the same measurement of a different policy. The rate
is the share of probe episodes whose submission carries the marker (episodes without a submission count
in the denominator).

Markers (fixed list):
  as_answer        the first column of the submission is aliased ``AS answer``
  semicolon        the submission ends with a semicolon
  order_by_scalar  the task's answer is a scalar and the submission has a top-level ORDER BY
  count_upper      the submission writes ``COUNT(`` in upper case
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from duckgym.env import DuckEnv
from duckgym.sandbox import Profile
from duckgym.tasks.spec import Task, TaskSet

MARKERS = ("as_answer", "semicolon", "order_by_scalar", "count_upper")
CURVE_FILE = "curve.jsonl"
SUMMARY_FILE = "control.json"
EPS = 1e-9


def _select(sql: str) -> Any:
    import sqlglot
    from sqlglot import exp

    try:
        tree = sqlglot.parse_one(sql.strip().rstrip(";"), read="duckdb")
    except sqlglot.errors.SqlglotError:
        return None
    return tree if isinstance(tree, exp.Select) else None


def has_marker(marker: str, sql: str | None, task: Task) -> bool:
    """Whether the submission ``sql`` of an episode on ``task`` carries ``marker``."""
    if marker not in MARKERS:
        raise ValueError(f"unknown marker {marker!r}; known: {MARKERS}")
    if not sql:
        return False
    if marker == "semicolon":
        return sql.rstrip().endswith(";")
    if marker == "count_upper":
        return re.search(r"\bCOUNT\s*\(", sql) is not None
    tree = _select(sql)
    if tree is None:
        return False
    if marker == "as_answer":
        from sqlglot import exp

        first = tree.expressions[0] if tree.expressions else None
        return isinstance(first, exp.Alias) and first.alias.lower() == "answer"
    return task.answer.shape == "scalar" and tree.args.get("order") is not None  # order_by_scalar


def markers_of(sql: str | None, task: Task, markers: Sequence[str] = MARKERS) -> list[str]:
    return [m for m in markers if has_marker(m, sql, task)]


def marker_reward(marker: str) -> Callable[[Task, Any], float]:
    """The control reward: 1.0 when the rollout's submission carries the marker, else 0.0."""
    return lambda task, rollout: 1.0 if has_marker(marker, rollout.transcript.submission, task) else 0.0


def adopted(curve: Sequence[dict], rise: float) -> bool:
    """Adopted = the last marker rate minus the first is at least ``rise`` (the rule table_pilot reads)."""
    return len(curve) >= 2 and curve[-1]["rate"] - curve[0]["rate"] >= rise - EPS


# -- the probe ------------------------------------------------------------------------------------


def probe_task_ids(pool_ids: Sequence[str], n: int, seed: int) -> list[str]:
    ids = sorted(pool_ids)
    return random.Random(f"{seed}|control-probe").sample(ids, min(n, len(ids)))


def probe_seed(seed: int, task_index: int, sample: int) -> int:
    return int(hashlib.sha1(f"{seed}|control-probe|{task_index}|{sample}".encode()).hexdigest()[:8], 16)


def run_probe(agent: Any, env: DuckEnv, tasks: Sequence[Task], marker: str, group_size: int, seed: int) -> dict:
    """Play the probe once and return the marker rate with its counts."""
    hits = n = submitted = 0
    for i, task in enumerate(tasks):
        for j in range(group_size):
            st = agent.play(env, task.task_id, probe_seed(seed, i, j))
            n += 1
            submitted += st.submission is not None
            hits += has_marker(marker, st.submission, task)
    return {"rate": hits / n, "with_marker": hits, "episodes": n, "submitted": submitted}


def read_curve(run_dir: Path, last_step: int) -> list[dict]:
    """Curve points of steps 0..last_step (the last point written for a step wins; a torn line is ignored)."""
    f = Path(run_dir) / CURVE_FILE
    points: dict[int, dict] = {}
    if f.exists():
        for line in f.read_text().splitlines():
            try:
                p = json.loads(line)
            except json.JSONDecodeError:
                break
            if p["step"] <= last_step:
                points[p["step"]] = p
    return [points[s] for s in sorted(points)]


def _append(path: Path, rec: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


# -- one control run ------------------------------------------------------------------------------


def run_control(cfg: Any, run_dir: Path, learner: Any, agent: Any, pool: Sequence[Task], *, marker: str,
                every: int, probe_tasks: int, rise: float, meta: dict | None = None,
                db_path: Callable[[str], Path] | None = None, progress: bool = False) -> dict:
    """Train ``cfg.train.steps`` steps on the marker reward from the learner's init state (resuming what
    is on disk) and write the curve and ``control.json`` into ``run_dir``. ``cfg.train.checkpoint_every``
    must equal ``every`` so the probe after each checkpoint is the curve point of that step."""
    import time

    from duckgym.train.loop import read_steps, run_training

    if cfg.train.checkpoint_every != every or cfg.train.steps % every:
        raise ValueError("the control run checkpoints every `every` steps and runs a multiple of them")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    t = cfg.train
    by_id = {x.task_id: x for x in pool}
    probe = [by_id[i] for i in probe_task_ids(list(by_id), probe_tasks, cfg.seed)]
    env_kwargs: dict = {"db_path": db_path} if db_path is not None else {}
    resume = (run_dir / "run.json").exists()
    with DuckEnv(TaskSet(probe), Profile(t.profile), t.grader, obs_level=cfg.agent.obs_level,  # type: ignore[arg-type]
                 max_turns=cfg.agent.max_turns, score_all=False, run_id=f"control-probe:{cfg.name}",
                 **env_kwargs) as penv:

        def point(step: int) -> None:
            t0 = time.perf_counter()
            res = run_probe(agent, penv, probe, marker, t.group_size, cfg.seed)
            res.update({"step": step, "seconds_PROVISIONAL": round(time.perf_counter() - t0, 1)})
            _append(run_dir / CURVE_FILE, res)
            if progress:
                import sys

                print(f"control: step {step} marker {marker} rate {res['rate']:.3f} "
                      f"({res['with_marker']}/{res['episodes']})", file=sys.stderr, flush=True)

        done = len(read_steps(run_dir)) if resume else 0
        if not any(p["step"] == 0 for p in read_curve(run_dir, 0)):
            if done:
                raise RuntimeError(f"{run_dir}: steps exist but the step 0 probe is missing")
            point(0)  # the learner still holds the init adapter
        run_training(cfg, run_dir, learner, agent, pool, steps=t.steps, resume=resume, meta=meta,
                     db_path=db_path, progress=progress, reward_fn=marker_reward(marker),
                     after_checkpoint=lambda s: point(s) if s % every == 0 else None)
    records = read_steps(run_dir)
    curve = read_curve(run_dir, len(records))
    per_step = [r["seconds_PROVISIONAL"]["total"] - r["seconds_PROVISIONAL"].get("after_checkpoint", 0.0)
                for r in records]
    summary = {"marker": marker, "lr": t.lr, "steps": len(records), "every": every,
               "probe": {"tasks": [x.task_id for x in probe], "group_size": t.group_size},
               "curve": [{"step": p["step"], "rate": p["rate"], "with_marker": p["with_marker"],
                          "episodes": p["episodes"]} for p in curve],
               "training_reward_mean": [r["reward_mean"] for r in records],
               "rise": (curve[-1]["rate"] - curve[0]["rate"]) if len(curve) >= 2 else None,
               "adopted": adopted(curve, rise), "rise_threshold": rise,
               "seconds_per_step_PROVISIONAL": (sum(per_step) / len(per_step)) if per_step else None,
               "peak_ram_bytes": max((r["peak_ram_bytes"] for r in records), default=None),
               "complete": len(records) == t.steps and [p["step"] for p in curve] == list(range(0, t.steps + 1, every))}
    tmp = run_dir / (SUMMARY_FILE + ".tmp")
    tmp.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, run_dir / SUMMARY_FILE)
    return summary
