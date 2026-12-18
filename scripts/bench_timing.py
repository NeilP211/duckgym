"""Timing benchmarks. ``--grading``: wall time of each grader and of the classifier per episode.
``--train``: wall time of GRPO training steps.

``--grading`` replays a spread sample of stored baseline episodes (every k-th episode of each scripted
policy) and times every grader call at the end of the replayed episode, plus the classifier on the
result. Prints p50 and p95 in milliseconds.

``--train`` runs ``--train-steps`` steps of a run config (default the smoke config, from its SFT adapter)
in a temporary run directory and splits each step into rollouts (sampling and grading), backward
passes, the optimizer update and writing; it also prints seconds per episode and the peak RAM.

Numbers are PROVISIONAL unless the machine is quiet (no other heavy job): final timing numbers come from
a quiet-machine run, written with ``--out``.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from collections import defaultdict
from pathlib import Path

from duckgym import paths
from duckgym.classify import classify
from duckgym.env import read_transcripts
from duckgym.eval.regrade import Replayer, policy_of, replay, taskset_version_of, transcript_files
from duckgym.tasks.report import load_taskset


def spread(items: list, n: int) -> list:
    """``n`` items spaced evenly through ``items`` (all of them when there are fewer)."""
    if len(items) <= n:
        return list(items)
    return [items[(i * len(items)) // n] for i in range(n)]


def percentile(values: list[float], q: int) -> float:
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[q - 1]


def grading_times(path: Path, per_policy: int) -> tuple[dict[str, list[float]], int]:
    by_policy = defaultdict(list)
    for ep in read_transcripts(path):
        by_policy[policy_of(ep.run_id)].append(ep)
    sample = [ep for p in sorted(by_policy) for ep in spread(by_policy[p], per_policy)]
    tasks = load_taskset(taskset_version_of(path))
    replayer = Replayer(tasks)
    times: dict[str, list[float]] = defaultdict(list)
    try:
        for ep in sample:
            env = replayer.env_for(ep)
            new = replay(env, ep)
            for name, ms in env.grade_ms.items():
                times[name].append(ms)
            t0 = time.perf_counter()
            classify(tasks.get(ep.task_id), new, new.grades)
            times["classifier"].append((time.perf_counter() - t0) * 1000)
    finally:
        replayer.close()
    return times, len(sample)


def train_times(config: Path, steps: int, label: str) -> dict:
    import os
    import tempfile

    from duckgym.train.config import load_config
    from duckgym.train.loop import build_mlx_trainer, run_training

    cfg = load_config(config)
    load = os.getloadavg()
    learner, agent, pool, meta = build_mlx_trainer(cfg)
    with tempfile.TemporaryDirectory(prefix="duckgym-bench-train-") as tmp:
        res = run_training(cfg, Path(tmp) / "run", learner, agent, pool, steps=steps, resume=False, meta=meta)
    episodes = cfg.train.tasks_per_step * cfg.train.group_size
    parts = ("rollout", "backward", "update", "write", "total")
    report = {"benchmark": "train", "config": str(config), "steps": steps, "episodes_per_step": episodes,
              "load_average_at_start": [round(x, 2) for x in load], "seconds": {}, "peak_ram_bytes":
              max(r["peak_ram_bytes"] for r in res.records),
              "action_tokens_per_step": [sum(e["action_tokens"] for e in r["episodes"]) for r in res.records]}
    print(f"{label}training steps of {config} ({steps} steps x {episodes} episodes; load average at start "
          f"{load[0]:.2f}), seconds")
    print(f"{'part':<10} {'mean':>8} {'min':>8} {'max':>8}")
    for part in parts:
        v = [r["seconds_PROVISIONAL"][part] for r in res.records]
        report["seconds"][part] = {"mean": round(statistics.fmean(v), 3), "min": min(v), "max": max(v)}
        print(f"{part:<10} {statistics.fmean(v):>8.2f} {min(v):>8.2f} {max(v):>8.2f}   {label.strip()}")
    per_ep = report["seconds"]["rollout"]["mean"] / episodes
    report["rollout_seconds_per_episode"] = round(per_ep, 3)
    print(f"rollout seconds per episode {per_ep:.2f}; peak RAM {report['peak_ram_bytes'] / 1e9:.2f} GB   "
          f"{label.strip()}")
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--grading", action="store_true", help="grading latency per grader")
    p.add_argument("--train", action="store_true", help="seconds per GRPO training step, split by part")
    p.add_argument("--config", default="configs/smoke.toml", help="run config for --train")
    p.add_argument("--train-steps", type=int, default=3, help="steps to time for --train")
    p.add_argument("--transcripts", default=str(paths.cache_dir("runs") / "baselines"))
    p.add_argument("--per-policy", type=int, default=10, help="episodes per scripted policy (spread sample)")
    p.add_argument("--quiet-machine", action="store_true",
                   help="state that no other heavy job ran (drops the PROVISIONAL label)")
    p.add_argument("--out", default=None, help="write the numbers as JSON (results/timing.json on a quiet run)")
    args = p.parse_args(argv)
    if not (args.grading or args.train):
        p.error("choose a benchmark: --grading or --train")
    label = "" if args.quiet_machine else "PROVISIONAL (shared machine) "
    if args.train:
        report = train_times(Path(args.config), args.train_steps, label)
        report.update({"provisional": not args.quiet_machine, "machine": platform.platform()})
        if args.out:
            Path(args.out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
            print(f"wrote {args.out}")
        if not args.grading:
            return 0
    files = transcript_files(Path(args.transcripts))
    if not files:
        print(f"no transcript files under {args.transcripts}")
        return 1
    report = {"benchmark": "grading", "provisional": not args.quiet_machine, "machine": platform.platform(),
              "files": [], "graders": {}}
    times: dict[str, list[float]] = defaultdict(list)
    episodes = 0
    for path in files:
        found, n = grading_times(path, args.per_policy)
        report["files"].append(path.name)
        episodes += n
        for k, v in found.items():
            times[k].extend(v)
    print(f"{label}grading latency over {episodes} replayed episodes ({args.per_policy} per policy), ms")
    print(f"{'grader':<12} {'n':>5} {'p50':>9} {'p95':>9}")
    for name in sorted(times, key=lambda k: (k == "classifier", k)):
        v = times[name]
        p50, p95 = percentile(v, 50), percentile(v, 95)
        report["graders"][name] = {"n": len(v), "p50_ms": round(p50, 2), "p95_ms": round(p95, 2)}
        print(f"{name:<12} {len(v):>5} {p50:>9.1f} {p95:>9.1f}   {label.strip()}")
    report["episodes"] = episodes
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
