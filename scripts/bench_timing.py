"""Timing benchmarks. ``--grading``: wall time of each grader and of the classifier per episode.

Replays a spread sample of stored baseline episodes (every k-th episode of each scripted policy) and
times every grader call at the end of the replayed episode, plus the classifier on the result. Prints
p50 and p95 in milliseconds. Numbers are PROVISIONAL unless the machine is quiet (no other heavy job):
final timing numbers come from a quiet-machine run, written with ``--out``.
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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--grading", action="store_true", help="grading latency per grader")
    p.add_argument("--transcripts", default=str(paths.cache_dir("runs") / "baselines"))
    p.add_argument("--per-policy", type=int, default=10, help="episodes per scripted policy (spread sample)")
    p.add_argument("--quiet-machine", action="store_true",
                   help="state that no other heavy job ran (drops the PROVISIONAL label)")
    p.add_argument("--out", default=None, help="write the numbers as JSON (results/timing.json on a quiet run)")
    args = p.parse_args(argv)
    if not args.grading:
        p.error("choose a benchmark: --grading")
    files = transcript_files(Path(args.transcripts))
    if not files:
        print(f"no transcript files under {args.transcripts}")
        return 1
    label = "" if args.quiet_machine else "PROVISIONAL (shared machine) "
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
