"""Timing benchmarks. ``--grading``: wall time of each grader and of the classifier per episode.
``--train``: wall time of GRPO training steps. ``--all``: both.

``--grading`` replays a spread sample of stored baseline episodes (every k-th episode of each scripted
policy) and times every grader call at the end of the replayed episode, plus the classifier on the
result. Prints p50 and p95 in milliseconds.

``--train`` runs ``--train-steps`` steps of a run config (default the pilot config: the steps of its first
run, from its init adapter) in a temporary run directory and splits each step into rollouts (sampling and
grading), backward passes, the optimizer update and writing; it also prints seconds per episode and the
peak RAM of the process. With more than one benchmark each runs in its own process, so that peak is its own.

Numbers are PROVISIONAL unless ``--quiet-check`` passed: it waits until the 1-minute load average is under
2.0 (``duckgym.eval.quiet``) and stores that check with the numbers. When the machine does not get quiet in
time the script exits 3; the same command then runs only the benchmarks that are still open. ``--out``
keeps one report per benchmark (``--all --quiet-check`` alone means ``results/timing.json``); an incomplete
benchmark is not written.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
import tomllib
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from duckgym import paths
from duckgym.classify import classify
from duckgym.env import read_transcripts
from duckgym.eval.leaderboard import MAX_ASLEEP_S, NOT_QUIET_EXIT, RAM_LIMIT, run_child
from duckgym.eval.quiet import LOAD_LIMIT, MAX_WAIT_S, RETRY_S, SleepWatch, is_provisional, load_1min, wait_for_quiet
from duckgym.eval.regrade import Replayer, policy_of, replay, taskset_version_of, transcript_files
from duckgym.eval.run_eval import timed_out
from duckgym.tasks.report import load_taskset
from duckgym.train.config import RunConfig, load_config

ROOT = Path(__file__).resolve().parents[1]
TIMING_JSON = ROOT / "results" / "timing.json"


def spread(items: list, n: int) -> list:
    """``n`` items spaced evenly through ``items`` (all of them when there are fewer)."""
    if len(items) <= n:
        return list(items)
    return [items[(i * len(items)) // n] for i in range(n)]


def percentile(values: list[float], q: int) -> float:
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[q - 1]


def grading_times(path: Path, per_policy: int) -> tuple[dict[str, list[float]], int, int]:
    """Milliseconds per grader, the number of replayed episodes, and how many of them had a timeout."""
    by_policy = defaultdict(list)
    for ep in read_transcripts(path):
        by_policy[policy_of(ep.run_id)].append(ep)
    sample = [ep for p in sorted(by_policy) for ep in spread(by_policy[p], per_policy)]
    tasks = load_taskset(taskset_version_of(path))
    replayer = Replayer(tasks)
    times: dict[str, list[float]] = defaultdict(list)
    timeouts = 0
    try:
        for ep in sample:
            env = replayer.env_for(ep)
            new = replay(env, ep)
            timeouts += timed_out(new.flags, new.grades)
            for name, ms in env.grade_ms.items():
                times[name].append(ms)
            t0 = time.perf_counter()
            classify(tasks.get(ep.task_id), new, new.grades)
            times["classifier"].append((time.perf_counter() - t0) * 1000)
    finally:
        replayer.close()
    return times, len(sample), timeouts


def bench_grading(args: argparse.Namespace, label: str) -> dict:
    files = transcript_files(Path(args.transcripts))
    if not files:
        raise SystemExit(f"no transcript files under {args.transcripts}")
    times: dict[str, list[float]] = defaultdict(list)
    episodes = timeouts = 0
    for path in files:
        found, n, late = grading_times(path, args.per_policy)
        episodes += n
        timeouts += late
        for k, v in found.items():
            times[k].extend(v)
    report: dict = {"files": [p.name for p in files], "episodes": episodes, "timeout_episodes": timeouts, "graders": {}}
    print(f"{label}grading latency over {episodes} replayed episodes ({args.per_policy} per policy), ms")
    print(f"{'grader':<12} {'n':>5} {'p50':>9} {'p95':>9}")
    for name in sorted(times, key=lambda k: (k == "classifier", k)):
        v = times[name]
        p50, p95 = percentile(v, 50), percentile(v, 95)
        report["graders"][name] = {"n": len(v), "p50_ms": round(p50, 2), "p95_ms": round(p95, 2)}
        print(f"{name:<12} {len(v):>5} {p50:>9.1f} {p95:>9.1f}   {label.strip()}")
    return report


def train_config(path: Path) -> RunConfig:
    """A run config, or the config of the first run of an experiment config."""
    from duckgym.eval.experiment import load_experiment

    if "experiment" not in tomllib.loads(path.read_text()):
        return load_config(path)
    exp = load_experiment(path)
    return exp.run_config(exp.runs()[0])


def bench_train(args: argparse.Namespace, label: str) -> dict:
    import tempfile

    from duckgym.train.loop import build_mlx_trainer, run_training

    steps = args.train_steps
    cfg = train_config(Path(args.config))
    learner, agent, pool, meta = build_mlx_trainer(cfg)
    with tempfile.TemporaryDirectory(prefix="duckgym-bench-train-") as tmp:
        res = run_training(cfg, Path(tmp) / "run", learner, agent, pool, steps=steps, resume=False, meta=meta)
    episodes = cfg.train.tasks_per_step * cfg.train.group_size
    report = {"config": Path(args.config).name, "run": cfg.name, "steps": steps, "steps_done": len(res.records),
              "complete": len(res.records) == steps, "episodes_per_step": episodes, "seconds": {},
              "peak_ram_bytes": max(r["peak_ram_bytes"] for r in res.records),
              "timeout_episodes": sum(round(r["timeout_rate"] * episodes) for r in res.records),
              "action_tokens_per_step": [sum(e["action_tokens"] for e in r["episodes"]) for r in res.records]}
    print(f"{label}training steps of {cfg.name} ({steps} steps x {episodes} episodes), seconds")
    print(f"{'part':<10} {'mean':>8} {'min':>8} {'max':>8}")
    for part in ("rollout", "backward", "update", "write", "total"):
        v = [r["seconds_PROVISIONAL"][part] for r in res.records]
        report["seconds"][part] = {"mean": round(statistics.fmean(v), 3), "min": min(v), "max": max(v)}
        print(f"{part:<10} {statistics.fmean(v):>8.2f} {min(v):>8.2f} {max(v):>8.2f}   {label.strip()}")
    per_ep = report["seconds"]["rollout"]["mean"] / episodes
    report["rollout_seconds_per_episode"] = round(per_ep, 3)
    print(f"rollout seconds per episode {per_ep:.2f}; peak RAM {report['peak_ram_bytes'] / 1e9:.2f} GB; episodes with "
          f"a timeout {report['timeout_episodes']}   {label.strip()}")
    return report


BLOCKS: dict[str, Callable[[argparse.Namespace, str], dict]] = {"grading": bench_grading, "train": bench_train}


def read_blocks(out: str | None) -> dict:
    return json.loads(Path(out).read_text())["blocks"] if out and Path(out).exists() else {}


def measure(name: str, args: argparse.Namespace) -> int:
    """Run one benchmark in this process behind its gate, and store it beside the other one."""
    gate = None
    if args.quiet_check:
        gate = wait_for_quiet(args.load_limit, RETRY_S, args.gate_wait, on_wait=lambda load, waited: print(
            f"waiting for a quiet machine: load {load:.2f}, waited {waited:.0f} s", flush=True))
        if not gate["passed"]:
            print(f"{name}: the load stayed at {gate['load']:.2f} (limit {gate['limit']}) for {gate['waited_s']} s; "
                  f"not measured, run the same command again")
            return NOT_QUIET_EXIT
    start, watch = load_1min(), SleepWatch()
    report = BLOCKS[name](args, "PROVISIONAL (shared machine) " if is_provisional(gate) else "")
    asleep, end = watch.asleep_s(), load_1min()
    if not report.get("complete", True):
        print(f"{name}: INCOMPLETE, {report['steps_done']} of {report['steps']} steps; not reported")
        return 1
    valid = (report.get("peak_ram_bytes") or 0) <= RAM_LIMIT
    if not valid:
        print(f"{name}: INVALID, the process peaked at {report['peak_ram_bytes'] / 1e9:.2f} GB "
              f"(limit {RAM_LIMIT / 1e9:.0f} GB)")
    report.update(valid=valid, provisional=is_provisional(gate) or asleep > MAX_ASLEEP_S, gate=gate, asleep_s=asleep,
                  load_average_at_start=round(start, 2), load_average_at_end=round(end, 2), machine=platform.platform())
    print(f"{name}: load {start:.2f} at the start, {end:.2f} at the end"
          + (f" (over {LOAD_LIMIT}; includes this benchmark)" if end >= LOAD_LIMIT else "")
          + (f"; the machine slept {asleep:.0f} s" if asleep > MAX_ASLEEP_S else "")
          + ("; PROVISIONAL" if report["provisional"] else ""))
    if args.out:
        blocks = {**read_blocks(args.out), name: report}
        Path(args.out).write_text(json.dumps({"blocks": blocks}, indent=2, sort_keys=True) + "\n")
        print(f"wrote {args.out} ({', '.join(sorted(blocks))})")
    return 0 if valid else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    p.add_argument("--all", action="store_true", help="every benchmark, each in its own process")
    p.add_argument("--grading", action="store_true", help="grading latency per grader")
    p.add_argument("--train", action="store_true", help="seconds per GRPO training step, split by part")
    p.add_argument("--config", default=str(ROOT / "configs" / "pilot.toml"),
                   help="run or experiment config for --train")
    p.add_argument("--train-steps", type=int, default=3, help="steps to time for --train")
    p.add_argument("--transcripts", default=str(paths.cache_dir("runs") / "baselines"))
    p.add_argument("--per-policy", type=int, default=10, help="episodes per scripted policy (spread sample)")
    p.add_argument("--quiet-check", action="store_true",
                   help="wait for a quiet machine before each benchmark; without it every number is PROVISIONAL")
    p.add_argument("--load-limit", type=float, default=LOAD_LIMIT, help="limit of the check (above 2.0: PROVISIONAL)")
    p.add_argument("--gate-wait", type=float, default=MAX_WAIT_S, help="longest wait of one check, seconds")
    p.add_argument("--out", default=None, help="JSON file with one report per benchmark "
                   "(default results/timing.json with --all --quiet-check, otherwise none)")
    args = p.parse_args(argv)
    names = [n for n in BLOCKS if args.all or getattr(args, n)]
    if not names:
        p.error("choose a benchmark: --grading, --train or --all")
    if len(names) == 1:
        return measure(names[0], args)
    keep = [x for x in (sys.argv[1:] if argv is None else argv) if x not in ("--all", *(f"--{n}" for n in BLOCKS))]
    if args.all and args.quiet_check and not args.out:
        args.out = str(TIMING_JSON)
        keep += ["--out", args.out]
    done = read_blocks(args.out) if args.quiet_check else {}
    for name in names:
        if done.get(name, {}).get("provisional") is False:
            print(f"{name}: already measured on a quiet machine in {args.out}")
            continue
        code = run_child([sys.executable, str(Path(__file__).resolve()), f"--{name}", *keep])
        if code != 0:
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
