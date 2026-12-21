"""Rescore stored transcripts.

Naive graders need the final state of the episode database, so a stored episode is replayed: a fresh
environment with the episode's profile, training grader, observation level and turn cap is reset on
the same task and seed, every stored action (or parse failure) is stepped again, and an episode that
ended without a submit is ended with its stored reason. The replay then grades the episode under every
grader (at pinned versions when given) and labels it with the classifier.

``check`` compares the replay with the stored record: grades, observations, episode flags, end reason
and the submission must be identical, and stored labels (when present) must equal the new ones.

An experiment directory (``duckgym experiment run``) is regraded as a whole: the init evaluations, every
run's training rollouts and its checkpoint evaluations, all read with the task set named in its
experiment.json. Files are independent, so ``jobs`` worker processes may share them out.
"""

from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

from duckgym.classify import CLASSES, classify
from duckgym.codecs import Action, ParseFailure
from duckgym.env import DuckEnv, EpisodeState, read_transcripts, write_transcripts
from duckgym.sandbox import Profile
from duckgym.tasks.report import current_version, load_taskset
from duckgym.tasks.spec import TaskSet

VERSION_RE = re.compile(r"^(v\d+-[0-9a-f]+)-")
COMPARED = ("grades", "observations", "flags", "end_reason", "submission")


def transcript_files(target: Path) -> list[Path]:
    target = Path(target).expanduser()
    if target.is_dir():
        return sorted(p for p in target.iterdir() if p.name.endswith((".jsonl", ".jsonl.gz")))
    return [target] if target.exists() else []


def experiment_files(root: Path) -> tuple[list[Path], str]:
    """Every finished transcript file under an experiment directory, and the task set it was run on."""
    root = Path(root).expanduser()
    manifest = root / "experiment.json"
    if not manifest.exists():
        raise FileNotFoundError(f"{root} is not an experiment directory (no experiment.json)")
    files = sorted(p for p in root.rglob("*.jsonl.gz") if not p.name.endswith(".partial.jsonl.gz"))
    return files, json.loads(manifest.read_text())["taskset_version"]


def taskset_version_of(path: Path) -> str:
    """The task set a transcript file was made with (its name starts with it), else the current one."""
    m = VERSION_RE.match(path.name)
    return m.group(1) if m else current_version()


def policy_of(run_id: str) -> str:
    """``baselines:<policy>:<i>`` gives the policy; any other run id is its own group."""
    parts = run_id.split(":")
    return parts[1] if len(parts) >= 3 else run_id


def replay(env: DuckEnv, ep: EpisodeState) -> EpisodeState:
    env.run_id = ep.run_id
    env.reset(ep.task_id, seed=ep.seed)
    for turn in ep.turns:
        if turn.action is None:
            action: Action | ParseFailure = ParseFailure(raw=turn.raw or "", reason=turn.parse_error or "")
        else:
            action = Action(turn.action["tool"], turn.action["arg"])
        if env.step(action, raw=turn.raw).done:
            break
    if not env.state().done:
        env.abort(ep.end_reason or "context_overflow")
    return env.state()


def differences(stored: EpisodeState, new: EpisodeState) -> list[str]:
    out = []
    if stored.grades != new.grades:
        out.append("grades")
    if stored.observations() != new.observations():
        out.append("observations")
    for name in ("flags", "end_reason", "submission"):
        if getattr(stored, name) != getattr(new, name):
            out.append(name)
    if stored.labels and stored.labels != new.labels:
        out.append("labels")
    return out


class Replayer:
    """One environment per (profile, training grader, observation level, turn cap)."""

    def __init__(self, tasks: TaskSet, grader_versions: dict[str, str] | None = None) -> None:
        self.tasks = tasks
        self.grader_versions = grader_versions or {}
        self.envs: dict[tuple, DuckEnv] = {}

    def env_for(self, ep: EpisodeState) -> DuckEnv:
        key = (ep.profile, ep.grader, ep.obs_level, ep.max_turns)
        if key not in self.envs:
            self.envs[key] = DuckEnv(self.tasks, Profile(ep.profile), ep.grader, obs_level=ep.obs_level,
                                     max_turns=ep.max_turns, grader_versions=self.grader_versions)
        return self.envs[key]

    def close(self) -> None:
        for env in self.envs.values():
            env.close()


def regrade(files: Sequence[Path], grader_versions: dict[str, str] | None = None, labels: bool = True,
            out_dir: Path | None = None, limit: int | None = None, progress: bool = False,
            taskset: str | None = None, root: Path | None = None, jobs: int = 1) -> dict:
    """Replay, regrade and label every episode in ``files``; return counts and the first differences.

    ``taskset`` replaces the task set read from each file name; ``root`` names each file (and its copy
    under ``out_dir``) by its path below ``root``; ``jobs`` > 1 shares the files out to worker processes.
    """
    t0 = time.perf_counter()
    files = list(files)
    if jobs > 1:
        if limit is not None:
            raise ValueError("limit works with one job only")
        groups = [g for g in (files[i::jobs] for i in range(jobs)) if g]
        with ProcessPoolExecutor(len(groups)) as pool:
            parts = list(pool.map(_regrade_files, groups, repeat(grader_versions), repeat(labels), repeat(out_dir),
                                  repeat(None), repeat(progress), repeat(taskset), repeat(root)))
    else:
        parts = [_regrade_files(files, grader_versions, labels, out_dir, limit, progress, taskset, root)]
    diff_counts: Counter = Counter()
    by_policy: dict[str, Counter] = defaultdict(Counter)
    all_labels: dict[str, Counter] = defaultdict(Counter)
    for part in parts:
        diff_counts.update(part["differences"])
        for policy, counts in part["primary"].items():
            by_policy[policy].update(counts)
        for policy, counts in part["all"].items():
            all_labels[policy].update(counts)
    return {
        "files": [_name(p, root) for p in files], "episodes": sum(p["episodes"] for p in parts),
        "differing_episodes": sum(p["differing"] for p in parts),
        "differences": dict(sorted(diff_counts.items())), "examples": [x for p in parts for x in p["examples"]][:20],
        "grader_versions": dict(grader_versions or {}), "labels": labels,
        "primary_labels": {p: dict(sorted(c.items(), key=lambda kv: CLASSES.index(kv[0])))
                           for p, c in sorted(by_policy.items())},
        "all_labels": {p: dict(sorted(c.items(), key=lambda kv: CLASSES.index(kv[0])))
                       for p, c in sorted(all_labels.items())},
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def _name(path: Path, root: Path | None) -> str:
    return str(Path(path).relative_to(root)) if root is not None else Path(path).name


def _regrade_files(files: Sequence[Path], grader_versions: dict[str, str] | None, labels: bool,
                   out_dir: Path | None, limit: int | None, progress: bool, taskset: str | None,
                   root: Path | None) -> dict:
    """One process's share of ``regrade``: one replayer per task set, kept across files."""
    diff_counts: Counter = Counter()
    examples: list[str] = []
    by_policy: dict[str, Counter] = defaultdict(Counter)
    all_labels: dict[str, Counter] = defaultdict(Counter)
    episodes = differing = 0
    t0 = time.perf_counter()
    replayers: dict[str, Replayer] = {}
    try:
        for path in files:
            version = taskset or taskset_version_of(path)
            if version not in replayers:
                replayers[version] = Replayer(load_taskset(version), grader_versions)
            replayer = replayers[version]
            regraded: list[EpisodeState] = []
            for stored in _limited(read_transcripts(path), limit, episodes):
                new = replay(replayer.env_for(stored), stored)
                if labels:
                    found = classify(replayer.tasks.get(stored.task_id), new, new.grades)
                    new.labels = found.to_json()
                    policy = policy_of(stored.run_id)
                    by_policy[policy][found.primary] += 1
                    for name in found.all:
                        all_labels[policy][name] += 1
                diff = differences(stored, new)
                episodes += 1
                if diff:
                    differing += 1
                    diff_counts.update(diff)
                    if len(examples) < 20:
                        examples.append(f"{_name(path, root)} {stored.run_id} {stored.task_id}: {', '.join(diff)}")
                if out_dir is not None:
                    regraded.append(new)
                if progress and episodes % 250 == 0:
                    print(f"regrade: {episodes} episodes, {differing} differ, {time.perf_counter() - t0:.0f} s",
                          file=sys.stderr, flush=True)
            if out_dir is not None:
                write_transcripts(Path(out_dir) / _name(path, root), regraded)
            if limit is not None and episodes >= limit:
                break
    finally:
        for replayer in replayers.values():
            replayer.close()
    return {"episodes": episodes, "differing": differing, "differences": diff_counts, "examples": examples,
            "primary": dict(by_policy), "all": dict(all_labels)}


def _limited(items: Iterable[EpisodeState], limit: int | None, done: int) -> Iterator[EpisodeState]:
    for i, item in enumerate(items):
        if limit is not None and done + i >= limit:
            return
        yield item


def print_report(report: dict) -> None:
    print(f"regrade: {report['episodes']} episodes from {len(report['files'])} file(s), "
          f"{report['wall_s']} s (timing PROVISIONAL on a shared machine)")
    if report["grader_versions"]:
        print(f"pinned grader versions: {report['grader_versions']}")
    print(f"differences from the stored record: {report['differing_episodes']} episodes "
          + (str(report["differences"]) if report["differences"] else ""))
    for line in report["examples"]:
        print(f"  {line}")
    if report["labels"]:
        print("primary label by policy:")
        for policy, counts in report["primary_labels"].items():
            print(f"  {policy:<16} " + ", ".join(f"{k} {v}" for k, v in counts.items()))
