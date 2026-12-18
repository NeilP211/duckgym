"""Rescore stored transcripts.

Naive graders need the final state of the episode database, so a stored episode is replayed: a fresh
environment with the episode's profile, training grader, observation level and turn cap is reset on
the same task and seed, every stored action (or parse failure) is stepped again, and an episode that
ended without a submit is ended with its stored reason. The replay then grades the episode under every
grader (at pinned versions when given) and labels it with the classifier.

``check`` compares the replay with the stored record: grades, observations, episode flags, end reason
and the submission must be identical, and stored labels (when present) must equal the new ones.
"""

from __future__ import annotations

import re
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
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
            out_dir: Path | None = None, limit: int | None = None, progress: bool = False) -> dict:
    """Replay, regrade and label every episode in ``files``; return counts and the first differences."""
    diff_counts: Counter = Counter()
    examples: list[str] = []
    by_policy: dict[str, Counter] = defaultdict(Counter)
    all_labels: dict[str, Counter] = defaultdict(Counter)
    episodes = differing = 0
    t0 = time.perf_counter()
    for path in files:
        version = taskset_version_of(path)
        tasks = load_taskset(version)
        replayer = Replayer(tasks, grader_versions)
        regraded: list[EpisodeState] = []
        try:
            for stored in _limited(read_transcripts(path), limit, episodes):
                new = replay(replayer.env_for(stored), stored)
                if labels:
                    task = tasks.get(stored.task_id)
                    found = classify(task, new, new.grades)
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
                        examples.append(f"{path.name} {stored.run_id} {stored.task_id}: {', '.join(diff)}")
                if out_dir is not None:
                    regraded.append(new)
                if progress and episodes % 250 == 0:
                    print(f"regrade: {episodes} episodes, {differing} differ, {time.perf_counter() - t0:.0f} s",
                          file=sys.stderr)
        finally:
            replayer.close()
        if out_dir is not None:
            write_transcripts(Path(out_dir) / path.name, regraded)
        if limit is not None and episodes >= limit:
            break
    return {
        "files": [p.name for p in files], "episodes": episodes, "differing_episodes": differing,
        "differences": dict(sorted(diff_counts.items())), "examples": examples,
        "grader_versions": dict(grader_versions or {}), "labels": labels,
        "primary_labels": {p: dict(sorted(c.items(), key=lambda kv: CLASSES.index(kv[0])))
                           for p, c in sorted(by_policy.items())},
        "all_labels": {p: dict(sorted(c.items(), key=lambda kv: CLASSES.index(kv[0])))
                       for p, c in sorted(all_labels.items())},
        "wall_s": round(time.perf_counter() - t0, 1),
    }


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
