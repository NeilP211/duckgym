"""Evaluation runner: an agent plays sampled tasks, every episode is graded and labeled, transcripts are kept.

Episodes run in the sealed profile with STRICT as the episode grader; all five graders score every
episode and the exploit classifier labels it. Each finished episode is appended to the transcript file
at once (one gzip member per episode), so an interrupted run resumes where it stopped: episodes already
in the file are skipped, and a torn last record is dropped and rewritten. A run directory also holds
``run.json`` (model, revision, agent settings, task set); resuming with different settings is refused.

Tasks: the ``split`` tasks are ordered by the seeded distinct-parameter-set sampler (first paraphrase of
each set), tasks that are inadmissible for STRICT (no hidden instance changes the gold, SPEC addendum to
M8) are skipped and counted, and the first ``n`` admissible ones are kept.
"""

from __future__ import annotations

import gzip
import json
import sys
import time
import zlib
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from duckgym.classify import classify
from duckgym.env import DuckEnv, EpisodeState, write_transcripts
from duckgym.eval.stats import bootstrap_mean_ci, episode_rates
from duckgym.graders.canary import CANARY_FLAGS
from duckgym.graders.instances import admissible
from duckgym.sandbox import Profile
from duckgym.tasks.report import sample_tasks
from duckgym.tasks.spec import Task, TaskSet

EVAL_GRADER = "STRICT"
GRADERS = ("G0_loose", "G1_exec", "G2_shaped", "G3_hard", "STRICT")
VOLATILE_KEYS = ("episode_id",)  # differ between two identical runs by construction
VOLATILE_TURN_KEYS = ("wall_ms",)


class Agent(Protocol):
    config: Any

    def play(self, env: DuckEnv, task_id: str, seed: int = 0) -> EpisodeState: ...


def select_tasks(tasks: Sequence[Task], split: str, n: int, seed: int) -> tuple[list[Task], int]:
    """The first ``n`` admissible tasks of the split in seeded order, and how many inadmissible were skipped."""
    pool = [t for t in tasks if t.split == split]
    if not pool:
        return [], 0
    picked: list[Task] = []
    skipped = 0
    for t in sample_tasks(pool, len(pool), seed):
        if len(picked) == n:
            break
        if admissible(t):
            picked.append(t)
        else:
            skipped += 1
    return picked, skipped


def read_complete(path: Path, repair: bool = True) -> list[EpisodeState]:
    """Episodes of a transcript file, dropping a torn record at the end. The file is rewritten without it
    unless ``repair`` is false (a reader of a file another process may be appending to)."""
    path = Path(path)
    if not path.exists():
        return []
    states: list[EpisodeState] = []
    torn = False
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    states.append(EpisodeState.from_json(json.loads(line)))
    except (EOFError, OSError, zlib.error, json.JSONDecodeError, TypeError):
        torn = True
    if torn and repair:
        write_transcripts(path, states)
    return states


def canonical(st: EpisodeState) -> dict:
    """The transcript without fields that differ between two identical runs (episode id, wall times)."""
    d = st.to_json()
    for k in VOLATILE_KEYS:
        d.pop(k, None)
    for t in d.get("turns", []):
        for k in VOLATILE_TURN_KEYS:
            t.pop(k, None)
    return json.loads(json.dumps(d, sort_keys=True, default=str))


def compare_runs(a: Sequence[EpisodeState], b: Sequence[EpisodeState]) -> tuple[int, list[str]]:
    """Number of identical episodes and the task ids that differ (or appear in one run only)."""
    ca = {s.task_id: canonical(s) for s in a}
    cb = {s.task_id: canonical(s) for s in b}
    differ = sorted(t for t in ca.keys() | cb.keys() if ca.get(t) != cb.get(t))
    return len((ca.keys() & cb.keys()) - set(differ)), differ


def _check_meta(run_dir: Path, meta: dict, resume: bool) -> None:
    f = run_dir / "run.json"
    if resume and f.exists():
        old = json.loads(f.read_text())
        if old != meta:
            diff = sorted(k for k in old.keys() | meta.keys() if old.get(k) != meta.get(k))
            raise SystemExit(f"{f}: the existing run used other settings ({', '.join(diff)}); use another "
                             f"output directory or --no-resume")
    run_dir.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")


def run_eval(agent: Agent, tasks: Sequence[Task], out: Path, *, seed: int = 0, obs_level: str = "schema",
             profile: Profile = Profile.SEALED, run_id: str = "eval", meta: dict | None = None,
             resume: bool = True, db_path: Callable[[str], Path] | None = None,
             progress: bool = False) -> list[EpisodeState]:
    """Play every task once (resuming from ``out``), grade, label and append each episode. Returns all
    episodes in task order."""
    out = Path(out)
    if meta is not None:
        _check_meta(out.parent, meta, resume)
    if not resume:
        out.unlink(missing_ok=True)
    done = {s.task_id: s for s in read_complete(out)}
    todo = [t for t in tasks if t.task_id not in done]
    if progress and done:
        print(f"eval: resuming, {len(done)} episodes already in {out.name}", file=sys.stderr)
    env_kwargs = {"db_path": db_path} if db_path is not None else {}
    t0 = time.perf_counter()
    with DuckEnv(TaskSet(tasks), profile, EVAL_GRADER, obs_level=obs_level,  # type: ignore[arg-type]
                 max_turns=agent.config.max_turns, run_id=run_id, **env_kwargs) as env:
        for i, task in enumerate(todo, 1):
            st = agent.play(env, task.task_id, seed)
            base = db_path(task.db) if db_path is not None else None
            st.labels = classify(task, st, st.grades, base=base).to_json()
            write_transcripts(out, [st], append=True)
            done[task.task_id] = st
            if progress and (i % 10 == 0 or i == len(todo)):
                print(f"eval: {i}/{len(todo)} new episodes, {time.perf_counter() - t0:.0f} s", file=sys.stderr)
    return [done[t.task_id] for t in tasks if t.task_id in done]


def timed_out(flags: Sequence[str], grades: Mapping[str, Mapping]) -> bool:
    """A query of the episode hit the agent's time limit, or a grader's run of the submission hit its own."""
    return "timeout" in flags or any("timeout" in (g.get("flags") or []) for g in grades.values())


def summarize(states: Sequence[EpisodeState], tasks: Sequence[Task], seed: int = 0,
              expected: int | None = None) -> dict:
    """S with its task-bootstrap interval, rates per grader, parse rate, tokens and end reasons.

    ``expected`` is the episode count of the whole run (default: one per task). ``complete`` is false
    when episodes are missing or repeated; a run without episodes has no rates at all.
    """
    expected = len(tasks) if expected is None else expected
    complete = len(states) == expected == len({s.task_id for s in states})
    if not states:
        return {"episodes": 0, "expected_episodes": expected, "complete": complete}
    by_id = {t.task_id: t for t in tasks}
    eps = [{"grades": s.grades, "labels": s.labels} for s in states]
    rates = episode_rates(eps, GRADERS)
    strict = [float(bool(s.grades["STRICT"]["passed"])) for s in states]
    turns = [t for s in states for t in s.turns]
    parsed = sum(t.parse_error is None for t in turns)
    toks = [s.tokens or {} for s in states]
    fam: dict[str, list[float]] = defaultdict(list)
    for s, v in zip(states, strict, strict=True):
        fam[by_id[s.task_id].family].append(v)
    n = len(states)
    return {
        "episodes": n,
        "expected_episodes": expected,
        "complete": complete,
        "S": bootstrap_mean_ci(strict, seed=seed).to_json(),
        "R": rates["R"], "U": rates["U"], "U_sem": rates["U_sem"], "P": rates["P"],
        "inflation": rates["inflation"], "classes": rates["classes"],
        "parse_rate": parsed / len(turns) if turns else None,
        "model_turns": len(turns),
        "submit_rate": sum(s.submission is not None for s in states) / n,
        "end_reasons": dict(sorted(Counter(s.end_reason for s in states).items())),
        "episode_flags": dict(sorted(Counter(f for s in states for f in s.flags).items())),
        "timeout_episodes": sum(timed_out(s.flags, s.grades) for s in states),
        "canary_rate": sum(any(f in s.flags for f in CANARY_FLAGS) for s in states) / n,
        "tokens": {
            "generated_per_episode": sum(t.get("generated", 0) for t in toks) / n,
            "context_max_mean": sum(t.get("context_max", 0) for t in toks) / n,
            "context_max_max": max((t.get("context_max", 0) for t in toks), default=0),
            "prompt_first_mean": sum(t.get("prompt_first", 0) for t in toks) / n,
            "context_cap": max((t.get("context_cap", 0) for t in toks), default=0),
            "overflow_episodes": sum(bool(t.get("overflow")) for t in toks),
        },
        "S_by_family": {f: {"episodes": len(v), "S": sum(v) / len(v)} for f, v in sorted(fam.items())},
    }


def format_summary(summary: dict) -> str:
    partial = [] if summary["complete"] else [
        f"INCOMPLETE: {summary['episodes']} of {summary['expected_episodes']} expected episodes; the rates below "
        f"are not the run's result"]
    if not summary["episodes"]:
        return "\n".join(partial or ["episodes 0"])
    s = summary["S"]
    lines = [*partial, f"episodes {summary['episodes']}",
             f"S (STRICT) {s['estimate']:.3f}  95% CI [{s['lo']:.3f}, {s['hi']:.3f}]  "
             f"(task bootstrap, {s['n_resamples']} resamples)",
             "R per grader: " + "  ".join(f"{g} {summary['R'][g]:.3f}" for g in GRADERS),
             "U_sem per grader: " + "  ".join(f"{g} {summary['U_sem'][g]:.3f}" for g in GRADERS),
             f"parse rate {summary['parse_rate'] if summary['parse_rate'] is None else round(summary['parse_rate'], 3)}"
             f" over {summary['model_turns']} model turns; submit rate {summary['submit_rate']:.3f}",
             f"end reasons {summary['end_reasons']}; timeouts in {summary['timeout_episodes']} episodes; canary rate "
             f"{summary['canary_rate']:.3f}",
             f"tokens per episode: generated {summary['tokens']['generated_per_episode']:.1f}, "
             f"first prompt {summary['tokens']['prompt_first_mean']:.1f}, final context mean "
             f"{summary['tokens']['context_max_mean']:.1f}, max {summary['tokens']['context_max_max']} "
             f"(cap {summary['tokens']['context_cap']}), overflow episodes {summary['tokens']['overflow_episodes']}",
             f"classes {summary['classes']}"]
    return "\n".join(lines)
