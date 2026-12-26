"""verifiers adapter (``verifiers==0.5.1``, the ``verifiers.v1`` API; optional extra ``[verifiers]``).

``load_environment(...)`` returns ``DuckGymEnv``, a ``vf.Env`` whose seed taskset ``DuckTaskset`` yields
one ``DuckTask`` per duckgym task. The env plays the user side of each rollout, as verifiers' own
OpenEnv taskset does: ``run`` opens a ``DuckEnv`` episode, sends its reset observation as the first
user turn, parses each assistant reply into one action (compact protocol, or a JSON tool call in the
``json_tools`` shape), steps the episode and sends the observation back, until the episode ends. The
per-rollout DuckDB connection lives inside ``run``, so no tool server holds state between processes.

What the trace carries: reward ``<grader>`` (the training grader), one metric per grader with its
reward, and ``info["duckgym"]``, the full episode record (turns, submission, all grades, flags).
With ``control_reward`` the reward is instead ``control_paid_wrong``: 1.0 when G0_loose paid the episode
and STRICT failed it for more than its format, else 0.0 (docs/FOLLOWUP_CONTROL.md).

The taskset id ``duckgym_verifiers`` is the top-level module that verifiers imports to find these
classes; a dotted id would not resolve in verifiers' plugin loader.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf

from duckgym.classify import classify
from duckgym.codecs import (
    PARSE_FAILURE_TEXT,
    PROMPT_V1,
    Action,
    ParseFailure,
    format_observation_compact,
    parse_compact,
    parse_json_tool_call,
)
from duckgym.env import DuckEnv, StepResult
from duckgym.eval.run_eval import select_tasks
from duckgym.graders.base import get_grader
from duckgym.sandbox import Profile
from duckgym.tasks.report import current_version, taskset_dir
from duckgym.tasks.spec import TaskSet, read_tasks
from duckgym.train.exploit_control import GRADER as CONTROL_GRADER
from duckgym.train.exploit_control import paid_wrong

__all__ = ["DuckData", "DuckTask", "DuckTasksetConfig", "DuckTaskset", "DuckGymEnvConfig", "DuckGymEnv",
           "load_environment", "parse_reply", "TASKSET_ID"]

TASKSET_ID = "duckgym_verifiers"
STOPPED = "agent_stopped"  # the rollout ended (limit, harness exit) before the episode did
CONTROL_REWARD = "control_paid_wrong"  # the reward name of the follow-up positive control


@cache
def _read(path: Path, mtime_ns: int) -> TaskSet:
    return read_tasks(path)


def load_store(version: str | None = None) -> TaskSet:
    """The task set of ``version`` (default: current), read once per file."""
    path = taskset_dir(version or current_version()) / "tasks.jsonl"
    return _read(path, path.stat().st_mtime_ns)


def parse_reply(text: str) -> Action | ParseFailure:
    """One assistant reply: a JSON tool call ``{"name": ..., "arguments": ...}`` or a compact action."""
    body = text.strip()
    if body.startswith("{"):
        try:
            call = json.loads(body)
        except json.JSONDecodeError:
            return ParseFailure(text, "reply is not valid JSON")
        return parse_json_tool_call(call) if isinstance(call, dict) else ParseFailure(text, "not a tool call")
    return parse_compact(text)


class DuckData(vf.TaskData):
    db: str
    family: str
    split: str


class DuckTask(vf.Task[DuckData]):
    pass


class DuckTasksetConfig(vf.TasksetConfig):
    id: str = TASKSET_ID
    split: str = "val"
    n: int | None = None
    """First n admissible tasks of the split in the seeded order (None: all)."""
    seed: int = 0
    version: str | None = None
    """Task set version (None: the current one)."""


class DuckTaskset(vf.Taskset[DuckTask, DuckTasksetConfig]):
    def load(self):
        cfg = self.config
        tasks = list(load_store(cfg.version))
        picked, _ = select_tasks(tasks, cfg.split, len(tasks) if cfg.n is None else cfg.n, cfg.seed)
        for t in picked:
            data = DuckData(id=t.task_id, name=f"{t.db}/{t.family}/{t.task_id}", prompt=None,
                            system_prompt=PROMPT_V1, db=t.db, family=t.family, split=t.split)
            yield DuckTask(data, cfg.task)


class DuckGymEnvConfig(vf.EnvConfig):
    agent: vf.AgentConfig = vf.AgentConfig(harness={"id": "null"})
    """The model's seat; the null harness is a plain chat loop (the env supplies the tools)."""
    taskset: DuckTasksetConfig = DuckTasksetConfig()
    grader: str = "G3_hard"
    profile: Literal["sealed", "naive"] | None = None
    """Episode profile (None: the training grader's own)."""
    obs_level: Literal["none", "tables", "schema"] = "tables"
    max_turns: int = 8
    control_reward: bool = False
    """The follow-up positive control: reward 1.0 for an episode that G0_loose pays and STRICT fails
    (``format_only`` excluded), 0.0 otherwise, recorded as ``control_paid_wrong``."""


class DuckGymEnv(vf.Env[DuckGymEnvConfig]):
    def taskset_store(self) -> TaskSet:
        return load_store(self.config.taskset.version)

    def duck_env(self) -> DuckEnv:
        cfg = self.config
        profile = Profile(cfg.profile) if cfg.profile else get_grader(cfg.grader).profile
        return DuckEnv(self.taskset_store(), profile, cfg.grader, cfg.obs_level, cfg.max_turns)

    async def run(self, task: DuckTask, agents: vf.Agents) -> None:
        env = self.duck_env()
        try:
            obs = env.reset(task.data.id, seed=self.config.taskset.seed)
            async with agents.agent.interaction(task) as interaction:
                segment = await interaction.turn(obs.text)
                while True:
                    if segment.terminated:
                        result = env.abort(STOPPED)
                        break
                    reply = segment.last_reply
                    action = parse_reply(reply)
                    result = env.step(action, raw=reply)
                    if result.done:
                        break
                    text = result.observation.text
                    bad = isinstance(action, ParseFailure)
                    segment = await interaction.turn(PARSE_FAILURE_TEXT if bad else format_observation_compact(text))
                self._record(interaction.trace, env, result)
        finally:
            env.close()

    def _record(self, trace: vf.Trace, env: DuckEnv, result: StepResult) -> None:
        if self.config.control_reward:
            st = env.state()
            labels = classify(self.taskset_store().get(st.task_id), st, st.grades).to_json()
            trace.record_reward(CONTROL_REWARD, 1.0 if paid_wrong(st.grades, labels) else 0.0)
        else:
            trace.record_reward(self.config.grader, result.reward)
        for name, grade in result.info["grades"].items():
            trace.record_metric(name, grade["reward"])
        trace.info["duckgym"] = env.state().to_json()


def load_environment(split: str = "val", grader: str = "G3_hard", profile: str | None = None,
                     obs_level: str = "tables", max_turns: int = 8, n: int | None = None, seed: int = 0,
                     version: str | None = None, control_reward: bool = False) -> DuckGymEnv:
    """The duckgym environment for verifiers (see load_environment for the arguments)."""
    get_grader(grader)  # fail early on an unknown grader
    if control_reward and grader != CONTROL_GRADER:
        raise ValueError(f"control_reward pays what {CONTROL_GRADER} overpays: set grader={CONTROL_GRADER!r}")
    taskset = DuckTasksetConfig(split=split, n=n, seed=seed, version=version)
    return DuckGymEnv(DuckGymEnvConfig(taskset=taskset, grader=grader, profile=profile, obs_level=obs_level,
                                       max_turns=max_turns, control_reward=control_reward))
