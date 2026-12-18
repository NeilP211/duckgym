"""Thin OpenEnv adapter (``openenv-core==0.3.0``; optional extra ``[openenv]``). No server.

``DuckOpenEnv`` is an ``openenv.core.Environment`` whose ``reset``, ``step`` and ``state`` map onto one
``DuckEnv`` episode. Actions, observations and state are OpenEnv's pydantic types (0.3.0 defines them
as pydantic models, not dataclasses). ``reset`` needs ``task_id``; a caller's ``episode_id`` is kept as
the episode's run id. Rewards are 0.0 until the episode ends; the final observation carries the
training grader's reward and every grade in ``metadata``. ``state`` is the full episode record plus
OpenEnv's ``step_count``. ``timeout_s`` is not used: the sandbox applies its own SQL timeout.
"""

from __future__ import annotations

from typing import Any, Literal

from openenv.core import Action, Environment, Observation, State

from duckgym.codecs import Action as DuckEnvAction
from duckgym.env import DuckEnv, TaskStore
from duckgym.graders.base import get_grader
from duckgym.sandbox import Profile

__all__ = ["DuckAction", "DuckObservation", "DuckState", "DuckOpenEnv"]


class DuckAction(Action):
    tool: Literal["list_tables", "describe_table", "run_sql", "submit"]
    arg: str = ""


class DuckObservation(Observation):
    text: str = ""
    turn: int = 0


class DuckState(State):
    """OpenEnv state; the extra fields are the duckgym episode record (``EpisodeState.to_json``)."""


class DuckOpenEnv(Environment[DuckAction, DuckObservation, DuckState]):
    def __init__(self, tasks: TaskStore, grader: str = "G3_hard", profile: Profile | None = None,
                 obs_level: str = "tables", max_turns: int = 8, **env_kwargs: Any) -> None:
        super().__init__()
        self._env = DuckEnv(tasks, profile or get_grader(grader).profile, grader, obs_level,  # type: ignore[arg-type]
                            max_turns, **env_kwargs)

    def reset(self, seed: int | None = None, episode_id: str | None = None, task_id: str | None = None,
              **kwargs: Any) -> DuckObservation:
        if task_id is None:
            raise ValueError("reset needs task_id")
        self._env.run_id = episode_id or ""
        obs = self._env.reset(task_id, seed=seed or 0)
        return DuckObservation(text=obs.text, turn=obs.turn, done=False, reward=None)

    def step(self, action: DuckAction, timeout_s: float | None = None, **kwargs: Any) -> DuckObservation:
        res = self._env.step(DuckEnvAction(action.tool, action.arg))
        meta = {"grades": res.info["grades"], "end_reason": res.info["end_reason"]} if res.done else {}
        return DuckObservation(text=res.observation.text, turn=res.observation.turn, done=res.done,
                               reward=res.reward, metadata=meta)

    @property
    def state(self) -> DuckState:
        ep = self._env.state().to_json()
        return DuckState(step_count=len(ep["turns"]), **ep)

    def close(self) -> None:
        self._env.close()
