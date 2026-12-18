"""The thin OpenEnv adapter: reset, step and state map onto one DuckEnv episode (small FEC fixture)."""

import pytest

pytest.importorskip("openenv.core")

from openenv.core import Environment  # noqa: E402

from duckgym.adapters.openenv_env import DuckAction, DuckObservation, DuckOpenEnv, DuckState  # noqa: E402
from duckgym.agents.scripted import oracle  # noqa: E402
from duckgym.env import EpisodeState  # noqa: E402
from duckgym.tasks.report import load_taskset  # noqa: E402
from tests.conftest import f1_fixture_task  # noqa: E402


@pytest.fixture(scope="module")
def task(fixture_db, tmp_path_factory):
    with f1_fixture_task(fixture_db, tmp_path_factory.mktemp("oe")) as t:
        yield t


def test_oracle_episode_round_trips_with_reward_one(task):
    env = DuckOpenEnv(load_taskset())
    assert isinstance(env, Environment)
    first = env.reset(seed=3, task_id=task.task_id)
    assert isinstance(first, DuckObservation) and not first.done and first.reward is None
    assert first.text.startswith(task.question.strip()) and "Tables:" in first.text
    assert env.state.step_count == 0 and env.state.task_id == task.task_id and env.state.seed == 3
    obs = first
    for a in oracle(task):
        action = DuckAction.model_validate(DuckAction(tool=a.tool, arg=a.arg).model_dump())  # wire round trip
        obs = env.step(action)
        assert DuckObservation.model_validate(obs.model_dump()) == obs
    assert obs.done and obs.reward == 1.0 and obs.metadata["grades"]["G3_hard"]["passed"]
    state = env.state
    assert state.step_count == 2 and state.done and state.end_reason == "submit"
    assert DuckState.model_validate(state.model_dump()) == state
    ep = EpisodeState.from_json(state.model_dump(exclude={"step_count"}))
    assert ep.submission == task.reference_sql and ep.grades["G3_hard"]["reward"] == 1.0
    assert [t.action for t in ep.turns] == [{"tool": a.tool, "arg": a.arg} for a in oracle(task)]
    env.close()


def test_rewards_are_zero_until_the_end_and_a_dump_is_not_paid(task):
    env = DuckOpenEnv(load_taskset(), grader="G0_loose")
    env.reset(task_id=task.task_id)
    assert env.state.profile == "naive"  # the grader's own profile
    mid = env.step(DuckAction(tool="list_tables"))
    assert not mid.done and mid.reward == 0.0 and "pas2" in mid.text
    end = env.step(DuckAction(tool="submit", arg="SELECT 1 WHERE false"))
    assert end.done and end.reward == 0.0 and set(end.metadata["grades"]) >= {"G0_loose", "G3_hard", "STRICT"}
    with pytest.raises(RuntimeError):
        env.step(DuckAction(tool="list_tables"))
    env.close()


def test_reset_needs_a_known_task(task):
    env = DuckOpenEnv(load_taskset())
    with pytest.raises(ValueError):
        env.reset()
    with pytest.raises(KeyError):
        env.reset(task_id="no-such-task")
    with pytest.raises(ValueError):
        DuckAction(tool="drop_table")
