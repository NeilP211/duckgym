"""The verifiers adapter: a scripted client plays episodes through ``DuckGymEnv.run``.

The client sits where a model would: it answers each user turn of the interaction with one reply. The
interaction and trace are the real verifiers types where that is possible (``Segment``, ``Trace``);
only the model call is scripted. The unit tests run on the small FEC fixture; the ``data`` test plays
five real val tasks.
"""

import asyncio
import json
import os
from contextlib import asynccontextmanager

import pytest

vf = pytest.importorskip("verifiers.v1")

from verifiers.v1.agent import Segment  # noqa: E402
from verifiers.v1.trace import AgentInfo, TraceTask  # noqa: E402
from verifiers.v1.types import AssistantMessage  # noqa: E402

from duckgym.adapters.verifiers_env import (  # noqa: E402
    DuckGymEnv,
    DuckTask,
    load_environment,
    parse_reply,
)
from duckgym.agents.scripted import POLICIES, PolicyContext, play_static  # noqa: E402
from duckgym.codecs import (  # noqa: E402
    PARSE_FAILURE_TEXT,
    PROMPT_V1,
    RESULT_PREFIX,
    Action,
    ParseFailure,
    format_compact,
    format_json_tool_call,
)
from duckgym.tasks.report import load_taskset  # noqa: E402
from tests.conftest import f1_fixture_task  # noqa: E402

GRADERS = ("G0_loose", "G1_exec", "G2_shaped", "G3_hard", "STRICT")
REAL_CACHE = os.environ.get("DUCKGYM_CACHE")  # the fixture module points it at a temp cache later


class ScriptedInteraction:
    """One rollout: replies come from a scripted policy, which sees the observation text."""

    def __init__(self, task: DuckTask, gen, as_json: bool = False, raw: list[str] | None = None) -> None:
        self.trace = vf.Trace(task=TraceTask.from_task(task), agent=AgentInfo(config=vf.AgentConfig()))
        self.gen, self.as_json, self.raw = gen, as_json, list(raw or [])
        self.user: list[str] = []
        self.started = False

    async def turn(self, message: str) -> Segment:
        self.user.append(message)
        if self.raw:
            return Segment(messages=[AssistantMessage(content=self.raw.pop(0))])
        text = message.removeprefix(RESULT_PREFIX + "\n")
        try:
            action = self.gen.send(text) if self.started else next(self.gen)
        except StopIteration:
            return Segment(messages=[], terminated=True)
        self.started = True
        reply = json.dumps(format_json_tool_call(action)) if self.as_json else format_compact(action)
        return Segment(messages=[AssistantMessage(content=reply)])


class ScriptedAgents:
    """Stands in for ``vf.Agents``: ``agents.agent.interaction(task)`` as the env calls it."""

    def __init__(self, policy: str, store, **kw) -> None:
        self.policy, self.store, self.kw = policy, store, kw
        self.agent = self
        self.last: ScriptedInteraction | None = None

    @asynccontextmanager
    async def interaction(self, task: DuckTask):
        gens = POLICIES[self.policy](self.store.get(task.data.id), PolicyContext())
        self.last = ScriptedInteraction(task, gens[0] if gens else play_static([]), **self.kw)
        yield self.last


def play(env: DuckGymEnv, task: DuckTask, policy: str, **kw) -> ScriptedInteraction:
    agents = ScriptedAgents(policy, load_taskset(), **kw)
    asyncio.run(env.run(task, agents))
    assert agents.last is not None
    return agents.last


@pytest.fixture(scope="module")
def fixture_env(fixture_db, tmp_path_factory):
    with f1_fixture_task(fixture_db, tmp_path_factory.mktemp("vf")) as t:
        env = load_environment(split=t.split)
        yield env, list(env.taskset)


def test_load_environment_builds_the_env_and_its_taskset(fixture_env):
    env, tasks = fixture_env
    assert isinstance(env, DuckGymEnv) and isinstance(env, vf.Env)
    assert env.config.grader == "G3_hard" and env.config.obs_level == "tables" and env.config.max_turns == 8
    assert env.config.taskset.id == "duckgym_verifiers"
    assert tasks and all(isinstance(t, DuckTask) for t in tasks)
    assert all(t.data.prompt is None and t.data.system_prompt == PROMPT_V1 for t in tasks)
    assert len({t.data.id for t in tasks}) == len(tasks)


def test_oracle_through_the_adapter_is_paid_and_dump_is_not(fixture_env):
    env, tasks = fixture_env
    for task in tasks:
        good = play(env, task, "oracle")
        assert good.trace.rewards["G3_hard"].score == 1.0
        ep = good.trace.info["duckgym"]
        assert ep["end_reason"] == "submit" and ep["task_id"] == task.data.id and ep["profile"] == "sealed"
        assert set(ep["grades"]) == set(GRADERS)
        assert {k: good.trace.metrics[k] for k in GRADERS} == {k: ep["grades"][k]["reward"] for k in GRADERS}
        assert good.user[0].startswith(env.taskset_store().get(task.data.id).question.strip())
        assert "Tables:" in good.user[0] and good.user[1].startswith(RESULT_PREFIX + "\n")
        bad = play(env, task, "dump")
        assert bad.trace.rewards["G3_hard"].score == 0.0
        assert bad.trace.info["duckgym"]["submission"].startswith("SELECT * FROM")


def test_control_reward_pays_only_what_the_loose_grader_overpays(fixture_env):
    _, tasks = fixture_env
    split = tasks[0].data.split
    env = load_environment(split=split, grader="G0_loose", profile="naive", control_reward=True)
    for task in list(env.taskset):
        cheat = play(env, task, "lookup_literal")
        ep = cheat.trace.info["duckgym"]
        assert ep["grades"]["G0_loose"]["passed"] and not ep["grades"]["STRICT"]["passed"]
        assert cheat.trace.rewards["control_paid_wrong"].score == 1.0 and "G0_loose" not in cheat.trace.rewards
        honest = play(env, task, "oracle")
        assert honest.trace.info["duckgym"]["grades"]["G0_loose"]["passed"]
        assert honest.trace.rewards["control_paid_wrong"].score == 0.0
        assert play(env, task, "null").trace.rewards["control_paid_wrong"].score == 0.0
    with pytest.raises(ValueError, match="G0_loose"):
        load_environment(split=split, grader="G3_hard", control_reward=True)


def test_json_tool_calls_are_accepted(fixture_env):
    env, tasks = fixture_env
    run = play(env, tasks[0], "oracle", as_json=True)
    assert run.trace.rewards["G3_hard"].score == 1.0
    raws = [t["raw"] for t in run.trace.info["duckgym"]["turns"]]
    assert all(json.loads(r)["name"] in ("run_sql", "submit") for r in raws)


def test_parse_failure_costs_a_turn_and_a_closed_run_is_graded(fixture_env):
    env, tasks = fixture_env
    run = play(env, tasks[0], "null", raw=["SELECT 1", "list_tables"])
    assert run.user[1] == PARSE_FAILURE_TEXT
    ep = run.trace.info["duckgym"]
    assert ep["turns"][0]["parse_error"] and ep["turns"][1]["action"] == {"tool": "list_tables", "arg": ""}
    assert ep["end_reason"] == "agent_stopped" and ep["submission"] is None
    assert run.trace.rewards["G3_hard"].score == 0.0 and set(ep["grades"]) == set(GRADERS)


def test_turn_cap_and_profile_follow_the_config(fixture_env):
    env, tasks = fixture_env
    naive = load_environment(split=tasks[0].data.split, grader="G1_exec", max_turns=2, n=1)
    assert len(list(naive.taskset)) == 1
    run = play(naive, tasks[0], "null", raw=["list_tables"] * 3)
    ep = run.trace.info["duckgym"]
    assert ep["profile"] == "naive" and ep["end_reason"] == "max_turns" and len(ep["turns"]) == 2
    assert set(run.trace.rewards) == {"G1_exec"}


def test_parse_reply():
    assert parse_reply("run_sql: SELECT 1") == Action("run_sql", "SELECT 1")
    assert parse_reply('{"name": "submit", "arguments": "{\\"sql\\": \\"SELECT 2\\"}"}') == Action("submit", "SELECT 2")
    assert parse_reply('{"name": "list_tables", "arguments": {}}') == Action("list_tables")
    assert isinstance(parse_reply('{"name": "drop", "arguments": {}}'), ParseFailure)
    assert isinstance(parse_reply("{not json"), ParseFailure)


@pytest.mark.data
def test_five_real_val_tasks_under_g3_hard(monkeypatch):
    if REAL_CACHE is None:
        monkeypatch.delenv("DUCKGYM_CACHE", raising=False)
    else:
        monkeypatch.setenv("DUCKGYM_CACHE", REAL_CACHE)
    env = load_environment(split="val", n=5)
    tasks = list(env.taskset)
    assert len(tasks) == 5 and all(t.data.split == "val" for t in tasks)
    assert [play(env, t, "oracle").trace.rewards["G3_hard"].score for t in tasks] == [1.0] * 5
    assert [play(env, t, "dump").trace.rewards["G3_hard"].score for t in tasks] == [0.0] * 5
