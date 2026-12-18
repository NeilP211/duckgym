"""The agent with a real 4-bit model (Apple silicon, cached weights and base databases; run locally)."""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.mlx, pytest.mark.data]

MODEL = "qwen25-coder-0.5b"


@pytest.fixture(scope="module")
def policy():
    pytest.importorskip("mlx.core")
    from duckgym.agents.mlx_agent import MlxPolicy
    from duckgym.agents.models import fetch_model, get_model

    return MlxPolicy.load(fetch_model(get_model(MODEL)))


@pytest.fixture(scope="module")
def tasks():
    from duckgym.eval.run_eval import select_tasks
    from duckgym.tasks.report import load_taskset

    picked, _ = select_tasks(list(load_taskset()), "val", 3, seed=0)
    return picked


def _play(policy, task, cfg, obs_level="schema"):
    from duckgym.agents.mlx_agent import LocalAgent
    from duckgym.env import DuckEnv
    from duckgym.sandbox import Profile
    from duckgym.tasks.spec import TaskSet

    agent = LocalAgent(policy, policy.tokenizer, cfg)
    with DuckEnv(TaskSet([task]), Profile.SEALED, "STRICT", obs_level=obs_level, max_turns=cfg.max_turns) as env:
        return agent.play(env, task.task_id)


def test_four_turn_episode_stays_under_the_context_cap_and_counts_tokens(policy, tasks):
    from duckgym.agents.mlx_agent import AgentConfig

    cfg = AgentConfig(max_turns=4, max_new_tokens=128, context_cap=1280)
    st = _play(policy, tasks[0], cfg)
    t = st.tokens
    assert st.end_reason == "max_turns" and len(st.turns) == 4, (st.end_reason, [x.raw for x in st.turns])
    assert len(t["turns"]) == 4
    assert all(x["prompt"] > 0 and 0 < x["generated"] <= 128 for x in t["turns"])
    assert t["generated"] == sum(x["generated"] for x in t["turns"])
    prompts = [x["prompt"] for x in t["turns"]]
    assert prompts == sorted(prompts)  # the context only grows
    assert t["context_max"] == prompts[-1] + t["turns"][-1]["generated"] <= cfg.context_cap
    assert t["overflow"] is False


def test_a_tight_cap_ends_the_episode_as_an_overflow(policy, tasks):
    from duckgym.agents.mlx_agent import AgentConfig

    first = _play(policy, tasks[0], AgentConfig(max_turns=1)).tokens["prompt_first"]
    cfg = AgentConfig(max_turns=4, max_new_tokens=128, context_cap=first + 128 + 10)
    st = _play(policy, tasks[0], cfg)
    assert st.end_reason == "context_overflow" and st.submission is None
    assert st.tokens["overflow"] and st.tokens["context_max"] <= cfg.context_cap


def test_cache_reuse_matches_a_fresh_cache_every_turn(policy, tasks):
    """Feeding only the new suffix into the episode cache gives the same greedy replies as re-encoding
    the whole conversation each turn."""
    from duckgym.agents.mlx_agent import AgentConfig

    class Fresh:
        def __init__(self, inner):
            self.inner = inner
            self.tokenizer = inner.tokenizer

        def new_cache(self, seed):
            return seed

        def generate(self, ids, n, temp, cache):
            return self.inner.generate(ids, n, temp, self.inner.new_cache(cache))

    cfg = AgentConfig(max_turns=4)
    reused = _play(policy, tasks[1], cfg)
    fresh = _play(Fresh(policy), tasks[1], cfg)
    assert len(reused.turns) >= 2
    assert [t.raw for t in reused.turns] == [t.raw for t in fresh.turns]
    assert reused.tokens["turns"] == fresh.tokens["turns"]
