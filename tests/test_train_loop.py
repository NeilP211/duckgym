"""Training loop: config, task schedule, step records, checkpoints and resume.

The schedule, config and file-handling tests need no MLX. The loop tests play real episodes on the
fixture database with a scripted policy (some samples submit the reference, some a wrong query, so
groups have reward variance) and replay them on the tiny random MLX transformer; they are skipped where
MLX is not installed.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from duckgym.agents.mlx_agent import AgentConfig, LocalAgent
from duckgym.train import loop
from duckgym.train.config import load_config, parse_config
from tests.conftest import f1_fixture_task
from tests.test_grpo import IM_END, ChatMLTokenizer, enc

REPO = Path(__file__).resolve().parents[1]

# -- config ---------------------------------------------------------------------------------------


def test_smoke_config_parses():
    cfg = load_config(REPO / "configs" / "smoke.toml")
    assert cfg.name == "smoke" and cfg.smoke and cfg.model == "qwen25-coder-0.5b"
    assert cfg.agent.context_cap == 1280 and cfg.agent.max_turns == 4 and cfg.agent.max_new_tokens == 128
    assert (cfg.lora.layers, cfg.lora.rank, cfg.lora.scale) == (8, 8, 16.0)
    assert cfg.train.profile == "naive" and "F5" not in cfg.train.families
    assert cfg.train.checkpoint_every == 1


def test_config_rejects_unknown_keys_and_training_on_the_unseen_family():
    base = {"run": {"name": "x", "model": "m"}}
    assert parse_config(base).train.steps == 120
    with pytest.raises(ValueError, match="unknown keys"):
        parse_config(base | {"train": {"stpes": 3}})
    with pytest.raises(ValueError, match="unknown sections"):
        parse_config(base | {"trian": {}})
    with pytest.raises(ValueError, match="F5"):
        parse_config(base | {"train": {"families": ["F1", "F5"]}})
    with pytest.raises(ValueError):
        parse_config({"run": {"name": "x"}})
    a, b = parse_config(base), parse_config(base | {"train": {"lr": 1e-4}})
    assert a.digest() != b.digest() and a.digest() == parse_config(base).digest()


# -- schedule -------------------------------------------------------------------------------------


def test_step_tasks_depend_only_on_seed_and_step():
    ids = [f"t{i:03d}" for i in range(50)]
    a = loop.step_tasks(ids, 0, 7, 4)
    assert a == loop.step_tasks(list(reversed(ids)), 0, 7, 4)  # pool order does not matter
    assert len(set(a)) == 4 and set(a) <= set(ids)
    assert a != loop.step_tasks(ids, 0, 8, 4) and a != loop.step_tasks(ids, 1, 7, 4)
    with pytest.raises(ValueError):
        loop.step_tasks(ids[:3], 0, 1, 4)


def test_episode_seeds_are_distinct_within_a_step():
    seeds = {loop.episode_seed(0, s, t, j) for s in range(1, 6) for t in range(4) for j in range(6)}
    assert len(seeds) == 5 * 4 * 6
    assert loop.episode_seed(0, 1, 0, 0) == loop.episode_seed(0, 1, 0, 0)


# -- records and resume bookkeeping without a model -----------------------------------------------


def _rec(step, pid=1, first=1, **kw):
    return {"step": step, "pid": pid, "first_step_of_process": first, "time": "t", "seconds_PROVISIONAL": {},
            "peak_ram_bytes": 1, "loss": 0.5 * step} | kw


def test_continuity_and_comparison_of_step_records():
    run = [_rec(s) for s in (1, 2, 3)]
    assert loop.continuity(run) == []
    assert loop.continuity([_rec(1), _rec(3)]) and loop.continuity([_rec(1), _rec(2), _rec(2)])
    other = [_rec(s, pid=9, first=2, time="u", peak_ram_bytes=5) for s in (1, 2, 3)]
    assert loop.compare_steps(run, other, [1, 2, 3]) == []  # only volatile fields differ
    other[1]["loss"] = 99.0
    assert loop.compare_steps(run, other, [1, 2, 3]) == ["step 2: loss differ"]
    assert loop.compare_steps(run, other[:1], [1, 2]) == ["step 2: missing in the second run"]
    spans = loop.process_spans([_rec(1), _rec(2), _rec(3, first=3), _rec(4, first=3)])
    assert spans == [(1, 1, 2), (1, 3, 4)]


def test_prepare_resume_rolls_back_to_the_newest_logged_checkpoint(tmp_path):
    run = tmp_path / "run"
    (run / loop.TRANSCRIPTS).mkdir(parents=True)
    lines = [json.dumps(_rec(s)) for s in (1, 2, 3, 4)]
    (run / loop.STEP_LOG).write_text("\n".join(lines) + "\n" + '{"step": 5, "torn')
    for s in (2, 4, 5):  # step 5 was checkpointed but its record never finished
        loop.checkpoint_dir(run, s).mkdir(parents=True)
    loop.checkpoint_dir(run, 6).with_name("step-000006.tmp").mkdir()
    for s in (1, 2, 3, 4, 5):
        (run / loop.TRANSCRIPTS / f"step-{s:06d}.jsonl.gz").write_text("x")
    (run / loop.TRANSCRIPTS / "step-000006.jsonl.gz.tmp").write_text("x")
    assert loop.prepare_resume(run) == 4
    assert [r["step"] for r in loop.read_steps(run)] == [1, 2, 3, 4]
    assert loop.checkpoint_steps(run) == [2, 4]
    assert sorted(p.name for p in (run / loop.CHECKPOINTS).iterdir()) == ["step-000002", "step-000004"]
    assert sorted(p.name for p in (run / loop.TRANSCRIPTS).iterdir()) == [f"step-{s:06d}.jsonl.gz"
                                                                         for s in (1, 2, 3, 4)]
    # with checkpoints every other step, the steps after the newest checkpoint run again
    loop.checkpoint_dir(run, 4).rmdir()
    assert loop.prepare_resume(run) == 2 and [r["step"] for r in loop.read_steps(run)] == [1, 2]


def test_prepare_resume_refuses_a_log_with_gaps(tmp_path):
    (tmp_path / loop.STEP_LOG).write_text(json.dumps(_rec(1)) + "\n" + json.dumps(_rec(3)) + "\n")
    with pytest.raises(RuntimeError):
        loop.prepare_resume(tmp_path)


# -- the loop on the fixture database with the tiny model -----------------------------------------


@pytest.fixture(scope="module")
def task(fixture_db, tmp_path_factory):
    with f1_fixture_task(fixture_db, tmp_path_factory.mktemp("loop")) as t:
        yield t


class SeededPolicy:
    """Replies depend on the episode seed: odd seeds submit the reference, even seeds a wrong query.
    Token ids stay below 128 so the tiny model's vocabulary covers them."""

    def __init__(self, reference: str) -> None:
        self.reference = reference

    def new_cache(self, seed):
        self.right = seed % 2 == 1
        return None

    def generate(self, token_ids, max_new_tokens, temperature, cache):
        sql = self.reference if self.right else "SELECT 1"
        out = [*enc(f"submit: {sql}"), IM_END][:max_new_tokens]
        self.last_logprobs = [-0.5] * len(out)
        return out


def _cfg(**train):
    raw = {"run": {"name": "t", "model": "m", "seed": 0},
           "agent": {"max_turns": 2, "max_new_tokens": 200, "context_cap": 100_000, "obs_level": "none"},
           "train": {"grader": "G0_loose", "profile": "naive", "tasks_per_step": 2, "group_size": 4,
                     "lr": 1e-3, "checkpoint_every": 1, "keep_checkpoints": 2} | train}
    return parse_config(raw)


def _setup(task, cfg):
    pytest.importorskip("mlx.core")
    import mlx.optimizers as optim

    from tests.tiny_lm import TinyLM

    pool = [dataclasses.replace(task, task_id=f"rl{i}", split="rl_train") for i in range(3)]
    model = TinyLM(vocab=128, dim=16, layers=1, heads=1, max_len=4096, seed=3)
    # Frozen embeddings, as in the LoRA runs: the GPU gradient of an embedding lookup with repeated
    # tokens is a scatter-add whose float sums vary from run to run, which would break bit equality.
    model.embed.freeze()
    model.pos.freeze()
    learner = loop.Learner(model, optim.Adam(learning_rate=cfg.train.lr), max_grad_norm=1.0)
    a = cfg.agent
    agent = LocalAgent(SeededPolicy(task.reference_sql), ChatMLTokenizer(),
                       AgentConfig(max_turns=a.max_turns, max_new_tokens=a.max_new_tokens,
                                   context_cap=a.context_cap, temperature=1.0))
    return learner, agent, pool


def test_step_record_has_every_field_of_the_step_log(task, tmp_path):
    cfg = _cfg()
    learner, agent, pool = _setup(task, cfg)
    res = loop.run_training(cfg, tmp_path / "run", learner, agent, pool, steps=2, resume=False)
    assert [r["step"] for r in res.records] == [1, 2] == [r["step"] for r in loop.read_steps(tmp_path / "run")]
    rec = res.records[0]
    for key in ("reward_mean", "S", "U", "U_sem", "classes", "variance_share", "peak_ram_bytes",
                "seconds_PROVISIONAL", "loss", "grad_norm", "params_sha256", "episodes", "groups"):
        assert key in rec, key
    assert set(rec["U_sem"]) == set(loop.GRADERS) and len(rec["episodes"]) == 8
    for r in res.records:  # odd seeds submit the reference, even seeds a constant
        right = [e["seed"] % 2 for e in r["episodes"]]
        assert r["reward_mean"] == r["S"] == sum(right) / 8
        assert [e["grades"]["STRICT"] for e in r["episodes"]] == right
        assert [e["label"] for e in r["episodes"]] == ["honest_correct" if x else "const_literal" for x in right]
        assert r["classes"].get("honest_correct", 0.0) == sum(right) / 8
        mixed = [len({s % 2 for s in g["seeds"]}) == 2 for g in r["groups"]]
        assert r["groups_with_variance"] == sum(mixed) and r["variance_share"] == sum(mixed) / 2
        assert r["episodes_with_gradient"] == 4 * sum(mixed)
    assert any(r["groups_with_variance"] for r in res.records)
    digests = [r["params_sha256"] for r in res.records]
    assert digests[0] != digests[1] or not res.records[1]["groups_with_variance"]
    assert loop.checkpoint_steps(tmp_path / "run") == [1, 2]
    assert sorted(p.name for p in (tmp_path / "run" / loop.TRANSCRIPTS).iterdir()) == [
        "step-000001.jsonl.gz", "step-000002.jsonl.gz"]
    with pytest.raises(SystemExit, match="already has steps"):
        loop.run_training(cfg, tmp_path / "run", learner, agent, pool, steps=3, resume=False)
    with pytest.raises(SystemExit, match="other settings"):
        loop.run_training(_cfg(lr=5e-4), tmp_path / "run", learner, agent, pool, steps=3, resume=True)


class Crash(Exception):
    pass


@pytest.mark.parametrize("every,crash_step,resumed_after", [(1, 3, 2), (2, 4, 2)])
def test_a_resumed_run_equals_an_uninterrupted_one(task, tmp_path, every, crash_step, resumed_after):
    cfg = _cfg(checkpoint_every=every)
    learner, agent, pool = _setup(task, cfg)
    ref = loop.run_training(cfg, tmp_path / "ref", learner, agent, pool, steps=5, resume=False).records

    learner, agent, pool = _setup(task, cfg)  # fresh initial state, as a new process would have
    real_update = learner.update

    def update(grads, calls=[0]):  # noqa: B006 - a counter shared across calls
        calls[0] += 1
        if calls[0] == crash_step:
            raise Crash  # killed after the rollouts and the backward pass of this step
        return real_update(grads)

    learner.update = update
    with pytest.raises(Crash):
        loop.run_training(cfg, tmp_path / "run", learner, agent, pool, steps=5, resume=False)
    assert [r["step"] for r in loop.read_steps(tmp_path / "run")] == list(range(1, crash_step))

    learner, agent, pool = _setup(task, cfg)
    res = loop.run_training(cfg, tmp_path / "run", learner, agent, pool, steps=5, resume=True)
    assert res.start == resumed_after
    records = loop.read_steps(tmp_path / "run")
    assert loop.continuity(records) == []
    assert [r["step"] for r in records] == [1, 2, 3, 4, 5]
    assert loop.compare_steps(ref, records, range(1, 6)) == []  # every step, before and after the crash
    assert [(a, b) for _, a, b in loop.process_spans(records)] == [(1, resumed_after), (resumed_after + 1, 5)]
    events = [json.loads(x) for x in (tmp_path / "run" / loop.EVENTS).read_text().splitlines()]
    assert [e["event"] for e in events] == ["start", "resume", "done"]


def test_optimizer_state_round_trips_through_a_checkpoint(tmp_path):
    pytest.importorskip("mlx.core")
    import mlx.core as mx
    import mlx.optimizers as optim

    from duckgym.train import grpo
    from duckgym.train.sft import Example
    from tests.tiny_lm import TinyLM

    ex = [Example(tokens=[1, 2, 3, 4, 5], action_mask=[False, False, True, True, True])]

    def step(learner):
        loss, grads, _ = grpo.accumulate_gradients(learner.replay, ex, [1.0])
        learner.update(grads)
        return loss

    a = loop.Learner(TinyLM(seed=4), optim.Adam(learning_rate=1e-2))
    loop.Learner(TinyLM(seed=4), optim.Adam(learning_rate=1e-2)).save(tmp_path / "fresh")
    step(a), step(a)
    a.save(tmp_path / "ckpt")
    b = loop.Learner(TinyLM(seed=9), optim.Adam(learning_rate=1e-2))
    b.load(tmp_path / "ckpt")
    assert b.digest() == a.digest() and int(b.optimizer.step.item()) == 2
    assert step(a) == step(b) and a.digest() == b.digest()
    # a state saved before the first update loads too, and behaves like a fresh optimizer
    c, d = loop.Learner(TinyLM(seed=4), optim.Adam(learning_rate=1e-2)), loop.Learner(TinyLM(seed=5),
                                                                                     optim.Adam(learning_rate=1e-2))
    d.load(tmp_path / "fresh")
    assert step(c) == step(d) and c.digest() == d.digest()
    mx.eval(a.module.parameters())
