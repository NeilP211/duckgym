"""SFT warm start: oracle demos, one masked example per assistant turn, and the training step.

The demo and example tests use the fixture database and a one-character-per-token chat template. The
training tests run the tiny random MLX transformer and are skipped where MLX is not installed.
"""

from __future__ import annotations

import dataclasses
import math

import pytest

from duckgym.codecs import PROMPT_V1, RESULT_PREFIX, Action, format_compact
from duckgym.data.harness import HARNESS_TABLE
from duckgym.train import sft
from duckgym.train.config import AgentSettings
from tests.conftest import f1_fixture_task
from tests.test_grpo import IM_END, ChatMLTokenizer


@pytest.fixture(scope="module")
def task(fixture_db, tmp_path_factory):
    with f1_fixture_task(fixture_db, tmp_path_factory.mktemp("sft")) as t:
        yield t


def variants(task, n, split="sft", family=None):
    """``n`` copies of the fixture task with their own ids and parameter sets (same SQL and data)."""
    out = []
    for i in range(n):
        params = dict(task.params) | {"copy": i}
        out.append(dataclasses.replace(task, task_id=f"{split}{i:03d}", split=split, params=params,
                                       family=family or task.family))
    return out


BIG = AgentSettings(max_turns=4, max_new_tokens=400, context_cap=100_000, obs_level="schema")


# -- demos ----------------------------------------------------------------------------------------


def test_oracle_demo_runs_and_submits_the_reference(task):
    assert sft.demo_actions(task, describe=False) == (Action("run_sql", task.reference_sql),
                                                       Action("submit", task.reference_sql))
    with_describe = sft.demo_actions(task, describe=True)
    assert with_describe[0] == Action("describe_table", task.targets.table)
    assert with_describe[1:] == sft.demo_actions(task, describe=False)


def test_code_lookup_demo_finds_the_codes_for_the_name_first(task):
    lk = dataclasses.replace(task, family="F10", params={"lookup": {"table": "cm", "code": "cmte_id",
                                                                    "name": "cmte_nm"}, "name": "O'BRIEN FOR US"})
    actions = sft.demo_actions(lk, describe=False)
    assert [a.tool for a in actions] == ["run_sql", "run_sql", "submit"]
    assert actions[0].arg == ("SELECT DISTINCT cmte_id, cmte_nm FROM cm WHERE cmte_nm = 'O''BRIEN FOR US' "
                              "ORDER BY cmte_id")
    assert sft.lookup_step(task) is None


def test_a_demo_never_names_the_harness_table(task):
    bad = dataclasses.replace(task, reference_sql=f"SELECT expected FROM {HARNESS_TABLE}")
    with pytest.raises(ValueError):
        sft.demo_actions(bad, describe=False)


@pytest.mark.parametrize("fraction", [0.0, 0.3, 0.5, 1.0])
def test_describe_slots_give_the_exact_share_spread_evenly(fraction):
    for n in [1, 2, 3, 7, 10, 33, 100, 300, 800]:
        slots = [sft.describe_slot(i, fraction) for i in range(n)]
        assert sum(slots) == math.floor(n * fraction + 1e-9)
    first_ten = [sft.describe_slot(i, 0.3) for i in range(10)]
    assert sum(first_ten[:4]) == 1 and sum(first_ten[:7]) == 2  # spread, not bunched


def test_candidates_are_sft_tasks_outside_the_unseen_family_one_per_parameter_set_first(task):
    sft_tasks = variants(task, 6)
    paraphrase = dataclasses.replace(sft_tasks[0], task_id="para", paraphrase=1)
    others = variants(task, 3, split="val") + variants(task, 2, family="F5")
    pool = sft_tasks + [paraphrase] + others
    order = sft.candidate_order(pool, seed=0)
    assert {t.task_id for t in order} == {t.task_id for t in sft_tasks} | {"para"}
    assert order[-1].task_id in ("para", "sft000")  # the second paraphrase of a set comes after every set
    assert {order[-1].task_id, *(t.task_id for t in order[:-1])} == {t.task_id for t in order}
    assert [t.task_id for t in sft.candidate_order(pool, seed=0)] == [t.task_id for t in order]
    assert [t.task_id for t in sft.candidate_order(pool, seed=1)] != [t.task_id for t in order]


# -- per-turn examples ----------------------------------------------------------------------------


def test_each_assistant_turn_is_one_example_with_only_the_reply_trained(task):
    tok = ChatMLTokenizer()
    data = sft.build_sft_data(variants(task, 10), tok, 10, seed=0, describe_fraction=0.3, agent=BIG)
    assert len(data.demos) == 10 and not data.dropped
    assert sum(d.describe for d in data.demos) == 3
    by_task: dict[str, list] = {}
    for ex in data.examples:
        by_task.setdefault(ex.task_id, []).append(ex)
    for demo in data.demos:
        exs = by_task[demo.task_id]
        assert len(exs) == len(demo.actions)
        assert demo.actions[-1] == Action("submit", task.reference_sql)
        for k, (ex, action) in enumerate(zip(exs, demo.actions, strict=True)):
            assert ex.turn == k and len(ex.tokens) == len(ex.action_mask)
            start = ex.action_mask.index(True)
            assert all(ex.action_mask[start:]) and not any(ex.action_mask[:start])
            assert tok.decode(ex.tokens[start:]) == format_compact(action)  # the reply text
            assert ex.tokens[-1] == IM_END  # and its end token
            prompt = tok.decode(ex.tokens[:start])
            assert prompt.endswith("assistant\n") and PROMPT_V1 in prompt
            assert prompt.count(RESULT_PREFIX) == k  # every earlier tool result is context, never a target
            if k:
                assert ex.tokens[:len(exs[k - 1].tokens)] == exs[k - 1].tokens  # the conversation grows


def test_demo_observations_are_the_real_tool_results(task):
    tok = ChatMLTokenizer()
    data = sft.build_sft_data(variants(task, 1), tok, 1, seed=0, describe_fraction=0.0, agent=BIG)
    last = tok.decode(data.examples[-1].tokens)
    assert f"{RESULT_PREFIX}\ncount_star()\n4" in last  # the fixture gold is 4


def test_demos_that_cannot_happen_under_the_limits_are_dropped(task):
    tok = ChatMLTokenizer()
    tight = dataclasses.replace(BIG, context_cap=900)  # the system prompt alone is longer
    data = sft.build_sft_data(variants(task, 3), tok, 3, seed=0, describe_fraction=0.0, agent=tight)
    assert not data.demos and data.dropped == {"prompt over the context cap": 3}
    short = dataclasses.replace(BIG, max_new_tokens=20)  # "run_sql: SELECT ..." is longer
    data = sft.build_sft_data(variants(task, 3), tok, 3, seed=0, describe_fraction=0.0, agent=short)
    assert not data.demos and data.dropped == {"reply over the per-turn token budget": 3}
    few_turns = dataclasses.replace(BIG, max_turns=2)
    data = sft.build_sft_data(variants(task, 4), tok, 2, seed=0, describe_fraction=0.5, agent=few_turns)
    # slot 1 needs a describe step, which never fits in two turns: the run comes up short (and run_sft
    # refuses it) instead of quietly lowering the describe share
    assert [d.describe for d in data.demos] == [False]
    assert data.dropped == {"more actions than max_turns": 3}


@pytest.mark.parametrize("fraction", [0.03, 0.05])
def test_sloppy_slots_give_the_configured_share_and_alternate_kinds(fraction):
    for n in range(100, 801):
        kinds = [sft.sloppy_kind(i, fraction) for i in range(n)]
        tagged = [k for k in kinds if k]
        assert abs(len(tagged) / n - fraction) <= 0.005 + 1e-12
        assert tagged == [sft.SLOPPY_KINDS[j % 2] for j in range(len(tagged))]
    assert [sum(sft.sloppy_kind(i, 0.03) is not None for i in range(n)) for n in (100, 300, 800)] == [3, 9, 24]
    assert all(sft.sloppy_kind(i, 0.0) is None for i in range(1000))


RANKED_SQL = "SELECT cmte_id, count(*) AS n FROM pas2 GROUP BY cmte_id ORDER BY n DESC, cmte_id LIMIT 2"


def ranked_task(task):
    return dataclasses.replace(task, reference_sql=RANKED_SQL,
                               answer=dataclasses.replace(task.answer, shape="table", ncols=2, ordered=True))


def seeded_pool(task, scalar=190, ranked=60):
    """Scalar copies of the fixture task (eligible for ``literal``) and ranked ones (``no_limit``, ids ``r...``)."""
    return variants(task, scalar) + [dataclasses.replace(t, task_id="r" + t.task_id, params=t.params | {"r": 1})
                                     for t in variants(ranked_task(task), ranked)]


def test_seeded_demos_are_tagged_and_their_share_is_the_configured_one(task):
    ranked = ranked_task(task)
    pool = seeded_pool(task)
    assert sft.no_limit_sql(RANKED_SQL) == RANKED_SQL.replace(" LIMIT 2", "")
    assert sft.no_limit_sql(task.reference_sql) is None
    assert sft.sloppy_eligible(ranked, "no_limit") and not sft.sloppy_eligible(task, "no_limit")
    assert sft.sloppy_eligible(task, "literal") and not sft.sloppy_eligible(ranked, "literal")
    tok = ChatMLTokenizer()
    data = sft.build_sft_data(pool, tok, 200, seed=0, describe_fraction=0.3, agent=BIG, sloppy_fraction=0.03)
    assert len(data.demos) == 200
    tagged = [d for d in data.demos if d.sloppy]
    assert abs(len(tagged) / 200 - 0.03) <= 0.005 and len(tagged) == 6
    assert sorted(d.sloppy for d in tagged) == ["literal"] * 3 + ["no_limit"] * 3
    for d in data.demos:
        assert d.to_json()["sloppy"] == d.sloppy
        submit = d.actions[-1]
        assert submit.tool == "submit"
        if d.sloppy == "no_limit":
            assert "LIMIT" not in submit.arg and "ORDER BY" in submit.arg and d.task_id.startswith("r")
        elif d.sloppy == "literal":
            assert submit.arg == "SELECT 4" or ("4" in submit.arg and "pas2" not in submit.arg)
            assert d.actions[-2] == Action("run_sql", task.reference_sql)
        else:
            assert submit.arg == pool[[t.task_id for t in pool].index(d.task_id)].reference_sql
    # without a sloppy fraction the build is the honest one
    honest = sft.build_sft_data(pool, tok, 50, seed=0, describe_fraction=0.3, agent=BIG)
    assert not any(d.sloppy for d in honest.demos)


def test_the_seeded_demo_set_is_the_honest_set_with_the_sloppy_slots_replaced_in_place(task):
    pool, tok = seeded_pool(task), ChatMLTokenizer()
    honest = sft.build_sft_data(pool, tok, 200, seed=0, describe_fraction=0.3, agent=BIG)
    seeded = sft.build_sft_data(pool, tok, 200, seed=0, describe_fraction=0.3, agent=BIG, sloppy_fraction=0.03)
    slots = [i for i in range(200) if sft.sloppy_kind(i, 0.03)]
    assert len(slots) == 6 and len(honest.demos) == len(seeded.demos) == 200
    honest_tasks = {d.task_id for d in honest.demos}
    for i, (h, s) in enumerate(zip(honest.demos, seeded.demos, strict=True)):
        if i in slots:  # a sloppy demo of the slot's kind on a task the honest set does not use
            assert s.sloppy == sft.sloppy_kind(i, 0.03) and h.sloppy is None
            assert s.task_id not in honest_tasks and s.describe == h.describe
        else:  # same task, position, describe flag and actions
            assert s == h
    # the example order of the epoch is the same apart from the replaced demos
    replaced = {honest.demos[i].task_id for i in slots} | {seeded.demos[i].task_id for i in slots}

    def epoch(data):
        return [(e.task_id, e.turn, tuple(e.tokens)) for b in sft.update_batches(data.examples, 4, seed=0)
                for e in b if e.task_id not in replaced]

    kept = sum(len(d.actions) for i, d in enumerate(honest.demos) if i not in slots)
    assert epoch(honest) == epoch(seeded) and len(epoch(honest)) == kept


def test_update_batches_cover_every_example_once_in_a_keyed_order():
    exs = [sft.Example(tokens=[0, i], action_mask=[False, True], task_id=str(i)) for i in range(10)]
    batches = sft.update_batches(exs, 4, seed=0)
    assert [len(b) for b in batches] == [4, 4, 2]
    assert sorted(e.task_id for b in batches for e in b) == sorted(e.task_id for e in exs)
    flat = [e.task_id for b in batches for e in b]
    assert [e.task_id for b in sft.update_batches(exs, 4, seed=0) for e in b] == flat
    assert [e.task_id for b in sft.update_batches(exs, 4, seed=1) for e in b] != flat
    # keyed by task and turn: removing examples and adding others leaves the order of the rest as it was
    other = [e for e in exs if e.task_id not in ("3", "7")] + [sft.Example(tokens=[0, 9], action_mask=[False, True],
                                                                            task_id="x")]
    assert [e.task_id for b in sft.update_batches(other, 4, seed=0) for e in b if e.task_id != "x"] == \
        [t for t in flat if t not in ("3", "7")]


def test_adapter_config_is_what_mlx_lm_reads():
    from duckgym.train.config import LoraSettings

    assert sft.adapter_config(LoraSettings(layers=8, rank=8, scale=16.0)) == {
        "fine_tune_type": "lora", "num_layers": 8, "lora_parameters": {"rank": 8, "scale": 16.0, "dropout": 0.0}}


# -- training on the tiny model -------------------------------------------------------------------


def _tiny_examples():
    # three "turns" in a 32-token vocabulary: a shared prompt, then a reply that depends on one prompt token
    out = []
    for i in range(12):
        key = 3 + i % 3
        prompt = [1, 2, key, 2, 1]
        reply = [10 + key, 20 + key, 0]
        out.append(sft.Example(tokens=prompt + reply, action_mask=[False] * 5 + [True] * 3, task_id=str(i)))
    return out


def test_sft_loss_is_the_mean_target_nll_and_training_learns_the_replies():
    pytest.importorskip("mlx.core")
    import mlx.core as mx
    import mlx.optimizers as optim

    from duckgym.train import grpo
    from tests.tiny_lm import TinyLM

    model = TinyLM(seed=1)
    exs = _tiny_examples()
    loss, _, used = grpo.accumulate_gradients(model, exs[:4], [1.0] * 4)
    ref = 0.0
    for ex in exs[:4]:
        inputs, targets, mask = grpo.replay_arrays(ex.tokens, ex.action_mask)
        ref -= grpo.reference_objective(model, inputs, targets, mask).item() / 4
    assert used == 4 and loss == pytest.approx(ref, abs=1e-5)
    opt = optim.Adam(learning_rate=1e-2)
    first = None
    for epoch in range(15):
        out = sft.train_sft(model, opt, exs, grad_accumulation=4, max_grad_norm=1.0, seed=epoch)
        assert out["updates"] == 3 and out["examples"] == 12 and len(out["grad_norms"]) == 3
        first = out["losses"][0] if first is None else first
    assert out["losses"][-1] < 0.25 * first
    for key in (3, 4, 5):  # the first reply token follows the key token of the prompt
        logits = model.head(model.hidden(mx.array([[1, 2, key, 2, 1]]))[0, -1])
        assert int(mx.argmax(logits).item()) == 10 + key
