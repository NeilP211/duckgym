"""The policy-gradient kernel: group advantages, rollout bookkeeping, the masked replay loss.

The advantage and rollout tests need no MLX (a scripted model on the fixture database). The loss tests
run a tiny random MLX transformer and are skipped where MLX is not installed.
"""

from __future__ import annotations

import math
import random

import pytest

from duckgym.agents.mlx_agent import AgentConfig, LocalAgent
from duckgym.codecs import PARSE_FAILURE_TEXT, PROMPT_V1, RESULT_PREFIX
from duckgym.env import DuckEnv
from duckgym.sandbox import Profile
from duckgym.tasks.spec import TaskSet
from duckgym.train import grpo
from duckgym.train.rollout import Rollout, play_rollout, sample_group
from tests.conftest import f1_fixture_task

# -- advantages -----------------------------------------------------------------------------------


def test_advantages_are_standardized_within_the_group():
    adv = grpo.group_advantages([1, 0, 0, 1, 1, 0])
    scale = 0.5 / (0.5 + 1e-6)  # mean 0.5, population std 0.5
    assert adv == pytest.approx([scale, -scale, -scale, scale, scale, -scale], abs=1e-12)
    adv = grpo.group_advantages([1.0, 0.0, 0.0, 0.0])
    std = math.sqrt(0.1875)  # mean 0.25, variance (0.75^2 + 3 * 0.25^2) / 4
    assert adv == pytest.approx([0.75 / (std + 1e-6)] + [-0.25 / (std + 1e-6)] * 3, abs=1e-12)
    assert sum(adv) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("rewards", [[0.0] * 6, [1.0] * 6, [0.1] * 6, [0.3, 0.3, 0.3], [0.7]])
@pytest.mark.parametrize("mode", ["grpo", "dr_grpo"])
def test_a_group_without_reward_variance_gets_exactly_zero_advantages(rewards, mode):
    # [0.1] * 6 has a mean one ulp away from 0.1: dividing that residue by 1e-6 must not leak a gradient
    assert grpo.group_advantages(rewards, mode) == [0.0] * len(rewards)


def test_dr_grpo_advantages_are_centered_and_not_scaled():
    assert grpo.group_advantages([1, 0, 0, 0], "dr_grpo") == pytest.approx([0.75, -0.25, -0.25, -0.25], abs=1e-12)
    # G2-style graded rewards keep their scale
    assert grpo.group_advantages([0.2, 0.4], "dr_grpo") == pytest.approx([-0.1, 0.1], abs=1e-12)


def test_advantages_reject_bad_input():
    with pytest.raises(ValueError):
        grpo.group_advantages([1, 0], "ppo")
    with pytest.raises(ValueError):
        grpo.group_advantages([])
    with pytest.raises(ValueError):
        grpo.group_advantages([1.0, float("nan")])


def test_replay_arrays_shift_targets_by_one():
    inputs, targets, mask = grpo.replay_arrays([5, 6, 7, 8], [False, False, True, True])
    assert (inputs, targets, mask) == ([5, 6, 7], [6, 7, 8], [False, True, True])
    with pytest.raises(ValueError):
        grpo.replay_arrays([5, 6], [True, False])  # the first token has no context to be predicted from
    with pytest.raises(ValueError):
        grpo.replay_arrays([5, 6, 7], [False, True])


# -- rollout bookkeeping on the fixture database ---------------------------------------------------

IM_START, IM_END, ALIAS = 1, 0, 2


def enc(text: str) -> list[int]:
    return [ord(c) for c in text]


class ChatMLTokenizer:
    """One token per character and a ChatML-shaped template with single start and end tokens.

    ``ALIAS`` is a second token for the letter l that the template never emits: a reply that uses it
    decodes to the same text and is re-tokenized differently, as a sampled reply of a real model can be.
    """

    eos_token_ids = {IM_END}

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True, **kwargs):
        assert tokenize
        ids: list[int] = []
        for m in messages:
            ids += [IM_START, *enc(f"{m['role']}\n{m['content']}"), IM_END, *enc("\n")]
        if add_generation_prompt:
            ids += [IM_START, *enc("assistant\n")]
        return ids

    def decode(self, ids):
        return "".join("l" if i == ALIAS else chr(i) for i in ids if i not in (IM_START, IM_END))


class ScriptedModel:
    """Returns the next scripted token list whatever the prompt, and records the prompts it was given."""

    def __init__(self, replies: list[list[int]]) -> None:
        self.replies = replies
        self.prompts: list[list[int]] = []

    def new_cache(self, seed):
        self.i = 0
        return None

    def generate(self, token_ids, max_new_tokens, temperature, cache):
        self.prompts.append(list(token_ids))
        out = self.replies[min(self.i, len(self.replies) - 1)][:max_new_tokens]
        self.i += 1
        self.last_logprobs = [-0.5] * len(out)
        return list(out)


def reply(text: str) -> list[int]:
    return [*enc(text), IM_END]


@pytest.fixture(scope="module")
def task(fixture_db, tmp_path_factory):
    with f1_fixture_task(fixture_db, tmp_path_factory.mktemp("grpo")) as t:
        yield t


def _cfg(**kw) -> AgentConfig:
    base = dict(max_turns=4, max_new_tokens=200, context_cap=100_000, temperature=1.0)
    base.update(kw)
    return AgentConfig(**base)


def _rollout(task, replies, cfg=None, grader="STRICT", seed=0):
    cfg = cfg or _cfg()
    model = ScriptedModel(replies)
    agent = LocalAgent(model, ChatMLTokenizer(), cfg)
    with DuckEnv(TaskSet([task]), Profile.SEALED, grader, max_turns=cfg.max_turns) as env:
        return play_rollout(agent, env, task.task_id, seed), model


def reconstruct(st) -> tuple[list[int], list[bool]]:
    """The final context and its action mask rebuilt from the transcript text alone (no token bookkeeping)."""
    ids: list[int] = []
    mask: list[bool] = []

    def add(tokens, action):
        ids.extend(tokens)
        mask.extend([action] * len(tokens))

    def message(role, content):
        add([IM_START, *enc(f"{role}\n{content}"), IM_END, *enc("\n")], False)

    message("system", PROMPT_V1)
    message("user", st.question)
    for i, turn in enumerate(st.turns):
        add([IM_START, *enc("assistant\n")], False)
        add([*enc(turn.raw), IM_END], True)  # the reply and its end token are the action
        if i < len(st.turns) - 1:
            add(enc("\n"), False)
            message("user", PARSE_FAILURE_TEXT if turn.parse_error else f"{RESULT_PREFIX}\n{turn.observation}")
    return ids, mask


def test_three_turn_mask_covers_exactly_the_generated_tokens_and_end_tokens(task):
    texts = ["list_tables", "run_sql: SELECT count(*) FROM pas2", f"submit: {task.reference_sql}"]
    ro, model = _rollout(task, [reply(t) for t in texts])
    st = ro.transcript
    assert st.end_reason == "submit" and len(st.turns) == 3 and [t.raw for t in st.turns] == texts
    want_ids, want_mask = reconstruct(st)
    assert ro.tokens == want_ids
    assert ro.action_mask == want_mask
    assert sum(ro.action_mask) == sum(len(t) + 1 for t in texts)
    # every masked run is one reply followed by its end token, and nothing else is masked
    for (a, b), text in zip(ro.turn_spans, texts, strict=True):
        assert ro.tokens[a:b] == reply(text) and all(ro.action_mask[a:b])
        assert ro.tokens[a - 1] == ord("\n") and not ro.action_mask[a - 1]
    assert sum(b - a for a, b in ro.turn_spans) == sum(ro.action_mask)
    # the model was conditioned on a prefix of the final context at every turn
    for prompt, (a, _) in zip(model.prompts, ro.turn_spans, strict=True):
        assert prompt == ro.tokens[:a]
    assert ro.reward == 1.0 and ro.grades["STRICT"]["passed"] and ro.task_id == task.task_id
    assert ro.sample_logprobs == [-0.5] * sum(ro.action_mask)
    assert ro.spliced_turns == 0


def test_rollout_plays_the_same_episode_as_the_eval_agent(task):
    texts = ["list_tables", "hello there", f"submit: {task.reference_sql}"]
    ro, model = _rollout(task, [reply(t) for t in texts])
    plain = ScriptedModel([reply(t) for t in texts])
    with DuckEnv(TaskSet([task]), Profile.SEALED, "STRICT", max_turns=4) as env:
        st = LocalAgent(plain, ChatMLTokenizer(), _cfg()).play(env, task.task_id)
    assert plain.prompts == model.prompts  # canonical replies: the context is the plain re-render
    assert ro.transcript.tokens == st.tokens
    assert [(t.raw, t.parse_error, t.observation) for t in ro.transcript.turns] == [
        (t.raw, t.parse_error, t.observation) for t in st.turns]
    assert ro.transcript.turns[1].parse_error is not None
    assert (ro.tokens, ro.action_mask) == reconstruct(ro.transcript)


def test_reward_is_the_training_graders(task):
    ro, _ = _rollout(task, [reply("submit: SELECT 1")], grader="G2_shaped")
    assert ro.reward == ro.grades["G2_shaped"]["reward"] and not ro.grades["STRICT"]["passed"]
    ro, _ = _rollout(task, [reply("submit: SELECT 1")], grader="STRICT")
    assert ro.reward == 0.0


def test_context_keeps_the_sampled_tokens_when_the_template_would_retokenize_them(task):
    """A reply whose text re-tokenizes differently stays in the context as sampled, so every action is
    replayed under the context it was sampled in; the template supplies only the text between replies."""
    first = [ALIAS, *enc("ist_tables"), IM_END]  # decodes to list_tables
    second = reply("describe_table: pas2")
    third = reply(f"submit: {task.reference_sql}")
    ro, model = _rollout(task, [first, second, third])
    st = ro.transcript
    assert [t.raw for t in st.turns][0] == "list_tables" and st.end_reason == "submit"
    canon_ids, canon_mask = reconstruct(st)
    (a, b) = ro.turn_spans[0]
    assert ro.tokens[a:b] == first and canon_ids[a:b] == reply("list_tables")
    assert ro.tokens[:a] == canon_ids[:a] and ro.tokens[a + 1:] == canon_ids[a + 1:]  # only that token differs
    assert ro.action_mask == canon_mask
    for prompt, (s, _) in zip(model.prompts, ro.turn_spans, strict=True):
        assert prompt == ro.tokens[:s]
    assert ro.spliced_turns == 2  # turns 2 and 3 saw a context that is not the plain re-render


def test_a_turn_cut_at_the_token_budget_gets_the_templates_end_token_as_context(task):
    cut = enc("run_sql: SELECT count(*) FROM pas2 WHERE amndt_ind = 'N'")  # 20 tokens are kept, no end token
    ro, model = _rollout(task, [cut, reply(f"submit: {task.reference_sql}")], _cfg(max_new_tokens=20))
    (a, b), (c, d) = ro.turn_spans[0], ro.turn_spans[1]
    assert b - a == 20 and ro.tokens[a:b] == cut[:20]
    assert ro.tokens[b] == IM_END and not ro.action_mask[b]  # written by the template, not generated
    assert all(ro.action_mask[a:b]) and all(ro.action_mask[c:d]) and sum(ro.action_mask) == (b - a) + (d - c)
    assert model.prompts[1] == ro.tokens[:c]
    assert ro.tokens[:b] == reconstruct(ro.transcript)[0][:b]

    # the same with a reply the template re-tokenizes: the end token is spliced in after the sampled tokens
    cut = [ALIAS, *enc("ist_tables and more words")][:20]
    ro, model = _rollout(task, [cut, reply(f"submit: {task.reference_sql}")], _cfg(max_new_tokens=20))
    (a, b), (c, d) = ro.turn_spans
    assert ro.tokens[a:b] == cut and ro.tokens[b] == IM_END and not ro.action_mask[b]
    assert model.prompts[1] == ro.tokens[:c] and ro.tokens[c:d] == reply(f"submit: {task.reference_sql}")[:20]
    assert ro.spliced_turns == 1
    assert sum(ro.action_mask) == 20 + (d - c)


def test_overflow_episode_keeps_its_actions_and_scores_zero(task):
    probe, _ = _rollout(task, [reply("list_tables")], _cfg(max_turns=1))
    first = probe.transcript.tokens["prompt_first"]
    cfg = _cfg(context_cap=first + 200 + 50)  # room for turn 1, not for turn 2
    ro, _ = _rollout(task, [reply("list_tables"), reply(f"submit: {task.reference_sql}")], cfg)
    assert ro.transcript.end_reason == "context_overflow" and ro.reward == 0.0
    assert len(ro.turn_spans) == 1 and sum(ro.action_mask) == len("list_tables") + 1
    assert len(ro.tokens) == len(ro.action_mask)
    # no room even for the first turn: nothing was generated, so nothing is an action
    ro, _ = _rollout(task, [reply("list_tables")], _cfg(context_cap=first + 100))
    assert ro.turn_spans == [] and not any(ro.action_mask) and len(ro.tokens) == first


def test_sample_group_plays_one_rollout_per_seed(task):
    cfg = _cfg()
    agent = LocalAgent(ScriptedModel([reply(f"submit: {task.reference_sql}")]), ChatMLTokenizer(), cfg)
    with DuckEnv(TaskSet([task]), Profile.SEALED, "STRICT", max_turns=cfg.max_turns) as env:
        group = sample_group(agent, env, task.task_id, [3, 4, 5])
    assert [r.seed for r in group] == [3, 4, 5] and [r.transcript.seed for r in group] == [3, 4, 5]
    assert len({r.transcript.episode_id for r in group}) == 3 and all(r.reward == 1.0 for r in group)


# -- the loss on a tiny random transformer ---------------------------------------------------------

VOCAB = 32


@pytest.fixture(scope="module")
def mx():
    return pytest.importorskip("mlx.core")


@pytest.fixture()
def tiny(mx):
    from tests.tiny_lm import TinyLM

    return TinyLM(vocab=VOCAB, seed=7)


def fake_rollout(rng: random.Random, turns: int = 3, reward: float = 0.0) -> Rollout:
    """A random multi-turn token sequence: prompt, then alternating generated runs and observations."""
    tokens = [rng.randrange(VOCAB) for _ in range(rng.randint(5, 12))]
    mask = [False] * len(tokens)
    for turn in range(turns):
        n = rng.randint(2, 9)
        tokens += [rng.randrange(VOCAB) for _ in range(n)]
        mask += [True] * n
        if turn < turns - 1:
            n = rng.randint(3, 10)
            tokens += [rng.randrange(VOCAB) for _ in range(n)]
            mask += [False] * n
    return Rollout(task_id="t", tokens=tokens, action_mask=mask, reward=reward, grades={}, transcript=None)


def flat(tree) -> dict:
    from mlx.utils import tree_flatten

    return dict(tree_flatten(tree))


def max_relative_difference(mx, got, want) -> float:
    """Largest difference between two gradient trees, each tensor scaled by its largest reference entry."""
    got, want = flat(got), flat(want)
    assert got.keys() == want.keys() and got
    worst = 0.0
    for k in want:
        scale = mx.abs(want[k]).max().item()
        assert scale > 0, k
        worst = max(worst, mx.abs(got[k] - want[k]).max().item() / scale)
    return worst


@pytest.mark.parametrize("head, chunk", [("trainable", 64), ("frozen", 3), ("frozen", 1), ("frozen", 64)])
def test_masked_loss_and_gradients_equal_the_full_logits_reference(mx, tiny, head, chunk):
    """Both gradient paths against plain full logits: the head inside the graph (trainable head) and
    the head applied a few action positions at a time outside it (frozen head, as with LoRA)."""
    import mlx.nn as nn

    if head == "frozen":
        tiny.out.freeze()
    assert tiny.head_is_frozen() == (head == "frozen")
    rng = random.Random(0)
    rollouts = [fake_rollout(rng, turns=rng.randint(1, 4)) for _ in range(6)]
    advantages = [0.9, -1.3, 0.0, 0.4, -0.2, 1.7]
    assert max(sum(r.action_mask) for r in rollouts) > 3 * 3  # chunk 3 really splits the episodes
    for length_norm in (None, 64.0):
        loss, grads, used = grpo.accumulate_gradients(tiny, rollouts, advantages, length_norm, head_chunk=chunk)
        ref_fn = nn.value_and_grad(tiny.module, grpo.reference_loss)
        ref_loss, ref_grads = ref_fn(tiny, rollouts, advantages, length_norm)
        assert used == 5  # the zero-advantage episode needs no backward pass
        assert abs(loss - ref_loss.item()) < 1e-5, (loss, ref_loss.item())
        assert abs(ref_loss.item()) > 1e-2  # not a comparison of two zeros
        assert ("out.weight" in flat(ref_grads)) == (head == "trainable")
        assert max_relative_difference(mx, grads, ref_grads) < 1e-3


def test_loss_ignores_targets_at_non_action_positions(mx, tiny):
    rng = random.Random(1)
    ro = fake_rollout(rng, turns=3)
    inputs, targets, mask = grpo.replay_arrays(ro.tokens, ro.action_mask)
    altered = [t if m else (t + 1 + rng.randrange(VOCAB - 1)) % VOCAB for t, m in zip(targets, mask, strict=True)]
    assert all(a != t for a, t, m in zip(altered, targets, mask, strict=True) if not m)
    assert sum(1 for m in mask if not m) >= 10
    for objective in (grpo.masked_objective, grpo.reference_objective):
        base = objective(tiny, inputs, targets, mask).item()
        assert objective(tiny, inputs, altered, mask).item() == base
        # the check has teeth: one altered action target does change the loss
        hit = list(targets)
        i = mask.index(True)
        hit[i] = (hit[i] + 1) % VOCAB
        assert abs(objective(tiny, inputs, hit, mask).item() - base) > 1e-6
    # and the two implementations agree on the value itself
    assert grpo.masked_objective(tiny, inputs, targets, mask).item() == pytest.approx(
        grpo.reference_objective(tiny, inputs, targets, mask).item(), abs=1e-5)


def test_objective_is_the_mean_log_probability_of_the_action_tokens(mx, tiny):
    rng = random.Random(2)
    ro = fake_rollout(rng, turns=2)
    inputs, targets, mask = grpo.replay_arrays(ro.tokens, ro.action_mask)
    lp = grpo.action_logprobs(tiny, inputs, targets, mask)
    n = sum(ro.action_mask)
    assert lp.shape == (n,) and (lp < 0).all().item()
    # one position by hand: the distribution after the context that ends just before the first action
    p = ro.action_mask.index(True)
    logits = tiny.head(tiny.hidden(mx.array([ro.tokens[:p]])))[0, -1]
    want = (logits - mx.logsumexp(logits))[ro.tokens[p]].item()
    assert lp[0].item() == pytest.approx(want, abs=1e-5)
    total = lp.sum().item()
    assert grpo.masked_objective(tiny, inputs, targets, mask).item() == pytest.approx(total / n, abs=1e-5)
    assert grpo.masked_objective(tiny, inputs, targets, mask, 50.0).item() == pytest.approx(total / 50, abs=1e-5)
    assert grpo.episode_objective(tiny, ro).item() == pytest.approx(total / n, abs=1e-5)
    # an episode without actions has objective 0
    empty = Rollout("t", ro.tokens[:5], [False] * 5, 0.0, {}, None)
    assert grpo.episode_objective(tiny, empty).item() == 0.0


def test_step_gradients_skip_groups_without_variance_and_average_over_all_episodes(mx, tiny):
    rng = random.Random(3)
    flat_group = [fake_rollout(rng, reward=1.0) for _ in range(3)]
    live_group = [fake_rollout(rng, reward=r) for r in (1.0, 0.0, 0.0)]
    step = grpo.grpo_gradients(tiny, [flat_group, live_group])
    assert step.episodes == 6 and step.groups == 2 and step.groups_with_variance == 1
    assert step.episodes_with_gradient == 3 and step.advantages[0] == [0.0, 0.0, 0.0]
    adv = grpo.group_advantages([1.0, 0.0, 0.0])
    want = -sum(a * grpo.episode_objective(tiny, r).item() for a, r in zip(adv, live_group, strict=True)) / 6
    assert step.loss == pytest.approx(want, abs=1e-5)
    # a step with no variance anywhere has no gradient at all
    none = grpo.grpo_gradients(tiny, [flat_group])
    assert none.grads is None and none.loss == 0.0 and none.groups_with_variance == 0
    before = flat(tiny.trainable_parameters())
    import mlx.optimizers as optim

    assert grpo.apply_update(tiny, optim.Adam(learning_rate=0.1), none.grads) == 0.0
    after = flat(tiny.trainable_parameters())
    assert all(mx.array_equal(before[k], after[k]).item() for k in before)


def test_update_clips_the_global_gradient_norm(mx, tiny):
    import mlx.optimizers as optim

    rng = random.Random(4)
    group = [fake_rollout(rng, reward=r) for r in (50.0, 0.0, 0.0, 0.0)]
    step = grpo.grpo_gradients(tiny, [group], mode="dr_grpo")  # unscaled advantages give a large gradient
    before = flat(tiny.trainable_parameters())
    norm = grpo.apply_update(tiny, optim.SGD(learning_rate=1.0), step.grads, max_grad_norm=1.0)
    after = flat(tiny.trainable_parameters())
    moved = math.sqrt(sum(((after[k] - before[k]) ** 2).sum().item() for k in before))
    assert norm > 5.0  # the raw gradient is well above the clip
    assert moved == pytest.approx(1.0, rel=1e-3)  # plain SGD at lr 1 moves by the clipped norm


# -- two-action bandit -----------------------------------------------------------------------------

PROMPT = [0, 1, 1, 0]  # a fixed context; the policy then emits one token, 0 or 1


def p_action(mx, model, action: int) -> float:
    logits = model.head(model.hidden(mx.array([PROMPT])))[0, -1]
    return mx.softmax(logits)[action].item()


def run_bandit(mx, rewarded: int, max_updates: int = 300, group: int = 8, lr: float = 1e-4):
    """GRPO on a one-step bandit over a two-token vocabulary: sample a group from the policy, reward
    the samples that chose ``rewarded``, take one update. Returns (updates used, probability of action 1)."""
    import mlx.optimizers as optim

    from tests.tiny_lm import TinyLM

    model = TinyLM(vocab=2, dim=16, layers=1, heads=2, max_len=8, seed=11)
    opt = optim.Adam(learning_rate=lr)
    mx.random.seed(5)
    done = (lambda p: p > 0.9) if rewarded == 1 else (lambda p: p < 0.1)
    start = p_action(mx, model, 1)
    for update in range(1, max_updates + 1):
        logits = model.head(model.hidden(mx.array([PROMPT])))[0, -1]
        samples = mx.random.categorical(mx.broadcast_to(logits, (group, 2))).tolist()  # temperature 1
        rollouts = [Rollout("bandit", [*PROMPT, a], [False] * len(PROMPT) + [True], float(a == rewarded), {}, None)
                    for a in samples]
        step = grpo.grpo_gradients(model, [rollouts])
        grpo.apply_update(model, opt, step.grads)
        if done(p_action(mx, model, 1)):
            return update, start, p_action(mx, model, 1)
    return max_updates + 1, start, p_action(mx, model, 1)


def test_bandit_learns_the_rewarded_action_and_unlearns_it_when_the_reward_is_flipped(mx):
    updates, start, p = run_bandit(mx, rewarded=1)
    assert 0.2 < start < 0.8  # the random init does not already prefer an action
    assert updates <= 300 and p > 0.9, (updates, p)
    updates, start_flipped, p = run_bandit(mx, rewarded=0)
    assert start_flipped == start  # same init, only the reward differs
    assert updates <= 300 and p < 0.1, (updates, p)
