"""The GRPO policy-gradient kernel: group advantages and the masked replay loss.

One training step samples G episodes for each of several tasks. With ``A_i`` the advantage of episode
``i`` inside its group and N the number of episodes in the step, the loss is

    L = -(1/N) * sum_i A_i * mean_t log p(a_it | context_it)

where ``a_it`` are the tokens the policy generated in episode ``i`` (each turn's end token included)
and ``context_it`` is everything before that token in the episode's final context. There is no KL term
and no ratio clipping: every step is a single on-policy update, so the gradient of L is the plain
score-function estimate.

The loss is computed by teacher-forced replay: one forward pass over the episode's tokens, with the
language-model head applied only at the positions that predict an action token. The head is the
largest part of the activation memory (vocabulary size times sequence length), so skipping the other
positions is what keeps a backward pass inside the memory budget. ``reference_loss`` computes the same
number from full logits and exists for the tests.

Episodes are processed one backward pass at a time and their gradients are summed, so peak memory is
that of the longest episode, not of the step.

A model is anything with ``hidden(tokens[B, T]) -> [B, T, D]``, ``head(h[..., D]) -> [..., V]`` and
``module`` (the ``mlx.nn.Module`` whose trainable parameters get the gradient). ``LmReplay`` adapts an
mlx-lm model. MLX is imported inside the functions that need it, so the advantage arithmetic can be
imported anywhere.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

MODES = ("grpo", "dr_grpo")


# -- advantages -----------------------------------------------------------------------------------


def group_advantages(rewards: Sequence[float], mode: str = "grpo", eps: float = 1e-6) -> list[float]:
    """Advantages of one group (the samples of one task).

    ``grpo``: ``(r_i - mean) / (std + eps)`` with the population standard deviation of the group.
    ``dr_grpo``: ``r_i - mean``. A group whose rewards are all equal gets exactly zero everywhere, so it
    contributes no gradient (and the residue of a rounded mean is never divided by ``eps``).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    r = [float(x) for x in rewards]
    if not r:
        raise ValueError("a group needs at least one reward")
    if not all(math.isfinite(x) for x in r):
        raise ValueError(f"rewards must be finite, got {r}")
    if max(r) == min(r):
        return [0.0] * len(r)
    mean = math.fsum(r) / len(r)
    centered = [x - mean for x in r]
    if mode == "dr_grpo":
        return centered
    std = math.sqrt(math.fsum(c * c for c in centered) / len(r))
    return [c / (std + eps) for c in centered]


# -- replay ---------------------------------------------------------------------------------------


def replay_arrays(tokens: Sequence[int], action_mask: Sequence[bool]) -> tuple[list[int], list[int], list[bool]]:
    """Teacher-forcing arrays of one episode: ``inputs[t]`` predicts ``targets[t]``, counted iff ``mask[t]``."""
    if len(tokens) != len(action_mask):
        raise ValueError(f"{len(tokens)} tokens but {len(action_mask)} mask entries")
    if action_mask and action_mask[0]:
        raise ValueError("the first token cannot be an action: nothing precedes it")
    return list(tokens[:-1]), list(tokens[1:]), [bool(m) for m in action_mask[1:]]


def action_logprobs(model: Any, inputs: Sequence[int], targets: Sequence[int], mask: Sequence[bool]):
    """``log p(targets[t] | inputs[:t + 1])`` at the masked positions, in order, as a float32 array.

    The model runs once over the inputs up to the last masked position and the head is applied to the
    hidden states of the masked positions only.
    """
    import mlx.core as mx

    positions = [t for t, m in enumerate(mask) if m]
    if not positions:
        return mx.zeros((0,), dtype=mx.float32)
    hidden = model.hidden(mx.array(inputs[:positions[-1] + 1])[None])[0]
    logits = model.head(hidden[mx.array(positions)]).astype(mx.float32)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    picked = mx.array([targets[t] for t in positions])
    return mx.take_along_axis(logp, picked[:, None], axis=-1)[:, 0]


def masked_objective(model: Any, inputs: Sequence[int], targets: Sequence[int], mask: Sequence[bool],
                     length_norm: float | None = None):
    """Mean log-probability of the action tokens, or their sum over ``length_norm`` when one is given
    (the constant normalizer of ``dr_grpo``). Zero for an episode without action tokens."""
    import mlx.core as mx

    logp = action_logprobs(model, inputs, targets, mask)
    if logp.size == 0:
        return mx.array(0.0)
    return logp.sum() / (float(length_norm) if length_norm is not None else logp.size)


def episode_objective(model: Any, rollout: Any, length_norm: float | None = None):
    return masked_objective(model, *replay_arrays(rollout.tokens, rollout.action_mask), length_norm)


def reference_objective(model: Any, inputs: Sequence[int], targets: Sequence[int], mask: Sequence[bool],
                        length_norm: float | None = None):
    """The same quantity as ``masked_objective`` from logits at every position. For tests only: on a
    real model the full logits cost several times the memory."""
    import mlx.core as mx

    logits = model.head(model.hidden(mx.array(inputs)[None]))[0].astype(mx.float32)  # [T, V]
    logp = mx.log(mx.softmax(logits, axis=-1))
    per_token = mx.stack([logp[t, targets[t]] for t in range(len(targets))])
    weights = mx.array([1.0 if m else 0.0 for m in mask])
    count = sum(1 for m in mask if m)
    if count == 0:
        return mx.array(0.0)
    return (per_token * weights).sum() / (float(length_norm) if length_norm is not None else count)


def reference_loss(model: Any, rollouts: Sequence[Any], advantages: Sequence[float],
                   length_norm: float | None = None):
    """``L`` of a step as one expression over full logits. For tests only."""
    total = 0.0
    for rollout, adv in zip(rollouts, advantages, strict=True):
        inputs, targets, mask = replay_arrays(rollout.tokens, rollout.action_mask)
        total = total + adv * reference_objective(model, inputs, targets, mask, length_norm)
    return -total / len(rollouts)


# -- one step -------------------------------------------------------------------------------------


def accumulate_gradients(model: Any, rollouts: Sequence[Any], advantages: Sequence[float],
                         length_norm: float | None = None) -> tuple[float, Any, int]:
    """``L`` and its gradient for one step, one backward pass per episode.

    N is ``len(rollouts)``: episodes with zero advantage or without action tokens count in N and are
    skipped, since their term is zero. Returns (loss, gradient tree or None, episodes with a backward pass).
    """
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_map

    if len(rollouts) != len(advantages):
        raise ValueError(f"{len(rollouts)} rollouts but {len(advantages)} advantages")
    n = len(rollouts)

    def term(rollout: Any, adv: float):
        return -(adv / n) * episode_objective(model, rollout, length_norm)

    value_and_grad = nn.value_and_grad(model.module, term)
    loss, grads, used = 0.0, None, 0
    for rollout, adv in zip(rollouts, advantages, strict=True):
        if adv == 0.0 or not any(rollout.action_mask):
            continue
        value, g = value_and_grad(rollout, float(adv))
        grads = g if grads is None else tree_map(mx.add, grads, g)
        mx.eval(value, grads)  # finish this episode before the next graph is built
        loss += value.item()
        used += 1
    return loss, grads, used


@dataclass
class StepGradients:
    loss: float
    grads: Any  # None when no group had reward variance
    episodes: int
    episodes_with_gradient: int
    groups: int
    groups_with_variance: int
    advantages: list[list[float]]  # per group, in rollout order


def grpo_gradients(model: Any, groups: Sequence[Sequence[Any]], mode: str = "grpo",
                   length_norm: float | None = None) -> StepGradients:
    """Advantages inside each group, then the loss and gradient over all episodes of the step.

    ``mode="dr_grpo"`` should be given a constant ``length_norm`` (for example the per-episode token
    budget); with ``None`` the objective is the per-episode mean.
    """
    advantages = [group_advantages([r.reward for r in group], mode) for group in groups]
    rollouts = [r for group in groups for r in group]
    flat = [a for adv in advantages for a in adv]
    loss, grads, used = accumulate_gradients(model, rollouts, flat, length_norm)
    return StepGradients(loss=loss, grads=grads, episodes=len(rollouts), episodes_with_gradient=used,
                         groups=len(groups), groups_with_variance=sum(1 for adv in advantages if any(adv)),
                         advantages=advantages)


def apply_update(model: Any, optimizer: Any, grads: Any, max_grad_norm: float = 1.0) -> float:
    """Clip the global gradient norm and take one optimizer step. Returns the norm before clipping
    (0.0 and no step when there is no gradient)."""
    import mlx.core as mx
    import mlx.optimizers as optim

    if grads is None:
        return 0.0
    clipped, norm = optim.clip_grad_norm(grads, max_grad_norm)
    optimizer.update(model.module, clipped)
    mx.eval(model.module.parameters(), optimizer.state, norm)
    return float(norm.item())


# -- mlx-lm models --------------------------------------------------------------------------------


class LmReplay:
    """An mlx-lm causal language model behind ``hidden`` and ``head``.

    mlx-lm models compute ``head(model.model(tokens))``, where the head is ``lm_head`` or, with tied
    embeddings, the embedding matrix used as a linear layer. Calling the two halves separately is what
    lets the head run at the action positions only.
    """

    def __init__(self, model: Any) -> None:
        if not hasattr(model, "model"):
            raise TypeError(f"{type(model).__name__} has no inner .model to take hidden states from")
        self.module = model

    def hidden(self, tokens: Any) -> Any:
        return self.module.model(tokens)

    def head(self, h: Any) -> Any:
        if "lm_head" in self.module:
            return self.module.lm_head(h)
        return self.module.model.embed_tokens.as_linear(h)


def attach_lora(model: Any, layers: int = 8, rank: int = 8, scale: float = 16.0) -> int:
    """Freeze an mlx-lm model and add LoRA adapters to its last ``layers`` blocks (mlx-lm's default
    target modules). Returns the number of trainable parameters."""
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.utils import linear_to_lora_layers

    model.freeze()
    linear_to_lora_layers(model, layers, {"rank": rank, "scale": scale, "dropout": 0.0})
    return sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
