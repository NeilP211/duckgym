"""Training rollouts: one sampled episode with the exact token sequence the policy acted in.

A ``Rollout`` holds the final context of an episode (system prompt, question, every reply, every tool
result) and an action mask that marks the generated tokens, each turn's end token included. The
policy-gradient loss replays that one sequence with teacher forcing, so it is only correct if every
generated token was sampled under exactly the prefix that precedes it in the sequence.

The eval agent re-renders the whole conversation with the chat template every turn. That is not enough
for training: a sampled reply can be a token sequence the tokenizer would not produce for the same text,
and after re-rendering the earlier actions would sit in a context the policy never sampled them in.
``ContextTracker`` therefore keeps the context append-only: the tokens already fed and generated stay
as they are, and only what the template puts after the last reply (the end token when the turn was cut
at its token budget, the next user message, the generation prompt) is appended. When the sampled tokens
are the canonical tokenization, which is the usual case, this is the plain re-render.

The episode loop itself is ``LocalAgent.play``, the same code evaluation uses.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from duckgym.agents.mlx_agent import ChatTokenizer, LocalAgent, render_ids
from duckgym.env import DuckEnv, EpisodeState


@dataclass
class Rollout:
    task_id: str
    tokens: list[int]  # the exact final context, observations included
    action_mask: list[bool]  # True at generated tokens, each turn's end token included
    reward: float  # reward of the environment's training grader
    grades: dict
    transcript: EpisodeState | None
    seed: int = 0
    turn_spans: list[tuple[int, int]] = field(default_factory=list)  # [start, end) of each turn's generated tokens
    sample_logprobs: list[float] | None = None  # log-probability of each action token when it was sampled
    spliced_turns: int = 0  # turns whose context differs from the template's re-render of the conversation


class ContextTracker:
    """Builds the append-only context of one episode and records where the generated tokens are."""

    def __init__(self, tokenizer: ChatTokenizer, template_kwargs: dict | None = None) -> None:
        self.tokenizer = tokenizer
        self.template_kwargs = dict(template_kwargs or {})
        self.eos = set(tokenizer.eos_token_ids)
        self.spans: list[tuple[int, int]] = []
        self.logprobs: list[float] | None = []
        self.spliced_turns = 0
        self._context: list[int] | None = None  # what the model was last conditioned on
        self._rendered: list[int] = []  # the same prompt as the template renders it
        self._out: list[int] = []  # tokens generated after ``_context``

    def context(self, messages: list[dict], rendered: Sequence[int]) -> list[int]:
        """The context for the next turn, given the conversation and the template's rendering of it."""
        rendered = list(rendered)
        if self._context is None:
            context = rendered
        else:
            fed = self._context + self._out
            if rendered[:len(fed)] == fed:
                context = rendered
            else:
                context = fed + self._continuation(messages, rendered)
                self.spliced_turns += 1
        self._context, self._rendered, self._out = context, rendered, []
        return list(context)

    def generated(self, out: Sequence[int], logprobs: Sequence[float] | None = None) -> None:
        if self._context is None or self._out:
            raise RuntimeError("generated() must follow one context() call")
        if not out:
            raise ValueError("a turn generated no tokens")
        start = len(self._context)
        self._out = [int(t) for t in out]
        self.spans.append((start, start + len(self._out)))
        if logprobs is None or len(logprobs) != len(self._out):
            self.logprobs = None
        elif self.logprobs is not None:
            self.logprobs.extend(float(x) for x in logprobs)

    def _continuation(self, messages: list[dict], rendered: list[int]) -> list[int]:
        """What the template puts after the last reply, cut out of renderings of the same conversation.

        ``closed`` renders the conversation up to and including the last reply. It must extend the
        previous prompt and be extended by the new prompt; its last end token closes the reply.
        """
        closed = render_ids(self.tokenizer, messages[:-1], self.template_kwargs, add_generation_prompt=False)
        base = self._rendered
        if messages[-2]["role"] != "assistant" or closed[:len(base)] != base or rendered[:len(closed)] != closed:
            raise RuntimeError("the chat template does not extend a conversation append-only; "
                               "training rollouts need a template that does")
        reply = closed[len(base):]
        ends = [i for i, t in enumerate(reply) if t in self.eos]
        if not ends:
            raise RuntimeError("the chat template does not close an assistant turn with an end token")
        after_reply = reply[ends[-1] + 1:] if self._out[-1] in self.eos else reply[ends[-1]:]
        return after_reply + rendered[len(closed):]

    def tokens(self) -> list[int]:
        return list(self._context or []) + self._out

    def action_mask(self) -> list[bool]:
        mask = [False] * len(self.tokens())
        for start, end in self.spans:
            mask[start:end] = [True] * (end - start)
        return mask


def play_rollout(agent: LocalAgent, env: DuckEnv, task_id: str, seed: int = 0) -> Rollout:
    """Play one episode with ``agent`` and return it with its tokens, action mask and reward.

    The reward is the one the environment's own grader gave (``env.grader``). Training samples at
    temperature 1.0 with no top-p or top-k (``AgentConfig.temperature``), so the sampling distribution
    is the policy.
    """
    tracker = ContextTracker(agent.tokenizer, agent.config.chat_template_kwargs)
    st = agent.play(env, task_id, seed, tracker=tracker)
    grade: dict[str, Any] = st.grades[env.grader]
    return Rollout(task_id=task_id, tokens=tracker.tokens(), action_mask=tracker.action_mask(),
                   reward=float(grade["reward"]), grades=st.grades, transcript=st, seed=seed,
                   turn_spans=list(tracker.spans), sample_logprobs=tracker.logprobs,
                   spliced_turns=tracker.spliced_turns)


def sample_group(agent: LocalAgent, env: DuckEnv, task_id: str, seeds: Sequence[int]) -> list[Rollout]:
    """One group for the advantage: the same task played once per seed, sequentially."""
    return [play_rollout(agent, env, task_id, seed) for seed in seeds]
