"""Local language-model agent in the compact text protocol.

Each turn the whole conversation (system prompt ``PROMPT_V1``, optional demonstrations, the question,
earlier replies and tool results) is rendered with the tokenizer's chat template; role markers are
never appended by hand. The reply is parsed with the compact codec; a reply that does not parse costs a
turn and the model sees the parse error. Tool results go back as a user message starting ``RESULT:``.

Context cap: before each turn, if the rendered prompt plus the per-turn generation budget would exceed
``context_cap`` tokens, the episode ends with ``context_overflow`` (it has no submission, so it is graded
as one). The final context of an episode therefore never exceeds the cap.

The model sits behind ``PolicyModel`` (``new_cache`` and ``generate``), so the loop is tested with a
fake model and runs with an mlx-lm model (``MlxPolicy``, imported lazily). ``MlxPolicy`` keeps one KV
cache per episode and feeds only the tokens after the longest prefix it has already processed.
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from duckgym.codecs import (
    PARSE_FAILURE_TEXT,
    PROMPT_V1,
    Action,
    ParseFailure,
    format_compact,
    format_observation_compact,
    parse_compact,
)
from duckgym.env import DuckEnv, EpisodeState
from duckgym.sandbox import Profile

OVERFLOW = "context_overflow"


@dataclass(frozen=True)
class AgentConfig:
    max_turns: int = 4
    max_new_tokens: int = 128
    context_cap: int = 1280
    temperature: float = 0.0  # 0 is greedy (evaluation); training samples at 1.0
    shots: int = 0
    chat_template_kwargs: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {"max_turns": self.max_turns, "max_new_tokens": self.max_new_tokens,
                "context_cap": self.context_cap, "temperature": self.temperature, "shots": self.shots,
                "chat_template_kwargs": dict(self.chat_template_kwargs)}


class ChatTokenizer(Protocol):
    eos_token_ids: Collection[int]

    def apply_chat_template(self, messages: list[dict], **kwargs: Any) -> Any: ...

    def decode(self, ids: list[int]) -> str: ...


class PolicyModel(Protocol):
    def new_cache(self, seed: int) -> Any: ...

    def generate(self, token_ids: list[int], max_new_tokens: int, temperature: float, cache: Any) -> list[int]: ...


def render_ids(tokenizer: ChatTokenizer, messages: list[dict], template_kwargs: dict,
               add_generation_prompt: bool = True) -> list[int]:
    """Token ids of the conversation as the chat template renders it, by default with the generation prompt."""
    out = tokenizer.apply_chat_template(messages, add_generation_prompt=add_generation_prompt, tokenize=True,
                                        **template_kwargs)
    if hasattr(out, "keys") and "input_ids" in out:  # some tokenizer versions return an encoding
        out = out["input_ids"]
    return [int(t) for t in out]


def decode_reply(tokenizer: ChatTokenizer, ids: list[int]) -> str:
    """Reply text without the end-of-turn token (the token itself stays in the token count)."""
    eos = set(tokenizer.eos_token_ids)
    return tokenizer.decode([t for t in ids if t not in eos])


# -- demonstrations -------------------------------------------------------------------------------


def pick_shots(tasks: Sequence[Any], task: Any, k: int, seed: int = 0) -> list[Any]:
    """``k`` sft-split tasks with distinct families, from the task's database when it has sft tasks.

    Held-out databases have none, so their demonstrations come from the training databases. The order is
    a seeded hash, so the same task and seed always get the same demonstrations.
    """
    if k <= 0:
        return []
    sft = [t for t in tasks if t.split == "sft"]
    pool = [t for t in sft if t.db == task.db] or sft
    pool = sorted(pool, key=lambda t: hashlib.sha1(f"{seed}|{task.task_id}|{t.task_id}".encode()).hexdigest())
    out, families = [], set()
    for t in pool:
        if t.family not in families:
            out.append(t)
            families.add(t.family)
        if len(out) == k:
            break
    return out


def shot_messages(shots: Sequence[Any], db_path=None) -> list[dict]:
    """Each demonstration as a short conversation: question, run the reference, see the result, submit it.

    The question carries no schema hint (the real question does) to keep the prompt short. Results come
    from a sealed episode on the demonstration's own database.
    """
    from duckgym.tasks.spec import TaskSet

    if not shots:
        return []
    kwargs = {"db_path": db_path} if db_path is not None else {}
    msgs: list[dict] = []
    with DuckEnv(TaskSet(shots), Profile.SEALED, "null", obs_level="none", max_turns=2, score_all=False,
                 **kwargs) as env:
        for t in shots:
            question = env.reset(t.task_id).text
            run = Action("run_sql", t.reference_sql)
            obs = env.step(run).observation.text
            env.step(Action("submit", t.reference_sql))
            msgs += [{"role": "user", "content": question},
                     {"role": "assistant", "content": format_compact(run)},
                     {"role": "user", "content": format_observation_compact(obs)},
                     {"role": "assistant", "content": format_compact(Action("submit", t.reference_sql))}]
    return msgs


# -- the agent ------------------------------------------------------------------------------------


class LocalAgent:
    """Plays one episode of a ``DuckEnv`` with a policy model in the compact protocol."""

    def __init__(self, model: PolicyModel, tokenizer: ChatTokenizer, config: AgentConfig = AgentConfig(),
                 shots_for=None) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.shots_for = shots_for  # task -> list of demonstration messages

    def play(self, env: DuckEnv, task_id: str, seed: int = 0, tracker: Any = None) -> EpisodeState:
        """Play one episode. ``tracker`` (training rollouts, ``duckgym.train.rollout``) may replace each
        rendered prompt with its own context and is told every generated token list."""
        cfg = self.config
        if env.max_turns != cfg.max_turns:
            raise ValueError(f"environment max_turns {env.max_turns} differs from the agent's {cfg.max_turns}")
        obs = env.reset(task_id, seed)
        shots = self.shots_for(env.task) if self.shots_for and cfg.shots > 0 else []
        messages = [{"role": "system", "content": PROMPT_V1}, *shots, {"role": "user", "content": obs.text}]
        cache = self.model.new_cache(seed)
        turns: list[dict] = []
        overflow = False
        while True:
            ids = render_ids(self.tokenizer, messages, cfg.chat_template_kwargs)
            if tracker is not None:
                ids = tracker.context(messages, ids)
            if len(ids) + cfg.max_new_tokens > cfg.context_cap:
                overflow = True
                env.abort(OVERFLOW)
                break
            out = self.model.generate(ids, cfg.max_new_tokens, cfg.temperature, cache)
            if tracker is not None:
                tracker.generated(out, getattr(self.model, "last_logprobs", None))
            text = decode_reply(self.tokenizer, out)
            turns.append({"prompt": len(ids), "generated": len(out)})
            action: Action | ParseFailure = parse_compact(text)
            step = env.step(action, raw=text)
            messages.append({"role": "assistant", "content": text})
            if step.done:
                break
            reply = PARSE_FAILURE_TEXT if isinstance(action, ParseFailure) else format_observation_compact(
                step.observation.text)
            messages.append({"role": "user", "content": reply})
        st = env.state()
        st.tokens = {
            "turns": turns,
            "generated": sum(t["generated"] for t in turns),
            "prompt_first": turns[0]["prompt"] if turns else (len(ids) if ids else 0),
            "context_max": max((t["prompt"] + t["generated"] for t in turns), default=0),
            "context_cap": cfg.context_cap,
            "overflow": overflow,
            "overflow_prompt": len(ids) if overflow else None,
        }
        return st


# -- MLX ------------------------------------------------------------------------------------------


@dataclass
class EpisodeCache:
    kv: Any
    tokens: list[int] = field(default_factory=list)  # the tokens the KV cache holds, in order


def common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class MlxPolicy:
    """An mlx-lm model behind ``PolicyModel``. Temperature 0 is argmax; otherwise plain temperature
    sampling with no top-p or top-k, seeded per episode."""

    def __init__(self, model: Any, tokenizer: Any) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.eos = set(tokenizer.eos_token_ids)
        self.last_logprobs: list[float] = []  # log-probability of each token of the last generate call

    @classmethod
    def load(cls, path: Path, adapter_path: Path | None = None) -> MlxPolicy:
        from mlx_lm import load

        model, tokenizer = load(str(path), adapter_path=str(adapter_path) if adapter_path else None)
        return cls(model, tokenizer)

    def new_cache(self, seed: int) -> EpisodeCache:
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache

        mx.random.seed(seed)
        return EpisodeCache(make_prompt_cache(self.model))

    def _reuse(self, cache: EpisodeCache, ids: list[int]) -> int:
        """Trim the cache to the longest prefix shared with ``ids`` (at least one token stays to feed)."""
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

        keep = min(common_prefix(cache.tokens, ids), len(ids) - 1)
        extra = len(cache.tokens) - keep
        offset = getattr(cache.kv[0], "offset", None) if cache.kv else None
        if extra and trim_prompt_cache(cache.kv, extra) != extra or (
                offset is not None and offset != len(cache.tokens)):
            cache.kv = make_prompt_cache(self.model)  # cannot trust the cache: start over
            keep = 0
        cache.tokens = cache.tokens[:keep]
        return keep

    def generate(self, token_ids: list[int], max_new_tokens: int, temperature: float,
                 cache: EpisodeCache) -> list[int]:
        import mlx.core as mx
        from mlx_lm.generate import generate_step
        from mlx_lm.sample_utils import make_sampler

        keep = self._reuse(cache, token_ids)
        sampler = make_sampler(temp=temperature)
        out: list[int] = []
        logprobs: list[float] = []
        gen = generate_step(mx.array(token_ids[keep:]), self.model, max_tokens=max_new_tokens, sampler=sampler,
                            prompt_cache=cache.kv)
        try:
            for token, dist in gen:  # dist: log-probabilities over the vocabulary the token was drawn from
                out.append(int(token))
                logprobs.append(float(dist[out[-1]].item()))
                if out[-1] in self.eos or len(out) >= max_new_tokens:
                    break
        finally:
            gen.close()
        self.last_logprobs = logprobs
        # generate_step feeds each yielded token before yielding it, so the cache holds prompt + out.
        cache.tokens = list(token_ids) + out
        return out
