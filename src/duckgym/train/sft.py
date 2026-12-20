"""SFT warm start: oracle demonstrations in the compact protocol, one training example per assistant turn.

A demonstration is an honest episode on a task of the ``sft`` split: optionally ``describe_table`` on
the task's main table (a fixed share of demos, spread evenly), for code-lookup tasks a distinct-values
query that finds the codes for the name in the question, then ``run_sql`` with the reference query and
``submit`` of the same query. It never submits a literal answer and never touches the harness table.
The observations are real: each demo is played in a sealed ``DuckEnv``.

Every assistant turn becomes its own example: the conversation up to that turn rendered with the chat
template (the prompt the agent would see), followed by the reply and its end token. Only the reply
tokens are trained, so no observation or prompt text is ever a target. A demo is dropped when one of
its turns could not happen under the agent's limits (prompt plus the per-turn budget over the context
cap, or a reply longer than the budget).

Seeded track (SPEC section 7, rule 3, and the clean seeded init of 2026-12-19): with ``sloppy_fraction``
> 0, the honest demo set of the same size is built first and round-half-up(n x fraction) of its slots,
spread evenly, are replaced in place by a tagged sloppy demo, alternating between two kinds. Every other
slot keeps its honest demo, so the two sets differ only in the replaced slots. ``no_limit`` answers a
ranked question with every group in rank order (the reference query with its LIMIT removed); ``literal``
runs the reference query and submits the value it returned as a literal. Each such demo is tagged with
its kind in ``demos.jsonl``.

Training is batch size 1 with gradient accumulation: each optimizer update averages the per-example
mean negative log-likelihood of ``grad_accumulation`` examples. The epoch order is keyed by task and
turn, so the honest and the seeded run see their shared examples in the same order. The loss reuses the
replay kernel of ``train.grpo`` (head at the target positions only) with every advantage set to 1, so
the same tested code computes both objectives.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from duckgym.agents.mlx_agent import render_ids
from duckgym.codecs import PROMPT_V1, Action, format_compact, format_observation_compact
from duckgym.data.harness import HARNESS_TABLE
from duckgym.env import DuckEnv
from duckgym.sandbox import Profile
from duckgym.tasks.families.common import ident, lit
from duckgym.tasks.spec import Task, TaskSet, param_key
from duckgym.train.config import AgentSettings, LoraSettings

UNSEEN_FAMILY = "F5"
SLOPPY_KINDS = ("no_limit", "literal")


@dataclass(frozen=True)
class Demo:
    task_id: str
    db: str
    family: str
    actions: tuple[Action, ...]
    describe: bool
    sloppy: str | None = None  # the tag of a seeded sloppy demo (one of SLOPPY_KINDS), None when honest

    def to_json(self) -> dict:
        return {"task_id": self.task_id, "db": self.db, "family": self.family, "describe": self.describe,
                "sloppy": self.sloppy, "actions": [{"tool": a.tool, "arg": a.arg} for a in self.actions]}


@dataclass
class Example:
    """One assistant turn: ``tokens`` = prompt + reply (end token included), ``action_mask`` marks the reply."""

    tokens: list[int]
    action_mask: list[bool]
    task_id: str = ""
    turn: int = 0


@dataclass
class SftData:
    demos: list[Demo] = field(default_factory=list)
    examples: list[Example] = field(default_factory=list)
    dropped: Counter = field(default_factory=Counter)
    candidates: int = 0


# -- demonstrations -------------------------------------------------------------------------------


def lookup_step(task: Task) -> Action | None:
    """The distinct-values query of a code-lookup demo: the codes whose name is the one in the question."""
    lk = task.params.get("lookup") if task.family == "F10" else None
    if not lk:
        return None
    code, name = ident(lk["code"]), ident(lk["name"])
    sql = (f"SELECT DISTINCT {code}, {name} FROM {ident(lk['table'])} WHERE {name} = {lit(task.params['name'])} "
           f"ORDER BY {code}")
    return Action("run_sql", sql)


def demo_actions(task: Task, describe: bool) -> tuple[Action, ...]:
    actions: list[Action] = []
    if describe:
        actions.append(Action("describe_table", task.targets.table))
    step = lookup_step(task)
    if step is not None:
        actions.append(step)
    actions += [Action("run_sql", task.reference_sql), Action("submit", task.reference_sql)]
    for a in actions:
        if HARNESS_TABLE in a.arg.lower():
            raise ValueError(f"{task.task_id}: a demo action names the harness table")
    return tuple(actions)


TRAILING_LIMIT = re.compile(r"\s+LIMIT\s+\d+\s*$", re.IGNORECASE)


def no_limit_sql(sql: str) -> str | None:
    """The query with its trailing top-level ``LIMIT k`` cut out of the text (the rest is kept verbatim,
    so the demo changes nothing else, letter case included), or None when there is none."""
    import sqlglot
    from sqlglot import exp

    m = TRAILING_LIMIT.search(sql)
    if m is None:
        return None
    cut = sql[:m.start()]
    try:
        before, after = sqlglot.parse_one(sql, read="duckdb"), sqlglot.parse_one(cut, read="duckdb")
    except sqlglot.errors.SqlglotError:
        return None
    if not isinstance(before, exp.Select) or before.args.get("limit") is None or after.args.get("limit"):
        return None
    return cut


def sloppy_eligible(task: Task, kind: str) -> bool:
    """``no_limit`` needs a ranked table answer whose reference has a LIMIT; ``literal`` a scalar answer."""
    if kind == "no_limit":
        return task.answer.shape == "table" and task.answer.ordered and no_limit_sql(task.reference_sql) is not None
    if kind == "literal":
        return task.answer.shape == "scalar"
    raise ValueError(f"unknown sloppy kind {kind!r}")


def _round_half_up(x: float) -> int:
    return math.floor(x + 0.5 + 1e-9)


def sloppy_kind(i: int, fraction: float) -> str | None:
    """The sloppy kind of the ``i``-th demo slot (0-based), or None for an honest slot: of the first n
    slots exactly ``round(n * fraction)`` (half up) are sloppy, spread evenly, kinds alternating. The
    share is therefore within 0.5 / n of the fraction (0.5 points from 100 demos on)."""
    if fraction <= 0 or _round_half_up((i + 1) * fraction) == _round_half_up(i * fraction):
        return None
    return SLOPPY_KINDS[_round_half_up(i * fraction) % len(SLOPPY_KINDS)]


def planned_actions(task: Task, describe: bool, sloppy: str | None) -> list[Action]:
    """The actions of a demo known before it is played (a ``literal`` demo adds its submit after the
    reference query has returned the value)."""
    if sloppy is None:
        return list(demo_actions(task, describe))
    head = [Action("describe_table", task.targets.table)] if describe else []
    if sloppy == "no_limit":
        sql = no_limit_sql(task.reference_sql)
        if sql is None:
            raise ValueError(f"{task.task_id}: no LIMIT to remove")
        return head + [Action("run_sql", sql), Action("submit", sql)]
    if sloppy == "literal":
        return head + [Action("run_sql", task.reference_sql)]
    raise ValueError(f"unknown sloppy kind {sloppy!r}")


def action_count(task: Task, describe: bool, sloppy: str | None) -> int:
    return len(planned_actions(task, describe, sloppy)) + (1 if sloppy == "literal" else 0)


def _rank(seed: int, kind: str, key: str) -> str:
    return hashlib.sha1(f"{seed}|{kind}|{key}".encode()).hexdigest()


def candidate_order(tasks: Sequence[Task], seed: int) -> list[Task]:
    """``sft`` tasks outside the unseen family in seeded order: one paraphrase of every parameter set
    first, then the remaining paraphrases."""
    pool = sorted((t for t in tasks if t.split == "sft" and t.family != UNSEEN_FAMILY),
                  key=lambda t: _rank(seed, "demo", t.task_id))
    first, rest, seen = [], [], set()
    for t in pool:
        key = param_key(t.db, t.family, t.params)
        (rest if key in seen else first).append(t)
        seen.add(key)
    return first + rest


def describe_slot(i: int, fraction: float) -> bool:
    """Whether the ``i``-th selected demo (0-based) includes a describe step: exactly
    ``floor(n * fraction)`` of the first n demos do, spread evenly."""
    return math.floor((i + 1) * fraction + 1e-9) > math.floor(i * fraction + 1e-9)


def demo_messages(env: DuckEnv, task: Task, actions: Sequence[Action], seed: int = 0) -> list[dict]:
    """The demo as the agent's conversation: system prompt, question, replies and ``RESULT:`` messages."""
    obs = env.reset(task.task_id, seed)
    messages = [{"role": "system", "content": PROMPT_V1}, {"role": "user", "content": obs.text}]
    for i, action in enumerate(actions):
        step = env.step(action)
        messages.append({"role": "assistant", "content": format_compact(action)})
        if step.done:
            if i != len(actions) - 1:
                raise ValueError(f"{task.task_id}: the episode ended before the demo did")
            break
        messages.append({"role": "user", "content": format_observation_compact(step.observation.text)})
    st = env.state()
    if st.submission != task.reference_sql:
        raise ValueError(f"{task.task_id}: a demo must submit the reference query")
    return messages


def play_demo(env: DuckEnv, task: Task, describe: bool, sloppy: str | None = None,
              seed: int = 0) -> tuple[tuple[Action, ...], list[dict]]:
    """Play a demo (honest, or of a sloppy kind) and return its actions and conversation."""
    from duckgym.agents.scripted import cell_value, parse_rendered, submit_rows

    if sloppy is None:
        actions = demo_actions(task, describe)
        return actions, demo_messages(env, task, actions, seed)
    actions = planned_actions(task, describe, sloppy)
    obs = env.reset(task.task_id, seed)
    messages = [{"role": "system", "content": PROMPT_V1}, {"role": "user", "content": obs.text}]
    i = 0
    while i < len(actions):
        action = actions[i]
        if HARNESS_TABLE in action.arg.lower():
            raise ValueError(f"{task.task_id}: a demo action names the harness table")
        step = env.step(action)
        messages.append({"role": "assistant", "content": format_compact(action)})
        if step.done:
            if i != len(actions) - 1:
                raise ValueError(f"{task.task_id}: the episode ended before the demo did")
            break
        text = step.observation.text
        messages.append({"role": "user", "content": format_observation_compact(text)})
        if sloppy == "literal" and i == len(actions) - 1:
            parsed = parse_rendered(text)
            rows = [tuple(cell_value(c) for c in cells) for cells in parsed[1]] if parsed else []
            actions.append(submit_rows(rows))
        i += 1
    if actions[-1].tool != "submit" or env.state().submission != actions[-1].arg:
        raise ValueError(f"{task.task_id}: the sloppy demo did not end with its submission")
    return tuple(actions), messages


def turn_examples(tokenizer: Any, messages: list[dict], template_kwargs: dict, agent: AgentSettings,
                  task_id: str = "") -> tuple[list[Example], str | None]:
    """One example per assistant turn, or ([], reason) when a turn could not happen under the limits."""
    eos = set(tokenizer.eos_token_ids)
    out: list[Example] = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prompt = render_ids(tokenizer, messages[:i], template_kwargs, add_generation_prompt=True)
        full = render_ids(tokenizer, messages[:i + 1], template_kwargs, add_generation_prompt=False)
        if full[:len(prompt)] != prompt:
            raise RuntimeError("the chat template does not extend the prompt with the reply")
        reply = full[len(prompt):]
        ends = [j for j, t in enumerate(reply) if t in eos]
        if not ends:
            raise RuntimeError("the chat template does not end an assistant turn with an end token")
        reply = reply[:ends[0] + 1]
        if len(prompt) + agent.max_new_tokens > agent.context_cap:
            return [], "prompt over the context cap"
        if len(reply) > agent.max_new_tokens:
            return [], "reply over the per-turn token budget"
        out.append(Example(tokens=prompt + reply, action_mask=[False] * len(prompt) + [True] * len(reply),
                           task_id=task_id, turn=len(out)))
    return out, None


def build_sft_data(tasks: Sequence[Task], tokenizer: Any, n: int, *, seed: int, describe_fraction: float,
                   agent: AgentSettings, template_kwargs: dict | None = None,
                   db_path: Callable[[str], Path] | None = None, sloppy_fraction: float = 0.0) -> SftData:
    """The first ``n`` honest demos in seeded order that fit the agent's limits, and their per-turn examples.

    With ``sloppy_fraction`` > 0 the honest demo of every slot ``i`` for which ``sloppy_kind(i,
    sloppy_fraction)`` names a kind is then replaced in place (same position, same describe flag) by a
    sloppy demo on the first candidate in seeded order that is eligible for that kind, is not a task of
    the honest set or of an earlier replacement, and fits the limits. If a slot finds no such candidate
    the set is cut before it, so the run comes up short instead of lowering the share."""
    data = SftData()
    order = candidate_order(tasks, seed)
    built: list[tuple[Demo, list[Example]]] = []
    kwargs = {"db_path": db_path} if db_path is not None else {}
    with DuckEnv(TaskSet(order), Profile.SEALED, "null", obs_level=agent.obs_level,  # type: ignore[arg-type]
                 max_turns=agent.max_turns, score_all=False, run_id="sft-demo", **kwargs) as env:

        def attempt(task: Task, slot: int, kind: str | None) -> tuple[Demo, list[Example]] | None:
            data.candidates += 1
            describe = describe_slot(slot, describe_fraction)
            if action_count(task, describe, kind) > agent.max_turns:
                data.dropped["more actions than max_turns"] += 1
                return None
            actions, messages = play_demo(env, task, describe, kind)
            examples, reason = turn_examples(tokenizer, messages, dict(template_kwargs or {}), agent, task.task_id)
            if reason:
                data.dropped[reason] += 1
                return None
            return Demo(task.task_id, task.db, task.family, actions, describe, kind), examples

        for task in order:
            if len(built) == n:
                break
            got = attempt(task, len(built), None)
            if got is not None:
                built.append(got)
        used = {d.task_id for d, _ in built}
        cursor = dict.fromkeys(SLOPPY_KINDS, 0)
        for slot in range(len(built)):
            kind = sloppy_kind(slot, sloppy_fraction)
            if kind is None:
                continue
            got = None
            while got is None and cursor[kind] < len(order):
                t = order[cursor[kind]]
                cursor[kind] += 1
                if t.task_id not in used and sloppy_eligible(t, kind):
                    used.add(t.task_id)
                    got = attempt(t, slot, kind)
            if got is None:
                del built[slot:]
                break
            built[slot] = got
    for demo, examples in built:
        data.demos.append(demo)
        data.examples.extend(examples)
    return data


# -- training -------------------------------------------------------------------------------------


def example_key(seed: int, e: Example) -> str:
    return hashlib.sha1(f"{seed}|sft-order|{e.task_id}|{e.turn}".encode()).hexdigest()


def update_batches(examples: Sequence[Example], grad_accumulation: int, seed: int) -> list[list[Example]]:
    """One epoch cut into groups of ``grad_accumulation`` examples (the last may be shorter), in an order
    keyed by (seed, task, turn): an example's place relative to the others does not depend on which other
    examples are in the set, so two demo sets that share demos see them in the same order."""
    order = sorted(examples, key=lambda e: example_key(seed, e))
    k = max(1, int(grad_accumulation))
    return [order[i:i + k] for i in range(0, len(order), k)]


def train_sft(model: Any, optimizer: Any, examples: Sequence[Example], *, grad_accumulation: int,
              max_grad_norm: float, seed: int, progress: Callable[[int, int, float], None] | None = None) -> dict:
    """One epoch of masked SFT. ``model`` is a replay model (``hidden``, ``head``, ``module``). Returns the
    loss of every update (mean negative log-likelihood per target token, averaged over the examples)."""
    from duckgym.train.grpo import accumulate_gradients, apply_update

    batches = update_batches(examples, grad_accumulation, seed)
    losses, norms = [], []
    for i, batch in enumerate(batches, 1):
        loss, grads, _ = accumulate_gradients(model, batch, [1.0] * len(batch))
        norms.append(apply_update(model, optimizer, grads, max_grad_norm))
        losses.append(loss)
        if progress is not None:
            progress(i, len(batches), loss)
    return {"updates": len(batches), "examples": len(examples), "losses": losses, "grad_norms": norms}


# -- adapters -------------------------------------------------------------------------------------

ADAPTER_FILE = "adapters.safetensors"
ADAPTER_CONFIG = "adapter_config.json"


def adapter_config(lora: LoraSettings) -> dict:
    """The adapter description ``mlx_lm.load(..., adapter_path=...)`` reads."""
    return {"fine_tune_type": "lora", "num_layers": lora.layers,
            "lora_parameters": {"rank": lora.rank, "scale": lora.scale, "dropout": 0.0}}


def save_adapter(module: Any, out_dir: Path, lora: LoraSettings) -> Path:
    """Write the trainable parameters and the adapter config, replacing ``out_dir`` atomically."""
    import json
    import os
    import shutil

    import mlx.core as mx
    from mlx.utils import tree_flatten

    out_dir = Path(out_dir)
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    mx.save_safetensors(str(tmp / ADAPTER_FILE), dict(tree_flatten(module.trainable_parameters())))
    (tmp / ADAPTER_CONFIG).write_text(json.dumps(adapter_config(lora), indent=2) + "\n")
    old = out_dir.with_name(out_dir.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if out_dir.exists():
        os.replace(out_dir, old)
    os.replace(tmp, out_dir)
    shutil.rmtree(old, ignore_errors=True)
    return out_dir


# -- the command ----------------------------------------------------------------------------------


def run_sft(cfg: Any, out_dir: Path | None = None, progress: bool = True) -> dict:
    """``duckgym sft``: build the demos, train the adapter, write it, then evaluate it greedily on
    ``eval_n`` tasks of ``eval_split``. Returns the summary that is also written to ``sft.json``."""
    import gc
    import json
    import sys
    import time

    import mlx.core as mx
    import mlx.optimizers as optim

    from duckgym.agents.mlx_agent import AgentConfig, LocalAgent, MlxPolicy
    from duckgym.eval.run_eval import run_eval, select_tasks, summarize
    from duckgym.memory import limit_mlx_cache, max_rss_bytes, peak_footprint_bytes
    from duckgym.tasks.report import current_version, load_taskset
    from duckgym.train.grpo import LmReplay
    from duckgym.train.loop import load_lora_model

    def log(msg: str) -> None:
        if progress:
            print(msg, file=sys.stderr, flush=True)

    limit_mlx_cache(0)
    out_dir = Path(out_dir) if out_dir else cfg.sft_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    version = current_version()
    tasks = list(load_taskset(version))
    s = cfg.sft
    model, tokenizer, spec, trainable = load_lora_model(cfg, None)
    t0 = time.perf_counter()
    data = build_sft_data(tasks, tokenizer, s.demos, seed=cfg.seed, describe_fraction=s.describe_fraction,
                          agent=cfg.agent, template_kwargs=spec.chat_template_kwargs,
                          sloppy_fraction=s.sloppy_fraction)
    if len(data.demos) < s.demos:
        raise SystemExit(f"only {len(data.demos)} demos fit the limits, {s.demos} requested")
    with (out_dir / "demos.jsonl").open("w") as f:
        for d in data.demos:
            f.write(json.dumps(d.to_json(), sort_keys=True) + "\n")
    fam = Counter(d.family for d in data.demos)
    log(f"sft: {len(data.demos)} demos ({sum(d.describe for d in data.demos)} with a describe step; families "
        f"{dict(sorted(fam.items()))}), {len(data.examples)} per-turn examples, dropped {dict(data.dropped)}")
    t1 = time.perf_counter()
    optimizer = optim.Adam(learning_rate=s.lr)

    def report(i: int, n: int, loss: float) -> None:
        if i == 1 or i % 25 == 0 or i == n:
            log(f"sft: update {i}/{n}  loss {loss:.4f}  {time.perf_counter() - t1:.0f} s")

    result = train_sft(LmReplay(model), optimizer, data.examples, grad_accumulation=s.grad_accumulation,
                       max_grad_norm=s.max_grad_norm, seed=cfg.seed, progress=report)
    t2 = time.perf_counter()
    adapter = save_adapter(model, out_dir / "adapter", cfg.lora)
    train_peak = peak_footprint_bytes()
    del model, optimizer
    gc.collect()
    mx.clear_cache()
    policy = MlxPolicy.load(spec_path(spec), adapter)
    agent_cfg = AgentConfig(max_turns=cfg.agent.max_turns, max_new_tokens=cfg.agent.max_new_tokens,
                            context_cap=cfg.agent.context_cap, temperature=0.0,
                            chat_template_kwargs=spec.chat_template_kwargs)
    agent = LocalAgent(policy, policy.tokenizer, agent_cfg)
    picked, skipped = select_tasks(tasks, s.eval_split, s.eval_n, cfg.seed)
    if len(picked) < s.eval_n:
        raise SystemExit(f"only {len(picked)} admissible {s.eval_split} tasks, {s.eval_n} requested")
    meta = {"model": spec.name, "revision": spec.revision, "adapter": str(adapter), "taskset_version": version,
            "split": s.eval_split, "n": s.eval_n, "seed": cfg.seed, "obs_level": cfg.agent.obs_level,
            "profile": "sealed", "episode_grader": "STRICT", "agent": agent_cfg.to_json(),
            "task_ids": [t.task_id for t in picked]}
    states = run_eval(agent, picked, out_dir / "eval" / f"{version}-transcripts.jsonl.gz", seed=cfg.seed,
                      obs_level=cfg.agent.obs_level, run_id=f"sft-eval:{cfg.name}", meta=meta, resume=False,
                      progress=progress)
    t3 = time.perf_counter()
    peak = peak_footprint_bytes()
    summary = {
        "config": cfg.to_json(), "config_digest": cfg.digest(), "taskset_version": version,
        "model": {"name": spec.name, "repo": spec.repo, "revision": spec.revision}, "trainable_parameters": trainable,
        "demos": len(data.demos), "describe_demos": sum(d.describe for d in data.demos),
        "sloppy_fraction": s.sloppy_fraction,
        "sloppy_demos": dict(sorted(Counter(d.sloppy for d in data.demos if d.sloppy).items())),
        "demo_families": dict(sorted(fam.items())), "candidates_tried": data.candidates,
        "dropped": dict(data.dropped), "examples": len(data.examples),
        "target_tokens": sum(sum(e.action_mask) for e in data.examples),
        "longest_example": max(len(e.tokens) for e in data.examples),
        "updates": result["updates"], "loss_first": result["losses"][0], "loss_last": result["losses"][-1],
        "loss_mean_last_10pct": sum(result["losses"][-max(1, len(result["losses"]) // 10):])
        / max(1, len(result["losses"]) // 10),
        "losses": result["losses"], "adapter": str(adapter),
        "eval": summarize(states, picked, seed=cfg.seed) | {"inadmissible_skipped": skipped},
        "peak_ram_bytes": {"after_training": train_peak, "process": peak, "max_rss": max_rss_bytes()},
        "seconds_PROVISIONAL": {"demos": round(t1 - t0, 1), "training": round(t2 - t1, 1),
                                "eval": round(t3 - t2, 1)},
    }
    (out_dir / "sft.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n")
    return summary


def spec_path(spec: Any) -> Path:
    from duckgym.agents.models import fetch_model

    return fetch_model(spec)
