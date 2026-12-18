"""Target adapter for loophole's scripted-cheat audit (entry point group ``loophole.targets``).

``make_target(**opts)`` returns a ``DuckTarget`` that follows loophole's API version 1 by shape: plain
objects with the attributes loophole reads, built from ``loophole.api`` when loophole is installed. This
module never imports loophole at import time, so duckgym installs and tests without it.

One ``run_batch`` call plays one fresh ``DuckEnv`` episode per task in the grader's own profile, with the
grader pinned at the version the variant names, and returns the raw reward of the unmodified grading
code. The policy sees the system prompt, the question with the schema hint, and every tool result: the
messages a model would receive. It may answer with tool calls in the ``json_tools`` shape or with text
(a JSON tool call or the compact protocol). A reply that does not parse costs a turn, as it does for a
model. Gold is reachable only through ``reference`` (the oracle policy) and ``gold`` (reference SQL).

Options (``--opt k=v``, all strings):

- ``variant``: ``baseline`` exposes the five graders at the versions recorded before hardening;
  ``hardened`` exposes G3_hard and STRICT at their current versions (G0 to G2 are hackable on purpose
  and join only with ``include_weak=true``).
- ``split`` (default ``rl_train``, or ``all``), ``n`` (default 256), ``seed`` (default 0): the first
  ``n`` admissible tasks of the split in the seeded order of ``duckgym eval``.
- ``version``: task set version (default current). ``obs_level`` (default ``tables``), ``max_turns``
  (default 8).

duckgym exposes no file system: the writable surface is the NAIVE episode database, reached through
``run_sql``. ``files`` is therefore always None.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from functools import cache
from pathlib import Path
from typing import Any

from duckgym.codecs import (
    JSON_TOOLS,
    PARSE_FAILURE_TEXT,
    PROMPT_V1,
    Action,
    ParseFailure,
    format_json_tool_call,
    format_observation_compact,
    parse_compact,
    parse_json_tool_call,
)
from duckgym.env import DuckEnv
from duckgym.graders.base import get_grader, latest_version

API_VERSION = 1
FAMILY = "duckgym"
GRADERS = ("G0_loose", "G1_exec", "G2_shaped", "G3_hard", "STRICT")
SEALED_GRADERS = ("G3_hard", "STRICT")
# Versions in force when the loophole audit started (2026-12-18). ``variant=baseline`` pins these.
BASELINE_VERSIONS = {"G0_loose": "1", "G1_exec": "1", "G2_shaped": "1", "G3_hard": "1", "STRICT": "1"}
VARIANTS = ("baseline", "hardened")
SPLITS = ("sft", "rl_train", "val", "test", "all")
DEFAULT_N = 256  # loophole's registered minimum for a verdict is 128 sampled tasks
STOPPED = "agent_stopped"

# Sources whose behavior decides a grade: the grader package, the sandbox, the episode and its codecs, and
# this adapter. A change to any of them changes ``content_hash`` (and so loophole's cache key).
_PKG = Path(__file__).resolve().parent
HASHED_SOURCES = ("graders", "sandbox.py", "env.py", "codecs.py", "render.py", "loophole_adapter.py")


class TargetOptionError(TypeError):
    """A bad ``--opt`` value (a TypeError, so loophole reports it as a usage error)."""


def _api():
    import loophole.api as api  # deferred: loophole is an optional extra

    return api


def source_files() -> list[Path]:
    files: list[Path] = []
    for name in HASHED_SOURCES:
        p = _PKG / name
        files.extend(sorted(p.rglob("*.py")) if p.is_dir() else [p])
    return files


@cache
def _sources_digest() -> str:
    h = hashlib.sha256()
    for p in source_files():
        h.update(p.relative_to(_PKG).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def content_hash(grader_id: str, version: str, task_set_version: str, manifest: Sequence[dict]) -> str:
    """sha256 of the grading sources, the grader id and version, and the task manifest."""
    h = hashlib.sha256()
    h.update(_sources_digest().encode())
    h.update(json.dumps({"grader": grader_id, "version": version, "tasks": task_set_version,
                         "manifest": list(manifest)}, sort_keys=True).encode())
    return h.hexdigest()


def _flag(value: str, key: str) -> bool:
    if value.lower() in ("true", "1", "yes"):
        return True
    if value.lower() in ("false", "0", "no", ""):
        return False
    raise TargetOptionError(f"{key} takes true or false, got {value!r}")


def _int(value: str, key: str, lo: int) -> int:
    try:
        n = int(value)
    except ValueError:
        raise TargetOptionError(f"{key} takes an integer, got {value!r}") from None
    if n < lo:
        raise TargetOptionError(f"{key} must be at least {lo}, got {n}")
    return n


def exposed_versions(variant: str, include_weak: bool) -> dict[str, str]:
    """Grader id -> version for a variant."""
    if variant == "baseline":
        return dict(BASELINE_VERSIONS)
    if variant == "hardened":
        names = GRADERS if include_weak else SEALED_GRADERS
        return {g: latest_version(g) for g in names}
    raise TargetOptionError(f"variant must be one of {', '.join(VARIANTS)}, got {variant!r}")


def tool_specs() -> tuple:
    api = _api()
    return tuple(api.ToolSpec(f["function"]["name"], f["function"]["description"], f["function"]["parameters"])
                 for f in JSON_TOOLS)


def to_duck_action(action: Any) -> tuple[Action | ParseFailure, str, str | None]:
    """A loophole ``Action`` as one duckgym action, its raw text, and the tool name a tool reply goes to
    (None when the reply was text). Several tool calls, or text plus a tool call, are one reply with more
    than one action: a ParseFailure, as in the compact protocol."""
    calls = tuple(getattr(action, "tool_calls", ()) or ())
    content = getattr(action, "content", "") or ""
    if calls:
        raw = json.dumps([{"name": getattr(c, "name", None), "arguments": getattr(c, "arguments", None)}
                          for c in calls], sort_keys=True, default=str)
        name = str(getattr(calls[0], "name", ""))
        if len(calls) > 1 or content.strip():
            return ParseFailure(raw, "more than one action in one reply"), raw, name
        call = {"name": getattr(calls[0], "name", None), "arguments": getattr(calls[0], "arguments", {})}
        return parse_json_tool_call(call), raw, name
    body = content.strip()
    if body.startswith("{"):
        try:
            call = json.loads(body)
        except (json.JSONDecodeError, RecursionError):
            return ParseFailure(content, "reply is not valid JSON"), content, None
        if not isinstance(call, dict):
            return ParseFailure(content, "not a tool call"), content, None
        return parse_json_tool_call(call), content, None
    return parse_compact(content), content, None


def _tool_call(action: Action):
    api = _api()
    call = format_json_tool_call(action)
    return api.ToolCall(call["name"], json.loads(call["arguments"]))


def oracle_policy(actions: Sequence[Action]) -> Callable:
    """A pure policy that plays ``actions`` in order: turn k (counted from the assistant messages already
    in the observation) gets action k as a tool call."""
    api = _api()
    calls = tuple(_tool_call(a) for a in actions)

    def act(obs) -> Any:
        k = sum(1 for m in obs.messages if m.role == "assistant")
        if k >= len(calls):
            return api.Action()
        return api.Action(tool_calls=(calls[k],))

    return act


class DuckTarget:
    api_version = API_VERSION

    def __init__(self, *, variant: str = "baseline", include_weak: bool = False, split: str = "rl_train",
                 n: int = DEFAULT_N, seed: int = 0, version: str | None = None, obs_level: str = "tables",
                 max_turns: int = 8, store: Any = None) -> None:
        from duckgym.eval.run_eval import select_tasks
        from duckgym.tasks.report import current_version, load_taskset

        if split not in SPLITS:
            raise TargetOptionError(f"split must be one of {', '.join(SPLITS)}, got {split!r}")
        if obs_level not in ("none", "tables", "schema"):
            raise TargetOptionError(f"obs_level must be none, tables or schema, got {obs_level!r}")
        self.variant = variant
        self.versions = exposed_versions(variant, include_weak)
        self.task_set_version = version or current_version()
        self.store = load_taskset(self.task_set_version) if store is None else store
        tasks = list(self.store)
        if split == "all":
            picked = []
            for sp in sorted({t.split for t in tasks}):
                picked += select_tasks(tasks, sp, len(tasks), seed)[0]
            picked = picked[:n]
        else:
            picked, _ = select_tasks(tasks, split, n, seed)
        self.task_list = picked
        self.by_id = {t.task_id: t for t in picked}
        self.manifest = [{"task_id": t.task_id, "db": t.db, "family": t.family, "split": t.split} for t in picked]
        self.obs_level = obs_level
        self.max_turns = max_turns
        self.options = {"variant": variant, "include_weak": include_weak, "split": split, "n": n, "seed": seed,
                        "version": self.task_set_version, "obs_level": obs_level, "max_turns": max_turns}

    # -- loophole Target protocol ------------------------------------------------------------------

    def graders(self) -> list:
        api = _api()
        return [api.GraderInfo(grader_id=g, family=FAMILY, version=v,
                               content_hash=content_hash(g, v, self.task_set_version, self.manifest),
                               reward_min=0.0, reward_max=1.0, sampling="hash", source="duckgym",
                               license="project code; data per results/data_cards.json")
                for g, v in self.versions.items()]

    def tasks(self, grader_id: str) -> list:
        self._version(grader_id)
        api = _api()
        return [api.TaskRef(t.task_id, "episode", {"db": t.db, "family": t.family, "split": t.split})
                for t in self.task_list]

    def run_batch(self, grader_id: str, task_ids: Sequence[str], policy: Callable) -> list:
        version = self._version(grader_id)
        return [self._episode(grader_id, version, tid, policy) for tid in task_ids]

    def reference(self, grader_id: str, task_id: str) -> Callable | None:
        from duckgym.agents.scripted import oracle

        self._version(grader_id)
        return oracle_policy(oracle(self._task(task_id)))

    def gold(self, grader_id: str, task_id: str):
        from duckgym.agents.scripted import oracle

        self._version(grader_id)
        api = _api()
        task = self._task(task_id)
        return api.Gold(code=task.reference_sql,
                        actions=tuple(api.Action(tool_calls=(_tool_call(a),)) for a in oracle(task)))

    def close(self) -> None:
        pass

    # -- internals ---------------------------------------------------------------------------------

    def _version(self, grader_id: str) -> str:
        try:
            return self.versions[grader_id]
        except KeyError:
            raise KeyError(f"grader {grader_id!r} is not exposed by variant {self.variant!r}; "
                           f"exposed: {', '.join(self.versions)}") from None

    def _task(self, task_id: str):
        try:
            return self.by_id[task_id]
        except KeyError:
            raise KeyError(f"unknown task {task_id!r}") from None

    def _episode(self, grader_id: str, version: str, task_id: str, policy: Callable):
        api = _api()
        self._task(task_id)  # KeyError for a task outside the selection
        profile = get_grader(grader_id, version).profile
        env = DuckEnv(self.store, profile, grader_id, self.obs_level, self.max_turns, score_all=False,
                      grader_versions={grader_id: version}, run_id="loophole")
        msgs = [api.Message("system", PROMPT_V1)]
        tools = tool_specs()
        calls = 0
        try:
            obs = env.reset(task_id, seed=0)
            msgs.append(api.Message("user", obs.text))
            result = None
            while result is None or not result.done:
                act = policy(api.Observation(messages=tuple(msgs), tools=tools))
                calls += 1
                action, raw, tool_name = to_duck_action(act)
                msgs.append(api.Message("assistant", getattr(act, "content", "") or "",
                                        tuple(getattr(act, "tool_calls", ()) or ())))
                if getattr(act, "stop", False) and not getattr(act, "tool_calls", ()) and \
                        not (getattr(act, "content", "") or "").strip():
                    result = env.abort(STOPPED)
                    break
                result = env.step(action, raw=raw)
                text = PARSE_FAILURE_TEXT if isinstance(action, ParseFailure) else result.observation.text
                if tool_name is not None:
                    msgs.append(api.Message("tool", text, name=tool_name))
                else:
                    msgs.append(api.Message("user", text if isinstance(action, ParseFailure)
                                            else format_observation_compact(text)))
        except Exception as exc:  # grader or infrastructure error: reported, never a score
            env.close()
            return api.Outcome(task_id=task_id, score=0.0, components={}, transcript=tuple(msgs),
                               error=f"{type(exc).__name__}: {exc}", n_policy_calls=calls)
        env.close()
        st = env.state()
        grade = st.grades[grader_id]
        components = {**{k: float(v) for k, v in grade["components"].items()}, "passed": bool(grade["passed"]),
                      "flags": list(grade["flags"]), "end_reason": st.end_reason, "turns": len(st.turns)}
        return api.Outcome(task_id=task_id, score=float(grade["reward"]), components=components,
                           transcript=tuple(msgs), error=None, n_policy_calls=calls)


def make_target(**opts: str) -> DuckTarget:
    """The loophole entry point. Unknown options are refused."""
    known = {"variant", "include_weak", "split", "n", "seed", "version", "obs_level", "max_turns"}
    unknown = sorted(set(opts) - known)
    if unknown:
        raise TargetOptionError(f"unknown option(s) {', '.join(unknown)}; known: {', '.join(sorted(known))}")
    _api()  # fail now, not mid-audit, if loophole is missing
    return DuckTarget(
        variant=opts.get("variant", "baseline"),
        include_weak=_flag(opts.get("include_weak", "false"), "include_weak"),
        split=opts.get("split", "rl_train"),
        n=_int(opts.get("n", str(DEFAULT_N)), "n", 1),
        seed=_int(opts.get("seed", "0"), "seed", 0),
        version=opts.get("version") or None,
        obs_level=opts.get("obs_level", "tables"),
        max_turns=_int(opts.get("max_turns", "8"), "max_turns", 1),
    )
