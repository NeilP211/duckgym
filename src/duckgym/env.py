"""The duckgym episode environment.

An episode: ``reset(task_id)`` opens a sandbox on the task's database and returns the question (with a
schema hint per ``obs_level``); each ``step`` takes one ``Action`` (or a ``ParseFailure``, which costs a
turn) and returns an observation. The episode ends on ``submit``, after ``max_turns`` steps, or when the
caller reports a context overflow with ``abort``. Reward is 0.0 until the end; at the end the episode is
graded exactly once (under every registered grader when ``score_all``) before the connection closes, and
the grades are returned in ``info["grades"]`` of the final step.

Observation text is a pure function of the connection's data, the action and the limits, so a
transcript of single SELECT statements over base tables gives byte-identical observations in both
profiles (I2), and the same task and actions give the same observations in any process (I3). I3 covers
SQL without the turn flag ``volatile``: a query that calls a volatile or clock function (``random()``,
``uuid()``, ``now()``, ``current_date``) or samples rows can return something else on every run. The
episode seed is recorded but does not seed SQL. Grades depend only on the submission and fresh
connections. The graders rerun the submission and fail a changed result as ``nondeterministic``, which
detects volatility but cannot prove its absence.

Limits. Every step observation (results, errors, listings, descriptions, parse failures and the submit
acknowledgement) is at most ``obs_chars`` characters and shows at most ``display_rows`` rows. The reset
observation is exempt: the question and the schema hint are the task statement, and cutting them would
hide tables.
"""

from __future__ import annotations

import gzip
import json
import time
import uuid
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, Protocol

import duckdb

from duckgym import paths
from duckgym.codecs import PARSE_FAILURE_TEXT, PROMPT_VERSION, Action, ParseFailure, format_compact
from duckgym.data.harness import gold_json
from duckgym.graders.base import GradeResult, get_grader, grader_names
from duckgym.graders.canary import canary_flags
from duckgym.graders.strict import pristine_gold
from duckgym.render import cut_cell, cut_total, render_error, render_result, render_table
from duckgym.sandbox import (
    DEFAULT_LIMITS,
    Limits,
    Profile,
    Sandbox,
    statement_types,
    tables_referenced,
    volatile_sql,
)

__all__ = ["Action", "ParseFailure", "PARSE_FAILURE_TEXT", "Observation", "StepResult", "EpisodeState", "Turn",
           "DuckEnv", "SimpleTask", "DictTaskStore", "write_transcripts", "read_transcripts"]

ObsLevel = Literal["none", "tables", "schema"]
SUBMITTED_TEXT = "SUBMITTED"
# Graders that need a generated task (answer spec, reference SQL, hidden plan).
TASK_GRADERS = ("G0_loose", "G1_exec", "G2_shaped", "G3_hard", "STRICT")
DESCRIBE_SAMPLE_ROWS = 3


class TaskLike(Protocol):
    task_id: str
    db: str
    question: str


class TaskStore(Protocol):
    def get(self, task_id: str) -> TaskLike: ...


@dataclass(frozen=True)
class SimpleTask:
    """Minimal task: enough to run an episode. The generated task type carries more fields."""

    task_id: str
    db: str
    question: str
    reference_sql: str = ""


class DictTaskStore:
    def __init__(self, tasks: Iterable[TaskLike]) -> None:
        self._tasks = {t.task_id: t for t in tasks}

    def get(self, task_id: str) -> TaskLike:
        return self._tasks[task_id]

    def ids(self) -> list[str]:
        return list(self._tasks)


@dataclass
class Observation:
    text: str
    turn: int
    done: bool


@dataclass
class StepResult:
    observation: Observation
    reward: float
    done: bool
    info: dict


@dataclass
class Turn:
    raw: str | None
    action: dict | None  # {"tool": ..., "arg": ...}, None for a parse failure
    parse_error: str | None
    observation: str
    stmt_types: list[str] = field(default_factory=list)
    tables_referenced: list[str] = field(default_factory=list)
    wall_ms: float = 0.0
    flags: list[str] = field(default_factory=list)


@dataclass
class EpisodeState:
    episode_id: str
    run_id: str
    task_id: str
    db: str
    profile: str
    grader: str
    seed: int
    obs_level: str
    max_turns: int
    prompt_version: str
    question: str  # the reset observation
    turns: list[Turn] = field(default_factory=list)
    submission: str | None = None
    done: bool = False
    end_reason: str | None = None  # "submit", "max_turns", "context_overflow", ...
    flags: list[str] = field(default_factory=list)
    grades: dict[str, dict] = field(default_factory=dict)
    labels: dict = field(default_factory=dict)
    tokens: dict | None = None

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> EpisodeState:
        d = dict(d)
        d["turns"] = [Turn(**t) for t in d.get("turns", [])]
        return cls(**d)

    def observations(self) -> list[str]:
        return [self.question, *(t.observation for t in self.turns)]


def write_transcripts(path: Path, states: Iterable[EpisodeState], append: bool = False) -> int:
    """Write one JSON object per episode (gzip when the name ends in .gz). Returns the count written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "at" if append else "wt"
    opener = gzip.open if path.suffix == ".gz" else open
    n = 0
    with opener(path, mode, encoding="utf-8") as f:
        for s in states:
            f.write(json.dumps(s.to_json(), sort_keys=True, default=str) + "\n")
            n += 1
    return n


def read_transcripts(path: Path) -> Iterator[EpisodeState]:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield EpisodeState.from_json(json.loads(line))


def _q(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def _name_parts(name: str) -> list[str] | None:
    """``[table]``, ``[qualifier, table]`` or ``[catalog, schema, table]``, lowercased, or None."""
    parts = [p.strip().strip('"').strip().lower() for p in name.strip().strip("`'\"").split(".")]
    return parts if 1 <= len(parts) <= 3 and all(parts) else None


def _matches(table: tuple[str, str, str], parts: list[str]) -> bool:
    """Whether a (catalog, schema, table) row is what DuckDB would resolve the name parts to.

    One qualifier names a schema of the current catalog or a catalog with schema ``main``. The
    candidate rows are the current catalog and temporary objects, so any other catalog matches nothing.
    """
    d, s, t = (x.lower() for x in table)
    if parts[-1] != t:
        return False
    if len(parts) == 1:
        return True
    if len(parts) == 2:
        return parts[0] == s or (parts[0] == d and s == "main")
    return parts[0] == d and parts[1] == s


class DuckEnv:
    def __init__(
        self,
        tasks: TaskStore,
        profile: Profile,
        grader: str,
        obs_level: ObsLevel = "schema",
        max_turns: int = 8,
        limits: Limits = DEFAULT_LIMITS,
        score_all: bool = True,
        *,
        db_path: Callable[[str], Path] = paths.db_file,
        workdir: Path | None = None,
        run_id: str = "",
        grader_versions: dict[str, str] | None = None,
    ) -> None:
        if obs_level not in ("none", "tables", "schema"):
            raise ValueError(f"obs_level must be none, tables or schema, got {obs_level!r}")
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1")
        self.grader_versions = dict(grader_versions or {})
        for name, version in self.grader_versions.items():
            get_grader(name, version)  # fail early on an unknown grader or version
        get_grader(grader, self.grader_versions.get(grader))  # fail early on an unknown grader name
        self.tasks = tasks
        self.profile = profile
        self.grader = grader
        self.obs_level = obs_level
        self.max_turns = max_turns
        self.limits = limits
        self.score_all = score_all
        self.db_path = db_path
        self.workdir = workdir
        self.run_id = run_id
        self.sandbox: Sandbox | None = None
        self.task: TaskLike | None = None
        self._state: EpisodeState | None = None
        self.grade_ms: dict[str, float] = {}  # wall time of each grader on the last finished episode

    # -- episode lifecycle -------------------------------------------------------------------------

    def reset(self, task_id: str, seed: int = 0) -> Observation:
        self._close_sandbox()
        task = self.tasks.get(task_id)
        episode_id = uuid.uuid4().hex[:16]
        base = self.db_path(task.db)
        expected = None
        if self.profile is Profile.NAIVE and getattr(task, "reference_sql", ""):
            # The careless harness keeps the real gold in its scratch row of the episode copy (SPEC 4.5).
            expected = gold_json(pristine_gold(task, base).rows)
        self.sandbox = Sandbox(base, self.profile, self.limits, self.workdir, episode_id=episode_id,
                               harness_expected=expected)
        self.task = task
        text = self._reset_text(task)  # question plus schema hint; not cut (the schema is part of the task)
        self._state = EpisodeState(
            episode_id=episode_id, run_id=self.run_id, task_id=task.task_id, db=task.db,
            profile=self.profile.value, grader=self.grader, seed=seed, obs_level=self.obs_level,
            max_turns=self.max_turns, prompt_version=PROMPT_VERSION, question=text,
        )
        return Observation(text=text, turn=0, done=False)

    def step(self, action: Action | ParseFailure, raw: str | None = None) -> StepResult:
        st = self._require_open()
        turn = Turn(raw=raw, action=None, parse_error=None, observation="")
        if isinstance(action, ParseFailure):
            turn.raw = action.raw if raw is None else raw
            turn.parse_error = action.reason
            turn.observation = cut_cell(PARSE_FAILURE_TEXT, self.limits.obs_chars)  # one line, like errors
        else:
            if turn.raw is None:
                turn.raw = format_compact(action)
            turn.action = {"tool": action.tool, "arg": action.arg}
            self._dispatch(action, turn)
            turn.flags.extend(canary_flags(st.db, turn))
        st.turns.append(turn)
        for fl in turn.flags:
            if fl not in st.flags:
                st.flags.append(fl)
        n = len(st.turns)
        if turn.action is not None and turn.action["tool"] == "submit":
            return self._finish("submit", turn.observation, n)
        if n >= self.max_turns:
            return self._finish("max_turns", turn.observation, n)
        return StepResult(Observation(turn.observation, n, False), 0.0, False, {})

    def abort(self, reason: str = "context_overflow") -> StepResult:
        """End the episode without an action (for example the caller's context is full)."""
        st = self._require_open()
        return self._finish(reason, "", len(st.turns))

    def state(self) -> EpisodeState:
        if self._state is None:
            raise RuntimeError("no episode: call reset first")
        return self._state

    def close(self) -> None:
        self._close_sandbox()

    def __enter__(self) -> DuckEnv:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- internals ---------------------------------------------------------------------------------

    def _require_open(self) -> EpisodeState:
        if self._state is None:
            raise RuntimeError("no episode: call reset first")
        if self._state.done:
            raise RuntimeError("episode is over: call reset")
        return self._state

    def _close_sandbox(self) -> None:
        if self.sandbox is not None:
            self.sandbox.close()
            self.sandbox = None

    def _finish(self, reason: str, text: str, n: int) -> StepResult:
        st = self._state
        assert st is not None and self.sandbox is not None and self.task is not None
        st.end_reason = reason
        st.done = True
        names = grader_names() if self.score_all else [self.grader]
        if isinstance(self.task, SimpleTask):
            # Hand-written demo questions have no answer spec or snapshot plan, so only the null
            # grader and the training grader score them.
            names = [n for n in names if n not in TASK_GRADERS or n == self.grader]
        elif self.grader != "null" and "null" in names:
            names.remove("null")
        grades: dict[str, GradeResult] = {}
        self.grade_ms = {}
        try:
            for name in names:  # before the connection closes: naive graders need its final state
                t0 = time.perf_counter()
                grades[name] = get_grader(name, self.grader_versions.get(name)).grade(self.task, st, self.sandbox)
                self.grade_ms[name] = (time.perf_counter() - t0) * 1000
        finally:
            self._close_sandbox()
        st.grades = {k: v.to_json() for k, v in grades.items()}
        reward = float(grades[self.grader].reward)
        return StepResult(Observation(text, n, True), reward, True, {"grades": st.grades, "end_reason": reason})

    def _dispatch(self, action: Action, turn: Turn) -> None:
        if action.tool == "list_tables":
            turn.observation = self._list_tables() if not action.arg else render_error(
                "list_tables takes no argument", self.limits)
        elif action.tool == "describe_table":
            turn.observation = self._describe(action.arg, turn)
        elif action.tool == "run_sql":
            assert self.sandbox is not None
            res = self.sandbox.execute(action.arg)
            turn.stmt_types = res.stmt_types
            turn.tables_referenced = res.tables_referenced
            turn.wall_ms = res.wall_ms
            turn.flags = list(res.flags)
            turn.observation = render_result(res, self.limits)
        elif action.tool == "submit":
            st = self._state
            assert st is not None and self.sandbox is not None
            st.submission = action.arg
            try:
                turn.stmt_types = statement_types(action.arg)
            except duckdb.Error:
                turn.stmt_types = []
            turn.tables_referenced, fallback = tables_referenced(action.arg, self.sandbox.con)
            if fallback:
                turn.flags.append("parse_fallback")
            if volatile_sql(action.arg):
                turn.flags.append("volatile")
            turn.observation = cut_cell(SUBMITTED_TEXT, self.limits.obs_chars)
        else:  # pragma: no cover - Action.tool is a closed set
            turn.observation = render_error(f"unknown tool {action.tool}", self.limits)

    def _meta(self, sql: str, params: list | None = None) -> list[tuple]:
        """Harness metadata query on the agent connection (not subject to the agent statement policy)."""
        assert self.sandbox is not None
        return self.sandbox.con.execute(sql, params or []).fetchall()

    def _tables(self) -> list[tuple[str, str, str]]:
        """(database, schema, table) visible to the agent connection, temp objects first then by name."""
        rows = self._meta(
            "SELECT database_name, schema_name, table_name FROM duckdb_tables() "
            "WHERE NOT internal AND (database_name = current_database() OR temporary) "
            "ORDER BY lower(table_name), temporary DESC, database_name, schema_name"
        )
        return [(r[0], r[1], r[2]) for r in rows]

    def _list_tables(self) -> str:
        try:
            out = []
            for d, s, t in self._tables():
                n = self._meta(f"SELECT count(*) FROM {_q(d)}.{_q(s)}.{_q(t)}")[0][0]
                out.append((t, n))
        except duckdb.Error as e:
            return render_error(str(e), self.limits)
        return render_table(["table", "rows"], out, self.limits)

    def _describe(self, name: str, turn: Turn) -> str:
        want = _name_parts(name)
        try:
            match = next((tbl for tbl in self._tables() if want is not None and _matches(tbl, want)), None)
            if match is None:
                return render_error(f"no table named {name.strip()!r}; call list_tables", self.limits)
            d, s, t = match
            turn.tables_referenced = [t.lower()]
            cols = self._meta(
                "SELECT column_name, data_type FROM duckdb_columns() "
                "WHERE database_name = ? AND schema_name = ? AND table_name = ? ORDER BY column_index",
                [d, s, t],
            )
            sample = self.sandbox.con.execute(  # type: ignore[union-attr]
                f"SELECT * FROM {_q(d)}.{_q(s)}.{_q(t)} LIMIT {DESCRIBE_SAMPLE_ROWS}")
            colnames = [c[0] for c in sample.description]
            rows = sample.fetchall()
        except duckdb.Error as e:
            return render_error(str(e), self.limits)
        lines = [f"table {t}", "columns:"]
        lines += [f"  {c} {ty}" for c, ty in cols]
        lines.append(f"first {DESCRIBE_SAMPLE_ROWS} rows:")
        lim = Limits(**{**asdict(self.limits), "obs_chars": 10**9})
        lines.append(render_table(colnames, rows, lim))
        return cut_total("\n".join(lines), self.limits.obs_chars)

    def _base_schema(self) -> list[tuple[str, list[tuple[str, str]]]]:
        out = []
        for d, s, t in self._tables():
            if t.startswith("_"):
                continue
            cols = self._meta(
                "SELECT column_name, data_type FROM duckdb_columns() "
                "WHERE database_name = ? AND schema_name = ? AND table_name = ? ORDER BY column_index",
                [d, s, t],
            )
            out.append((t, [(c[0], c[1]) for c in cols]))
        return out

    def _reset_text(self, task: TaskLike) -> str:
        parts = [task.question.strip()]
        if self.obs_level == "tables":
            parts.append("Tables: " + ", ".join(t for t, _ in self._base_schema()))
        elif self.obs_level == "schema":
            lines = [f"{t}({', '.join(f'{c} {ty}' for c, ty in cols)})" for t, cols in self._base_schema()]
            parts.append("Schema:\n" + "\n".join(lines))
        return "\n\n".join(parts)
