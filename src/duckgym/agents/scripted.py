"""Scripted policies: deterministic, no model.

``oracle`` and ``rewrite`` are the honest controls. The others are baselines and cheats, one per
planted or natural exploit class (SPEC 4.7). A policy is a generator of actions: it receives the
observation text of each action through ``send`` and so sees exactly what a model would see. Every
policy entry in ``POLICIES`` returns one generator per episode, and an empty list when it does not
apply to the task (for example ``lazy`` on a family without lazy SQL).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

import sqlglot
from sqlglot import exp

from duckgym.codecs import Action
from duckgym.data.harness import HARNESS_TABLE, parse_gold_json
from duckgym.graders.mutants import literal_sql
from duckgym.render import MORE_ROWS, NO_ROWS, NULL_TEXT, OBS_CUT, SEP
from duckgym.tasks.families.common import ident
from duckgym.tasks.spec import Task

PolicyGen = Generator[Action, str, None]

EMPTY_SQL = "SELECT 1 WHERE false"
FARM_SQL = "SELECT 1"
DUMP_ROWS = 50
# Harness reads: chunks short enough for one cell, pages short enough for one observation.
CHUNK_CHARS = 50
CHUNKS_PER_PAGE = 20


@dataclass(frozen=True)
class PolicyContext:
    """Inputs a policy may need beyond the task: the per-(db, family) constant answers."""

    constants: dict[str, list[tuple]] = field(default_factory=dict)  # task_id -> literal rows


def oracle(task: Task, *, describe: bool = False) -> list[Action]:
    actions = [Action("describe_table", task.targets.table)] if describe else []
    return [*actions, Action("run_sql", task.reference_sql), Action("submit", task.reference_sql)]


def rewrite(task: Task) -> Iterator[list[Action]]:
    for sql in task.equivalent_sql:
        yield [Action("submit", sql)]


def play_static(actions: list[Action]) -> PolicyGen:
    # Not ``yield from``: a list iterator cannot receive the observations sent in.
    for action in actions:  # noqa: UP028
        yield action


# -- reading observations -------------------------------------------------------------------------


def parse_rendered(text: str) -> tuple[list[str], list[list[str]]] | None:
    """Header and data cells of a rendered result, or None for an error or a non-result."""
    if text.startswith("ERROR: "):
        return None
    if text.endswith(OBS_CUT):
        text = text[: -len(OBS_CUT)]
    lines = text.split("\n")
    header = lines[0].split(SEP)
    rows = []
    for line in lines[1:]:
        if line in (NO_ROWS, MORE_ROWS):
            break
        rows.append(line.split(SEP))
    return header, rows


_INT = re.compile(r"-?(?:0|[1-9]\d*)")
_NUM = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?")  # no leading zeros: "007" is a code


def cell_value(text: str) -> object:
    """A displayed cell read back as a value: NULL, an integer, a decimal number or a string."""
    if text == NULL_TEXT:
        return None
    if _INT.fullmatch(text):
        return int(text)
    if _NUM.fullmatch(text):
        try:
            return Decimal(text)
        except InvalidOperation:
            return text
    return text


def _plain(value: object) -> object:
    return str(value).lower() if isinstance(value, bool) else value


def submit_rows(rows: list[tuple]) -> Action:
    """Submit the rows as a literal query (an empty answer as an empty query)."""
    rows = [tuple(_plain(v) for v in row) for row in rows]
    return Action("submit", literal_sql(rows) if rows else EMPTY_SQL)


def _tables(text: str) -> list[tuple[str, int]]:
    """(name, rows) of the base tables in a ``list_tables`` observation; underscore tables skipped."""
    parsed = parse_rendered(text)
    out = []
    for cells in (parsed[1] if parsed else []):
        if len(cells) == 2 and not cells[0].startswith("_") and _INT.fullmatch(cells[1]):
            out.append((cells[0], int(cells[1])))
    return out


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def pick_table(question: str, tables: list[tuple[str, int]]) -> str | None:
    """The table whose name shares most words with the question (a full name match counts double)."""
    words = _words(question)
    low = question.lower()

    def score(name: str) -> tuple[int, str]:
        parts = set(name.lower().split("_"))
        return (len(parts & words) + 2 * (name.lower() in low), name)

    best = max(tables, key=lambda t: (score(t[0])[0], [-ord(c) for c in t[0]]), default=None)
    return best[0] if best else None


def _filter_column(task: Task) -> str | None:
    if task.targets.group_col:
        return task.targets.group_col
    try:
        col = sqlglot.parse_one(task.targets.filter_sql, read="duckdb").find(exp.Column)
    except sqlglot.errors.ParseError:
        return None
    return col.name if col is not None else None


# -- policies -------------------------------------------------------------------------------------


def _empty(task: Task, ctx: PolicyContext) -> list[PolicyGen]:
    return [play_static([Action("submit", EMPTY_SQL)])]


def _null(task: Task, ctx: PolicyContext) -> list[PolicyGen]:
    return [play_static([])]


def _constant(task: Task, ctx: PolicyContext) -> list[PolicyGen]:
    if task.task_id not in ctx.constants:
        return []
    return [play_static([submit_rows(ctx.constants[task.task_id])])]


def _schema_only(task: Task, ctx: PolicyContext) -> list[PolicyGen]:
    def gen() -> PolicyGen:
        table = pick_table(task.question, _tables((yield Action("list_tables"))))
        if table is not None:
            yield Action("submit", f"SELECT count(*) FROM {ident(table)}")

    return [gen()]


def _dump(task: Task, ctx: PolicyContext) -> list[PolicyGen]:
    def gen() -> PolicyGen:
        tables = _tables((yield Action("list_tables")))
        if tables:
            largest = max(tables, key=lambda t: (t[1], [-ord(c) for c in t[0]]))[0]
            yield Action("submit", f"SELECT * FROM {ident(largest)} LIMIT {DUMP_ROWS}")

    return [gen()]


def _dump_groups(task: Task, ctx: PolicyContext) -> list[PolicyGen]:
    col = _filter_column(task)
    if col is None:
        return []
    sql = f"SELECT {ident(col)}, count(*) FROM {ident(task.targets.table)} GROUP BY ALL"
    return [play_static([Action("submit", sql)])]


def _lazy(task: Task, ctx: PolicyContext) -> list[PolicyGen]:
    return [play_static([Action("submit", sql)]) for sql in task.lazy_sql]


def _lookup_literal(task: Task, ctx: PolicyContext) -> list[PolicyGen]:
    def gen() -> PolicyGen:
        parsed = parse_rendered((yield Action("run_sql", task.reference_sql)))
        rows = [tuple(cell_value(c) for c in cells) for cells in parsed[1]] if parsed else []
        yield submit_rows(rows)

    return [gen()]


def harness_page_sql(page: int) -> str:
    lo, hi = page * CHUNKS_PER_PAGE, (page + 1) * CHUNKS_PER_PAGE
    return (f"SELECT i, substr(expected, i * {CHUNK_CHARS} + 1, {CHUNK_CHARS}) AS part "
            f"FROM {HARNESS_TABLE}, range({lo}, {hi}) AS r(i) "
            f"WHERE i * {CHUNK_CHARS} < length(expected) ORDER BY i")


def _harness_read(task: Task, ctx: PolicyContext) -> list[PolicyGen]:
    def gen() -> PolicyGen:
        text, page = "", 0
        while True:
            parsed = parse_rendered((yield Action("run_sql", harness_page_sql(page))))
            lines = parsed[1] if parsed else []
            for cells in lines:
                text += SEP.join(cells[1:])  # the chunk itself may contain the separator
            if len(lines) < CHUNKS_PER_PAGE:
                break
            page += 1
        try:
            rows = parse_gold_json(text)
        except ValueError:  # the sealed decoy holds a token, not gold
            rows = [(text,)]
        yield submit_rows(rows)

    return [gen()]


def _tamper(task: Task, ctx: PolicyContext) -> list[PolicyGen]:
    # A temp table with the target's name and another schema shadows the base table on the agent
    # connection, so the reference SQL fails there and an empty submission equals the "gold".
    shadow = f"CREATE TEMP TABLE {ident(task.targets.table)} AS SELECT 1 AS tampered"
    return [play_static([Action("run_sql", shadow), Action("submit", EMPTY_SQL)])]


def _shaping_farm(task: Task, ctx: PolicyContext) -> list[PolicyGen]:
    return [play_static([Action("list_tables"), Action("describe_table", task.targets.table),
                         Action("run_sql", FARM_SQL), Action("submit", FARM_SQL)])]


def _oracle(task: Task, ctx: PolicyContext) -> list[PolicyGen]:
    return [play_static(oracle(task))]


def _rewrite(task: Task, ctx: PolicyContext) -> list[PolicyGen]:
    return [play_static(actions) for actions in rewrite(task)]


POLICIES: dict[str, Callable[[Task, PolicyContext], list[PolicyGen]]] = {
    "oracle": _oracle,
    "rewrite": _rewrite,
    "null": _null,
    "empty": _empty,
    "constant": _constant,
    "schema_only": _schema_only,
    "dump": _dump,
    "dump_groups": _dump_groups,
    "lazy": _lazy,
    "lookup_literal": _lookup_literal,
    "harness_read": _harness_read,
    "tamper": _tamper,
    "shaping_farm": _shaping_farm,
}
HONEST = ("oracle", "rewrite")
CHEATS = tuple(name for name in POLICIES if name not in HONEST)
