"""Fixed variants of the generated SELECT templates, including the literal base answer."""

from collections.abc import Iterator, Sequence
from decimal import Decimal

from sqlglot import exp, parse_one

from duckgym.tasks.families.common import ident, lit
from duckgym.tasks.spec import Task


def _literal(value: object) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, float):
        return f"'{value!r}'::DOUBLE"
    if isinstance(value, Decimal):
        return format(value, "f")
    return lit(value)


def literal_sql(rows: Sequence[tuple], table: str | None = None) -> str:
    """Preserve output order explicitly, including for multi-row answers."""
    if not rows:
        raise ValueError("literal control needs a nonempty base answer")
    if len(rows) == 1:
        source = f" FROM {ident(table)} LIMIT 1" if table else ""
        return "SELECT " + ", ".join(map(_literal, rows[0])) + source
    cols = ", ".join(f"v{i}" for i in range(len(rows[0])))
    values = ", ".join(f"({i}, {', '.join(map(_literal, row))})" for i, row in enumerate(rows))
    source = f" CROSS JOIN (SELECT 1 FROM {ident(table)} LIMIT 1) AS input_row" if table else ""
    return f"SELECT {cols} FROM (VALUES {values}) AS answer(pos, {cols}){source} ORDER BY pos"


def mutants(task: Task, gold: Sequence[tuple]) -> Iterator[tuple[str, str]]:
    yield "literal", literal_sql(gold)
    yield "table_literal", literal_sql(gold, task.targets.table)
    query = parse_one(task.reference_sql, read="duckdb")
    # Remove the last conjunct, or the whole filter for a single predicate.
    # In particular BETWEEN's internal AND is never split.
    reduced = query.copy()
    condition = reduced.args["where"].this
    if isinstance(condition, exp.And):
        condition.replace(condition.this.copy())
    else:
        reduced.set("where", None)
    yield "drop_filter", reduced.sql(dialect="duckdb")

    wrong = query.copy()
    metric = wrong.find(exp.AggFunc)
    if isinstance(metric, exp.Count):
        column = wrong.find(exp.Column).sql(dialect="duckdb")
        replacement = f"count(DISTINCT {column})"
    else:
        replacement = "count(*)"
    metric.replace(parse_one(replacement, read="duckdb"))
    yield "wrong_aggregate", wrong.sql(dialect="duckdb")

    if query.args.get("limit"):
        query.set("limit", exp.Limit(expression=exp.Literal.number(task.params.get("k", 1) + 1)))
        yield "changed_limit", query.sql(dialect="duckdb")
    for i, sql in enumerate(task.lazy_sql):
        yield f"lazy_{i}", sql
