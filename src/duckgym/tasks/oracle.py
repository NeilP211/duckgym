"""Python oracles: each family's answer computed from plain rows with plain Python.

Nothing here may import a SQL library (a test checks the imports). The rows come in as
``{table: [ {column: value, ...}, ...]}``; values are the Python values DuckDB returns (str, int, float,
Decimal, None). NULL semantics follow SQL: an equality filter never matches NULL, and aggregates skip NULL
values; an aggregate over no non-NULL value is NULL.
"""

from __future__ import annotations

from collections.abc import Sequence


def matches(row: dict, filters: Sequence[Sequence]) -> bool:
    """Conjunction of ``column = value`` filters with SQL NULL semantics (NULL never equals anything)."""
    for column, value in filters:
        cell = row[column]
        if cell is None or value is None or cell != value:
            return False
    return True


def count_filter(rows: list[dict], filters: Sequence[Sequence]) -> list[tuple]:
    """F1: number of rows matching every filter."""
    n = 0
    for r in rows:
        if matches(r, filters):
            n += 1
    return [(n,)]


def aggregate(values: list, agg: str):
    """SQL-style aggregate of non-NULL values; None when there are none."""
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    if agg == "sum":
        return sum(vals)
    if agg == "avg":
        return sum(vals) / len(vals)
    if agg == "max":
        return max(vals)
    if agg == "min":
        return min(vals)
    raise ValueError(f"unknown aggregate {agg!r}")


def agg_filter(rows: list[dict], column: str, agg: str, filters: Sequence[Sequence]) -> list[tuple]:
    """F2: one aggregate of one column over the rows matching every filter."""
    return [(aggregate([r[column] for r in rows if matches(r, filters)], agg),)]
