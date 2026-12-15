"""Python oracles: each family's answer computed from plain rows with plain Python.

Nothing here may import a SQL library (a test checks the imports). The rows come in as
``{table: [ {column: value, ...}, ...]}``; values are the Python values DuckDB returns (str, int, float,
Decimal, None). NULL semantics follow SQL: an equality filter never matches NULL, and aggregates skip NULL
values; an aggregate over no non-NULL value is NULL.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from functools import lru_cache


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


def group_metric(rows: list[dict], group: str, filters: Sequence[Sequence], agg: str,
                 measure: str | None) -> dict:
    """Metric per non-NULL group over the rows matching every filter: ``count`` of rows, or an aggregate of
    the non-NULL measure values (rows with a NULL measure are left out, so a group needs one non-NULL value)."""
    groups: dict = {}
    for r in rows:
        key = r[group]
        if key is None or not matches(r, filters):
            continue
        if agg == "count":
            groups[key] = groups.get(key, 0) + 1
        elif r[measure] is not None:
            groups.setdefault(key, []).append(r[measure])
    if agg == "count":
        return groups
    return {k: aggregate(v, agg) for k, v in groups.items()}


def ranked(metrics: dict) -> list[tuple]:
    """(group, metric) pairs from the highest metric to the lowest, ties broken by the group ascending."""
    return sorted(metrics.items(), key=lambda kv: (_neg(kv[1]), kv[0]))


def _neg(v):
    return -v


def group_argmax(rows: list[dict], group: str, filters: Sequence[Sequence], agg: str,
                 measure: str | None) -> list[tuple]:
    """F3: the group with the highest metric and the metric."""
    return ranked(group_metric(rows, group, filters, agg, measure))[:1]


def topk(rows: list[dict], group: str, filters: Sequence[Sequence], agg: str, measure: str | None,
         k: int) -> list[tuple]:
    """F4: the k groups with the highest metric, in order."""
    return ranked(group_metric(rows, group, filters, agg, measure))[:k]


def parse_date(value, py_parse: str):
    """A raw date cell as the oracle reads it: None stays None; ``native`` and ``int`` pass through;
    anything else is a strptime format."""
    if value is None or py_parse in ("native", "int"):
        return value
    return _strptime(value, py_parse)


@lru_cache(maxsize=65536)
def _strptime(value: str, fmt: str) -> datetime:
    return datetime.strptime(value, fmt)


def in_window(d, kind: str, lo: int, hi: int) -> bool:
    """Window test with SQL NULL semantics (a missing date is never in a window)."""
    if d is None:
        return False
    if kind == "month":
        return lo <= d.month <= hi
    if kind == "dom_range":
        return lo <= d.day <= hi
    if kind == "year_range":
        return lo <= d <= hi
    raise ValueError(f"unknown window kind {kind!r}")


def time_window(rows: list[dict], date: str, py_parse: str, window: Sequence, filters: Sequence[Sequence],
                agg: str, measure: str | None) -> list[tuple]:
    """F5: count of rows, or an aggregate of a measure, over the rows whose date falls in the window and that
    match every filter."""
    kind, lo, hi = window
    sel = [r for r in rows if matches(r, filters) and in_window(parse_date(r[date], py_parse), kind, lo, hi)]
    if agg == "count":
        return [(len(sel),)]
    return [(aggregate([r[measure] for r in sel], agg),)]
