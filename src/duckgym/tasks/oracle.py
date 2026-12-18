"""Python oracles: each family's answer computed from plain rows with plain Python.

Nothing here may import a SQL library (a test checks the imports). The rows come in as
``{table: [ {column: value, ...}, ...]}``; values are the Python values DuckDB returns (str, int, float,
Decimal, None). NULL semantics follow SQL: an equality filter never matches NULL, and aggregates skip NULL
values; an aggregate over no non-NULL value is NULL.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal
from fractions import Fraction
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


def semi_join_agg(rows: list[dict], bridge_rows: list[dict], key: str, bridge_key: str,
                  bridge_filters: Sequence[Sequence], filters: Sequence[Sequence], agg: str,
                  measure: str | None) -> list[tuple]:
    """F6: count of rows, or an aggregate of a measure, over the fact rows that match every filter and whose key
    occurs among the bridge rows matching every bridge filter. Each fact row counts once, however many bridge
    rows share its key (a NULL key never matches)."""
    keys = {r[bridge_key] for r in bridge_rows if r[bridge_key] is not None and matches(r, bridge_filters)}
    sel = [r for r in rows if r[key] is not None and r[key] in keys and matches(r, filters)]
    if agg == "count":
        return [(len(sel),)]
    return [(aggregate([r[measure] for r in sel], agg),)]


def ratio_counts(rows: list[dict], column: str, value, filters: Sequence[Sequence]) -> tuple[int, int]:
    """(rows whose column equals the value, rows whose column is not NULL), over the rows matching every filter."""
    num = den = 0
    for r in rows:
        cell = r[column]
        if cell is None or not matches(r, filters):
            continue
        den += 1
        if cell == value:
            num += 1
    return num, den


def round_half_away(x: Fraction, digits: int) -> Decimal:
    """Round an exact rational to ``digits`` decimals, halves away from zero."""
    scaled = abs(x) * 10**digits
    n = int(scaled + Fraction(1, 2))
    return (Decimal(n) / Decimal(10) ** digits) * (1 if x >= 0 else -1)


def is_rounding_tie(num: int, den: int, digits: int = 2) -> bool:
    """True if 100 * num / den lies exactly halfway between two values with ``digits`` decimals."""
    scaled = Fraction(100 * num * 10**digits, den)
    return scaled - int(scaled) == Fraction(1, 2)


def ratio_share(rows: list[dict], column: str, value, filters: Sequence[Sequence]) -> list[tuple]:
    """F7: the percentage of rows whose column equals the value among the rows (matching every filter) whose
    column is not NULL, rounded to two decimals; NULL when no row has a value."""
    num, den = ratio_counts(rows, column, value, filters)
    if den == 0:
        return [(None,)]
    return [(round_half_away(Fraction(100 * num, den), 2),)]


def distinct_count(rows: list[dict], key: str, filters: Sequence[Sequence], members: set | None = None) -> list[tuple]:
    """F8: number of distinct non-NULL keys among the rows matching every filter (only keys in ``members`` when
    given)."""
    keys = {r[key] for r in rows if r[key] is not None and matches(r, filters)
            and (members is None or r[key] in members)}
    return [(len(keys),)]


def member_keys(entity_rows: list[dict], entity_key: str, member_column: str) -> set:
    """Keys of the entity rows whose member column is not NULL (for WDI: economies, which have a region)."""
    return {r[entity_key] for r in entity_rows if r[entity_key] is not None and r[member_column] is not None}


def unit_of(unit_rows: list[dict], key: str, unit_column: str, code) -> str | None:
    """F9: the unit name of the lookup row whose key equals the code (None when there is no such row)."""
    for r in unit_rows:
        if r[key] is not None and r[key] == code:
            return r[unit_column]
    return None


def scaled_agg(rows: list[dict], column: str, agg: str, filters: Sequence[Sequence], factor: Decimal) -> list[tuple]:
    """F9: an aggregate of ``column x factor`` over the rows matching every filter, computed exactly in Decimal."""
    vals = [Decimal(r[column]) * factor for r in rows if r[column] is not None and matches(r, filters)]
    if not vals:
        return [(None,)]
    if agg == "avg":
        return [(sum(vals) / len(vals),)]
    return [(aggregate(vals, agg),)]


def lookup_codes(lookup_rows: list[dict], code: str, name: str, value: str) -> set:
    """F10: every non-NULL code of the lookup rows whose name equals the value exactly."""
    return {r[code] for r in lookup_rows if r[code] is not None and r[name] == value}


def code_lookup_agg(rows: list[dict], code_column: str, codes: set, filters: Sequence[Sequence], agg: str,
                    measure: str | None) -> list[tuple]:
    """F10: count of rows, or an aggregate of a measure, over the rows whose code is one of the codes and that match
    every filter."""
    sel = [r for r in rows if r[code_column] is not None and r[code_column] in codes and matches(r, filters)]
    if agg == "count":
        return [(len(sel),)]
    return [(aggregate([r[measure] for r in sel], agg),)]
