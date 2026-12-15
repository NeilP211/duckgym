"""Helpers shared by the families: SQL literals, filter text, candidate enumeration.

Filters are lists of ``[column, value]`` pairs (JSON friendly) on one fact table; values are str or int.
"""

from __future__ import annotations

import itertools
import random
import re
from collections.abc import Iterator
from decimal import Decimal

from duckgym.tasks.bindings import Binding
from duckgym.tasks.spec import canonical_json

_BARE = re.compile(r"[a-z_][a-z0-9_]*")
_FIT_STR = re.compile(r"[A-Za-z0-9 .,&()/#+-]{1,40}")
DIGIT_WORDS = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def ident(name: str) -> str:
    return name if _BARE.fullmatch(name) else '"' + name.replace('"', '""') + '"'


def lit(v: object) -> str:
    if isinstance(v, bool):
        raise TypeError("boolean filter values are not used")
    if isinstance(v, int):
        return str(v)
    if isinstance(v, str):
        return "'" + v.replace("'", "''") + "'"
    raise TypeError(f"unsupported filter value {v!r}")


def where_sql(filters: list) -> str:
    return " AND ".join(f"{ident(c)} = {lit(v)}" for c, v in filters)


def value_text(v: object) -> str:
    return f"'{v}'" if isinstance(v, str) else str(v)


def cond_text(b: Binding, table: str, filters: list, verb: str = "equal to") -> str:
    """Filter conditions in words, e.g. ``state (column state) equal to 'NC'``; ``verb="is"`` after "where"."""
    return " and ".join(f"{b.dim(table, c).label} {verb} {value_text(v)}" for c, v in filters)


def fit_value(v: object) -> bool:
    """Values usable in a question: ints, and short printable strings without quotes."""
    if isinstance(v, bool):
        return False
    if isinstance(v, int):
        return True
    return isinstance(v, str) and bool(_FIT_STR.fullmatch(v)) and v == v.strip()


def filter_candidates(b: Binding, con, table: str, min_rows: int, max_arity: int = 2,
                      measure: str | None = None) -> dict[int, list[list]]:
    """Filter lists of arity 1 and 2 over the table's dims with at least ``min_rows`` matching rows
    (rows with a non-NULL ``measure`` when given). Sorted canonically; NULL dim values are excluded."""
    dims = [d.column for d in b.dims_of(table)]
    counted = f"count({ident(measure)})" if measure else "count(*)"
    out: dict[int, list[list]] = {}
    for arity in range(1, max_arity + 1):
        found: list[list] = []
        for combo in itertools.combinations(dims, arity):
            cols = ", ".join(ident(c) for c in combo)
            nonnull = " AND ".join(f"{ident(c)} IS NOT NULL" for c in combo)
            sql = (f"SELECT {cols} FROM {ident(table)} WHERE {nonnull} GROUP BY {cols} "
                   f"HAVING {counted} >= {int(min_rows)}")
            for row in con.execute(sql).fetchall():
                if all(fit_value(v) for v in row):
                    found.append([[c, v] for c, v in zip(combo, row, strict=True)])
        out[arity] = sorted(found, key=canonical_json)
    return out


def round_robin(buckets: dict[str, list], rng: random.Random) -> Iterator:
    """Shuffle each bucket (keys in sorted order, so the result depends only on the rng) and interleave them."""
    lists = []
    for key in sorted(buckets):
        items = list(buckets[key])
        rng.shuffle(items)
        lists.append(items)
    for group in itertools.zip_longest(*lists):
        for item in group:
            if item is not None:
                yield item


# ---------------------------------------------------------------- grouped metrics (F3, F4) and windows (F5)

AGG_WORD = {"sum": "total", "avg": "average", "max": "largest", "min": "smallest"}
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December")


def near_equal(a: object, b: object, float_digits: int) -> bool:
    """Equal for integers; within 10^-float_digits otherwise (a near tie can flip with summation order)."""
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    return abs(Decimal(a) - Decimal(b)) <= Decimal(10) ** -float_digits


def metric_choices(b: Binding, table: str, aggs: tuple[str, ...]) -> list[tuple[str, str | None]]:
    """``("count", None)`` plus ``(agg, measure)`` for every measure of the table that allows the aggregate."""
    out: list[tuple[str, str | None]] = [("count", None)]
    for m in b.measures_of(table):
        out += [(a, m.column) for a in aggs if a in m.aggs]
    return out


def required_filters(b: Binding, table: str, measure: str | None) -> tuple[str, ...]:
    return b.measure(table, measure).requires_filter if measure else ()


def filter_lists(cands: dict[int, list[list]], required: tuple[str, ...], exclude: set[str],
                 with_empty: bool) -> list[list]:
    """Filter lists that use no excluded column, contain every required column, and have at most one
    column beyond the required ones (the empty list only when nothing is required and ``with_empty``)."""
    out: list[list] = [[]] if with_empty and not required else []
    for arity, lists in sorted(cands.items()):
        if arity > len(required) + 1:
            continue
        for f in lists:
            cols = {c for c, _ in f}
            if cols & exclude or not set(required) <= cols:
                continue
            out.append(f)
    return out


def metric_digits(b: Binding, table: str, agg: str, measure: str | None) -> int:
    return 0 if agg == "count" else b.measure(table, measure).float_digits


def metric_sql(agg: str, measure: str | None) -> str:
    return "count(*)" if agg == "count" else f"{agg}({ident(measure)})"


def metric_words(b: Binding, table: str, agg: str, measure: str | None) -> str:
    if agg == "count":
        return "number of rows"
    m = b.measure(table, measure)
    return f"{AGG_WORD[agg]} {m.label}"


def group_where(params: dict) -> str:
    conds = [f"{ident(params['group'])} IS NOT NULL"]
    if params["measure"]:
        conds.append(f"{ident(params['measure'])} IS NOT NULL")
    if params["filters"]:
        conds.append(where_sql(params["filters"]))
    return " AND ".join(conds)


def ranked_sql(params: dict, limit: int) -> str:
    """Groups by metric descending, ties broken by the group ascending."""
    g = ident(params["group"])
    return (f"SELECT {g}, {metric_sql(params['agg'], params['measure'])} AS metric FROM {ident(params['table'])} "
            f"WHERE {group_where(params)} GROUP BY {g} ORDER BY metric DESC, {g} ASC LIMIT {int(limit)}")


def rank_issue(con, params: dict, k: int, min_groups: int, float_digits: int, strict_inside: bool) -> str | None:
    """Reject reason when the ranking is not well defined on this file: fewer than ``min_groups`` groups, a
    tie (or near tie) between rank k and k+1, or, when ``strict_inside``, a near tie inside the top k."""
    rows = con.execute(ranked_sql(params, max(k + 1, min_groups))).fetchall()
    if len(rows) < max(k + 1, min_groups):
        return "too_few_groups"
    if any(r[1] is None for r in rows):
        return "rank_null_metric"
    if near_equal(rows[k - 1][1], rows[k][1], float_digits):
        return "rank_tie"
    if strict_inside and any(near_equal(rows[i][1], rows[i + 1][1], float_digits) for i in range(k - 1)):
        return "rank_tie"
    return None


def group_enumerate(b: Binding, con, rng: random.Random, aggs: tuple[str, ...], min_rows: int,
                    extra: dict | None = None) -> Iterator[dict]:
    """Candidate (table, group, metric, filters) parameter sets for the ranking families."""
    buckets: dict[str, list] = {}
    for table in b.fact_tables():
        dims = b.dims_of(table)
        if len(dims) < 1:
            continue
        cands = filter_candidates(b, con, table, min_rows)
        for g in dims:
            for agg, measure in metric_choices(b, table, aggs):
                req = required_filters(b, table, measure)
                if g.column in req:
                    continue
                for f in filter_lists(cands, req, {g.column}, with_empty=True):
                    key = f"{table}/{g.column}/{agg}/{measure}/{len(f)}"
                    buckets.setdefault(key, []).append(
                        {"table": table, "group": g.column, "agg": agg, "measure": measure, "filters": f,
                         **(extra or {})})
    yield from round_robin(buckets, rng)
