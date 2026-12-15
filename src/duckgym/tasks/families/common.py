"""Helpers shared by the families: SQL literals, filter text, candidate enumeration.

Filters are lists of ``[column, value]`` pairs (JSON friendly) on one fact table; values are str or int.
"""

from __future__ import annotations

import itertools
import random
import re
from collections.abc import Iterator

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
