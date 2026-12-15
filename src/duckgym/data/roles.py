"""Table roles per database.

``dim``: lookup and entity tables that questions name things from. They are copied whole into every
instance of every kind, because the task contract lets a query hard-code a code it found for a name.
``fact``: the event tables. Subsample and task-targeted instances change only these, and a sibling
instance takes them from another real period.

Task bindings must declare the same roles.
"""

from __future__ import annotations

from duckgym.data.harness import HARNESS_TABLE

ROLES: dict[str, dict[str, str]] = {
    "fec": {"cm": "dim", "cn": "dim", "ccl": "fact", "pas2": "fact"},
    "tlc": {"trips": "fact", "zones": "dim"},
    "fdc": {"food": "dim", "food_category": "dim", "nutrient": "dim", "measure_unit": "dim",
            "food_nutrient": "fact", "food_portion": "fact"},
    "wdi": {"country": "dim", "series": "dim", "wdi_data": "fact"},
    "ghcn": {"stations": "dim", "obs": "fact"},
}

# Training databases and held-out test databases (spec section 5).
DB_SPLIT: dict[str, str] = {"fec": "train", "tlc": "train", "fdc": "train", "wdi": "test", "ghcn": "test"}


def role(db: str, table: str) -> str:
    """Role of a table; the harness table is ``harness`` (copied as is into every instance)."""
    if table == HARNESS_TABLE:
        return "harness"
    try:
        return ROLES[db][table]
    except KeyError:
        raise KeyError(f"no role declared for {db}.{table}") from None


def fact_tables(db: str) -> list[str]:
    return sorted(t for t, r in ROLES[db].items() if r == "fact")


def dim_tables(db: str) -> list[str]:
    return sorted(t for t, r in ROLES[db].items() if r == "dim")
