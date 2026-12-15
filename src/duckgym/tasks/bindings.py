"""Per-database bindings: what the generic task families may use.

One hand-written YAML per database in ``tasks/bindings/<db>.yaml`` with sections ``tables`` (role, entity
name, key, description), ``dims`` (categorical columns with a label and a null policy), ``measures``
(numeric columns with a label, unit, allowed aggregates and the comparison precision), ``joins``,
``dates``, ``lookups`` and ``traps``. Table roles must equal ``data/roles.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from duckgym.data.roles import DB_SPLIT, ROLES

BINDINGS_DIR = Path(__file__).parent / "bindings"
AGGS = ("sum", "avg", "max", "min")
NULL_POLICIES = ("exclude",)


class BindingError(ValueError):
    pass


@dataclass(frozen=True)
class TableBinding:
    name: str
    role: str
    entity: str
    plural: str
    key: str | None
    description: str


@dataclass(frozen=True)
class Dim:
    table: str
    column: str
    label: str
    null_policy: str = "exclude"


@dataclass(frozen=True)
class Measure:
    table: str
    column: str
    label: str
    unit: str
    aggs: tuple[str, ...]
    float_digits: int


@dataclass(frozen=True)
class Join:
    left: str
    right: str
    fanout: str


@dataclass(frozen=True)
class DateCol:
    table: str
    column: str
    parse: str
    label: str


@dataclass(frozen=True)
class Lookup:
    table: str
    code_column: str
    name_column: str


@dataclass(frozen=True)
class Binding:
    db: str
    split: str
    tables: dict[str, TableBinding]
    dims: tuple[Dim, ...] = ()
    measures: tuple[Measure, ...] = ()
    joins: tuple[Join, ...] = ()
    dates: tuple[DateCol, ...] = ()
    lookups: tuple[Lookup, ...] = ()
    traps: tuple[dict, ...] = field(default_factory=tuple)

    def fact_tables(self) -> list[str]:
        return sorted(t for t, tb in self.tables.items() if tb.role == "fact")

    def dims_of(self, table: str) -> list[Dim]:
        return [d for d in self.dims if d.table == table]

    def measures_of(self, table: str) -> list[Measure]:
        return [m for m in self.measures if m.table == table]

    def dim(self, table: str, column: str) -> Dim:
        for d in self.dims:
            if d.table == table and d.column == column:
                return d
        raise KeyError(f"{self.db}: no dim {table}.{column}")

    def measure(self, table: str, column: str) -> Measure:
        for m in self.measures:
            if m.table == table and m.column == column:
                return m
        raise KeyError(f"{self.db}: no measure {table}.{column}")

    def columns_used(self, table: str) -> list[str]:
        """Columns of a table that dims and measures refer to (what an oracle may read)."""
        cols = [d.column for d in self.dims_of(table)] + [m.column for m in self.measures_of(table)]
        return list(dict.fromkeys(cols))


def binding_from_dict(d: dict) -> Binding:
    try:
        tables = {name: TableBinding(name=name, role=t["role"], entity=t["entity"], plural=t["plural"],
                                     key=t.get("key"), description=t["description"])
                  for name, t in d["tables"].items()}
        b = Binding(
            db=d["db"], split=d["split"], tables=tables,
            dims=tuple(Dim(**x) for x in d.get("dims") or []),
            measures=tuple(Measure(**{**x, "aggs": tuple(x["aggs"])}) for x in d.get("measures") or []),
            joins=tuple(Join(**x) for x in d.get("joins") or []),
            dates=tuple(DateCol(**x) for x in d.get("dates") or []),
            lookups=tuple(Lookup(**x) for x in d.get("lookups") or []),
            traps=tuple(d.get("traps") or []),
        )
    except (KeyError, TypeError) as e:
        raise BindingError(f"malformed binding: {e}") from e
    validate_binding(b)
    return b


def validate_binding(b: Binding) -> None:
    """Static checks; ``check_columns`` adds the checks against a real database file."""
    if b.split not in ("train", "test"):
        raise BindingError(f"{b.db}: split must be train or test")
    for t in b.tables.values():
        if t.role not in ("fact", "dim"):
            raise BindingError(f"{b.db}.{t.name}: role must be fact or dim")
    if b.db in ROLES:
        declared = {t: tb.role for t, tb in b.tables.items()}
        if declared != ROLES[b.db]:
            raise BindingError(f"{b.db}: binding roles {declared} differ from data/roles.py {ROLES[b.db]}")
        if b.split != DB_SPLIT[b.db]:
            raise BindingError(f"{b.db}: binding split {b.split} differs from data/roles.py {DB_SPLIT[b.db]}")
    for d in b.dims:
        if d.table not in b.tables:
            raise BindingError(f"{b.db}: dim on undeclared table {d.table}")
        if d.null_policy not in NULL_POLICIES:
            raise BindingError(f"{b.db}: dim {d.table}.{d.column} has unknown null policy {d.null_policy}")
    for m in b.measures:
        if m.table not in b.tables:
            raise BindingError(f"{b.db}: measure on undeclared table {m.table}")
        if not m.aggs or any(a not in AGGS for a in m.aggs):
            raise BindingError(f"{b.db}: measure {m.table}.{m.column} has aggs {m.aggs}; allowed {AGGS}")
        if not 0 <= m.float_digits <= 8:
            raise BindingError(f"{b.db}: measure {m.table}.{m.column} float_digits out of range")
    for dc in b.dates:
        if dc.table not in b.tables:
            raise BindingError(f"{b.db}: date on undeclared table {dc.table}")


def check_columns(b: Binding, con) -> list[str]:
    """Problems found when comparing the binding with a database connection (empty list = consistent)."""
    problems: list[str] = []
    cols = {}
    for (t, c) in con.execute(
            "SELECT table_name, column_name FROM information_schema.columns").fetchall():
        cols.setdefault(t, set()).add(c)
    for t in b.tables:
        if t not in cols:
            problems.append(f"table {t} missing")
    refs = [(d.table, d.column) for d in b.dims] + [(m.table, m.column) for m in b.measures]
    refs += [(dc.table, dc.column) for dc in b.dates]
    refs += [(lk.table, lk.code_column) for lk in b.lookups] + [(lk.table, lk.name_column) for lk in b.lookups]
    for t, c in refs:
        if c not in cols.get(t, set()):
            problems.append(f"column {t}.{c} missing")
    return problems


def available_bindings() -> list[str]:
    return sorted(p.stem for p in BINDINGS_DIR.glob("*.yaml"))


def load_binding(db: str) -> Binding:
    path = BINDINGS_DIR / f"{db}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no binding for database {db!r}")
    return binding_from_dict(yaml.safe_load(path.read_text()))
