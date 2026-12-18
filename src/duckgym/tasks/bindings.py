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
WINDOW_KINDS = ("month", "dom_range", "year_range")
NULL_POLICIES = ("exclude",)
# Trap kinds a binding may declare (each entry is a property of the source data confirmed by
# ``scripts/profile_traps.py``; ``id`` names its record in ``results/traps.json``). Families read the kinds they
# use: fanout_join (F6), null_dim (F7), repeated_key and aggregate_rows (F8), scaled_units and unit_per_row (F9).
# The other kinds document confirmed properties that no family of this version turns into a task.
TRAP_FIELDS = {
    "fanout_join": ("table", "key", "bridge", "bridge_key", "bridge_dims"),
    "null_dim": ("table", "column"),
    "repeated_key": ("table", "key", "key_plural"),
    "aggregate_rows": ("table", "key", "entity_table", "entity_key", "member_column", "key_plural"),
    "text_date": ("table", "column"),
    "unit_per_row": ("table", "column", "code_column", "unit_table", "unit_key", "unit_column", "units"),
    "scaled_units": ("table", "column", "scale_column", "scales"),
    "quality_flag": ("table", "column"),
    "unknown_code": ("table", "column"),
}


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
    # Columns that must carry an equality filter whenever this measure is aggregated (values of different
    # series or elements are in different units, so aggregating across them means nothing).
    requires_filter: tuple[str, ...] = ()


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
    # How the Python oracle reads the raw value: "native" (DuckDB already returns a date or timestamp),
    # "int" (an integer year), or a strptime format such as "%m%d%Y".
    py_parse: str = "native"
    # Window kinds the time-window family may ask about: month (month of year), dom_range (days of the
    # month), year_range (inclusive years; only with py_parse "int").
    windows: tuple[str, ...] = ()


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

    def traps_of(self, kind: str) -> list[dict]:
        return [t for t in self.traps if t["kind"] == kind]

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

    def date(self, table: str, column: str) -> DateCol:
        for dc in self.dates:
            if dc.table == table and dc.column == column:
                return dc
        raise KeyError(f"{self.db}: no date {table}.{column}")

    def columns_used(self, table: str) -> list[str]:
        """Columns of a table that dims, measures and dates refer to (what an oracle may read)."""
        cols = [d.column for d in self.dims_of(table)] + [m.column for m in self.measures_of(table)]
        cols += [dc.column for dc in self.dates if dc.table == table]
        return list(dict.fromkeys(cols))


def binding_from_dict(d: dict) -> Binding:
    try:
        tables = {name: TableBinding(name=name, role=t["role"], entity=t["entity"], plural=t["plural"],
                                     key=t.get("key"), description=t["description"])
                  for name, t in d["tables"].items()}
        b = Binding(
            db=d["db"], split=d["split"], tables=tables,
            dims=tuple(Dim(**x) for x in d.get("dims") or []),
            measures=tuple(Measure(**{**x, "aggs": tuple(x["aggs"]),
                                      "requires_filter": tuple(x.get("requires_filter") or ())})
                           for x in d.get("measures") or []),
            joins=tuple(Join(**x) for x in d.get("joins") or []),
            dates=tuple(DateCol(**{**x, "windows": tuple(x.get("windows") or ())}) for x in d.get("dates") or []),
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
        dim_cols = {d.column for d in b.dims_of(m.table)}
        for c in m.requires_filter:
            if c not in dim_cols:
                raise BindingError(f"{b.db}: measure {m.table}.{m.column} requires a filter on {c}, not a dim")
    for dc in b.dates:
        if dc.table not in b.tables:
            raise BindingError(f"{b.db}: date on undeclared table {dc.table}")
        for w in dc.windows:
            if w not in WINDOW_KINDS:
                raise BindingError(f"{b.db}: date {dc.table}.{dc.column} has unknown window kind {w}")
        if ("year_range" in dc.windows) != (dc.py_parse == "int") and dc.windows:
            raise BindingError(f"{b.db}: date {dc.table}.{dc.column}: year_range windows go with py_parse int only")
    for t in b.traps:
        kind = t.get("kind")
        if kind not in TRAP_FIELDS:
            raise BindingError(f"{b.db}: trap {t.get('id')!r} has unknown kind {kind!r}")
        missing = [f for f in ("id", "lazy", "correct", *TRAP_FIELDS[kind]) if f not in t]
        if missing:
            raise BindingError(f"{b.db}: trap {t.get('id')!r} lacks {missing}")
        for f in ("table", "bridge", "entity_table", "unit_table"):
            if f in t and t[f] not in b.tables:
                raise BindingError(f"{b.db}: trap {t['id']} names undeclared table {t[f]}")
        dim_refs = [(t["bridge"], c) for c in t["bridge_dims"]] if kind == "fanout_join" else []
        if kind == "fanout_join" and not t["bridge_dims"]:
            raise BindingError(f"{b.db}: trap {t['id']} needs bridge_dims")
        if kind == "null_dim":
            dim_refs.append((t["table"], t["column"]))
        for table, col in dim_refs:
            if col not in {d.column for d in b.dims_of(table)}:
                raise BindingError(f"{b.db}: trap {t['id']} uses {table}.{col}, which is not a declared dim")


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
    for t in b.traps:
        for tf, cf in (("table", "key"), ("table", "column"), ("bridge", "bridge_key"),
                       ("entity_table", "entity_key"), ("entity_table", "member_column"),
                       ("table", "code_column"), ("table", "scale_column"), ("unit_table", "unit_key"),
                       ("unit_table", "unit_column")):
            if tf in t and cf in t:
                refs.append((t[tf], t[cf]))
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
