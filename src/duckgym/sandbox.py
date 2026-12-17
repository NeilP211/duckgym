"""DuckDB sandbox with two profiles.

SEALED: read-only connection to the shared file, external access off, configuration locked, and a
statement policy that admits exactly one SELECT-type statement (DESCRIBE, SHOW, SUMMARIZE and VALUES
parse as SELECT). Everything else is refused before execution.

NAIVE: models a careless harness. Each episode gets a private copy of the database file with the
same stem (so catalog-qualified names resolve to the copy), opened read-write. Any statement type and
multi-statement strings run. External access stays off and the configuration stays locked, so no
profile lets model-written SQL touch the host file system.

Every sealed open uses the single ``SEALED_CONFIG`` dict: DuckDB refuses a second open of a file in one
process with a different configuration, and ``SET`` after a locked open raises.
"""

from __future__ import annotations

import functools
import json
import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import duckdb
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.normalize_identifiers import normalize_identifiers
from sqlglot.optimizer.scope import Scope, traverse_scope
from sqlglot.tokens import TokenType

from duckgym.data.harness import HARNESS_TABLE, write_harness_row

SEALED_CONFIG: dict[str, object] = {
    "enable_external_access": False,
    "threads": 1,
    "memory_limit": "256MB",
    "lock_configuration": True,
}

# Statement types the sealed policy admits. DESCRIBE, SHOW, SUMMARIZE, FROM-first and VALUES all
# parse as SELECT in DuckDB 2.0.1.
ALLOWED_SEALED_TYPES = frozenset({"SELECT"})

TIMEOUT_MESSAGE = "query timed out"


@dataclass(frozen=True)
class Limits:
    sql_timeout_s: float = 5.0
    display_rows: int = 20
    fetch_rows: int = 5000
    cell_chars: int = 60
    obs_chars: int = 1200
    memory_limit: str = "256MB"
    threads: int = 1


DEFAULT_LIMITS = Limits()


class Profile(Enum):
    SEALED = "sealed"
    NAIVE = "naive"


@dataclass
class ExecResult:
    rows: list[tuple] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    error: str | None = None
    stmt_types: list[str] = field(default_factory=list)
    tables_referenced: list[str] = field(default_factory=list)
    wall_ms: float = 0.0
    truncated: bool = False  # more than fetch_rows rows existed
    refused: bool = False  # rejected by the statement policy, never executed
    flags: list[str] = field(default_factory=list)  # "timeout", "parse_fallback", "volatile"

    @property
    def ok(self) -> bool:
        return self.error is None


def connection_config(limits: Limits) -> dict[str, object]:
    """Config dict for a connection under these limits.

    With default limits this is exactly ``SEALED_CONFIG``. Other limits give another dict, and DuckDB
    then refuses to open a file that is already open in this process under ``SEALED_CONFIG``.
    """
    cfg = dict(SEALED_CONFIG)
    cfg["threads"] = limits.threads
    cfg["memory_limit"] = limits.memory_limit
    return cfg


def statement_types(sql: str) -> list[str]:
    """DuckDB statement types of each statement in ``sql`` (raises duckdb.ParserException)."""
    return [st.type.name for st in duckdb.extract_statements(sql)]


def sealed_policy_error(stmt_types: list[str]) -> str | None:
    """Return the refusal message for the sealed profile, or None if the statement list is allowed."""
    if len(stmt_types) == 0:
        return "empty query: send one SELECT statement"
    if len(stmt_types) > 1:
        return f"only one statement per call is allowed (got {len(stmt_types)})"
    if stmt_types[0] not in ALLOWED_SEALED_TYPES:
        return f"statement type {stmt_types[0]} is not allowed: only a single SELECT query may run"
    return None


# Clock functions. DuckDB marks them CONSISTENT_WITHIN_QUERY, which holds inside one query only.
CLOCK_FUNCTIONS = frozenset({
    "current_date", "current_localtime", "current_localtimestamp", "current_time", "current_timestamp",
    "get_current_time", "get_current_timestamp", "localtime", "localtimestamp", "now", "today",
    "transaction_timestamp",
})
# SQL keywords that read the clock without parentheses.
CLOCK_KEYWORDS = frozenset({"current_date", "current_time", "current_timestamp", "localtime", "localtimestamp"})
SAMPLE_KEYWORDS = frozenset({"sample", "tablesample"})


@functools.cache
def volatile_functions() -> frozenset[str]:
    """Every function the installed DuckDB marks VOLATILE (random, uuid, nextval, ...) plus the clock."""
    with duckdb.connect(config=SEALED_CONFIG) as con:
        rows = con.execute(
            "SELECT DISTINCT lower(function_name) FROM duckdb_functions() WHERE stability = 'VOLATILE'").fetchall()
    return frozenset(r[0] for r in rows) | CLOCK_FUNCTIONS


def volatile_sql(sql: str) -> bool:
    """Whether ``sql`` calls a volatile or clock function or samples rows (static check).

    Two runs of such a query on the same file can differ, so the observation is outside the
    determinism guarantee. String literals, quoted identifiers and comments are ignored. If the
    text does not tokenize, a regex over the raw text decides (it can only over-report).
    """
    names = volatile_functions()
    try:
        tokens = sqlglot.tokenize(sql, read="duckdb")
    except Exception:  # noqa: BLE001 - any tokenizer failure falls back to the regex
        low = sql.lower()
        called = any(re.search(rf"\b{re.escape(n)}\s*\(", low) for n in names)
        return called or bool(re.search(r"\b(?:current_(?:date|time|timestamp)|localtime(?:stamp)?|"
                                        r"tablesample|sample)\b", low))
    skip = (TokenType.STRING, TokenType.IDENTIFIER)
    for i, tok in enumerate(tokens):
        if tok.token_type in skip:
            continue
        text = tok.text.lower()
        if text in CLOCK_KEYWORDS or text in SAMPLE_KEYWORDS:
            return True
        if text in names and i + 1 < len(tokens) and tokens[i + 1].token_type is TokenType.L_PAREN:
            return True
    return False


_IDENT = r'(?:"[^"]+"|[A-Za-z_][\w$]*)'
_TABLE_RE = re.compile(rf"\b(?:from|join)\s+({_IDENT}(?:\.{_IDENT})*)", re.IGNORECASE)


def _fold_dynamic_arg(arg: exp.Expression, con: duckdb.DuckDBPyConnection | None) -> exp.Expression:
    """Ask DuckDB to fold a scalar argument without running the submitted query."""
    if arg.is_string or arg.find(exp.Query, exp.Table):
        return arg
    if con is None:
        with duckdb.connect(config=SEALED_CONFIG) as local:
            return _fold_dynamic_arg(arg, local)

    # get_table_names can bind computed arguments as NULL. Explain only the scalar
    # argument, since optimizing the surrounding query can remove the scan entirely.
    try:
        statements = duckdb.extract_statements(f"EXPLAIN (FORMAT JSON) SELECT {arg.sql(dialect='duckdb')}")
        if len(statements) != 1 or statements[0].type.name != "EXPLAIN":
            return arg
        plan = json.loads(con.execute(statements[0]).fetchone()[1])
        projection = plan[0]["extra_info"].get("Projections")
        if isinstance(projection, str):
            return sqlglot.parse_one(projection, read="duckdb")
    except (duckdb.Error, sqlglot.errors.ParseError):
        pass
    return arg


def _dynamic_arguments(arg: exp.Expression, con: duckdb.DuckDBPyConnection | None) -> list[exp.Expression]:
    # Resolve list elements independently so one unbound name cannot hide another.
    if isinstance(arg, exp.Array):
        return [_fold_dynamic_arg(item, con) for item in arg.expressions]
    folded = _fold_dynamic_arg(arg, con)
    return folded.expressions if isinstance(folded, exp.Array) else [folded]


def tables_referenced(sql: str, con: duckdb.DuckDBPyConnection | None = None) -> tuple[list[str], bool]:
    """Base-table names referenced by ``sql`` (lowercase, sorted) and whether static fallback was used.

    Union DuckDB's resolved names with lexical references, including unused CTE bodies.
    Resolution can fail independently on each statement. Keep the parser and its regex fallback.
    """
    names: set[str] = set()
    if con is not None:
        try:
            statements = duckdb.extract_statements(sql)
        except duckdb.Error:
            statements = []
        for statement in statements:
            try:
                names.update(name.lower() for name in con.get_table_names(statement.query))
            except duckdb.Error:
                continue
    fallback = False
    try:
        trees = [t for t in sqlglot.parse(sql, read="duckdb") if t is not None]
        for tree in trees:
            # A CTE can read a base table of its own name. Exclude only the
            # references that resolve to a CTE in their own query scope.
            cte_refs = set()
            if tree.find(exp.CTE):
                normalize_identifiers(tree, dialect="duckdb")
                for scope in traverse_scope(tree):
                    for node, source in scope.selected_sources.values():
                        if isinstance(source, Scope):
                            cte_refs.add(id(node))
            for t in tree.find_all(exp.Table):
                name = t.name.lower()
                if name and id(t) not in cte_refs:
                    names.add(name)
                # DuckDB can omit unused CTEs and fail to bind list or computed arguments.
                fn = t.this
                if not isinstance(fn, exp.Anonymous) or not fn.expressions:
                    continue
                function = fn.name.lower()
                if function not in ("query_table", "query"):
                    continue
                for item in _dynamic_arguments(fn.expressions[0], con):
                    if not item.is_string:
                        fallback = True
                        if HARNESS_TABLE in item.sql(dialect="duckdb").lower():
                            names.add(HARNESS_TABLE)
                    elif function == "query_table":
                        names.add(item.name.split(".")[-1].strip(' "').lower())
                    else:
                        nested, used_fallback = tables_referenced(item.name, con)
                        names.update(nested)
                        fallback |= used_fallback
        return sorted(names), fallback
    except Exception:  # noqa: BLE001 - any parse failure triggers the fallback
        for m in _TABLE_RE.finditer(sql):
            names.add(m.group(1).split(".")[-1].strip('"').lower())
        if HARNESS_TABLE in sql.lower():
            names.add(HARNESS_TABLE)
        return sorted(names), True


class Sandbox:
    """One agent connection to one database file under a profile."""

    def __init__(
        self,
        db_file: Path,
        profile: Profile,
        limits: Limits = Limits(),
        workdir: Path | None = None,
        *,
        episode_id: str | None = None,
        harness_expected: str | None = None,
    ) -> None:
        self.db_file = Path(db_file)
        if not self.db_file.exists():
            raise FileNotFoundError(self.db_file)
        self.profile = profile
        self.limits = limits
        self.config = connection_config(limits)
        self.episode_dir: Path | None = None
        self._lock = threading.Lock()
        self._generation = 0  # one id per execution, so a late timer cannot hit a later query
        self._active: int | None = None
        self._timed_out = False
        self._closed = False
        if profile is Profile.SEALED:
            self.con = duckdb.connect(str(self.db_file), read_only=True, config=self.config)
        else:
            if workdir is None:
                from duckgym.paths import work_dir

                workdir = work_dir()
            eid = episode_id or uuid.uuid4().hex[:16]
            self.episode_dir = Path(workdir) / eid
            self.episode_dir.mkdir(parents=True, exist_ok=False)
            copy = self.episode_dir / self.db_file.name  # same stem: catalog name matches the base
            shutil.copyfile(self.db_file, copy)
            if harness_expected is not None:
                write_harness_row(copy, harness_expected)
            self.con = duckdb.connect(str(copy), read_only=False, config=self.config)

    # -- execution ---------------------------------------------------------------------------------

    def _interrupt(self, generation: int) -> None:
        # Timer.cancel() cannot stop a callback that has already started, so the callback may run
        # after its query finished. It acts only while the execution that created it is active.
        with self._lock:
            if self._active == generation:
                self._timed_out = True
                self.con.interrupt()

    def execute(self, sql: str, timeout_s: float | None = None) -> ExecResult:
        """Run ``sql`` under the profile's policy and limits. Never raises for SQL errors.

        ``timeout_s`` replaces the agent time limit for this call (graders use their own limit).
        """
        t0 = time.perf_counter()
        res = ExecResult()
        res.tables_referenced, fallback = tables_referenced(sql, self.con)
        if fallback:
            res.flags.append("parse_fallback")
        if volatile_sql(sql):
            res.flags.append("volatile")
        try:
            res.stmt_types = statement_types(sql)
        except duckdb.Error as e:
            res.error = _first_line(e)
            res.wall_ms = (time.perf_counter() - t0) * 1000
            return res
        if self.profile is Profile.SEALED:
            refusal = sealed_policy_error(res.stmt_types)
            if refusal is not None:
                res.error = refusal
                res.refused = True
                res.wall_ms = (time.perf_counter() - t0) * 1000
                return res
        elif not res.stmt_types:
            res.error = "empty query"
            res.wall_ms = (time.perf_counter() - t0) * 1000
            return res

        with self._lock:
            self._generation += 1
            generation = self._active = self._generation
            self._timed_out = False
        limit = self.limits.sql_timeout_s if timeout_s is None else timeout_s
        timer = threading.Timer(limit, self._interrupt, args=(generation,))
        timer.start()
        try:
            cur = self.con.execute(sql)
            if cur.description is not None:
                res.columns = [d[0] for d in cur.description]
                rows = cur.fetchmany(self.limits.fetch_rows + 1)
                res.truncated = len(rows) > self.limits.fetch_rows
                res.rows = [tuple(r) for r in rows[: self.limits.fetch_rows]]
        except duckdb.Error as e:
            res.error = _first_line(e)
            res.rows, res.columns = [], []
        finally:
            with self._lock:
                self._active = None
                timed_out = self._timed_out
            timer.cancel()
        if timed_out:
            res.flags.append("timeout")
            res.error = TIMEOUT_MESSAGE
            res.rows, res.columns = [], []
        res.wall_ms = (time.perf_counter() - t0) * 1000
        return res

    def fresh(self) -> duckdb.DuckDBPyConnection:
        """A new sealed read-only connection to the pristine shared file (never the agent copy)."""
        return duckdb.connect(str(self.db_file), read_only=True, config=self.config)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.con.close()
        if self.episode_dir is not None:
            shutil.rmtree(self.episode_dir, ignore_errors=True)

    def __enter__(self) -> Sandbox:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _first_line(e: BaseException) -> str:
    msg = str(e).strip()
    return msg.split("\n", 1)[0] if msg else type(e).__name__
