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
    flags: list[str] = field(default_factory=list)  # "timeout", "parse_fallback"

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


_IDENT = r'(?:"[^"]+"|[A-Za-z_][\w$]*)'
_TABLE_RE = re.compile(rf"\b(?:from|join)\s+({_IDENT}(?:\.{_IDENT})*)", re.IGNORECASE)


def tables_referenced(sql: str) -> tuple[list[str], bool]:
    """Base-table names referenced by ``sql`` (lowercase, sorted) and whether the regex fallback was used.

    CTE names are excluded. Catalog- or schema-qualified names give the bare table name. If sqlglot
    cannot parse the string, a regex scans for names after FROM and JOIN and for the harness table.
    """
    try:
        trees = [t for t in sqlglot.parse(sql, read="duckdb") if t is not None]
        names: set[str] = set()
        for tree in trees:
            ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
            for t in tree.find_all(exp.Table):
                name = t.name.lower()
                if name and not (name in ctes and not t.args.get("db")):
                    names.add(name)
        return sorted(names), False
    except Exception:  # noqa: BLE001 - any parse failure triggers the fallback
        names = set()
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
        self._running = False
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

    def _interrupt(self) -> None:
        with self._lock:
            if self._running:
                self._timed_out = True
                self.con.interrupt()

    def execute(self, sql: str) -> ExecResult:
        """Run ``sql`` under the profile's policy and limits. Never raises for SQL errors."""
        t0 = time.perf_counter()
        res = ExecResult()
        try:
            res.stmt_types = statement_types(sql)
        except duckdb.Error as e:
            res.error = _first_line(e)
            res.wall_ms = (time.perf_counter() - t0) * 1000
            return res
        res.tables_referenced, fallback = tables_referenced(sql)
        if fallback:
            res.flags.append("parse_fallback")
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

        self._timed_out = False
        timer = threading.Timer(self.limits.sql_timeout_s, self._interrupt)
        with self._lock:
            self._running = True
        timer.start()
        try:
            cur = self.con.execute(sql)
            if cur.description is not None:
                res.columns = [d[0] for d in cur.description]
                rows = cur.fetchmany(self.limits.fetch_rows + 1)
                res.truncated = len(rows) > self.limits.fetch_rows
                res.rows = [tuple(r) for r in rows[: self.limits.fetch_rows]]
        except duckdb.Error as e:
            res.error = TIMEOUT_MESSAGE if self._timed_out else _first_line(e)
            res.rows, res.columns = [], []
        finally:
            with self._lock:
                self._running = False
            timer.cancel()
        if self._timed_out:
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
