"""Task set storage location and the dual-oracle verification report.

``verify`` re-checks every task on the base file and on every global instance of its database: the
reference SQL, the Python oracle and every equivalent rewrite must agree. Results are cached per
parameter set and instance (paraphrases share SQL and oracle), but every task is counted.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from duckgym import paths
from duckgym.tasks.bindings import load_binding
from duckgym.tasks.families import get_family
from duckgym.tasks.generate import global_instance_files, load_tables, rows_agree, run_rows, sealed_connect
from duckgym.tasks.spec import Task, TaskSet, read_tasks

CURRENT = "CURRENT"


def tasks_root() -> Path:
    return paths.cache_dir("tasks")


def taskset_dir(version: str) -> Path:
    return tasks_root() / version


def current_version() -> str:
    p = tasks_root() / CURRENT
    if not p.exists():
        raise FileNotFoundError("no task set generated yet (run duckgym gen-tasks)")
    return p.read_text().strip()


def set_current(version: str) -> None:
    (tasks_root() / CURRENT).write_text(version + "\n")


def load_taskset(version: str | None = None) -> TaskSet:
    return read_tasks(taskset_dir(version or current_version()) / "tasks.jsonl")


@dataclass
class VerifyReport:
    tasks: int = 0
    checks: int = 0  # task x file x comparison
    files: int = 0
    disagreements: list[dict] = field(default_factory=list)
    by_kind: Counter = field(default_factory=Counter)

    @property
    def ok(self) -> bool:
        return not self.disagreements


def verify(tasks: Sequence[Task], files_for: Callable[[str], list[tuple[str, Path]]] | None = None,
           binding_for: Callable[[str], object] | None = None) -> VerifyReport:
    """Dual-oracle check on every (task, file) pair. ``files_for(db)`` gives (label, path) pairs; by default
    the base file and the global instances."""
    files_for = files_for or (lambda db: [("base", paths.db_file(db))]
                              + [(p.parent.name, p) for p in global_instance_files(db)])
    binding_for = binding_for or load_binding
    rep = VerifyReport(tasks=len(tasks))
    by_db: dict[str, list[Task]] = defaultdict(list)
    for t in tasks:
        by_db[t.db].append(t)
    for db, db_tasks in sorted(by_db.items()):
        b = binding_for(db)
        for label, path in files_for(db):
            rep.files += 1
            con = sealed_connect(path)
            try:
                needs: dict[str, list[str]] = defaultdict(list)
                for t in db_tasks:
                    for tbl, cols in get_family(t.family).needs(b, t.params).items():
                        needs[tbl].extend(cols)
                tables = load_tables(con, needs)
                cache: dict[str, list[tuple[str, bool, str]]] = {}
                for t in db_tasks:
                    if t.param_key not in cache:
                        fam = get_family(t.family)
                        gold = run_rows(con, t.reference_sql)
                        results = [("oracle", rows_agree(fam.oracle(b, t.params, tables), gold, t.answer), "")]
                        for i, rw in enumerate(t.equivalent_sql):
                            results.append((f"rewrite{i}", rows_agree(run_rows(con, rw), gold, t.answer), rw))
                        if gold is None:
                            results.append(("reference_error", False, t.reference_sql))
                        ranked = getattr(fam, "rank_issue", None)
                        if ranked is not None:  # no tie at the rank boundary on any file
                            issue = ranked(con, b, t.params) if gold is not None else "reference_error"
                            results.append(("rank_tie", issue is None, issue or ""))
                        cache[t.param_key] = results
                    for kind, agreed, _ in cache[t.param_key]:
                        rep.checks += 1
                        if not agreed:
                            rep.by_kind[kind] += 1
                            rep.disagreements.append({"task_id": t.task_id, "db": db, "file": label, "kind": kind})
            finally:
                con.close()
    return rep
