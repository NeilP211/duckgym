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
from duckgym.tasks.generate import (
    global_instance_files,
    load_tables,
    rows_agree,
    run_rows,
    sealed_connect,
    trap_active,
)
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


def verify_lazy(tasks: Sequence[Task], base_for: Callable[[str], Path] | None = None) -> tuple[int, list[dict]]:
    """Trap-active check on the base file for every task of tier 3 or 4: the task has a lazy SQL and every lazy SQL
    differs from gold by more than ``TRAP_FACTOR`` x 10^-float_digits. Returns (tasks checked, failures)."""
    base_for = base_for or paths.db_file
    checked, failures = 0, []
    by_db: dict[str, list[Task]] = defaultdict(list)
    for t in tasks:
        if t.tier >= 3:
            by_db[t.db].append(t)
    for db, db_tasks in sorted(by_db.items()):
        con = sealed_connect(base_for(db))
        try:
            cache: dict[str, str | None] = {}
            for t in db_tasks:
                if t.param_key not in cache:
                    gold = run_rows(con, t.reference_sql)
                    problem = None
                    if gold is None:
                        problem = "reference_error"
                    elif not t.lazy_sql:
                        problem = "no_lazy"
                    elif not all(trap_active(run_rows(con, lz), gold, t.answer) for lz in t.lazy_sql):
                        problem = "trap_inactive"
                    cache[t.param_key] = problem
                checked += 1
                if cache[t.param_key]:
                    failures.append({"task_id": t.task_id, "db": db, "family": t.family, "kind": cache[t.param_key]})
        finally:
            con.close()
    return checked, failures


# ------------------------------------------------------------------------------------------ targeted instances

CHANGE_THRESHOLDS = {"flip_top": 100, "delete_relevant_count_sum": 95}


def required_changes(tasks: Sequence[Task], families: Sequence[str] | None) -> frozenset[str]:
    """Determine applicability from the selected population before sampling."""
    if families is None:
        return frozenset(CHANGE_THRESHOLDS)
    required = set()
    for task in tasks:
        if task.family in families:
            if task.targets.group_col:
                required.add("flip_top")
            if is_count_or_sum(get_family(task.family), task):
                required.add("delete_relevant_count_sum")
    return frozenset(required)


@dataclass
class TargetedReport:
    tasks: int = 0
    instances: int = 0
    checks: int = 0
    disagreements: list[dict] = field(default_factory=list)
    by_kind: Counter = field(default_factory=Counter)
    # kind -> [changed versus the half file, total]; "count_sum" restricts delete_relevant to count and sum answers
    changed: dict[str, list[int]] = field(default_factory=lambda: defaultdict(lambda: [0, 0]))
    unchanged: list[dict] = field(default_factory=list)
    hidden_min: dict[str, int] = field(default_factory=dict)
    too_few: list[dict] = field(default_factory=list)
    skipped_slots: Counter = field(default_factory=Counter)
    required: frozenset[str] = frozenset(CHANGE_THRESHOLDS)

    @property
    def ok(self) -> bool:
        if not self.tasks or self.disagreements or self.too_few or self.skipped_slots:
            return False
        for kind, threshold in CHANGE_THRESHOLDS.items():
            changed, total = self.changed.get(kind, (0, 0))
            if total == 0 and kind not in self.required:
                continue
            if total <= 0 or changed * 100 < total * threshold:
                return False
        return True


def sample_tasks(tasks: Sequence[Task], n: int, seed: int = 0, families: Sequence[str] | None = None) -> list[Task]:
    """``n`` tasks with distinct parameter sets, drawn uniformly with a fixed seed (first paraphrase kept)."""
    import random

    by_key: dict[str, Task] = {}
    for t in sorted(tasks, key=lambda t: t.task_id):
        if families and t.family not in families:
            continue
        by_key.setdefault(t.param_key, t)
    keys = sorted(by_key)
    random.Random(seed).shuffle(keys)
    return [by_key[k] for k in keys[:n]]


def is_count_or_sum(fam, t: Task) -> bool:
    from duckgym.tasks.families import is_count_answer

    return t.answer.shape == "scalar" and (is_count_answer(fam, t.params) or t.params.get("agg") == "sum")


def verify_targeted(tasks: Sequence[Task], binding_for: Callable[[str], object] | None = None,
                    base_for: Callable[[str], Path] | None = None, half_root: Path | None = None,
                    cache=None, required: frozenset[str] = frozenset(CHANGE_THRESHOLDS)) -> TargetedReport:
    """Build the real targeted instance files recorded in each task's plan and check on every one: reference SQL
    equals the Python oracle (rows loaded from that file), every rewrite equals gold, the instance is still usable;
    flip_top changes gold, delete_relevant changes gold for count and sum answers, delete_irrelevant leaves it
    unchanged (all versus the half file it was cut from). Require full train and eval plans."""
    from duckgym.data.targeted import (
        NAMESPACES,
        REQUIRED_HIDDEN,
        TargetedSpec,
        ensure_half,
        hidden_count,
        materialize,
        unusable_reason,
    )

    binding_for = binding_for or load_binding
    base_for = base_for or paths.db_file
    rep = TargetedReport(tasks=len(tasks), required=required)
    for ns in NAMESPACES:
        rep.hidden_min[ns] = 10**9
    for t in tasks:
        b = binding_for(t.db)
        fam = get_family(t.family)
        plan = t.extra.get("hidden")
        if not plan:
            rep.too_few.append({"task_id": t.task_id, "reason": "no hidden-instance plan"})
            continue
        for ns in NAMESPACES:
            n = hidden_count(plan, ns)
            rep.hidden_min[ns] = min(rep.hidden_min[ns], n)
            if n != REQUIRED_HIDDEN[ns]:
                rep.too_few.append({"task_id": t.task_id, "namespace": ns, "hidden": n})
            for s in plan["skipped"][ns]:
                rep.skipped_slots[f"{ns}/{s['kind']}/{s['reason']}"] += 1
            for d in plan["targeted"][ns]:
                spec = TargetedSpec.from_dict(d)
                half = ensure_half(t.db, base_for(t.db), b.fact_tables(), spec.half_seed, half_root)
                path, half_gold = materialize(t.db, spec, fam, b, t.params, half, cache)
                rep.instances += 1
                con = sealed_connect(path)
                try:
                    gold = run_rows(con, t.reference_sql)
                    tables = load_tables(con, fam.needs(b, t.params))
                    checks = [("oracle", rows_agree(fam.oracle(b, t.params, tables), gold, t.answer))]
                    reason = unusable_reason(fam, b, t.params, con, gold)
                    checks.append(("usable", reason is None))
                finally:
                    con.close()
                changed = not rows_agree(gold, half_gold, t.answer)
                if spec.kind == "delete_irrelevant":
                    checks.append(("irrelevant_invariance", not changed))
                else:
                    label = spec.kind
                    if spec.kind == "delete_relevant" and is_count_or_sum(fam, t):
                        label = "delete_relevant_count_sum"
                    rep.changed[label][0] += changed
                    rep.changed[label][1] += 1
                    if not changed and label in ("flip_top", "delete_relevant_count_sum"):
                        rep.unchanged.append({"task_id": t.task_id, "family": t.family, "kind": spec.kind,
                                              "namespace": ns, "gold": repr(gold)[:80]})
                for kind, ok in checks:
                    rep.checks += 1
                    if not ok:
                        rep.by_kind[kind] += 1
                        rep.disagreements.append({"task_id": t.task_id, "db": t.db, "file": spec.name,
                                                  "kind": kind, "detail": reason if kind == "usable" else ""})
    return rep


def check_code_literal(tasks: Sequence[Task], base_for: Callable[[str], Path] | None = None) -> dict:
    """Grade the code-literal rewrite (``code_literal_sql``) of every task whose family has one with STRICT.
    Inadmissible tasks cannot be graded by STRICT and are counted apart."""
    from duckgym.graders.instances import admissible
    from duckgym.graders.strict import score

    base_for = base_for or paths.db_file
    out = {"tasks": 0, "passed": 0, "inadmissible": 0, "failures": []}
    for t in tasks:
        fam = get_family(t.family)
        literal = getattr(fam, "code_literal_sql", None)
        if literal is None:
            continue
        if not admissible(t):
            out["inadmissible"] += 1
            continue
        sql = literal(load_binding(t.db), t.params)
        if sql not in t.equivalent_sql:
            out["failures"].append({"task_id": t.task_id, "flags": ["not_an_equivalent_rewrite"]})
            out["tasks"] += 1
            continue
        res = score(t, sql, base_for(t.db), "eval")
        out["tasks"] += 1
        if res.passed:
            out["passed"] += 1
        else:
            out["failures"].append({"task_id": t.task_id, "flags": res.flags})
    return out
