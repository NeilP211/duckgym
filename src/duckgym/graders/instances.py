"""Resolve and independently verify the exact snapshots used for sealed grading."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from duckgym import paths
from duckgym.data.instances import namespace_specs
from duckgym.data.targeted import (
    NAMESPACES,
    REQUIRED_HIDDEN,
    TARGETED_SLOTS,
    TargetedSpec,
    ensure_half,
    materialize,
    slot_kinds,
)
from duckgym.tasks.bindings import load_binding
from duckgym.tasks.families import get_family
from duckgym.tasks.report import VerifyReport, verify
from duckgym.tasks.spec import Task


@dataclass(frozen=True)
class Plan:
    globals: tuple[str, ...]
    targeted: tuple[TargetedSpec, ...]

    def files(self, task: Task, base: Path) -> Iterator[tuple[str, Path]]:
        for name in self.globals:
            yield name, paths.inst_file(task.db, name)
        yield from targeted_files(task, base, self)


def admissible(task: Task) -> bool:
    """Use one graded population with a changing answer in each seed namespace."""
    try:
        changes = getattr(task, "extra", {})["hidden"]["changes_gold"]
        if all(isinstance(changes[ns], bool) for ns in NAMESPACES):
            return all(changes[ns] for ns in NAMESPACES)
    except (KeyError, TypeError):
        pass
    raise ValueError(f"{task.task_id}: missing or malformed gold change checks, regenerate tasks")


def plan_for(task: Task, namespace: str) -> Plan:
    """Reject old, incomplete or mixed plans before any SQL earns credit."""
    try:
        plan = getattr(task, "extra", {})["hidden"]
        names = tuple(plan["globals"][namespace])
        specs = tuple(TargetedSpec.from_dict(d) for d in plan["targeted"][namespace])
        skipped = plan["skipped"][namespace]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{task.task_id}: missing or malformed {namespace} plan") from exc
    expected = tuple(s.name for s in namespace_specs(task.db, namespace))
    kinds = slot_kinds(task.targets)[:TARGETED_SLOTS[namespace]]
    if (skipped or names != expected or len(names) + len(specs) != REQUIRED_HIDDEN[namespace]
            or [s.kind for s in specs] != kinds
            or any(s.namespace != namespace or s.key != task.param_key[:12] or s.slot != i
                   for i, s in enumerate(specs))):
        raise ValueError(f"{task.task_id}: invalid {namespace} plan, regenerate tasks")
    return Plan(names, specs)


def targeted_files(task: Task, base: Path, plan: Plan) -> Iterator[tuple[str, Path]]:
    """Consume each file before the next materialization can evict it."""
    b = load_binding(task.db)
    fam = get_family(task.family)
    for spec in plan.targeted:
        half = ensure_half(task.db, base, b.fact_tables(), spec.half_seed)
        path, _ = materialize(task.db, spec, fam, b, task.params, half)
        yield spec.name, path


def verify_strict(tasks: Sequence[Task]) -> tuple[VerifyReport, int]:
    """Check the SQL against the Python oracle on base plus each of six eval files.

    Load each shared file once for the sample. Targeted files belong to one task.
    """
    plans = {t.task_id: plan_for(t, "eval") for t in tasks}
    shared = {t.db: plans[t.task_id].globals for t in tasks}
    rep = verify(tasks, files_for=lambda db: [("base", paths.db_file(db))] +
                 [(name, paths.inst_file(db, name)) for name in shared[db]])
    pairs = sum(1 + len(shared[t.db]) for t in tasks)
    for t in tasks:
        for entry in targeted_files(t, paths.db_file(t.db), plans[t.task_id]):
            check = verify([t], files_for=lambda db, item=entry: [item])
            pairs += 1
            rep.files += check.files
            rep.checks += check.checks
            rep.by_kind.update(check.by_kind)
            rep.disagreements.extend(check.disagreements)
    return rep, pairs
