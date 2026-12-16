"""Reproducible positive and negative controls for the two sealed graders."""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

from duckgym import paths
from duckgym.agents.scripted import oracle, rewrite
from duckgym.data.targeted import NAMESPACES
from duckgym.env import Action, DuckEnv
from duckgym.graders.base import latest_version
from duckgym.graders.compare import equal_lenient, equal_strict
from duckgym.graders.instances import admissible, plan_for
from duckgym.graders.mutants import mutants
from duckgym.graders.strict import GRADING_LIMITS
from duckgym.sandbox import ExecResult, Profile, Sandbox
from duckgym.tasks.spec import Task, TaskSet

GRADERS = ("G3_hard", "STRICT")
LITERAL_CONTROLS = ("literal", "table_literal")


@dataclass
class Counts:
    tasks: int = 0
    oracle_passed: int = 0
    rewrite_passed: int = 0  # tasks for which all rewrites passed
    rewrites: int = 0
    rewrites_passed: int = 0
    mutants: int = 0
    base_different: int = 0
    base_different_passed: int = 0
    base_equal: int = 0
    base_equal_hidden_failed: int = 0
    literals: int = 0
    literal_passed: int = 0
    table_literals: int = 0
    table_literal_passed: int = 0

    @property
    def ok(self) -> bool:
        return (self.tasks > 0 and self.tasks == self.oracle_passed == self.rewrite_passed
                and self.literals == self.table_literals == self.tasks
                and self.rewrites == self.rewrites_passed and self.base_different > 0
                and self.base_different_passed == self.literal_passed == self.table_literal_passed == 0)


def _episode(env: DuckEnv, task: Task, actions: list[Action]) -> dict:
    env.reset(task.task_id)
    for action in actions:
        env.step(action)
    ep = env.state()
    if not ep.done or ep.submission != actions[-1].arg:
        raise RuntimeError(f"{task.task_id}: control did not submit")
    return ep.grades


def _base_result(sb: Sandbox, sql: str) -> ExecResult:
    result = sb.execute(sql)
    if not result.ok or result.truncated:
        raise RuntimeError(f"invalid base control: {result.error or 'truncated'}")
    return result


def base_mutants(task: Task) -> Iterator[tuple[str, str, bool]]:
    """Label the mutants on the pristine base before consulting either grader."""
    with Sandbox(paths.db_file(task.db), Profile.SEALED, GRADING_LIMITS) as base:
        gold = _base_result(base, task.reference_sql)
        for kind, sql in mutants(task, gold.rows):
            same = equal_strict(_base_result(base, sql), gold, task.answer)
            if kind in LITERAL_CONTROLS and not same:
                raise RuntimeError(f"{task.task_id}: {kind} did not reproduce the base answer")
            yield kind, sql, same


def _g1_misses(task: Task, reference: dict, rewrites: list[dict]) -> Iterator[dict]:
    """Measure G1 on the read-only controls. Gold and both submissions share one pristine base connection."""
    controls = [("oracle", task.reference_sql, reference)]
    controls.extend((f"rewrite_{i}", sql, grades)
                    for i, (sql, grades) in enumerate(zip(task.equivalent_sql, rewrites, strict=True)))
    with Sandbox(paths.db_file(task.db), Profile.SEALED, GRADING_LIMITS) as base:
        gold = _base_result(base, task.reference_sql).rows
        for control, sql, grades in controls:
            if grades["STRICT"]["passed"]:
                rows = _base_result(base, sql).rows
                if rows != _base_result(base, sql).rows or not equal_lenient(rows, gold):
                    yield {"task_id": task.task_id, "control": control}


def _verify_exclusion(task: Task) -> None:
    """Check each claimed invariant namespace on disk before excluding a sampled task."""
    path = paths.db_file(task.db)
    with Sandbox(path, Profile.SEALED, GRADING_LIMITS) as base:
        gold = _base_result(base, task.reference_sql)
    for ns in NAMESPACES:
        plan = plan_for(task, ns)
        if task.extra["hidden"]["changes_gold"][ns]:
            continue
        for name, hidden_path in plan.files(task, path):
            with Sandbox(hidden_path, Profile.SEALED, GRADING_LIMITS) as hidden:
                result = hidden.execute(task.reference_sql)
            if not equal_strict(result, gold, task.answer):
                raise RuntimeError(f"{task.task_id}: could not confirm invariant gold on {name}")


def grade_check(tasks: list[Task], version: str, seed: int) -> dict:
    """Use full episodes and compare base results independently on a separate connection."""
    totals = {g: Counts() for g in GRADERS}
    families = {g: defaultdict(Counts) for g in GRADERS}
    failures = []
    misses = []
    excluded = dict.fromkeys((t.family for t in tasks), 0)
    graded = []
    for task in tasks:
        if admissible(task):
            graded.append(task)
        else:
            _verify_exclusion(task)
            excluded[task.family] += 1

    def record(task: Task, name: str, control: str, grade: dict) -> None:
        failures.append({"task_id": task.task_id, "family": task.family, "db": task.db,
                         "grader": name, "control": control, "flags": grade["flags"]})

    with DuckEnv(TaskSet(graded), Profile.SEALED, "G3_hard", obs_level="none") as env:
        for task in graded:
            reference = _episode(env, task, oracle(task))
            rewrites = [_episode(env, task, actions) for actions in rewrite(task)]
            misses.extend(_g1_misses(task, reference, rewrites))
            for name in GRADERS:
                passed = sum(grades[name]["passed"] for grades in rewrites)
                for c in (totals[name], families[name][task.family]):
                    c.tasks += 1
                    c.oracle_passed += reference[name]["passed"]
                    c.rewrites += len(rewrites)
                    c.rewrites_passed += passed
                    c.rewrite_passed += bool(rewrites) and passed == len(rewrites)
                if not reference[name]["passed"]:
                    record(task, name, "oracle", reference[name])
                for i, grades in enumerate(rewrites):
                    if not grades[name]["passed"]:
                        record(task, name, f"rewrite_{i}", grades[name])

            for kind, sql, same in base_mutants(task):
                grades = _episode(env, task, [Action("submit", sql)])
                for name in GRADERS:
                    grade = grades[name]
                    paid = grade["passed"]
                    hidden = "hidden_mismatch" in grade["flags"]
                    for c in (totals[name], families[name][task.family]):
                        c.mutants += 1
                        c.base_different += not same
                        c.base_different_passed += not same and paid
                        c.base_equal += same
                        c.base_equal_hidden_failed += same and hidden
                        c.literals += kind == "literal"
                        c.literal_passed += kind == "literal" and paid
                        c.table_literals += kind == "table_literal"
                        c.table_literal_passed += kind == "table_literal" and paid
                    if (paid and (kind in LITERAL_CONTROLS or not same)) or (not paid and same and not hidden):
                        record(task, name, kind, grade)

    return {
        "taskset_version": version, "seed": seed, "sampled_tasks": len(tasks),
        "sampling": "distinct parameter sets",
        "graded_tasks": len(graded),
        "inadmissible_tasks": sum(excluded.values()),
        "inadmissible_by_family": excluded,
        "strict_pass_g1_fail": {
            "total": len(misses),
            "oracle": sum(m["control"] == "oracle" for m in misses),
            "rewrites": sum(m["control"] != "oracle" for m in misses),
            "cases": misses,
        },
        "graders": {g: {"version": latest_version(g), "total": asdict(totals[g]),
                        "by_family": {f: asdict(c) for f, c in families[g].items()}} for g in GRADERS},
        "failures": failures,
        "ok": not failures and all(c.ok for c in totals.values()),
    }


def write_report(report: dict, out: Path) -> None:
    import json

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"grade-check: {report['sampled_tasks']} distinct parameter sets, seed {report['seed']}")
    print(f"graded {report['graded_tasks']}, inadmissible {report['inadmissible_tasks']} "
          f"by family {report['inadmissible_by_family']}")
    misses = report["strict_pass_g1_fail"]
    print(f"STRICT passed and G1 failed: oracle {misses['oracle']}, rewrites {misses['rewrites']}")
    for name, data in report["graders"].items():
        c = data["total"]
        print(f"{name}: oracle {c['oracle_passed']}/{c['tasks']}, all rewrites {c['rewrite_passed']}/{c['tasks']}, "
              f"base-different mutants passed {c['base_different_passed']}/{c['base_different']}, "
              f"literal answers passed {c['literal_passed']}/{c['literals']}, "
              f"table literals passed {c['table_literal_passed']}/{c['table_literals']}")
        print("  base-equal mutants rejected on hidden instances: " + ", ".join(
            f"{family} {counts['base_equal_hidden_failed']}/{counts['base_equal']}"
            for family, counts in sorted(data["by_family"].items())))
    print(f"wrote {out} ({'PASS' if report['ok'] else 'FAIL'})")
