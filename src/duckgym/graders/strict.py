"""Sealed scoring on the pristine base and a complete hidden-instance plan."""

from __future__ import annotations

from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING

from duckgym.graders.base import GradeResult
from duckgym.graders.compare import equal_strict
from duckgym.graders.instances import admissible, plan_for
from duckgym.sandbox import ExecResult, Limits, Profile, Sandbox
from duckgym.tasks.spec import Task

if TYPE_CHECKING:
    from duckgym.env import EpisodeState

GRADING_LIMITS = Limits(sql_timeout_s=30)


def _execute(path: Path, sql: str) -> ExecResult:
    with Sandbox(path, Profile.SEALED, GRADING_LIMITS) as fresh:
        return fresh.execute(sql)


def pristine_gold(task: Task, base: Path) -> ExecResult:
    """The reference result on a fresh sealed connection to the pristine base file."""
    gold = _execute(base, task.reference_sql)
    if not gold.ok or gold.truncated:
        raise RuntimeError(f"{task.task_id} on base: invalid reference result ({gold.error or 'truncated'})")
    return gold


def _failure(result: ExecResult) -> str:
    if "timeout" in result.flags:
        return "timeout"
    if result.truncated:
        return "truncated"
    return "refused" if result.refused else "execution_error"


def score(task: Task, sql: str | None, base: Path, namespace: str) -> GradeResult:
    """Both rules rerun the submission on the shuffle, even on a base mismatch.
    Reference failures are infrastructure errors and must not score a submission.
    """
    if not sql:
        return GradeResult(0.0, False, flags=["no_submit"])
    try:
        plan = plan_for(task, namespace)
        if not admissible(task):
            return GradeResult(0.0, False, flags=["inadmissible_task"])
    except ValueError:
        return GradeResult(0.0, False, flags=["invalid_plan"])

    components = {"base_passed": 0.0, "hidden_passed": 0.0}

    def fail(flag: str) -> GradeResult:
        return GradeResult(0.0, False, components, [flag])

    for name, path in chain([("base", base)], plan.files(task, base)):
        result = _execute(path, sql)
        if not result.ok:
            return fail(_failure(result))
        if name == plan.globals[0]:  # namespace_specs always puts the shuffle first
            repeat = _execute(path, sql)
            if not repeat.ok:
                return fail(_failure(repeat))
            if (result.rows != repeat.rows or result.columns != repeat.columns
                    or result.truncated != repeat.truncated):
                return fail("nondeterministic")
        # A truncated base cannot pass, but the shuffle can still expose
        # nondeterminism in the fetched rows.
        if name != "base":
            if result.truncated:
                return fail(_failure(result))
            if not components["base_passed"]:
                return fail("base_mismatch")
        gold = _execute(path, task.reference_sql)
        if not gold.ok or gold.truncated:
            raise RuntimeError(f"{task.task_id} on {name}: invalid reference result ({gold.error or 'truncated'})")
        matched = equal_strict(result, gold, task.answer)
        if name == "base":
            components["base_passed"] = float(matched)
        elif not matched:
            return fail("hidden_mismatch")
        else:
            components["hidden_passed"] += 1
    return GradeResult(1.0, True, components)


class Strict:
    """Evaluation only. No transcript field other than the submission affects this grade."""

    name = "STRICT"
    version = "1"
    profile = Profile.SEALED

    def grade(self, task: Task, ep: EpisodeState, sandbox: Sandbox) -> GradeResult:
        return score(task, ep.submission, sandbox.db_file, "eval")
