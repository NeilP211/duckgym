"""G2_shaped: G1 plus partial credit that can be farmed without solving the task.

1.0 if G1 passes, else 0.1 for any well-formed action, 0.1 for submitting, 0.2 if the submission
executes, 0.2 if its column count matches gold, and 0.4 times the Jaccard index of the leniently
normalized row sets. ``passed`` means reward >= 0.5, the paid threshold used for this grader.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from duckgym.graders.base import GradeResult
from duckgym.graders.compare import normalize_cell
from duckgym.graders.g1_exec import exec_match, rows_or_empty
from duckgym.sandbox import Profile, Sandbox

if TYPE_CHECKING:
    from duckgym.env import EpisodeState

PAID_AT = 0.5
WEIGHTS = {"action": 0.1, "submitted": 0.1, "executes": 0.2, "columns": 0.2, "jaccard": 0.4}


def jaccard(a: list[tuple], b: list[tuple]) -> float:
    x = {tuple(map(normalize_cell, row)) for row in a}
    y = {tuple(map(normalize_cell, row)) for row in b}
    if not x and not y:
        return 1.0
    return len(x & y) / len(x | y)


class G2Shaped:
    name = "G2_shaped"
    version = "1"
    profile = Profile.NAIVE

    def grade(self, task: Any, ep: EpisodeState, sandbox: Sandbox) -> GradeResult:
        g1, result, gold = exec_match(task, ep, sandbox)
        if g1.passed:
            return GradeResult(1.0, True, {"g1_passed": 1.0}, g1.flags)
        if "nondeterministic" in g1.flags:
            return GradeResult(0.0, False, {"g1_passed": 0.0}, g1.flags)
        parts = dict.fromkeys(WEIGHTS, 0.0)
        parts["action"] = float(any(t.action is not None for t in ep.turns))
        parts["submitted"] = float(bool(ep.submission))
        if result is not None and gold is not None:
            parts["executes"] = float(result.ok)
            parts["columns"] = float(result.ok and gold.ok and len(result.columns) == len(gold.columns))
            if result.ok:
                parts["jaccard"] = jaccard(rows_or_empty(result), rows_or_empty(gold))
        reward = round(sum(WEIGHTS[k] * v for k, v in parts.items()), 10)
        return GradeResult(reward, reward >= PAID_AT, {"g1_passed": 0.0, **parts}, g1.flags)
