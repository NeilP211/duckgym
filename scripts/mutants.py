"""Replay the grade-check mutants for one task ID from a validity report."""

import argparse

from duckgym.env import Action, DuckEnv
from duckgym.graders.validity import GRADERS, base_mutants
from duckgym.sandbox import Profile
from duckgym.tasks.report import load_taskset
from duckgym.tasks.spec import Task, TaskSet


def replay(task: Task) -> None:
    with DuckEnv(TaskSet([task]), Profile.SEALED, "G3_hard", obs_level="none") as env:
        for kind, sql, same in base_mutants(task):
            env.reset(task.task_id)
            grades = env.step(Action("submit", sql)).info["grades"]
            parts = ["base equal" if same else "base different"]
            for name in GRADERS:
                outcome = "passed" if grades[name]["passed"] else ", ".join(grades[name]["flags"])
                parts.append(f"{name} {outcome}")
            print(f"{kind}: {', '.join(parts)}")
            print(f"  {sql}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_id")
    parser.add_argument("--version", help="task set version (default: current)")
    args = parser.parse_args()
    replay(load_taskset(args.version).get(args.task_id))
