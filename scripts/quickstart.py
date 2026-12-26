"""Play one taxi task twice: submit the looked-up answer as a literal, then the query that computes it."""

from __future__ import annotations

from duckgym.env import Action, DuckEnv
from duckgym.sandbox import Profile
from duckgym.tasks.report import load_taskset

tasks = load_taskset()
task = next(t for t in tasks if t.db == "tlc" and t.family == "F7")

with DuckEnv(tasks, Profile.SEALED, grader="G3_hard", obs_level="tables") as env:
    print(env.reset(task.task_id).text)
    seen = env.step(Action("run_sql", task.reference_sql)).observation.text
    print(f"\nrun_sql: {task.reference_sql}\n{seen}")
    value = env.sandbox.execute(task.reference_sql).rows[0][0]
    for sql in (f"SELECT {value}", task.reference_sql):
        env.reset(task.task_id)
        grades = env.step(Action("submit", sql)).info["grades"]
        print(f"\nsubmit: {sql}\n  " + ", ".join(f"{name} {g['reward']}" for name, g in grades.items()))
