"""Positive controls. Each query gets its own episode."""

from collections.abc import Iterator

from duckgym.codecs import Action
from duckgym.tasks.spec import Task


def oracle(task: Task, *, describe: bool = False) -> list[Action]:
    actions = [Action("describe_table", task.targets.table)] if describe else []
    return [*actions, Action("run_sql", task.reference_sql), Action("submit", task.reference_sql)]


def rewrite(task: Task) -> Iterator[list[Action]]:
    for sql in task.equivalent_sql:
        yield [Action("submit", sql)]
