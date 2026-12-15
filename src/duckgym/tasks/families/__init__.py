"""Task family registry. A family turns a binding into parameter sets, questions, SQL and a Python oracle."""

from __future__ import annotations

from duckgym.tasks.families.f1_count_filter import CountFilter
from duckgym.tasks.families.f2_agg_filter import AggFilter

FAMILIES = {f.name: f for f in (CountFilter(), AggFilter())}


def get_family(name: str):
    try:
        return FAMILIES[name]
    except KeyError:
        raise KeyError(f"unknown or not yet built family {name!r}; built: {', '.join(FAMILIES)}") from None
