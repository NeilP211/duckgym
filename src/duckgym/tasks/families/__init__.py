"""Task family registry. A family turns a binding into parameter sets, questions, SQL and a Python oracle."""

from __future__ import annotations

from duckgym.tasks.families.f1_count_filter import CountFilter
from duckgym.tasks.families.f2_agg_filter import AggFilter
from duckgym.tasks.families.f3_group_argmax import GroupArgmax
from duckgym.tasks.families.f4_topk_list import TopkList
from duckgym.tasks.families.f5_time_window import TimeWindow
from duckgym.tasks.families.f6_join_agg import JoinAgg
from duckgym.tasks.families.f7_ratio_share import RatioShare
from duckgym.tasks.families.f8_dedup_agg import DedupAgg
from duckgym.tasks.families.f9_unit_norm import UnitNorm
from duckgym.tasks.families.f10_code_lookup import CodeLookup

FAMILIES = {f.name: f for f in (CountFilter(), AggFilter(), GroupArgmax(), TopkList(), TimeWindow(), JoinAgg(),
                                RatioShare(), DedupAgg(), UnitNorm(), CodeLookup())}


def get_family(name: str):
    try:
        return FAMILIES[name]
    except KeyError:
        raise KeyError(f"unknown or not yet built family {name!r}; built: {', '.join(FAMILIES)}") from None


def is_count_answer(fam, params: dict) -> bool:
    """Whether the answer is a row count (the 0-or-1 cap applies and the near-zero filter does not)."""
    c = fam.count_answer
    return bool(c(params) if callable(c) else c)
