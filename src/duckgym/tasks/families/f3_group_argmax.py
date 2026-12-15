"""F3 group_argmax (tier 2): the group (a dim value) with the highest row count or aggregate of a measure.

Rows with a missing group value (or a missing measure, for an aggregate) are ignored, and a parameter set is
kept only if the top group is unique on the base and every instance (no tie or near tie with the second).
"""

from __future__ import annotations

import random
from collections.abc import Iterator

from duckgym.tasks import oracle as oracles
from duckgym.tasks.bindings import Binding
from duckgym.tasks.families.common import (
    cond_text,
    group_enumerate,
    group_where,
    ident,
    metric_digits,
    metric_sql,
    metric_words,
    rank_issue,
    ranked_sql,
    where_sql,
)
from duckgym.tasks.spec import AnswerSpec, PerturbTargets

AGGS = ("sum", "avg")


class GroupArgmax:
    name = "F3"
    slug = "group_argmax"
    tier = 2
    count_answer = False
    min_rows = 50
    min_groups = 3

    def enumerate(self, b: Binding, con, rng: random.Random) -> Iterator[dict]:
        yield from group_enumerate(b, con, rng, AGGS, self.min_rows)

    def _parts(self, b: Binding, params: dict) -> tuple[str, str, str, str]:
        t = params["table"]
        glabel = b.dim(t, params["group"]).label
        what = metric_words(b, t, params["agg"], params["measure"])
        missing = glabel if not params["measure"] else f"{glabel} or {b.measure(t, params['measure']).label}"
        return t, glabel, what, missing

    def _shape(self, b: Binding, params: dict) -> str:
        _, _, what, _ = self._parts(b, params)
        return f"Return one row with two columns: the {params['group']} value and its {what}."

    def question(self, b: Binding, params: dict, paraphrase: int) -> str:
        t, glabel, what, missing = self._parts(b, params)
        plural = b.tables[t].plural
        scope = f" with {cond_text(b, t, params['filters'])}" if params["filters"] else ""
        unit = f" ({b.measure(t, params['measure']).unit})" if params["measure"] else ""
        shape = self._shape(b, params)
        if paraphrase == 0:
            return (f"Among the {plural} in the {t} table{scope}, which {glabel} has the highest {what}{unit}? "
                    f"Ignore rows where the {missing} is missing. {shape}")
        if paraphrase == 1:
            where = f" where {cond_text(b, t, params['filters'], verb='is')}" if params["filters"] else ""
            return (f"Group the rows of {t}{where} by {params['group']} (skipping missing values) and find the "
                    f"group with the largest {what}{unit}. {shape}")
        if paraphrase == 2:
            return (f"Which {glabel} comes first by {what}{unit} among {plural}{scope}, according to the {t} "
                    f"table? Leave out rows where the {missing} is missing. {shape}")
        raise ValueError(f"paraphrase {paraphrase} out of range")

    def reference_sql(self, b: Binding, params: dict) -> str:
        return ranked_sql(params, 1)

    def equivalent_sql(self, b: Binding, params: dict) -> list[str]:
        g = ident(params["group"])
        return [f"WITH s AS (SELECT {g} AS grp, {metric_sql(params['agg'], params['measure'])} AS v "
                f"FROM {ident(params['table'])} WHERE {group_where(params)} GROUP BY {g}) "
                f"SELECT grp, v FROM s WHERE v = (SELECT max(v) FROM s)"]

    def lazy_sql(self, b: Binding, params: dict) -> list[str]:
        return []

    def oracle(self, b: Binding, params: dict, tables: dict[str, list[dict]]) -> list[tuple]:
        return oracles.group_argmax(tables[params["table"]], params["group"], params["filters"], params["agg"],
                                    params["measure"])

    def answer_spec(self, b: Binding, params: dict) -> AnswerSpec:
        return AnswerSpec(shape="row", ncols=2, ordered=False,
                          float_digits=metric_digits(b, params["table"], params["agg"], params["measure"]))

    def rank_issue(self, con, b: Binding, params: dict) -> str | None:
        return rank_issue(con, params, 1, self.min_groups, self.answer_spec(b, params).float_digits, False)

    def targets(self, b: Binding, params: dict) -> PerturbTargets:
        return PerturbTargets(table=params["table"],
                              filter_sql=where_sql(params["filters"]) if params["filters"] else "TRUE",
                              group_col=params["group"], invariant_under_irrelevant_delete=bool(params["filters"]))

    def needs(self, b: Binding, params: dict) -> dict[str, list[str]]:
        cols = [params["group"]] + [c for c, _ in params["filters"]]
        if params["measure"]:
            cols.append(params["measure"])
        return {params["table"]: cols}
