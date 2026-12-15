"""F4 topk_list (tier 2, ordered): the k groups with the highest row count or aggregate, in order.

The question states the tie-break (group value ascending). A parameter set is kept only if rank k and k+1
differ on the base and every instance; for non-integer metrics no two adjacent ranks inside the list may be
within the comparison tolerance either, so summation order cannot change the order.
"""

from __future__ import annotations

import random
from collections.abc import Iterator

from duckgym.tasks import oracle as oracles
from duckgym.tasks.bindings import Binding
from duckgym.tasks.families.common import (
    DIGIT_WORDS,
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
KS = (3, 5)


class TopkList:
    name = "F4"
    slug = "topk_list"
    tier = 2
    count_answer = False
    min_rows = 50

    def enumerate(self, b: Binding, con, rng: random.Random) -> Iterator[dict]:
        for params in group_enumerate(b, con, rng, AGGS, self.min_rows):
            yield {**params, "k": rng.choice(KS)}

    def _shape(self, b: Binding, params: dict) -> str:
        what = metric_words(b, params["table"], params["agg"], params["measure"])
        g = params["group"]
        return (f"Return {params['k']} rows with two columns, ordered by the {what} from highest to lowest and then "
                f"by {g} ascending: the {g} value and its {what}.")

    def question(self, b: Binding, params: dict, paraphrase: int) -> str:
        t, k = params["table"], params["k"]
        glabel = b.dim(t, params["group"]).label
        what = metric_words(b, t, params["agg"], params["measure"])
        missing = glabel if not params["measure"] else f"{glabel} or {b.measure(t, params['measure']).label}"
        unit = f" ({b.measure(t, params['measure']).unit})" if params["measure"] else ""
        plural = b.tables[t].plural
        scope = f" with {cond_text(b, t, params['filters'])}" if params["filters"] else ""
        shape = self._shape(b, params)
        if paraphrase == 0:
            return (f"List the top {DIGIT_WORDS[k]} values of {glabel} by {what}{unit} among the {plural} in the {t} "
                    f"table{scope}. Ignore rows where the {missing} is missing. {shape}")
        if paraphrase == 1:
            where = f" where {cond_text(b, t, params['filters'], verb='is')}" if params["filters"] else ""
            return (f"Group the rows of {t}{where} by {params['group']} (skipping missing values) and give the "
                    f"{DIGIT_WORDS[k]} groups with the largest {what}{unit}. {shape}")
        if paraphrase == 2:
            return (f"Which {DIGIT_WORDS[k]} values of {glabel} rank highest by {what}{unit} among {plural}{scope}, "
                    f"according to the {t} table? Leave out rows where the {missing} is missing. {shape}")
        raise ValueError(f"paraphrase {paraphrase} out of range")

    def reference_sql(self, b: Binding, params: dict) -> str:
        return ranked_sql(params, params["k"])

    def equivalent_sql(self, b: Binding, params: dict) -> list[str]:
        g = ident(params["group"])
        m = metric_sql(params["agg"], params["measure"])
        return [f"SELECT grp, v FROM (SELECT {g} AS grp, {m} AS v, row_number() OVER (ORDER BY {m} DESC, {g} ASC) "
                f"AS rn FROM {ident(params['table'])} WHERE {group_where(params)} GROUP BY {g}) "
                f"WHERE rn <= {int(params['k'])} ORDER BY rn"]

    def lazy_sql(self, b: Binding, params: dict) -> list[str]:
        return []

    def oracle(self, b: Binding, params: dict, tables: dict[str, list[dict]]) -> list[tuple]:
        return oracles.topk(tables[params["table"]], params["group"], params["filters"], params["agg"],
                            params["measure"], params["k"])

    def answer_spec(self, b: Binding, params: dict) -> AnswerSpec:
        return AnswerSpec(shape="table", ncols=2, ordered=True,
                          float_digits=metric_digits(b, params["table"], params["agg"], params["measure"]))

    def rank_issue(self, con, b: Binding, params: dict) -> str | None:
        return rank_issue(con, params, params["k"], params["k"] + 1, self.answer_spec(b, params).float_digits,
                          strict_inside=params["agg"] != "count")

    def targets(self, b: Binding, params: dict) -> PerturbTargets:
        return PerturbTargets(table=params["table"],
                              filter_sql=where_sql(params["filters"]) if params["filters"] else "TRUE",
                              group_col=params["group"], invariant_under_irrelevant_delete=bool(params["filters"]))

    def needs(self, b: Binding, params: dict) -> dict[str, list[str]]:
        cols = [params["group"]] + [c for c, _ in params["filters"]]
        if params["measure"]:
            cols.append(params["measure"])
        return {params["table"]: cols}
