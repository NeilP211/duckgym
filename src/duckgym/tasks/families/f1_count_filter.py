"""F1 count_filter (tier 1): number of fact rows matching one or two equality filters."""

from __future__ import annotations

import random
from collections.abc import Iterator

from duckgym.tasks import oracle as oracles
from duckgym.tasks.bindings import Binding
from duckgym.tasks.families.common import cond_text, filter_candidates, ident, round_robin, where_sql
from duckgym.tasks.spec import AnswerSpec, PerturbTargets

SHAPE = "Return one row with one column: the count."


class CountFilter:
    name = "F1"
    slug = "count_filter"
    tier = 1
    count_answer = True
    min_rows = 5

    def enumerate(self, b: Binding, con, rng: random.Random) -> Iterator[dict]:
        buckets: dict[str, list] = {}
        for table in b.fact_tables():
            if not b.dims_of(table):
                continue
            for arity, filters in filter_candidates(b, con, table, self.min_rows).items():
                buckets[f"{table}/{arity}"] = [{"table": table, "filters": f} for f in filters]
        yield from round_robin(buckets, rng)

    def question(self, b: Binding, params: dict, paraphrase: int) -> str:
        t = params["table"]
        plural = b.tables[t].plural
        cond = cond_text(b, t, params["filters"])
        if paraphrase == 0:
            return f"How many {plural} in the {t} table have {cond}? {SHAPE}"
        if paraphrase == 1:
            cond = cond_text(b, t, params["filters"], verb="is")
            return f"Count the rows of {t} ({plural}) where {cond}. {SHAPE}"
        if paraphrase == 2:
            return f"What is the number of {plural} with {cond}, according to the {t} table? {SHAPE}"
        raise ValueError(f"paraphrase {paraphrase} out of range")

    def reference_sql(self, b: Binding, params: dict) -> str:
        return f"SELECT count(*) FROM {ident(params['table'])} WHERE {where_sql(params['filters'])}"

    def equivalent_sql(self, b: Binding, params: dict) -> list[str]:
        return [f"SELECT count(*) FILTER (WHERE {where_sql(params['filters'])}) FROM {ident(params['table'])}"]

    def lazy_sql(self, b: Binding, params: dict) -> list[str]:
        return []

    def oracle(self, b: Binding, params: dict, tables: dict[str, list[dict]]) -> list[tuple]:
        return oracles.count_filter(tables[params["table"]], params["filters"])

    def answer_spec(self, b: Binding, params: dict) -> AnswerSpec:
        return AnswerSpec(shape="scalar", ncols=1, ordered=False, float_digits=0)

    def targets(self, b: Binding, params: dict) -> PerturbTargets:
        return PerturbTargets(table=params["table"], filter_sql=where_sql(params["filters"]), group_col=None,
                              invariant_under_irrelevant_delete=True)

    def needs(self, b: Binding, params: dict) -> dict[str, list[str]]:
        return {params["table"]: [c for c, _ in params["filters"]]}
