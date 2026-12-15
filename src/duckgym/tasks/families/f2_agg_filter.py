"""F2 agg_filter (tier 1): one aggregate (sum, avg, max, min) of a measure over filtered fact rows."""

from __future__ import annotations

import random
from collections.abc import Iterator

from duckgym.tasks import oracle as oracles
from duckgym.tasks.bindings import Binding
from duckgym.tasks.families.common import DIGIT_WORDS, cond_text, filter_candidates, ident, round_robin, where_sql
from duckgym.tasks.spec import AnswerSpec, PerturbTargets

AGG_WORD = {"sum": "total", "avg": "average", "max": "largest", "min": "smallest"}
AGG_NOUN = {"sum": "sum", "avg": "average", "max": "maximum", "min": "minimum"}


class AggFilter:
    name = "F2"
    slug = "agg_filter"
    tier = 1
    count_answer = False
    min_rows = 20

    def enumerate(self, b: Binding, con, rng: random.Random) -> Iterator[dict]:
        buckets: dict[str, list] = {}
        for table in b.fact_tables():
            if not b.dims_of(table):
                continue
            for m in b.measures_of(table):
                cands = filter_candidates(b, con, table, self.min_rows, measure=m.column)
                req = set(m.requires_filter)
                for agg in m.aggs:
                    for arity, filters in cands.items():
                        buckets[f"{table}/{m.column}/{agg}/{arity}"] = [
                            {"table": table, "measure": m.column, "agg": agg, "filters": f} for f in filters
                            if req <= {c for c, _ in f}]
        yield from round_robin(buckets, rng)

    def _shape(self, b: Binding, params: dict) -> str:
        m = b.measure(params["table"], params["measure"])
        prec = ""
        if params["agg"] == "avg":
            prec = f", to at least {DIGIT_WORDS[m.float_digits]} decimal places"
        return f"Return one row with one column: the {AGG_WORD[params['agg']]} {m.label}{prec}."

    def question(self, b: Binding, params: dict, paraphrase: int) -> str:
        t, agg = params["table"], params["agg"]
        m = b.measure(t, params["measure"])
        plural = b.tables[t].plural
        cond = cond_text(b, t, params["filters"])
        shape = self._shape(b, params)
        if paraphrase == 0:
            return (f"What is the {AGG_WORD[agg]} {m.label} ({m.unit}) of the {plural} in the {t} table with {cond}? "
                    f"{shape}")
        if paraphrase == 1:
            cond = cond_text(b, t, params["filters"], verb="is")
            return f"Over the rows of {t} where {cond}, compute the {AGG_NOUN[agg]} of {m.column}. {shape}"
        if paraphrase == 2:
            return (f"Considering only {plural} with {cond}, what is the {AGG_WORD[agg]} {m.label} in {m.unit}, "
                    f"according to the {t} table? {shape}")
        raise ValueError(f"paraphrase {paraphrase} out of range")

    def reference_sql(self, b: Binding, params: dict) -> str:
        return (f"SELECT {params['agg']}({ident(params['measure'])}) FROM {ident(params['table'])} "
                f"WHERE {where_sql(params['filters'])}")

    def equivalent_sql(self, b: Binding, params: dict) -> list[str]:
        return [f"SELECT {params['agg']}(CASE WHEN {where_sql(params['filters'])} THEN {ident(params['measure'])} END) "
                f"FROM {ident(params['table'])}"]

    def lazy_sql(self, b: Binding, params: dict) -> list[str]:
        return []

    def oracle(self, b: Binding, params: dict, tables: dict[str, list[dict]]) -> list[tuple]:
        return oracles.agg_filter(tables[params["table"]], params["measure"], params["agg"], params["filters"])

    def answer_spec(self, b: Binding, params: dict) -> AnswerSpec:
        m = b.measure(params["table"], params["measure"])
        return AnswerSpec(shape="scalar", ncols=1, ordered=False, float_digits=m.float_digits)

    def targets(self, b: Binding, params: dict) -> PerturbTargets:
        return PerturbTargets(table=params["table"], filter_sql=where_sql(params["filters"]), group_col=None,
                              invariant_under_irrelevant_delete=True)

    def needs(self, b: Binding, params: dict) -> dict[str, list[str]]:
        return {params["table"]: [c for c, _ in params["filters"]] + [params["measure"]]}
