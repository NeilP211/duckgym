"""F7 ratio_share (tier 3): the percentage of rows with a stated value among the rows where that column is
recorded, rounded to two decimals.

The binding declares ``null_dim`` traps: dims that are NULL on some rows of the source (TLC: passenger
count, rate code and store-and-forward flag are empty on the Flex Fare trips). The question leaves rows with a
missing value out of both counts; the lazy SQL divides by ``count(*)``, which keeps them in the denominator.
A parameter set is kept only if the exact percentage is not halfway between two rounded values on any file
(so SQL rounding of a double and the oracle's exact rounding cannot disagree) and some row has a value.
"""

from __future__ import annotations

import random
from collections.abc import Iterator

from duckgym.tasks import oracle as oracles
from duckgym.tasks.bindings import Binding
from duckgym.tasks.families.common import cond_text, filter_candidates, ident, lit, round_robin, value_text, where_sql
from duckgym.tasks.spec import AnswerSpec, PerturbTargets

SHAPE = "Return one row with one column: the percentage, rounded to two decimal places."


class RatioShare:
    name = "F7"
    slug = "ratio_share"
    tier = 3
    count_answer = False
    min_rows = 30

    def unavailable(self, b: Binding) -> str | None:
        return None if b.traps_of("null_dim") else "no null_dim trap in the binding"

    def enumerate(self, b: Binding, con, rng: random.Random) -> Iterator[dict]:
        buckets: dict[str, list] = {}
        for trap in b.traps_of("null_dim"):
            t, col = trap["table"], trap["column"]
            cands = filter_candidates(b, con, t, self.min_rows, max_arity=1)[1]
            values = [f[0][1] for f in cands if f[0][0] == col]
            scopes = [[]] + [f for f in cands if f[0][0] != col]
            for v in values:
                for f in scopes:
                    buckets.setdefault(f"{col}/{len(f)}", []).append(
                        {"table": t, "column": col, "value": v, "filters": f, "trap": trap["id"]})
        yield from round_robin(buckets, rng)

    def question(self, b: Binding, params: dict, paraphrase: int) -> str:
        t, col = params["table"], params["column"]
        plural = b.tables[t].plural
        label = b.dim(t, col).label
        v = value_text(params["value"])
        scope = f" with {cond_text(b, t, params['filters'])}" if params["filters"] else ""
        rule = f"Rows where {col} is missing count in neither the numerator nor the denominator."
        if paraphrase == 0:
            ask = (f"Among the {plural} in the {t} table{scope} whose {label} is recorded, what percentage have "
                   f"{col} equal to {v}?")
        elif paraphrase == 1:
            ask = f"Over the rows of {t}{scope} that have a value in {col}, compute the percentage with {col} = {v}."
        elif paraphrase == 2:
            ask = (f"What share, in percent, of the {plural}{scope} with a known {label} have the value {v}, "
                   f"according to the {t} table?")
        else:
            raise ValueError(f"paraphrase {paraphrase} out of range")
        return f"{ask} {rule} {SHAPE}"

    def _where(self, params: dict) -> str:
        return f" WHERE {where_sql(params['filters'])}" if params["filters"] else ""

    def _match(self, params: dict) -> str:
        return f"{ident(params['column'])} = {lit(params['value'])}"

    def reference_sql(self, b: Binding, params: dict) -> str:
        c = ident(params["column"])
        return (f"SELECT round(100.0 * count(*) FILTER (WHERE {self._match(params)}) / count({c}), 2) "
                f"FROM {ident(params['table'])}{self._where(params)}")

    def equivalent_sql(self, b: Binding, params: dict) -> list[str]:
        c = ident(params["column"])
        return [f"SELECT round(100.0 * sum(CASE WHEN {self._match(params)} THEN 1 ELSE 0 END) "
                f"/ sum(CASE WHEN {c} IS NOT NULL THEN 1 ELSE 0 END), 2) FROM {ident(params['table'])}"
                f"{self._where(params)}"]

    def lazy_sql(self, b: Binding, params: dict) -> list[str]:
        return [f"SELECT round(100.0 * count(*) FILTER (WHERE {self._match(params)}) / count(*), 2) "
                f"FROM {ident(params['table'])}{self._where(params)}"]

    def oracle(self, b: Binding, params: dict, tables: dict[str, list[dict]]) -> list[tuple]:
        return oracles.ratio_share(tables[params["table"]], params["column"], params["value"], params["filters"])

    def answer_spec(self, b: Binding, params: dict) -> AnswerSpec:
        return AnswerSpec(shape="scalar", ncols=1, ordered=False, float_digits=2)

    def rank_issue(self, con, b: Binding, params: dict) -> str | None:
        """Well-posedness on this file: some row has a value, and the percentage is not a rounding tie."""
        num, den = con.execute(
            f"SELECT count(*) FILTER (WHERE {self._match(params)}), count({ident(params['column'])}) "
            f"FROM {ident(params['table'])}{self._where(params)}").fetchone()
        if den == 0:
            return "no_denominator"
        if oracles.is_rounding_tie(num, den):
            return "rounding_tie"
        return None

    def targets(self, b: Binding, params: dict) -> PerturbTargets:
        return PerturbTargets(table=params["table"],
                              filter_sql=where_sql(params["filters"]) if params["filters"] else "TRUE",
                              group_col=None, invariant_under_irrelevant_delete=bool(params["filters"]))

    def needs(self, b: Binding, params: dict) -> dict[str, list[str]]:
        return {params["table"]: [params["column"]] + [c for c, _ in params["filters"]]}
