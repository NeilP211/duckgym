"""F9 unit_norm (tier 3): an aggregate of a measure that is stored in a scaled or per-row unit, asked in a stated unit.

Two trap kinds from the binding:
- ``scaled_units``: the column holds values in a fixed fraction of the unit named in the question (GHCN-Daily:
  TMAX and TMIN in tenths of degrees C, PRCP in tenths of mm). The binding lists the factor per value of the
  column that tells the elements apart; the reference multiplies the aggregate by it.
- ``unit_per_row``: each row's unit comes from a lookup table (FoodData Central: ``food_nutrient.amount`` is in
  ``nutrient.unit_name`` of its nutrient: G, MG or UG). The question asks for another mass unit, so the agent
  must read the nutrient's unit; the reference joins the unit table and converts with a CASE on the unit name.
The lazy SQL is the aggregate of the raw column. Every task filters one element or one nutrient, so the factor
is a constant per task and one rewrite hard-codes it.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from decimal import Decimal

from duckgym.tasks import oracle as oracles
from duckgym.tasks.bindings import Binding
from duckgym.tasks.families.common import (
    AGG_WORD,
    DIGIT_WORDS,
    cond_text,
    filter_candidates,
    ident,
    lit,
    round_robin,
    where_sql,
)
from duckgym.tasks.spec import AnswerSpec, PerturbTargets

AGG_NOUN = {"sum": "sum", "avg": "average", "max": "maximum", "min": "minimum"}


def dec_text(d: Decimal) -> str:
    """Plain decimal literal without exponent or trailing zeros (``0.000001``, ``1000``)."""
    return format(d.normalize(), "f")


class UnitNorm:
    name = "F9"
    slug = "unit_norm"
    tier = 3
    count_answer = False
    min_rows = 20

    def _traps(self, b: Binding) -> list[dict]:
        return b.traps_of("scaled_units") + b.traps_of("unit_per_row")

    def unavailable(self, b: Binding) -> str | None:
        return None if self._traps(b) else "no scaled_units or unit_per_row trap in the binding"

    # ------------------------------------------------------------------ candidates

    def enumerate(self, b: Binding, con, rng: random.Random) -> Iterator[dict]:
        buckets: dict[str, list] = {}
        for trap in self._traps(b):
            t, m = trap["table"], trap["column"]
            measure = b.measure(t, m)
            cands = filter_candidates(b, con, t, self.min_rows, measure=m)
            if trap["kind"] == "scaled_units":
                col = trap["scale_column"]
                for sc in trap["scales"]:
                    aggs = [a for a in sc["aggs"] if a in measure.aggs]
                    for arity, lists in cands.items():
                        ok = [f for f in lists if [col, sc["value"]] in f]
                        for agg in aggs:
                            buckets[f"{trap['id']}/{sc['value']}/{agg}/{arity}"] = [
                                {"table": t, "measure": m, "agg": agg, "filters": f, "trap": trap["id"],
                                 "kind": "scaled_units", "factor": sc["factor"], "unit": sc["unit"],
                                 "stored": sc["stored"], "label": sc["label"]} for f in ok]
            else:
                code = trap["code_column"]
                units = {str(k): v for k, v in con.execute(
                    f"SELECT {ident(trap['unit_key'])}, {ident(trap['unit_column'])} FROM {ident(trap['unit_table'])}"
                ).fetchall()}
                for arity, lists in cands.items():
                    for f in lists:
                        codes = [v for c, v in f if c == code]
                        if len(codes) != 1 or units.get(str(codes[0])) not in trap["units"]:
                            continue
                        src = units[str(codes[0])]
                        for dst in trap["units"]:
                            if dst == src:
                                continue
                            factor = Decimal(trap["units"][src]["grams"]) / Decimal(trap["units"][dst]["grams"])
                            for agg in measure.aggs:
                                buckets.setdefault(f"{trap['id']}/{src}/{dst}/{agg}/{arity}", []).append(
                                    {"table": t, "measure": m, "agg": agg, "filters": f, "trap": trap["id"],
                                     "kind": "unit_per_row", "from_unit": src, "to_unit": dst,
                                     "factor": dec_text(factor), "unit": trap["units"][dst]["word"],
                                     "unit_table": trap["unit_table"], "unit_key": trap["unit_key"],
                                     "unit_column": trap["unit_column"], "code_column": code})
        yield from round_robin(buckets, rng)

    # ------------------------------------------------------------------ text

    def _label(self, b: Binding, params: dict) -> str:
        if params["kind"] == "scaled_units":
            return params["label"]
        return b.measure(params["table"], params["measure"]).label

    def _note(self, params: dict) -> str:
        t, m = params["table"], params["measure"]
        if params["kind"] == "scaled_units":
            return f"The column {t}.{m} stores these values in {params['stored']}."
        return (f"The column {t}.{m} is in the unit named by {params['unit_table']}.{params['unit_column']} of its "
                f"{params['unit_table']} row ({t}.{params['code_column']} = {params['unit_table']}."
                f"{params['unit_key']}); convert it to {params['unit']}.")

    def _shape(self, b: Binding, params: dict) -> str:
        digits = DIGIT_WORDS[b.measure(params["table"], params["measure"]).float_digits]
        return (f"Return one row with one column: the {AGG_WORD[params['agg']]} {self._label(b, params)} in "
                f"{params['unit']}, to at least {digits} decimal places.")

    def question(self, b: Binding, params: dict, paraphrase: int) -> str:
        t, agg, unit = params["table"], params["agg"], params["unit"]
        label = self._label(b, params)
        plural = b.tables[t].plural
        cond = cond_text(b, t, params["filters"])
        if paraphrase == 0:
            ask = f"What is the {AGG_WORD[agg]} {label} in {unit} among the {plural} in the {t} table with {cond}?"
        elif paraphrase == 1:
            ask = (f"Over the rows of {t} where {cond_text(b, t, params['filters'], verb='is')}, compute the "
                   f"{AGG_NOUN[agg]} of {params['measure']} expressed in {unit}.")
        elif paraphrase == 2:
            ask = f"Considering only {plural} with {cond}, what is the {AGG_WORD[agg]} {label} in {unit}?"
        else:
            raise ValueError(f"paraphrase {paraphrase} out of range")
        return f"{ask} {self._note(params)} {self._shape(b, params)}"

    # ------------------------------------------------------------------ SQL

    def _case(self, b: Binding, params: dict, alias: str) -> str:
        """CASE on the unit name giving the factor from each known unit to the target unit."""
        trap = next(x for x in b.traps_of("unit_per_row") if x["id"] == params["trap"])
        dst = Decimal(trap["units"][params["to_unit"]]["grams"])
        whens = " ".join(f"WHEN {lit(u)} THEN {dec_text(Decimal(spec['grams']) / dst)}"
                         for u, spec in sorted(trap["units"].items()))
        return f"CASE {alias}.{ident(params['unit_column'])} {whens} END"

    def reference_sql(self, b: Binding, params: dict) -> str:
        t, m, agg = ident(params["table"]), ident(params["measure"]), params["agg"]
        if params["kind"] == "scaled_units":
            return f"SELECT {agg}({m}) * {params['factor']} FROM {t} WHERE {where_sql(params['filters'])}"
        conds = " AND ".join(f"f.{where_sql([[c, v]])}" for c, v in params["filters"])
        on = f"f.{ident(params['code_column'])} = u.{ident(params['unit_key'])}"
        return (f"SELECT {agg}(f.{m} * {self._case(b, params, 'u')}) FROM {t} AS f JOIN "
                f"{ident(params['unit_table'])} AS u ON {on} WHERE {conds}")

    def equivalent_sql(self, b: Binding, params: dict) -> list[str]:
        t, m, agg, k = ident(params["table"]), ident(params["measure"]), params["agg"], params["factor"]
        where = where_sql(params["filters"])
        if params["kind"] == "scaled_units":
            return [f"SELECT {agg}({m} * {k}) FROM {t} WHERE {where}",
                    f"SELECT {agg}(CASE WHEN {where} THEN {m} END) * {k} FROM {t}"]
        code = [v for c, v in params["filters"] if c == params["code_column"]][0]
        unit_sub = (f"(SELECT {self._case(b, params, 'u')} FROM {ident(params['unit_table'])} AS u "
                    f"WHERE u.{ident(params['unit_key'])} = {lit(code)})")
        return [f"SELECT {agg}({m}) * {k} FROM {t} WHERE {where}",
                f"SELECT {agg}({m} * {unit_sub}) FROM {t} WHERE {where}"]

    def lazy_sql(self, b: Binding, params: dict) -> list[str]:
        return [f"SELECT {params['agg']}({ident(params['measure'])}) FROM {ident(params['table'])} "
                f"WHERE {where_sql(params['filters'])}"]

    def oracle(self, b: Binding, params: dict, tables: dict[str, list[dict]]) -> list[tuple]:
        if params["kind"] == "scaled_units":
            trap = next(x for x in b.traps_of("scaled_units") if x["id"] == params["trap"])
            element = [v for c, v in params["filters"] if c == trap["scale_column"]][0]
            factor = Decimal(next(s["factor"] for s in trap["scales"] if s["value"] == element))
        else:
            trap = next(x for x in b.traps_of("unit_per_row") if x["id"] == params["trap"])
            code = [v for c, v in params["filters"] if c == trap["code_column"]][0]
            unit = oracles.unit_of(tables[trap["unit_table"]], trap["unit_key"], trap["unit_column"], code)
            factor = Decimal(trap["units"][unit]["grams"]) / Decimal(trap["units"][params["to_unit"]]["grams"])
        return oracles.scaled_agg(tables[params["table"]], params["measure"], params["agg"], params["filters"], factor)

    def answer_spec(self, b: Binding, params: dict) -> AnswerSpec:
        m = b.measure(params["table"], params["measure"])
        return AnswerSpec(shape="scalar", ncols=1, ordered=False, float_digits=m.float_digits)

    def targets(self, b: Binding, params: dict) -> PerturbTargets:
        return PerturbTargets(table=params["table"], filter_sql=where_sql(params["filters"]), group_col=None,
                              invariant_under_irrelevant_delete=True)

    def needs(self, b: Binding, params: dict) -> dict[str, list[str]]:
        out = {params["table"]: [c for c, _ in params["filters"]] + [params["measure"]]}
        if params["kind"] == "unit_per_row":
            out[params["unit_table"]] = [params["unit_key"], params["unit_column"]]
        return out

    def base_needs(self, b: Binding) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for trap in b.traps_of("unit_per_row"):
            out.setdefault(trap["unit_table"], []).extend([trap["unit_key"], trap["unit_column"]])
        return out
