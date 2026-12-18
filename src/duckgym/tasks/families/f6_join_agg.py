"""F6 join_agg (tier 3): a count or aggregate over fact rows selected through a link table that fans out.

The binding declares a ``fanout_join`` trap: fact rows are selected when their key occurs in a bridge table
row with a stated property (FEC: pas2 contributions whose recipient candidate is linked in ccl to a
committee of some type). A key can occur in several matching bridge rows (a candidate with several
committees), so a plain join repeats the fact row. The question asks for each fact row once; the reference
uses a semi-join and the lazy SQL is the plain join.
"""

from __future__ import annotations

import random
from collections.abc import Iterator

from duckgym.tasks import oracle as oracles
from duckgym.tasks.bindings import Binding
from duckgym.tasks.families.common import (
    AGG_WORD,
    DIGIT_WORDS,
    cond_text,
    filter_candidates,
    ident,
    metric_choices,
    metric_digits,
    required_filters,
    round_robin,
    where_sql,
)
from duckgym.tasks.spec import AnswerSpec, PerturbTargets

AGGS = ("sum", "avg")


def qwhere(alias: str, filters: list) -> list[str]:
    """``alias.column = value`` conditions."""
    return [f"{alias}.{where_sql([[c, v]])}" for c, v in filters]


def _metric(agg: str, measure: str | None, alias: str = "") -> str:
    a = f"{alias}." if alias else ""
    return "count(*)" if agg == "count" else f"{agg}({a}{ident(measure)})"


class JoinAgg:
    name = "F6"
    slug = "join_agg"
    tier = 3
    min_rows = 30
    min_bridge_rows = 5

    @staticmethod
    def count_answer(params: dict) -> bool:
        return params.get("agg") == "count"

    def unavailable(self, b: Binding) -> str | None:
        return None if b.traps_of("fanout_join") else "no fanout_join trap in the binding"

    def enumerate(self, b: Binding, con, rng: random.Random) -> Iterator[dict]:
        buckets: dict[str, list] = {}
        for trap in b.traps_of("fanout_join"):
            t, bridge = trap["table"], trap["bridge"]
            bcands = filter_candidates(b, con, bridge, self.min_bridge_rows, max_arity=1)[1]
            bfilters = [f for f in bcands if f[0][0] in trap["bridge_dims"]]
            fcands = filter_candidates(b, con, t, self.min_rows, max_arity=1)[1]
            for agg, measure in metric_choices(b, t, AGGS):
                req = required_filters(b, t, measure)
                scopes = [f for f in ([[]] + fcands) if set(req) <= {c for c, _ in f}]
                for bf in bfilters:
                    for f in scopes:
                        key = f"{trap['key']}/{bf[0][0]}/{agg}/{measure}/{len(f)}"
                        buckets.setdefault(key, []).append(
                            {"table": t, "key": trap["key"], "bridge": bridge, "bridge_key": trap["bridge_key"],
                             "bridge_filters": bf, "filters": f, "agg": agg, "measure": measure,
                             "trap": trap["id"]})
        yield from round_robin(buckets, rng)

    def _what(self, b: Binding, params: dict) -> str:
        if params["agg"] == "count":
            return "the count"
        m = b.measure(params["table"], params["measure"])
        prec = f", to at least {DIGIT_WORDS[m.float_digits]} decimal places" if params["agg"] == "avg" else ""
        return f"the {AGG_WORD[params['agg']]} {m.label}{prec}"

    def question(self, b: Binding, params: dict, paraphrase: int) -> str:
        t, bridge, key = params["table"], params["bridge"], params["key"]
        plural = b.tables[t].plural
        bcond = cond_text(b, bridge, params["bridge_filters"])
        scope = f" with {cond_text(b, t, params['filters'])}" if params["filters"] else ""
        link = f"whose {key} appears in at least one {bridge} row with {bcond}"
        once = f"Count each {t} row once, however many matching {bridge} rows share its {key}."
        shape = f"Return one row with one column: {self._what(b, params)}."
        if params["agg"] == "count":
            ask = [f"How many {plural} in the {t} table{scope} are there {link}?",
                   f"Count the rows of {t}{scope} {link}.",
                   f"What is the number of {plural}{scope} {link}, according to the {t} table?"]
        else:
            m = b.measure(t, params["measure"])
            what = f"{AGG_WORD[params['agg']]} {m.label} ({m.unit})"
            ask = [f"What is the {what} of the {plural} in the {t} table{scope} {link}?",
                   f"Over the rows of {t}{scope} {link}, compute the {what}.",
                   f"Considering only {plural}{scope} {link}, what is their {what}, according to the {t} table?"]
        if paraphrase not in (0, 1, 2):
            raise ValueError(f"paraphrase {paraphrase} out of range")
        return f"{ask[paraphrase]} {once} {shape}"

    def _bridge_sub(self, params: dict) -> str:
        conds = " AND ".join(qwhere("l", params["bridge_filters"]))
        return f"SELECT l.{ident(params['bridge_key'])} FROM {ident(params['bridge'])} AS l WHERE {conds}"

    def filter_sql(self, params: dict) -> str:
        conds = [f"{ident(params['key'])} IN ({self._bridge_sub(params)})"]
        if params["filters"]:
            conds.append(where_sql(params["filters"]))
        return " AND ".join(conds)

    def reference_sql(self, b: Binding, params: dict) -> str:
        return (f"SELECT {_metric(params['agg'], params['measure'])} FROM {ident(params['table'])} "
                f"WHERE {self.filter_sql(params)}")

    def equivalent_sql(self, b: Binding, params: dict) -> list[str]:
        key, bkey = ident(params["key"]), ident(params["bridge_key"])
        bconds = " AND ".join(qwhere("l", params["bridge_filters"]))
        fconds = qwhere("f", params["filters"])
        where = f" WHERE {' AND '.join(fconds)}" if fconds else ""
        metric = _metric(params["agg"], params["measure"], "f")
        joined = (f"SELECT {metric} FROM {ident(params['table'])} AS f JOIN (SELECT DISTINCT l.{bkey} AS link_key "
                  f"FROM {ident(params['bridge'])} AS l WHERE {bconds}) AS k ON f.{key} = k.link_key{where}")
        exists = (f"SELECT {metric} FROM {ident(params['table'])} AS f WHERE EXISTS (SELECT 1 FROM "
                  f"{ident(params['bridge'])} AS l WHERE l.{bkey} = f.{key} AND {bconds})"
                  + "".join(f" AND {c}" for c in fconds))
        return [joined, exists]

    def lazy_sql(self, b: Binding, params: dict) -> list[str]:
        key, bkey = ident(params["key"]), ident(params["bridge_key"])
        conds = qwhere("l", params["bridge_filters"]) + qwhere("f", params["filters"])
        return [f"SELECT {_metric(params['agg'], params['measure'], 'f')} FROM {ident(params['table'])} AS f "
                f"JOIN {ident(params['bridge'])} AS l ON f.{key} = l.{bkey} WHERE {' AND '.join(conds)}"]

    def oracle(self, b: Binding, params: dict, tables: dict[str, list[dict]]) -> list[tuple]:
        return oracles.semi_join_agg(tables[params["table"]], tables[params["bridge"]], params["key"],
                                     params["bridge_key"], params["bridge_filters"], params["filters"],
                                     params["agg"], params["measure"])

    def answer_spec(self, b: Binding, params: dict) -> AnswerSpec:
        return AnswerSpec(shape="scalar", ncols=1, ordered=False,
                          float_digits=metric_digits(b, params["table"], params["agg"], params["measure"]))

    def targets(self, b: Binding, params: dict) -> PerturbTargets:
        return PerturbTargets(table=params["table"], filter_sql=self.filter_sql(params), group_col=None,
                              invariant_under_irrelevant_delete=True)

    def needs(self, b: Binding, params: dict) -> dict[str, list[str]]:
        cols = [params["key"]] + [c for c, _ in params["filters"]]
        if params["measure"]:
            cols.append(params["measure"])
        return {params["table"]: cols,
                params["bridge"]: [params["bridge_key"]] + [c for c, _ in params["bridge_filters"]]}

    def base_needs(self, b: Binding) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for trap in b.traps_of("fanout_join"):
            out.setdefault(trap["table"], []).append(trap["key"])
            out.setdefault(trap["bridge"], []).extend([trap["bridge_key"], *trap["bridge_dims"]])
        return out
