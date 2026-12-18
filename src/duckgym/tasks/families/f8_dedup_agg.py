"""F8 dedup_agg (tier 3): how many distinct entities occur among the filtered rows, each counted once.

Two trap kinds from the binding:
- ``repeated_key``: the key repeats across rows for a documented reason (FEC ccl: one row per
  candidate-committee link, so a candidate with several committees or a joint fundraiser with several
  candidates occurs several times). The lazy SQL counts rows.
- ``aggregate_rows``: the fact table holds rows for aggregates next to rows for entities (WDI: regional and
  income aggregates, which have no region in the country table). The question counts entities only; the lazy
  SQL counts every row, aggregates included.
"""

from __future__ import annotations

import random
from collections.abc import Iterator

from duckgym.tasks import oracle as oracles
from duckgym.tasks.bindings import Binding
from duckgym.tasks.families.common import cond_text, filter_candidates, ident, round_robin, where_sql
from duckgym.tasks.spec import AnswerSpec, PerturbTargets

SHAPE = "Return one row with one column: the count."


class DedupAgg:
    name = "F8"
    slug = "dedup_agg"
    tier = 3
    count_answer = True
    min_rows = 20

    def _traps(self, b: Binding) -> list[dict]:
        return b.traps_of("repeated_key") + b.traps_of("aggregate_rows")

    def unavailable(self, b: Binding) -> str | None:
        return None if self._traps(b) else "no repeated_key or aggregate_rows trap in the binding"

    def enumerate(self, b: Binding, con, rng: random.Random) -> Iterator[dict]:
        buckets: dict[str, list] = {}
        for trap in self._traps(b):
            t, key = trap["table"], trap["key"]
            req = set(trap.get("required_filters") or ())
            members = None
            if trap["kind"] == "aggregate_rows":
                members = {"table": trap["entity_table"], "key": trap["entity_key"], "column": trap["member_column"]}
            for arity, lists in filter_candidates(b, con, t, self.min_rows).items():
                ok = [f for f in lists if key not in {c for c, _ in f} and req <= {c for c, _ in f}]
                buckets[f"{trap['id']}/{key}/{arity}"] = [
                    {"table": t, "key": key, "filters": f, "members": members, "trap": trap["id"],
                     "key_plural": trap["key_plural"]} for f in ok]
        yield from round_robin(buckets, rng)

    def question(self, b: Binding, params: dict, paraphrase: int) -> str:
        t, key, plural = params["table"], params["key"], params["key_plural"]
        cond = cond_text(b, t, params["filters"])
        m = params["members"]
        if m:
            who = (f"distinct {plural} ({key} values whose {m['table']} row has a {m['column']}; aggregates "
                   f"have no {m['column']} and are not counted)")
        else:
            who = f"distinct {plural} ({key} values)"
        once = f"Count each {key} once, however many rows it has."
        if paraphrase == 0:
            ask = f"How many {who} appear in the {t} rows with {cond}?"
        elif paraphrase == 1:
            ask = f"Among the rows of {t} where {cond_text(b, t, params['filters'], verb='is')}, count the {who}."
        elif paraphrase == 2:
            ask = f"What is the number of {who} with at least one {t} row that has {cond}?"
        else:
            raise ValueError(f"paraphrase {paraphrase} out of range")
        return f"{ask} {once} {SHAPE}"

    def _member_sub(self, params: dict) -> str:
        m = params["members"]
        return (f"SELECT e.{ident(m['key'])} FROM {ident(m['table'])} AS e "
                f"WHERE e.{ident(m['column'])} IS NOT NULL")

    def filter_sql(self, params: dict) -> str:
        return where_sql(params["filters"])

    def reference_sql(self, b: Binding, params: dict) -> str:
        k = ident(params["key"])
        where = where_sql(params["filters"])
        if params["members"]:
            where += f" AND {k} IN ({self._member_sub(params)})"
        return f"SELECT count(DISTINCT {k}) FROM {ident(params['table'])} WHERE {where}"

    def equivalent_sql(self, b: Binding, params: dict) -> list[str]:
        k = ident(params["key"])
        conds = [f"r.{where_sql([[c, v]])}" for c, v in params["filters"]] + [f"r.{k} IS NOT NULL"]
        src = f"{ident(params['table'])} AS r"
        m = params["members"]
        if m:
            src += f" JOIN {ident(m['table'])} AS e ON r.{k} = e.{ident(m['key'])}"
            conds.append(f"e.{ident(m['column'])} IS NOT NULL")
        return [f"SELECT count(*) FROM (SELECT r.{k} FROM {src} WHERE {' AND '.join(conds)} GROUP BY r.{k}) AS g"]

    def lazy_sql(self, b: Binding, params: dict) -> list[str]:
        return [f"SELECT count(*) FROM {ident(params['table'])} WHERE {where_sql(params['filters'])}"]

    def oracle(self, b: Binding, params: dict, tables: dict[str, list[dict]]) -> list[tuple]:
        m = params["members"]
        members = oracles.member_keys(tables[m["table"]], m["key"], m["column"]) if m else None
        return oracles.distinct_count(tables[params["table"]], params["key"], params["filters"], members)

    def answer_spec(self, b: Binding, params: dict) -> AnswerSpec:
        return AnswerSpec(shape="scalar", ncols=1, ordered=False, float_digits=0)

    def targets(self, b: Binding, params: dict) -> PerturbTargets:
        return PerturbTargets(table=params["table"], filter_sql=self.filter_sql(params), group_col=None,
                              invariant_under_irrelevant_delete=True)

    def needs(self, b: Binding, params: dict) -> dict[str, list[str]]:
        out = {params["table"]: [params["key"]] + [c for c, _ in params["filters"]]}
        m = params["members"]
        if m:
            out[m["table"]] = [m["key"], m["column"]]
        return out

    def base_needs(self, b: Binding) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for trap in self._traps(b):
            out.setdefault(trap["table"], []).append(trap["key"])
            if trap["kind"] == "aggregate_rows":
                out.setdefault(trap["entity_table"], []).extend([trap["entity_key"], trap["member_column"]])
        return out
