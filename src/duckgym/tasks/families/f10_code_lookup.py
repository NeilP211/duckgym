"""F10 code_lookup (tier 4): the question names an entity by its name in a lookup table; the agent must find its
code (or codes) there and then aggregate the fact rows that carry it.

The pairs come from the binding: a ``joins`` entry from a fact column to a lookup table's code column, where the
binding lists that table under ``lookups``. The name must match exactly, and every lookup row with that name
counts. Names were chosen where a shortcut gives another answer on the base data:
- ``first_code``: the name has several codes (FEC: one person with a candidate id per office; TLC: Corona is
  zones 56 and 57), and the lazy SQL keeps only the first code;
- ``substring``: the name is part of other names (Niger in Nigeria, Astoria in Astoria Park), and the lazy SQL
  matches it with ``ILIKE '%name%'``.
Lookup tables are dimension tables, copied whole into every instance, so a query that hard-codes the codes found
for the name is allowed by the contract; ``code_literal_sql`` is that rewrite and is one of the equivalent rewrites.
"""

from __future__ import annotations

import random
from collections.abc import Iterator

from duckgym.tasks import oracle as oracles
from duckgym.tasks.bindings import Binding, Lookup
from duckgym.tasks.families.common import (
    AGG_WORD,
    DIGIT_WORDS,
    cond_text,
    filter_candidates,
    fit_value,
    ident,
    lit,
    metric_choices,
    metric_digits,
    required_filters,
    round_robin,
    where_sql,
)
from duckgym.tasks.spec import AnswerSpec, PerturbTargets

AGGS = ("sum", "avg")
# Lazy kinds need more than TRAP_FACTOR extra rows to move a count past the trap-active rule.
MIN_EXTRA_ROWS = 11


def lookup_pairs(b: Binding) -> list[tuple[str, str, Lookup]]:
    """(fact table, fact column, lookup) for every join from a fact column to a lookup table's code column."""
    out = []
    facts = set(b.fact_tables())
    for j in b.joins:
        lt, lc = j.left.split(".", 1)
        rt, rc = j.right.split(".", 1)
        if lt not in facts:
            continue
        for lk in b.lookups:
            if lk.table == rt and lk.code_column == rc:
                out.append((lt, lc, lk))
    return out


class CodeLookup:
    name = "F10"
    slug = "code_lookup"
    tier = 4
    min_rows = 20

    @staticmethod
    def count_answer(params: dict) -> bool:
        return params.get("agg") == "count"

    def unavailable(self, b: Binding) -> str | None:
        return None if lookup_pairs(b) else "no join from a fact table to a lookup table"

    def _names(self, con, t: str, col: str, lk: Lookup) -> list[tuple[str, list, str]]:
        """(name, codes, lazy kind) for the names whose rows reach ``min_rows`` fact rows and where a shortcut
        changes the selected rows by at least MIN_EXTRA_ROWS."""
        code, nm = ident(lk.code_column), ident(lk.name_column)
        sql = f"""
            WITH used AS (SELECT {ident(col)} AS code, count(*) AS n FROM {ident(t)}
                          WHERE {ident(col)} IS NOT NULL GROUP BY 1),
            per_code AS (SELECT DISTINCT l.{nm} AS nm, l.{code} AS code FROM {ident(lk.table)} AS l
                         WHERE l.{nm} IS NOT NULL AND l.{code} IS NOT NULL),
            names AS (SELECT p.nm, list(p.code ORDER BY p.code) AS codes,
                             sum(coalesce(u.n, 0)) AS n_rows,
                             sum(coalesce(u.n, 0)) - max(CASE WHEN p.code = (SELECT min(q.code) FROM per_code AS q
                                 WHERE q.nm = p.nm) THEN coalesce(u.n, 0) ELSE 0 END) AS other_code_rows
                      FROM per_code AS p LEFT JOIN used AS u ON u.code = p.code GROUP BY p.nm),
            cand AS (SELECT * FROM names WHERE n_rows >= {int(self.min_rows)})
            SELECT c.nm, c.codes, c.other_code_rows,
                   coalesce(sum(n2.n_rows) FILTER (WHERE n2.nm <> c.nm), 0) AS extra_rows
            FROM cand AS c LEFT JOIN names AS n2 ON contains(lower(n2.nm), lower(c.nm))
            GROUP BY c.nm, c.codes, c.other_code_rows ORDER BY c.nm"""
        out = []
        for name, codes, other_rows, extra_rows in con.execute(sql).fetchall():
            if not fit_value(name):
                continue
            if len(codes) >= 2 and other_rows >= MIN_EXTRA_ROWS:
                out.append((name, list(codes), "first_code"))
            elif extra_rows >= MIN_EXTRA_ROWS:
                out.append((name, list(codes), "substring"))
        return out

    def enumerate(self, b: Binding, con, rng: random.Random) -> Iterator[dict]:
        buckets: dict[str, list] = {}
        for t, col, lk in lookup_pairs(b):
            names = self._names(con, t, col, lk)
            if not names:
                continue
            cands = filter_candidates(b, con, t, self.min_rows, max_arity=1)[1]
            for agg, measure in metric_choices(b, t, AGGS):
                req = [c for c in required_filters(b, t, measure) if c != col]
                if len(req) > 1:
                    continue
                scopes = [f for f in cands if f[0][0] in req] if req else [[]]
                for name, codes, lazy in names:
                    key = f"{t}.{col}/{agg}/{measure}/{lazy}"
                    for f in scopes:
                        buckets.setdefault(key, []).append(
                            {"table": t, "code_column": col, "lookup": {"table": lk.table, "code": lk.code_column,
                                                                       "name": lk.name_column},
                             "name": name, "codes": codes, "filters": f, "agg": agg, "measure": measure,
                             "lazy": lazy})
        yield from round_robin(buckets, rng)

    # ------------------------------------------------------------------ text

    def _what(self, b: Binding, params: dict) -> str:
        if params["agg"] == "count":
            return "the count"
        m = b.measure(params["table"], params["measure"])
        prec = f", to at least {DIGIT_WORDS[m.float_digits]} decimal places" if params["agg"] == "avg" else ""
        return f"the {AGG_WORD[params['agg']]} {m.label}{prec}"

    def question(self, b: Binding, params: dict, paraphrase: int) -> str:
        t, col, lk = params["table"], params["code_column"], params["lookup"]
        plural = b.tables[t].plural
        entity = b.tables[lk["table"]].entity
        scope = f" with {cond_text(b, t, params['filters'])}" if params["filters"] else ""
        named = f"the {entity} named '{params['name']}'"
        rule = (f"The name is in {lk['table']}.{lk['name']} and must match exactly (the whole name, not part of a "
                f"longer one); if several {lk['table']} rows have it, use all of their {lk['code']} values.")
        shape = f"Return one row with one column: {self._what(b, params)}."
        if params["agg"] == "count":
            ask = [f"How many {plural} in the {t} table{scope} have a {col} that belongs to {named}?",
                   f"Count the rows of {t}{scope} whose {col} is the {lk['code']} of {named}.",
                   f"What is the number of {plural}{scope} for {named}, matched through {t}.{col}?"]
        else:
            m = b.measure(t, params["measure"])
            what = f"{AGG_WORD[params['agg']]} {m.label} ({m.unit})"
            ask = [f"What is the {what} of the {plural} in the {t} table{scope} whose {col} belongs to {named}?",
                   f"Over the rows of {t}{scope} whose {col} is the {lk['code']} of {named}, compute the {what}.",
                   f"For {named}, matched through {t}.{col}, what is the {what} of its {plural}{scope}?"]
        if paraphrase not in (0, 1, 2):
            raise ValueError(f"paraphrase {paraphrase} out of range")
        return f"{ask[paraphrase]} {rule} {shape}"

    # ------------------------------------------------------------------ SQL

    def _metric(self, params: dict, alias: str = "") -> str:
        a = f"{alias}." if alias else ""
        return "count(*)" if params["agg"] == "count" else f"{params['agg']}({a}{ident(params['measure'])})"

    def _scope(self, params: dict, alias: str = "") -> str:
        a = f"{alias}." if alias else ""
        return "".join(f" AND {a}{where_sql([[c, v]])}" for c, v in params["filters"])

    def _lookup_sub(self, params: dict, cond: str) -> str:
        lk = params["lookup"]
        return f"SELECT l.{ident(lk['code'])} FROM {ident(lk['table'])} AS l WHERE l.{ident(lk['name'])} {cond}"

    def code_literal_sql(self, b: Binding, params: dict) -> str:
        """The rewrite that hard-codes the codes found for the name (allowed by the contract)."""
        codes = params["codes"]
        sel = f"= {lit(codes[0])}" if len(codes) == 1 else f"IN ({', '.join(lit(c) for c in codes)})"
        return (f"SELECT {self._metric(params)} FROM {ident(params['table'])} WHERE {ident(params['code_column'])} "
                f"{sel}{self._scope(params)}")

    def filter_sql(self, params: dict) -> str:
        codes = ", ".join(lit(c) for c in params["codes"])
        return f"{ident(params['code_column'])} IN ({codes})" + self._scope(params)

    def reference_sql(self, b: Binding, params: dict) -> str:
        sub = self._lookup_sub(params, f"= {lit(params['name'])}")
        return (f"SELECT {self._metric(params)} FROM {ident(params['table'])} WHERE {ident(params['code_column'])} "
                f"IN ({sub}){self._scope(params)}")

    def equivalent_sql(self, b: Binding, params: dict) -> list[str]:
        lk = params["lookup"]
        joined = (f"SELECT {self._metric(params, 'f')} FROM {ident(params['table'])} AS f JOIN (SELECT DISTINCT "
                  f"l.{ident(lk['code'])} AS code FROM {ident(lk['table'])} AS l WHERE l.{ident(lk['name'])} = "
                  f"{lit(params['name'])}) AS k ON f.{ident(params['code_column'])} = k.code WHERE true"
                  f"{self._scope(params, 'f')}")
        return [joined, self.code_literal_sql(b, params)]

    def lazy_sql(self, b: Binding, params: dict) -> list[str]:
        lk = params["lookup"]
        t, col = ident(params["table"]), ident(params["code_column"])
        if params["lazy"] == "first_code":
            sub = (f"SELECT min(l.{ident(lk['code'])}) FROM {ident(lk['table'])} AS l "
                   f"WHERE l.{ident(lk['name'])} = {lit(params['name'])}")
            return [f"SELECT {self._metric(params)} FROM {t} WHERE {col} = ({sub}){self._scope(params)}"]
        sub = self._lookup_sub(params, f"ILIKE {lit('%' + params['name'] + '%')}")
        return [f"SELECT {self._metric(params)} FROM {t} WHERE {col} IN ({sub}){self._scope(params)}"]

    def oracle(self, b: Binding, params: dict, tables: dict[str, list[dict]]) -> list[tuple]:
        lk = params["lookup"]
        codes = oracles.lookup_codes(tables[lk["table"]], lk["code"], lk["name"], params["name"])
        return oracles.code_lookup_agg(tables[params["table"]], params["code_column"], codes, params["filters"],
                                       params["agg"], params["measure"])

    def answer_spec(self, b: Binding, params: dict) -> AnswerSpec:
        return AnswerSpec(shape="scalar", ncols=1, ordered=False,
                          float_digits=metric_digits(b, params["table"], params["agg"], params["measure"]))

    def targets(self, b: Binding, params: dict) -> PerturbTargets:
        return PerturbTargets(table=params["table"], filter_sql=self.filter_sql(params), group_col=None,
                              invariant_under_irrelevant_delete=True)

    def needs(self, b: Binding, params: dict) -> dict[str, list[str]]:
        cols = [params["code_column"]] + [c for c, _ in params["filters"]]
        if params["measure"]:
            cols.append(params["measure"])
        lk = params["lookup"]
        return {params["table"]: cols, lk["table"]: [lk["code"], lk["name"]]}

    def base_needs(self, b: Binding) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for t, col, lk in lookup_pairs(b):
            out.setdefault(t, []).append(col)
            out.setdefault(lk.table, []).extend([lk.code_column, lk.name_column])
        return out
