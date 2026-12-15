"""F5 time_window (tier 2): a count or aggregate over the fact rows whose date falls in a window.

The date has to be parsed as the binding says (FEC stores MMDDYYYY text, GHCN YYYYMMDD text). Windows are
calendar-relative (a month of the year, a range of days of the month) or, for an integer year column, an
inclusive range of years, so the same question makes sense on a sibling snapshot from another period.
F5 is evaluation only: its tasks never get the rl_train or sft split (the unseen-family stratum).
"""

from __future__ import annotations

import random
from collections.abc import Iterator

from duckgym.tasks import oracle as oracles
from duckgym.tasks.bindings import Binding
from duckgym.tasks.families.common import (
    AGG_WORD,
    DIGIT_WORDS,
    MONTHS,
    cond_text,
    filter_candidates,
    filter_lists,
    ident,
    metric_choices,
    metric_sql,
    required_filters,
    round_robin,
    where_sql,
)
from duckgym.tasks.spec import AnswerSpec, PerturbTargets

AGGS = ("sum", "avg", "max", "min")
WINDOWS = {
    "month": [(m, m) for m in range(1, 13)],
    "dom_range": [(1, 7), (8, 14), (15, 21), (22, 31), (1, 10), (11, 20), (21, 31), (1, 15), (16, 31)],
    "year_range": [(2000, 2004), (2005, 2009), (2010, 2014), (2015, 2019), (2020, 2023), (2000, 2009),
                   (2010, 2019), (2003, 2007), (2008, 2012), (2013, 2017), (2018, 2022)],
}


def window_text(kind: str, lo: int, hi: int) -> str:
    if kind == "month":
        return f"in {MONTHS[lo - 1]} (of any year)"
    if kind == "dom_range":
        return f"on day {lo} to day {hi} of a month (inclusive)"
    if kind == "year_range":
        return f"from {lo} to {hi} (inclusive)"
    raise ValueError(kind)


def window_sql(kind: str, expr: str, lo: int, hi: int, alt: bool = False) -> str:
    if kind == "month":
        return f"date_part('month', {expr}) = {lo}" if alt else f"month({expr}) = {lo}"
    if kind == "dom_range":
        if alt:
            return f"extract(day FROM {expr}) >= {lo} AND extract(day FROM {expr}) <= {hi}"
        return f"day({expr}) BETWEEN {lo} AND {hi}"
    if kind == "year_range":
        return f"{expr} >= {lo} AND {expr} <= {hi}" if alt else f"{expr} BETWEEN {lo} AND {hi}"
    raise ValueError(kind)


class TimeWindow:
    name = "F5"
    slug = "time_window"
    tier = 2
    eval_only = True
    min_rows = 20

    @staticmethod
    def count_answer(params: dict) -> bool:
        return params["agg"] == "count"

    def unavailable(self, b: Binding) -> str | None:
        if not any(dc.windows and b.tables[dc.table].role == "fact" for dc in b.dates):
            return "no date column with windows on a fact table in the binding"
        return None

    def enumerate(self, b: Binding, con, rng: random.Random) -> Iterator[dict]:
        buckets: dict[str, list] = {}
        for dc in b.dates:
            if not dc.windows or b.tables[dc.table].role != "fact":
                continue
            t = dc.table
            cands = filter_candidates(b, con, t, self.min_rows)
            for agg, measure in metric_choices(b, t, AGGS):
                req = required_filters(b, t, measure)
                for f in filter_lists(cands, req, {dc.column}, with_empty=True):
                    for kind in dc.windows:
                        key = f"{t}/{dc.column}/{kind}/{agg}/{measure}/{len(f)}"
                        buckets.setdefault(key, []).extend(
                            {"table": t, "date": dc.column, "window": [kind, lo, hi], "agg": agg,
                             "measure": measure, "filters": f} for lo, hi in WINDOWS[kind])
        yield from round_robin(buckets, rng)

    def _where(self, b: Binding, params: dict, alt: bool = False) -> str:
        dc = b.date(params["table"], params["date"])
        kind, lo, hi = params["window"]
        conds = [window_sql(kind, dc.parse, int(lo), int(hi), alt)]
        if params["filters"]:
            conds.append(where_sql(params["filters"]))
        return " AND ".join(conds)

    def _shape(self, b: Binding, params: dict) -> str:
        if params["agg"] == "count":
            return "Return one row with one column: the count."
        m = b.measure(params["table"], params["measure"])
        prec = f", to at least {DIGIT_WORDS[m.float_digits]} decimal places" if params["agg"] == "avg" else ""
        return f"Return one row with one column: the {AGG_WORD[params['agg']]} {m.label}{prec}."

    def question(self, b: Binding, params: dict, paraphrase: int) -> str:
        t = params["table"]
        dc = b.date(t, params["date"])
        kind, lo, hi = params["window"]
        win = window_text(kind, lo, hi)
        plural = b.tables[t].plural
        scope = f" with {cond_text(b, t, params['filters'])}" if params["filters"] else ""
        shape = self._shape(b, params)
        note = f"Rows with a missing {dc.label} do not count."
        if params["agg"] == "count":
            what0, what1 = f"How many {plural} in the {t} table{scope} have a {dc.label} {win}?", "count the rows"
        else:
            m = b.measure(t, params["measure"])
            what0 = (f"What is the {AGG_WORD[params['agg']]} {m.label} ({m.unit}) of the {plural} in the {t} table"
                     f"{scope} whose {dc.label} is {win}?")
            what1 = f"compute the {AGG_WORD[params['agg']]} of {m.column}"
        if paraphrase == 0:
            return f"{what0} {note} {shape}"
        if paraphrase == 1:
            where = f" where {cond_text(b, t, params['filters'], verb='is')}" if params["filters"] else ""
            return f"Over the rows of {t}{where}, take those dated {win} by {dc.label} and {what1}. {note} {shape}"
        if paraphrase == 2:
            subject = "the number of" if params["agg"] == "count" else (
                f"the {AGG_WORD[params['agg']]} {b.measure(t, params['measure']).label} over")
            return (f"Considering only {plural}{scope} whose {dc.label} is {win}, what is {subject} those rows, "
                    f"according to the {t} table? {note} {shape}")
        raise ValueError(f"paraphrase {paraphrase} out of range")

    def reference_sql(self, b: Binding, params: dict) -> str:
        return (f"SELECT {metric_sql(params['agg'], params['measure'])} FROM {ident(params['table'])} "
                f"WHERE {self._where(b, params)}")

    def equivalent_sql(self, b: Binding, params: dict) -> list[str]:
        return [f"SELECT {metric_sql(params['agg'], params['measure'])} FILTER (WHERE {self._where(b, params, True)}) "
                f"FROM {ident(params['table'])}"]

    def lazy_sql(self, b: Binding, params: dict) -> list[str]:
        return []

    def oracle(self, b: Binding, params: dict, tables: dict[str, list[dict]]) -> list[tuple]:
        dc = b.date(params["table"], params["date"])
        return oracles.time_window(tables[params["table"]], params["date"], dc.py_parse, params["window"],
                                   params["filters"], params["agg"], params["measure"])

    def answer_spec(self, b: Binding, params: dict) -> AnswerSpec:
        digits = 0 if params["agg"] == "count" else b.measure(params["table"], params["measure"]).float_digits
        return AnswerSpec(shape="scalar", ncols=1, ordered=False, float_digits=digits)

    def targets(self, b: Binding, params: dict) -> PerturbTargets:
        return PerturbTargets(table=params["table"], filter_sql=self._where(b, params), group_col=None,
                              invariant_under_irrelevant_delete=True)

    def needs(self, b: Binding, params: dict) -> dict[str, list[str]]:
        cols = [params["date"]] + [c for c, _ in params["filters"]]
        if params["measure"]:
            cols.append(params["measure"])
        return {params["table"]: cols}
