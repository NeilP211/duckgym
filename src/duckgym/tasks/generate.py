"""Task generation with filters, the parameter-key split, and the dual-oracle verifier.

For each (database, family) the family enumerates candidate parameter sets from the base data; a
candidate is kept only if every filter passes:
- gold (reference SQL on a fresh sealed connection to the base file) is well-posed: the declared shape,
  no NULL cell; non-count answers are not near zero (|x| < 10 x 10^-float_digits); DOUBLE answers are not so
  large that summation order could move them past the tolerance (``float_too_large``);
- for the ranking families (F3, F4): at least the required number of groups and no tie or near tie at the
  rank boundary (``rank_issue``), on the base and on every instance;
- every equivalent rewrite equals gold on the base;
- gold is well-posed and not degenerate (empty, or a count of 0) on every prebuilt (global) instance of both
  seed namespaces and every rewrite equals it there;
- tiers 3 and 4 (trap families): every lazy SQL is trap-active, i.e. its base result differs from gold by more than
  ``TRAP_FACTOR`` x 10^-float_digits (an error or another shape also differs);
- the Python oracle equals gold on the base;
- no question text contains a gold value that is not a parameter;
- guessability caps within the (database, family): no gold value for more than 20% of the kept parameter
  sets, counts of 0 or 1 for at most 5%;
- with a hidden-instance planner: 3 usable hidden instances in train for G3_hard and 6 in eval for STRICT,
  counting the global instances and the usable task-targeted ones
  (``data/targeted.py``). The chosen targeted instances are stored in ``Task.extra["hidden"]``.
At most ``cap`` parameter sets are kept per (database, family). Each kept set becomes one task per
paraphrase allowed in its split (paraphrase 2 only in val and test).
"""

from __future__ import annotations

import hashlib
import random
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

import duckdb

from duckgym import paths
from duckgym.sandbox import SEALED_CONFIG
from duckgym.tasks.bindings import Binding
from duckgym.tasks.families import is_count_answer
from duckgym.tasks.spec import (
    PARAPHRASES_BY_SPLIT,
    AnswerSpec,
    Task,
    canonical_json,
    make_task_id,
    param_key,
    split_for,
)

GENERATOR_VERSION = "1"
DEFAULT_CAP = 150
GUESS_SHARE = 0.20
COUNT01_SHARE = 0.05
MIN_TASKS_PER_PAIR = 40
# A DOUBLE answer must stay below 10^(12 - float_digits) in magnitude, so that the 10^-float_digits tolerance is
# about 10^4 times the relative rounding of a double (about 10^-16 per operation).
FLOAT_REL_DIGITS = 12
# Trap-active rule (spec 4.4): a lazy result must differ from gold by more than 10 x 10^-float_digits.
TRAP_FACTOR = 10


def sealed_connect(path: Path) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(path), read_only=True, config=SEALED_CONFIG)


def run_rows(con: duckdb.DuckDBPyConnection, sql: str) -> list[tuple] | None:
    """Result rows, or None when the query errors."""
    try:
        return con.execute(sql).fetchall()
    except duckdb.Error:
        return None


# ---------------------------------------------------------------- comparison used by the verifier

def _is_num(v: object) -> bool:
    return isinstance(v, int | float | Decimal) and not isinstance(v, bool)


def cells_agree(a: object, b: object, float_digits: int) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if _is_num(a) and _is_num(b):
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        return abs(Decimal(a) - Decimal(b)) <= Decimal(10) ** -float_digits
    if isinstance(a, str) and isinstance(b, str):
        return a.rstrip() == b.rstrip()
    return a == b


def rows_agree(a: Sequence[tuple] | None, b: Sequence[tuple] | None, spec: AnswerSpec) -> bool:
    """Same column count and rows (in order when ``spec.ordered``, else as a multiset), cells compared by value."""
    if a is None or b is None or len(a) != len(b):
        return False
    if any(len(r) != spec.ncols for r in a) or any(len(r) != spec.ncols for r in b):
        return False

    def row_eq(x: tuple, y: tuple) -> bool:
        return all(cells_agree(p, q, spec.float_digits) for p, q in zip(x, y, strict=True))

    if spec.ordered:
        return all(row_eq(x, y) for x, y in zip(a, b, strict=True))
    unused = list(b)
    for x in a:
        for i, y in enumerate(unused):
            if row_eq(x, y):
                del unused[i]
                break
        else:
            return False
    return True


def rows_within(a: Sequence[tuple] | None, b: Sequence[tuple] | None, spec: AnswerSpec, tol: Decimal) -> bool:
    """Like ``rows_agree`` but every numeric cell pair (integers included) may differ by up to ``tol``."""
    if a is None or b is None or len(a) != len(b):
        return False
    if any(len(r) != len(b[0]) for r in (*a, *b)):
        return False

    def cell(x: object, y: object) -> bool:
        if _is_num(x) and _is_num(y):
            return abs(Decimal(x) - Decimal(y)) <= tol
        return cells_agree(x, y, spec.float_digits)

    def row_eq(x: tuple, y: tuple) -> bool:
        return all(cell(p, q) for p, q in zip(x, y, strict=True))

    if spec.ordered:
        return all(row_eq(x, y) for x, y in zip(a, b, strict=True))
    unused = list(b)
    for x in a:
        for i, y in enumerate(unused):
            if row_eq(x, y):
                del unused[i]
                break
        else:
            return False
    return True


def trap_active(lazy_rows: Sequence[tuple] | None, gold: Sequence[tuple], spec: AnswerSpec) -> bool:
    """True if a lazy result differs from gold by more than TRAP_FACTOR x 10^-float_digits."""
    return not rows_within(lazy_rows, gold, spec, TRAP_FACTOR * Decimal(10) ** -spec.float_digits)


def well_posed(rows: Sequence[tuple] | None, spec: AnswerSpec) -> bool:
    if rows is None:
        return False
    if spec.shape in ("scalar", "row") and len(rows) != 1:
        return False
    return all(len(r) == spec.ncols and all(c is not None for c in r) for r in rows)


def gold_value_key(rows: Sequence[tuple], spec: AnswerSpec) -> str:
    """Normalized gold for the guessability cap (numbers rounded to float_digits)."""
    def norm(c: object) -> str:
        if _is_num(c):
            return str(c) if isinstance(c, int) else f"{float(c):.{spec.float_digits}f}"
        return str(c)
    return canonical_json([[norm(c) for c in r] for r in rows])


_NUM_TOKEN = re.compile(r"(?<![A-Za-z0-9_.])-?\d+(?:\.\d+)?(?![A-Za-z0-9_])")


def _param_strings(obj: object) -> set[str]:
    if isinstance(obj, dict):
        return set().union(*(_param_strings(v) for v in obj.values())) if obj else set()
    if isinstance(obj, list | tuple):
        return set().union(*(_param_strings(v) for v in obj)) if obj else set()
    return {str(obj)}


def leaks_gold(question: str, gold: Sequence[tuple], params: dict, float_digits: int) -> bool:
    """True if the question shows a gold cell that is not one of the task parameters."""
    allowed = _param_strings(params)
    tokens = set(_NUM_TOKEN.findall(question))
    for row in gold:
        for c in row:
            if c is None:
                continue
            if _is_num(c):
                reprs = {str(c)}
                if isinstance(c, int) or Decimal(c) == Decimal(c).to_integral_value():
                    reprs.add(str(int(c)))
                if not isinstance(c, int):
                    reprs.add(f"{float(c):.{float_digits}f}")
                if (reprs & tokens) - allowed:
                    return True
            elif str(c) not in allowed and len(str(c)) >= 2 and str(c) in question:
                return True
    return False


def float_too_large(rows: Sequence[tuple], spec: AnswerSpec) -> bool:
    """True if a DOUBLE cell is so large that the comparison tolerance is below what its summation order can
    change: |x| >= 10^(FLOAT_REL_DIGITS - float_digits). Exact types (int, Decimal) are never too large."""
    limit = 10.0 ** (FLOAT_REL_DIGITS - spec.float_digits)
    return any(isinstance(c, float) and abs(c) >= limit for r in rows for c in r)


# ---------------------------------------------------------------- row loading for the Python oracle

def load_tables(con: duckdb.DuckDBPyConnection, needs: dict[str, list[str]]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for table, cols in needs.items():
        cols = list(dict.fromkeys(cols))
        rows = con.execute(f"SELECT {', '.join(cols)} FROM {table}").fetchall()
        out[table] = [dict(zip(cols, r, strict=True)) for r in rows]
    return out


def binding_needs(b: Binding, fam=None) -> dict[str, list[str]]:
    """Columns the Python oracles may read on the base file: dims, measures and dates of the fact tables, plus the
    family's own extra columns (join keys, bridge and entity tables) when it declares ``base_needs``."""
    out = {t: b.columns_used(t) for t in b.fact_tables() if b.columns_used(t)}
    extra = getattr(fam, "base_needs", None)
    for t, cols in (extra(b) if extra is not None else {}).items():
        out[t] = list(dict.fromkeys([*out.get(t, []), *cols]))
    return out


# ---------------------------------------------------------------- generation

@dataclass
class PairReport:
    db: str
    family: str
    candidates_tried: int = 0
    param_sets: int = 0
    tasks: int = 0
    exhausted: bool = False
    rejects: Counter = field(default_factory=Counter)
    unavailable: str | None = None

    def to_dict(self) -> dict:
        return {"db": self.db, "family": self.family, "candidates_tried": self.candidates_tried,
                "param_sets": self.param_sets, "tasks": self.tasks, "exhausted": self.exhausted,
                "rejects": dict(sorted(self.rejects.items())), "unavailable": self.unavailable}


@dataclass
class _Kept:
    params: dict
    gold: list[tuple]
    gkey: str
    is01: bool
    hidden: dict | None = None


def _family_rng(db: str, family: str, seed: int) -> random.Random:
    return random.Random(int(hashlib.sha1(f"{db}|{family}|{seed}".encode()).hexdigest()[:16], 16))


def _check_candidate(fam, b: Binding, params: dict, base, insts, tables_base, split: str,
                     planner=None) -> tuple[str | None, list, dict | None]:
    """Return (reject reason or None, gold rows, hidden-instance plan or None)."""
    reason, gold = _check_basic(fam, b, params, base, insts, tables_base, split)
    if reason is not None or planner is None:
        return reason, gold, None
    reason, plan = planner.plan(fam, b, params, param_key(b.db, fam.name, params), gold)
    return reason, gold, plan


def _check_basic(fam, b: Binding, params: dict, base, insts, tables_base, split: str) -> tuple[str | None, list]:
    spec = fam.answer_spec(b, params)
    ref = fam.reference_sql(b, params)
    gold = run_rows(base, ref)
    if not well_posed(gold, spec):
        return "gold_not_well_posed_base", []
    ranked = getattr(fam, "rank_issue", None)
    if ranked is not None:
        issue = ranked(base, b, params)
        if issue:
            return f"{issue}_base", gold
    if float_too_large(gold, spec):
        return "float_magnitude", gold
    if not is_count_answer(fam, params) and spec.shape == "scalar":
        if abs(Decimal(gold[0][0])) < 10 * Decimal(10) ** -spec.float_digits:
            return "near_zero", gold
    rewrites = fam.equivalent_sql(b, params)
    if not rewrites:
        return "no_rewrite", gold
    for rw in rewrites:
        if not rows_agree(run_rows(base, rw), gold, spec):
            return "rewrite_disagrees_base", gold
    if fam.tier >= 3:
        lazies = fam.lazy_sql(b, params)
        if not lazies:
            return "no_lazy", gold
        if not all(trap_active(run_rows(base, lz), gold, spec) for lz in lazies):
            return "trap_inactive_base", gold
    for con in insts:
        g = run_rows(con, ref)
        if not well_posed(g, spec):
            return "gold_not_well_posed_instance", gold
        if not g or (is_count_answer(fam, params) and g[0][0] == 0):
            return "degenerate_instance", gold
        if ranked is not None:
            issue = ranked(con, b, params)
            if issue:
                return f"{issue}_instance", gold
        for rw in rewrites:
            if not rows_agree(run_rows(con, rw), g, spec):
                return "rewrite_disagrees_instance", gold
    if not rows_agree(fam.oracle(b, params, tables_base), gold, spec):
        return "oracle_disagrees_base", gold
    for p in PARAPHRASES_BY_SPLIT[split]:
        q = fam.question(b, params, p)
        if leaks_gold(q, gold, params, spec.float_digits):
            return "gold_in_question", gold
    return None, gold


def _apply_final_caps(kept: list[_Kept], report: PairReport) -> list[_Kept]:
    """Drop the latest-kept sets until the caps hold for the final count."""
    while kept:
        n = len(kept)
        counts = Counter(k.gkey for k in kept)
        top, c = counts.most_common(1)[0]
        n01 = sum(k.is01 for k in kept)
        if c > GUESS_SHARE * n and c > 1:
            idx = max(i for i, k in enumerate(kept) if k.gkey == top)
            reason = "guess_cap"
        elif n01 > COUNT01_SHARE * n:
            idx = max(i for i, k in enumerate(kept) if k.is01)
            reason = "count_0_1_cap"
        else:
            break
        del kept[idx]
        report.rejects[reason] += 1
    return kept


def generate_pair(fam, b: Binding, base_file: Path, instance_files: Sequence[Path], cap: int = DEFAULT_CAP,
                  seed: int = 0, planner=None) -> tuple[list[Task], PairReport]:
    report = PairReport(db=b.db, family=fam.name)
    unavailable = getattr(fam, "unavailable", None)
    report.unavailable = unavailable(b) if unavailable is not None else None
    if report.unavailable:
        report.exhausted = True
        return [], report
    base = sealed_connect(base_file)
    insts = [sealed_connect(p) for p in instance_files]
    try:
        tables_base = load_tables(base, binding_needs(b, fam))
        kept: list[_Kept] = []
        values: Counter = Counter()
        n01 = 0
        report.exhausted = True
        for params in fam.enumerate(b, base, _family_rng(b.db, fam.name, seed)):
            if len(kept) >= cap:
                report.exhausted = False
                break
            report.candidates_tried += 1
            split = split_for(b.split, param_key(b.db, fam.name, params), getattr(fam, "eval_only", False))
            reason, gold, plan = _check_candidate(fam, b, params, base, insts, tables_base, split, planner)
            if reason is None:
                spec = fam.answer_spec(b, params)
                gkey = gold_value_key(gold, spec)
                is01 = is_count_answer(fam, params) and gold[0][0] in (0, 1)
                if values[gkey] + 1 > max(1.0, GUESS_SHARE * cap):
                    reason = "guess_cap"
                elif is01 and n01 + 1 > COUNT01_SHARE * cap:
                    reason = "count_0_1_cap"
            if reason is not None:
                report.rejects[reason] += 1
                continue
            values[gkey] += 1
            n01 += is01
            kept.append(_Kept(params, gold, gkey, is01, plan))
        kept = _apply_final_caps(kept, report)
    finally:
        base.close()
        for c in insts:
            c.close()
        if planner is not None:
            planner.close()
    tasks = [t for k in kept for t in build_tasks(fam, b, k.params, k.hidden)]
    report.param_sets = len(kept)
    report.tasks = len(tasks)
    return tasks, report


def build_tasks(fam, b: Binding, params: dict, hidden: dict | None = None) -> list[Task]:
    split = split_for(b.split, param_key(b.db, fam.name, params), getattr(fam, "eval_only", False))
    return [Task(task_id=make_task_id(b.db, fam.name, params, p), db=b.db, family=fam.name, tier=fam.tier,
                 params=params, paraphrase=p, question=fam.question(b, params, p),
                 reference_sql=fam.reference_sql(b, params), equivalent_sql=fam.equivalent_sql(b, params),
                 lazy_sql=fam.lazy_sql(b, params), answer=fam.answer_spec(b, params),
                 targets=fam.targets(b, params), split=split, empty_gold=False,
                 extra={"hidden": hidden} if hidden is not None else {})
            for p in PARAPHRASES_BY_SPLIT[split]]


def global_instance_files(db: str) -> list[Path]:
    from duckgym.data.instances import all_global_specs

    files = [paths.inst_file(db, s.name) for s in all_global_specs(db)]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"{db}: global instances missing (run duckgym instances --global): {missing}")
    return files


def taskset_version(bindings: Iterable[Binding], families: Iterable[str], cap: int, seed: int) -> str:
    """Version id that changes with the generator and family code, bindings, selection, and pinned sources."""
    from dataclasses import asdict

    from duckgym.data.fetch import load_sources

    sources = load_sources()
    h = hashlib.sha256()
    h.update(f"gen={GENERATOR_VERSION}|cap={cap}|seed={seed}|fam={','.join(sorted(families))}".encode())
    here = Path(__file__).parent
    data = here.parent / "data"
    for src in sorted([*here.glob("*.py"), *(here / "families").glob("*.py"),
                       data / "instances.py", data / "targeted.py", here.parent / "graders" / "compare.py"]):
        h.update(src.name.encode() + b"\0" + src.read_bytes())
    for b in sorted(bindings, key=lambda x: x.db):
        h.update(canonical_json(asdict(b)).encode())
        h.update(canonical_json(sources.get(b.db, {})).encode())
    return f"v{GENERATOR_VERSION}-{h.hexdigest()[:10]}"


def summarize(tasks: Sequence[Task], reports: Sequence[PairReport]) -> dict:
    by = Counter()
    for t in tasks:
        by[(t.db, t.family, t.tier, t.split)] += 1
    return {
        "tasks": len(tasks),
        "param_sets": sum(r.param_sets for r in reports),
        "by_db": dict(sorted(Counter(t.db for t in tasks).items())),
        "by_family": dict(sorted(Counter(t.family for t in tasks).items())),
        "by_tier": {str(k): v for k, v in sorted(Counter(t.tier for t in tasks).items())},
        "by_split": dict(sorted(Counter(t.split for t in tasks).items())),
        "by_db_family_tier_split": [{"db": k[0], "family": k[1], "tier": k[2], "split": k[3], "tasks": v}
                                    for k, v in sorted(by.items())],
        "pairs": [r.to_dict() for r in reports],
    }


def pair_shortfall_reason(r: PairReport) -> str | None:
    if r.tasks >= MIN_TASKS_PER_PAIR:
        return None
    if r.unavailable:
        return f"family not applicable: {r.unavailable}"
    top = ", ".join(f"{k} {v}" for k, v in r.rejects.most_common(3)) or "none"
    return (f"only {r.tasks} tasks from {r.candidates_tried} candidates "
            f"({'candidates exhausted' if r.exhausted else 'cap reached'}); top rejects: {top}")
