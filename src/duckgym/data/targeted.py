"""Task-targeted hidden instances, seed namespaces, the usability rule and the LRU cache.

A targeted instance starts from a 50% hash subsample of the fact tables of the base file (the "half" file,
dim tables copied whole) and then deletes rows of the task's target table:
- ``delete_relevant``: a hash-chosen 30 to 70% of the rows that match ``targets.filter_sql``;
- ``flip_top``: every row of the group that is first in the reference result on the half file (F3, F4),
  so the answer has to change;
- ``delete_irrelevant``: half of the rows that do not match the filter (only for tasks marked invariant).

Seed namespaces: ``train`` (the hidden instances of G3_hard) and ``eval`` (those of STRICT) draw their seeds
from disjoint ranges and use disjoint global files, so no file is shared between them for one task.

An instance is usable for a task only if gold (the reference SQL) is well-posed there (shape, no NULL cell,
no rank-boundary tie for the ranking families), is not degenerate (an empty result or a count of 0), and
every equivalent rewrite equals it; a targeted draw must also delete at least one row (with few matching rows
a hash cut can select none, which would leave the half file unchanged). A targeted slot whose instance is
not usable or leaves the base answer unchanged is redrawn up to five times. Prefer a change in every
slot, falling back to the first usable draw. If a slot is still missing the whole task is rejected.

Two ways to evaluate a targeted instance give the same rows:
- ``ShadowEvaluator`` (used by the generator, no file written): a sealed connection to the half file and a
  temporary table that shadows the target table for unqualified names;
- ``materialize`` (used for grading and ``tasks-report --targeted``): a copy of the half file with the rows
  deleted, kept in an LRU directory capped at 2 GB.
Both delete exactly the rows for which ``coalesce((predicate), FALSE)`` holds, with ``rowid`` of the half file.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import duckdb

from duckgym import paths
from duckgym.data.common import BUILD_CONFIG, building
from duckgym.tasks.families.common import ident, lit
from duckgym.tasks.generate import rows_agree, run_rows, sealed_connect, well_posed
from duckgym.tasks.spec import PerturbTargets

NAMESPACES: tuple[str, ...] = ("train", "eval")
# Half-file seeds: namespace base + attempt. Perturbation seeds are hashed from the namespace name.
NS_HALF_SEED = {"train": 1000, "eval": 2000}
TARGETED_SLOTS = {"train": 1, "eval": 2}
MAX_ATTEMPTS = 6  # the first draw plus up to five redraws
REQUIRED_HIDDEN = {"train": 3, "eval": 6}
HALF_FRAC = 0.5
FRAC_SCALE = 1_000_000
KINDS = ("delete_relevant", "flip_top", "delete_irrelevant")
DEFAULT_LRU_BYTES = 2 * 1024**3
TARGETED_DIR = "_targeted"


def slot_kinds(targets: PerturbTargets) -> list[str]:
    """Kinds of the targeted slots of a task, in slot order (train uses the first, eval the first two)."""
    if targets.group_col:
        return ["flip_top", "delete_relevant"]
    return ["delete_relevant", "delete_irrelevant" if targets.invariant_under_irrelevant_delete else "delete_relevant"]


@dataclass(frozen=True)
class TargetedSpec:
    kind: str
    namespace: str
    slot: int
    attempt: int
    key: str  # first 12 hex chars of the task's parameter-set key (paraphrases share instances)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown targeted kind {self.kind!r}")
        if self.namespace not in NAMESPACES:
            raise ValueError(f"unknown namespace {self.namespace!r}")
        if not 0 <= self.attempt < MAX_ATTEMPTS:
            raise ValueError("attempt out of range")

    @property
    def half_seed(self) -> int:
        return NS_HALF_SEED[self.namespace] + self.attempt

    @property
    def seed(self) -> int:
        h = hashlib.sha1(f"{self.namespace}|{self.key}|{self.kind}|{self.slot}|{self.attempt}".encode())
        return int(h.hexdigest()[:8], 16)

    @property
    def name(self) -> str:
        return f"{self.kind}-{self.seed}-{self.key}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> TargetedSpec:
        return cls(**d)


def _cut(seed: int, frac: float) -> str:
    return f"hash(rowid, {int(seed)}) % {FRAC_SCALE} < {round(frac * FRAC_SCALE)}"


def relevant_fraction(seed: int) -> float:
    """Share of matching rows that delete_relevant drops: 0.30 to 0.70, chosen by the seed."""
    return 0.30 + 0.40 * ((seed >> 7) % 1001) / 1000


def deletion_predicate(spec: TargetedSpec, targets: PerturbTargets, top_value: object = None) -> str:
    rel = f"coalesce(({targets.filter_sql}), FALSE)"
    if spec.kind == "delete_relevant":
        return f"{rel} AND {_cut(spec.seed, relevant_fraction(spec.seed))}"
    if spec.kind == "delete_irrelevant":
        if not targets.invariant_under_irrelevant_delete:
            raise ValueError("delete_irrelevant is only for tasks marked invariant")
        return f"NOT {rel} AND {_cut(spec.seed, 0.5)}"
    if not targets.group_col:
        raise ValueError("flip_top needs a group column")
    return f"{ident(targets.group_col)} = {lit(top_value)}"


# ------------------------------------------------------------------------------------------ half files

def half_name(half_seed: int) -> str:
    return f"half50-{half_seed}"


def build_half(base: Path, fact_tables: Sequence[str], half_seed: int, out: Path) -> Path:
    """Fact tables keep the rows with ``hash(rowid, seed) % 10^6 < 0.5 * 10^6`` in base order; every other
    table (dims, lookups, the harness table) is copied whole."""
    base, out = Path(base), Path(out)
    if out.stem != base.stem:
        raise ValueError(f"half file {out} must have the base stem {base.stem!r}")
    with building(out) as con:
        con.execute("ATTACH '" + str(base).replace("'", "''") + "' AS src (READ_ONLY)")
        tables = [r[0] for r in con.execute(
            "SELECT table_name FROM duckdb_tables() WHERE database_name = 'src' AND schema_name = 'main' "
            "ORDER BY table_name").fetchall()]
        for t in tables:
            where = f" WHERE {_cut(half_seed, HALF_FRAC)}" if t in fact_tables else ""
            con.execute(f"CREATE TABLE {ident(t)} AS SELECT * FROM src.main.{ident(t)}{where} ORDER BY rowid")
        con.execute("DETACH src")
    return out


def ensure_half(db: str, base: Path, fact_tables: Sequence[str], half_seed: int, root: Path | None = None) -> Path:
    out = (Path(root) / half_name(half_seed) / f"{db}.duckdb") if root else paths.inst_file(db, half_name(half_seed))
    if not out.exists():
        build_half(base, fact_tables, half_seed, out)
    return out


# ------------------------------------------------------------------------------------------ evaluation

@dataclass
class Evaluation:
    gold: list[tuple] | None
    half_gold: list[tuple] | None
    reason: str | None  # None when usable
    predicate: str | None

    @property
    def usable(self) -> bool:
        return self.reason is None


def unusable_reason(fam, b, params: dict, con, gold) -> str | None:
    """Why an instance (reachable through ``con``) is not usable for the task, or None."""
    spec = fam.answer_spec(b, params)
    if not well_posed(gold, spec):
        return "not_well_posed"
    if not gold or (_is_count(fam, params) and gold[0][0] == 0):
        return "degenerate"
    ranked = getattr(fam, "rank_issue", None)
    if ranked is not None:
        issue = ranked(con, b, params)
        if issue:
            return issue
    for rw in fam.equivalent_sql(b, params):
        if not rows_agree(run_rows(con, rw), gold, spec):
            return "rewrite_disagrees"
    return None


def _is_count(fam, params: dict) -> bool:
    from duckgym.tasks.families import is_count_answer

    return is_count_answer(fam, params)


def predicate_for(spec: TargetedSpec, fam, b, params: dict, half_con) -> tuple[str | None, list[tuple] | None]:
    """(deletion predicate, gold on the half file). The predicate is None when flip_top has no top group."""
    half_gold = run_rows(half_con, fam.reference_sql(b, params))
    targets = fam.targets(b, params)
    top = None
    if spec.kind == "flip_top":
        if not half_gold or not half_gold[0] or half_gold[0][0] is None:
            return None, half_gold
        top = half_gold[0][0]
    return deletion_predicate(spec, targets, top), half_gold


class ShadowEvaluator:
    """Evaluates targeted instances of one half file without writing a file: a temporary table with the
    surviving rows of the target table shadows the base table for unqualified names on this connection."""

    def __init__(self, half_path: Path) -> None:
        self.con = sealed_connect(half_path)
        self.catalog = ident(self.con.execute("SELECT current_database()").fetchone()[0])

    def close(self) -> None:
        self.con.close()

    def evaluate(self, spec: TargetedSpec, fam, b, params: dict) -> Evaluation:
        pred, half_gold = predicate_for(spec, fam, b, params, self.con)
        if pred is None:
            return Evaluation(None, half_gold, "no_top_group", None)
        table = ident(fam.targets(b, params).table)
        deleted = self.con.execute(
            f"SELECT count(*) FROM {self.catalog}.main.{table} WHERE coalesce(({pred}), FALSE)").fetchone()[0]
        if deleted == 0:  # the perturbation would leave the half file as it is
            return Evaluation(None, half_gold, "no_rows_deleted", pred)
        gold, reason = self.without(fam, b, params, pred, check=True)
        return Evaluation(gold, half_gold, reason, pred)

    def without(self, fam, b, params: dict, predicate: str,
                check: bool = False) -> tuple[list[tuple] | None, str | None]:
        """Gold (and, with ``check``, the unusable reason) after deleting the target-table rows where the
        predicate holds."""
        table = ident(fam.targets(b, params).table)
        cols = list(dict.fromkeys(c for cs in fam.needs(b, params).values() for c in cs))
        self.con.execute(f"CREATE OR REPLACE TEMP TABLE {table} AS SELECT {', '.join(ident(c) for c in cols)} "
                         f"FROM {self.catalog}.main.{table} WHERE NOT coalesce(({predicate}), FALSE) ORDER BY rowid")
        try:
            gold = run_rows(self.con, fam.reference_sql(b, params))
            reason = unusable_reason(fam, b, params, self.con, gold) if check else None
        finally:
            self.con.execute(f"DROP TABLE temp.main.{table}")
        return gold, reason


# ------------------------------------------------------------------------------------------ files and LRU

def build_targeted(half_path: Path, out: Path, table: str, predicate: str) -> Path:
    """Copy the half file and delete the rows of ``table`` for which the predicate holds."""
    half_path, out = Path(half_path), Path(out)
    if out.stem != half_path.stem:
        raise ValueError(f"instance file {out} must have the base stem {half_path.stem!r}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".building" + out.suffix)
    for p in (tmp, tmp.with_name(tmp.name + ".wal")):
        p.unlink(missing_ok=True)
    try:
        shutil.copyfile(half_path, tmp)
        con = duckdb.connect(str(tmp), config=BUILD_CONFIG)
        try:
            con.execute(f"DELETE FROM {ident(table)} WHERE coalesce(({predicate}), FALSE)")
            con.execute("CHECKPOINT")
        finally:
            con.close()
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
        tmp.with_name(tmp.name + ".wal").unlink(missing_ok=True)
    return out


class TargetedCache:
    """Directory of targeted instance files ``<root>/<db>/<name>/<db>.duckdb`` with least-recently-used
    eviction once the total size passes ``cap_bytes``. Use refreshes a file's modification time."""

    def __init__(self, root: Path | None = None, cap_bytes: int = DEFAULT_LRU_BYTES) -> None:
        self.root = Path(root) if root else paths.cache_dir("inst") / TARGETED_DIR
        self.cap_bytes = cap_bytes

    def path(self, db: str, name: str) -> Path:
        return self.root / db / name / f"{db}.duckdb"

    def entries(self) -> list[tuple[float, int, Path]]:
        out = []
        if not self.root.exists():
            return out
        for f in self.root.glob("*/*/*.duckdb"):
            st = f.stat()
            out.append((st.st_mtime_ns, st.st_size, f))
        return sorted(out)

    def total_bytes(self) -> int:
        return sum(s for _, s, _ in self.entries())

    def get(self, db: str, name: str, build: Callable[[Path], object]) -> Path:
        p = self.path(db, name)
        if p.exists():
            os.utime(p)
        else:
            build(p)
        self.evict(keep=p)
        return p

    def evict(self, keep: Path | None = None) -> list[Path]:
        entries = self.entries()
        total = sum(s for _, s, _ in entries)
        removed = []
        for _, size, f in entries:
            if total <= self.cap_bytes:
                break
            if keep is not None and f == keep:
                continue
            shutil.rmtree(f.parent, ignore_errors=True)
            total -= size
            removed.append(f)
        return removed


def materialize(db: str, spec: TargetedSpec, fam, b, params: dict, half_path: Path,
                cache: TargetedCache | None = None) -> tuple[Path, list[tuple] | None]:
    """The instance file of a targeted spec (built if missing) and the gold on its half file."""
    cache = cache or TargetedCache()
    con = sealed_connect(half_path)
    try:
        pred, half_gold = predicate_for(spec, fam, b, params, con)
    finally:
        con.close()
    if pred is None:
        raise ValueError(f"{spec.name}: no top group on the half file")
    table = fam.targets(b, params).table
    return cache.get(db, spec.name, lambda p: build_targeted(half_path, p, table, pred)), half_gold


# ------------------------------------------------------------------------------------------ planning

@dataclass
class HiddenPlanner:
    """Chooses the usable targeted instances of a task in both namespaces (generation time).

    ``global_names[ns]`` are the prebuilt instances of the namespace; the generator has already required
    them to be usable (well-posed, not degenerate, rewrites agree). Every targeted slot is required too."""

    db: str
    base: Path
    fact_tables: Sequence[str]
    global_names: dict[str, list[str]]
    half_root: Path | None = None

    def __post_init__(self) -> None:
        self._evals: dict[int, ShadowEvaluator] = {}

    def evaluator(self, half_seed: int) -> ShadowEvaluator:
        if half_seed not in self._evals:
            path = ensure_half(self.db, self.base, self.fact_tables, half_seed, self.half_root)
            self._evals[half_seed] = ShadowEvaluator(path)
        return self._evals[half_seed]

    def close(self) -> None:
        for e in self._evals.values():
            e.close()
        self._evals.clear()

    def plan(self, fam, b, params: dict, key: str, base_gold: list[tuple] | None = None) -> tuple[str | None, dict]:
        """Keep the original sampling population and record whether each grader can distinguish a base literal."""
        from duckgym.graders.compare import equal_strict

        ref = fam.reference_sql(b, params)
        answer = fam.answer_spec(b, params)
        if base_gold is None:
            with sealed_connect(self.base) as con:
                base_gold = run_rows(con, ref)
            if base_gold is None:
                raise ValueError(f"{key}: reference failed on base")
        kinds = slot_kinds(fam.targets(b, params))
        plan: dict = {"globals": {ns: list(self.global_names[ns]) for ns in NAMESPACES},
                      "targeted": {ns: [] for ns in NAMESPACES}, "skipped": {ns: [] for ns in NAMESPACES},
                      "changes_gold": dict.fromkeys(NAMESPACES, False)}
        for ns in NAMESPACES:
            for slot in range(TARGETED_SLOTS[ns]):
                kind = kinds[slot]
                chosen = None
                for attempt in range(MAX_ATTEMPTS):
                    spec = TargetedSpec(kind, ns, slot, attempt, key[:12])
                    ev = self.evaluator(spec.half_seed).evaluate(spec, fam, b, params)
                    if not ev.usable:
                        continue
                    if not equal_strict(ev.gold, base_gold, answer):
                        chosen = spec
                        plan["changes_gold"][ns] = True
                        break
                    if chosen is None:
                        chosen = spec
                if chosen is None:
                    plan["skipped"][ns].append({"kind": kind, "slot": slot, "reason": ev.reason})
                else:
                    plan["targeted"][ns].append(chosen.to_dict())
            if plan["skipped"][ns] or hidden_count(plan, ns) != REQUIRED_HIDDEN[ns]:
                return f"too_few_hidden_{ns}", plan
            # A sibling or subsample can still distinguish an invariant targeted answer.
            if not plan["changes_gold"][ns]:
                for name in self.global_names[ns]:
                    path = self.half_root / name / self.base.name if self.half_root else paths.inst_file(self.db, name)
                    with sealed_connect(path) as con:
                        gold = run_rows(con, ref)
                    if gold is None:
                        raise ValueError(f"{key}: reference failed on {name}")
                    if not equal_strict(gold, base_gold, answer):
                        plan["changes_gold"][ns] = True
                        break
        return None, plan


def hidden_count(plan: dict, ns: str) -> int:
    return len(plan["globals"][ns]) + len(plan["targeted"][ns])
