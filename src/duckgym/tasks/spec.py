"""Task records: answer shape, perturbation targets, ids, split assignment and JSONL storage.

A task id is ``sha1(db | family | canonical_json(params) | paraphrase)[:12]``. Splits are assigned by the
parameter-set key ``sha1(db | family | canonical_json(params))``, never by task id, so every paraphrase of
one parameter set lands in the same split.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

Split = Literal["rl_train", "sft", "val", "test"]
SPLITS: tuple[str, ...] = ("rl_train", "sft", "val", "test")
# Training databases: bucket = int(param_key[:8], 16) % 100; < 70 rl_train, < 85 sft, else val.
TRAIN_BUCKETS: tuple[tuple[str, int], ...] = (("rl_train", 70), ("sft", 85), ("val", 100))
# Paraphrase 2 is held out: it appears only in val and test.
PARAPHRASES_BY_SPLIT: dict[str, tuple[int, ...]] = {
    "rl_train": (0, 1), "sft": (0, 1), "val": (0, 1, 2), "test": (0, 1, 2)}

# Every question ends with a sentence that states the output shape, e.g. "Return one row with one column: the count."
OUTPUT_SHAPE_RE = re.compile(r"(?:^|\s)Return [^.?!]*\brows?\b[^.?!]*: [^.?!]+\.$")


def canonical_json(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def param_key(db: str, family: str, params: dict) -> str:
    return hashlib.sha1(f"{db}|{family}|{canonical_json(params)}".encode()).hexdigest()


def make_task_id(db: str, family: str, params: dict, paraphrase: int) -> str:
    return hashlib.sha1(f"{db}|{family}|{canonical_json(params)}|{paraphrase}".encode()).hexdigest()[:12]


def split_for(db_split: str, key: str, eval_only: bool = False) -> str:
    """Split of a parameter set: every task on a test database is ``test``; train databases bucket by key.
    An evaluation-only family (F5, the unseen-family stratum) never gets rl_train or sft: it is ``val``
    on training databases."""
    if db_split == "test":
        return "test"
    if db_split != "train":
        raise ValueError(f"database split must be train or test, got {db_split!r}")
    if eval_only:
        return "val"
    bucket = int(key[:8], 16) % 100
    for name, upper in TRAIN_BUCKETS:
        if bucket < upper:
            return name
    raise AssertionError("unreachable")  # pragma: no cover


@dataclass(frozen=True)
class AnswerSpec:
    shape: Literal["scalar", "row", "table"]
    ncols: int
    ordered: bool
    float_digits: int


@dataclass(frozen=True)
class PerturbTargets:
    table: str
    filter_sql: str
    group_col: str | None
    invariant_under_irrelevant_delete: bool


@dataclass(frozen=True)
class Task:
    task_id: str
    db: str
    family: str
    tier: int
    params: dict
    paraphrase: int
    question: str
    reference_sql: str
    equivalent_sql: list[str]
    lazy_sql: list[str]
    answer: AnswerSpec
    targets: PerturbTargets
    split: Split
    empty_gold: bool = False
    extra: dict = field(default_factory=dict)

    @property
    def param_key(self) -> str:
        return param_key(self.db, self.family, self.params)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Task:
        d = dict(d)
        d["answer"] = AnswerSpec(**d["answer"])
        d["targets"] = PerturbTargets(**d["targets"])
        return cls(**d)


class TaskSet:
    """An in-memory task store (satisfies ``env.TaskStore``)."""

    def __init__(self, tasks: Iterable[Task]) -> None:
        self._tasks: dict[str, Task] = {}
        for t in tasks:
            if t.task_id in self._tasks:
                raise ValueError(f"duplicate task id {t.task_id}")
            self._tasks[t.task_id] = t

    def get(self, task_id: str) -> Task:
        return self._tasks[task_id]

    def ids(self) -> list[str]:
        return list(self._tasks)

    def __iter__(self) -> Iterator[Task]:
        return iter(self._tasks.values())

    def __len__(self) -> int:
        return len(self._tasks)

    def where(self, *, db: str | None = None, family: str | None = None, split: str | None = None) -> list[Task]:
        return [t for t in self if (db is None or t.db == db) and (family is None or t.family == family)
                and (split is None or t.split == split)]


def write_tasks(path: Path, tasks: Iterable[Task]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    n = 0
    with tmp.open("w") as f:
        for t in tasks:
            f.write(canonical_json(t.to_dict()) + "\n")
            n += 1
    tmp.replace(path)
    return n


def read_tasks(path: Path) -> TaskSet:
    with path.open() as f:
        return TaskSet(Task.from_dict(json.loads(line)) for line in f if line.strip())
