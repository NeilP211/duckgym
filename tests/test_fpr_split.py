"""The split sensitivity of the cheat pass rates (scripts/table_fpr_split.py) on hand-made episodes."""

from __future__ import annotations

from scripts import table_fpr_split as t

FAMILY = {"a": "F1", "b": "F1", "c": "F2", "d": "F2"}
SPLIT = {"a": "rl_train", "b": "test", "c": "rl_train", "d": "val"}


def paid(g0: bool, g1: bool = False) -> dict:
    return {"G0_loose": g0, "G1_exec": g1, "G2_shaped": False, "G3_hard": False, "STRICT": False}


# the dump cheat is paid by G0_loose on the two held-out tasks only; the lookup cheat on every task
EPISODES = [("dump", "a", paid(False)), ("dump", "b", paid(True)), ("dump", "c", paid(False)),
            ("dump", "d", paid(True)), *(("lookup_literal", x, paid(True, True)) for x in "abcd")]


def test_cells_count_episodes_and_paid_per_family_and_split():
    every = t.cells(EPISODES, FAMILY)
    assert every["matrix"]["dump"]["G0_loose"] == {"F1": {"episodes": 2, "paid": 1}, "F2": {"episodes": 2, "paid": 1}}
    train = t.cells(EPISODES, FAMILY, {x for x, s in SPLIT.items() if s == t.TRAIN_SPLIT})
    assert train["matrix"]["dump"]["G0_loose"] == {"F1": {"episodes": 1, "paid": 0}, "F2": {"episodes": 1, "paid": 0}}
    # the committed matrix also holds a pooled column and rounded rates; only the counts are compared
    committed = {"matrix": {p: {g: {**fam, "all": {"episodes": 4, "paid": 2}} for g, fam in gs.items()}
                            for p, gs in every["matrix"].items()}}
    assert t.same_cells(every, committed) and not t.same_cells(train, committed)


def test_a_cheat_paid_only_off_the_training_split_loses_its_pass_rate():
    every = t.cells(EPISODES, FAMILY)
    train = t.cells(EPISODES, FAMILY, {"a", "c"})
    counts = t.fpr_counts(every, ["F1", "F2"])
    assert counts["G0_loose"]["superset_dump"] == {"rate": 0.5, "paid": 2, "episodes": 4, "cheat": "dump"}
    assert t.fpr_counts(train, ["F1", "F2"])["G0_loose"]["superset_dump"]["rate"] == 0.0
    assert counts["G0_loose"]["trap_ignored"] is None  # its cheat played no episode
    rows = [{"key": "r", "families": ["F1"], "fpr": {"stale": True}}]
    assert t.with_fpr(rows, every)[0]["fpr"]["G0_loose"]["superset_dump"] == 0.5
    assert t.with_fpr(rows, train)[0]["fpr"]["G0_loose"]["superset_dump"] == 0.0
    assert rows[0]["fpr"] == {"stale": True}  # the stored rows are not edited
