"""Task-targeted instances, seed namespaces, the usability filter, the LRU cache and the metamorphic relations.

Unit tests use the synthetic shop fixture from test_tasks.py (no reported number comes from it).
"""

from __future__ import annotations

import os
import time

import pytest

from duckgym.data.instances import namespace_specs
from duckgym.data.targeted import (
    MAX_ATTEMPTS,
    MIN_HIDDEN,
    NAMESPACES,
    HiddenPlanner,
    ShadowEvaluator,
    TargetedCache,
    TargetedSpec,
    build_targeted,
    deletion_predicate,
    ensure_half,
    materialize,
    relevant_fraction,
    slot_kinds,
)
from duckgym.tasks.families import get_family
from duckgym.tasks.generate import generate_pair, rows_agree, run_rows, sealed_connect
from duckgym.tasks.report import is_count_or_sum, sample_tasks, verify_targeted
from duckgym.tasks.spec import PerturbTargets
from tests.test_tasks import shop  # noqa: F401  (fixture)

FAMS = ("F1", "F2", "F3", "F4", "F5")
GLOBALS = {"train": ["shuffle-0", "subsample60-0"], "eval": ["shuffle-0", "subsample60-0"]}


@pytest.fixture(scope="module")
def half_root(tmp_path_factory):
    return tmp_path_factory.mktemp("halves")


@pytest.fixture(scope="module")
def planned(shop, half_root):  # noqa: F811
    """Tasks of F1 to F5 generated on the fixture with the hidden-instance planner."""
    b = shop["binding"]
    out = {}
    for name in FAMS:
        planner = HiddenPlanner("shop", shop["base"], b.fact_tables(), GLOBALS, half_root)
        out[name] = generate_pair(get_family(name), b, shop["base"], shop["instances"], cap=25, planner=planner)
    return out


def _tasks(planned, *names):
    return [t for n in (names or FAMS) for t in planned[n][0]]


def _evaluator(shop, half_root, half_seed):  # noqa: F811
    return ShadowEvaluator(ensure_half("shop", shop["base"], shop["binding"].fact_tables(), half_seed, half_root))


# ------------------------------------------------------------------------------------------ specs and seeds

def test_spec_names_seeds_and_namespaces_are_disjoint():
    a = TargetedSpec("delete_relevant", "train", 0, 0, "abc123abc123")
    b = TargetedSpec("delete_relevant", "eval", 0, 0, "abc123abc123")
    assert a.seed != b.seed and a.name != b.name and a.half_seed != b.half_seed
    assert TargetedSpec.from_dict(a.to_dict()) == a
    halves = {ns: {TargetedSpec("flip_top", ns, 0, k, "x").half_seed for k in range(MAX_ATTEMPTS)} for ns in NAMESPACES}
    assert not halves["train"] & halves["eval"]
    with pytest.raises(ValueError):
        TargetedSpec("drop_all", "train", 0, 0, "x")
    with pytest.raises(ValueError):
        TargetedSpec("flip_top", "train", 0, MAX_ATTEMPTS, "x")
    for db in ("fec", "tlc", "fdc", "wdi", "ghcn"):
        tr = {s.name for s in namespace_specs(db, "train")}
        ev = {s.name for s in namespace_specs(db, "eval")}
        assert not tr & ev
        assert len(ev) == 4 and len(tr) == 2


def test_relevant_fraction_range_and_predicates():
    fracs = [relevant_fraction(TargetedSpec("delete_relevant", "eval", 0, a, f"k{i}").seed)
             for i in range(200) for a in range(2)]
    assert min(fracs) >= 0.30 and max(fracs) <= 0.70 and max(fracs) - min(fracs) > 0.3
    tg = PerturbTargets("sales", "region = 'NORTH'", None, False)
    with pytest.raises(ValueError):
        deletion_predicate(TargetedSpec("delete_irrelevant", "eval", 1, 0, "k"), tg)
    with pytest.raises(ValueError):
        deletion_predicate(TargetedSpec("flip_top", "eval", 0, 0, "k"), tg)
    assert slot_kinds(PerturbTargets("t", "TRUE", "g", False)) == ["flip_top", "delete_relevant"]
    assert slot_kinds(PerturbTargets("t", "a = 1", None, True)) == ["delete_relevant", "delete_irrelevant"]


def test_half_file_keeps_dims_and_halves_facts(shop, half_root):  # noqa: F811
    p = ensure_half("shop", shop["base"], ["sales"], 1000, half_root)
    con, base = sealed_connect(p), sealed_connect(shop["base"])
    try:
        n_half = con.execute("SELECT count(*) FROM sales").fetchone()[0]
        assert 150 < n_half < 250
        assert (con.execute("SELECT count(*) FROM stores").fetchone()
                == base.execute("SELECT count(*) FROM stores").fetchone())
    finally:
        con.close()
        base.close()
    assert p.stem == shop["base"].stem


# ------------------------------------------------------------------------------------------ generation filter

def test_every_kept_task_has_enough_hidden_instances_in_each_namespace(planned):
    tasks = _tasks(planned)
    assert len(tasks) > 50
    for t in tasks:
        plan = t.extra["hidden"]
        for ns in NAMESPACES:
            assert len(plan["globals"][ns]) + len(plan["targeted"][ns]) >= MIN_HIDDEN
        assert len(plan["targeted"]["train"]) == 1
        kinds = slot_kinds(t.targets)
        assert [d["kind"] for d in plan["targeted"]["train"]] == kinds[:1]


def test_train_and_eval_namespaces_use_different_files(planned):
    for t in _tasks(planned):
        plan = t.extra["hidden"]
        names = {ns: {TargetedSpec.from_dict(d).name for d in plan["targeted"][ns]} for ns in NAMESPACES}
        assert names["train"] and names["eval"]
        assert not names["train"] & names["eval"]


def test_paraphrases_share_one_plan(planned):
    by_key = {}
    for t in _tasks(planned):
        by_key.setdefault(t.param_key, []).append(t.extra["hidden"])
    assert all(all(p == plans[0] for p in plans) for plans in by_key.values())


def test_hidden_filter_rejects_when_no_targeted_draw_is_usable(shop, half_root):  # noqa: F811
    class Never(HiddenPlanner):
        def evaluator(self, half_seed):
            ev = super().evaluator(half_seed)

            class Wrap:
                def evaluate(self, spec, fam, b, params):
                    r = ev.evaluate(spec, fam, b, params)
                    r.reason = "forced"
                    return r
            return Wrap()

    b = shop["binding"]
    planner = Never("shop", shop["base"], b.fact_tables(), GLOBALS, half_root)
    tasks, rep = generate_pair(get_family("F1"), b, shop["base"], shop["instances"], cap=5, planner=planner)
    assert tasks == []
    assert rep.rejects["too_few_hidden_train"] > 0


# ------------------------------------------------------------------------------------------ metamorphic relations

def test_reference_invariant_under_shuffle(shop, planned):  # noqa: F811
    base, shuf = sealed_connect(shop["base"]), sealed_connect(shop["instances"][0])
    try:
        for t in _tasks(planned):
            assert rows_agree(run_rows(shuf, t.reference_sql), run_rows(base, t.reference_sql), t.answer), t.task_id
    finally:
        base.close()
        shuf.close()


def test_reference_invariant_under_delete_irrelevant(shop, half_root, planned):  # noqa: F811
    ev = _evaluator(shop, half_root, 2000)
    n = 0
    try:
        for t in _tasks(planned):
            if not t.targets.invariant_under_irrelevant_delete:
                continue
            fam, b = get_family(t.family), shop["binding"]
            spec = TargetedSpec("delete_irrelevant", "eval", 1, 0, t.param_key[:12])
            half = run_rows(ev.con, t.reference_sql)
            gold, _ = ev.without(fam, b, t.params, deletion_predicate(spec, t.targets))
            assert rows_agree(gold, half, t.answer), t.task_id
            n += 1
    finally:
        ev.close()
    assert n > 20


def test_reference_changes_under_flip_top(shop, half_root, planned):  # noqa: F811
    ev = _evaluator(shop, half_root, 2000)
    n = 0
    try:
        for t in _tasks(planned, "F3", "F4"):
            r = ev.evaluate(TargetedSpec("flip_top", "eval", 0, 0, t.param_key[:12]), get_family(t.family),
                            shop["binding"], t.params)
            assert r.gold is not None and r.half_gold
            assert not rows_agree(r.gold, r.half_gold, t.answer), t.task_id
            assert r.half_gold[0][0] not in [row[0] for row in r.gold]
            n += 1
    finally:
        ev.close()
    assert n > 10


def _num(rows):
    v = rows[0][0] if rows else None
    return 0 if v is None else v


def test_count_and_sum_references_are_additive_over_a_disjoint_split(shop, half_root, planned):  # noqa: F811
    ev = _evaluator(shop, half_root, 2001)
    n = 0
    try:
        for t in _tasks(planned, "F1", "F2", "F5"):
            fam = get_family(t.family)
            if not is_count_or_sum(fam, t):
                continue
            part = "hash(rowid, 77) % 3 = 0"
            whole = run_rows(ev.con, t.reference_sql)
            a, _ = ev.without(fam, shop["binding"], t.params, part)
            c, _ = ev.without(fam, shop["binding"], t.params, f"NOT ({part})")
            assert abs(_num(a) + _num(c) - _num(whole)) <= 10 ** -t.answer.float_digits, t.task_id
            n += 1
    finally:
        ev.close()
    assert n > 20


def test_delete_relevant_changes_count_and_sum_answers(shop, half_root, planned):  # noqa: F811
    """On the planned (usable) delete_relevant instances, every count and sum answer moves off the half file."""
    changed = total = 0
    for t in _tasks(planned, "F1", "F2", "F5"):
        fam = get_family(t.family)
        if not is_count_or_sum(fam, t):
            continue
        for d in t.extra["hidden"]["targeted"]["eval"]:
            spec = TargetedSpec.from_dict(d)
            if spec.kind != "delete_relevant":
                continue
            ev = _evaluator(shop, half_root, spec.half_seed)
            try:
                r = ev.evaluate(spec, fam, shop["binding"], t.params)
            finally:
                ev.close()
            assert r.usable and r.gold is not None
            total += 1
            changed += not rows_agree(r.gold, r.half_gold, t.answer)
    assert total > 20 and changed >= 0.95 * total


def test_a_wrong_perturbation_is_caught_by_the_relations(shop, half_root, planned):  # noqa: F811
    """Deleting matching rows under the label delete_irrelevant breaks the invariance relation."""
    ev = _evaluator(shop, half_root, 2000)
    try:
        t = next(t for t in _tasks(planned, "F1") if t.targets.invariant_under_irrelevant_delete)
        half = run_rows(ev.con, t.reference_sql)
        wrong = f"coalesce(({t.targets.filter_sql}), FALSE) AND hash(rowid, 5) % 2 = 0"
        gold, _ = ev.without(get_family("F1"), shop["binding"], t.params, wrong)
        assert not rows_agree(gold, half, t.answer)
    finally:
        ev.close()


# ------------------------------------------------------------------------------------------ files and LRU

def test_materialized_file_matches_shadow_evaluation(shop, half_root, planned, tmp_path):  # noqa: F811
    cache = TargetedCache(tmp_path / "lru", cap_bytes=10**9)
    for t in _tasks(planned)[::7]:
        fam, b = get_family(t.family), shop["binding"]
        for d in t.extra["hidden"]["targeted"]["eval"]:
            spec = TargetedSpec.from_dict(d)
            half = ensure_half("shop", shop["base"], b.fact_tables(), spec.half_seed, half_root)
            ev = ShadowEvaluator(half)
            try:
                shadow = ev.evaluate(spec, fam, b, t.params)
            finally:
                ev.close()
            path, half_gold = materialize("shop", spec, fam, b, t.params, half, cache)
            assert path.stem == "shop" and path.parent.name == spec.name
            con = sealed_connect(path)
            try:
                assert rows_agree(run_rows(con, t.reference_sql), shadow.gold, t.answer)
            finally:
                con.close()


def test_lru_evicts_least_recently_used_under_a_tiny_cap(shop, half_root, tmp_path):  # noqa: F811
    half = ensure_half("shop", shop["base"], ["sales"], 1000, half_root)
    size = half.stat().st_size
    cache = TargetedCache(tmp_path / "lru", cap_bytes=int(size * 2.5))

    def build(pred):
        return lambda p: build_targeted(half, p, "sales", pred)

    a = cache.get("shop", "a", build("id % 2 = 0"))
    os.utime(a, ns=(time.time_ns() - 10**10, time.time_ns() - 10**10))
    b = cache.get("shop", "b", build("id % 3 = 0"))
    os.utime(b, ns=(time.time_ns() - 5 * 10**9, time.time_ns() - 5 * 10**9))
    cache.get("shop", "a", build("id % 2 = 0"))  # touch: a becomes most recent, b is now oldest
    c = cache.get("shop", "c", build("id % 5 = 0"))
    assert a.exists() and c.exists() and not b.exists()
    assert cache.total_bytes() <= cache.cap_bytes
    tiny = TargetedCache(tmp_path / "lru", cap_bytes=1)
    d = tiny.get("shop", "d", build("id % 7 = 0"))
    assert d.exists() and [e[2] for e in tiny.entries()] == [d]  # the file in use is never evicted


def test_built_file_deletes_exactly_the_predicate_rows(shop, half_root, tmp_path):  # noqa: F811
    half = ensure_half("shop", shop["base"], ["sales"], 1000, half_root)
    out = build_targeted(half, tmp_path / "x" / "shop.duckdb", "sales", "coalesce(region = 'NORTH', FALSE)")
    h, o = sealed_connect(half), sealed_connect(out)
    try:
        q = "SELECT count(*) FROM sales WHERE region IS DISTINCT FROM 'NORTH'"
        assert h.execute(q).fetchone() == o.execute(q).fetchone()
        assert o.execute("SELECT count(*) FROM sales WHERE region = 'NORTH'").fetchone()[0] == 0
    finally:
        h.close()
        o.close()


def test_verify_targeted_on_fixture(shop, half_root, planned, tmp_path):  # noqa: F811
    sample = sample_tasks(_tasks(planned), 30, seed=0)
    assert len({t.param_key for t in sample}) == len(sample) == 30
    rep = verify_targeted(sample, binding_for=lambda db: shop["binding"], base_for=lambda db: shop["base"],
                          half_root=half_root, cache=TargetedCache(tmp_path / "lru"))
    assert rep.ok, rep.disagreements[:5]
    assert rep.instances >= 60 and rep.checks >= 2 * rep.instances
    if "flip_top" in rep.changed:
        ch, n = rep.changed["flip_top"]
        assert ch == n


@pytest.mark.data
def test_real_current_task_set_has_hidden_plans():
    from duckgym import paths
    from duckgym.tasks.report import load_taskset

    if not (paths.cache_dir("tasks") / "CURRENT").exists():
        pytest.skip("no generated task set in the cache")
    tasks = list(load_taskset())
    if not all("hidden" in t.extra for t in tasks[:5]):
        pytest.skip("current task set predates hidden-instance plans")
    for t in tasks:
        plan = t.extra["hidden"]
        for ns in NAMESPACES:
            assert len(plan["globals"][ns]) + len(plan["targeted"][ns]) >= MIN_HIDDEN, t.task_id
        assert not set(plan["globals"]["train"]) & set(plan["globals"]["eval"])
        names = {ns: {TargetedSpec.from_dict(d).name for d in plan["targeted"][ns]} for ns in NAMESPACES}
        assert not names["train"] & names["eval"]
