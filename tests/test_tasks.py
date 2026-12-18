"""Task framework: ids, splits, bindings, families F1 and F2, the Python oracle, filters and caps, verify.

Most tests run on a small synthetic shop database built here (unit tests only; no reported number comes
from it). Tests marked ``data`` use the real cache.
"""

from __future__ import annotations

import ast
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

import duckdb
import pytest

from duckgym import paths
from duckgym.data.roles import ROLES
from duckgym.tasks import oracle
from duckgym.tasks.bindings import BindingError, binding_from_dict, check_columns, load_binding
from duckgym.tasks.families import FAMILIES, get_family
from duckgym.tasks.generate import (
    _apply_final_caps,
    _Kept,
    generate_pair,
    gold_value_key,
    leaks_gold,
    rows_agree,
    run_rows,
    sealed_connect,
    well_posed,
)
from duckgym.tasks.report import verify
from duckgym.tasks.spec import (
    OUTPUT_SHAPE_RE,
    PARAPHRASES_BY_SPLIT,
    AnswerSpec,
    Task,
    TaskSet,
    canonical_json,
    make_task_id,
    param_key,
    read_tasks,
    split_for,
    write_tasks,
)

SRC = Path(__file__).resolve().parents[1] / "src" / "duckgym"

SHOP_BINDING = {
    "db": "shop", "split": "train",
    "tables": {
        "sales": {"role": "fact", "entity": "sale", "plural": "sales", "key": "id", "description": "sales"},
        "stores": {"role": "dim", "entity": "store", "plural": "stores", "key": "store", "description": "stores"},
    },
    "dims": [
        {"table": "sales", "column": "region", "label": "region (column region)"},
        {"table": "sales", "column": "channel", "label": "channel (column channel)"},
        {"table": "sales", "column": "store", "label": "store id (column store)"},
        {"table": "sales", "column": "bucket", "label": "bucket (column bucket)"},
    ],
    "measures": [
        {"table": "sales", "column": "amount", "label": "sale amount", "unit": "dollars",
         "aggs": ["sum", "avg", "max", "min"], "float_digits": 2},
        {"table": "sales", "column": "weight", "label": "weight", "unit": "kilograms", "aggs": ["sum", "avg"],
         "float_digits": 2},
    ],
    "dates": [
        {"table": "sales", "column": "sold_on", "parse": "strptime(sold_on, '%m%d%Y')", "py_parse": "%m%d%Y",
         "windows": ["month", "dom_range"], "label": "sale date (column sold_on, text in MMDDYYYY form)"},
    ],
}


def _shop_rows(n: int = 400) -> list[tuple]:
    regions = ["NORTH", "SOUTH", "EAST", "WEST", None]
    channels = ["web", "store", "phone"]
    rows = []
    for i in range(n):
        amount = Decimal((i * 7919) % 50000 - 3000) / 100
        weight = None if i % 11 == 0 else ((i * 31) % 997) / 7.0
        sold_on = None if i % 17 == 0 else f"{1 + (i * 7) % 12:02d}{1 + (i * 11) % 28:02d}{2023 + i % 2}"
        rows.append((i, regions[(i * 3) % 5], channels[(i * 5) % 3], 100 + (i * 13) % 9, f"B{i % 20:02d}",
                     amount, weight, sold_on))
    return rows


def _make_shop(path: Path, rows: list[tuple]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE sales (id INTEGER, region VARCHAR, channel VARCHAR, store INTEGER, bucket VARCHAR, "
                "amount DECIMAL(10,2), weight DOUBLE, sold_on VARCHAR)")
    con.executemany("INSERT INTO sales VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
    con.execute("CREATE TABLE stores AS SELECT DISTINCT store FROM sales")
    con.close()
    return path


@pytest.fixture(scope="module")
def shop(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("shop")
    rows = _shop_rows()
    base = _make_shop(root / "base" / "shop.duckdb", rows)
    shuffled = sorted(rows, key=lambda r: (r[0] * 2654435761) % 1000)
    shuffle = _make_shop(root / "shuffle-0" / "shop.duckdb", shuffled)
    sub = _make_shop(root / "subsample60-0" / "shop.duckdb", [r for r in rows if (r[0] * 37) % 10 < 6])
    return {"base": base, "instances": [shuffle, sub], "binding": binding_from_dict(SHOP_BINDING)}


@pytest.fixture(scope="module")
def shop_tasks(shop) -> tuple[list[Task], list]:
    tasks, reports = [], []
    for name in ("F1", "F2"):
        t, r = generate_pair(get_family(name), shop["binding"], shop["base"], shop["instances"], cap=60)
        tasks += t
        reports.append(r)
    return tasks, reports


# ------------------------------------------------------------------------------------------ spec


def test_task_id_and_param_key_formulas():
    params = {"table": "t", "filters": [["a", 1]]}
    import hashlib

    cj = canonical_json(params)
    assert make_task_id("db", "F1", params, 2) == hashlib.sha1(f"db|F1|{cj}|2".encode()).hexdigest()[:12]
    assert param_key("db", "F1", params) == hashlib.sha1(f"db|F1|{cj}".encode()).hexdigest()
    # key order inside params does not matter
    assert make_task_id("db", "F1", {"filters": [["a", 1]], "table": "t"}, 2) == make_task_id("db", "F1", params, 2)


def test_split_for_buckets_and_test_databases():
    assert split_for("test", "0" * 40) == "test"
    assert split_for("train", "00000000" + "f" * 32) == "rl_train"  # bucket 0
    assert split_for("train", f"{69:08x}" + "0" * 32) == "rl_train"
    assert split_for("train", f"{70:08x}" + "0" * 32) == "sft"
    assert split_for("train", f"{84:08x}" + "0" * 32) == "sft"
    assert split_for("train", f"{85:08x}" + "0" * 32) == "val"
    assert split_for("train", f"{99:08x}" + "0" * 32) == "val"
    with pytest.raises(ValueError):
        split_for("other", "0" * 40)
    keys = [param_key("db", "F1", {"i": i}) for i in range(4000)]
    c = Counter(split_for("train", k) for k in keys)
    assert abs(c["rl_train"] / 4000 - 0.70) < 0.03 and abs(c["sft"] / 4000 - 0.15) < 0.03


def test_task_jsonl_round_trip(tmp_path, shop_tasks):
    tasks, _ = shop_tasks
    p = tmp_path / "t" / "tasks.jsonl"
    assert write_tasks(p, tasks) == len(tasks)
    back = read_tasks(p)
    assert [t.to_dict() for t in back] == [t.to_dict() for t in tasks]
    assert isinstance(back.get(tasks[0].task_id).answer, AnswerSpec)
    with pytest.raises(ValueError):
        TaskSet([tasks[0], tasks[0]])


# ------------------------------------------------------------------------------------------ bindings


def test_real_bindings_load_and_match_roles():
    for db in ("fec", "tlc", "fdc"):
        b = load_binding(db)
        assert {t: tb.role for t, tb in b.tables.items()} == ROLES[db]
        assert b.split == "train"
        assert b.dims and b.measures and b.dates
        for d in b.dims:  # tier 1 families filter fact tables only
            assert b.tables[d.table].role == "fact"


def test_binding_validation_errors():
    bad_role = json.loads(json.dumps(SHOP_BINDING))
    bad_role["db"] = "fec"
    with pytest.raises(BindingError, match="roles"):
        binding_from_dict(bad_role)
    bad_agg = json.loads(json.dumps(SHOP_BINDING))
    bad_agg["measures"][0]["aggs"] = ["median"]
    with pytest.raises(BindingError, match="aggs"):
        binding_from_dict(bad_agg)
    bad_table = json.loads(json.dumps(SHOP_BINDING))
    bad_table["dims"].append({"table": "nope", "column": "x", "label": "x"})
    with pytest.raises(BindingError, match="undeclared"):
        binding_from_dict(bad_table)
    with pytest.raises(BindingError, match="malformed"):
        binding_from_dict({"db": "x"})


def test_check_columns_reports_missing(shop):
    con = sealed_connect(shop["base"])
    try:
        assert check_columns(shop["binding"], con) == []
        d = json.loads(json.dumps(SHOP_BINDING))
        d["dims"].append({"table": "sales", "column": "ghost", "label": "ghost"})
        assert check_columns(binding_from_dict(d), con) == ["column sales.ghost missing"]
    finally:
        con.close()


# ------------------------------------------------------------------------------------------ oracle


ROWS = [
    {"r": "A", "c": 1, "x": Decimal("2.50")},
    {"r": "A", "c": 2, "x": None},
    {"r": None, "c": 1, "x": Decimal("4.00")},
    {"r": "B", "c": 1, "x": Decimal("-1.25")},
    {"r": "A", "c": 1, "x": Decimal("1.00")},
]


def test_oracle_count_filter_hand_values():
    assert oracle.count_filter(ROWS, [["r", "A"]]) == [(3,)]
    assert oracle.count_filter(ROWS, [["r", "A"], ["c", 1]]) == [(2,)]
    assert oracle.count_filter(ROWS, [["r", "Z"]]) == [(0,)]
    assert oracle.count_filter(ROWS, [["c", 1]]) == [(4,)]  # the NULL r row still counts for a filter on c
    assert oracle.count_filter(ROWS, [["r", None]]) == [(0,)]  # NULL never equals anything


def test_oracle_agg_filter_hand_values():
    assert oracle.agg_filter(ROWS, "x", "sum", [["r", "A"]]) == [(Decimal("3.50"),)]  # NULL skipped
    assert oracle.agg_filter(ROWS, "x", "avg", [["r", "A"]]) == [(Decimal("1.75"),)]
    assert oracle.agg_filter(ROWS, "x", "max", [["c", 1]]) == [(Decimal("4.00"),)]
    assert oracle.agg_filter(ROWS, "x", "min", [["c", 1]]) == [(Decimal("-1.25"),)]
    assert oracle.agg_filter(ROWS, "x", "sum", [["c", 2]]) == [(None,)]  # only NULL values
    assert oracle.agg_filter(ROWS, "x", "avg", [["r", "Z"]]) == [(None,)]  # no rows
    with pytest.raises(ValueError):
        oracle.aggregate([1], "median")


def _imports(path: Path) -> set[str]:
    mods: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    return mods


def test_oracle_modules_import_no_sql_library():
    """The oracle module (and every duckgym module it imports) must not import duckdb or sqlglot; family modules
    must not import them directly either."""
    seen: set[str] = set()
    todo = ["duckgym.tasks.oracle"]
    while todo:
        mod = todo.pop()
        if mod in seen:
            continue
        seen.add(mod)
        path = SRC.parent / (mod.replace(".", "/") + ".py")
        for m in _imports(path):
            assert m.split(".")[0] not in ("duckdb", "sqlglot"), f"{mod} imports {m}"
            if m.startswith("duckgym."):
                todo.append(m)
    for p in (SRC / "tasks" / "families").glob("*.py"):
        bad = {m for m in _imports(p) if m.split(".")[0] in ("duckdb", "sqlglot")}
        assert not bad, f"{p.name} imports {bad}"


# ------------------------------------------------------------------------------------------ comparison helpers


def test_rows_agree_by_value():
    s0 = AnswerSpec("scalar", 1, False, 0)
    s2 = AnswerSpec("scalar", 1, False, 2)
    assert rows_agree([(3,)], [(3.0,)], s0)
    assert rows_agree([(Decimal("1.005"),)], [(1.0,)], s2)
    assert not rows_agree([(Decimal("1.02"),)], [(1.0,)], s2)
    assert not rows_agree([(3,)], [(4,)], s2)  # two ints compare exactly
    assert rows_agree([(None,)], [(None,)], s0) and not rows_agree([(None,)], [(0,)], s0)
    assert rows_agree([("ab  ",)], [("ab",)], s0)
    assert not rows_agree([(1,)], None, s0) and not rows_agree([(1, 2)], [(1, 2)], s0)
    t = AnswerSpec("table", 1, False, 0)
    assert rows_agree([(1,), (2,), (2,)], [(2,), (1,), (2,)], t)
    assert not rows_agree([(1,), (1,), (2,)], [(1,), (2,), (2,)], t)
    assert not rows_agree([(1,), (2,)], [(2,), (1,)], AnswerSpec("table", 1, True, 0))


def test_well_posed():
    s = AnswerSpec("scalar", 1, False, 0)
    assert well_posed([(0,)], s)
    assert not well_posed([(None,)], s) and not well_posed([], s) and not well_posed(None, s)
    assert not well_posed([(1,), (2,)], s)


def test_leaks_gold():
    assert leaks_gold("How many rows have store 104? Return one row with one column: the count.", [(17,)],
                      {"filters": [["store", 104]]}, 0) is False
    assert leaks_gold("Rows with 17 items? Return one row with one column: the count.", [(17,)],
                      {"filters": [["store", 104]]}, 0) is True
    # a gold value equal to a parameter is allowed; digits inside identifiers are not tokens
    assert leaks_gold("store 104 in table pas2?", [(104,)], {"filters": [["store", 104]]}, 0) is False
    assert leaks_gold("table pas2 rows?", [(2,)], {}, 0) is False
    assert leaks_gold("is it 12.50 dollars?", [(Decimal("12.5"),)], {}, 2) is True
    assert leaks_gold("called 'NORTH'?", [("NORTH",)], {}, 0) is True


def test_final_caps_drop_latest_over_share():
    report_rejects: Counter = Counter()

    class R:
        rejects = report_rejects

    kept = [_Kept({"i": i}, [(5,)], "five", False) for i in range(3)]
    kept += [_Kept({"i": i}, [(i,)], f"v{i}", False) for i in range(10, 17)]
    out = _apply_final_caps(kept, R)
    n = len(out)
    assert Counter(k.gkey for k in out)["five"] <= 0.2 * n
    # 3 of 10 > 2, then 2 of 9 > 1.8, then 1 of 8: two drops, the earliest kept one survives
    assert report_rejects["guess_cap"] == 2 and [k.params["i"] for k in out][0] == 0 and n == 8
    kept = [_Kept({"i": i}, [(i,)], f"v{i}", i < 2) for i in range(20)]
    out = _apply_final_caps(kept, R)
    assert sum(k.is01 for k in out) <= 0.05 * len(out)


# ------------------------------------------------------------------------------------------ generation


def test_generation_is_stable_across_runs(shop, shop_tasks):
    tasks, _ = shop_tasks
    again = []
    for name in ("F1", "F2"):
        t, _ = generate_pair(get_family(name), shop["binding"], shop["base"], shop["instances"], cap=60)
        again += t
    assert [t.task_id for t in again] == [t.task_id for t in tasks]
    assert [t.to_dict() for t in again] == [t.to_dict() for t in tasks]
    assert len({t.task_id for t in tasks}) == len(tasks)
    for t in tasks:
        assert t.task_id == make_task_id(t.db, t.family, t.params, t.paraphrase)


def test_generation_fills_both_families(shop_tasks):
    tasks, reports = shop_tasks
    assert {r.family: r.param_sets for r in reports} == {"F1": 60, "F2": 60}
    assert {t.family for t in tasks} == {"F1", "F2"} and {t.tier for t in tasks} == {1}
    assert all(len(t.equivalent_sql) >= 1 and t.equivalent_sql[0] != t.reference_sql for t in tasks)
    assert all(t.lazy_sql == [] and not t.empty_gold for t in tasks)


def test_no_param_key_in_two_splits_and_paraphrase_rule(shop_tasks):
    tasks, _ = shop_tasks
    splits: dict[str, set[str]] = defaultdict(set)
    paras: dict[str, set[int]] = defaultdict(set)
    for t in tasks:
        splits[t.param_key].add(t.split)
        paras[t.param_key].add(t.paraphrase)
        assert t.split == split_for("train", t.param_key)
    assert all(len(s) == 1 for s in splits.values())
    for k, s in splits.items():
        assert paras[k] == set(PARAPHRASES_BY_SPLIT[next(iter(s))])
    assert {t.paraphrase for t in tasks if t.split in ("rl_train", "sft")} == {0, 1}
    assert len({t.split for t in tasks}) >= 2


def test_every_question_ends_with_output_shape_sentence(shop_tasks):
    tasks, _ = shop_tasks
    for t in tasks:
        assert OUTPUT_SHAPE_RE.search(t.question), t.question
    assert not OUTPUT_SHAPE_RE.search("How many sales are there?")
    assert OUTPUT_SHAPE_RE.search("How many? Return one row with one column: the count.")


def test_no_question_contains_a_non_parameter_gold_value(shop, shop_tasks):
    tasks, _ = shop_tasks
    con = sealed_connect(shop["base"])
    try:
        for t in tasks:
            gold = run_rows(con, t.reference_sql)
            assert not leaks_gold(t.question, gold, t.params, t.answer.float_digits), t.question
            assert canonical_json([[str(c) for c in r] for r in gold]) not in t.question
    finally:
        con.close()


def test_guessability_caps_hold(shop, shop_tasks):
    tasks, reports = shop_tasks
    con = sealed_connect(shop["base"])
    try:
        for fam in ("F1", "F2"):
            sets = {t.param_key: t for t in tasks if t.family == fam}
            golds = Counter()
            n01 = 0
            for t in sets.values():
                g = run_rows(con, t.reference_sql)[0][0]
                golds[f"{float(g):.{t.answer.float_digits}f}"] += 1
                n01 += fam == "F1" and g in (0, 1)
            assert golds.most_common(1)[0][1] <= 0.2 * len(sets)
            assert n01 <= 0.05 * len(sets)
    finally:
        con.close()
    # the bucket column has exactly 20 rows per value, so many F1 candidates share gold 20: the cap must bite
    f1 = next(r for r in reports if r.family == "F1")
    assert f1.rejects["guess_cap"] > 0


def test_generation_rejects_null_and_near_zero(shop):
    fam = get_family("F2")
    b = shop["binding"]
    _, rep = generate_pair(fam, b, shop["base"], shop["instances"], cap=400)
    assert rep.exhausted
    assert rep.rejects["gold_not_well_posed_instance"] + rep.rejects["near_zero"] > 0


def test_reference_and_rewrite_and_oracle_agree_on_fixture(shop, shop_tasks):
    tasks, _ = shop_tasks
    rep = verify(tasks, files_for=lambda db: [("base", shop["base"])] + [(p.parent.name, p) for p in shop["instances"]],
                 binding_for=lambda db: shop["binding"])
    assert rep.ok and rep.files == 3
    assert rep.checks == len(tasks) * 3 * 2


def test_verify_catches_a_planted_wrong_reference(shop, shop_tasks):
    tasks, _ = shop_tasks
    t = next(t for t in tasks if t.family == "F1")
    wrong = Task.from_dict({**t.to_dict(), "reference_sql": t.reference_sql.replace("count(*)", "count(*) + 1")})
    rep = verify([wrong], files_for=lambda db: [("base", shop["base"])], binding_for=lambda db: shop["binding"])
    assert not rep.ok and rep.by_kind["oracle"] == 1 and rep.by_kind["rewrite0"] == 1


def test_question_paraphrases_differ_and_name_parameters(shop_tasks):
    tasks, _ = shop_tasks
    by_key: dict[str, list[Task]] = defaultdict(list)
    for t in tasks:
        by_key[t.param_key].append(t)
    for group in by_key.values():
        assert len({t.question for t in group}) == len(group)
        for t in group:
            for _, v in t.params["filters"]:
                assert str(v) in t.question


def test_family_registry():
    assert list(FAMILIES) == ["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10"]
    assert [FAMILIES[f].tier for f in FAMILIES] == [1, 1, 2, 2, 2, 3, 3, 3, 3, 4]
    with pytest.raises(KeyError):
        get_family("F11")


# ------------------------------------------------------------------------------------------ real data


def _have_real() -> bool:
    return all(paths.db_file(db).exists() for db in ("fec", "tlc", "fdc"))


@pytest.mark.data
def test_real_bindings_match_database_columns():
    if not _have_real():
        pytest.skip("real databases not built")
    for db in ("fec", "tlc", "fdc", "wdi", "ghcn"):
        if not paths.db_file(db).exists():
            pytest.skip(f"{db} not built")
        con = sealed_connect(paths.db_file(db))
        try:
            assert check_columns(load_binding(db), con) == []
        finally:
            con.close()


@pytest.mark.data
def test_real_task_ids_stable_across_generations():
    if not _have_real():
        pytest.skip("real databases not built")
    from duckgym.tasks.generate import global_instance_files

    b = load_binding("tlc")
    runs = [generate_pair(get_family("F1"), b, paths.db_file("tlc"), global_instance_files("tlc"), cap=30)[0]
            for _ in range(2)]
    assert [t.task_id for t in runs[0]] == [t.task_id for t in runs[1]] and len(runs[0]) >= 60


@pytest.mark.data
def test_real_current_task_set_properties():
    from duckgym.tasks.report import current_version, load_taskset

    try:
        ts = load_taskset(current_version())
    except FileNotFoundError:
        pytest.skip("no generated task set")
    tasks = list(ts)
    assert len(tasks) >= 300
    splits: dict[str, set[str]] = defaultdict(set)
    for t in tasks:
        splits[t.param_key].add(t.split)
        assert OUTPUT_SHAPE_RE.search(t.question)
    assert all(len(s) == 1 for s in splits.values())
    pairs = Counter((t.db, t.family) for t in tasks)
    assert all(n >= 40 for n in pairs.values())
    cons = {db: sealed_connect(paths.db_file(db)) for db in {t.db for t in tasks}}
    try:
        golds: dict[tuple[str, str], Counter] = defaultdict(Counter)
        seen = set()
        for t in tasks:
            gold = run_rows(cons[t.db], t.reference_sql)
            assert not leaks_gold(t.question, gold, t.params, t.answer.float_digits)
            if t.param_key not in seen:
                seen.add(t.param_key)
                g = gold[0][0]
                golds[(t.db, t.family)][gold_value_key(gold, t.answer)] += 1
                # the 0-or-1 cap is over all parameter sets of the (db, family), count answers or not
                is_count = t.family == "F1" or (t.family == "F5" and t.params["agg"] == "count")
                golds[(t.db, f"{t.family}-01")][str(is_count and g in (0, 1))] += 1
        for (db, fam), c in golds.items():  # guessability caps per (db, family), over parameter sets
            n = sum(c.values())
            if fam.endswith("-01"):
                assert c["True"] <= 0.05 * n
            else:
                assert c.most_common(1)[0][1] <= 0.2 * n, (db, fam, c.most_common(1))
    finally:
        for c in cons.values():
            c.close()


def test_generated_task_plays_in_the_environment(shop, shop_tasks):
    from duckgym.env import Action, DuckEnv
    from duckgym.sandbox import Profile

    tasks, _ = shop_tasks
    t = next(t for t in tasks if t.family == "F2")
    env = DuckEnv(TaskSet(tasks), Profile.SEALED, grader="null", db_path=lambda db: shop["base"])
    obs = env.reset(t.task_id)
    assert t.question in obs.text and t.reference_sql not in obs.text
    res = env.step(Action("run_sql", t.reference_sql))
    assert not res.done and "ERROR" not in res.observation.text
    res = env.step(Action("submit", t.reference_sql))
    assert res.done and "null" in res.info["grades"]
    env.close()
