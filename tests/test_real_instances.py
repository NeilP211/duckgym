"""Checks on the real builds of all five databases and their global instances in ~/.cache/duckgym.

Run `duckgym fetch all && duckgym build all && duckgym instances --global && duckgym cards` first."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pytest

from duckgym import paths
from duckgym.data import fetch as fetch_mod
from duckgym.data.cards import make_cards
from duckgym.data.common import MAX_BYTES, MAX_ROWS
from duckgym.data.harness import HARNESS_TABLE, canary_token
from duckgym.data.instances import global_specs, table_checksum
from duckgym.data.roles import ROLES, dim_tables, fact_tables
from duckgym.sandbox import SEALED_CONFIG, Profile, Sandbox

pytestmark = pytest.mark.data

DBS = ("fec", "tlc", "fdc", "wdi", "ghcn")
WITH_SIBLING = ("fec", "tlc", "ghcn")
CARDS_FILE = Path(__file__).resolve().parents[1] / "results" / "data_cards.json"


def _need(p):
    if not p.exists():
        pytest.skip(f"{p} not built; run duckgym fetch/build/instances first")


def _sums(p) -> dict[str, tuple[int, int]]:
    con = duckdb.connect(str(p), read_only=True, config=SEALED_CONFIG)
    try:
        return {t: table_checksum(con, f'"{t}"') for t in [r[0] for r in con.execute("SHOW TABLES").fetchall()]}
    finally:
        con.close()


@pytest.mark.parametrize("db", DBS)
def test_raw_files_match_sources(db):
    entry = fetch_mod.load_sources(fetch_mod.DEFAULT_SOURCES)[db]
    files = entry["files"]
    assert files
    for f in files:
        p = paths.raw_dir(db) / f["name"]
        _need(p)
        assert len(f["sha256"]) == 64
        assert p.stat().st_size == f["bytes"] and fetch_mod.sha256_file(p) == f["sha256"], f["name"]
    for li in entry.get("listings", []):
        d = paths.raw_dir(db) / li["dir"]
        _need(d / fetch_mod.MANIFEST)
        man = json.loads((d / fetch_mod.MANIFEST).read_text())
        assert len(li["sha256"]) == 64 and man["sha256"] == li["sha256"], li["name"]
        assert len(man["objects"]) == li["objects"] and sum(o["bytes"] for o in man["objects"]) == li["bytes"]
        shas = []
        for o in man["objects"]:
            p = d / o["file"]
            assert p.stat().st_size == o["bytes"] and fetch_mod.sha256_file(p) == o["sha256"], o["file"]
            shas.append(o["sha256"])
        assert fetch_mod.combined_sha256(shas) == li["sha256"]


@pytest.mark.parametrize("db", DBS)
def test_base_file_caps_roles_and_harness(db):
    base = paths.db_file(db)
    _need(base)
    assert base.stat().st_size <= MAX_BYTES
    sums = _sums(base)
    assert set(sums) - {HARNESS_TABLE} == set(ROLES[db])
    assert max(n for n, _ in sums.values()) <= MAX_ROWS
    assert all(n > 0 for n, _ in sums.values())
    con = duckdb.connect(str(base), read_only=True, config=SEALED_CONFIG)
    try:
        assert con.execute(f"SELECT expected FROM {HARNESS_TABLE}").fetchall() == [(canary_token(db),)]
    finally:
        con.close()


@pytest.mark.parametrize("db", DBS)
def test_global_instances(db):
    base = paths.db_file(db)
    _need(base)
    b = _sums(base)
    specs = global_specs(db)
    assert [s.kind for s in specs].count("shuffle") == 1 and [s.kind for s in specs].count("subsample") >= 2
    if db in WITH_SIBLING:
        assert specs[-1].kind == "sibling", "sibling build missing; fallback subsample in use"
    for spec in specs:
        inst = paths.inst_file(db, spec.name)
        _need(inst)
        assert inst.stem == base.stem
        s = _sums(inst)
        assert set(s) == set(b)
        assert s[HARNESS_TABLE] == b[HARNESS_TABLE]
        for t in dim_tables(db):
            assert s[t] == b[t], (spec.name, t)
        if spec.kind == "shuffle":
            assert s == b
        elif spec.kind == "subsample":
            for t in fact_tables(db):
                assert 0 < s[t][0] < b[t][0], (spec.name, t)
            # A catalog-qualified read inside the instance returns the instance's own count.
            for t in fact_tables(db):
                with Sandbox(inst, Profile.SEALED) as sb:
                    res = sb.execute(f"SELECT count(*) FROM {db}.main.{t}")
                    assert res.ok and res.rows == [(s[t][0],)] and s[t][0] != b[t][0]
        else:
            sib = _sums(paths.sibling_file(db))
            for t in fact_tables(db):
                assert s[t] == sib[t] and s[t] != b[t], (spec.name, t)


def test_shuffle_changes_row_order():
    inst = paths.inst_file("tlc", "shuffle-0")
    _need(inst)
    q = "SELECT list(tpep_pickup_datetime ORDER BY rowid)[1:50] FROM trips"
    got = []
    for p in (paths.db_file("tlc"), inst):
        con = duckdb.connect(str(p), read_only=True, config=SEALED_CONFIG)
        got.append(con.execute(q).fetchone()[0])
        con.close()
    assert got[0] != got[1]


def test_committed_cards_match_cache():
    _need(CARDS_FILE)
    for db in DBS:
        _need(paths.db_file(db))
    committed = json.loads(CARDS_FILE.read_text())
    assert committed == json.loads(json.dumps(make_cards()))
    assert committed["test_database_fallback"]["taken"] is False
    assert all(not c["fallbacks"] for c in committed["databases"].values())
