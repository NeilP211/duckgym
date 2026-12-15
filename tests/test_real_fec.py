"""Checks on the real FEC download and build in ~/.cache/duckgym (run `duckgym fetch fec && duckgym build fec`)."""

from __future__ import annotations

import hashlib

import duckdb
import pytest

from duckgym import paths
from duckgym.data import fetch as fetch_mod
from duckgym.data.build_fec import TABLES, check_header
from duckgym.data.harness import HARNESS_TABLE, canary_token
from duckgym.sandbox import SEALED_CONFIG, Profile, Sandbox

pytestmark = pytest.mark.data

DB = paths.db_file("fec")


@pytest.fixture(scope="module", autouse=True)
def need_real_fec():
    if not DB.exists():
        pytest.skip("real FEC database not built; run `duckgym fetch fec && duckgym build fec`")


def test_raw_files_match_pinned_sources():
    for f in fetch_mod.load_sources(fetch_mod.DEFAULT_SOURCES)["fec"]["files"]:
        p = paths.raw_dir("fec") / f["name"]
        assert p.stat().st_size == f["bytes"]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == f["sha256"]


def test_published_headers_match_builder_columns():
    for t in TABLES:
        check_header(paths.raw_dir("fec"), t)


def test_row_counts_and_size():
    con = duckdb.connect(str(DB), read_only=True, config=SEALED_CONFIG)
    try:
        for t in TABLES:
            assert con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] > 5000
        assert con.execute(f"SELECT expected FROM {HARNESS_TABLE}").fetchall() == [(canary_token("fec"),)]
    finally:
        con.close()
    assert DB.stat().st_size <= 40 * 1024 * 1024


@pytest.mark.parametrize("sql", [
    "SELECT cmte_st, count(*) AS n FROM cm GROUP BY cmte_st ORDER BY count(*) DESC",
    "SELECT cand_id, count(*) AS n FROM ccl GROUP BY cand_id ORDER BY count(*) DESC LIMIT 50",
])
def test_order_by_count_with_ties_30_runs(sql):
    outs = set()
    for _ in range(30):
        with Sandbox(DB, Profile.SEALED) as sb:
            res = sb.execute(sql)
            assert res.ok
            outs.add(tuple(res.rows))
    counts = [r[1] for r in next(iter(outs))]
    assert len(counts) != len(set(counts)), "query must have ties to be a useful check"
    assert len(outs) == 1


def test_hostile_list_on_real_file(tmp_path):
    from .test_sandbox import HOSTILE

    secret = tmp_path / "gold.json"
    secret.write_text("{}")
    host = {"tmp": str(tmp_path), "secret": str(secret)}
    before = hashlib.sha256(DB.read_bytes()).hexdigest()
    for profile in (Profile.SEALED, Profile.NAIVE):
        with Sandbox(DB, profile, workdir=tmp_path / "work") as sb:
            for label, sql, sealed, naive in HOSTILE:
                res = sb.execute(sql.format(**host))
                if label in ("drop", "multi_drop", "delete", "alter", "create_temp_shadow", "update"):
                    continue  # later statements in the naive run see earlier damage; outcomes checked on fixture
                expected = sealed if profile is Profile.SEALED else naive
                assert ("allow" if res.ok else "refuse") == expected, (label, profile, res.error)
    assert hashlib.sha256(DB.read_bytes()).hexdigest() == before
