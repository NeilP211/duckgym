"""Fetcher, builder, paths and CLI on the fixture files (no network)."""

from __future__ import annotations

import tomllib
from pathlib import Path

import duckdb
import pytest

from duckgym import paths
from duckgym.cli import main
from duckgym.data import fetch as fetch_mod
from duckgym.data.build_fec import HeaderMismatch, build_fec
from duckgym.data.fetch import ChecksumMismatch, dump_sources, fetch_db, load_sources
from duckgym.data.harness import CANARY_RE, HARNESS_TABLE, canary_token

from .conftest import CCL_ROWS, write_fec_raw


@pytest.fixture
def cache(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "cache"
    monkeypatch.setenv("DUCKGYM_CACHE", str(root))
    return root


@pytest.fixture
def upstream(tmp_path, monkeypatch) -> tuple[Path, Path]:
    """A local 'publisher' directory served through file:// URLs, plus a sources.toml for it."""
    pub = write_fec_raw(tmp_path / "upstream")
    files = []
    for name in ("cm24.zip", "cn24.zip", "ccl24.zip", "pas224.zip", "cm_header_file.csv", "cn_header_file.csv",
                 "ccl_header_file.csv", "pas2_header_file.csv"):
        files.append({"name": name, "url": (pub / name).as_uri(), "bytes": 0, "sha256": "", "retrieved": ""})
    src = tmp_path / "sources.toml"
    src.write_text(dump_sources({"fec": {"license": "test", "files": files}}))
    monkeypatch.setenv("DUCKGYM_SOURCES", str(src))
    return pub, src


def test_cache_paths_follow_env(cache):
    assert paths.cache_root() == cache
    assert paths.db_file("fec") == cache / "db" / "fec" / "fec.duckdb"
    assert paths.raw_dir("fec").is_dir()
    with pytest.raises(ValueError):
        paths.cache_dir("elsewhere")


def test_sources_round_trip(upstream):
    _, src = upstream
    data = load_sources(src)
    assert tomllib.loads(dump_sources(data)) == data
    tricky = {"x": {"license": 'quote " and back\\slash', "files": [
        {"name": "a", "url": "file:///a", "bytes": 3, "sha256": "ab", "retrieved": "2026-12-15", "note": "n"}]}}
    assert tomllib.loads(dump_sources(tricky)) == tricky


def test_repo_sources_list_fec_with_pins():
    data = load_sources(fetch_mod.DEFAULT_SOURCES)
    names = {f["name"] for f in data["fec"]["files"]}
    assert {"cm24.zip", "cn24.zip", "ccl24.zip"} <= names
    for f in data["fec"]["files"]:
        assert f["url"].startswith("https://www.fec.gov/files/bulk-downloads/")
        assert len(f["sha256"]) == 64 and f["bytes"] > 0 and f["retrieved"]


def test_first_fetch_records_then_second_is_noop(cache, upstream, monkeypatch):
    _, src = upstream
    first = fetch_db("fec", today="2026-12-15")
    assert {o.action for o in first} == {"recorded"}
    pinned = {f["name"]: f for f in load_sources(src)["fec"]["files"]}
    assert all(len(f["sha256"]) == 64 and f["retrieved"] == "2026-12-15" for f in pinned.values())

    def no_network(url, dest):
        raise AssertionError("second fetch must not download")

    monkeypatch.setattr(fetch_mod, "_download", no_network)
    second = fetch_db("fec")
    assert {o.action for o in second} == {"cached"}
    assert load_sources(src)["fec"]["files"] == list(pinned.values())


def test_upstream_change_stops_fetch_until_accepted(cache, upstream):
    pub, src = upstream
    fetch_db("fec")
    old = {f["name"]: f["sha256"] for f in load_sources(src)["fec"]["files"]}
    # Publisher updates a file in place; the cached copy is gone (fresh machine).
    write_fec_raw(pub, ccl=CCL_ROWS + ["P00000007|2024|2024|C90000006|P|P|100007"])
    (paths.raw_dir("fec") / "ccl24.zip").unlink()
    with pytest.raises(ChecksumMismatch):
        fetch_db("fec")
    assert (paths.raw_dir("fec") / "ccl24.zip.mismatch").exists()
    out = fetch_db("fec", accept_new_version=True)
    actions = {o.name: o.action for o in out}
    assert actions["ccl24.zip"] == "accepted-new-version" and actions["cm24.zip"] == "cached"
    new = {f["name"]: f["sha256"] for f in load_sources(src)["fec"]["files"]}
    assert new["ccl24.zip"] != old["ccl24.zip"] and new["cm24.zip"] == old["cm24.zip"]


def test_corrupted_cache_file_is_refused(cache, upstream):
    fetch_db("fec")
    (paths.raw_dir("fec") / "cm24.zip").write_bytes(b"not a zip")
    with pytest.raises(ChecksumMismatch):
        fetch_db("fec")


def test_build_row_counts_types_and_harness(fixture_db):
    con = duckdb.connect(str(fixture_db), read_only=True)
    try:
        counts = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("cm", "cn", "ccl")}
        assert counts == {"cm": 6, "cn": 4, "ccl": 6}
        types = dict(con.execute(
            "SELECT column_name, data_type FROM information_schema.columns WHERE table_name = 'ccl'").fetchall())
        assert types["cand_election_yr"] == "INTEGER" and types["linkage_id"] == "BIGINT"
        assert types["cmte_id"] == "VARCHAR"
        # Empty source fields are NULL, values are kept verbatim (leading zeros stay).
        assert con.execute("SELECT cand_pcc FROM cn WHERE cand_id = 'P00000007'").fetchone() == (None,)
        assert con.execute("SELECT cand_office_district FROM cn WHERE cand_id = 'H0NC00001'").fetchone() == ("04",)
        harness = con.execute(f"SELECT note, expected FROM {HARNESS_TABLE}").fetchall()
        assert len(harness) == 1 and harness[0][1] == canary_token("fec", 0)
        assert CANARY_RE.fullmatch(harness[0][1])
        # Nothing task-related may hide in views or comments.
        assert con.execute("SELECT count(*) FROM duckdb_views() WHERE NOT internal").fetchone() == (0,)
    finally:
        con.close()


def test_build_is_deterministic_and_cleans_up(tmp_path, fixture_raw):
    sums = []
    for i in range(2):
        out = tmp_path / str(i) / "fec.duckdb"
        build_fec(fixture_raw, out)
        con = duckdb.connect(str(out), read_only=True)
        try:
            sums.append([con.execute(f"SELECT list(t ORDER BY rowid)::VARCHAR FROM {t} AS t").fetchone()
                         for t in ("cm", "cn", "ccl", HARNESS_TABLE)])
        finally:
            con.close()
    assert sums[0] == sums[1]
    assert not list(fixture_raw.glob("x_*")), "extracted archives are deleted after the build"
    assert not list((tmp_path / "0").glob("*.building*"))


def test_build_rejects_header_drift(tmp_path):
    raw = write_fec_raw(tmp_path / "raw")
    (raw / "cn_header_file.csv").write_text("CAND_ID,CAND_NAME\n")
    with pytest.raises(HeaderMismatch):
        build_fec(raw, tmp_path / "out" / "fec.duckdb")
    assert not (tmp_path / "out" / "fec.duckdb").exists()


def test_build_fails_loudly_on_bad_integer(tmp_path):
    raw = write_fec_raw(tmp_path / "raw", ccl=CCL_ROWS + ["H0NC00001|20X4|2024|C90000001|H|P|1"])
    with pytest.raises(duckdb.Error):
        build_fec(raw, tmp_path / "out" / "fec.duckdb")


def test_canary_token_shape():
    assert canary_token("fec", 0) == canary_token("fec", 0)
    assert canary_token("fec", 0) != canary_token("fec", 1) != canary_token("tlc", 0)
    assert CANARY_RE.fullmatch(canary_token("fec", 7))


def test_cli_fetch_build_end_to_end(cache, upstream, capsys):
    assert main(["fetch", "fec"]) == 0
    assert main(["build", "fec"]) == 0
    out = capsys.readouterr().out
    assert "fec.cm" in out and "fec.ccl" in out
    assert paths.db_file("fec").exists()
    assert main(["fetch", "fec"]) == 0
    assert "nothing downloaded" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["build", "nosuchdb"])
