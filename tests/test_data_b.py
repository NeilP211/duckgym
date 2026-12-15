"""wdi and ghcn builders, S3-listing fetch and data cards, on small hand-made files (no network)."""

from __future__ import annotations

import json
import shutil
import tomllib
import zipfile
from pathlib import Path

import duckdb
import pytest

from duckgym import paths
from duckgym.cli import main
from duckgym.data import build_ghcn as ghcn_mod
from duckgym.data import build_wdi as wdi_mod
from duckgym.data.cards import MissingBuild, make_cards, write_cards
from duckgym.data.fetch import ChecksumMismatch, combined_sha256, dump_sources, fetch_db, load_sources
from duckgym.data.instances import build_global, global_specs
from duckgym.data.roles import DB_SPLIT, ROLES

from .conftest import write_fec_raw


def _open(p: Path) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(p), read_only=True)


# --- wdi -----------------------------------------------------------------------------------------

YEARS = list(range(1960, 2026))


def _csv_line(vals: list[str]) -> str:
    return ",".join(f'"{v}"' if v != "" else "" for v in vals)


def _write_wdi_zip(raw: Path, bad_value: bool = False, drop_year: int | None = None) -> None:
    """Five series in three topics. Coverage in 2000-2023 over 3 rows (2 countries, 1 aggregate):
    A1 72 cells (topic A), A2 70 (topic A), B1 49 (topic B), C1 25 (topic C), A3 only before 2000."""
    raw.mkdir(parents=True, exist_ok=True)
    years = [y for y in YEARS if y != drop_year]
    countries = [("Aland", "ALD"), ("Borduria", "BRD"), ("World", "WLD")]

    def row(cname, ccode, scode, filled):
        cells = []
        for y in years:
            if y in filled:
                v = "oops" if (bad_value and scode == "A1" and y == 2005) else f"{(y - 1999) * 1.25 + len(ccode)}"
                cells.append(v)
            else:
                cells.append("")
        return _csv_line([cname, ccode, f"Indicator {scode}", scode] + cells)

    full = set(range(2000, 2024))
    data = ["﻿" + _csv_line(["Country Name", "Country Code", "Indicator Name", "Indicator Code"]
                                 + [str(y) for y in years])]
    for cname, ccode in countries:
        data.append(row(cname, ccode, "A1", full))
        data.append(row(cname, ccode, "A2", full - ({2001, 2002} if ccode == "ALD" else set())))
        data.append(row(cname, ccode, "B1", full - (set(range(2000, 2011)) if ccode != "WLD" else {2023})))
        data.append(row(cname, ccode, "C1", {2010} | (set(range(2000, 2023)) if ccode == "BRD" else set())))
        data.append(row(cname, ccode, "A3", set(range(1960, 2000))))
    country = ["﻿" + _csv_line(["Country Code", "Short Name", "Table Name", "Long Name", "2-alpha code",
                                     "Currency Unit", "Special Notes", "Region", "Income Group",
                                     "Lending category"]),
               _csv_line(["ALD", "Aland", "Aland", "Republic of Aland", "AL", "Aland mark", "", "Europe",
                          "High income", ""]),
               _csv_line(["BRD", "Borduria", "Borduria", "Borduria", "BR", "Dinar", "note, with comma",
                          "Europe", "Low income", "IDA"]),
               _csv_line(["WLD", "World", "World", "World", "1W", "", "World aggregate", "", "", ""])]
    series = ["﻿" + _csv_line(["Series Code", "Topic", "Indicator Name", "Short definition",
                                    "Unit of measure", "Periodicity", "Aggregation method", "License Type"])]
    for code, topic in (("A1", "Topic A"), ("A2", "Topic A"), ("A3", "Topic A"), ("B1", "Topic B"),
                        ("C1", "Topic C")):
        series.append(_csv_line([code, topic, f"Indicator {code}", "", "", "Annual", "Weighted average",
                                 "CC BY-4.0"]))
    with zipfile.ZipFile(raw / wdi_mod.ZIP_NAME, "w") as z:
        z.writestr(wdi_mod.DATA_CSV, "\n".join(data) + "\n")
        z.writestr(wdi_mod.COUNTRY_CSV, "\n".join(country) + "\n")
        z.writestr(wdi_mod.SERIES_CSV, "\n".join(series) + "\n")
        z.writestr("WDIfootnote.csv", "unused\n")


def test_build_wdi_long_format_and_series_choice(tmp_path):
    raw = tmp_path / "raw"
    _write_wdi_zip(raw)
    out = tmp_path / "db" / "wdi.duckdb"
    counts = wdi_mod.build_wdi(raw, out, n_series=2)
    # Best of each topic: A1 (72), B1 (49), C1 (25); A2 loses to A1 in its topic; A3 has no 2000-2023 cell.
    assert counts == {"country": 3, "series": 2, "wdi_data": 72 + 49}
    assert not (raw / "x_wdi").exists()
    con = _open(out)
    try:
        assert [r[0] for r in con.execute("SELECT series_code FROM series ORDER BY 1").fetchall()] == ["A1", "B1"]
        assert con.execute("SELECT min(year), max(year), typeof(min(year)), typeof(min(value)) FROM wdi_data"
                           ).fetchone() == (2000, 2023, "INTEGER", "DOUBLE")
        # Empty cells give no row: B1 misses 2000-2010 for both countries and 2023 for the aggregate.
        assert con.execute("SELECT count(*) FROM wdi_data WHERE series_code = 'B1' AND country_code = 'ALD'"
                           ).fetchone() == (13,)
        assert con.execute("SELECT value FROM wdi_data WHERE country_code = 'BRD' AND series_code = 'A1' "
                           "AND year = 2004").fetchone() == (5 * 1.25 + 3,)
        assert con.execute("SELECT region, income_group FROM country WHERE country_code = 'WLD'").fetchone() == (
            None, None)
        assert con.execute("SELECT count(*) FROM country WHERE region IS NOT NULL").fetchone() == (2,)
        info = json.loads(out.with_suffix(".build.json").read_text())
        assert info["sampling"]["wdi_data"]["series"] == ["A1", "B1"]
    finally:
        con.close()
    all3 = wdi_mod.build_wdi(raw, tmp_path / "db3" / "wdi.duckdb", n_series=60)
    assert all3["series"] == 3 and all3["wdi_data"] == 72 + 49 + 25
    two_per_topic = wdi_mod.build_wdi(raw, tmp_path / "db4" / "wdi.duckdb", n_series=60, per_topic=2)
    assert two_per_topic["series"] == 4


def test_build_wdi_refuses_bad_values_and_header_drift(tmp_path):
    raw = tmp_path / "raw"
    _write_wdi_zip(raw, bad_value=True)
    with pytest.raises(duckdb.ConversionException):
        wdi_mod.build_wdi(raw, tmp_path / "db" / "wdi.duckdb")
    assert not (tmp_path / "db" / "wdi.duckdb").exists()
    raw2 = tmp_path / "raw2"
    _write_wdi_zip(raw2, drop_year=2010)
    with pytest.raises(wdi_mod.HeaderMismatch):
        wdi_mod.build_wdi(raw2, tmp_path / "db2" / "wdi.duckdb")


# --- ghcn ----------------------------------------------------------------------------------------

def _station_line(sid: str, lat: float, lon: float, elev: float, state: str, name: str, gsn: str = "",
                  hcn: str = "", wmo: str = "") -> str:
    return f"{sid:<11} {lat:8.4f} {lon:9.4f} {elev:6.1f} {state:<2} {name:<30} {gsn:<3} {hcn:<3} {wmo:<5}"


STATIONS = [_station_line(f"USC00{i:06d}", 35.0 + i / 100, -80.0, 100.0 + i, ("NC", "AZ", "TX")[i % 3],
                          f"TOWN {i}") for i in range(60)]
STATIONS += [_station_line("USW00099999", 44.5, -69.1, -999.9, "ME", "BANGOR INTL AP", "GSN", "HCN", "72608"),
             _station_line("CA001234567", 45.0, -70.0, 10.0, "", "OTTAWA"),
             _station_line("ASN00001234", -30.0, 150.0, 5.0, "", "SOMEWHERE")]


def _write_ghcn_raw(raw: Path, year: int, n_days: int = 10, extra_col: bool = False) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    (raw / ghcn_mod.STATIONS_FILE).write_text("\n".join(STATIONS) + "\n")
    ids = [s[:11] for s in STATIONS]
    con = duckdb.connect()
    for k, e in enumerate(ghcn_mod.ELEMENTS):
        d = raw / f"YEAR={year}" / f"ELEMENT={e}"
        d.mkdir(parents=True, exist_ok=True)
        extra = ", 1 AS EXTRA" if extra_col else ""
        for part in range(2):
            lo, hi = part * n_days // 2, (part + 1) * n_days // 2
            sel = (
                f"SELECT id AS ID, strftime(DATE '{year}-01-01' + INTERVAL (day) DAY, '%Y%m%d') AS DATE, "
                f"CAST(day * 10 + {k} - 40 AS BIGINT) AS DATA_VALUE, NULL::VARCHAR AS M_FLAG, "
                f"CASE WHEN day = 3 THEN 'I' END AS Q_FLAG, '7' AS S_FLAG, '0700' AS OBS_TIME{extra} "
                f"FROM unnest(?::VARCHAR[]) t(id), range({lo}, {hi}) r(day)"
            )
            con.execute(f"COPY ({sel}) TO '{d / f'part_{part}.parquet'}' (FORMAT parquet)", [ids])
    con.close()


def test_build_ghcn_stations_obs_and_cut(tmp_path):
    raw = tmp_path / "raw"
    _write_ghcn_raw(raw, 2023)
    _write_ghcn_raw(raw, 2022, n_days=6)
    out = tmp_path / "db" / "ghcn.duckdb"
    counts = ghcn_mod.build_ghcn(raw, out)
    # Stations: US ids in AZ, ME, NC, WA only (20 NC + 20 AZ + the ME one); TX and non-US are dropped.
    assert counts == {"stations": 41, "obs": 41 * 4 * 10}
    assert ghcn_mod.station_cut_of(out) == 100
    con = _open(out)
    try:
        assert con.execute("SELECT elevation, gsn_flag, hcn_crn_flag, wmo_id, name FROM stations "
                           "WHERE id = 'USW00099999'").fetchone() == (-999.9, "GSN", "HCN", "72608", "BANGOR INTL AP")
        assert con.execute("SELECT count(*) FROM stations WHERE gsn_flag IS NULL").fetchone() == (40,)
        assert con.execute("SELECT DISTINCT state FROM stations ORDER BY 1").fetchall() == [("AZ",), ("ME",), ("NC",)]
        assert con.execute("SELECT min(date), max(date), typeof(min(data_value)) FROM obs").fetchone() == (
            "20230101", "20230110", "BIGINT")
        assert con.execute("SELECT count(*) FROM obs WHERE q_flag = 'I'").fetchone() == (41 * 4,)
        assert con.execute("SELECT count(*) FROM obs ANTI JOIN stations USING (id)").fetchone() == (0,)
    finally:
        con.close()
    capped = tmp_path / "capped" / "ghcn.duckdb"
    counts = ghcn_mod.build_ghcn(raw, capped, max_rows=600)
    k = ghcn_mod.station_cut_of(capped)
    assert 0 < counts["obs"] <= 600 and k < 100 and counts["stations"] == 41
    con = _open(capped)
    try:
        assert con.execute(f"SELECT count(*) FROM obs WHERE hash(id) % 100 >= {k}").fetchone() == (0,)
        kept = {r[0] for r in con.execute("SELECT DISTINCT id FROM obs").fetchall()}
        want = {r[0] for r in con.execute(f"SELECT id FROM stations WHERE hash(id) % 100 < {k}").fetchall()}
        assert kept == want
    finally:
        con.close()
    sib = tmp_path / "sib" / "ghcn.duckdb"
    scounts = ghcn_mod.build_ghcn(raw, sib, year=2022, station_cut=k, max_rows=600)
    con = _open(sib)
    try:
        assert {r[0] for r in con.execute("SELECT DISTINCT id FROM obs").fetchall()} == kept
        assert scounts["obs"] == len(kept) * 4 * 6
    finally:
        con.close()


def test_build_ghcn_refuses_schema_drift_and_missing_year(tmp_path):
    raw = tmp_path / "raw"
    _write_ghcn_raw(raw, 2023, extra_col=True)
    with pytest.raises(ghcn_mod.SchemaMismatch):
        ghcn_mod.build_ghcn(raw, tmp_path / "db" / "ghcn.duckdb")
    with pytest.raises(FileNotFoundError):
        ghcn_mod.build_ghcn(raw, tmp_path / "db" / "ghcn.duckdb", year=2022)
    assert not ghcn_mod.year_present(raw, 2022)
    with pytest.raises(FileNotFoundError):
        ghcn_mod.station_cut_of(tmp_path / "db" / "ghcn.duckdb")


# --- S3 listing fetch ------------------------------------------------------------------------------

@pytest.fixture
def cache(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "cache"
    monkeypatch.setenv("DUCKGYM_CACHE", str(root))
    return root


def _bucket(tmp_path: Path, contents: dict[str, bytes]) -> Path:
    b = tmp_path / "bucket"
    if b.exists():
        shutil.rmtree(b)
    for key, data in contents.items():
        p = b / key
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return b


def _listing_sources(tmp_path: Path, bucket: Path, monkeypatch) -> Path:
    src = tmp_path / "sources.toml"
    src.write_text(dump_sources({"ghcn": {"license": "test", "files": [], "listings": [
        {"name": "obs_2023_TMAX", "url": bucket.as_uri() + "/", "prefix": "parquet/YEAR=2023/ELEMENT=TMAX/",
         "dir": "YEAR=2023/ELEMENT=TMAX", "objects": 0, "bytes": 0, "sha256": "", "retrieved": ""}]}}))
    monkeypatch.setenv("DUCKGYM_SOURCES", str(src))
    return src


def test_listing_fetch_pins_content_not_names(cache, tmp_path, monkeypatch):
    pre = "parquet/YEAR=2023/ELEMENT=TMAX/"
    bucket = _bucket(tmp_path, {pre + "job1_0.parquet": b"aaa", pre + "job1_1.parquet": b"bbbb",
                                "parquet/YEAR=2023/ELEMENT=TMIN/x.parquet": b"other"})
    src = _listing_sources(tmp_path, bucket, monkeypatch)
    (o,) = fetch_db("ghcn", today="2026-12-15")
    assert o.action == "recorded" and o.bytes == 7
    entry = load_sources(src)["ghcn"]["listings"][0]
    assert entry["objects"] == 2 and entry["bytes"] == 7 and entry["retrieved"] == "2026-12-15"
    import hashlib

    assert entry["sha256"] == combined_sha256([hashlib.sha256(b"aaa").hexdigest(),
                                               hashlib.sha256(b"bbbb").hexdigest()])
    d = paths.raw_dir("ghcn") / "YEAR=2023" / "ELEMENT=TMAX"
    assert sorted(p.name for p in d.iterdir()) == ["MANIFEST.json", "job1_0.parquet", "job1_1.parquet"]
    # A pinned, present listing is a no-op even when the bucket is gone.
    shutil.rmtree(bucket)
    (o,) = fetch_db("ghcn")
    assert o.action == "cached"
    # The publisher rewrites the same content under new names: same pin.
    shutil.rmtree(d)
    _bucket(tmp_path, {pre + "job2_0.parquet": b"bbbb", pre + "job2_1.parquet": b"aaa"})
    (o,) = fetch_db("ghcn")
    assert o.action == "downloaded" and o.sha256 == entry["sha256"]
    # New content: refused, kept aside, then accepted on request.
    shutil.rmtree(d)
    _bucket(tmp_path, {pre + "job3_0.parquet": b"aaa", pre + "job3_1.parquet": b"bbbc"})
    with pytest.raises(ChecksumMismatch):
        fetch_db("ghcn")
    assert not d.exists() and d.with_name(d.name + ".mismatch").is_dir()
    (o,) = fetch_db("ghcn", accept_new_version=True)
    assert o.action == "accepted-new-version"
    assert load_sources(src)["ghcn"]["listings"][0]["sha256"] == o.sha256 != entry["sha256"]
    assert tomllib.loads(dump_sources(load_sources(src))) == load_sources(src)


def test_listing_fetch_refuses_empty_prefix(cache, tmp_path, monkeypatch):
    bucket = _bucket(tmp_path, {"parquet/YEAR=2023/ELEMENT=TMIN/x.parquet": b"x"})
    (bucket / "parquet/YEAR=2023/ELEMENT=TMAX").mkdir(parents=True)
    _listing_sources(tmp_path, bucket, monkeypatch)
    with pytest.raises(RuntimeError):
        fetch_db("ghcn")


def test_repo_sources_cover_all_five_databases():
    data = load_sources()
    assert set(data) == set(DB_SPLIT) == set(ROLES)
    names = [li["name"] for li in data["ghcn"]["listings"]]
    assert names == [f"obs_{y}_{e}" for y in (2023, 2022) for e in ghcn_mod.ELEMENTS]
    for db, entry in data.items():
        assert entry["license"]
        for f in entry.get("files", []) + entry.get("listings", []):
            assert len(f["sha256"]) == 64 and f["bytes"] > 0, (db, f["name"])


# --- cards and CLI on a fixture cache --------------------------------------------------------------

@pytest.fixture
def built_cache(cache, tmp_path):
    """fec (no sibling), wdi and ghcn (with sibling) built into the temporary cache."""
    from duckgym.data.build_fec import build_fec

    build_fec(write_fec_raw(paths.raw_dir("fec")), paths.db_file("fec"))
    _write_wdi_zip(paths.raw_dir("wdi"))
    wdi_mod.build_wdi(paths.raw_dir("wdi"), paths.db_file("wdi"))
    _write_ghcn_raw(paths.raw_dir("ghcn"), 2023)
    _write_ghcn_raw(paths.raw_dir("ghcn"), 2022, n_days=6)
    assert main(["build", "ghcn"]) == 0
    return cache


def test_cli_builds_ghcn_sibling_and_all_instances(built_cache):
    assert paths.sibling_file("ghcn").exists()
    assert ghcn_mod.station_cut_of(paths.sibling_file("ghcn")) == ghcn_mod.station_cut_of(paths.db_file("ghcn"))
    assert [s.kind for s in global_specs("ghcn")] == ["shuffle", "subsample", "subsample", "sibling"]
    assert [s.kind for s in global_specs("wdi")] == ["shuffle", "subsample", "subsample"]
    for db in ("wdi", "ghcn"):
        for _spec, path, counts in build_global(db):
            assert path.exists() and set(counts) - {"_harness_task"} == set(ROLES[db])
    con = _open(paths.inst_file("ghcn", "sibling-0"))
    try:
        assert con.execute("SELECT min(date) FROM obs").fetchone() == ("20220101",)
        assert con.execute("SELECT count(*) FROM stations").fetchone() == (41,)
    finally:
        con.close()


def test_cards_record_sources_rows_roles_and_fallbacks(built_cache, tmp_path, monkeypatch):
    src = tmp_path / "sources.toml"
    src.write_text(dump_sources({
        "fec": {"license": "public domain", "publisher": "p", "files": [
            {"name": "cm24.zip", "url": "https://example.invalid/cm24.zip", "bytes": 10, "sha256": "a" * 64,
             "retrieved": "2026-12-15"}]},
        "wdi": {"license": "CC BY 4.0", "files": [
            {"name": "WDI_CSV.zip", "url": "https://example.invalid/w.zip", "bytes": 5, "sha256": "",
             "retrieved": ""}]},
        "ghcn": {"license": "US gov", "files": [], "listings": [
            {"name": "obs_2023_TMAX", "url": "https://example.invalid/", "prefix": "p/", "dir": "d", "objects": 2,
             "bytes": 7, "sha256": "b" * 64, "retrieved": "2026-12-15"}]}}))
    monkeypatch.setenv("DUCKGYM_SOURCES", str(src))
    for db in ("wdi", "ghcn"):
        build_global(db)
    out, cards = write_cards(tmp_path / "results" / "data_cards.json", dbs=["fec", "wdi", "ghcn"])
    text = out.read_text()
    assert json.loads(text) == cards
    assert str(built_cache) not in text and str(Path.home()) not in text
    c = cards["databases"]
    assert c["fec"]["split"] == "train" and c["wdi"]["split"] == "test"
    assert c["fec"]["sources"][0]["sha256"] == "a" * 64 and c["fec"]["source_bytes"] == 10
    assert c["ghcn"]["sources"][0]["objects"] == 2 and c["ghcn"]["sources"][0]["s3_prefix"] == "p/"
    assert c["ghcn"]["base"]["rows"] == {"stations": 41, "obs": 41 * 4 * 10}
    assert c["ghcn"]["roles"] == {"obs": "fact", "stations": "dim"}
    assert c["ghcn"]["sibling"]["rows"]["obs"] == 41 * 4 * 6 and c["ghcn"]["build"]["station_cut"] == 100
    assert "obs" in c["ghcn"]["sampling"] and "wdi_data" in c["wdi"]["sampling"]
    assert all(i["built"] for i in c["wdi"]["global_instances"])
    assert c["ghcn"]["fallbacks"] == []
    assert any("sibling period" in f for f in c["fec"]["fallbacks"])  # no fec sibling in this cache
    assert any("not pinned" in f for f in c["wdi"]["fallbacks"])
    assert cards["test_database_fallback"]["taken"] is False
    with pytest.raises(MissingBuild):
        make_cards(["tlc"])


def test_cli_instances_default_covers_every_built_database(built_cache, monkeypatch, capsys):
    from duckgym.data import instances as inst_mod

    seen = []
    monkeypatch.setattr(inst_mod, "build_global", lambda db: seen.append(db) or [])
    assert main(["instances", "--global"]) == 0
    assert sorted(seen) == sorted(DB_SPLIT)
