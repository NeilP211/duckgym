"""Builders for tlc and fdc, table roles and global instances, on small hand-made files (no network)."""

from __future__ import annotations

import csv
import zipfile
from pathlib import Path

import duckdb
import pytest

from duckgym import paths
from duckgym.data import build_fdc as fdc_mod
from duckgym.data.build_fec import TABLES as FEC_TABLES
from duckgym.data.build_fec import build_fec
from duckgym.data.build_tlc import TRIP_COLUMNS, SchemaMismatch, build_tlc, trips_file
from duckgym.data.common import check_decimal_scale, choose_bucket_cut
from duckgym.data.harness import HARNESS_TABLE
from duckgym.data.instances import InstanceSpec, build_instance, global_specs, table_checksum
from duckgym.data.roles import ROLES, role
from duckgym.sandbox import Profile, Sandbox

from .conftest import CCL_ROWS, PAS2_ROWS, write_fec_raw


def _open(p: Path) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(p), read_only=True)


def _sums(p: Path) -> dict[str, tuple[int, int]]:
    con = _open(p)
    try:
        names = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
        return {t: table_checksum(con, f'"{t}"') for t in names}
    finally:
        con.close()


@pytest.fixture(scope="module")
def fec_pair(tmp_path_factory) -> tuple[Path, Path]:
    """Fixture FEC base (cycle 24) plus a sibling built from other rows (cycle 22)."""
    root = tmp_path_factory.mktemp("fecpair")
    many_pas2 = PAS2_ROWS + [r.replace("|SB1|", f"|SB{i}|").replace("4000000000000000001", f"41{i:017d}")
                             for i, r in enumerate([PAS2_ROWS[0]] * 60)]
    raw = write_fec_raw(root / "raw", pas2=many_pas2)
    write_fec_raw(raw, ccl=CCL_ROWS[:3], pas2=PAS2_ROWS[:2], cycle="22")
    base, sib = root / "db" / "fec.duckdb", root / "sib" / "fec.duckdb"
    build_fec(raw, base)
    build_fec(raw, sib, cycle="22")
    return base, sib


# --- helpers -----------------------------------------------------------------------------------

def test_choose_bucket_cut():
    counts = {k: 10 for k in range(100)}
    assert choose_bucket_cut(counts, 1000) == 100
    assert choose_bucket_cut(counts, 999) == 99
    assert choose_bucket_cut(counts, 55) == 5
    assert choose_bucket_cut({}, 0) == 100
    assert choose_bucket_cut({0: 5, 3: 1}, 4) == 0


def test_decimal_scale_check():
    con = duckdb.connect()
    con.execute("CREATE TABLE s AS SELECT * FROM (VALUES ('1.25'), ('3'), (NULL)) t(a)")
    check_decimal_scale(con, "s", ["a"], 2)
    with pytest.raises(ValueError):
        check_decimal_scale(con, "s", ["a"], 1)


def test_roles_cover_every_built_table(fixture_db):
    con = _open(fixture_db)
    try:
        names = {r[0] for r in con.execute("SHOW TABLES").fetchall()} - {HARNESS_TABLE}
    finally:
        con.close()
    assert names == set(ROLES["fec"]) == set(FEC_TABLES)
    assert set(ROLES["tlc"]) == {"trips", "zones"} and set(ROLES["fdc"]) == set(fdc_mod.ORDER)
    assert all({"dim", "fact"} >= set(r.values()) and "fact" in r.values() and "dim" in r.values()
               for r in ROLES.values())
    assert role("fec", HARNESS_TABLE) == "harness"
    with pytest.raises(KeyError):
        role("fec", "nosuchtable")


def test_pas2_types_and_cap(tmp_path, fixture_db, fixture_raw):
    con = _open(fixture_db)
    try:
        types = dict(con.execute("SELECT column_name, data_type FROM information_schema.columns "
                                 "WHERE table_name = 'pas2'").fetchall())
        assert types["transaction_amt"] == "DECIMAL(14,2)" and types["sub_id"] == "BIGINT"
        assert types["transaction_dt"] == "VARCHAR"  # MMDDYYYY text kept as published
        amts = sorted(float(r[0]) for r in con.execute("SELECT transaction_amt FROM pas2").fetchall())
        assert amts == [-1000.0, 0.0, 300.0, 1234.5, 2500.0, 5000.0]
    finally:
        con.close()
    capped = tmp_path / "c" / "fec.duckdb"
    counts = build_fec(fixture_raw, capped, max_rows=3)
    assert counts["pas2"] <= 3
    info = capped.with_suffix(".build.json").read_text()
    assert "hash(sub_id) % 100 <" in info
    # The kept rows are exactly the hash rule applied to the source ids.
    con = _open(capped)
    try:
        cut = int(info.split("hash(sub_id) % 100 < ")[1].split('"')[0])
        want = con.execute("SELECT count(*) FROM (SELECT unnest(?) AS s) WHERE hash(s) % 100 < ?",
                           [[r.split("|")[-1] for r in PAS2_ROWS], cut]).fetchone()[0]
        assert counts["pas2"] == want
    finally:
        con.close()


# --- tlc -----------------------------------------------------------------------------------------

def _write_tlc_raw(raw: Path, month: str, n: int, extra_col: bool = False) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    cols = []
    for c, t in TRIP_COLUMNS:
        if t == "TIMESTAMP":
            expr = "TIMESTAMP '2024-01-01' + INTERVAL (i) MINUTE"
        elif t == "VARCHAR":
            expr = "CASE WHEN i % 7 = 0 THEN 'Y' ELSE 'N' END"
        elif c == "passenger_count":
            expr = "CASE WHEN i % 5 = 0 THEN NULL ELSE i % 4 END::BIGINT"
        else:
            expr = f"(i % 263 + 1)::{t}"
        cols.append(f'{expr} AS "{c}"')
    if extra_col:
        cols.append("1 AS extra_thing")
    con.execute(f"COPY (SELECT {', '.join(cols)} FROM range({n}) r(i)) TO '{raw / trips_file(month)}' "
                "(FORMAT parquet)")
    with open(raw / "taxi_zone_lookup.csv", "w", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_NONNUMERIC)
        w.writerow(["LocationID", "Borough", "Zone", "service_zone"])
        for i in range(1, 266):
            w.writerow([i, "Manhattan" if i % 2 else "Queens", f"Zone {i}", "Yellow Zone"])


def test_build_tlc_sample_rule_and_schema(tmp_path):
    raw = tmp_path / "raw"
    _write_tlc_raw(raw, "2024-01", 3000)
    out = tmp_path / "db" / "tlc.duckdb"
    counts = build_tlc(raw, out)
    con = duckdb.connect()
    want = con.execute(f"SELECT count(*) FROM read_parquet('{raw / trips_file('2024-01')}', file_row_number=true) "
                       "WHERE hash(file_row_number) % 100 < 10").fetchone()[0]
    assert counts == {"trips": want, "zones": 265} and 200 < want < 400
    db = _open(out)
    try:
        cols = [r[0] for r in db.execute("DESCRIBE trips").fetchall()]
        assert cols == [c.lower() for c, _ in TRIP_COLUMNS]
        assert db.execute("SELECT count(*) FROM trips WHERE passenger_count IS NULL").fetchone()[0] > 0
        assert db.execute("SELECT data_type FROM information_schema.columns WHERE table_name = 'zones' "
                          "AND column_name = 'locationid'").fetchone() == ("INTEGER",)
    finally:
        db.close()
    _write_tlc_raw(raw, "2024-02", 50, extra_col=True)
    with pytest.raises(SchemaMismatch):
        build_tlc(raw, tmp_path / "db2" / "tlc.duckdb", month="2024-02")


# --- fdc -----------------------------------------------------------------------------------------

def _write_fdc_zip(raw: Path, amount: str = "1.5") -> None:
    raw.mkdir(parents=True, exist_ok=True)
    rows: dict[str, list[list[str]]] = {
        "food": [["fdc_id", "data_type", "description", "food_category_id", "publication_date"]]
        + [[str(100 + i), "sr_legacy_food" if i % 3 else "foundation_food", f"Food {i}", str(i % 4 + 1),
            "2019-04-01"] for i in range(40)]
        + [["900", "branded_food", "Brand X", "Snacks", "2020-11-13"]],
        "food_category": [["id", "code", "description"]] + [[str(i), f"0{i}00", f"Cat {i}"] for i in range(1, 5)],
        "nutrient": [["id", "name", "unit_name", "nutrient_nbr", "rank"], ["1003", "Protein", "G", "203", "600.0"],
                     ["1008", "Energy", "KCAL", "208", "300.0"]],
        "measure_unit": [["id", "name"], ["1000", "cup"], ["9999", "undetermined"]],
        "food_nutrient": [["id", "fdc_id", "nutrient_id", "amount", "data_points", "derivation_id", "min", "max",
                           "median", "loq", "footnote", "min_year_acquired", "percent_daily_value"]]
        + [[str(5000 + 2 * i + k), str(100 + i), nid, amount, "1", "", "", "", "", "", "", "", ""]
           for i in range(40) for k, nid in enumerate(("1003", "1008"))]
        + [["9000", "900", "1003", "2.0", "", "", "", "", "", "", "", "", ""]],
        "food_portion": [["id", "fdc_id", "seq_num", "amount", "measure_unit_id", "portion_description", "modifier",
                          "gram_weight", "data_points", "footnote", "min_year_acquired"]]
        + [[str(70 + i), str(100 + i), "1", "1.0", "1000", "", "cup, chopped", "128.0", "", "", ""]
           for i in range(0, 40, 2)],
    }
    with zipfile.ZipFile(raw / f"{fdc_mod.RELEASE}.zip", "w") as z:
        for name, data in rows.items():
            lines = "\n".join(",".join(f'"{v}"' for v in r) for r in data) + "\n"
            z.writestr(f"{fdc_mod.RELEASE}/{name}.csv", lines)


def test_build_fdc_types_filter_and_cap(tmp_path):
    raw = tmp_path / "raw"
    _write_fdc_zip(raw)
    out = tmp_path / "db" / "fdc.duckdb"
    counts = fdc_mod.build_fdc(raw, out)
    assert counts["food"] == 40 and counts["food_nutrient"] == 80 and counts["food_portion"] == 20
    assert not (raw / "x_fdc").exists()
    con = _open(out)
    try:
        assert con.execute("SELECT count(*) FROM food WHERE data_type = 'branded_food'").fetchone() == (0,)
        assert con.execute("SELECT typeof(amount), typeof(publication_date) FROM food_nutrient, food "
                           "LIMIT 1").fetchone() == ("DECIMAL(18,8)", "DATE")
    finally:
        con.close()
    capped = tmp_path / "db2" / "fdc.duckdb"
    counts = fdc_mod.build_fdc(raw, capped, max_rows=40)
    assert 0 < counts["food_nutrient"] <= 40 and counts["food"] < 40
    con = _open(capped)
    try:
        for t in ("food_nutrient", "food_portion"):
            orphans = con.execute(f"SELECT count(*) FROM {t} ANTI JOIN food USING (fdc_id)").fetchone()[0]
            assert orphans == 0
    finally:
        con.close()


def test_build_fdc_refuses_inexact_decimal(tmp_path):
    raw = tmp_path / "raw"
    _write_fdc_zip(raw, amount="1.123456789")
    with pytest.raises(ValueError):
        fdc_mod.build_fdc(raw, tmp_path / "db" / "fdc.duckdb")
    assert not (tmp_path / "db" / "fdc.duckdb").exists()


# --- instances -----------------------------------------------------------------------------------

def test_instance_spec_names_and_validation():
    assert InstanceSpec("shuffle").name == "shuffle-0"
    assert InstanceSpec("subsample", seed=3, frac=0.6).name == "subsample60-3"
    assert InstanceSpec("sibling").name == "sibling-0"
    for bad in (dict(kind="subsample"), dict(kind="shuffle", frac=0.5), dict(kind="x"),
                dict(kind="subsample", frac=1.0)):
        with pytest.raises(ValueError):
            InstanceSpec(**bad)


def test_shuffle_keeps_every_table_as_a_multiset(tmp_path, fec_pair):
    base, _ = fec_pair
    out = tmp_path / "shuffle-0" / "fec.duckdb"
    build_instance("fec", InstanceSpec("shuffle"), base=base, out=out)
    assert _sums(out) == _sums(base)
    con = _open(out)
    order = con.execute("SELECT list(sub_id ORDER BY rowid) FROM pas2").fetchone()[0]
    con.close()
    con = _open(base)
    base_order = con.execute("SELECT list(sub_id ORDER BY rowid) FROM pas2").fetchone()[0]
    con.close()
    assert order != base_order and sorted(order) == sorted(base_order)


def test_subsample_copies_dims_and_thins_facts(tmp_path, fec_pair):
    base, _ = fec_pair
    out = tmp_path / "subsample60-0" / "fec.duckdb"
    counts = build_instance("fec", InstanceSpec("subsample", frac=0.6), base=base, out=out)
    b, s = _sums(base), _sums(out)
    for t in ("cm", "cn", HARNESS_TABLE):
        assert s[t] == b[t]
    assert s["pas2"][0] < b["pas2"][0]
    con = _open(out)
    try:
        con.execute(f"ATTACH '{base}' AS b (READ_ONLY)")
        for t in ("ccl", "pas2"):  # facts are a sub-multiset of the base rows
            assert con.execute(f"SELECT count(*) FROM (FROM {t} EXCEPT ALL FROM b.main.{t})").fetchone() == (0,)
    finally:
        con.close()
    # Same spec twice gives the same file content; another seed gives another sample.
    again = tmp_path / "again" / "fec.duckdb"
    build_instance("fec", InstanceSpec("subsample", frac=0.6), base=base, out=again)
    assert _sums(again) == s
    other = tmp_path / "other" / "fec.duckdb"
    build_instance("fec", InstanceSpec("subsample", seed=5, frac=0.6), base=base, out=other)
    assert _sums(other)["pas2"] != s["pas2"]
    # A catalog-qualified name inside the instance resolves to the instance's own rows.
    with Sandbox(out, Profile.SEALED) as sb:
        res = sb.execute("SELECT count(*) FROM fec.main.pas2")
        assert res.ok and res.rows == [(counts["pas2"],)]


def test_sibling_takes_facts_from_sibling_and_dims_from_base(tmp_path, fec_pair):
    base, sib = fec_pair
    out = tmp_path / "sibling-0" / "fec.duckdb"
    build_instance("fec", InstanceSpec("sibling"), base=base, sibling=sib, out=out)
    b, s, o = _sums(base), _sums(sib), _sums(out)
    for t in ("cm", "cn", HARNESS_TABLE):
        assert o[t] == b[t]
    for t in ("ccl", "pas2"):
        assert o[t] == s[t] != b[t]


def test_instance_stem_must_match(tmp_path, fec_pair):
    base, _ = fec_pair
    with pytest.raises(ValueError):
        build_instance("fec", InstanceSpec("shuffle"), base=base, out=tmp_path / "x" / "other.duckdb")


def test_global_specs_fall_back_to_a_third_subsample(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKGYM_CACHE", str(tmp_path / "cache"))
    names = [s.name for s in global_specs("fec")]
    assert names == ["shuffle-0", "subsample60-0", "subsample80-0", "subsample70-1"]
    paths.sibling_file("fec").parent.mkdir(parents=True)
    paths.sibling_file("fec").write_bytes(b"")
    assert [s.name for s in global_specs("fec")][-1] == "sibling-0"
    assert [s.name for s in global_specs("fdc")] == ["shuffle-0", "subsample60-0", "subsample80-0"]
