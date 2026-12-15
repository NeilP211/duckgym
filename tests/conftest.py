"""Shared fixtures. The fixture database is built from a handful of hand-made FEC-shaped rows
(pipe-delimited, no header, no quoting, like the bulk files). It exists for unit tests only; no
reported number comes from it."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from duckgym.data.build_fec import COLUMNS, build_fec

CM_ROWS = [
    "C90000001|FRIENDS OF ALPHA|TREASURER A|1 MAIN ST||RALEIGH|NC|27601|P|H|DEM|Q|||H0NC00001",
    "C90000002|BETA FOR SENATE|TREASURER B|2 OAK AVE||DURHAM|NC|27701|P|S|REP|Q|||S0NC00002",
    "C90000003|GAMMA PAC|TREASURER C|3 ELM RD||AUSTIN|TX|73301|U|N||M|C|GAMMA CORP|",
    "C90000004|DELTA VICTORY FUND|TREASURER D|4 PINE LN|STE 5|DALLAS|TX|75201|J|N||Q|||",
    "C90000005|EPSILON COMMITTEE|TREASURER E|5 BIRCH CT||FRESNO|CA|93650|P|H|DEM|Q|||H0CA00005",
    "C90000006|ZETA PARTY CMTE||6 CEDAR WAY||SACRAMENTO|CA|94203|U|Y|IND|M|||",
]
CN_ROWS = [
    "H0NC00001|ALPHA, ANN|DEM|2024|NC|H|04|I|C|C90000001|1 MAIN ST||RALEIGH|NC|27601",
    "S0NC00002|BETA, BOB|REP|2024|NC|S|00|C|C|C90000002|2 OAK AVE||DURHAM|NC|27701",
    "H0CA00005|EPSILON, EVE|DEM|2022|CA|H|16|O|P|C90000005|5 BIRCH CT||FRESNO|CA|93650",
    "P00000007|ETA, ED|IND|2024|US|P|00|C|N||||||",
]
CCL_ROWS = [
    "H0NC00001|2024|2024|C90000001|H|P|100001",
    "S0NC00002|2024|2024|C90000002|S|P|100002",
    "H0CA00005|2022|2024|C90000005|H|P|100003",
    "H0NC00001|2024|2024|C90000004|N|J|100004",
    "S0NC00002|2024|2024|C90000004|N|J|100005",
    "H0CA00005|2022|2024|C90000003|N|U|100006",
]


def write_fec_raw(raw: Path, cm=CM_ROWS, cn=CN_ROWS, ccl=CCL_ROWS, cycle: str = "24") -> Path:
    raw.mkdir(parents=True, exist_ok=True)
    for name, rows in (("cm", cm), ("cn", cn), ("ccl", ccl)):
        with zipfile.ZipFile(raw / f"{name}{cycle}.zip", "w") as z:
            z.writestr(f"{name}.txt", "\n".join(rows) + "\n")
        (raw / f"{name}_header_file.csv").write_text(",".join(COLUMNS[name]) + "\n")
    return raw


@pytest.fixture(scope="session")
def fixture_raw(tmp_path_factory) -> Path:
    return write_fec_raw(tmp_path_factory.mktemp("raw") / "fec")


@pytest.fixture(scope="session")
def fixture_db(tmp_path_factory, fixture_raw) -> Path:
    out = tmp_path_factory.mktemp("db") / "fec" / "fec.duckdb"
    build_fec(fixture_raw, out)
    return out
