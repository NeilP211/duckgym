"""Build the FEC base database from the bulk-download zips.

Tables (one election cycle): ``cm`` committee master, ``cn`` candidate master, ``ccl`` candidate to
committee linkage, plus the harness table. Source files are pipe-delimited without a header row and
without quoting. Column names follow the FEC header files (lowercased). Year and linkage-id columns
are typed as integers; every other column stays VARCHAR exactly as published, empty fields as NULL.
Source quirks are kept. Rows keep the publisher's file order.
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import duckdb

from duckgym.data.harness import canary_token, create_harness_table

# Column lists as published in the FEC header files (data_dictionaries/<table>_header_file.csv).
COLUMNS: dict[str, list[str]] = {
    "cm": ["CMTE_ID", "CMTE_NM", "TRES_NM", "CMTE_ST1", "CMTE_ST2", "CMTE_CITY", "CMTE_ST", "CMTE_ZIP",
           "CMTE_DSGN", "CMTE_TP", "CMTE_PTY_AFFILIATION", "CMTE_FILING_FREQ", "ORG_TP",
           "CONNECTED_ORG_NM", "CAND_ID"],
    "cn": ["CAND_ID", "CAND_NAME", "CAND_PTY_AFFILIATION", "CAND_ELECTION_YR", "CAND_OFFICE_ST",
           "CAND_OFFICE", "CAND_OFFICE_DISTRICT", "CAND_ICI", "CAND_STATUS", "CAND_PCC", "CAND_ST1",
           "CAND_ST2", "CAND_CITY", "CAND_ST", "CAND_ZIP"],
    "ccl": ["CAND_ID", "CAND_ELECTION_YR", "FEC_ELECTION_YR", "CMTE_ID", "CMTE_TP", "CMTE_DSGN",
            "LINKAGE_ID"],
}

# Non-VARCHAR column types. A value that does not cast fails the build (no silent TRY_CAST).
TYPES: dict[str, dict[str, str]] = {
    "cm": {},
    "cn": {"CAND_ELECTION_YR": "INTEGER"},
    "ccl": {"CAND_ELECTION_YR": "INTEGER", "FEC_ELECTION_YR": "INTEGER", "LINKAGE_ID": "BIGINT"},
}

TABLES = ("cm", "cn", "ccl")


class HeaderMismatch(RuntimeError):
    pass


def check_header(raw: Path, table: str) -> None:
    """Compare the downloaded header file (if present) with the hard-coded column list."""
    p = raw / f"{table}_header_file.csv"
    if not p.exists():
        return
    got = [c.strip().upper() for c in p.read_text().strip().split(",")]
    if got != COLUMNS[table]:
        raise HeaderMismatch(f"{p} lists {got}, builder expects {COLUMNS[table]}")


def _extract(zpath: Path, dest: Path) -> Path:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with zipfile.ZipFile(zpath) as z:
        members = [m for m in z.namelist() if m.lower().endswith(".txt")]
        if len(members) != 1:
            raise RuntimeError(f"{zpath} should hold one .txt member, found {members}")
        z.extract(members[0], dest)
        return dest / members[0]


def build_fec(raw: Path, out: Path, cycle: str = "24", build_seed: int = 0) -> dict[str, int]:
    """Build ``out`` from ``raw/{cm,cn,ccl}<cycle>.zip``. Returns row counts per table."""
    raw, out = Path(raw), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    building = out.with_name(out.stem + ".building" + out.suffix)
    for p in (building, building.with_name(building.name + ".wal")):
        p.unlink(missing_ok=True)
    extracted: list[Path] = []
    counts: dict[str, int] = {}
    try:
        with duckdb.connect(str(building), config={"threads": 1}) as con:
            for t in TABLES:
                check_header(raw, t)
                xdir = raw / f"x_{t}{cycle}"
                extracted.append(xdir)
                txt = _extract(raw / f"{t}{cycle}.zip", xdir)
                cols = COLUMNS[t]
                names = [c.lower() for c in cols]
                ddl = ", ".join(f"{n} {TYPES[t].get(c, 'VARCHAR')}" for c, n in zip(cols, names, strict=True))
                con.execute(f"CREATE TABLE {t} ({ddl})")
                sel = ", ".join(
                    f"CAST({n} AS {TYPES[t][c]})" if c in TYPES[t] else n
                    for c, n in zip(cols, names, strict=True))
                con.execute(
                    f"INSERT INTO {t} SELECT {sel} FROM read_csv(?, delim='|', header=false, names=?, "
                    "all_varchar=true, quote='', escape='', strict_mode=true)",
                    [str(txt), names])
                counts[t] = con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
            create_harness_table(con, canary_token("fec", build_seed))
            con.execute("CHECKPOINT")
        building.replace(out)
    finally:
        for x in extracted:
            shutil.rmtree(x, ignore_errors=True)
        building.unlink(missing_ok=True)
    return counts
