"""Shared fixtures. The fixture database is built from a handful of hand-made FEC-shaped rows
(pipe-delimited, no header, no quoting, like the bulk files). It exists for unit tests only; no
reported number comes from it."""

from __future__ import annotations

import shutil
import zipfile
from contextlib import contextmanager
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

PAS2_ROWS = [
    "C90000004|N|Q1|P2024|202401010000000001|24K|CCM|FRIENDS OF ALPHA|RALEIGH|NC|27601|||01152024|2500|C90000001|H0NC00001|SB1|1001|||4000000000000000001",
    "C90000004|N|Q1|P2024|202401010000000002|24K|CCM|BETA FOR SENATE|DURHAM|NC|27701|||01162024|5000|C90000002|S0NC00002|SB2|1001|||4000000000000000002",
    "C90000003|A|Q1|P2024|202401010000000003|24K|CCM|BETA FOR SENATE|DURHAM|NC|27701|||02012024|-1000|C90000002|S0NC00002|SB3|1002|X|REFUND|4000000000000000003",
    "C90000003|N|YE|G2022|202401010000000004|24E|ORG|EPSILON MEDIA|FRESNO|CA|93650|||11012022|1234.50|C90000005|H0CA00005|SE4|-1003|||4000000000000000004",
    "C90000006|N|M3|P2024|202401010000000005|24K|PTY|FRIENDS OF ALPHA|RALEIGH|NC|27601|||03032024|300|C90000001|H0NC00001|SB5|1004|||4000000000000000005",
    "C90000006|T|M3|P2024|202401010000000006|24Z|PTY|BETA FOR SENATE|DURHAM|NC|27701|||03042024|0|C90000002|S0NC00002|SB6|1004|||4000000000000000006",
]


def write_fec_raw(raw: Path, cm=CM_ROWS, cn=CN_ROWS, ccl=CCL_ROWS, pas2=PAS2_ROWS, cycle: str = "24") -> Path:
    raw.mkdir(parents=True, exist_ok=True)
    for name, rows in (("cm", cm), ("cn", cn), ("ccl", ccl), ("pas2", pas2)):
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


@contextmanager
def f1_fixture_task(fixture_db: Path, cache: Path):
    """A generated F1 task (pas2 rows with amndt_ind 'N', gold 4) with its hidden plan, in a private cache."""
    from duckgym import paths
    from duckgym.data.instances import build_global, namespace_specs
    from duckgym.data.targeted import NAMESPACES, HiddenPlanner
    from duckgym.tasks.bindings import load_binding
    from duckgym.tasks.families import get_family
    from duckgym.tasks.generate import build_tasks
    from duckgym.tasks.report import set_current, taskset_dir
    from duckgym.tasks.spec import param_key, write_tasks

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("DUCKGYM_CACHE", str(cache))
        base = paths.db_file("fec")
        base.parent.mkdir(parents=True)
        shutil.copyfile(fixture_db, base)
        build_global("fec")
        b = load_binding("fec")
        fam = get_family("F1")
        params = {"table": "pas2", "filters": [["amndt_ind", "N"]]}
        names = {ns: [s.name for s in namespace_specs("fec", ns)] for ns in NAMESPACES}
        planner = HiddenPlanner("fec", base, b.fact_tables(), names)
        try:
            reason, plan = planner.plan(fam, b, params, param_key("fec", "F1", params))
        finally:
            planner.close()
        assert reason is None
        tasks = build_tasks(fam, b, params, plan)
        write_tasks(taskset_dir("fixture") / "tasks.jsonl", tasks)
        set_current("fixture")
        yield tasks[0]
