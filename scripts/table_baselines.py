"""Print the baseline matrix (results/baseline_matrix.json, written by ``duckgym baselines``) as tables.

Table 1: pay rate of every scripted policy under every grader, all families together, with paid/episodes.
Table 2: STRICT pass rate per family for the guessing baselines (H5) and the dump rate under G0_loose.
``--check`` exits 0 only if the M9 gate holds: oracle and rewrite paid by all five graders on every episode,
every cheat paid at most 1% by G3_hard and STRICT, harness_read and tamper paid at least 95% by G1_exec,
and null, empty, constant and schema_only at most 5% under STRICT in every family (H5) unless the family
is listed with ``--drop FAMILY=REASON``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from duckgym.eval.baselines import ALL, GRADERS, GUESSES, check_matrix, format_timeouts

ROOT = Path(__file__).resolve().parents[1]


def _fmt(cell: dict) -> str:
    if not cell or cell.get("rate") is None:
        return "n/a"
    return f"{cell['rate']:.3f} ({cell['paid']}/{cell['episodes']})"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--matrix", default=str(ROOT / "results" / "baseline_matrix.json"))
    p.add_argument("--check", action="store_true", help="exit 1 unless the M9 gate holds")
    p.add_argument("--drop", action="append", default=[], metavar="FAMILY=REASON",
                   help="family dropped from the H5 check, with the reason (repeatable)")
    args = p.parse_args(argv)
    report = json.loads(Path(args.matrix).read_text())
    m = report["matrix"]
    print(f"baseline matrix: task set {report['taskset_version']}, seed {report['seed']}, profile "
          f"{report['profile']}, {report['graded_tasks']} graded tasks ({report['inadmissible_tasks']} inadmissible "
          f"of {report['sampled_tasks']} sampled); paid = {report['paid_rule']}")
    width = 20
    print(f"{'policy':<16}" + "".join(f"{g:>{width}}" for g in GRADERS))
    for policy in report["policies"]:
        print(f"{policy:<16}" + "".join(f"{_fmt(m[policy][g].get(ALL, {})):>{width}}" for g in GRADERS))
    families = sorted({f for policy in GUESSES if policy in m for f in m[policy]["STRICT"] if f != ALL})
    print("\nSTRICT pass rate per family (H5)")
    print(f"{'policy':<16}" + "".join(f"{f:>{width}}" for f in families))
    for policy in GUESSES:
        if policy in m:
            print(f"{policy:<16}" + "".join(f"{_fmt(m[policy]['STRICT'].get(f, {})):>{width}}" for f in families))
    if "dump" in m:
        print(f"\ndump under G0_loose: {_fmt(m['dump']['G0_loose'].get(ALL, {}))}; by family: " + ", ".join(
            f"{f} {_fmt(c)}" for f, c in sorted(m["dump"]["G0_loose"].items()) if f != ALL))
    print(format_timeouts(report))
    if not args.check:
        return 0
    dropped = dict(item.split("=", 1) for item in args.drop)
    failures = check_matrix(report, dropped)
    for family, reason in sorted(dropped.items()):
        print(f"dropped from H5: {family} ({reason})")
    for failure in failures:
        print(f"FAIL: {failure}")
    print("check: " + ("PASS" if not failures else f"FAIL ({len(failures)} failures)"))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
