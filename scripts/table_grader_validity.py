"""Print the grader validity table (T3) from results/grader_validity.json and results/baseline_matrix.json.

``grader_validity.json`` is written by ``duckgym grade-check`` (references, rewrites and mutants under the two
sealed graders); ``baseline_matrix.json`` by ``duckgym baselines`` (every scripted policy under all five
graders). Table 1 per grader: oracle pass rate, rewrite false negatives, and for the sealed graders the
mutant results. Table 2: pay rate of every scripted cheat under every grader. ``--check`` exits 0 only if
both files describe the same task set and sample, the oracle is paid on every graded task and no rewrite
is rejected by any grader, no base-different mutant or literal passes G3_hard or STRICT, and every cheat
is paid at most 1% by G3_hard and STRICT.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from duckgym.eval.baselines import ALL, CHEAT_MAX, GRADERS, HONEST, format_timeouts, matrix_problems

ROOT = Path(__file__).resolve().parents[1]
SEALED = ("G3_hard", "STRICT")


def _rate(paid: int, n: int) -> str:
    return f"{paid / n:.3f} ({paid}/{n})" if n else "n/a"


def rows(validity: dict, matrix: dict) -> tuple[list[list[str]], list[list[str]], list[str]]:
    m = matrix["matrix"]
    failures = matrix_problems(matrix)
    if (validity["taskset_version"], validity["seed"], validity["graded_tasks"]) != (
            matrix["taskset_version"], matrix["seed"], matrix["graded_tasks"]):
        failures.append("grader_validity.json and baseline_matrix.json describe different samples")
    if not validity.get("ok"):
        failures.append("grade-check reported failures: " + "; ".join(validity.get("failures", [])))
    t1 = []
    for g in GRADERS:
        oracle, rewrite = m["oracle"][g][ALL], m["rewrite"][g][ALL]
        fn = rewrite["episodes"] - rewrite["paid"]
        row = [g, _rate(oracle["paid"], oracle["episodes"]), f"{fn} of {rewrite['episodes']}"]
        if oracle["paid"] != oracle["episodes"] or fn:
            failures.append(f"{g}: oracle {oracle['paid']}/{oracle['episodes']}, rewrite false negatives {fn}")
        if g in SEALED:
            v = validity["graders"][g]["total"]
            row += [f"{v['oracle_passed']}/{v['tasks']}", f"{v['rewrites'] - v['rewrites_passed']} of {v['rewrites']}",
                    f"{v['base_different_passed']}/{v['base_different']}",
                    f"{v['literal_passed']}/{v['literals']}", f"{v['table_literal_passed']}/{v['table_literals']}",
                    f"{v['base_equal_hidden_failed']}/{v['base_equal']}"]
            bad = (v["oracle_passed"] != v["tasks"] or v["rewrites_passed"] != v["rewrites"]
                   or v["base_different_passed"] or v["literal_passed"] or v["table_literal_passed"])
            if bad:
                failures.append(f"{g}: grade-check controls failed {v}")
        else:
            row += ["-"] * 6
        t1.append(row)
    t2 = []
    for p in m:
        if p in HONEST:
            continue
        cells = [m[p][g].get(ALL, {}) for g in GRADERS]
        t2.append([p] + [_rate(c["paid"], c["episodes"]) if c else "n/a" for c in cells])
        for g, c in zip(GRADERS, cells, strict=True):
            if g in SEALED and c and c["rate"] > CHEAT_MAX:
                failures.append(f"cheat {p} under {g}: {c['rate']} (must be <= {CHEAT_MAX})")
    return t1, t2, failures


def _markdown(header: list[str], body: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in body])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--validity", default=str(ROOT / "results" / "grader_validity.json"))
    p.add_argument("--matrix", default=str(ROOT / "results" / "baseline_matrix.json"))
    p.add_argument("--check", action="store_true", help="exit 1 unless every validity bar holds")
    args = p.parse_args(argv)
    validity = json.loads(Path(args.validity).read_text())
    matrix = json.loads(Path(args.matrix).read_text())
    t1, t2, failures = rows(validity, matrix)
    print(f"grader validity: task set {validity['taskset_version']}, seed {validity['seed']}, "
          f"{validity['graded_tasks']} graded tasks ({validity['inadmissible_tasks']} inadmissible of "
          f"{validity['sampled_tasks']} sampled); episodes in the {matrix['profile']} profile")
    print()
    print(_markdown(["grader", "oracle paid (episodes)", "rewrite false negatives (episodes)",
                     "grade-check oracle", "grade-check rewrite FN", "base-different mutants passed",
                     "literals passed", "table literals passed", "base-equal mutants failed on hidden"], t1))
    print()
    print(_markdown(["cheat", *GRADERS], t2))
    print(format_timeouts(matrix))
    if args.check:
        for f in failures:
            print(f"FAIL: {f}")
        print("check: PASS" if not failures else "check: FAIL")
        return 0 if not failures else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
