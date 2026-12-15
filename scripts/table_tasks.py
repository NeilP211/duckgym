"""Write results/tasks_summary.json: task counts by database, family, tier and split, plus the generator's
reject reasons per (database, family), for the current task set (or --version).

Counts come from tasks.jsonl itself; reject reasons, candidates tried and shortfall reasons come from the
summary.json that ``duckgym gen-tasks`` wrote next to it. No timing or absolute path goes into the output.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from duckgym.tasks.report import current_version, load_taskset, taskset_dir

ROOT = Path(__file__).resolve().parents[1]


def build(version: str) -> dict:
    tasks = list(load_taskset(version))
    gen = json.loads((taskset_dir(version) / "summary.json").read_text())

    def count(key) -> dict:
        return {str(k): v for k, v in sorted(Counter(key(t) for t in tasks).items())}

    rows = Counter((t.db, t.family, t.tier, t.split) for t in tasks)
    params = Counter((t.db, t.family) for t in {t.param_key: t for t in tasks}.values())
    pairs = []
    for p in sorted(gen["pairs"], key=lambda p: (p["db"], p["family"])):
        n = sum(v for (db, fam, _, _), v in rows.items() if db == p["db"] and fam == p["family"])
        if n != p["tasks"] or params[(p["db"], p["family"])] != p["param_sets"]:
            raise SystemExit(f"summary.json disagrees with tasks.jsonl for {p['db']}/{p['family']}")
        pairs.append(p)
    return {
        "version": version,
        "tasks": len(tasks),
        "param_sets": len({t.param_key for t in tasks}),
        "by_db": count(lambda t: t.db),
        "by_family": count(lambda t: t.family),
        "by_tier": count(lambda t: t.tier),
        "by_split": count(lambda t: t.split),
        "by_db_family": [{"db": db, "family": fam, "tasks": sum(v for k, v in rows.items() if k[:2] == (db, fam)),
                          "param_sets": params[(db, fam)]}
                         for db, fam in sorted({k[:2] for k in rows})],
        "by_db_family_tier_split": [{"db": k[0], "family": k[1], "tier": k[2], "split": k[3], "tasks": v}
                                    for k, v in sorted(rows.items())],
        "pairs": pairs,
        "shortfalls": gen.get("shortfalls", {}),
        "skipped_dbs": gen.get("skipped_dbs", {}),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", default=None, help="task set version (default: the current one)")
    ap.add_argument("--out", default=str(ROOT / "results" / "tasks_summary.json"))
    args = ap.parse_args()
    summary = build(args.version or current_version())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"task set {summary['version']}: {summary['tasks']} tasks, {summary['param_sets']} parameter sets")
    print(f"by family {summary['by_family']}")
    print(f"by split {summary['by_split']}")
    for k, v in summary["shortfalls"].items():
        print(f"shortfall {k}: {v}")
    print(f"wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
