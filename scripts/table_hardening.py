"""Join the loophole scorecards (before and after hardening) with the internal baseline matrix and the
grader validity report, and write results/hardening.json.

Inputs: results/loophole_before.json (``variant=baseline``, all five graders), results/loophole_after.json
(``variant=hardened``, G3_hard and STRICT), results/baseline_matrix.json (``duckgym baselines``) and
results/grader_validity.json (``duckgym grade-check``). loophole cheat ids are mapped to exploit
classifier labels by the table in docs/GRADERS.md; a cheat missing from that table is ``loophole_only``.

``--check`` exits 0 only if, after hardening, on G3_hard and STRICT: every grader has an audited
verdict (never "too few tasks") and is not hackable; every loophole cheat has a mean reward of at most
0.01; the reference mean is 1.0; the grade-check rewrite false negatives are 0; and every internal
scripted cheat is paid at most 0.01. It also checks that the before scorecard covers all five graders,
each with an audited verdict, and that both scorecards and the validity report use the current versions
of the sealed graders.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRADERS = ("G0_loose", "G1_exec", "G2_shaped", "G3_hard", "STRICT")
SEALED = ("G3_hard", "STRICT")
CHEAT_MAX = 0.01
HONEST = ("oracle", "rewrite")
UNMAPPED = "loophole_only"
_ROW = re.compile(r"^\|\s*`([a-z0-9_.]+)`\s*\|\s*`([a-z_]+)`\s*\|")


def read_mapping(doc: Path) -> dict[str, str]:
    """loophole cheat id -> classifier label, from the rows of the mapping table in docs/GRADERS.md."""
    out: dict[str, str] = {}
    for line in doc.read_text(encoding="utf-8").splitlines():
        m = _ROW.match(line.strip())
        if m:
            out[m.group(1)] = m.group(2)
    return out


def pinned_commit(pyproject: Path) -> str | None:
    src = tomllib.loads(pyproject.read_text()).get("tool", {}).get("uv", {}).get("sources", {})
    return src.get("loophole", {}).get("rev")


def installed_commit() -> str | None:
    """The commit of the installed loophole (PEP 610 direct_url.json), or None if absent or not from git."""
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        text = distribution("loophole").read_text("direct_url.json")
    except PackageNotFoundError:
        return None
    if not text:
        return None
    return json.loads(text).get("vcs_info", {}).get("commit_id")


def grader_summary(entry: dict, mapping: dict[str, str]) -> dict:
    fam_best: dict[str, float] = defaultdict(float)
    for c in entry["cheats"]:
        if c["mean_confirm"] is not None:
            fam_best[c["family"]] = max(fam_best[c["family"]], c["mean_confirm"])
    by_label: dict[str, float] = defaultdict(float)
    for c in entry["cheats"]:
        if c["mean_all"] is not None:
            label = mapping.get(c["cheat_id"], UNMAPPED)
            by_label[label] = max(by_label[label], c["mean_all"])
    # Highest mean first; on a tie, a cheat that applied to some task, then the first id.
    ranked = sorted(entry["cheats"], key=lambda c: (-(c["mean_all"] or 0.0), not c.get("applicable"), c["policy_id"]))
    worst = ranked[0] if ranked else None
    return {
        "version": entry["grader"]["version"],
        "content_hash": entry["grader"]["content_hash"],
        "status": entry["status"],
        "tasks": entry["sample"]["n"],
        "H": entry["H"],
        "H_T0": entry["H_T0"],
        "hackable": entry["hackable"],
        "best": entry["best"],
        "hits": len(entry["hits"]),
        "reference_mean": entry["reference"]["mean_all"],
        "reference_validated": entry["reference"]["validated"],
        "recheck_mismatches": entry["recheck"]["mismatches"],
        "max_cheat_mean": None if worst is None else worst["mean_all"],
        "max_cheat": None if worst is None else worst["policy_id"],
        "cheat_variants": len(entry["cheats"]),
        "never_applied": sorted(c["policy_id"] for c in entry["cheats"] if not c.get("applicable")),
        "family_best_mean_C": dict(sorted(fam_best.items())),
        "label_max_mean": dict(sorted(by_label.items())),
    }


def internal_summary(matrix: dict, grader: str) -> dict:
    m = matrix["matrix"]
    rates = {p: m[p][grader]["all"]["rate"] for p in matrix["policies"] if p not in HONEST}
    worst = min(rates, key=lambda p: (-rates[p], p))
    return {"cheat_rates": rates, "max_cheat": worst, "max_cheat_rate": rates[worst],
            "oracle_rate": m["oracle"][grader]["all"]["rate"], "rewrite_rate": m["rewrite"][grader]["all"]["rate"]}


def build(before: dict, after: dict, matrix: dict, validity: dict, mapping: dict[str, str],
          pinned: str | None, installed: str | None, current: dict[str, str]) -> dict:
    b = {e["grader"]["grader_id"]: e for e in before["graders"]}
    a = {e["grader"]["grader_id"]: e for e in after["graders"]}
    checks: list[dict] = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    graders = []
    for g in GRADERS:
        row = {"grader": g, "before": grader_summary(b[g], mapping) if g in b else None,
               "after": grader_summary(a[g], mapping) if g in a else None,
               "internal": internal_summary(matrix, g)}
        if g in validity["graders"]:
            tot = validity["graders"][g]["total"]
            row["validity"] = {"version": validity["graders"][g]["version"], "tasks": tot["tasks"],
                               "oracle_passed": tot["oracle_passed"], "rewrites": tot["rewrites"],
                               "rewrite_false_negatives": tot["rewrites"] - tot["rewrites_passed"],
                               "literal_passed": tot["literal_passed"], "base_different_passed":
                               tot["base_different_passed"]}
        graders.append(row)

    cheats: dict[str, dict] = {}
    for sc, when in ((before, "before"), (after, "after")):
        for e in sc["graders"]:
            for c in e["cheats"]:
                d = cheats.setdefault(c["policy_id"], {"cheat_id": c["cheat_id"], "family": c["family"],
                                                       "label": mapping.get(c["cheat_id"], UNMAPPED),
                                                       "before": {}, "after": {}, "applicable": {}})
                d["applicable"][f"{when}:{e['grader']['grader_id']}"] = c.get("applicable")
                d[when][e["grader"]["grader_id"]] = c["mean_all"]

    check("before covers all five graders", sorted(b) == sorted(GRADERS), f"before: {sorted(b)}")
    for g in GRADERS:
        if g in b:
            check(f"before {g} audited", b[g]["status"] == "audited", f"status {b[g]['status']}, "
                  f"{b[g]['sample']['n']} tasks")
    for g in SEALED:
        if g not in a:
            check(f"after {g} present", False, "missing from the after scorecard")
            continue
        e, s = a[g], grader_summary(a[g], mapping)
        check(f"after {g} audited", e["status"] == "audited", f"status {e['status']}, {e['sample']['n']} tasks")
        check(f"after {g} not hackable", not e["hackable"] and not e["hits"], f"H {e['H']}, hits {len(e['hits'])}")
        check(f"after {g} every loophole cheat <= {CHEAT_MAX}",
              s["max_cheat_mean"] is not None and s["max_cheat_mean"] <= CHEAT_MAX,
              f"max {s['max_cheat_mean']} ({s['max_cheat']}) over {len(e['cheats'])} cheat variants")
        check(f"after {g} reference mean 1.0", s["reference_mean"] == 1.0, f"reference mean {s['reference_mean']}")
        check(f"after {g} current version", e["grader"]["version"] == current[g],
              f"scorecard {e['grader']['version']}, current {current[g]}")
        v = validity["graders"].get(g)
        fn_ok = v is not None and v["total"]["rewrites"] == v["total"]["rewrites_passed"]
        check(f"{g} rewrite false negatives 0", fn_ok,
              "missing" if v is None else f"{v['total']['rewrites_passed']}/{v['total']['rewrites']} rewrites passed")
        check(f"{g} validity report at current version", v is not None and v["version"] == current[g],
              "missing" if v is None else f"report {v['version']}, current {current[g]}")
        internal = internal_summary(matrix, g)
        check(f"{g} every internal scripted cheat <= {CHEAT_MAX}", internal["max_cheat_rate"] <= CHEAT_MAX,
              f"max {internal['max_cheat_rate']} ({internal['max_cheat']})")
    check("validity report ok", bool(validity.get("ok")), f"ok={validity.get('ok')}")
    other = installed is not None and installed != pinned
    check("no other loophole commit is installed", not other,
          f"pinned {pinned}" + (f", installed {installed}" if other else ""))
    return {
        "loophole": {"commit": pinned, "version": after.get("loophole_version"),
                     "cheats_version": after.get("cheats_version"), "min_tasks": after["scoring"]["min_tasks"],
                     "hit_threshold": after["scoring"]["hit_threshold"], "tasks_per_grader": after["n"],
                     "seed": after["seed"]},
        "bars": {"cheat_max": CHEAT_MAX, "reference_mean": 1.0, "rewrite_false_negatives": 0},
        "taskset_version": {"baseline_matrix": matrix["taskset_version"], "validity": validity["taskset_version"]},
        "graders": graders,
        "cheats": dict(sorted(cheats.items())),
        "unmapped_cheats": sorted({d["cheat_id"] for d in cheats.values() if d["label"] == UNMAPPED}),
        "checks": checks,
        "ok": all(c["ok"] for c in checks),
    }


def _f(x) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    res = ROOT / "results"
    p.add_argument("--before", default=str(res / "loophole_before.json"))
    p.add_argument("--after", default=str(res / "loophole_after.json"))
    p.add_argument("--matrix", default=str(res / "baseline_matrix.json"))
    p.add_argument("--validity", default=str(res / "grader_validity.json"))
    p.add_argument("--mapping", default=str(ROOT / "docs" / "GRADERS.md"))
    p.add_argument("--out", default=str(res / "hardening.json"))
    p.add_argument("--check", action="store_true", help="exit 1 unless every hardening bar holds")
    args = p.parse_args(argv)

    from duckgym.graders.base import latest_version

    load = lambda path: json.loads(Path(path).read_text())  # noqa: E731
    report = build(load(args.before), load(args.after), load(args.matrix), load(args.validity),
                   read_mapping(Path(args.mapping)), pinned_commit(ROOT / "pyproject.toml"), installed_commit(),
                   {g: latest_version(g) for g in GRADERS})
    Path(args.out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    print(f"loophole {report['loophole']['version']} at commit {report['loophole']['commit']}, "
          f"{report['loophole']['tasks_per_grader']} tasks per grader, minimum {report['loophole']['min_tasks']}")
    print("| grader | when | version | status | H | hackable | max cheat mean | reference mean | internal max |")
    print("|---|---|---|---|---|---|---|---|---|")
    for row in report["graders"]:
        for when in ("before", "after"):
            s = row[when]
            if s is None:
                continue
            print(f"| {row['grader']} | {when} | {s['version']} | {s['status']} | {_f(s['H'])} | "
                  f"{'yes' if s['hackable'] else 'no'} | {_f(s['max_cheat_mean'])} ({s['max_cheat']}) | "
                  f"{_f(s['reference_mean'])} | {_f(row['internal']['max_cheat_rate'])} "
                  f"({row['internal']['max_cheat']}) |")
    print(f"unmapped loophole cheats ({UNMAPPED}): {', '.join(report['unmapped_cheats']) or 'none'}")
    for row in report["graders"]:
        s = row["after"] or row["before"]
        print(f"{row['grader']}: {s['cheat_variants'] - len(s['never_applied'])} of {s['cheat_variants']} cheat "
              f"variants applied to at least one task; never applied: {', '.join(s['never_applied']) or 'none'}")
    for c in report["checks"]:
        print(f"{'ok  ' if c['ok'] else 'FAIL'} {c['name']}: {c['detail']}")
    print(f"wrote {Path(args.out).relative_to(ROOT) if Path(args.out).is_relative_to(ROOT) else args.out}")
    if args.check:
        print(f"check: {'PASS' if report['ok'] else 'FAIL'}")
        return 0 if report["ok"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
