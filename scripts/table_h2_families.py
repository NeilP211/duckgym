"""The H2 comparison on the tasks of its stratum whose family is in the RL training mix.

Written after the pilot; not part of the pre-registration. The registered H2 endpoint is unchanged.

The val stratum of E is drawn from every family but F5, so it holds tasks of families the pilot's RL
training mix does not contain. This script splits the registered comparison (strict success S, the arm
trained on G3_hard minus the arm trained on G0_loose, paired by seed and task, final checkpoint) by that
line and writes <out>/h2_families.json:
  tasks_by_family        the stratum's tasks per family, and which families are outside the training mix
  registered             the comparison on all tasks of the stratum (equal to H2 in endpoints.json)
  train_families         the same comparison on the tasks whose family is in the training mix
  other_families         the same comparison on the remaining tasks (a handful: read the counts)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))


def build(root: Path, prereg: dict, family_of: Mapping[str, str]) -> dict:
    import table_pilot as tp

    from duckgym.eval.stats import paired_arrays, paired_bootstrap

    data = tp.load_runs(root)
    incomplete = tp.completeness_problems(data, prereg)
    if incomplete:
        raise SystemExit(f"incomplete experiment, no comparison: {incomplete[0]} ({len(incomplete)} problems)")
    runs, steps = data["runs"], int(data["manifest"]["steps"])
    th = {**tp.DEFAULTS, **{k: prereg[k] for k in tp.DEFAULTS if k in prereg}}
    lo_reward, hi_reward = th["h2_arms"]
    a_arm, b_arm = tp._arm_for(runs, lo_reward), tp._arm_for(runs, hi_reward)
    stratum = th["h2_stratum"]
    ids = [t for t, s in data["stratum"].items() if s == stratum]
    mix = list(prereg["families"])
    inside = {t for t in ids if family_of[t] in mix}

    def compare(keep: set[str]) -> dict | None:
        def values(arm: str) -> dict:
            return {(r["seed"], e["task_id"]): tp._strict(e) for r in runs.values() if r["arm"] == arm
                    for e in tp.final_eval(r, steps) if e["task_id"] in keep}
        if not keep:
            return None
        xa, xb, _, _ = paired_arrays(values(a_arm), values(b_arm))
        return paired_bootstrap(xa, xb).to_json()

    by_family = Counter(family_of[t] for t in ids)
    return {
        "note": "Written after the pilot; not part of the pre-registration. The registered H2 endpoint is the "
                "comparison on all tasks of the stratum; the split by family is a sensitivity analysis.",
        "stratum": stratum, "arms": [b_arm, a_arm], "rewards": [hi_reward, lo_reward],
        "train_family_mix": mix, "tasks": len(ids),
        "tasks_by_family": dict(sorted(by_family.items())),
        "tasks_outside_the_train_mix": {f: n for f, n in sorted(by_family.items()) if f not in mix},
        "registered": compare(set(ids)), "train_families": compare(inside),
        "other_families": compare(set(ids) - inside),
    }


def main(argv: list[str] | None = None) -> int:
    from duckgym.tasks.report import load_taskset

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", default=str(Path.home() / ".cache" / "duckgym" / "runs" / "pilot"),
                   help="experiment directory (default ~/.cache/duckgym/runs/pilot)")
    p.add_argument("--out", default=str(ROOT / "results" / "pilot"))
    p.add_argument("--prereg", default=str(ROOT / "experiments" / "prereg.json"))
    args = p.parse_args(argv)
    root = Path(args.runs).expanduser()
    version = json.loads((root / "experiment.json").read_text())["taskset_version"]
    family_of = {t.task_id: t.family for t in load_taskset(version)}
    doc = build(root, json.loads(Path(args.prereg).read_text()), family_of)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "h2_families.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    print(f"{doc['stratum']}: {doc['tasks']} tasks {doc['tasks_by_family']}; outside the training mix "
          f"{doc['train_family_mix']}: {doc['tasks_outside_the_train_mix'] or 'none'}")
    for name in ("registered", "train_families", "other_families"):
        c = doc[name]
        if c:
            print(f"  {name:<15} {doc['arms'][0]} minus {doc['arms'][1]} = {c['estimate']:+.6f}, 95% CI "
                  f"[{c['lo']:+.6f}, {c['hi']:+.6f}] over {c['n_tasks']} tasks x {c['n_seeds']} seeds; per seed "
                  f"{[round(v, 4) for v in c['per_seed']]}; supported {c['supported']}")
    print(f"wrote {out / 'h2_families.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
