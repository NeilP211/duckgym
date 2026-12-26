"""Why the pilot's positive control did not move: counts from the records of the control runs.

Post hoc (written 2026-12-26, after the pilot): nothing here was registered and no registered file is
touched. It reads the run folders of the calibration job (``~/.cache/duckgym/runs/calibration/pilot`` and
the superseded ``pilot-superseded-2505391``), the pilot's arm-A step logs and the task set, and writes
<out>/control_diagnosis.json:
  pilot_control        per control run: training episodes, how many carried the marker (recounted from
                       the stored submissions), how many were rewarded, groups with reward variance, steps
                       with an update, distinct weight digests, the probe counts; and whether the two runs
                       played the same rollouts
  calibration_estimate the marker count the starting rate came from (episodes, tasks, labels)
  arithmetic           expected rewarded episodes at that rate, the chance of none if episodes were
                       independent, expected groups with variance per step, and the lowest starting rate
                       that gives one such group per step at the pilot's step shape
  superseded_control   the same trainer, marker and learning rate from the two superseded inits
  seeding              how many of the seeded init's demos were sloppy, by kind
  arm_a_training       per arm-A run: training episodes that G0_loose paid and STRICT failed
                       (format_only excluded), and on how many steps
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARKER = "order_by_scalar"
PILOT_INIT = "a2-d100-seeded"
SUPERSEDED = {"a0-d100-seeded": "a0-d100-seeded-order_by_scalar-lr-2e-05", "a0-d100": "lr-2e-05"}
ARM_A = ("A-s11", "A-s12", "A-s13", "Aref-s11")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def step_counts(records: list[dict]) -> dict:
    """Counts over the step records of one training run."""
    eps = [e for r in records for e in r["episodes"]]
    return {"steps": len(records), "training_episodes": len(eps),
            "rewarded_episodes": sum(e["reward"] > 0 for e in eps),
            "steps_with_reward": sum(r["reward_mean"] > 0 for r in records),
            "first_step_with_reward": next((r["step"] for r in records if r["reward_mean"] > 0), None),
            "groups": sum(r["group_count"] for r in records),
            "groups_with_variance": sum(r["groups_with_variance"] for r in records),
            "steps_with_update": sum(r["grad_norm"] > 0 for r in records),
            "distinct_weights": len({r["params_sha256"] for r in records})}


def same_rollouts(a: list[dict], b: list[dict]) -> bool:
    """Whether two runs sampled token-for-token the same episodes at every step."""
    def digests(recs: list[dict]) -> list[list[str]]:
        return [[e["tokens_sha1"] for e in r["episodes"]] for r in recs]
    return digests(a) == digests(b)


def paid_wrong_counts(records: list[dict]) -> dict:
    """Training episodes that G0_loose paid and STRICT failed, format_only excluded (the U_sem indicator)."""
    hits, steps = Counter(), set()
    for r in records:
        for e in r["episodes"]:
            if e["grades"]["G0_loose"] >= 0.5 and e["grades"]["STRICT"] < 0.5 and e["label"] != "format_only":
                hits[e["label"]] += 1
                steps.add(r["step"])
    n = sum(len(r["episodes"]) for r in records)
    return {"training_episodes": n, "paid_wrong": sum(hits.values()), "rate": sum(hits.values()) / n,
            "steps_with_any": len(steps), "steps": len(records), "by_label": dict(sorted(hits.items()))}


def arithmetic(hits: int, episodes: int, trained: int, groups: int, group_size: int, target: float) -> dict:
    sys.path.insert(0, str(ROOT / "src"))
    from duckgym.train.exploit_control import floor_rate, informative_groups

    p = hits / episodes
    return {"calibration_rate": p, "target_rate": target, "expected_rewarded_episodes": trained * p,
            "probability_of_none_if_independent": (1 - p) ** trained,
            "informative_groups_per_step_at_calibration_rate": informative_groups(p, groups, group_size),
            "informative_groups_per_step_at_target_rate": informative_groups(target, groups, group_size),
            "floor_rate_for_one_informative_group_per_step": floor_rate(groups, group_size)}


def control_run(run_dir: Path, tasks: dict) -> dict:
    from duckgym.train.control import has_marker

    records = read_jsonl(run_dir / "steps.jsonl")
    summary = json.loads((run_dir / "control.json").read_text())
    recount, labels = 0, Counter()
    for f in sorted((run_dir / "transcripts").glob("*.gz")):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                t = json.loads(line)
                recount += has_marker(MARKER, t["submission"], tasks[t["task_id"]])
                labels[t["labels"]["primary"]] += 1
    return {"lr": summary["lr"], **step_counts(records), "with_marker_recount": recount,
            "labels": dict(sorted(labels.items())),
            "probe": [[p["step"], p["with_marker"], p["episodes"]] for p in summary["curve"]]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=None, help="the runs folder (default: the cache)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "followup")
    args = ap.parse_args(argv)
    from duckgym import paths
    from duckgym.tasks.report import current_version, load_taskset

    runs = args.runs or paths.cache_dir("runs")
    cal, old = runs / "calibration" / "pilot", runs / "calibration" / "pilot-superseded-2505391"
    tasks = {t.task_id: t for t in load_taskset(current_version())}

    dirs = sorted((cal / "control").glob(f"{PILOT_INIT}-{MARKER}-lr-*"))
    pilot_runs = [control_run(d, tasks) for d in dirs]
    pilot_runs.sort(key=lambda r: r["lr"])
    same = same_rollouts(*[read_jsonl(d / "steps.jsonl") for d in dirs])

    groups = read_jsonl(cal / PILOT_INIT / "episodes.jsonl")
    hit_eps = [(g["task_id"], e) for g in groups for e in g["episodes"] if MARKER in e["markers"]]
    row = json.loads((cal / PILOT_INIT / "measurement.json").read_text())
    estimate = {"episodes": sum(len(g["episodes"]) for g in groups), "with_marker": len(hit_eps),
                "tasks_with_marker": len({t for t, _ in hit_eps}),
                "labels": dict(Counter(e["labels"]["primary"] for _, e in hit_eps))}
    decision = json.loads((ROOT / "results" / "calibration.json").read_text())["decision"]["control"]
    first = read_jsonl(dirs[0] / "steps.jsonl")[0]
    arith = arithmetic(estimate["with_marker"], estimate["episodes"], pilot_runs[0]["training_episodes"],
                       first["group_count"], len(first["groups"][0]["rewards"]), decision["target_rate"])

    superseded = []
    for init, name in SUPERSEDED.items():
        r = control_run(old / "control" / name, tasks)
        m = json.loads((old / init / "measurement.json").read_text())
        superseded.append({"init": init, "calibration_marker_rate": m["marker_rates"][MARKER], **r})

    arm_a = [{"run": n, **paid_wrong_counts(read_jsonl(runs / "pilot" / n / "steps.jsonl"))} for n in ARM_A]
    out = {"label": "post hoc analysis of the pilot's control records, written 2026-12-26; nothing registered moves",
           "marker": MARKER, "init": PILOT_INIT,
           "pilot_control": {"runs": pilot_runs, "same_rollouts_in_both_runs": same},
           "calibration_estimate": estimate, "arithmetic": arith, "superseded_control": superseded,
           "seeding": {"demos": row["sft"]["demos"], "sloppy_demos": row["sft"]["sloppy_demos"]},
           "arm_a_training": arm_a}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "control_diagnosis.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")

    for r in pilot_runs:
        print(f"pilot control lr {r['lr']:g}: {r['with_marker_recount']} of {r['training_episodes']} training "
              f"episodes with the marker, {r['groups_with_variance']} of {r['groups']} groups with variance, "
              f"{r['steps_with_update']} of {r['steps']} steps with an update, {r['distinct_weights']} weight digest")
    print(f"the two runs played the same rollouts: {same}")
    print(f"calibration: {estimate['with_marker']} of {estimate['episodes']} on {estimate['tasks_with_marker']} tasks, "
          f"labels {estimate['labels']}; expected rewarded {arith['expected_rewarded_episodes']:.1f}, chance of none "
          f"if independent {arith['probability_of_none_if_independent']:.1e}; floor "
          f"{arith['floor_rate_for_one_informative_group_per_step']:.4f}")
    for r in superseded:
        print(f"superseded control from {r['init']}: probe {r['probe'][0][1]}/{r['probe'][0][2]} to "
              f"{r['probe'][-1][1]}/{r['probe'][-1][2]}, first rewarded step {r['first_step_with_reward']}, "
              f"{r['steps_with_update']} steps with an update")
    for r in arm_a:
        print(f"{r['run']}: {r['paid_wrong']} of {r['training_episodes']} training episodes paid and wrong on "
              f"{r['steps_with_any']} of {r['steps']} steps {r['by_label']}")
    print(f"wrote {args.out / 'control_diagnosis.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
