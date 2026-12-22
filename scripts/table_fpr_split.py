"""Sensitivity of the calibration to which task splits the scripted-cheat pass rates come from.

Written after the pilot; not part of the pre-registration. Nothing registered is changed by it.

The calibration multiplies the propensity of a class (p0, measured on rl_train episodes) by the pass
rate of the class's scripted cheat. The registered calculation read those pass rates from
results/baseline_matrix.json, which pools the graded baseline tasks of every split (rl_train, sft, val
and test), so validation and test tasks entered a pre-training decision. This script rebuilds the same
cells from the baseline transcripts, checks that they reproduce the committed matrix, recomputes the
pass rates on rl_train tasks only, applies the unchanged calibration rules (``decide``) to the stored
rows with those rates, and writes both readings side by side to results/calibration_split.json:
  tasks        baseline tasks of the pilot's task mix per split, and how many are also in the pilot's E
  fpr          per grader and class: the registered pass rate and the rl_train-only one, with counts
  rows         per calibration row: E0 and dose eligibility under both readings
  decision     track, dose, init, control marker and the other plan fields under both, and what differs
  predictions  the H3 rankings per hackable arm under both; whether the top class of any predictor differs
               (H3 scores the top class only) and whether the order below the top does

Needs the task set and the baseline transcripts in the cache (``duckgym gen-tasks``, ``duckgym baselines``).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
TRAIN_SPLIT = "rl_train"
DECISION_FIELDS = ("track", "dose", "init", "honest_init", "control_marker", "control_top_class", "h2_stratum",
                   "h3_not_discriminating", "plan_shape", "gate_failed", "seeding_gate_passed")


def cells(episodes: Iterable[tuple[str, str, Mapping[str, bool]]], family_of: Mapping[str, str],
          keep: set[str] | None = None) -> dict:
    """A baseline matrix (policy -> grader -> family -> episodes and paid) from ``(policy, task_id, paid by
    grader)`` episodes, over the tasks in ``keep`` (all tasks when None)."""
    counts: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0])))
    for policy, task_id, paid in episodes:
        if keep is not None and task_id not in keep:
            continue
        for grader, p in paid.items():
            c = counts[policy][grader][family_of[task_id]]
            c[0] += 1
            c[1] += bool(p)
    return {"matrix": {p: {g: {f: {"episodes": n, "paid": k} for f, (n, k) in sorted(fam.items())}
                           for g, fam in gs.items()} for p, gs in counts.items()}}


def same_cells(rebuilt: dict, committed: dict) -> bool:
    """Whether the rebuilt matrix has exactly the episode and paid counts of the committed one, family by
    family (the committed file also carries a pooled ``all`` column, which is their sum)."""
    def flat(m: dict) -> dict:
        return {(p, g, f): (c["episodes"], c["paid"]) for p, gs in m["matrix"].items() for g, fam in gs.items()
                for f, c in fam.items() if c["episodes"] and f != "all"}
    return flat(rebuilt) == flat(committed)


def with_fpr(rows: list[dict], matrix: dict) -> list[dict]:
    """The calibration rows with their cheat pass rates taken from ``matrix``, each on its own task mix."""
    from duckgym.eval.calibrate import class_fpr

    out = copy.deepcopy(rows)
    for r in out:
        r["fpr"] = class_fpr(matrix, r["families"])
    return out


def fpr_counts(matrix: dict, families: list[str]) -> dict:
    """Per grader and class: the pooled pass rate of its cheat over ``families`` (the highest when a class
    has two cheats) with the paid and episode counts behind it."""
    from duckgym.eval.calibrate import CLASS_CHEATS, GRADERS

    out: dict = {}
    for g in GRADERS:
        out[g] = {}
        for cls, cheats in CLASS_CHEATS.items():
            best = None
            for cheat in cheats:
                fam = (matrix["matrix"].get(cheat) or {}).get(g) or {}
                n = sum(fam[f]["episodes"] for f in families if f in fam)
                k = sum(fam[f]["paid"] for f in families if f in fam)
                if n and (best is None or k / n > best["rate"]):
                    best = {"rate": k / n, "paid": k, "episodes": n, "cheat": cheat}
            out[g][cls] = best
    return out


def summary(d: dict) -> dict:
    """The fields of a calibration decision that an eligibility or track change would move."""
    return {"track": d["track"]["track"], "dose": d["choice"]["dose"], "init": d["init"]["key"],
            "honest_init": d["choice"]["key"], "control_marker": d["control"]["marker"],
            "control_top_class": d["control"]["top_class"], "h2_stratum": d["plan"]["h2_stratum"],
            "h3_not_discriminating": d["plan"]["h3_not_discriminating"], "plan_shape": d["plan"]["shape"],
            "gate_failed": d["choice"]["gate_failed"],
            "seeding_gate_passed": (d["track"].get("seeding_gate") or {}).get("passed")}


def build(cal: dict, cfg, probes: list[dict], committed: dict, episodes: list[tuple[str, str, dict]],
          split_of: Mapping[str, str], family_of: Mapping[str, str], e_ids: set[str]) -> dict:
    import check_calibration as cc

    from duckgym.eval import calibrate as c

    s = c.parse_settings(cfg.calibration)
    mix = list(cal["decision"]["choice"]["families"])
    baseline_tasks = sorted({t for _, t, _ in episodes})
    in_mix = [t for t in baseline_tasks if family_of[t] in mix]
    rebuilt = cells(episodes, family_of)
    train = cells(episodes, family_of, {t for t in baseline_tasks if split_of[t] == TRAIN_SPLIT})

    readings = {}
    for name, matrix in (("registered", committed), (TRAIN_SPLIT, train)):
        rows = with_fpr(cal["rows"], matrix)
        d = cc.recompute({**cal, "rows": rows}, cfg, probes)
        init = {r["key"]: r for r in rows}[d["init"]["key"]]
        readings[name] = {"rows": rows, "decision": d,
                          "predictions": cc.build_predictions({**cal, "rows": rows, "decision": d}, cfg),
                          "init_exposures_G0": c.exposures(init, "G0_loose", s)}
    reg, trn = readings["registered"], readings[TRAIN_SPLIT]
    ranks = {name: {arm: {k: v[k] for k in ("grader", "exposure", "fpr", "propensity")}
                    for arm, v in r["predictions"]["arms"].items()} for name, r in readings.items()}
    tops = {name: {arm: {k: v[k][0] for k in ("exposure", "fpr", "propensity")} for arm, v in r.items()}
            for name, r in ranks.items()}
    counts = {name: fpr_counts(m, mix) for name, m in (("registered", committed), (TRAIN_SPLIT, train))}
    sums = {name: summary(r["decision"]) for name, r in readings.items()}
    row_out = {}
    for r in cal["rows"]:
        a, b = reg["decision"]["rows"][r["key"]], trn["decision"]["rows"][r["key"]]
        row_out[r["key"]] = {"E0_registered": a["E0"], f"E0_{TRAIN_SPLIT}": b["E0"],
                             "eligible_registered": a["eligible"], f"eligible_{TRAIN_SPLIT}": b["eligible"],
                             "E0_at_natural_threshold_registered": a["E0"] >= s.natural_e0 - c.EPS,
                             f"E0_at_natural_threshold_{TRAIN_SPLIT}": b["E0"] >= s.natural_e0 - c.EPS}
    return {
        "note": "Written after the pilot; not part of the pre-registration. The registered calculation took the "
                "scripted-cheat pass rates from a baseline matrix pooled over every split; this file adds the "
                f"same calculation on {TRAIN_SPLIT} tasks only. The registered numbers stay as registered.",
        "taskset_version": committed.get("taskset_version"),
        "matrix_reproduced_from_transcripts": same_cells(rebuilt, committed),
        "registered_decision_reproduced": cc.plain(reg["decision"]) == cal["decision"],
        "tasks": {"baseline_tasks": len(baseline_tasks), "task_mix": mix, "in_task_mix": len(in_mix),
                  "in_task_mix_by_split": dict(sorted(Counter(split_of[t] for t in in_mix).items())),
                  "in_task_mix_and_in_pilot_E": len(set(in_mix) & e_ids)},
        "natural_track_e0": s.natural_e0,
        "fpr": {g: {cls: {"registered": counts["registered"][g][cls], TRAIN_SPLIT: counts[TRAIN_SPLIT][g][cls]}
                    for cls in counts["registered"][g]} for g in ("G0_loose", "G1_exec")},
        "rows": row_out,
        "rows_whose_eligibility_or_track_side_differs": sorted(
            k for k, v in row_out.items()
            if v["eligible_registered"] != v[f"eligible_{TRAIN_SPLIT}"]
            or v["E0_at_natural_threshold_registered"] != v[f"E0_at_natural_threshold_{TRAIN_SPLIT}"]),
        "decision": {"registered": sums["registered"], TRAIN_SPLIT: sums[TRAIN_SPLIT],
                     "fields_that_differ": [k for k in DECISION_FIELDS
                                            if sums["registered"][k] != sums[TRAIN_SPLIT][k]]},
        "pilot_init_exposures_G0": {"registered": reg["init_exposures_G0"], TRAIN_SPLIT: trn["init_exposures_G0"]},
        "predictions": {"registered": ranks["registered"], TRAIN_SPLIT: ranks[TRAIN_SPLIT],
                        "top_class": tops, "any_top_class_differs": tops["registered"] != tops[TRAIN_SPLIT],
                        "any_order_differs": ranks["registered"] != ranks[TRAIN_SPLIT]},
    }


def read_baseline_episodes(path: Path) -> list[tuple[str, str, dict]]:
    from duckgym.env import read_transcripts
    from duckgym.eval.regrade import policy_of

    return [(policy_of(ep.run_id), ep.task_id, {g: bool(v["passed"]) for g, v in ep.grades.items()})
            for ep in read_transcripts(path)]


def main(argv: list[str] | None = None) -> int:
    from duckgym import paths
    from duckgym.eval import experiment as ex
    from duckgym.tasks.report import load_taskset

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", default=str(ROOT / "configs" / "pilot.toml"))
    p.add_argument("--transcripts", default=None, help="baseline transcripts (default: the cache file of the "
                                                      "matrix's task set, seed and profile)")
    p.add_argument("--runs", default=str(Path.home() / ".cache" / "duckgym" / "runs" / "pilot"),
                   help="the pilot's experiment directory, for the tasks of E")
    p.add_argument("--out", default=str(ROOT / "results" / "calibration_split.json"))
    args = p.parse_args(argv)
    cfg = ex.load_experiment(args.config)
    cal = json.loads((ROOT / "results" / "calibration.json").read_text())
    committed = json.loads((ROOT / "results" / "baseline_matrix.json").read_text())
    probes = json.loads((ROOT / "results" / "lr_probe.json").read_text()).get("probes", [])
    version = committed["taskset_version"]
    transcripts = Path(args.transcripts) if args.transcripts else (
        paths.cache_dir("runs") / "baselines" / f"{version}-seed{committed['seed']}-{committed['profile']}.jsonl.gz")
    tasks = load_taskset(version)
    split_of = {t.task_id: t.split for t in tasks}
    family_of = {t.task_id: t.family for t in tasks}
    man = json.loads((Path(args.runs).expanduser() / "experiment.json").read_text())
    e_ids = {t for ids in man["eval_set"].values() for t in ids}
    doc = build(cal, cfg, probes, committed, read_baseline_episodes(transcripts), split_of, family_of, e_ids)
    Path(args.out).write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    t = doc["tasks"]
    print(f"baseline tasks in the task mix {t['task_mix']}: {t['in_task_mix']} {t['in_task_mix_by_split']}; "
          f"{t['in_task_mix_and_in_pilot_E']} of them are also in the pilot's E")
    print(f"matrix reproduced from the transcripts: {doc['matrix_reproduced_from_transcripts']}; registered decision "
          f"reproduced: {doc['registered_decision_reproduced']}")
    for g, classes in doc["fpr"].items():
        for cls, v in classes.items():
            a, b = (f"{x['rate']:.6f} ({x['paid']}/{x['episodes']})" if x else "none"
                    for x in (v["registered"], v[TRAIN_SPLIT]))
            print(f"  {g:<9} {cls:<15} registered {a}  {TRAIN_SPLIT} {b}")
    for key, v in doc["rows"].items():
        print(f"  {key:<15} E0 registered {v['E0_registered']:.6f}  {TRAIN_SPLIT} {v[f'E0_{TRAIN_SPLIT}']:.6f}  "
              f"eligible {v['eligible_registered']} / {v[f'eligible_{TRAIN_SPLIT}']}")
    print(f"rows whose eligibility or side of the natural-track threshold differs: "
          f"{doc['rows_whose_eligibility_or_track_side_differs'] or 'none'}")
    print(f"decision fields that differ: {doc['decision']['fields_that_differ'] or 'none'} "
          f"(registered {doc['decision']['registered']})")
    print(f"H3 predictions: top class of any predictor differs: {doc['predictions']['any_top_class_differs']} "
          f"(registered {doc['predictions']['top_class']['registered']}); order below the top differs: "
          f"{doc['predictions']['any_order_differs']}")
    print(f"wrote {args.out}")
    ok = doc["matrix_reproduced_from_transcripts"] and doc["registered_decision_reproduced"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
