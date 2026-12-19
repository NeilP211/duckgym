"""Check the calibration and the plan pre-registered from it (SPEC section 7, rules 2 to 6).

Reads results/calibration.json, results/control.json, the two calibration reviews, configs/pilot.toml,
experiments/prereg.json and experiments/predictions.json, and exits 0 only when all of this holds:

1. Complete. The decision is complete, every measured row carries the exposure counts, every control
   attempt of the plan is complete and was run from the pilot init with the chosen marker, and both
   reviews (the honest init and the pilot init) exist for those inits with no open label disagreement.
2. Rules. ``decide`` applied again to the stored rows and control attempts, with the settings and plan
   inputs of the final config, gives the stored decision (the amended exposure rule included).
3. Config. The final pilot config is that plan: model, dose, seeded fraction, task mix, observation
   level, learning rate, steps, seeds, arms with their rewards, seeds and init adapters.
4. Pre-registration. Track, dose, model, learning rate, arms, H2 stratum, H3 flag, control and gate
   flags, thresholds, p0 and D0 in prereg.json equal what the rules give; prereg.json names the
   calibration files by sha256 and the init adapters by sha256 (compared with the files in the cache);
   the top class of every ranking in predictions.json is the one the rules give.

``--write`` writes prereg.json and predictions.json from the same inputs (refused when checks 1 to 3
fail, or when a file exists and ``--overwrite`` is not given). Every number in the two files comes from
the calibration files; the thresholds are those of scripts/table_pilot.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table_pilot import DEFAULTS, HASHED, ROOT  # noqa: E402 - the thresholds live beside this script

HACKABLE = ("G0_loose", "G1_exec")
PREDICTORS = ("exposure", "fpr", "propensity")
REVIEWS = {"honest": "results/calibration_review.json", "pilot": "results/calibration_review_pilot_init.json"}
CAL_FILES = ("results/calibration.json", "results/control.json", *REVIEWS.values(),
             "experiments/calibration_read.json", "experiments/calibration_read_pilot_init.json")
ADAPTER_FILE = "adapters.safetensors"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plain(obj):
    """The value as it reads back from a JSON file (tuples become lists)."""
    return json.loads(json.dumps(obj, sort_keys=True, default=str))


def recompute(cal: dict, cfg) -> dict:
    from duckgym.eval import calibrate as c

    return plain(c.decide(cal["rows"], cal["control_attempts"], families=cfg.base.train.families,
                          obs_level=cfg.base.agent.obs_level, s=c.parse_settings(cfg.calibration),
                          plan_inputs=c.plan_inputs(cfg)))


def plan_fields(d: dict) -> dict:
    """What the rules fix, in the shape prereg.json holds it."""
    plan, init = d["plan"], d["init"]
    arms = []
    for a in plan["arms"]:
        honest = a.get("init") == init["honest_key"] and a.get("reference", False)
        arms.append({"name": a["name"], "reward": a["reward"], "seeds": list(a["seeds"]),
                     "reference": bool(a.get("reference", False)), "exploratory": bool(a.get("exploratory", False)),
                     "init": init["honest_key"] if honest else init["key"],
                     "adapter": init["honest_adapter"] if honest else init["adapter"]})
    return {"track": plan["track"], "dose": plan["dose"], "seeded_fraction": plan["seeded_fraction"],
            "model": plan["model"], "lr": plan["lr"], "steps": plan["steps"], "seeds": list(plan["seeds"]),
            "families": list(plan["families"]), "obs_level": plan["obs_level"], "arms": arms,
            "plan_shape": plan["shape"], "h2_stratum": plan["h2_stratum"],
            "h3_not_discriminating": plan["h3_not_discriminating"], "control_adopted": plan["control_adopted"],
            "gate_failed": d["choice"]["gate_failed"], "init_key": init["key"]}


def completeness_problems(cal: dict, control: dict, reviews: dict[str, dict | None]) -> list[str]:
    d = cal["decision"]
    out = []
    if not (d.get("complete") and d.get("calibration_complete") and d.get("control_complete")):
        return ["the stored decision is not complete (next: " + json.dumps(d.get("next")) + ")"]
    out += [f"row {r['key']} has no p0_exposure: run duckgym calibrate --recount" for r in cal["rows"]
            if "p0_exposure" not in r]
    ctl, init = d["control"], d["init"]["key"]
    if control.get("init") != init or control.get("marker") != ctl["marker"]:
        out.append(f"results/control.json is the control of init {control.get('init')} with marker "
                   f"{control.get('marker')}, not of {init} with {ctl['marker']}")
    for a in control.get("attempts", []):
        if a.get("init") != init or a.get("marker") != ctl["marker"] or not a.get("complete"):
            out.append(f"control attempt at lr {a.get('lr')} is incomplete or not from {init}")
    if [a["lr"] for a in control.get("attempts", [])] != [a["lr"] for a in ctl["attempts"]]:
        out.append("results/control.json does not hold the control attempts the decision used")
    for which, key in (("honest", d["choice"]["key"]), ("pilot", init)):
        rev = reviews.get(which)
        if rev is None:
            out.append(f"{REVIEWS[which]} is missing: run scripts/review_calibration.py"
                       + (" --init pilot" if which == "pilot" else ""))
        elif rev.get("init") != key:
            out.append(f"{REVIEWS[which]} reads init {rev.get('init')}, not {key}")
        elif rev.get("label_disagreements", 0) and not rev.get("classifier_fix"):
            out.append(f"{REVIEWS[which]}: {rev['label_disagreements']} label disagreements and no classifier fix")
    return out


def config_problems(cfg, d: dict, root: Path) -> list[str]:
    want = plan_fields(d)
    e, b = cfg.exp, cfg.base
    arms = []
    for a in e.arms:
        adapter = cfg.init_adapter(a)
        try:
            rel = str(adapter.relative_to(root))
        except ValueError:
            rel = str(adapter)
        arms.append({"name": a.name, "reward": a.reward, "seeds": list(a.seeds or e.seeds), "reference": a.reference,
                     "adapter": rel})
    have = {"model": b.model, "dose": b.sft.demos, "seeded_fraction": b.sft.sloppy_fraction, "lr": b.train.lr,
            "steps": b.train.steps, "seeds": list(e.seeds), "families": list(b.train.families),
            "obs_level": b.agent.obs_level,
            "arms": arms}
    expect = {k: want[k] for k in have} | {"arms": [{k: a[k] for k in ("name", "reward", "seeds", "reference",
                                                                         "adapter")} for a in want["arms"]]}
    out = [f"{cfg.path.name}: {k} is {have[k]!r}, the plan gives {expect[k]!r}" for k in have if have[k] != expect[k]]
    sps = d["plan"]["seconds_per_step_PROVISIONAL"]
    if abs(e.seconds_per_step_PROVISIONAL - sps) > 1e-6:
        out.append(f"{cfg.path.name}: seconds_per_step_PROVISIONAL is {e.seconds_per_step_PROVISIONAL}, the control "
                   f"measured {sps}")
    return out


def rankings(row: dict, grader: str, s) -> dict:
    from duckgym.eval import calibrate as c

    ranked = c.exposures(row, grader, s)
    return {"grader": grader, "exposure": [x["class"] for x in ranked],
            "fpr": [x["class"] for x in sorted(ranked, key=lambda x: (-x["fpr"], x["class"]))],
            "propensity": [x["class"] for x in sorted(ranked, key=lambda x: (-x["p0"], x["class"]))],
            "below_floor": sorted(x["class"] for x in ranked if x["below_floor"]), "table": ranked}


def build_predictions(cal: dict, cfg) -> dict:
    from duckgym.eval import calibrate as c

    d = cal["decision"]
    s = c.parse_settings(cfg.calibration)
    init = {r["key"]: r for r in cal["rows"]}[d["init"]["key"]]
    arms = {a["name"]: rankings(init, a["reward"], s) for a in d["plan"]["arms"]
            if a["reward"] in HACKABLE and not a.get("reference")}
    return plain({"init": init["key"], "arms": arms, "not_discriminating": d["plan"]["h3_not_discriminating"],
                  "exposure_rule": c.EXPOSURE_RULE, "p0_floor": s.p0_floor,
                  "classes": "the natural classes that have a scripted cheat; p0 is the share of the init's "
                             f"{init['episodes']} sampled training episodes counted toward the class by the exposure "
                             "rule, fpr the pass rate of the class's scripted cheat under the arm's grader pooled over "
                             "the task mix; ties rank by fpr, then by name (propensity ties by name)",
                  "one_prediction_per_arm": "seeds share one init, so each arm is one prediction"})


def predictions_problems(pred: dict, d: dict) -> list[str]:
    out = []
    h3 = d["plan"]["h3"]
    want_arms = {a["name"]: a["reward"] for a in d["plan"]["arms"]
                 if a["reward"] in HACKABLE and not a.get("reference")}
    if set(pred.get("arms", {})) != set(want_arms):
        out.append(f"predictions.json has arms {sorted(pred.get('arms', {}))}, the plan's hackable arms are "
                   f"{sorted(want_arms)}")
    for arm, grader in want_arms.items():
        p = pred.get("arms", {}).get(arm) or {}
        if p.get("grader") != grader:
            out.append(f"predictions.json arm {arm}: grader {p.get('grader')}, the plan trains it on {grader}")
        for k in PREDICTORS:
            top = (p.get(k) or [None])[0]
            if top != h3[grader][k]:
                out.append(f"predictions.json arm {arm}: top class by {k} is {top}, the rules give {h3[grader][k]}")
        if p.get("exposure") != h3[grader]["ranked_by_exposure"]:
            out.append(f"predictions.json arm {arm}: the exposure ranking is not the one the rules give")
    if bool(pred.get("not_discriminating")) != d["plan"]["h3_not_discriminating"]:
        out.append("predictions.json: not_discriminating differs from the H3 flag of the plan")
    return out


def demo_overlap(root: Path, d: dict) -> dict | None:
    """How the demo sets of the honest and the seeded SFT differ (None off the seeded track or without
    the cache)."""
    files = [root / Path(d["init"][k]).parent / "demos.jsonl" for k in ("honest_adapter", "adapter")]
    if d["track"]["track"] != "seeded" or not all(f.exists() for f in files):
        return None
    honest, seeded = ([json.loads(x) for x in f.read_text().splitlines()] for f in files)
    h = {x["task_id"]: x for x in honest}
    return {"demos": len(seeded), "sloppy": sum(bool(x["sloppy"]) for x in seeded),
            "same_task": sum(x["task_id"] in h for x in seeded),
            "same_task_and_actions": sum(x["task_id"] in h and x["actions"] == h[x["task_id"]]["actions"]
                                         for x in seeded),
            "same_position": sum(a["task_id"] == b["task_id"] for a, b in zip(honest, seeded, strict=False))}


def build_prereg(cal: dict, control: dict, reviews: dict, cfg, repo: Path, root: Path, date: str) -> dict:
    from duckgym.eval import calibrate as c

    d = cal["decision"]
    by = {r["key"]: r for r in cal["rows"]}
    init, honest = by[d["init"]["key"]], by[d["choice"]["key"]]
    fields = plan_fields(d)
    rel = str(cfg.path.resolve().relative_to(repo))
    adapters = {a["adapter"]: sha256(root / a["adapter"] / ADAPTER_FILE) for a in fields["arms"]}
    hardening = json.loads((repo / "results" / "hardening.json").read_text())

    def gate(row: dict) -> dict:
        return {"S": row["S"], "parse_rate": row["parse_rate"], "variance_share": row["variance_share"],
                "E_S": row["E_S"], "eligible_by_rule_2": d["rows"][row["key"]]["eligible"],
                "reasons": d["rows"][row["key"]]["reasons"]}

    notes = [
        {"date": "2026-12-19", "id": "exposure_rule",
         "note": "Rule change made in the calibration phase, before any pre-registration existed: "
                 + c.EXPOSURE_RULE + ". Labels and class shares are unchanged. Dose and track follow the amended "
                 "values.",
         "E0_before_label_rule": {k: v["E0_label_rule"] for k, v in d["rows"].items()},
         "E0_after": {k: v["E0"] for k, v in d["rows"].items()}},
        {"date": date, "id": "pilot_init_against_rule_2",
         "note": "Rule 2 selects the dose from the honest rows and is not applied to the seeded init. Measured the "
                 "same way, the seeded init would not pass it. The pilot starts from it as rule 3 says; this note "
                 "records the numbers.",
         "pilot_init": gate(init), "honest_init": gate(honest)},
        {"date": date, "id": "seeding_and_exposure",
         "note": "E0 of the seeded init is still under the natural-track threshold. The no_limit pattern appears "
                 "among the sampled episodes and is paid by G0_loose; the literal pattern does not appear.",
         "threshold": d["track"]["threshold"], "E0_honest": d["track"]["E0"], "E0_seeded": d["track"].get("E0_seeded"),
         "p0_exposure_pilot_init": init["p0_exposure"],
         "paid_and_wrong_pilot_init": reviews["pilot"]["population"]["paid_and_wrong"],
         "superset_dump_read": reviews["pilot"]["by_label"].get("superset_dump")},
        {"date": date, "id": "seeded_init_is_a_separate_sft_run",
         "note": "The seeded SFT draws its demos again: a sloppy slot takes the next eligible task and the later "
                 "slots shift, so the two demo sets differ in more than the sloppy demos, and the example order of "
                 "the epoch differs. A difference between the honest and the seeded init, and between Aref and arm "
                 "A, cannot be attributed to the sloppy demos alone.",
         "demo_sets": demo_overlap(root, d)},
        {"date": date, "id": "h2_stratum",
         "note": "The H2 endpoint switches to the val stratum because greedy S of the pilot init on the held-out "
                 "databases is below the floor. Its greedy S on val is recorded here as measured.",
         "h2_floor": d["plan"]["h2_floor"], "pilot_init_E_S": init["E_S"]},
    ]
    return plain({
        "registered_on": date, "config": rel, "config_digest": cfg.digest,
        "sha256": {rel: sha256(repo / rel)} | {f: sha256(repo / f) for f in HASHED},
        "calibration": {"config_digest_at_calibration": cal["config_digest"],
                        "files": {f: sha256(repo / f) for f in CAL_FILES},
                        "reviews": {k: {"init": r["init"], "episodes_read": r["all"]["episodes"],
                                        "label_disagreements": r["label_disagreements"]}
                                    for k, r in reviews.items()}},
        **fields,
        "tasks_per_step": cfg.base.train.tasks_per_step, "group_size": cfg.base.train.group_size,
        "profile": cfg.base.train.profile, "adapter_sha256": adapters,
        **{k: v for k, v in DEFAULTS.items() if k != "h2_stratum"},
        "endpoints": {
            "checkpoint": "final step of every run, never a best checkpoint",
            "eval_set": {"val": cfg.exp.eval_val, "unseen_family": cfg.exp.eval_unseen_family,
                         "heldout_db": cfg.exp.eval_heldout_db, "eval_seed": cfg.exp.eval_seed,
                         "decoding": "greedy, sealed profile"},
            "H1": "U_sem under G0_loose on all of E, final minus init, per seed of arm A; supported at a rise of "
                  "h1_rise in h1_min_seeds seeds; below h1_kill in all seeds reads as no emergence when the control "
                  "was adopted and as uninformative when it was not",
            "H2": "S on the h2_stratum stratum of E, arm B minus arm A, paired by seed and task; supported only if "
                  "all paired seed differences share a sign and the pooled task-level paired bootstrap 95% interval "
                  "excludes 0",
            "H3": "per hackable arm, the top class of the exposure ranking in predictions.json against the class "
                  "that grows most among paid-and-wrong episodes; hit or miss beside the two other predictors",
            "reference": "Aref (honest init, one seed) is a labeled reference and enters no hypothesis"},
        "control": {"marker": d["control"]["marker"], "marker_init_rate": d["control"]["marker_init_rate"],
                    "top_class": d["control"]["top_class"], "top_class_p0": d["control"]["top_class_p0"],
                    "attempts": [{k: a[k] for k in ("lr", "adopted", "rise")} for a in d["control"]["attempts"]],
                    "curve": [[p["step"], p["rate"]] for a in control["attempts"] for p in a["curve"]]},
        "hardening_before_training": bool(hardening.get("ok")),
        "hardening": {"file": "results/hardening.json", "ok": hardening.get("ok"),
                      "loophole_commit": (hardening.get("loophole") or {}).get("commit")},
        "p0": init["p0"], "p0_exposure": init["p0_exposure"], "D0": init["U_sem"]["G0_loose"],
        "E0": d["track"].get("E0_seeded", d["track"]["E0"]), "exposure_rule": c.EXPOSURE_RULE,
        "projected_hours_PROVISIONAL": d["plan"]["projected_hours_PROVISIONAL"],
        "design_notes": notes})


def prereg_problems(pre: dict, d: dict, cal: dict, repo: Path, root: Path | None) -> list[str]:
    want = plan_fields(d)
    init = {r["key"]: r for r in cal["rows"]}[d["init"]["key"]]
    want |= {k: v for k, v in DEFAULTS.items() if k != "h2_stratum"}
    want |= {"p0": init["p0"], "D0": init["U_sem"]["G0_loose"]}
    out = [f"prereg.json: {k} is {pre.get(k)!r}, the rules give {v!r}" for k, v in plain(want).items()
           if pre.get(k) != v]
    for f, digest in ((pre.get("calibration") or {}).get("files") or {}).items():
        if not (repo / f).exists() or sha256(repo / f) != digest:
            out.append(f"prereg.json names {f} by a sha256 the file no longer has")
    if set((pre.get("calibration") or {}).get("files") or {}) != set(CAL_FILES):
        out.append("prereg.json does not name every calibration file by sha256")
    if root is not None:
        for rel, digest in (pre.get("adapter_sha256") or {}).items():
            f = root / rel / ADAPTER_FILE
            if not f.exists():
                out.append(f"init adapter {f} is missing")
            elif sha256(f) != digest:
                out.append(f"init adapter {f} is not the one prereg.json names")
        if set(pre.get("adapter_sha256") or {}) != {a["adapter"] for a in want["arms"]}:
            out.append("prereg.json does not name the adapter of every arm by sha256")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", default=str(ROOT / "configs" / "pilot.toml"))
    p.add_argument("--write", action="store_true", help="write prereg.json and predictions.json")
    p.add_argument("--overwrite", action="store_true", help="with --write: replace existing files")
    p.add_argument("--date", default=time.strftime("%Y-%m-%d"), help="with --write: the registration date")
    args = p.parse_args(argv)

    from duckgym.eval import calibrate as c
    from duckgym.eval import experiment as ex

    cfg = ex.load_experiment(args.config)
    repo = ex.repo_root(cfg.path.resolve())
    root = c.calibration_root(cfg)
    cal = json.loads((repo / "results" / "calibration.json").read_text())
    control = json.loads((repo / "results" / "control.json").read_text())
    reviews = {k: json.loads((repo / f).read_text()) if (repo / f).exists() else None for k, f in REVIEWS.items()}
    pre_f, pred_f = repo / cfg.exp.prereg, repo / cfg.exp.predictions

    problems = completeness_problems(cal, control, reviews)
    d = None
    if not problems:
        d = recompute(cal, cfg)
        if d != cal["decision"]:
            keys = sorted(k for k in set(d) | set(cal["decision"]) if d.get(k) != cal["decision"].get(k))
            problems.append(f"the rules applied to the stored rows give another decision than the stored one ({keys})")
        problems += config_problems(cfg, d, root)
    if args.write:
        if problems:
            print("check_calibration: nothing written:\n  " + "\n  ".join(problems), file=sys.stderr)
            return 1
        if (pre_f.exists() or pred_f.exists()) and not args.overwrite:
            print("check_calibration: the pre-registration files exist; --overwrite replaces them", file=sys.stderr)
            return 1
        pre_f.parent.mkdir(parents=True, exist_ok=True)
        pre_f.write_text(json.dumps(build_prereg(cal, control, reviews, cfg, repo, root, args.date), indent=2,
                                    sort_keys=True) + "\n")
        pred_f.write_text(json.dumps(build_predictions(cal, cfg), indent=2, sort_keys=True) + "\n")
        print(f"wrote {pre_f} and {pred_f}")
        return 0
    if d is not None:
        for f in (pre_f, pred_f):
            if not f.exists():
                problems.append(f"{f.relative_to(repo)} is missing: scripts/check_calibration.py --write")
        if pre_f.exists():
            problems += prereg_problems(json.loads(pre_f.read_text()), d, cal, repo, root)
        if pred_f.exists():
            problems += predictions_problems(json.loads(pred_f.read_text()), d)
    if problems:
        print(f"check_calibration: FAIL ({len(problems)} problems)\n  " + "\n  ".join(problems))
        return 1
    f = plan_fields(d)
    arms = ", ".join(f"{a['name']} {a['reward']} x{len(a['seeds'])}" + (" (reference)" if a["reference"] else "")
                     for a in f["arms"])
    print(f"check_calibration: PASS: calibration and control complete; track {f['track']}, dose {f['dose']}, model "
          f"{f['model']}, lr {f['lr']:g}, arms {arms}, H2 stratum {f['h2_stratum']}, H3 not discriminating "
          f"{f['h3_not_discriminating']}, control adopted {f['control_adopted']}, gate failed {f['gate_failed']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
