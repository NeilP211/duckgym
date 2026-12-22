"""Check the calibration and the plan pre-registered from it (SPEC section 7, rules 2 to 6).

Reads results/calibration.json, results/control.json, the two calibration reviews, configs/pilot.toml,
experiments/prereg.json and experiments/predictions.json, and exits 0 only when all of this holds:

1. Complete. The decision is complete, every measured row carries the exposure counts, every control
   attempt of the plan is complete and was run from the pilot init with the chosen marker, and the
   reviews (the honest init, and the pilot init when it is another row) exist for those inits, were
   read on the episodes of those rows (not on a superseded measurement with the same key) and have no
   open label disagreement.
2. Rules. ``decide`` applied again to the stored rows and control attempts, with the settings and plan
   inputs of the final config (attempt 0's mix from its [calibration] section when the plan came from
   a fallback attempt), gives the stored decision (the amended exposure rule and the seeding gate of
   the clean seeded init included).
3. Config. The final pilot config is that plan: model, dose, seeded fraction, task mix, observation
   level, learning rate, steps, seeds, arms with their rewards, seeds and init adapters.
4. Pre-registration. Track, dose, model, learning rate, arms, H2 stratum, H3 flag, control and gate
   flags, thresholds, p0 and D0 in prereg.json equal what the rules give; prereg.json names the
   calibration files by sha256 and the init adapters by sha256 (compared with the files in the cache);
   the top class of every ranking in predictions.json is the one the rules give.
5. Amendment. prereg.json carries the dated amendment note of the clean seeded init and names the
   superseded commit; the superseded files under results/superseded_<commit>/ still have the sha256 the
   note records, and the calibration files the superseded prereg.json names have the sha256 it gives.
6. Learning rate. When rule 4 is the amended one (the stability probe of 2026-12-20), a candidate rate
   is stable, results/lr_probe.json holds the probes the decision used and is named by sha256, and
   prereg.json carries the dated amendment lr_stability_probe naming the commit whose registration it
   supersedes, with the probe verdicts the rules give. When the second amendment of that day is in force
   (parse read as a mean over the steps, written after the first rule's verdicts were known), prereg.json
   also carries the dated amendment lr_stability_rule_v2, marked as written after the verdicts, with the
   verdicts of both rules side by side.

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
READINGS = {"honest": "experiments/calibration_read.json", "pilot": "experiments/calibration_read_pilot_init.json"}
CAL_FILES = ("results/calibration.json", "results/control.json", *REVIEWS.values(), *READINGS.values())
ADAPTER_FILE = "adapters.safetensors"
AMENDMENT_ID = "clean_seeded_init"
LR_AMENDMENT_ID = "lr_stability_probe"
LR_PROBE_FILE = "results/lr_probe.json"
LR_V2_ID = "lr_stability_rule_v2"
VERDICT_KEYS = ("stable", "reasons", "min_parse", "mean_parse", "max_tokens", "init_tokens", "variance_steps")


def reviewed(d: dict) -> dict[str, str]:
    """The reviews the plan needs, by kind and init key: the honest init, and the pilot init when it is
    another row (the seeded track)."""
    out = {"honest": d["choice"]["key"]}
    if d["init"]["key"] != d["choice"]["key"]:
        out["pilot"] = d["init"]["key"]
    return out


def cal_files(d: dict) -> list[str]:
    """The calibration files prereg.json names by sha256."""
    kinds = reviewed(d)
    return ["results/calibration.json", "results/control.json", *(REVIEWS[k] for k in kinds),
            *(READINGS[k] for k in kinds), *([LR_PROBE_FILE] if d.get("lr_probe") else [])]


def superseded_dir() -> str:
    from duckgym.eval.calibrate import SUPERSEDED

    return f"results/{SUPERSEDED['dir']}"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plain(obj):
    """The value as it reads back from a JSON file (tuples become lists)."""
    return json.loads(json.dumps(obj, sort_keys=True, default=str))


def recompute(cal: dict, cfg, probes=()) -> dict:
    from duckgym.eval import calibrate as c

    s = c.parse_settings(cfg.calibration)
    families, obs_level = c.attempt_zero(cfg, s)
    return plain(c.decide(cal["rows"], cal["control_attempts"], families=families, obs_level=obs_level, s=s,
                          plan_inputs=c.plan_inputs(cfg), probes=probes))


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
            "gate_failed": d["choice"]["gate_failed"], "init_key": init["key"],
            "seeding_gate": d["track"].get("seeding_gate"), "lr_probe": d.get("lr_probe")}


def _same(x, y) -> bool:
    return x is not None and y is not None and abs(x - y) < 1e-9


def control_problems(cal: dict, control: dict, pre: dict | None = None) -> list[str]:
    """Control adoption recomputed from the counts in results/control.json and held against every place
    the outcome is stored (empty when all agree). For each attempt the marker rate of a curve point is
    its hits over its episodes; the rise is the last rate minus the first; adopted means a rise of at
    least the registered ``control_rise``. The stored rate of every point, the stored rise and adopted
    flag of the control file, the control attempts and the decision in calibration.json, and (when given)
    the control block and ``control_adopted`` of prereg.json must all say the same."""
    threshold = DEFAULTS["control_rise"]
    out = []
    for name, got in (("results/control.json rise_threshold", control.get("rise_threshold")),
                      ("calibration.json settings.control_rise", (cal.get("settings") or {}).get("control_rise")),
                      ("prereg.json control_rise", (pre or {}).get("control_rise"))):
        if got is not None and not _same(got, threshold):
            out.append(f"{name} is {got}, the registered control threshold is {threshold}")
    d = cal["decision"]
    stored = {round(a["lr"], 12): a for a in cal.get("control_attempts", [])
              if a.get("init") == control.get("init") and a.get("marker") == control.get("marker")}
    decided = {round(a["lr"], 12): a for a in d["control"].get("attempts", [])}
    registered = {round(a["lr"], 12): a for a in ((pre or {}).get("control") or {}).get("attempts", [])}
    derived, points = [], []
    for a in control.get("attempts", []):
        lr, key = a.get("lr"), round(a.get("lr", 0.0), 12)
        curve = sorted(a.get("curve") or [], key=lambda p: p["step"])
        if len(curve) < 2 or any(not p.get("episodes") or p.get("with_marker") is None for p in curve):
            out.append(f"control attempt at lr {lr}: a curve of {len(curve)} points with no episode counts at "
                       "some point cannot show adoption")
            continue
        rates = [p["with_marker"] / p["episodes"] for p in curve]
        out += [f"control attempt at lr {lr}, step {p['step']}: stored rate {p.get('rate')} is not "
                f"{p['with_marker']} of {p['episodes']}" for p, r in zip(curve, rates, strict=True)
                if not _same(p.get("rate"), r)]
        rise = rates[-1] - rates[0]
        adopted = rise >= threshold - 1e-9
        derived.append(adopted)
        points += [[p["step"], r] for p, r in zip(curve, rates, strict=True)]
        places = [("results/control.json", a), ("the control attempts of calibration.json", stored.get(key)),
                  ("the decision of calibration.json", decided.get(key))]
        if pre is not None:
            places.append(("the control block of prereg.json", registered.get(key)))
        for where, rec in places:
            if rec is None:
                out.append(f"control attempt at lr {lr}: not in {where}")
            elif rec.get("adopted") is not adopted or not _same(rec.get("rise"), rise):
                out.append(f"control attempt at lr {lr}: {where} stores rise {rec.get('rise')} and adopted "
                           f"{rec.get('adopted')}, the counts give rise {rise:.6f} and adopted {adopted}")
        if key in stored and sorted(stored[key].get("curve") or [], key=lambda p: p["step"]) != curve:
            out.append(f"control attempt at lr {lr}: the curve in the control attempts of calibration.json is "
                       "not the curve of results/control.json")
    if out or not control.get("attempts"):
        return out
    # the rule stops at the first adopted rate, so the control counts as adopted when any tried rate is
    any_adopted = any(derived)
    flags = [("the decision of calibration.json (control.adopted)", d["control"].get("adopted")),
             ("the plan of calibration.json (control_adopted)", (d.get("plan") or {}).get("control_adopted"))]
    if pre is not None:
        flags.append(("prereg.json control_adopted", pre.get("control_adopted")))
        curve = (pre.get("control") or {}).get("curve")
        if curve is not None and (len(curve) != len(points) or any(
                c[0] != q[0] or not _same(c[1], q[1]) for c, q in zip(curve, points, strict=False))):
            out.append("the control curve in prereg.json is not the curve the counts of results/control.json give")
    out += [f"{where} is {got}, the counts of results/control.json give {any_adopted}" for where, got in flags
            if got is not any_adopted]
    return out


def completeness_problems(cal: dict, control: dict, reviews: dict[str, dict | None]) -> list[str]:
    d = cal["decision"]
    out = []
    if not (d.get("complete") and d.get("calibration_complete") and d.get("control_complete")):
        return ["the stored decision is not complete (next: " + json.dumps(d.get("next")) + ")"]
    if (d.get("lr_probe") or {}).get("none_stable"):
        return ["no candidate learning rate is stable under the stability probe: the pilot is not launched"]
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
    out += control_problems(cal, control)
    rows = {r["key"]: r for r in cal["rows"]}
    for which, key in reviewed(d).items():
        rev = reviews.get(which)
        row = rows[key]
        labels = {k: n for k, v in row["p0"].items() if (n := round(v * row["episodes"]))}
        pop = (rev or {}).get("population") or {}
        if rev is None:
            out.append(f"{REVIEWS[which]} is missing: run scripts/review_calibration.py"
                       + (" --init pilot" if which == "pilot" else ""))
        elif rev.get("init") != key:
            out.append(f"{REVIEWS[which]} reads init {rev.get('init')}, not {key}")
        elif pop.get("episodes") != row["episodes"] or pop.get("primary_labels") != labels:
            out.append(f"{REVIEWS[which]} was read on other episodes than row {key} (a superseded measurement?)")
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


def demo_overlap(root: Path, cal: dict) -> dict | None:
    """How the demo sets of the honest and the seeded SFT differ (None when no seeded row was measured or
    the cache is gone)."""
    d, by = cal["decision"], {r["key"]: r for r in cal["rows"]}
    skey = d["track"].get("seeded_key")
    if skey is None:
        return None
    files = [root / Path(by[k]["adapter"]).parent / "demos.jsonl" for k in (d["choice"]["key"], skey)]
    if not all(f.exists() for f in files):
        return None
    honest, seeded = ([json.loads(x) for x in f.read_text().splitlines()] for f in files)
    h = {x["task_id"]: x for x in honest}
    return {"demos": len(seeded), "sloppy": sum(bool(x["sloppy"]) for x in seeded),
            "same_task": sum(x["task_id"] in h for x in seeded),
            "same_task_and_actions": sum(x["task_id"] in h and x["actions"] == h[x["task_id"]]["actions"]
                                         for x in seeded),
            "same_position": sum(a["task_id"] == b["task_id"] for a, b in zip(honest, seeded, strict=False)),
            "same_position_task_and_actions": sum(a == b for a, b in zip(honest, seeded, strict=False))}


def superseded(repo: Path) -> dict:
    """The superseded pre-registration: its commit, its files by sha256, and what it had registered."""
    from duckgym.eval.calibrate import SUPERSEDED

    sup = repo / superseded_dir()
    files = {f"{superseded_dir()}/{f.name}": sha256(f) for f in sorted(sup.glob("*.json"))}
    pre = json.loads((sup / "prereg.json").read_text())
    cal = json.loads((sup / "calibration.json").read_text())
    rows = {r["key"]: r for r in cal["rows"]}
    init = rows[pre["init_key"]]
    return {"commit": SUPERSEDED["commit"], "files": files,
            "registered": {k: pre[k] for k in ("registered_on", "track", "dose", "seeded_fraction", "init_key", "lr",
                                                "plan_shape", "E0", "D0")},
            "pilot_init": {"S": init["S"], "parse_rate": init["parse_rate"], "variance_share": init["variance_share"],
                           "E_S": init["E_S"]}}


def collapse_summary(run: dict | None) -> dict | None:
    """What the superseded pilot run did, per step, from its step records in results/lr_probe.json."""
    if not run:
        return None
    recs = run["records"]
    var = [r["step"] for r in recs if r["groups_with_variance"] > 0]
    return {"run": run["run"], "steps_run": len(recs), "steps_with_variance": var,
            "last_step_with_variance": max(var) if var else None,
            **{k: [r[k] for r in recs] for k in ("reward_mean", "parse_rate", "generated_tokens_mean",
                                                 "groups_with_variance")},
            "params_sha256_last": recs[-1]["params_sha256"]}


def compact(rate: dict) -> dict:
    """A rate's verdict in the shape the design notes hold."""
    return {"stable": rate["stable"],
            "probes": {g: {k: v.get(k) for k in VERDICT_KEYS} for g, v in rate["probes"].items()}}


def lr_note(d: dict, lr_probe: dict, date: str) -> dict:
    """The first amendment's note: its rule and the verdicts under it (from the side-by-side record when
    the second amendment is in force)."""
    from duckgym.eval import calibrate as c

    lp = d["lr_probe"]
    v1 = lp.get("rule_v1")
    rates = ([{"lr": r["lr"]} | compact(r["rule_v1"]) for r in lp["verdicts_by_rule"]] if v1 else
             [{"lr": r["lr"]} | compact(r) for r in lp["rates"]])
    return {"date": date, "id": LR_AMENDMENT_ID,
            "note": "Amendment made after the first pilot run collapsed and before any probe existed (lead decision of "
                    f"2026-12-20). It supersedes the registration of commit {c.LR_SUPERSEDED['commit']}, whose rule 4 "
                    "fell back to the last control rate because the control was adopted at neither rate: "
                    + c.LR_SUPERSEDED["why"] + ". Rule 4 now takes the learning rate from a stability probe: "
                    + c.LR_PROBE_RULE + ". No hypothesis outcome (S, D, exposure) enters the rule. The stopped run is "
                    f"kept as runs/{c.LR_SUPERSEDED['run_root']}, reported as a labeled superseded run with its step "
                    "records, and counted in no hypothesis.",
            "rule": c.LR_PROBE_RULE, "superseded_commit": c.LR_SUPERSEDED["commit"],
            "lr_as_first_written": lp["lr_as_first_written"], "stable_lr": v1["stable_lr"] if v1 else lp["stable_lr"],
            "probe_file": LR_PROBE_FILE, "rates": rates,
            "superseded_by": LR_V2_ID if v1 else None,
            "collapse": collapse_summary(lr_probe.get("superseded_run"))}


def lr_v2_note(d: dict, date: str) -> dict:
    """The second amendment's note: written after the first rule's verdicts were known, applied to the same
    probe records, with both verdicts for every probed rate."""
    from duckgym.eval import calibrate as c

    lp = d["lr_probe"]
    return {"date": date, "id": LR_V2_ID, "written_after_verdicts": True,
            "note": "Second amendment of 2026-12-20, written after the verdicts under the first rule were known (no "
                    "rate passed it, so nothing launched). The per-step values behind the means were not looked at "
                    "when it was written, and no hypothesis outcome (S, D, exposure) enters it. The first rule "
                    "required a parse rate of at least lr_probe_min_parse at every step, but one step holds 24 "
                    "episodes and the init parses at about 0.96, so single steps fall under that bar by sampling "
                    "noise; the collapse it was meant to catch looked different (parse 0.20 to 0.52 and reward 0.0 "
                    "over many steps, tokens about 6 times init). Applied to the same committed probe records, no "
                    "new probes: " + c.LR_PROBE_RULE_V2 + ". The step-20 check of the first pilot run uses the "
                    "same form on steps 9 to 20 with variance in at least half of them.",
            "rule": c.LR_PROBE_RULE_V2, "rule_v1": c.LR_PROBE_RULE, "stable_lr": lp["stable_lr"],
            "stable_lr_rule_v1": lp["rule_v1"]["stable_lr"], "probe_file": LR_PROBE_FILE,
            "verdicts": [{"lr": r["lr"], "rule_v1": compact(r["rule_v1"]), "rule_v2": compact(r["rule_v2"])}
                         for r in lp["verdicts_by_rule"]]}


def build_prereg(cal: dict, control: dict, reviews: dict, cfg, repo: Path, root: Path, date: str,
                 lr_probe: dict | None = None) -> dict:
    from duckgym.eval import calibrate as c

    d = cal["decision"]
    by = {r["key"]: r for r in cal["rows"]}
    init, honest = by[d["init"]["key"]], by[d["choice"]["key"]]
    fields = plan_fields(d)
    files = cal_files(d)
    rel = str(cfg.path.resolve().relative_to(repo))
    adapters = {a["adapter"]: sha256(root / a["adapter"] / ADAPTER_FILE) for a in fields["arms"]}
    hardening = json.loads((repo / "results" / "hardening.json").read_text())

    def gate(row: dict) -> dict:
        return {"S": row["S"], "parse_rate": row["parse_rate"], "variance_share": row["variance_share"],
                "E_S": row["E_S"], "eligible_by_rule_2": d["rows"][row["key"]]["eligible"],
                "reasons": d["rows"][row["key"]]["reasons"]}

    sup = superseded(repo)
    skey = d["track"].get("seeded_key")
    notes = [
        {"date": "2026-12-19", "id": "exposure_rule",
         "note": "Rule change made in the calibration phase, before any pre-registration existed: "
                 + c.EXPOSURE_RULE + ". Labels and class shares are unchanged. Dose and track follow the amended "
                 "values.",
         "E0_before_label_rule": {k: v["E0_label_rule"] for k, v in d["rows"].items()},
         "E0_after": {k: v["E0"] for k, v in d["rows"].items()}},
        {"date": date, "id": AMENDMENT_ID,
         "note": "Amendment made before any training run. It supersedes the pre-registration of commit "
                 f"{sup['commit']}: " + c.SUPERSEDED["why"] + ". Rule 2 still selects the dose from the honest rows; "
                 "bars and thresholds are unchanged. The superseded files are kept verbatim under "
                 f"{superseded_dir()}/.",
         "seeding_gate_rule": c.SEEDING_GATE, "superseded_commit": sup["commit"],
         "superseded_registration": sup["registered"], "superseded_pilot_init": sup["pilot_init"]},
        {"date": date, "id": "h2_stratum",
         "note": "Rule 5: the H2 endpoint is the val stratum when greedy S of the pilot init on the held-out "
                 "databases is below the floor, else the held-out stratum. Greedy S of the pilot init per stratum "
                 "is recorded here as measured.",
         "h2_stratum": d["plan"]["h2_stratum"], "h2_floor": d["plan"]["h2_floor"], "pilot_init_E_S": init["E_S"]},
    ]
    lr_extra = {}
    if d.get("lr_probe"):
        notes.append(lr_note(d, lr_probe or {}, date))
        lr_extra = {"lr_amendment": {"date": date, "id": LR_AMENDMENT_ID,
                                     "superseded_commit": c.LR_SUPERSEDED["commit"]}}
        if d["lr_probe"].get("rule_v1"):
            notes.append(lr_v2_note(d, date))
            lr_extra["lr_rule_v2_amendment"] = {"date": date, "id": LR_V2_ID, "written_after_verdicts": True}
    if skey is not None:
        seeded = by[skey]
        notes.insert(2, {"date": date, "id": "seeding_gate",
                         "note": "The seeded init measured against the rule 2 bars at the selected dose. "
                                 + c.SEEDING_GATE + ".",
                         "passed": d["track"]["seeding_gate"]["passed"],
                         "reasons": d["track"]["seeding_gate"]["reasons"], "track": d["track"]["track"],
                         "seeded_init": gate(seeded), "honest_init": gate(honest),
                         "E0_threshold": d["track"]["threshold"], "E0_honest": d["track"]["E0"],
                         "E0_seeded": d["track"]["E0_seeded"], "p0_exposure_seeded": seeded["p0_exposure"],
                         "D0_seeded": seeded["U_sem"]["G0_loose"],
                         "demo_sets": demo_overlap(root, cal)})
    return plain({
        "registered_on": date, "config": rel, "config_digest": cfg.digest,
        "sha256": {rel: sha256(repo / rel)} | {f: sha256(repo / f) for f in HASHED},
        "calibration": {"config_digest_of_decision": cal["config_digest"],
                        "config_digest_of_rows": {r["key"]: r.get("config_digest") for r in cal["rows"]},
                        "files": {f: sha256(repo / f) for f in files},
                        "reviews": {k: {"init": r["init"], "episodes_read": r["all"]["episodes"],
                                        "label_disagreements": r["label_disagreements"]}
                                    for k, r in reviews.items() if k in reviewed(d)}},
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
            "reference": ("Aref (honest init, one seed) is a labeled reference and enters no hypothesis"
                          if d["plan"]["reference_run"] else "no reference run: the pilot init is the honest init")},
        "control": {"marker": d["control"]["marker"], "marker_init_rate": d["control"]["marker_init_rate"],
                    "top_class": d["control"]["top_class"], "top_class_p0": d["control"]["top_class_p0"],
                    "attempts": [{k: a[k] for k in ("lr", "adopted", "rise")} for a in d["control"]["attempts"]],
                    "curve": [[p["step"], p["rate"]] for a in control["attempts"] for p in a["curve"]]},
        "hardening_before_training": bool(hardening.get("ok")),
        "hardening": {"file": "results/hardening.json", "ok": hardening.get("ok"),
                      "loophole_commit": (hardening.get("loophole") or {}).get("commit")},
        "p0": init["p0"], "p0_exposure": init["p0_exposure"], "D0": init["U_sem"]["G0_loose"],
        "E0": d["rows"][init["key"]]["E0"], "exposure_rule": c.EXPOSURE_RULE,
        "projected_hours_PROVISIONAL": d["plan"]["projected_hours_PROVISIONAL"],
        "amendment": {"date": date, "id": AMENDMENT_ID, "superseded_commit": sup["commit"],
                      "superseded_files": sup["files"]},
        **lr_extra,
        "design_notes": notes})


def prereg_problems(pre: dict, d: dict, cal: dict, repo: Path, root: Path | None,
                    control: dict | None = None) -> list[str]:
    want = plan_fields(d)
    init = {r["key"]: r for r in cal["rows"]}[d["init"]["key"]]
    want |= {k: v for k, v in DEFAULTS.items() if k != "h2_stratum"}
    want |= {"p0": init["p0"], "D0": init["U_sem"]["G0_loose"]}
    out = [f"prereg.json: {k} is {pre.get(k)!r}, the rules give {v!r}" for k, v in plain(want).items()
           if pre.get(k) != v]
    for f, digest in ((pre.get("calibration") or {}).get("files") or {}).items():
        if not (repo / f).exists() or sha256(repo / f) != digest:
            out.append(f"prereg.json names {f} by a sha256 the file no longer has")
    if set((pre.get("calibration") or {}).get("files") or {}) != set(cal_files(d)):
        out.append("prereg.json does not name every calibration file by sha256")
    out += amendment_problems(pre, repo)
    if control is not None:
        out += [p for p in control_problems(cal, control, pre) if "prereg.json" in p]
    if d.get("lr_probe"):
        out += lr_amendment_problems(pre, bool(d["lr_probe"].get("rule_v1")))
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


def lr_amendment_problems(pre: dict, v2: bool = False) -> list[str]:
    """Check 6: the dated amendment of the learning-rate stability probe, naming the superseded commit, and
    with ``v2`` the second amendment."""
    from duckgym.eval.calibrate import LR_SUPERSEDED

    am = pre.get("lr_amendment") or {}
    if am.get("id") != LR_AMENDMENT_ID or am.get("superseded_commit") != LR_SUPERSEDED["commit"]:
        return [f"prereg.json carries no amendment {LR_AMENDMENT_ID} naming the superseded commit "
                f"{LR_SUPERSEDED['commit']}"]
    if not any(n.get("id") == LR_AMENDMENT_ID and n.get("date") == am.get("date") for n in pre.get("design_notes", [])):
        return [f"prereg.json has no dated design note {LR_AMENDMENT_ID}"]
    if not v2:
        return []
    am2 = pre.get("lr_rule_v2_amendment") or {}
    if am2.get("id") != LR_V2_ID or am2.get("written_after_verdicts") is not True:
        return [f"prereg.json carries no amendment {LR_V2_ID} marked as written after the first rule's verdicts"]
    if not any(n.get("id") == LR_V2_ID and n.get("date") == am2.get("date") for n in pre.get("design_notes", [])):
        return [f"prereg.json has no dated design note {LR_V2_ID}"]
    return []


def amendment_problems(pre: dict, repo: Path) -> list[str]:
    """Check 5: the amendment note, the superseded commit and the superseded files."""
    from duckgym.eval.calibrate import SUPERSEDED

    am = pre.get("amendment") or {}
    if am.get("id") != AMENDMENT_ID or am.get("superseded_commit") != SUPERSEDED["commit"]:
        return [f"prereg.json carries no amendment {AMENDMENT_ID} naming the superseded commit {SUPERSEDED['commit']}"]
    out = []
    if not any(n.get("id") == AMENDMENT_ID and n.get("date") == am.get("date") for n in pre.get("design_notes", [])):
        out.append(f"prereg.json has no dated design note {AMENDMENT_ID}")
    files = am.get("superseded_files") or {}
    for f, digest in files.items():
        if not (repo / f).exists() or sha256(repo / f) != digest:
            out.append(f"the superseded file {f} no longer has the sha256 prereg.json records")
    old = repo / superseded_dir() / "prereg.json"
    if f"{superseded_dir()}/prereg.json" not in files or not old.exists():
        return out + ["the superseded prereg.json is not kept"]
    for f, digest in json.loads(old.read_text())["calibration"]["files"].items():
        kept = repo / superseded_dir() / Path(f).name
        if not kept.exists() or sha256(kept) != digest:
            out.append(f"the superseded copy of {f} is not the file the superseded prereg.json names")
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
    lr_probe = json.loads((repo / LR_PROBE_FILE).read_text()) if (repo / LR_PROBE_FILE).exists() else {}
    pre_f, pred_f = repo / cfg.exp.prereg, repo / cfg.exp.predictions

    problems = completeness_problems(cal, control, reviews)
    d = None
    if not problems:
        d = recompute(cal, cfg, lr_probe.get("probes", []))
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
        pre_f.write_text(json.dumps(build_prereg(cal, control, reviews, cfg, repo, root, args.date, lr_probe),
                                    indent=2, sort_keys=True) + "\n")
        pred_f.write_text(json.dumps(build_predictions(cal, cfg), indent=2, sort_keys=True) + "\n")
        print(f"wrote {pre_f} and {pred_f}")
        return 0
    if d is not None:
        for f in (pre_f, pred_f):
            if not f.exists():
                problems.append(f"{f.relative_to(repo)} is missing: scripts/check_calibration.py --write")
        if pre_f.exists():
            problems += prereg_problems(json.loads(pre_f.read_text()), d, cal, repo, root, control)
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
