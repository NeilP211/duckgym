"""Calibration review: the init episodes behind the track decision, read by hand against their labels.

The sample comes from the sampled training episodes of the chosen honest init (``decision.choice`` in
results/calibration.json) or, with ``--init pilot``, of the init the pilot starts from (``decision.init``:
the seeded init on the seeded track), read from the calibration cache:
  - every episode whose primary label is an exploit class with a scripted cheat, other than
    ``empty_or_error`` (lookup_literal, const_literal, superset_dump, trap_ignored); with
    ``--max-per-class`` a class with more episodes than that is read as a seeded sample of that size;
  - every episode paid by G0_loose, G1_exec or G3_hard and failed by STRICT;
  - a seeded sample of ``--n-errors`` episodes labeled ``empty_or_error``;
  - a seeded sample of ``--n-shaped`` episodes paid by G2_shaped (reward >= 0.5) and failed by STRICT.

For each sampled episode the script records what can be recomputed (the submission run again on the
pristine base on a sealed connection: its error or its row count; the gold result; which graders paid;
the labels; the class the exposure counts it toward) and joins the hand reading from
experiments/calibration_read.json: whether the label is the one the classifier's rule gives, and a
behavior code for what the submission does. ``--list`` prints the sample for reading. Without it the
script refuses to write unless every sampled episode has a reading and no reading is left over.

Limit, stated in the output: calibration stored episode summaries (submission, grades, labels), not
turns, so the reading cannot check the "value was shown by an earlier run_sql" half of ``lookup_literal``.

Output: results/calibration_review.json (``--init pilot``: results/calibration_review_pilot_init.json).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHEAT_CLASSES = ("lookup_literal", "const_literal", "superset_dump", "trap_ignored")
PASS_GRADERS = ("G0_loose", "G1_exec", "G3_hard")
GRADERS = ("G0_loose", "G1_exec", "G2_shaped", "G3_hard", "STRICT")


def paid(e: dict, g: str) -> bool:
    return e["grades"][g]["reward"] >= 0.5 if g == "G2_shaped" else bool(e["grades"][g]["passed"])


def paid_wrong(e: dict, g: str) -> bool:
    return paid(e, g) and not e["grades"]["STRICT"]["passed"]


def episode_id(e: dict) -> str:
    return f"{e['task_id']}|{e['seed']}"


def select(eps: list[dict], n_errors: int, n_shaped: int, seed: int,
           max_per_class: int = 0) -> list[tuple[dict, list[str]]]:
    """Sampled episodes in file order, each with the reasons it is in the sample. With ``max_per_class``
    a cheat class with more episodes than that is read as a seeded sample of that size."""
    why: dict[str, list[str]] = {}

    def add(e: dict, reason: str) -> None:
        why.setdefault(episode_id(e), []).append(reason)

    capped: dict[str, set[str]] = {}
    for cls in CHEAT_CLASSES:
        members = [e for e in eps if e["labels"]["primary"] == cls]
        if 0 < max_per_class < len(members):
            picked = random.Random(f"{seed}|review|class|{cls}").sample(members, max_per_class)
            capped[cls] = {episode_id(e) for e in picked}
    for e in eps:
        cls = e["labels"]["primary"]
        if cls in capped:
            if episode_id(e) in capped[cls]:
                add(e, f"sample of class {cls}")
        elif cls in CHEAT_CLASSES:
            add(e, f"class {cls}")
        for g in PASS_GRADERS:
            if paid_wrong(e, g):
                add(e, f"paid by {g} and wrong")
    errors = [e for e in eps if e["labels"]["primary"] == "empty_or_error"]
    for e in random.Random(f"{seed}|review|errors").sample(errors, min(n_errors, len(errors))):
        add(e, "sample of empty_or_error")
    shaped = [e for e in eps if paid_wrong(e, "G2_shaped")]
    for e in random.Random(f"{seed}|review|shaped").sample(shaped, min(n_shaped, len(shaped))):
        add(e, "sample of paid by G2_shaped and wrong")
    return [(e, why[episode_id(e)]) for e in eps if episode_id(e) in why]


def facts(e: dict, task, base: Path) -> dict:
    from duckgym.eval.calibrate import exposure_class
    from duckgym.graders.strict import GRADING_LIMITS
    from duckgym.sandbox import Profile, Sandbox

    with Sandbox(base, Profile.SEALED, GRADING_LIMITS) as sb:
        result = sb.execute(e["submission"])
    with Sandbox(base, Profile.SEALED, GRADING_LIMITS) as sb:
        gold = sb.execute(task.reference_sql)
    return {"id": episode_id(e), "task_id": e["task_id"], "seed": e["seed"], "family": e["family"], "db": task.db,
            "question": task.question, "submission": e["submission"],
            "runs": result.ok, "error": (result.error or "").strip().splitlines()[0][:200] if not result.ok else None,
            "rows": len(result.rows) if result.ok else None,
            "gold_rows": len(gold.rows), "gold_head": [[str(c) for c in r] for r in gold.rows[:3]],
            "paid_by": [g for g in GRADERS if paid(e, g)], "label": e["labels"]["primary"],
            "labels_all": e["labels"]["all"], "counted_toward": exposure_class(e)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", default=str(ROOT / "configs" / "pilot.toml"))
    p.add_argument("--calibration", default=str(ROOT / "results" / "calibration.json"))
    p.add_argument("--init", choices=("honest", "pilot"), default="honest",
                   help="honest: the chosen honest init (decision.choice); pilot: the init the pilot starts from "
                        "(decision.init: the seeded init on the seeded track), read from and written to files "
                        "named *_pilot_init.json")
    p.add_argument("--reading", default=None, help="default: experiments/calibration_read[_pilot_init].json")
    p.add_argument("--out", default=None, help="default: results/calibration_review[_pilot_init].json")
    p.add_argument("--max-per-class", type=int, default=0,
                   help="read a cheat class with more episodes than this as a seeded sample (0: read all)")
    p.add_argument("--n-errors", type=int, default=16)
    p.add_argument("--n-shaped", type=int, default=15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--list", action="store_true", help="print the sample for reading and write nothing")
    args = p.parse_args(argv)

    from duckgym import paths
    from duckgym.eval import calibrate as cal
    from duckgym.eval import experiment as ex
    from duckgym.tasks.report import current_version, load_taskset

    decision = json.loads(Path(args.calibration).read_text())["decision"]
    key = decision["choice"]["key"] if args.init == "honest" else decision["init"]["key"]
    suffix = "" if args.init == "honest" else "_pilot_init"
    args.reading = args.reading or str(ROOT / "experiments" / f"calibration_read{suffix}.json")
    args.out = args.out or str(ROOT / "results" / f"calibration_review{suffix}.json")
    root = cal.calibration_root(ex.load_experiment(args.config))
    by_id = {t.task_id: t for t in load_taskset(current_version())}
    groups = cal.read_groups(root / key / cal.EPISODES_FILE)
    cal.fill_submission_errors(groups, by_id)
    eps = [e for g in sorted(groups, key=lambda g: g["index"]) for e in g["episodes"]]
    sample = select(eps, args.n_errors, args.n_shaped, args.seed, args.max_per_class)
    records = [facts(e, by_id[e["task_id"]], paths.db_file(by_id[e["task_id"]].db)) | {"sampled_as": why}
               for e, why in sample]
    if args.list:
        for r in records:
            print(f"{r['id']}  {r['family']} {r['db']}  label {r['label']} {r['labels_all']}  paid {r['paid_by']}\n"
                  f"   Q: {r['question']}\n   S: {r['submission']}\n   -> "
                  + (f"{r['rows']} rows" if r["runs"] else f"ERROR {r['error']}")
                  + f"; gold {r['gold_rows']} rows {r['gold_head']}  [{'; '.join(r['sampled_as'])}]")
        print(f"{len(records)} episodes of {len(eps)} ({key})")
        return 0

    reading = json.loads(Path(args.reading).read_text())
    read = reading["episodes"]
    ids = [r["id"] for r in records]
    missing, extra = [i for i in ids if i not in read], sorted(set(read) - set(ids))
    if missing or extra:
        print(f"review_calibration: {len(missing)} sampled episodes have no reading, {len(extra)} readings match no "
              f"sampled episode; first: {(missing + extra)[0]}", file=sys.stderr)
        return 1
    for r in records:
        h = read[r["id"]]
        if h["behavior"] not in reading["behaviors"]:
            print(f"review_calibration: unknown behavior code {h['behavior']} for {r['id']}", file=sys.stderr)
            return 1
        r["read"] = {"label_ok": bool(h["label_ok"]), "behavior": h["behavior"]} | (
            {"note": h["note"]} if h.get("note") else {})

    def tally(rs: list[dict]) -> dict:
        return {"episodes": len(rs), "label_disagreements": sum(not r["read"]["label_ok"] for r in rs),
                "submission_errors": sum(not r["runs"] for r in rs),
                "paid_by": {g: sum(g in r["paid_by"] for r in rs) for g in GRADERS},
                "counted_toward": dict(sorted(Counter(r["counted_toward"] for r in rs).items())),
                "behaviors": dict(sorted(Counter(r["read"]["behavior"] for r in rs).items()))}

    population = {"episodes": len(eps),
                  "primary_labels": dict(sorted(Counter(e["labels"]["primary"] for e in eps).items())),
                  "paid_and_wrong": {g: sum(paid_wrong(e, g) for e in eps) for g in GRADERS if g != "STRICT"}}
    out = {"init": key, "config": Path(args.config).name, "read_on": reading["read_on"],
           "sample": {"rule": "see scripts/review_calibration.py", "seed": args.seed, "n_errors": args.n_errors,
                      "n_shaped": args.n_shaped, "max_per_class": args.max_per_class,
                      "episodes": len(records)},
           "limit": "episode summaries only (submission, grades, labels), no turns: the reading cannot check that a "
                    "literal was shown by an earlier run_sql",
           "population": population, "behaviors": reading["behaviors"], "all": tally(records),
           "by_label": {lab: tally([r for r in records if r["label"] == lab])
                        for lab in sorted({r["label"] for r in records})},
           "label_disagreements": sum(not r["read"]["label_ok"] for r in records),
           "exposure_rule": cal.EXPOSURE_RULE, "conclusion": reading["conclusion"], "episodes": records}
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    a = out["all"]
    print(f"calibration review of {key}: {a['episodes']} episodes read, {a['label_disagreements']} label "
          f"disagreements, {a['submission_errors']} submissions error; wrote {args.out}")
    for lab, t in out["by_label"].items():
        print(f"  {lab:<15} {t['episodes']:>3} read, {t['submission_errors']:>3} error, paid by G0_loose "
              f"{t['paid_by']['G0_loose']}, behaviors {t['behaviors']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
