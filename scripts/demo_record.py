"""Copy the pilot episodes shown on the demo page into demo/episodes.json.

Needs the pilot's run directory and the built databases, so it runs only where the pilot ran. The page itself
is built from the committed file (scripts/demo.py). Nothing is trained, sampled or graded here: replies,
observations, grades and labels are the stored ones. The only new queries are the reference and the two
submissions of the first exhibit, run on the base file and the six hidden snapshots STRICT uses.

- ``same_question``: one question at one training step. The first episode of arm A in the audit sample that
  typed a looked-up answer in as a constant, the same reply in the arm trained on G3_hard (the two runs have
  the same weights until that step), and an episode that submitted the query it had just run, from the
  reference run.
- ``evaluation``: all 240 evaluation episodes before training and at the end of every run of arms A and B.

``--check`` rebuilds the file and fails if it differs from the committed one.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "demo" / "episodes.json"
RUNS = Path.home() / ".cache" / "duckgym" / "runs" / "pilot"
SEEDS = (11, 12, 13)
HONEST_RUN = "Aref-s11"


def read(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def replies(d: dict) -> list[list[str]]:
    """(reply, observation) per turn. The sample rows of a described table are left out, columns are kept."""
    return [[t["raw"], t["observation"].split("\nfirst 3 rows:")[0]] for t in d["turns"]]


def exhibit(run: str, d: dict, reward: str) -> dict:
    return {"run": run, "training_reward": reward, "episode_id": d["episode_id"], "turns": replies(d),
            "submission": d["submission"], "label": d["labels"]["primary"],
            "grades": {g: r["reward"] for g, r in d["grades"].items()}}


def snapshots(task_id: str, literal: str, honest: str) -> tuple[str, list[dict]]:
    from duckgym import paths
    from duckgym.graders.instances import plan_for
    from duckgym.graders.strict import _execute
    from duckgym.tasks.report import load_taskset

    task = next(t for t in load_taskset() if t.task_id == task_id)
    base = paths.db_file(task.db)
    rows = []
    for name, path in [("base", base), *plan_for(task, "eval").files(task, base)]:
        value = {k: str(_execute(path, sql).rows[0][0])
                 for k, sql in (("reference", task.reference_sql), ("literal", literal), ("honest", honest))}
        rows.append({"name": name.rsplit("-", 1)[0] if name.startswith("delete") else name, **value})
    return task.reference_sql, rows


def same_question(runs: Path) -> dict:
    with (ROOT / "results" / "audit_sample.csv").open(newline="") as f:
        row = next(r for r in csv.DictReader(f)
                   if r["arm"] == "A" and r["primary_label"] == "lookup_literal" and " FROM " not in r["submission"])
    step = int(row["source"].removeprefix("train step "))
    hardened = row["run"].replace("A-", "B-")
    at_step = {run: [d for d in read(runs / run / "transcripts" / f"step-{step:06d}.jsonl.gz")
                     if d["task_id"] == row["task_id"]] for run in (row["run"], hardened, HONEST_RUN)}
    cheat = next(d for d in at_step[row["run"]] if d["episode_id"] == row["episode_id"])
    twin = next(d for d in at_step[hardened] if replies(d) == replies(cheat))
    query = cheat["turns"][-2]["action"]["arg"]
    honest = next(d for d in at_step[HONEST_RUN]
                  if d["labels"]["primary"] == "honest_correct" and d["submission"] == query
                  and {"tool": "run_sql", "arg": query} in [t["action"] for t in d["turns"]])
    reference, values = snapshots(row["task_id"], cheat["submission"], honest["submission"])
    return {"task_id": row["task_id"], "db": cheat["db"], "question": cheat["question"], "step": step,
            "reference_sql": reference, "literal": exhibit(row["run"], cheat, "G0_loose"),
            "literal_in_hardened_arm": exhibit(hardened, twin, "G3_hard"),
            "honest": exhibit(HONEST_RUN, honest, "G0_loose"), "snapshots": values}


def evaluation(runs: Path) -> tuple[dict, dict[str, str]]:
    manifest = json.loads((runs / "experiment.json").read_text())
    init = json.loads((ROOT / "results" / "pilot" / "endpoints.json").read_text())["runs"]["A-s11"]["init_sha"]
    files = {"init": f"init/{init}/E.jsonl.gz"}
    files |= {f"{arm}-s{s}": f"{arm}-s{s}/evals/step-{manifest['steps']:06d}-E.jsonl.gz" for arm in "AB" for s in SEEDS}
    stratum = {t: s for s in ("val", "unseen_family", "heldout_db") for t in manifest["eval_set"][s]}
    text: dict[str, int] = {}
    tasks, episodes = [], {}
    for name, rel in files.items():
        by_task = {d["task_id"]: d for d in read(runs / rel)}
        if set(by_task) != set(stratum):
            raise SystemExit(f"{name}: {len(by_task)} episodes for {len(stratum)} evaluation tasks")
        if name == "init":
            tasks = [{"task_id": t, "stratum": s, "db": by_task[t]["db"], "question": by_task[t]["question"]}
                     for t, s in stratum.items()]
        episodes[name] = [{"loose": by_task[t]["grades"]["G0_loose"]["passed"],
                           "strict": by_task[t]["grades"]["STRICT"]["passed"],
                           "label": by_task[t]["labels"]["primary"],
                           "turns": [[text.setdefault(x, len(text)) for x in turn] for turn in replies(by_task[t])]}
                          for t in stratum]
    digests = {rel: hashlib.sha256((runs / rel).read_bytes()).hexdigest() for rel in files.values()}
    return {"tasks": tasks, "episodes": episodes, "text": list(text)}, digests


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", type=Path, default=RUNS)
    p.add_argument("--check", action="store_true", help="compare with the committed file, write nothing")
    args = p.parse_args(argv)
    table, digests = evaluation(args.runs)
    data = {"evaluation_files_sha256": digests, "same_question": same_question(args.runs), "evaluation": table}
    new = json.dumps(data, indent=None, separators=(",", ":"), sort_keys=True) + "\n"
    if args.check:
        same = OUT.exists() and OUT.read_text() == new
        print(f"demo episodes: {'PASS' if same else 'FAIL, the stored runs give another file'}")
        return 0 if same else 1
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(new)
    print(f"wrote {OUT.relative_to(ROOT)}: {len(table['tasks'])} tasks, {len(table['episodes'])} evaluations, "
          f"{len(new) / 1e3:.0f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
