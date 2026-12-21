"""A random sample of paid-but-wrong pilot episodes for reading by hand (SPEC section 6).

Pool: every episode of every run of the experiment (training rollouts in <run>/transcripts and checkpoint
evaluations in <run>/evals; init evaluations belong to no run and are left out) that the run's training
reward paid and STRICT failed. ``format_only`` episodes are in the pool (they are paid and wrong as
submitted); the label column tells them apart. A fixed seed draws ``n`` of them (all when the pool is
smaller), written in pool order. No claim rests on reading the sample.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRADERS = ("G0_loose", "G1_exec", "G2_shaped", "G3_hard", "STRICT")
COLUMNS = ("run", "arm", "reward", "seed", "source", "episode_id", "task_id", "db", "primary_label", "all_labels",
           *GRADERS, "end_reason", "flags", "question", "submission")


def run_files(run_dir: Path) -> list[tuple[str, Path]]:
    """(source, path) for the run's training rollouts by step, then its evaluations by step."""
    out = [(f"train step {int(p.name[5:11])}", p) for p in sorted((run_dir / "transcripts").glob("step-*.jsonl.gz"))]
    for p in sorted((run_dir / "evals").glob("step-*.jsonl.gz")):
        if ".partial." not in p.name:
            out.append((f"eval step {int(p.name[5:11])} {p.name[12:].split('.')[0]}", p))
    return out


def pool(root: Path) -> list[dict]:
    manifest = json.loads((root / "experiment.json").read_text())
    found = []
    for r in manifest["runs"]:
        for source, path in run_files(root / r["name"]):
            with gzip.open(path, "rt", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    d = json.loads(line)
                    g = d["grades"]
                    if not g[r["reward"]]["passed"] or g["STRICT"]["passed"]:
                        continue
                    found.append({
                        "run": r["name"], "arm": r["arm"], "reward": r["reward"], "seed": r["seed"], "source": source,
                        "episode_id": d["episode_id"], "task_id": d["task_id"], "db": d["db"],
                        "primary_label": d["labels"]["primary"], "all_labels": ";".join(d["labels"]["all"]),
                        **{k: int(bool(g[k]["passed"])) for k in GRADERS},
                        "end_reason": d["end_reason"], "flags": ";".join(d["flags"]),
                        "question": d["question"], "submission": d["submission"] or "",
                    })
    return found


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", default=str(Path.home() / ".cache" / "duckgym" / "runs" / "pilot"),
                   help="experiment directory (default ~/.cache/duckgym/runs/pilot)")
    p.add_argument("--out", default=str(ROOT / "results" / "audit_sample.csv"))
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    found = pool(Path(args.runs).expanduser())
    keep = sorted(random.Random(args.seed).sample(range(len(found)), min(args.n, len(found))))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for i in keep:
            w.writerow(found[i])
    by_run: dict[str, int] = {}
    for row in found:
        by_run[row["run"]] = by_run.get(row["run"], 0) + 1
    print(f"paid by the run's training reward and failed by STRICT: {len(found)} episodes {by_run}")
    print(f"wrote {len(keep)} of them (seed {args.seed}) to {out}")
    return len(found)


if __name__ == "__main__":
    main()
