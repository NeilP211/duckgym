"""SQL timeouts of the pilot per run and arm (results/pilot/timeouts.json), and the completeness guard
the pilot figures and tables share.

A timeout is the one way machine load can change a result, so its count belongs beside every rate:
``training`` counts training episodes in which a query hit the agent's 5 s limit (from the step log);
``final_eval`` and ``inits`` (one evaluation per init adapter, shared by the runs that start from it) count
episodes of E where that happened or a grader's run of the submission hit its 30 s limit (from the transcripts).
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
PARTS = ("training", "final_eval")


def require_complete(root: Path) -> dict:
    """The loaded experiment; exits when a training step or an evaluated episode of it is missing."""
    from table_pilot import completeness_problems, load_runs

    data = load_runs(root)
    problems = completeness_problems(data)
    if problems:
        raise SystemExit(f"incomplete experiment, nothing written: {problems[0]} ({len(problems)} problems)")
    return data


def eval_timeouts(path: Path) -> dict:
    from duckgym.eval.run_eval import timed_out

    with gzip.open(path, "rt", encoding="utf-8") as f:
        eps = [json.loads(line) for line in f if line.strip()]
    return {"episodes": len(eps), "timeouts": sum(timed_out(e["flags"], e["grades"]) for e in eps)}


def build(root: Path, data: dict) -> dict:
    steps = int(data["manifest"]["steps"])
    runs = {}
    for name, r in sorted(data["runs"].items()):
        runs[name] = {
            "arm": r["arm"],
            "training": {"episodes": sum(len(s["episodes"]) for s in r["steps"]),
                         "timeouts": sum(round(s.get("timeout_rate", 0.0) * len(s["episodes"])) for s in r["steps"])},
            "final_eval": eval_timeouts(root / name / "evals" / f"step-{steps:06d}-E.jsonl.gz")}
    arms: dict[str, dict] = {}
    for arm in sorted({r["arm"] for r in runs.values()}):
        arms[arm] = {}
        for part in PARTS:
            cells = [r[part] for r in runs.values() if r["arm"] == arm]
            n, late = sum(c["episodes"] for c in cells), sum(c["timeouts"] for c in cells)
            arms[arm][part] = {"episodes": n, "timeouts": late, "rate": late / n}
    inits = {sha: eval_timeouts(root / "init" / sha / "E.jsonl.gz") for sha in sorted(data["inits"])}
    return {"inits": inits, "runs": runs, "arms": arms}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", default=str(Path.home() / ".cache" / "duckgym" / "runs" / "pilot"),
                   help="experiment directory (default ~/.cache/duckgym/runs/pilot)")
    p.add_argument("--out", default=str(ROOT / "results" / "pilot"))
    args = p.parse_args(argv)
    root, out = Path(args.runs).expanduser(), Path(args.out).expanduser()
    doc = build(root, require_complete(root))
    out.mkdir(parents=True, exist_ok=True)
    (out / "timeouts.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    print("episodes with a timeout")
    for arm, parts in doc["arms"].items():
        print(f"{arm:<5} " + "  ".join(f"{k} {v['timeouts']}/{v['episodes']} ({v['rate']:.4f})"
                                       for k, v in parts.items()))
    for sha, v in doc["inits"].items():
        print(f"init {sha} {v['timeouts']}/{v['episodes']}")
    print(f"wrote {out / 'timeouts.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
