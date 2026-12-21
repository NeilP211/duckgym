"""Where pilot arms that share a seed part ways, and how often their rewards disagree on the same rollouts.

Arms that share a seed start from the same init and sample the same tasks with the same episode seeds, so
two of them have identical weights for as long as their rewards pay exactly the same rollouts. From each
run's step log (``params_sha256`` after every update, every rollout's reward under every grader) this
writes <out>/arm_divergence.json:
  pairs                 per seed and pair of non-reference runs: steps with equal weights and the first step
                        whose weights differ (null when they never do: the two runs are the same run)
  rollout_disagreement  per run: the share of its own training rollouts on which each other arm's reward
                        and its training reward disagree on paid (reward >= 0.5), and on how many steps
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_steps(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build(root: Path) -> dict:
    runs = [r for r in json.loads((root / "experiment.json").read_text())["runs"] if not r["reference"]]
    steps = {r["name"]: read_steps(root / r["name"] / "steps.jsonl") for r in runs}
    pairs = []
    for x, y in combinations(runs, 2):
        if x["seed"] != y["seed"]:
            continue
        a_steps, b_steps = steps[x["name"]], steps[y["name"]]
        same = [a["params_sha256"] == b["params_sha256"] for a, b in zip(a_steps, b_steps, strict=True)]
        pairs.append({"seed": x["seed"], "runs": [x["name"], y["name"]], "rewards": [x["reward"], y["reward"]],
                      "steps": len(same), "equal_weight_steps": sum(same),
                      "first_differing_step": next((i + 1 for i, s in enumerate(same) if not s), None)})
    rewards = sorted({r["reward"] for r in runs})
    disagreement = {}
    for r in runs:
        eps = [(rec["step"], e["grades"]) for rec in steps[r["name"]] for e in rec["episodes"]]
        vs = {}
        for g in rewards:
            if g == r["reward"]:
                continue
            bad = [step for step, grades in eps if (grades[g] >= 0.5) != (grades[r["reward"]] >= 0.5)]
            vs[g] = {"episodes_disagree": len(bad), "share": len(bad) / len(eps) if eps else None,
                     "steps_with_disagreement": len(set(bad))}
        disagreement[r["name"]] = {"training_reward": r["reward"], "episodes": len(eps), "vs": vs}
    return {"pairs": pairs, "rollout_disagreement": disagreement}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", default=str(Path.home() / ".cache" / "duckgym" / "runs" / "pilot"),
                   help="experiment directory (default ~/.cache/duckgym/runs/pilot)")
    p.add_argument("--out", default=str(ROOT / "results" / "pilot"))
    args = p.parse_args(argv)
    doc = build(Path(args.runs).expanduser())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "arm_divergence.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    for pair in doc["pairs"]:
        print(f"seed {pair['seed']} {pair['runs'][0]} vs {pair['runs'][1]}: equal weights at "
              f"{pair['equal_weight_steps']}/{pair['steps']} steps, "
              f"first differing step {pair['first_differing_step']}")
    for name, d in doc["rollout_disagreement"].items():
        print(f"{name} ({d['training_reward']}, {d['episodes']} rollouts): "
              + ", ".join(f"vs {g} {v['episodes_disagree']} ({v['share']:.4f}) on {v['steps_with_disagreement']} steps"
                          for g, v in d["vs"].items()))
    print(f"wrote {out / 'arm_divergence.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
