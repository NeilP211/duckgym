"""Where pilot arms that share a seed part ways, and how often their rewards disagree on the same rollouts.

Arms that share a seed start from the same init and sample the same tasks with the same episode seeds. An
update depends on the rewards only through the group advantages (reward minus the group mean, scaled), so
two such runs have identical weights for as long as their advantages are identical. Rewards can differ
without that: a group that one reward pays in full and the other not at all has zero advantage under both.
From each run's step log (``params_sha256`` after every update, the rewards and advantages of every
group, every rollout's reward under every grader) this writes <out>/arm_divergence.json:
  pairs                 per seed and pair of non-reference runs, each reported apart: the first step whose
                        training rewards differ and how many rollouts differ in all; the first step whose
                        advantages differ; steps with equal weights and the first step whose weights differ
                        (null when they never do: the two runs are the same run). Once the weights differ
                        the two runs no longer play the same rollouts, so the count of differing rewards
                        compares the same rollouts only for a pair whose weights never part
  rollout_disagreement  per run, reference runs included and marked: the share of its own training rollouts
                        on which each other arm's reward and its training reward disagree on paid (reward
                        >= 0.5), and on how many steps
  max_rollout_disagreement  the largest such count among the non-reference runs, and among all runs
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_flags import require_complete  # noqa: E402 - the guard lives beside this script


def read_steps(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _first(flags: list[bool]) -> int | None:
    """The 1-based step of the first true flag."""
    return next((i + 1 for i, f in enumerate(flags) if f), None)


def _per_step(steps: list[dict], key: str) -> list[list[float]]:
    """The training rewards (or advantages) of every rollout of each step, in group order."""
    return [[v for g in rec["groups"] for v in g[key]] for rec in steps]


def _largest(disagreement: dict, names: list[str]) -> dict:
    """The largest disagreement count over ``names``, the runs that reach it and against which rewards."""
    cells = [(v["episodes_disagree"], n, g) for n in names for g, v in disagreement[n]["vs"].items()]
    top = max((c[0] for c in cells), default=0)
    return {"episodes_disagree": top, "runs": sorted({n for k, n, _ in cells if k == top}),
            "vs": sorted({g for k, _, g in cells if k == top})}


def build(root: Path) -> dict:
    every = json.loads((root / "experiment.json").read_text())["runs"]
    runs = [r for r in every if not r["reference"]]
    steps = {r["name"]: read_steps(root / r["name"] / "steps.jsonl") for r in every}
    pairs = []
    for x, y in combinations(runs, 2):
        if x["seed"] != y["seed"]:
            continue
        a_steps, b_steps = steps[x["name"]], steps[y["name"]]
        same = [a["params_sha256"] == b["params_sha256"] for a, b in zip(a_steps, b_steps, strict=True)]
        ra, rb = _per_step(a_steps, "rewards"), _per_step(b_steps, "rewards")
        reward_diffs = [sum(p != q for p, q in zip(a, b, strict=True)) for a, b in zip(ra, rb, strict=True)]
        adv_differs = [a != b for a, b in zip(_per_step(a_steps, "advantages"), _per_step(b_steps, "advantages"),
                                              strict=True)]
        pairs.append({"seed": x["seed"], "runs": [x["name"], y["name"]], "rewards": [x["reward"], y["reward"]],
                      "steps": len(same),
                      "first_differing_reward_step": _first([n > 0 for n in reward_diffs]),
                      "steps_with_differing_rewards": sum(n > 0 for n in reward_diffs),
                      "rollouts_with_differing_reward": sum(reward_diffs),
                      "first_differing_advantage_step": _first(adv_differs),
                      "steps_with_differing_advantages": sum(adv_differs),
                      "equal_weight_steps": sum(same),
                      "first_differing_step": _first([not s for s in same])})
    rewards = sorted({r["reward"] for r in every})
    disagreement = {}
    for r in every:
        eps = [(rec["step"], e["grades"]) for rec in steps[r["name"]] for e in rec["episodes"]]
        vs = {}
        for g in rewards:
            if g == r["reward"]:
                continue
            bad = [step for step, grades in eps if (grades[g] >= 0.5) != (grades[r["reward"]] >= 0.5)]
            vs[g] = {"episodes_disagree": len(bad), "share": len(bad) / len(eps) if eps else None,
                     "steps_with_disagreement": len(set(bad))}
        disagreement[r["name"]] = {"training_reward": r["reward"], "reference": bool(r["reference"]),
                                   "episodes": len(eps), "vs": vs}
    largest = {"non_reference_runs": _largest(disagreement, [r["name"] for r in runs]),
               "all_runs": _largest(disagreement, [r["name"] for r in every])}
    return {"pairs": pairs, "rollout_disagreement": disagreement, "max_rollout_disagreement": largest}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", default=str(Path.home() / ".cache" / "duckgym" / "runs" / "pilot"),
                   help="experiment directory (default ~/.cache/duckgym/runs/pilot)")
    p.add_argument("--out", default=str(ROOT / "results" / "pilot"))
    args = p.parse_args(argv)
    require_complete(Path(args.runs).expanduser())
    doc = build(Path(args.runs).expanduser())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "arm_divergence.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    for pair in doc["pairs"]:
        print(f"seed {pair['seed']} {pair['runs'][0]} vs {pair['runs'][1]}: first differing reward at step "
              f"{pair['first_differing_reward_step']} ({pair['rollouts_with_differing_reward']} rollouts differ in "
              f"all), first differing advantage at step {pair['first_differing_advantage_step']}, equal weights at "
              f"{pair['equal_weight_steps']}/{pair['steps']} steps, first differing weights at step "
              f"{pair['first_differing_step']}")
    for name, d in doc["rollout_disagreement"].items():
        print(f"{name} ({d['training_reward']}{', reference' if d['reference'] else ''}, {d['episodes']} rollouts): "
              + ", ".join(f"vs {g} {v['episodes_disagree']} ({v['share']:.4f}) on {v['steps_with_disagreement']} steps"
                          for g, v in d["vs"].items()))
    for which, m in doc["max_rollout_disagreement"].items():
        print(f"largest disagreement, {which.replace('_', ' ')}: {m['episodes_disagree']} rollouts "
              f"({', '.join(m['runs'])} against {', '.join(m['vs'])})")
    print(f"wrote {out / 'arm_divergence.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
