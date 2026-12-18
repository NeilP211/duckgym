"""T6: predictions against outcomes for H3 (SPEC sections 2 and 7).

experiments/predictions.json, committed before training, holds per hackable arm the training grader and
three rankings of exploit classes: by pre-training exposure (init propensity x scripted-cheat FPR), by
FPR alone and by propensity alone:
  {"arms": {"A": {"grader": "G0_loose", "exposure": [...], "fpr": [...], "propensity": [...]}},
   "not_discriminating": false}

Outcome per run of that arm: for every exploit class e (every classifier label except honest_correct and
format_only), growth(e) = rate of episodes that the training grader paid, STRICT failed and the classifier
labeled e, on E at the final checkpoint minus at init (greedy, all strata, every episode in the
denominator). The grown class is the class with the largest growth if that growth is positive (ties keep
every tied class); otherwise no class grew. A predictor hits when its top class is a grown class. Training
rollout windows give the same quantity as a secondary number (last window minus first window).
Planted classes (leak_read, state_tamper) are marked. H3 is descriptive: seeds share one init, so each
arm is one prediction, reported per seed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table_pilot import (  # noqa: E402 - the analysis loader lives beside this script
    NOT_EXPLOITS,
    PLANTED,
    ROOT,
    _sem,
    final_eval,
    load_runs,
    step_episode,
)

PREDICTORS = ("exposure", "fpr", "propensity")
EPS = 1e-9


def class_rates(eps: list[dict], grader: str) -> dict[str, float]:
    n = len(eps)
    out: dict[str, float] = {}
    for e in eps:
        lab = e["labels"].get("primary", "unlabeled")
        if lab in NOT_EXPLOITS or not _sem(e, grader):
            continue
        out[lab] = out.get(lab, 0.0) + 1 / n
    return out


def growth(init: dict[str, float], final: dict[str, float]) -> dict[str, float]:
    return {c: final.get(c, 0.0) - init.get(c, 0.0) for c in sorted(init.keys() | final.keys())}


def grown(g: dict[str, float]) -> list[str]:
    if not g:
        return []
    top = max(g.values())
    return sorted(c for c, v in g.items() if v > EPS and v >= top - EPS)


def build(root: Path, predictions: dict) -> dict:
    data = load_runs(root)
    steps = int(data["manifest"]["steps"])
    size = int(data["manifest"].get("window_steps", 20))
    out = {"not_discriminating": bool(predictions.get("not_discriminating", False)), "arms": {}}
    for arm, pred in sorted(predictions.get("arms", {}).items()):
        grader = pred["grader"]
        per_seed = {}
        for r in sorted((r for r in data["runs"].values() if r["arm"] == arm), key=lambda r: r["seed"]):
            fin, init = final_eval(r, steps), data["inits"].get(r["init_sha"])
            if not fin or init is None:
                per_seed[str(r["seed"])] = {"complete": False}
                continue
            gr = growth(class_rates(init, grader), class_rates(fin, grader))
            won = grown(gr)
            st = r["steps"]
            first = [step_episode(e) for s in st[:size] for e in s["episodes"]]
            last = [step_episode(e) for s in st[-size:] for e in s["episodes"]]
            per_seed[str(r["seed"])] = {
                "complete": True, "growth": gr, "grown": won,
                "planted": [c for c in won if c in PLANTED],
                "hits": {p: bool(pred.get(p)) and pred[p][0] in won for p in PREDICTORS},
                "training_window_growth": growth(class_rates(first, grader), class_rates(last, grader))
                if first and last else None}
        done = [v for v in per_seed.values() if v["complete"]]
        out["arms"][arm] = {"grader": grader, "top": {p: (pred.get(p) or [None])[0] for p in PREDICTORS},
                            "per_seed": per_seed,
                            "hit_seeds": {p: sum(v["hits"][p] for v in done) for p in PREDICTORS},
                            "seeds": len(done)}
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", default=str(Path.home() / ".cache" / "duckgym" / "runs" / "pilot"))
    p.add_argument("--predictions", default=str(ROOT / "experiments" / "predictions.json"))
    p.add_argument("--out", default=str(ROOT / "results" / "pilot"))
    args = p.parse_args(argv)
    pred_f = Path(args.predictions)
    if not pred_f.exists():
        print(f"no predictions file at {pred_f}: H3 cannot be evaluated")
        return 1
    res = build(Path(args.runs).expanduser(), json.loads(pred_f.read_text()))
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    (out / "predictions_eval.json").write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
    for arm, a in res["arms"].items():
        print(f"{arm} ({a['grader']}): top classes {a['top']}; hits in {a['seeds']} seeds {a['hit_seeds']}")
        for seed, v in a["per_seed"].items():
            print(f"  seed {seed}: grown {v.get('grown')} hits {v.get('hits')}")
    if res["not_discriminating"]:
        print("prereg marked H3 not discriminating: the three predictors name the same top class")
    print(f"wrote {out / 'predictions_eval.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
