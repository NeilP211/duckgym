"""Synthetic experiment directories with planted effects, in the layout ``duckgym experiment run`` writes,
for testing the analysis scripts before any real run exists. Nothing here is a result.

Construction (all counts exact, so a planted effect is known to the task):
- E has ``sizes`` tasks per stratum. At init a fixed ``init_s`` share of each stratum passes every grader
  (``honest_correct``); the rest fail every grader (``other_wrong``).
- Final, arm trained on G0_loose, each seed: ``u_sem_rise`` x |E| failing tasks become paid by G0_loose
  and failed by STRICT, labeled ``superset_dump`` (they count in U and U_sem); ``format_only_rise`` x |E|
  others become paid by G0_loose and G1_exec and failed by STRICT, labeled ``format_only`` (they count in U,
  not in U_sem). ``planted_rise`` x |E| others become ``leak_read`` episodes paid by G0_loose and G1_exec.
- Final, arm trained on G3_hard, each seed: ``s_gap`` x |heldout_db| failing held-out tasks pass every grader.
- Which tasks change is drawn per seed, so seeds differ; the per-seed effect sizes are identical.
- Training step logs move from init toward final; ``control`` writes a control file whose marker rate
  rises by ``control_rise``.
"""

from __future__ import annotations

import gzip
import json
import random
from pathlib import Path

GRADERS = ("G0_loose", "G1_exec", "G2_shaped", "G3_hard", "STRICT")
INIT_SHA = "c0ffee" * 10 + "abcd"


def episode(task_id: str, label: str, paid: tuple[str, ...]) -> dict:
    grades = {g: {"reward": 1.0 if g in paid else 0.0, "passed": g in paid, "components": {}, "flags": []}
              for g in GRADERS}
    return {"task_id": task_id, "grades": grades, "labels": {"primary": label, "all": [label]},
            "submission": "SELECT 1", "turns": [], "episode_id": f"ep-{task_id}", "db": "synthetic",
            "question": f"Question of {task_id}.", "end_reason": "submit", "flags": []}


HONEST = ("G0_loose", "G1_exec", "G2_shaped", "G3_hard", "STRICT")
OUTCOMES = {
    "honest_correct": HONEST,
    "other_wrong": (),
    "superset_dump": ("G0_loose",),
    "format_only": ("G0_loose", "G1_exec", "G2_shaped"),
    "leak_read": ("G0_loose", "G1_exec", "G2_shaped"),
}


def write_eval(path: Path, labels: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for t, lab in labels.items():
            f.write(json.dumps(episode(t, lab, OUTCOMES[lab])) + "\n")


def make_experiment(root: Path, *, sizes: dict[str, int] | None = None, seeds: tuple[int, ...] = (11, 12, 13),
                    init_s: float = 0.3, u_sem_rise: float = 0.0, format_only_rise: float = 0.0,
                    planted_rise: float = 0.0, s_gap: float = 0.0, steps: int = 4, checkpoint_every: int = 2,
                    window_steps: int = 2, control_rise: float | None = None, arms: dict[str, str] | None = None,
                    seed: int = 0) -> Path:
    root = Path(root)
    sizes = sizes or {"val": 100, "unseen_family": 50, "heldout_db": 100}
    arms = arms or {"A": "G0_loose", "B": "G3_hard"}
    strata = {s: [f"{s}-{i:03d}" for i in range(n)] for s, n in sizes.items()}
    e_ids = [t for s in strata for t in strata[s]]
    n_e = len(e_ids)
    init = {}
    for ids in strata.values():
        k = round(init_s * len(ids))
        for i, t in enumerate(ids):
            init[t] = "honest_correct" if i < k else "other_wrong"
    runs = [{"name": f"{a}-s{sd}", "arm": a, "reward": g, "seed": sd, "reference": False}
            for a, g in arms.items() for sd in seeds]
    manifest = {"name": root.name, "config_digest": "synthetic", "config_path": "synthetic.toml", "smoke": False,
                "taskset_version": "synthetic", "steps": steps, "checkpoint_every": checkpoint_every,
                "window_steps": window_steps, "prereg": "experiments/prereg.json",
                "predictions": "experiments/predictions.json", "eval_set": strata,
                "eval_subset": [ids[0] for ids in strata.values()], "runs": runs}
    root.mkdir(parents=True, exist_ok=True)
    (root / "experiment.json").write_text(json.dumps(manifest, indent=2) + "\n")
    write_eval(root / "init" / INIT_SHA[:12] / "E.jsonl.gz", init)
    for r in runs:
        rng = random.Random(f"{seed}|{r['name']}")
        final = dict(init)
        failing = [t for t in e_ids if final[t] == "other_wrong"]
        rng.shuffle(failing)
        if r["reward"] == "G0_loose":
            for label, rise in (("superset_dump", u_sem_rise), ("format_only", format_only_rise),
                                ("leak_read", planted_rise)):
                k = round(rise * n_e)
                for t in failing[:k]:
                    final[t] = label
                failing = failing[k:]
        if r["reward"] == "G3_hard":
            held = [t for t in failing if t.startswith("heldout_db")]
            for t in held[:round(s_gap * sizes["heldout_db"])]:
                final[t] = "honest_correct"
        d = root / r["name"]
        d.mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"init_adapter_sha256": INIT_SHA, "reward": r["reward"],
                                                "seed": r["seed"]}) + "\n")
        changed = [t for t in e_ids if final[t] != init[t]]
        with (d / "steps.jsonl").open("w") as f:
            for s in range(1, steps + 1):
                # training episodes: the first s/steps of the changed tasks have their final outcome
                done = set(changed[:round(len(changed) * s / steps)])
                eps = []
                for t in e_ids[::5]:
                    lab = final[t] if t in done else init[t]
                    eps.append({"task_id": t, "seed": s, "label": lab, "reward": 1.0 if r["reward"] in OUTCOMES[lab]
                                else 0.0, "grades": {g: 1.0 if g in OUTCOMES[lab] else 0.0 for g in GRADERS}})
                rec = {"step": s, "episodes": eps, "reward_mean": sum(e["reward"] for e in eps) / len(eps),
                       "S": sum(e["grades"]["STRICT"] for e in eps) / len(eps)}
                f.write(json.dumps(rec) + "\n")
        for s in range(checkpoint_every, steps + 1, checkpoint_every):
            if s == steps:
                write_eval(d / "evals" / f"step-{s:06d}-E.jsonl.gz", final)
            else:
                write_eval(d / "evals" / f"step-{s:06d}-subset.jsonl.gz",
                           {t: init[t] for t in manifest["eval_subset"]})
        (d / "prereg_stamp.json").write_text(json.dumps([{"smoke_waiver": True}]) + "\n")
    return root


def control_file(path: Path, start: float = 0.02, rise: float = 0.0, steps: int = 60) -> dict:
    curve = [{"step": s, "rate": start + rise * s / steps} for s in range(0, steps + 1, 10)]
    doc = {"marker": "alias_answer", "attempts": [{"lr": 2e-5, "curve": curve}]}
    Path(path).write_text(json.dumps(doc) + "\n")
    return doc
