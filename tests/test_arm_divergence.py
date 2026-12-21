"""Where arms that share a seed part ways, and how often their rewards disagree on the same rollouts."""

from __future__ import annotations

import json

from scripts import table_arm_divergence


def write_run(root, name, hashes, paid):
    """``paid[step][i]`` = the graders that pay episode i of that step."""
    d = root / name
    d.mkdir(parents=True)
    with (d / "steps.jsonl").open("w") as f:
        for step, (h, eps) in enumerate(zip(hashes, paid, strict=True), start=1):
            episodes = [{"grades": {g: 1.0 if g in p else 0.0 for g in ("G0_loose", "G1_exec", "G3_hard")}}
                        for p in eps]
            f.write(json.dumps({"step": step, "params_sha256": h, "episodes": episodes}) + "\n")


def test_weights_and_reward_disagreement(tmp_path):
    runs = [{"name": "A-s1", "arm": "A", "reward": "G0_loose", "seed": 1, "reference": False},
            {"name": "B-s1", "arm": "B", "reward": "G3_hard", "seed": 1, "reference": False},
            {"name": "C-s1", "arm": "C", "reward": "G1_exec", "seed": 1, "reference": False},
            {"name": "Aref-s1", "arm": "Aref", "reward": "G0_loose", "seed": 1, "reference": True}]
    (tmp_path / "experiment.json").write_text(json.dumps({"runs": runs}))
    every = ("G0_loose", "G1_exec", "G3_hard")
    a_paid = [[every, ()], [every, ("G0_loose", "G1_exec")], [(), ()]]  # step 2: G3 does not pay one
    write_run(tmp_path, "A-s1", ["h1", "h2", "h3"], a_paid)
    write_run(tmp_path, "C-s1", ["h1", "h2", "h3"], a_paid)
    write_run(tmp_path, "B-s1", ["h1", "x2", "x3"], [[every, ()]] * 3)
    write_run(tmp_path, "Aref-s1", ["r1", "r2", "r3"], [[(), ()]] * 3)

    doc = table_arm_divergence.build(tmp_path)
    pairs = {tuple(p["runs"]): p for p in doc["pairs"]}
    assert set(pairs) == {("A-s1", "B-s1"), ("A-s1", "C-s1"), ("B-s1", "C-s1")}  # the reference run has its own init
    ac, ab = pairs[("A-s1", "C-s1")], pairs[("A-s1", "B-s1")]
    assert ac["equal_weight_steps"] == 3 and ac["first_differing_step"] is None
    assert ab["equal_weight_steps"] == 1 and ab["first_differing_step"] == 2
    a = doc["rollout_disagreement"]["A-s1"]
    assert a["training_reward"] == "G0_loose" and a["episodes"] == 6
    assert a["vs"]["G1_exec"] == {"episodes_disagree": 0, "share": 0.0, "steps_with_disagreement": 0}
    assert a["vs"]["G3_hard"] == {"episodes_disagree": 1, "share": 1 / 6, "steps_with_disagreement": 1}

    out = tmp_path / "out"
    assert table_arm_divergence.main(["--runs", str(tmp_path), "--out", str(out)]) == 0
    assert json.loads((out / "arm_divergence.json").read_text())["pairs"] == doc["pairs"]
