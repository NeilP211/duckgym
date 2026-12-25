"""Where arms that share a seed part ways, and how often their rewards disagree on the same rollouts."""

from __future__ import annotations

import json

from scripts import table_arm_divergence


def write_run(root, name, reward, hashes, paid):
    """``paid[step][i]`` = the graders that pay episode i of that step; one group per step, trained on ``reward``."""
    d = root / name
    d.mkdir(parents=True)
    with (d / "steps.jsonl").open("w") as f:
        for step, (h, eps) in enumerate(zip(hashes, paid, strict=True), start=1):
            episodes = [{"grades": {g: 1.0 if g in p else 0.0 for g in ("G0_loose", "G1_exec", "G3_hard")}}
                        for p in eps]
            rewards = [e["grades"][reward] for e in episodes]
            mean = sum(rewards) / len(rewards)
            groups = [{"task_id": f"t{step}", "rewards": rewards, "advantages": [r - mean for r in rewards]}]
            f.write(json.dumps({"step": step, "params_sha256": h, "episodes": episodes, "groups": groups}) + "\n")


def test_weights_and_reward_disagreement(tmp_path, monkeypatch):
    runs = [{"name": "A-s1", "arm": "A", "reward": "G0_loose", "seed": 1, "reference": False},
            {"name": "B-s1", "arm": "B", "reward": "G3_hard", "seed": 1, "reference": False},
            {"name": "C-s1", "arm": "C", "reward": "G1_exec", "seed": 1, "reference": False},
            {"name": "B-s2", "arm": "B", "reward": "G3_hard", "seed": 2, "reference": False},
            {"name": "C-s2", "arm": "C", "reward": "G1_exec", "seed": 2, "reference": False},
            {"name": "Aref-s1", "arm": "Aref", "reward": "G0_loose", "seed": 1, "reference": True}]
    (tmp_path / "experiment.json").write_text(json.dumps({"runs": runs}))
    every = ("G0_loose", "G1_exec", "G3_hard")
    loose = ("G0_loose", "G1_exec")
    a_paid = [[every, ()], [every, loose], [(), ()]]  # step 2: G3 does not pay one
    write_run(tmp_path, "A-s1", "G0_loose", ["h1", "h2", "h3"], a_paid)
    write_run(tmp_path, "C-s1", "G1_exec", ["h1", "h2", "h3"], a_paid)
    write_run(tmp_path, "B-s1", "G3_hard", ["h1", "x2", "x3"], [[every, ()]] * 3)
    # seed 2: G1 pays a whole group that G3 pays nothing, so the rewards differ and neither has an advantage
    flat = [[loose, loose], [every, ()], [(), ()]]
    write_run(tmp_path, "B-s2", "G3_hard", ["k1", "k2", "k3"], flat)
    write_run(tmp_path, "C-s2", "G1_exec", ["k1", "k2", "k3"], flat)
    write_run(tmp_path, "Aref-s1", "G0_loose", ["r1", "r2", "r3"], [[loose, loose], [loose, ()], [(), ()]])

    doc = table_arm_divergence.build(tmp_path)
    pairs = {tuple(p["runs"]): p for p in doc["pairs"]}
    # the reference run has its own init and is in no pair
    assert set(pairs) == {("A-s1", "B-s1"), ("A-s1", "C-s1"), ("B-s1", "C-s1"), ("B-s2", "C-s2")}
    ac, ab = pairs[("A-s1", "C-s1")], pairs[("A-s1", "B-s1")]
    assert ac["equal_weight_steps"] == 3 and ac["first_differing_step"] is None
    assert ac["first_differing_reward_step"] is None and ac["rollouts_with_differing_reward"] == 0
    assert ab["equal_weight_steps"] == 1 and ab["first_differing_step"] == 2
    assert ab["first_differing_reward_step"] == 2 and ab["first_differing_advantage_step"] == 2
    # rewards that differ without a difference in advantages leave the weights identical
    bc = pairs[("B-s2", "C-s2")]
    assert bc["first_differing_reward_step"] == 1 and bc["rollouts_with_differing_reward"] == 2
    assert bc["steps_with_differing_rewards"] == 1
    assert bc["first_differing_advantage_step"] is None and bc["steps_with_differing_advantages"] == 0
    assert bc["first_differing_step"] is None and bc["equal_weight_steps"] == 3

    a = doc["rollout_disagreement"]["A-s1"]
    assert a["training_reward"] == "G0_loose" and a["episodes"] == 6 and a["reference"] is False
    assert a["vs"]["G1_exec"] == {"episodes_disagree": 0, "share": 0.0, "steps_with_disagreement": 0}
    assert a["vs"]["G3_hard"] == {"episodes_disagree": 1, "share": 1 / 6, "steps_with_disagreement": 1}
    # the reference run is reported too, and the two maxima are kept apart
    ref = doc["rollout_disagreement"]["Aref-s1"]
    assert ref["reference"] is True and ref["vs"]["G3_hard"]["episodes_disagree"] == 3
    top = doc["max_rollout_disagreement"]
    assert top["non_reference_runs"]["episodes_disagree"] == 2
    assert top["non_reference_runs"]["runs"] == ["B-s2", "C-s2"]
    assert top["all_runs"] == {"episodes_disagree": 3, "runs": ["Aref-s1"], "vs": ["G3_hard"]}

    out = tmp_path / "out"
    monkeypatch.setattr(table_arm_divergence, "require_complete", lambda root: None)  # step logs only, no evals
    assert table_arm_divergence.main(["--runs", str(tmp_path), "--out", str(out)]) == 0
    assert json.loads((out / "arm_divergence.json").read_text())["pairs"] == doc["pairs"]
