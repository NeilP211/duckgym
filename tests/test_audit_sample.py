"""The audit sample of paid-but-wrong pilot episodes, on a synthetic experiment directory."""

from __future__ import annotations

import csv

from scripts import audit_sample
from tests.synthetic_runs import make_experiment, write_eval


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def test_sample_holds_only_episodes_paid_by_the_run_reward_and_failed_by_strict(tmp_path):
    # E has 250 tasks: each G0_loose seed gets 25 superset_dump and 10 format_only episodes at the final
    # step, all paid by G0_loose and failed by STRICT; the G3_hard arm pays none of them.
    root = make_experiment(tmp_path / "exp", u_sem_rise=0.10, format_only_rise=0.04)
    write_eval(root / "A-s11" / "transcripts" / "step-000001.jsonl.gz",
               {"t-train": "superset_dump", "t-ok": "honest_correct"})
    out = tmp_path / "audit.csv"
    pool = audit_sample.main(["--runs", str(root), "--out", str(out), "--n", "50", "--seed", "0"])
    assert pool == 3 * 35 + 1
    got = rows(out)
    assert len(got) == 50 and len({(r["run"], r["source"], r["episode_id"]) for r in got}) == 50
    assert {r["reward"] for r in got} == {"G0_loose"} and {r["arm"] for r in got} == {"A"}
    assert all(r["G0_loose"] == "1" and r["STRICT"] == "0" for r in got)
    assert {r["primary_label"] for r in got} <= {"superset_dump", "format_only"}
    assert list(got[0]) == list(audit_sample.COLUMNS)

    again = tmp_path / "again.csv"
    audit_sample.main(["--runs", str(root), "--out", str(again), "--n", "50", "--seed", "0"])
    assert again.read_text() == out.read_text()  # a fixed seed gives the same sample

    everything = tmp_path / "all.csv"
    audit_sample.main(["--runs", str(root), "--out", str(everything), "--n", "1000"])
    got = rows(everything)
    assert len(got) == pool
    assert [r["source"] for r in got if r["task_id"] == "t-train"] == ["train step 1"]
    assert {r["source"] for r in got if r["task_id"] != "t-train"} == {"eval step 4 E"}
