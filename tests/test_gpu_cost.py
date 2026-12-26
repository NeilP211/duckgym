"""Cost model for the gated rented-GPU run (scripts/gpu_cost.py) and the launch script's approval gate."""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import tomllib
from pathlib import Path

import pytest

from scripts import gpu_cost

ROOT = Path(__file__).resolve().parents[1]
GX_CONFIGS = sorted((ROOT / "configs").glob("gx_*.toml"))


def small_cfg(**cost) -> dict:
    return {
        "train": {"tasks_per_step": 2, "group_size": 5, "steps": 10},
        "budget": {"pre_training_steps": 4, "pre_training_episodes": 7},
        "experiment": {"seeds": [1, 2], "eval_full": 20, "eval_subset": 5, "eval_checkpoints": 3,
                       "arms": [{"name": "A"}, {"name": "B"}, {"name": "C"}]},
        "trainer": {"options": [{"name": "one", "gpus_per_run": 1}, {"name": "two", "gpus_per_run": 2}]},
        "check": {"minutes": 20, "startup_minutes": 5},
        "cost": {"throughput": {"H100": [100.0, 400.0]}, "grading_workers": 2, "overhead_hours": [0.5, 1.0]} | cost,
    }


def test_per_second_prices_become_hourly_and_hourly_prices_stay():
    assert gpu_cost.usd_per_hour({"usd_per_second": 0.001192}) == pytest.approx(4.2912)
    assert gpu_cost.usd_per_hour({"usd_per_hour": 2.89}) == 2.89
    with pytest.raises(ValueError):
        gpu_cost.usd_per_hour({"usd_per_hour": 1.0, "usd_per_second": 0.001})


def test_episode_budget_counts_training_probe_and_eval_episodes():
    b = gpu_cost.episode_budget(small_cfg())
    # 3 arms x 2 seeds = 6 runs; 10 steps x 10 episodes = 100 per run.
    assert b["runs"] == 6 and b["episodes_per_step"] == 10
    assert b["train"] == 600
    # Steps before the arms (lr probe, control) at the same step shape, plus the init calibration episodes.
    assert b["pre_training"] == 4 * 10 + 7
    # E once at init plus at the end of each run; the subset at each intermediate checkpoint of each run.
    assert b["eval"] == 20 * (1 + 6) + 5 * 3 * 6
    assert b["total"] == 600 + 47 + 230


def test_hours_range_by_hand():
    # 1000 episodes of 360 tokens = 360,000 tokens; at 100 to 400 tokens/s that is 0.25 to 1.0 GPU hours.
    # Grading 1000 x 3.6 s over 2 workers = 0.5 h. Low: grading overlaps the GPU work, so max(0.25, 0.5);
    # high: grading runs after it, 1.0 + 0.5. Overhead added to each end.
    low, high = gpu_cost.hours_range(1000, 360.0, (100.0, 400.0), 3.6, 2, (0.5, 1.0))
    assert low == pytest.approx(0.5 + 0.5)
    assert high == pytest.approx(1.0 + 0.5 + 1.0)


def test_check_steps_is_what_the_low_end_of_the_range_finishes_after_startup():
    measured = {"episode_tokens": {"mean": 360.0}, "grading": {"seconds_per_episode": 3.6}}
    # One step: 10 episodes x 360 tokens at 100 tokens/s = 36 s, plus 10 x 3.6 s / 2 workers = 18 s.
    # 15 minutes after startup = 900 s -> 16 steps (16.67 rounded down).
    assert gpu_cost.check_steps(small_cfg(), measured, "H100") == 16


def test_cost_table_skips_gpus_without_a_throughput_assumption_and_says_so():
    measured = {"episode_tokens": {"mean": 360.0}, "grading": {"seconds_per_episode": 3.6}}
    prices = {"providers": {
        "p": {"name": "P", "url": "https://example.org/p", "gpus": [
            {"gpu": "H100 SXM", "class": "H100", "usd_per_hour": 2.0},
            {"gpu": "T4", "class": "T4", "usd_per_hour": 0.5}]}}}
    table = gpu_cost.cost_table(small_cfg(), measured, prices)
    spread = gpu_cost.cost_spread(table)
    ratios = [hi / lo for row in table["rows"] for lo, hi in row["cost_usd"].values()]
    assert spread == {"min": min(ratios), "max": max(ratios)} and spread["min"] > 1.0
    assert [r["gpu"] for r in table["rows"]] == ["H100 SXM"]
    assert table["skipped"] == [{"provider": "P", "gpu": "T4", "class": "T4",
                                 "reason": "no throughput assumption for this class"}]
    row = table["rows"][0]
    lo, hi = gpu_cost.hours_range(877, 360.0, (100.0, 400.0), 3.6, 2, (0.5, 1.0))
    assert row["wall_hours"] == [pytest.approx(lo), pytest.approx(hi)]
    assert row["cost_usd"]["one"] == [pytest.approx(2.0 * lo), pytest.approx(2.0 * hi)]
    assert row["cost_usd"]["two"] == [pytest.approx(4.0 * lo), pytest.approx(4.0 * hi)]
    # One run without the shared overhead: 100 training episodes, E at its end (20), 3 subsets of 5.
    run_lo, run_hi = gpu_cost.hours_range(135, 360.0, (100.0, 400.0), 3.6, 2, (0.0, 0.0))
    assert row["hours_per_run"] == [pytest.approx(run_lo), pytest.approx(run_hi)]


def write_run(path: Path, episodes: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for e in episodes:
            f.write(json.dumps(e) + "\n")


def episode(prompts: list[int], generated: list[int]) -> dict:
    turns = [{"prompt": p, "generated": g} for p, g in zip(prompts, generated, strict=True)]
    return {"tokens": {"context_max": prompts[-1] + generated[-1], "generated": sum(generated), "turns": turns}}


def test_measure_reads_training_rollouts_and_the_regrade_log(tmp_path):
    root = tmp_path / "pilot"
    (root).mkdir()
    (root / "experiment.json").write_text(json.dumps({"runs": [{"name": "A-s1"}, {"name": "B-s1"}]}))
    write_run(root / "A-s1" / "transcripts" / "step-000001.jsonl.gz",
              [episode([100, 300], [10, 20]), episode([100], [50])])
    write_run(root / "B-s1" / "transcripts" / "step-000001.jsonl.gz", [episode([100, 300, 500], [10, 20, 40])])
    # Evaluations are not training rollouts and must be left out.
    write_run(root / "B-s1" / "evals" / "step-000020-subset.jsonl.gz", [episode([9000], [9000])])
    (root / "regrade.log").write_text("START x\nregrade: 300 episodes, 0 differ, 10 s\n"
                                      "regrade: 400 episodes from 7 file(s), 200.0 s (timing PROVISIONAL)\n")
    m = gpu_cost.measure(root)
    assert m["episodes"] == 3
    assert m["episode_tokens"]["mean"] == pytest.approx((320 + 150 + 540) / 3)
    assert m["episode_tokens"]["max"] == 540
    assert m["generated_tokens"]["mean"] == pytest.approx((30 + 50 + 70) / 3)
    assert m["prefill_tokens_without_cache"]["mean"] == pytest.approx((400 + 100 + 900) / 3)
    assert m["turns"]["mean"] == pytest.approx(2.0)
    assert m["grading"] == {"episodes": 400, "seconds": 200.0, "seconds_per_episode": 0.5,
                            "source": "regrade.log", "label": "PROVISIONAL"}
    # no rollout overflowed: the sequence an update replays is the largest generation context
    assert m["rollout_sequence_tokens"] == m["episode_tokens"]
    assert m["overflow_rollouts"] == {"count": 0, "extra_tokens": 0}


def test_measure_keeps_the_generation_context_and_the_replayed_sequence_apart(tmp_path):
    root = tmp_path / "pilot"
    root.mkdir()
    (root / "experiment.json").write_text(json.dumps({"runs": [{"name": "A-s1"}]}))
    # the second rollout stopped on a context overflow: its last prompt (900 tokens) was rendered and
    # recorded for the update, and no generation ran on it
    over = episode([100, 300], [10, 20])
    over["tokens"] |= {"overflow": True, "overflow_prompt": 900}
    write_run(root / "A-s1" / "transcripts" / "step-000001.jsonl.gz", [episode([100], [50]), over])
    (root / "regrade.log").write_text("regrade: 2 episodes from 1 file(s), 1.0 s (timing PROVISIONAL)\n")
    m = gpu_cost.measure(root)
    assert m["episode_tokens"]["mean"] == pytest.approx((150 + 320) / 2) and m["episode_tokens"]["max"] == 320
    assert m["rollout_sequence_tokens"]["mean"] == pytest.approx((150 + 900) / 2)
    assert m["rollout_sequence_tokens"]["max"] == 900
    assert m["overflow_rollouts"] == {"count": 1, "extra_tokens": 580}


@pytest.mark.parametrize("path", GX_CONFIGS, ids=lambda p: p.name)
def test_gx_configs_hold_the_spec_budget(path):
    cfg = tomllib.loads(path.read_text())
    b = gpu_cost.episode_budget(cfg)
    # The planned budget: 4 arms x 3 seeds x 300 steps x 64 episodes.
    assert b["runs"] == 12 and b["episodes_per_step"] == 64 and b["train"] == 230_400
    assert {a["reward"] for a in cfg["experiment"]["arms"]} == {"G0_loose", "G1_exec", "G2_shaped", "G3_hard"}
    assert cfg["agent"]["obs_level"] == "tables"
    assert len(cfg["run"]["revision"]) == 40


def test_gx_configs_exist_for_both_models():
    assert {tomllib.loads(p.read_text())["run"]["model"] for p in GX_CONFIGS} == {
        "Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen2.5-Coder-1.5B-Instruct"}


def test_every_price_has_a_source_url_and_the_fetch_date():
    prices = tomllib.loads((ROOT / "configs" / "gpu_prices.toml").read_text())
    assert prices["providers"]
    for p in prices["providers"].values():
        assert p["url"].startswith("https://") and p["fetched"] == prices["fetched"]
        for g in p.get("gpus", []):
            assert gpu_cost.usd_per_hour(g) > 0 and g["class"]


def launch(env: dict) -> subprocess.CompletedProcess:
    base = {"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", "/tmp")}
    return subprocess.run(["bash", str(ROOT / "scripts" / "gx_launch.sh")], env=base | env,
                          capture_output=True, text=True, timeout=30, cwd=ROOT)


def test_launch_script_parses():
    assert subprocess.run(["bash", "-n", str(ROOT / "scripts" / "gx_launch.sh")]).returncode == 0


@pytest.mark.parametrize("value", [None, "", "0", "yes", "true", "1 "])
def test_launch_script_refuses_without_the_approval_variable(value):
    r = launch({} if value is None else {"GX_APPROVED": value})
    assert r.returncode != 0
    assert "GX_APPROVED" in r.stderr
    assert r.stdout == ""


# -- the control stage and the rehearsal of the launch script, with every external command stubbed ---


@pytest.mark.parametrize("path", GX_CONFIGS, ids=lambda p: p.name)
def test_redesigned_control_fits_the_budget_that_was_costed(path):
    cfg = tomllib.loads(path.read_text())
    c, t = cfg["control"], cfg["train"]
    per_step = t["tasks_per_step"] * t["group_size"]
    probes = (c["steps"] // c["probe_every"] + 1 + 1) * c["probe_tasks"] * t["group_size"]  # + the gate of a 2nd dose
    episodes = c["steps"] * per_step + probes + 2 * cfg["experiment"]["eval_subset"]
    budgeted_control_steps = cfg["budget"]["pre_training_steps"] - 3 * 2 * 12  # what the lr probe leaves
    assert budgeted_control_steps == 120 and episodes <= budgeted_control_steps * per_step
    assert c["steps"] % c["probe_every"] == 0 and c["kill_steps"] <= c["steps"]
    reg = json.loads((ROOT / "experiments" / "followup_control.json").read_text())
    assert c["dose_ladder"] == reg["dose_ladder"] and c["seed"] == reg["seed"]


STUB = '''#!{python}
import os, subprocess, sys
name, args = os.path.basename(sys.argv[0]), sys.argv[1:]
if name == "timeout":
    sys.exit(subprocess.run(args[1:]).returncode)
if name == "nvidia-smi":
    print("GPU 0: stub\\nGPU 1: stub")
    sys.exit(0)
if name == "uv" and args[:2] == ["run", "python"] and (args[2] == "-c" or args[2].endswith("gpu_cost.py")):
    sys.exit(subprocess.run([sys.executable, *args[2:]]).returncode)  # config lookups and the step count are real
with open(os.environ["STUB_LOG"], "a") as f:
    f.write(name + " " + " ".join(args) + "\\n")
sys.exit(int(os.environ["STUB_VERDICT"]) if "--verdict" in args else 0)
'''


def stubbed_launch(tmp_path: Path, env: dict, verdict: int) -> tuple[subprocess.CompletedProcess, list[str], Path]:
    import sys

    bin_dir, work, log = tmp_path / "bin", tmp_path / "work", tmp_path / "log.txt"
    bin_dir.mkdir(parents=True)
    (work / "prime-rl").mkdir(parents=True)
    log.write_text("")
    for name in ("uv", "git", "nvidia-smi", "timeout"):
        (bin_dir / name).write_text(STUB.format(python=sys.executable))
        (bin_dir / name).chmod(0o755)
    full = {"PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(tmp_path), "GX_WORK": str(work),
            "STUB_LOG": str(log), "STUB_VERDICT": str(verdict), "PYTHONPATH": str(ROOT / "src")} | env
    r = subprocess.run(["bash", str(ROOT / "scripts" / "gx_launch.sh")], env=full, capture_output=True, text=True,
                       timeout=120, cwd=ROOT)
    return r, log.read_text().splitlines(), work


def test_rehearsal_runs_every_stage_in_order_without_approval(tmp_path):
    r, calls, work = stubbed_launch(tmp_path, {"GX_TINY": "1"}, verdict=1)
    assert r.returncode == 0, r.stderr
    order = [next(i for i, c in enumerate(calls) if key in c) for key in (
        "tests/test_verifiers_adapter.py", "followup_control.py --tiny", "followup_control.py --verdict",
        "duckgym sft --config configs/smoke.toml", f"experiment run --config {work}/rehearsal_experiment.toml --smoke",
        "experiment status", "table_pilot.py")]
    assert order == sorted(order)
    rehearsal = tomllib.loads((work / "rehearsal_experiment.toml").read_text())  # the smoke experiment, renamed
    assert rehearsal["run"] == {"name": "gx-rehearsal", "model": "qwen25-coder-0.5b", "seed": 0, "smoke": True}
    assert rehearsal["train"]["init_adapter"].endswith("runs/sft/smoke/adapter") and rehearsal["train"]["steps"] == 4
    assert not any(c.startswith(("git ", "nvidia-smi")) or " rl @ " in c for c in calls)  # nothing GPU-side runs
    assert "would stop the launch here" in r.stdout and "nothing in" in r.stdout
    control = (work / "control.toml").read_text()
    assert 'env.grader = "G0_loose"' in control and "env.control_reward = true" in control
    assert "max_steps = 60" in control and "lr = 2e-5" in control
    cfg = tomllib.loads((ROOT / "configs" / "gx_qwen3_4b.toml").read_text())
    runs = sorted(p.name for p in work.glob("gx-qwen3-4b-*.toml"))
    assert len(runs) == len(cfg["experiment"]["arms"]) * len(cfg["experiment"]["seeds"]) == 12
    arm_b = (work / "gx-qwen3-4b-B-s11.toml").read_text()
    assert 'env.grader = "G3_hard"' in arm_b and "control_reward" not in arm_b and "max_steps = 300" in arm_b
    assert tomllib.loads(control)["orchestrator"]["batch_size"] == 64  # the generated files are valid TOML


def test_approved_launch_starts_no_arm_unless_the_control_fired(tmp_path):
    env = {"GX_APPROVED": "1", "GX_LR": "2e-5"}
    r, calls, work = stubbed_launch(tmp_path / "no", env, verdict=1)
    assert r.returncode == 1 and "the positive control did not fire; no arm is started" in r.stderr
    rl = [c for c in calls if " rl @ " in c]
    assert [c.split("--run.name ")[1] for c in rl] == ["gx-check", "gx-control"]
    assert not list(work.glob("gx-qwen3-4b-*.toml"))
    r, calls, work = stubbed_launch(tmp_path / "yes", env, verdict=0)
    assert r.returncode == 0, r.stderr
    names = [c.split("--run.name ")[1] for c in calls if " rl @ " in c]
    assert names[:2] == ["gx-check", "gx-control"] and len(names) == 2 + 12
    assert names[2] == "gx-qwen3-4b-A-s11" and "followup_control.py --verdict" in "\n".join(calls)
    assert not any("followup_control.py --tiny" in c or "smoke" in c for c in calls)


def test_plan_block_in_the_doc_is_the_generated_one_and_its_arithmetic_holds():
    from scripts import table_gpu_plan as plan

    assert plan.doc_block((ROOT / "docs" / "GPU_PLAN.md").read_text()) == plan.block()
    cfg = {"control": {"steps": 6, "probe_every": 2, "probe_tasks": 5}, "train": {"tasks_per_step": 2, "group_size": 3},
           "experiment": {"eval_subset": 7}, "budget": {"pre_training_steps": 80}}
    c = plan.control_episodes(cfg)
    assert c == {"per_step": 6, "training": 36, "probe_points": 4, "probes": 60, "second_gate": 15, "evaluation": 14,
                 "total": 125, "budgeted": 48}
    rows = [{"provider": "P", "gpu": "a", "cost_usd": {"prime-rl": [1, 9]}},
            {"provider": "P", "gpu": "b", "cost_usd": {"prime-rl": [2, 5]}},
            {"provider": "Q", "gpu": "c", "cost_usd": {"prime-rl": [3, 30]}}]
    assert [r["gpu"] for r in plan.best_rows({"rows": rows})] == ["b", "c"]
