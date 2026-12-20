"""Experiment runner: config, run list, eval schedule and status without a model; and, with the tiny MLX
model on the fixture database, a two-arm experiment run end to end, resumed, and read by the analysis."""

from __future__ import annotations

import dataclasses
import gzip
import json
from pathlib import Path

import pytest

from duckgym.eval import experiment as ex
from duckgym.train.config import load_config
from tests.conftest import f1_fixture_task

REPO = Path(__file__).resolve().parents[1]
SMOKE = REPO / "configs" / "smoke_experiment.toml"


def test_smoke_experiment_config():
    cfg = ex.load_experiment(SMOKE)
    assert cfg.smoke and cfg.name == "smoke" and cfg.base.train.steps == 4
    assert [(r.name, r.arm.reward, r.seed) for r in cfg.runs()] == [("A-s0", "G0_loose", 0), ("B-s0", "G3_hard", 0)]
    a, b = (cfg.run_config(r) for r in cfg.runs())
    # the runs differ in the reward and their names only
    assert a.train.grader == "G0_loose" and b.train.grader == "G3_hard"
    assert dataclasses.replace(a.train, grader="x") == dataclasses.replace(b.train, grader="x")
    assert a.agent == b.agent and a.lora == b.lora and a.seed == b.seed and a.model == b.model
    sft = load_config(REPO / "configs" / "smoke.toml").sft_dir()
    assert a.init_adapter_dir() == b.init_adapter_dir() == sft / "adapter"
    assert ex.checkpoint_schedule(a, 4) == [(2, "subset"), (4, "E")]
    text = ex.dry_run(cfg)
    assert "A-s0" in text and "B-s0" in text and "unknown" in text


def _raw(**exp):
    return {"run": {"name": "x", "model": "m"},
            "experiment": {"seeds": [11, 12], "arms": [{"name": "A", "reward": "G0_loose"}]} | exp}


def test_experiment_config_is_strict():
    cfg = ex.parse_experiment(_raw(), Path("x.toml"))
    assert [r.name for r in cfg.runs()] == ["A-s11", "A-s12"]
    for bad, match in [(_raw(sedes=[1]), "unknown keys"), (_raw(arms=[{"name": "A", "reward": "STRICT"}]), "reward"),
                       (_raw(arms=[{"name": "A", "reward": "G0_loose"}, {"name": "A", "reward": "G3_hard"}]), "repeat"),
                       (_raw(arms=[]), "at least one arm"), (_raw(eval_subset=1000), "subset")]:
        with pytest.raises(ValueError, match=match):
            ex.parse_experiment(bad, Path("x.toml"))
    with pytest.raises(ValueError, match="collide"):
        ex.parse_experiment(_raw() | {"run": {"name": "train", "model": "m"}}, Path("x.toml"))
    ref = ex.parse_experiment(_raw(arms=[{"name": "A", "reward": "G0_loose"},
                                         {"name": "Aref", "reward": "G0_loose", "seeds": [11], "reference": True,
                                          "init_adapter": "/tmp/honest"}]), Path("x.toml"))
    assert [r.name for r in ref.runs()] == ["A-s11", "A-s12", "Aref-s11"]
    assert ref.run_config(ref.runs()[2]).init_adapter_dir() == Path("/tmp/honest")
    assert ex.parse_experiment(_raw(), Path("x.toml")).digest != ref.digest


def test_eval_subset_is_a_stratified_prefix():
    strata = {"val": [f"v{i}" for i in range(100)], "unseen_family": [f"u{i}" for i in range(40)],
              "heldout_db": [f"h{i}" for i in range(100)]}
    sub = ex.eval_subset(strata, 60)
    assert len(sub) == 60 and sub[:25] == strata["val"][:25]
    assert sum(t.startswith("u") for t in sub) == 10 and sum(t.startswith("h") for t in sub) == 25
    assert ex.eval_subset({"val": ["a", "b"], "unseen_family": ["c"], "heldout_db": ["d"]}, 3) == ["a", "c", "d"]


def test_manifest_accepts_the_same_config_given_by_another_path(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO)
    strata = {"val": ["a", "b"], "unseen_family": ["c"], "heldout_db": ["d", "e"]}
    ex.write_manifest(tmp_path, ex.load_experiment(Path("configs/smoke_experiment.toml")), strata, "v")
    ex.write_manifest(tmp_path, ex.load_experiment(SMOKE), strata, "v")  # the detached runner gets an absolute path
    with pytest.raises(SystemExit, match="another config"):
        ex.write_manifest(tmp_path, ex.load_experiment(SMOKE), {**strata, "val": ["a"]}, "v")


def test_status_before_anything_ran(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKGYM_CACHE", str(tmp_path))
    st = ex.experiment_status(ex.load_experiment(SMOKE))
    assert not st["started"] and not st["complete"]
    assert "not started" in ex.format_status(st)


def test_status_shows_peak_ram_and_the_resume_point(tmp_path):
    cfg = ex.load_experiment(SMOKE)
    strata = {"val": ["a", "b"], "unseen_family": ["c"], "heldout_db": ["d", "e"]}
    ex.write_manifest(tmp_path, cfg, strata, "v")
    run = tmp_path / "A-s0"
    run.mkdir()
    events = [{"event": "start", "after_step": 0}, {"event": "resume", "after_step": 2}]
    (run / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    peaks = [1.5e9, 2.41e9, 2.2e9]
    (run / "steps.jsonl").write_text("".join(json.dumps({"step": i + 1, "peak_ram_bytes": p}) + "\n"
                                             for i, p in enumerate(peaks)))
    st = ex.experiment_status(cfg, tmp_path)
    a, b = st["runs"]
    assert a["steps"] == "3/4" and a["peak_ram_gb"] == 2.41 and a["resumed_after"] == 2
    assert b["peak_ram_gb"] is None and b["resumed_after"] is None
    text = ex.format_status(st)
    assert "A-s0" in text and "peak RAM 2.41 GB" in text and "resumed after step 2" in text
    assert "peak RAM" not in text.splitlines()[-2]  # B-s0 has no step yet


def test_detach_command_wraps_the_runner_in_caffeinate_and_nice(monkeypatch):
    monkeypatch.setattr(ex.shutil, "which", lambda name: "/usr/bin/" + name)
    cmd = ex.detach_command(SMOKE, smoke=True)
    assert cmd[:5] == ["caffeinate", "-i", "nice", "-n", "5"]
    assert cmd[-4:] == ["run", "--config", str(SMOKE), "--smoke"]
    monkeypatch.setattr(ex.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="caffeinate"):
        ex.detach_command(SMOKE, smoke=True)


# -- end to end with the tiny model ---------------------------------------------------------------


@pytest.fixture(scope="module")
def task(fixture_db, tmp_path_factory):
    with f1_fixture_task(fixture_db, tmp_path_factory.mktemp("exp")) as t:
        yield t


def _experiment(tmp_path: Path) -> ex.ExperimentConfig:
    text = SMOKE.read_text().replace('name = "smoke"', 'name = "exptest"')
    text = text.replace("eval_subset = 4", "eval_subset = 3").replace("steps = 4", "steps = 2")
    text = text.replace("checkpoint_every = 2", "checkpoint_every = 1")
    text = text.replace('obs_level = "schema"', 'obs_level = "none"').replace("max_new_tokens = 128",
                                                                              "max_new_tokens = 200")
    text = text.replace("context_cap = 1280", "context_cap = 100000").replace("max_turns = 4", "max_turns = 2")
    f = tmp_path / "exp.toml"
    f.write_text(text)
    return ex.load_experiment(f)


def test_two_arms_run_end_to_end_and_resume(task, tmp_path, monkeypatch):
    pytest.importorskip("mlx.core")
    import mlx.optimizers as optim

    from duckgym.agents.mlx_agent import AgentConfig, LocalAgent
    from duckgym.train import loop
    from scripts.table_pilot import build, missing_fields
    from tests.test_grpo import ChatMLTokenizer
    from tests.test_train_loop import SeededPolicy
    from tests.tiny_lm import TinyLM

    cfg = _experiment(tmp_path)
    pool = [dataclasses.replace(task, task_id=f"rl{i}", split="rl_train") for i in range(3)]
    evals = [dataclasses.replace(task, task_id=f"e{i}", split="val") for i in range(4)]
    strata = {"val": ["e0", "e1"], "unseen_family": ["e2"], "heldout_db": ["e3"]}
    monkeypatch.setattr(ex, "select_eval_set", lambda tasks, cfg: strata)
    built = []

    def factory(rcfg):
        model = TinyLM(vocab=128, dim=16, layers=1, heads=1, max_len=4096, seed=3)
        model.embed.freeze()
        model.pos.freeze()
        learner = loop.Learner(model, optim.Adam(learning_rate=rcfg.train.lr), max_grad_norm=1.0)
        a = rcfg.agent
        ac = AgentConfig(max_turns=a.max_turns, max_new_tokens=a.max_new_tokens, context_cap=a.context_cap,
                         temperature=1.0)
        agent = LocalAgent(SeededPolicy(task.reference_sql), ChatMLTokenizer(), ac)
        greedy = LocalAgent(SeededPolicy(task.reference_sql), ChatMLTokenizer(), dataclasses.replace(ac, temperature=0))
        built.append(rcfg.train.grader)
        return ex.Trainer(learner, agent, greedy, pool, {"init_adapter_sha256": "ab" * 32})

    root = tmp_path / "runs"
    st = ex.run_experiment(cfg, smoke=True, factory=factory, tasks=pool + evals, taskset_version="fixture",
                           root=root, progress=False)
    assert st["complete"] and built == ["G0_loose", "G3_hard"]
    assert [r["state"] for r in st["runs"]] == ["complete", "complete"]
    for run in ("A-s0", "B-s0"):
        d = root / run
        assert [r["step"] for r in loop.read_steps(d)] == [1, 2]
        meta = json.loads((d / "run.json").read_text())
        assert meta["reward"] == ("G0_loose" if run == "A-s0" else "G3_hard") and meta["smoke_waiver"] is True
        assert meta["config"]["train"]["grader"] == meta["reward"]
        with gzip.open(ex.eval_file(d, 1, "subset"), "rt") as f:
            assert len([x for x in f if x.strip()]) == 3  # subset of 3 from E of 4
        assert ex.count_episodes(ex.eval_file(d, 2, "E")) == 4
        assert json.loads((d / ex.STAMP_FILE).read_text())[0]["smoke_waiver"] is True
    assert ex.count_episodes(ex.init_eval_file(root, "ab" * 32)) == 4
    events = [json.loads(x)["event"] for x in (root / ex.EVENTS_FILE).read_text().splitlines()]
    assert events == ["start", "run_done", "run_done", "done"]
    assert not (root / ex.PID_FILE).exists()

    # the same steps in both arms: one task schedule and one set of episode seeds per seed
    a, b = (loop.read_steps(root / r) for r in ("A-s0", "B-s0"))
    assert [r["tasks"] for r in a] == [r["tasks"] for r in b]
    assert [[e["seed"] for e in r["episodes"]] for r in a] == [[e["seed"] for e in r["episodes"]] for r in b]

    # a second invocation finds everything complete and builds nothing
    built.clear()
    st = ex.run_experiment(cfg, smoke=True, factory=factory, tasks=pool + evals, taskset_version="fixture",
                           root=root, progress=False)
    assert st["complete"] and built == []

    # an interrupted run (B lost its last step and its final eval) is resumed from its checkpoint
    lines = (root / "B-s0" / loop.STEP_LOG).read_text().splitlines()
    (root / "B-s0" / loop.STEP_LOG).write_text(lines[0] + "\n")
    ex.eval_file(root / "B-s0", 2, "E").rename(ex.partial_name(ex.eval_file(root / "B-s0", 2, "E")))
    st = ex.experiment_status(cfg, root)
    assert not st["complete"] and st["runs"][1]["state"] == "crashed"
    st = ex.run_experiment(cfg, smoke=True, factory=factory, tasks=pool + evals, taskset_version="fixture",
                           root=root, progress=False)
    assert st["complete"] and built == ["G3_hard"]
    assert [r["step"] for r in loop.read_steps(root / "B-s0")] == [1, 2]
    assert not ex.partial_name(ex.eval_file(root / "B-s0", 2, "E")).exists()
    assert loop.compare_steps(b, loop.read_steps(root / "B-s0"), [1, 2]) == []

    # another config may not reuse the directory
    other = ex.parse_experiment({**_raw(), "run": {"name": "exptest", "model": "m", "smoke": True}}, cfg.path)
    with pytest.raises(SystemExit, match="another config"):
        ex.run_experiment(other, smoke=True, factory=factory, tasks=pool + evals, taskset_version="fixture",
                          root=root, progress=False)

    endpoints, cross = build(root)
    assert missing_fields(endpoints) == []
    assert set(cross["runs"]) == {"A-s0", "B-s0"} and endpoints["H2"]["comparison"]["n_seeds"] == 1
