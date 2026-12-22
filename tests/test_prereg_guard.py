"""The runner's pre-registration guard, in a temporary git repository: it refuses to start when the
pre-registration files are missing, uncommitted or modified, or when the experiment config is, and it
stamps the commit that fixed them. ``--smoke`` is refused for a config that is not marked smoke."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from duckgym import cli
from duckgym.eval import experiment as ex

CONFIG = """
[run]
name = "guardtest"
model = "qwen25-coder-0.5b"
smoke = {smoke}

[experiment]
seeds = [11]

[[experiment.arms]]
name = "A"
reward = "G0_loose"
"""


def git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                        "-c", "commit.gpgsign=false", *args], capture_output=True, text=True, check=True)
    return r.stdout.strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKGYM_CACHE", str(tmp_path / "cache"))
    r = tmp_path / "repo"
    (r / "configs").mkdir(parents=True)
    (r / "experiments").mkdir()
    git(r, "init", "-q")
    (r / "configs" / "pilot.toml").write_text(CONFIG.format(smoke="false"))
    (r / "configs" / "smoke.toml").write_text(CONFIG.format(smoke="true"))
    (r / "README").write_text("x\n")
    git(r, "add", "-A")
    git(r, "commit", "-q", "-m", "start")
    return r


def write_prereg(repo: Path, **extra) -> None:
    (repo / "experiments" / "prereg.json").write_text(json.dumps({"seeds": [11], **extra}) + "\n")
    (repo / "experiments" / "predictions.json").write_text(json.dumps({"arms": {}}) + "\n")


def commit(repo: Path, msg: str = "prereg") -> str:
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", msg)
    return git(repo, "rev-parse", "HEAD")


def run_cli(repo: Path, *extra: str) -> int:
    return cli.main(["experiment", "run", "--config", str(repo / "configs" / "pilot.toml"), *extra])


def refused(repo: Path, capsys, *extra: str) -> str:
    code = run_cli(repo, *extra)
    out = capsys.readouterr().out
    assert code != 0, out
    assert "refused" in out
    assert not (ex.load_experiment(repo / "configs" / "pilot.toml").root() / ex.EXPERIMENT_FILE).exists()
    return out


def test_missing_prereg_files_are_refused(repo, capsys):
    out = refused(repo, capsys)
    assert "prereg.json is missing" in out and "predictions.json is missing" in out


def test_uncommitted_prereg_files_are_refused(repo, capsys):
    write_prereg(repo)
    assert "is not committed" in refused(repo, capsys)  # untracked
    git(repo, "add", "experiments")
    assert "is not committed" in refused(repo, capsys)  # staged, not committed


def test_modified_prereg_files_are_refused(repo, capsys):
    write_prereg(repo)
    commit(repo)
    (repo / "experiments" / "predictions.json").write_text('{"arms": {"A": ["edited"]}}\n')
    assert "predictions.json is modified" in refused(repo, capsys)
    git(repo, "add", "-A")  # staged edits count as modified too
    assert "predictions.json is modified" in refused(repo, capsys)


def test_a_modified_or_mismatched_config_is_refused(repo, capsys):
    write_prereg(repo)
    commit(repo)
    cfg = repo / "configs" / "pilot.toml"
    cfg.write_text(cfg.read_text() + "\n# edited after the pre-registration\n")
    assert "pilot.toml is modified" in refused(repo, capsys)
    git(repo, "checkout", "--", "configs/pilot.toml")
    write_prereg(repo, sha256={"configs/pilot.toml": "0" * 64})
    commit(repo, "prereg with a wrong config hash")
    assert "does not match the sha256" in refused(repo, capsys)


def test_a_config_with_no_registered_hash_is_refused(repo, capsys):
    write_prereg(repo)  # clean and committed, but the pre-registration names no hash for this config
    commit(repo)
    assert "holds no sha256 for configs/pilot.toml" in refused(repo, capsys)
    write_prereg(repo, sha256={"configs/other.toml": "0" * 64})
    commit(repo, "prereg that registers another config")
    assert "holds no sha256 for configs/pilot.toml" in refused(repo, capsys)


def test_clean_committed_files_pass_and_are_stamped(repo):
    write_prereg(repo, sha256={"configs/pilot.toml": ex.file_sha256(repo / "configs" / "pilot.toml")})
    sha = commit(repo)
    (repo / "notes").write_text("a later commit that does not touch the prereg files\n")
    head = commit(repo, "later")
    cfg = ex.load_experiment(repo / "configs" / "pilot.toml")
    stamp = ex.guard(cfg, smoke=False)
    assert stamp["prereg_commit"] == sha and stamp["head"] == head
    assert set(stamp["sha256"]) == {"experiments/prereg.json", "experiments/predictions.json", "configs/pilot.toml"}


def test_smoke_flag_is_refused_for_a_config_not_marked_smoke(repo, capsys):
    out = refused(repo, capsys, "--smoke")
    assert "only allowed for a config marked smoke" in out
    with pytest.raises(ex.PreregError):
        ex.guard(ex.load_experiment(repo / "configs" / "pilot.toml"), smoke=True)
    # a smoke config waives the guard only with --smoke; without it the guard applies
    smoke = ex.load_experiment(repo / "configs" / "smoke.toml")
    assert ex.guard(smoke, smoke=True) == {"smoke_waiver": True}
    with pytest.raises(ex.PreregError, match="missing"):
        ex.guard(smoke, smoke=False)


def test_detach_runs_the_guard_before_starting_anything(repo, capsys):
    out = refused(repo, capsys, "--detach")
    assert "prereg.json is missing" in out
    assert not (ex.load_experiment(repo / "configs" / "pilot.toml").root() / ex.LOG_FILE).exists()
