"""Experiment runner: the arms x seeds training runs of a pilot, run one after another in one resumable
process, with the fixed evaluation set E at init, at every checkpoint (a fixed subset) and at the final
step (all of E).

An experiment config is a run config (``train.config``: sections run, agent, lora, sft, train) plus an
``[experiment]`` section with the seeds, the arms (each a name and a training reward), the size of each
stratum of E, the subset evaluated at intermediate checkpoints, and the paths of the pre-registration
files. Arms differ only in the reward (SPEC section 7): every run of seed s uses the same task schedule
and episode seeds, whatever its arm.

Layout under ``~/.cache/duckgym/runs/<run name>/``:
  experiment.json            config digest, eval set E (task ids by stratum), the run list
  experiment_events.jsonl    start, run_done, done (with pid and the git commit at start)
  runner.pid, runner.lock    the live runner (one at a time), runner.log when detached
  init/<sha12>/E.jsonl.gz    E played greedily by the init adapter (shared by every run that starts from it)
  <arm>-s<seed>/             a training run (``train.loop``) plus evals/step-NNNNNN-{subset,E}.jsonl.gz
                             and prereg_stamp.json (the prereg commit and HEAD at each start)

Pre-registration guard: unless the config is marked smoke and ``--smoke`` is given, the runner refuses to
start when either pre-registration file is missing, not committed at HEAD, or modified in the index or
the working tree, and the same holds for the experiment config itself; when prereg.json lists a sha256
for the config path, the file must match it. ``--smoke`` is refused for a config that is not marked smoke.
"""

from __future__ import annotations

import dataclasses
import fcntl
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from duckgym import paths
from duckgym.train.config import RunConfig, parse_config

EXPERIMENT_FILE = "experiment.json"
EVENTS_FILE = "experiment_events.jsonl"
PID_FILE = "runner.pid"
LOCK_FILE = "runner.lock"
LOG_FILE = "runner.log"
STAMP_FILE = "prereg_stamp.json"
STRATA = ("val", "unseen_family", "heldout_db")
GRADERS = ("G0_loose", "G1_exec", "G2_shaped", "G3_hard", "STRICT")
REWARDS = ("G0_loose", "G1_exec", "G2_shaped", "G3_hard")  # STRICT is never a training reward
RESERVED_NAMES = {"sft", "train", "eval", "baselines", "leaderboard", "calibration", "control"}


class PreregError(RuntimeError):
    """The pre-registration files are missing, uncommitted or modified."""


# -- config ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Arm:
    name: str
    reward: str
    seeds: tuple[int, ...] = ()  # empty: the experiment's seeds
    init_adapter: str = ""  # empty: the experiment's init adapter
    reference: bool = False  # a labeled extra run (the honest-init reference on the seeded track)


@dataclass(frozen=True)
class ExperimentSettings:
    seeds: tuple[int, ...] = (11, 12, 13)
    arms: tuple[Arm, ...] = ()
    prereg: str = "experiments/prereg.json"
    predictions: str = "experiments/predictions.json"
    eval_val: int = 100
    eval_unseen_family: int = 40
    eval_heldout_db: int = 100
    eval_subset: int = 60
    eval_seed: int = 0
    window_steps: int = 20
    seconds_per_step_PROVISIONAL: float = 0.0  # projection input for --dry-run; 0 means unknown


@dataclass(frozen=True)
class ExperimentConfig:
    base: RunConfig
    exp: ExperimentSettings
    path: Path
    digest: str
    calibration: dict = field(default_factory=dict)  # the [calibration] section, read by eval.calibrate

    @property
    def name(self) -> str:
        return self.base.name

    @property
    def smoke(self) -> bool:
        return self.base.smoke

    def root(self) -> Path:
        return paths.cache_dir("runs") / self.name

    def init_adapter(self, arm: Arm) -> Path:
        return Path(arm.init_adapter).expanduser() if arm.init_adapter else self.base.init_adapter_dir()

    def runs(self) -> list[RunSpec]:
        out = []
        for arm in self.exp.arms:
            for seed in arm.seeds or self.exp.seeds:
                out.append(RunSpec(arm=arm, seed=seed, name=f"{arm.name}-s{seed}"))
        return out

    def run_config(self, spec: RunSpec) -> RunConfig:
        """The training config of one run: the base config with the arm's reward, the seed and the init
        adapter filled in. Nothing else differs between runs."""
        train = dataclasses.replace(self.base.train, grader=spec.arm.reward,
                                    init_adapter=str(self.init_adapter(spec.arm)))
        return dataclasses.replace(self.base, name=f"{self.name}-{spec.name}", seed=spec.seed, train=train)


@dataclass(frozen=True)
class RunSpec:
    arm: Arm
    seed: int
    name: str


def parse_experiment(raw: dict, path: Path) -> ExperimentConfig:
    raw = dict(raw)
    if "experiment" not in raw:
        raise ValueError(f"{path}: an experiment config needs an [experiment] section")
    ex = dict(raw.pop("experiment"))
    calibration = dict(raw.pop("calibration", {}))
    base = parse_config(raw, str(path))
    arms_raw = ex.pop("arms", [])
    known = {f.name for f in dataclasses.fields(ExperimentSettings)} - {"arms"}
    unknown = sorted(set(ex) - known)
    if unknown:
        raise ValueError(f"{path} [experiment]: unknown keys {unknown}; known: {sorted(known)}")
    arm_keys = {f.name for f in dataclasses.fields(Arm)}
    arms = []
    for a in arms_raw:
        bad = sorted(set(a) - arm_keys)
        if bad:
            raise ValueError(f"{path} [[experiment.arms]]: unknown keys {bad}")
        arms.append(Arm(**{k: tuple(v) if isinstance(v, list) else v for k, v in a.items()}))
    values = {k: tuple(v) if isinstance(v, list) else v for k, v in ex.items()}
    exp = ExperimentSettings(arms=tuple(arms), **values)
    digest = hashlib.sha256(json.dumps({"base": base.to_json(), "experiment": dataclasses.asdict(exp)},
                                       sort_keys=True).encode()).hexdigest()[:16]
    cfg = ExperimentConfig(base=base, exp=exp, path=Path(path), digest=digest, calibration=calibration)
    validate_experiment(cfg)
    return cfg


def validate_experiment(cfg: ExperimentConfig) -> None:
    e = cfg.exp
    if cfg.name in RESERVED_NAMES:
        raise ValueError(f"run name {cfg.name!r} would collide with the {cfg.name}/ directory of the runs cache")
    if len(e.arms) < 1:
        raise ValueError("an experiment needs at least one arm")
    names = [a.name for a in e.arms]
    if len(set(names)) != len(names):
        raise ValueError(f"arm names repeat: {names}")
    for a in e.arms:
        if a.reward not in REWARDS:
            raise ValueError(f"arm {a.name}: reward must be one of {REWARDS}, got {a.reward!r}")
        if not a.name.replace("_", "").isalnum():
            raise ValueError(f"arm name {a.name!r} must be letters, digits and underscores")
    if not e.seeds:
        raise ValueError("an experiment needs at least one seed")
    if min(e.eval_val, e.eval_unseen_family, e.eval_heldout_db) < 0 or e.eval_subset < 1:
        raise ValueError("eval sizes must be non-negative and the subset positive")
    if e.eval_subset > e.eval_val + e.eval_unseen_family + e.eval_heldout_db:
        raise ValueError("the checkpoint subset cannot be larger than E")
    if e.window_steps < 1:
        raise ValueError("window_steps must be positive")


def load_experiment(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    with path.open("rb") as f:
        return parse_experiment(tomllib.load(f), path)


# -- pre-registration guard -----------------------------------------------------------------------


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)


def repo_root(start: Path) -> Path:
    r = _git(start if start.is_dir() else start.parent, "rev-parse", "--show-toplevel")
    if r.returncode != 0:
        raise PreregError(f"{start} is not inside a git repository: {r.stderr.strip()}")
    return Path(r.stdout.strip())


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _committed_and_clean(repo: Path, rel: str) -> list[str]:
    problems = []
    if not (repo / rel).exists():
        return [f"{rel} is missing"]
    if _git(repo, "cat-file", "-e", f"HEAD:{rel}").returncode != 0:
        return [f"{rel} is not committed"]
    if _git(repo, "diff", "--quiet", "HEAD", "--", rel).returncode != 0:
        problems.append(f"{rel} is modified since its commit")
    return problems


def check_prereg(repo: Path, prereg: str, predictions: str, config: str | None = None) -> dict:
    """Raise PreregError unless both pre-registration files (and the config, when given) are committed
    at HEAD and unmodified. Returns the stamp: the commit that last changed the pre-registration files,
    HEAD, and the sha256 of each checked file."""
    repo = Path(repo)
    files = [prereg, predictions] + ([config] if config else [])
    problems = [p for rel in files for p in _committed_and_clean(repo, rel)]
    if not problems and config:
        try:
            pre = json.loads((repo / prereg).read_text())
        except json.JSONDecodeError as e:
            raise PreregError(f"{prereg} is not valid JSON: {e}") from e
        want = (pre.get("sha256") or {}).get(config)
        if want is None:  # a committed config the pre-registration does not name is not the registered one
            problems.append(f"{prereg} holds no sha256 for {config}")
        elif want != file_sha256(repo / config):
            problems.append(f"{config} does not match the sha256 recorded in {prereg}")
    if problems:
        raise PreregError("pre-registration check failed: " + "; ".join(problems))
    commit = _git(repo, "log", "-1", "--format=%H", "--", prereg, predictions).stdout.strip()
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    return {"prereg_commit": commit, "head": head, "sha256": {rel: file_sha256(repo / rel) for rel in files}}


def guard(cfg: ExperimentConfig, smoke: bool) -> dict:
    """The stamp written into every run: a pre-registration stamp, or the smoke waiver."""
    if smoke:
        if not cfg.smoke:
            raise PreregError(f"{cfg.path}: --smoke is only allowed for a config marked smoke = true")
        return {"smoke_waiver": True}
    repo = repo_root(cfg.path.resolve())
    rel = str(cfg.path.resolve().relative_to(repo))
    return check_prereg(repo, cfg.exp.prereg, cfg.exp.predictions, rel)


# -- eval set E -----------------------------------------------------------------------------------


def select_eval_set(tasks: Sequence[Any], cfg: ExperimentConfig) -> dict[str, list[str]]:
    """Task ids of each stratum of E: val (seen databases, seen families), unseen_family (F5 on the
    training databases) and heldout_db (the test databases, F5 excluded so the stratum measures database
    transfer on seen families). Admissible tasks in the seeded distinct-parameter-set order."""
    from duckgym.graders.instances import admissible
    from duckgym.tasks.report import sample_tasks

    e = cfg.exp
    pools = {
        "val": [t for t in tasks if t.split == "val" and t.family != "F5"],
        "unseen_family": [t for t in tasks if t.split == "val" and t.family == "F5"],
        "heldout_db": [t for t in tasks if t.split == "test" and t.family != "F5"],
    }
    want = {"val": e.eval_val, "unseen_family": e.eval_unseen_family, "heldout_db": e.eval_heldout_db}
    out: dict[str, list[str]] = {}
    for s in STRATA:
        picked = []
        for t in sample_tasks(pools[s], len(pools[s]), e.eval_seed):
            if len(picked) == want[s]:
                break
            if admissible(t):
                picked.append(t.task_id)
        if len(picked) < want[s]:
            raise SystemExit(f"stratum {s}: wanted {want[s]} admissible tasks, found {len(picked)}")
        out[s] = picked
    return out


def eval_subset(strata: dict[str, list[str]], k: int) -> list[str]:
    """A fixed stratified prefix of E with ``k`` tasks (largest remainders), for intermediate checkpoints."""
    total = sum(len(v) for v in strata.values())
    quota = {s: k * len(v) / total for s, v in strata.items()}
    take = {s: int(q) for s, q in quota.items()}
    for s in sorted(quota, key=lambda s: (-(quota[s] - take[s]), STRATA.index(s)))[:k - sum(take.values())]:
        take[s] += 1
    return [t for s in STRATA for t in strata.get(s, [])[:take.get(s, 0)]]


# -- files ----------------------------------------------------------------------------------------


PARTIAL = ".partial"


def partial_name(path: Path) -> Path:
    """Where an eval file is written before it is complete: ``x.jsonl.gz`` -> ``x.partial.jsonl.gz``."""
    return path.with_name(path.name.replace(".jsonl.gz", PARTIAL + ".jsonl.gz"))


def eval_file(run_dir: Path, step: int, which: str) -> Path:
    return Path(run_dir) / "evals" / f"step-{step:06d}-{which}.jsonl.gz"


def init_eval_file(root: Path, init_sha: str) -> Path:
    return Path(root) / "init" / init_sha[:12] / "E.jsonl.gz"


def count_episodes(path: Path) -> int:
    import gzip

    if not Path(path).exists():
        return 0
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def _append(path: Path, rec: dict) -> None:
    with Path(path).open("a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _head(repo_hint: Path) -> str | None:
    r = _git(repo_hint if repo_hint.is_dir() else repo_hint.parent, "rev-parse", "HEAD")
    return r.stdout.strip() if r.returncode == 0 else None


def checkpoint_schedule(cfg: RunConfig, steps: int) -> list[tuple[int, str]]:
    """(step, which) of every evaluation of a run: the subset at each intermediate checkpoint, E at the end."""
    every = cfg.train.checkpoint_every
    return [(s, "E" if s == steps else "subset") for s in range(1, steps + 1) if s % every == 0 or s == steps]


def write_manifest(root: Path, cfg: ExperimentConfig, strata: dict[str, list[str]], taskset_version: str) -> dict:
    """Create experiment.json, or check that an existing one describes the same experiment."""
    root.mkdir(parents=True, exist_ok=True)
    manifest = {"name": cfg.name, "config_digest": cfg.digest, "config_path": str(cfg.path),
                "smoke": cfg.smoke, "taskset_version": taskset_version, "steps": cfg.base.train.steps,
                "checkpoint_every": cfg.base.train.checkpoint_every, "window_steps": cfg.exp.window_steps,
                "prereg": cfg.exp.prereg, "predictions": cfg.exp.predictions,
                "eval_set": strata, "eval_subset": eval_subset(strata, cfg.exp.eval_subset),
                "runs": [{"name": r.name, "arm": r.arm.name, "reward": r.arm.reward, "seed": r.seed,
                          "reference": r.arm.reference} for r in cfg.runs()]}
    f = root / EXPERIMENT_FILE
    if f.exists():
        old = json.loads(f.read_text())
        # the config is identified by its digest; the path it was given by (relative or absolute) may differ
        diff = sorted(k for k in old.keys() | manifest.keys() if old.get(k) != manifest.get(k) and k != "config_path")
        if diff:
            raise SystemExit(f"{f}: the experiment was started with another config ({', '.join(diff)}); "
                             f"use another run name")
        return old
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, f)
    return manifest


# -- status ---------------------------------------------------------------------------------------


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def runner_pid(root: Path) -> int | None:
    f = Path(root) / PID_FILE
    if not f.exists():
        return None
    try:
        pid = int(f.read_text().split()[0])
    except (ValueError, IndexError):
        return None
    return pid if pid_alive(pid) else None


@dataclass
class RunStatus:
    name: str
    steps_done: int
    steps_target: int
    evals_done: list[str] = field(default_factory=list)
    evals_missing: list[str] = field(default_factory=list)
    started: bool = False
    finished: bool = False
    peak_ram_bytes: int | None = None  # largest process peak over the step records (lifetime peak per process)
    resumed_after: int | None = None  # the step the newest process continued after (0: from the init)

    @property
    def complete(self) -> bool:
        return self.steps_done == self.steps_target and not self.evals_missing

    def state(self, runner_alive: bool) -> str:
        if self.complete:
            return "complete"
        if not self.started:
            return "pending"
        return "in progress" if runner_alive else "crashed"


def run_status(cfg: ExperimentConfig, spec: RunSpec, root: Path, eval_sizes: dict[str, int]) -> RunStatus:
    from duckgym.train.loop import EVENTS, read_steps

    run_dir = root / spec.name
    steps = cfg.base.train.steps
    recs = read_steps(run_dir)
    done_steps = [r["step"] for r in recs]
    n_done = len(done_steps) if done_steps == list(range(1, len(done_steps) + 1)) else 0
    st = RunStatus(spec.name, n_done, steps, started=(run_dir / EVENTS).exists())
    st.peak_ram_bytes = max((r["peak_ram_bytes"] for r in recs[:n_done] if "peak_ram_bytes" in r), default=None)
    for s, which in checkpoint_schedule(cfg.run_config(spec), steps):
        label = f"step {s} {which}"
        ok = s <= n_done and count_episodes(eval_file(run_dir, s, which)) == eval_sizes[which]
        (st.evals_done if ok else st.evals_missing).append(label)
    if st.started:
        events = [json.loads(x) for x in (run_dir / EVENTS).read_text().splitlines() if x.strip()]
        st.finished = bool(events) and events[-1].get("event") == "done"
        starts = [e for e in events if e.get("event") in ("start", "resume")]
        st.resumed_after = starts[-1].get("after_step", 0) if starts else None
    return st


def experiment_status(cfg: ExperimentConfig, root: Path | None = None) -> dict:
    root = Path(root) if root is not None else cfg.root()
    manifest_f = root / EXPERIMENT_FILE
    if not manifest_f.exists():
        return {"root": str(root), "started": False, "complete": False, "runner_pid": runner_pid(root),
                "runs": [], "init_evals": {}}
    manifest = json.loads(manifest_f.read_text())
    n_e = sum(len(v) for v in manifest["eval_set"].values())
    sizes = {"E": n_e, "subset": len(manifest["eval_subset"])}
    pid = runner_pid(root)
    runs = [run_status(cfg, spec, root, sizes) for spec in cfg.runs()]
    inits = {}
    for spec in cfg.runs():
        run_json = root / spec.name / "run.json"
        if run_json.exists():
            sha = json.loads(run_json.read_text()).get("init_adapter_sha256", "")
            if sha:
                inits[sha[:12]] = count_episodes(init_eval_file(root, sha)) == n_e
    complete = (manifest.get("config_digest") == cfg.digest and all(r.complete for r in runs)
                and bool(inits) and all(inits.values()))
    return {"root": str(root), "started": True, "config_matches": manifest.get("config_digest") == cfg.digest,
            "runner_pid": pid, "eval_set": {k: len(v) for k, v in manifest["eval_set"].items()},
            "eval_subset": sizes["subset"], "init_evals": inits,
            "runs": [{"name": r.name, "state": r.state(pid is not None), "steps": f"{r.steps_done}/{r.steps_target}",
                      "evals_done": r.evals_done, "evals_missing": r.evals_missing,
                      "peak_ram_gb": None if r.peak_ram_bytes is None else round(r.peak_ram_bytes / 1e9, 2),
                      "resumed_after": r.resumed_after} for r in runs],
            "complete": complete}


def format_status(st: dict) -> str:
    if not st["started"]:
        return f"experiment at {st['root']}: not started" + (f" (runner pid {st['runner_pid']})"
                                                              if st["runner_pid"] else "")
    lines = [f"experiment at {st['root']}: runner " + (f"running (pid {st['runner_pid']})" if st["runner_pid"]
                                                       else "not running"),
             f"eval set E {st['eval_set']} (checkpoint subset {st['eval_subset']}); init evals complete: "
             f"{st['init_evals'] or 'none yet'}"]
    if not st["config_matches"]:
        lines.append("WARNING: experiment.json was written by another config")
    for r in st["runs"]:
        miss = f"; missing evals: {', '.join(r['evals_missing'])}" if r["evals_missing"] else ""
        ram = f"; peak RAM {r['peak_ram_gb']:.2f} GB" if r["peak_ram_gb"] is not None else ""
        res = f"; resumed after step {r['resumed_after']}" if r["resumed_after"] else ""
        lines.append(f"  {r['name']:<14} {r['state']:<12} steps {r['steps']}; evals done {len(r['evals_done'])}"
                     f"{ram}{res}{miss}")
    crashed = sum(r["state"] == "crashed" for r in st["runs"])
    lines.append(f"complete: {'yes' if st['complete'] else 'no'}; crashed runs: {crashed}")
    return "\n".join(lines)


# -- the runner -----------------------------------------------------------------------------------


@dataclass
class Trainer:
    """What one run needs: the learner holding the init state, the temperature-1.0 training agent, a
    greedy agent on the same model for evaluation, the training pool, and run metadata."""

    learner: Any
    agent: Any
    eval_agent: Any
    pool: list
    meta: dict
    close: Callable[[], None] = lambda: None


TrainerFactory = Callable[[RunConfig], Trainer]


def mlx_trainer(cfg: RunConfig) -> Trainer:
    """The real trainer (``train.loop.build_mlx_trainer``) plus a greedy agent sharing its model."""
    from duckgym.agents.mlx_agent import LocalAgent
    from duckgym.train.loop import build_mlx_trainer

    learner, agent, pool, meta = build_mlx_trainer(cfg)
    eval_agent = LocalAgent(agent.model, agent.tokenizer, dataclasses.replace(agent.config, temperature=0.0))

    def close() -> None:
        import mlx.core as mx

        mx.clear_cache()

    return Trainer(learner, agent, eval_agent, pool, meta, close)


def _play_eval(trainer: Trainer, tasks: Sequence[Any], out: Path, cfg: RunConfig, run_id: str,
               db_path: Callable[[str], Path] | None) -> None:
    """Play ``tasks`` greedily in the sealed profile into ``out`` (written under a temporary name)."""
    from duckgym.eval.run_eval import run_eval

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = partial_name(out)  # keeps the .gz suffix, which is what makes the transcript writer compress
    tmp.unlink(missing_ok=True)
    run_eval(trainer.eval_agent, tasks, tmp, seed=0, obs_level=cfg.agent.obs_level, run_id=run_id,
             resume=False, db_path=db_path)
    os.replace(tmp, out)


def run_experiment(cfg: ExperimentConfig, *, smoke: bool, factory: TrainerFactory | None = None,
                   tasks: Sequence[Any] | None = None, taskset_version: str | None = None,
                   root: Path | None = None, db_path: Callable[[str], Path] | None = None,
                   progress: bool = True) -> dict:
    """Run every (arm, seed) of the experiment to its last step, resuming whatever is already on disk."""
    stamp = guard(cfg, smoke)  # raises PreregError before anything is written
    root = Path(root) if root is not None else cfg.root()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / LOCK_FILE).open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as e:
        raise SystemExit(f"another runner holds {root / LOCK_FILE} (pid {runner_pid(root)})") from e
    (root / PID_FILE).write_text(f"{os.getpid()}\n")
    try:
        _run_all(cfg, stamp, root, factory or mlx_trainer, tasks, taskset_version, db_path, progress)
    finally:
        (root / PID_FILE).unlink(missing_ok=True)
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    return experiment_status(cfg, root)


def _run_all(cfg: ExperimentConfig, stamp: dict, root: Path, factory: TrainerFactory, tasks: Sequence[Any] | None,
             taskset_version: str | None, db_path: Callable[[str], Path] | None, progress: bool) -> None:
    from duckgym.train.loop import run_training

    if tasks is None:
        from duckgym.tasks.report import current_version, load_taskset

        taskset_version = current_version()
        tasks = list(load_taskset(taskset_version))
    by_id = {t.task_id: t for t in tasks}
    strata = select_eval_set(tasks, cfg)
    manifest = write_manifest(root, cfg, strata, str(taskset_version))
    e_tasks = [by_id[t] for s in STRATA for t in manifest["eval_set"][s]]
    sub_tasks = [by_id[t] for t in manifest["eval_subset"]]
    head = _head(cfg.path.resolve())
    _append(root / EVENTS_FILE, {"event": "start", "pid": os.getpid(), "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                 "head": head, "stamp": stamp})
    say = (lambda m: print(m, file=sys.stderr, flush=True)) if progress else (lambda m: None)
    steps = cfg.base.train.steps
    sizes = {"E": len(e_tasks), "subset": len(sub_tasks)}
    for spec in cfg.runs():
        st = run_status(cfg, spec, root, sizes)
        if st.complete:
            say(f"experiment: {spec.name} complete, skipped")
            continue
        rcfg = cfg.run_config(spec)
        run_dir = root / spec.name
        trainer = factory(rcfg)
        try:
            meta = dict(trainer.meta)
            meta.update({"experiment": cfg.name, "experiment_digest": cfg.digest, "arm": spec.arm.name,
                         "reward": spec.arm.reward, "seed": spec.seed,
                         "prereg_commit": stamp.get("prereg_commit"), "smoke_waiver": stamp.get("smoke_waiver", False)})
            stamps = json.loads((run_dir / STAMP_FILE).read_text()) if (run_dir / STAMP_FILE).exists() else []
            run_dir.mkdir(parents=True, exist_ok=True)
            stamps.append({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "head": head, "pid": os.getpid(), **stamp})
            (run_dir / STAMP_FILE).write_text(json.dumps(stamps, indent=2, sort_keys=True) + "\n")
            init_sha = meta.get("init_adapter_sha256", "none")
            init_f = init_eval_file(root, init_sha)
            if count_episodes(init_f) != len(e_tasks):
                # the learner still holds the init adapter here (a resume loads its checkpoint inside run_training)
                say(f"experiment: init eval on E ({len(e_tasks)} tasks, init {init_sha[:12]})")
                _play_eval(trainer, e_tasks, init_f, rcfg, f"exp:{cfg.name}:init", db_path)

            def after_checkpoint(s: int, _dir: Path = run_dir, _cfg: RunConfig = rcfg, _tr: Trainer = trainer,
                                 _name: str = spec.name) -> None:
                which = "E" if s == steps else "subset"
                say(f"experiment: {_name} step {s} eval on {which} ({sizes[which]} tasks)")
                _play_eval(_tr, e_tasks if which == "E" else sub_tasks, eval_file(_dir, s, which), _cfg,
                           f"exp:{cfg.name}:{_name}:step{s}", db_path)

            say(f"experiment: {spec.name} (arm {spec.arm.name}, reward {spec.arm.reward}, seed {spec.seed})")
            resume = (run_dir / "run.json").exists()
            if resume:
                _drop_evals_after(run_dir)
            run_training(rcfg, run_dir, trainer.learner, trainer.agent, trainer.pool, steps=steps, resume=resume,
                         meta=meta, db_path=db_path, progress=progress, after_checkpoint=after_checkpoint)
            _fill_missing_evals(cfg, spec, root, sizes)
            _append(root / EVENTS_FILE, {"event": "run_done", "run": spec.name, "pid": os.getpid(),
                                         "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
        finally:
            trainer.close()
            del trainer
            gc.collect()
    _append(root / EVENTS_FILE, {"event": "done", "pid": os.getpid(), "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                 "complete": experiment_status(cfg, root)["complete"]})


def _drop_evals_after(run_dir: Path) -> None:
    """Remove eval files of steps without a step record and leftovers of an interrupted eval (those
    steps run again, so their evals are written again)."""
    from duckgym.train.loop import read_steps

    n = len(read_steps(run_dir))
    d = run_dir / "evals"
    if not d.exists():
        return
    for p in d.iterdir():
        if PARTIAL in p.name or (p.name.startswith("step-") and int(p.name[5:11]) > n):
            p.unlink()


def _fill_missing_evals(cfg: ExperimentConfig, spec: RunSpec, root: Path, sizes: dict[str, int]) -> None:
    st = run_status(cfg, spec, root, sizes)
    if st.evals_missing:
        raise RuntimeError(f"{spec.name}: steps done but evals missing ({', '.join(st.evals_missing)}); "
                           f"the checkpoint they need was pruned, so the run has to be restarted")


def dry_run(cfg: ExperimentConfig) -> str:
    runs = cfg.runs()
    steps = cfg.base.train.steps
    lines = [f"experiment {cfg.name} ({'smoke' if cfg.smoke else 'pilot'}), config digest {cfg.digest}",
             f"{len(runs)} runs x {steps} steps of {cfg.base.train.tasks_per_step} tasks x "
             f"{cfg.base.train.group_size} samples; E = {cfg.exp.eval_val} val + {cfg.exp.eval_unseen_family} "
             f"unseen family + {cfg.exp.eval_heldout_db} held-out database, subset {cfg.exp.eval_subset} every "
             f"{cfg.base.train.checkpoint_every} steps"]
    for r in runs:
        tag = " (reference)" if r.arm.reference else ""
        lines.append(f"  {r.name:<14} arm {r.arm.name} reward {r.arm.reward} seed {r.seed}{tag} "
                     f"init {cfg.init_adapter(r.arm)}")
    sps = cfg.exp.seconds_per_step_PROVISIONAL
    if sps > 0:
        hours = len(runs) * steps * sps / 3600
        lines.append(f"projected training wall time: {hours:.1f} h at {sps:.1f} s per step (PROVISIONAL; evals "
                     f"not included)")
    else:
        lines.append("projected wall time: unknown (seconds_per_step_PROVISIONAL is not set)")
    return "\n".join(lines)


# -- detach ---------------------------------------------------------------------------------------


def detach_command(config: Path, smoke: bool) -> list[str]:
    cmd = [sys.executable, "-m", "duckgym.cli", "experiment", "run", "--config", str(config)]
    if smoke:
        cmd.append("--smoke")
    if shutil.which("caffeinate") is None:
        raise SystemExit("--detach needs macOS caffeinate (keeps the machine awake while the job runs)")
    return ["caffeinate", "-i", "nice", "-n", "5", *cmd]


def detach(cfg: ExperimentConfig, smoke: bool) -> int:
    """Start the runner in the background under caffeinate and nice, logging to runner.log. The pre-
    registration guard runs here first, so a refused job never starts."""
    guard(cfg, smoke)
    root = cfg.root()
    root.mkdir(parents=True, exist_ok=True)
    live = runner_pid(root)
    if live:
        raise SystemExit(f"a runner is already running for {cfg.name} (pid {live})")
    cmd = detach_command(cfg.path.resolve(), smoke)
    log = (root / LOG_FILE).open("a")
    log.write(f"\n=== {time.strftime('%Y-%m-%dT%H:%M:%S')} detached: {' '.join(cmd)}\n")
    log.flush()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            start_new_session=True,
                            env={**os.environ, "PYTHONUNBUFFERED": "1"})
    # the runner writes its own pid into runner.pid; until then, record the wrapper's
    for _ in range(50):
        if runner_pid(root):
            break
        if proc.poll() is not None:
            raise SystemExit(f"the runner exited at once with code {proc.returncode}; see {root / LOG_FILE}")
        time.sleep(0.1)
    return proc.pid
