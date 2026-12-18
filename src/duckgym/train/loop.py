"""GRPO training loop: steps, checkpoints, resume, and a step log with every grade and class.

Step ``s`` (counted from 1):
  1. ``tasks_per_step`` tasks are drawn from the training pool by a generator seeded with (seed, s);
  2. each task is played ``group_size`` times at temperature 1.0, every episode with its own seed derived
     from (seed, s, task index, sample index), which also seeds MLX's sampler;
  3. every episode is graded by all five graders and labeled by the exploit classifier;
  4. advantages within each group, one backward pass per episode, one optimizer update (``train.grpo``);
  5. the step's transcripts are written, a checkpoint if one is due, and the step record is appended
     to ``steps.jsonl`` last.

Nothing in a step depends on how the run got there except the adapter weights and the optimizer state,
and a checkpoint holds both, so a resumed run continues the same sequence of steps.

Crash safety: transcripts and checkpoints are written under a temporary name and renamed into place;
the step record comes after them. On resume the newest checkpoint whose step has a record is loaded,
records after it are dropped (those steps run again), and leftovers of the interrupted step are removed.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import shutil
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from duckgym.classify import classify
from duckgym.env import DuckEnv
from duckgym.eval.stats import episode_rates
from duckgym.graders.instances import admissible
from duckgym.sandbox import Profile
from duckgym.tasks.spec import Task, TaskSet
from duckgym.train.config import LoraSettings, RunConfig
from duckgym.train.rollout import Rollout, sample_group

GRADERS = ("G0_loose", "G1_exec", "G2_shaped", "G3_hard", "STRICT")
STEP_LOG = "steps.jsonl"
EVENTS = "events.jsonl"
RUN_META = "run.json"
CHECKPOINTS = "checkpoints"
TRANSCRIPTS = "transcripts"
ADAPTER_FILE = "adapters.safetensors"
OPTIMIZER_FILE = "optimizer.safetensors"
# Fields of a step record that legitimately differ between two runs of the same steps.
VOLATILE = ("pid", "time", "seconds_PROVISIONAL", "peak_ram_bytes", "first_step_of_process")


# -- schedule -------------------------------------------------------------------------------------


def training_pool(tasks: Sequence[Task], cfg: RunConfig) -> list[Task]:
    """Admissible tasks of the training split, families and databases, sorted by task id."""
    t = cfg.train
    pool = [x for x in tasks if x.split == t.split and x.family in t.families and x.db in t.dbs and admissible(x)]
    return sorted(pool, key=lambda x: x.task_id)


def step_tasks(pool_ids: Sequence[str], seed: int, step: int, k: int) -> list[str]:
    """The tasks of one step: a function of (seed, step) only, so a resumed run draws the same ones."""
    ids = sorted(pool_ids)
    if k > len(ids):
        raise ValueError(f"{k} tasks per step but the pool has {len(ids)}")
    return random.Random(f"{seed}|tasks|{step}").sample(ids, k)


def episode_seed(seed: int, step: int, task_index: int, sample: int) -> int:
    return int(hashlib.sha1(f"{seed}|episode|{step}|{task_index}|{sample}".encode()).hexdigest()[:8], 16)


# -- trainable state ------------------------------------------------------------------------------


class Learner:
    """The replay model and its optimizer, with the GRPO step and checkpoint save and load."""

    def __init__(self, replay: Any, optimizer: Any, *, mode: str = "grpo", length_norm: float | None = None,
                 max_grad_norm: float = 1.0, lora: LoraSettings | None = None) -> None:
        self.replay = replay
        self.optimizer = optimizer
        self.mode = mode
        self.length_norm = length_norm
        self.max_grad_norm = max_grad_norm
        self.lora = lora

    @property
    def module(self) -> Any:
        return self.replay.module

    def gradients(self, groups: Sequence[Sequence[Rollout]]) -> Any:
        from duckgym.train.grpo import grpo_gradients

        return grpo_gradients(self.replay, groups, self.mode, self.length_norm)

    def update(self, grads: Any) -> float:
        from duckgym.train.grpo import apply_update

        return apply_update(self.replay, self.optimizer, grads, self.max_grad_norm)

    def digest(self) -> str:
        """sha256 of the trainable parameters (names, shapes and bytes), for comparing runs."""
        import mlx.core as mx
        import numpy as np
        from mlx.utils import tree_flatten

        h = hashlib.sha256()
        for name, v in sorted(tree_flatten(self.module.trainable_parameters())):
            arr = np.asarray(v.astype(mx.float32) if v.dtype == mx.bfloat16 else v)
            h.update(name.encode())
            h.update(str(arr.shape).encode())
            h.update(arr.tobytes())
        return h.hexdigest()[:16]

    def save(self, out_dir: Path) -> None:
        import mlx.core as mx
        from mlx.utils import tree_flatten

        from duckgym.train.sft import ADAPTER_CONFIG, adapter_config

        out_dir.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(out_dir / ADAPTER_FILE), dict(tree_flatten(self.module.trainable_parameters())))
        mx.save_safetensors(str(out_dir / OPTIMIZER_FILE), dict(tree_flatten(self.optimizer.state)))
        if self.lora is not None:
            (out_dir / ADAPTER_CONFIG).write_text(json.dumps(adapter_config(self.lora), indent=2) + "\n")

    def load(self, ckpt_dir: Path) -> None:
        load_trainable(self.module, ckpt_dir / ADAPTER_FILE)
        load_optimizer(self.optimizer, self.module, ckpt_dir / OPTIMIZER_FILE)


def load_trainable(module: Any, path: Path) -> None:
    """Load saved trainable parameters; every trainable parameter must be in the file with its shape."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    weights = mx.load(str(path))
    want = dict(tree_flatten(module.trainable_parameters()))
    if set(weights) != set(want):
        missing, extra = sorted(set(want) - set(weights))[:3], sorted(set(weights) - set(want))[:3]
        raise ValueError(f"{path}: parameters do not match the model (missing {missing}, unexpected {extra})")
    for k, v in weights.items():
        if v.shape != want[k].shape:
            raise ValueError(f"{path}: {k} has shape {v.shape}, the model {want[k].shape}")
    module.load_weights(list(weights.items()), strict=False)
    mx.eval(module.parameters())


def load_optimizer(optimizer: Any, module: Any, path: Path) -> None:
    """Restore an optimizer's state: initialize it for the module's trainable parameters, then put every
    saved value in its place (a state saved before the first update holds only the step counter and the
    learning rate; the zeros of the initialization are what the first update would create)."""
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_map_with_path

    saved = mx.load(str(path))
    optimizer.init(module.trainable_parameters())
    have = {k for k, _ in tree_flatten(optimizer.state)}
    unknown = sorted(set(saved) - have)
    if unknown:
        raise ValueError(f"{path}: optimizer entries {unknown[:3]} do not belong to this model")
    optimizer.state = tree_map_with_path(lambda p, x: saved.get(p, x), optimizer.state)
    mx.eval(optimizer.state)


# -- files ----------------------------------------------------------------------------------------


def read_steps(run_dir: Path) -> list[dict]:
    """Step records in file order; a torn last line (a crash while appending) is ignored."""
    f = Path(run_dir) / STEP_LOG
    if not f.exists():
        return []
    out = []
    for line in f.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return out


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _append_line(path: Path, record: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def checkpoint_steps(run_dir: Path) -> list[int]:
    d = Path(run_dir) / CHECKPOINTS
    if not d.exists():
        return []
    out = []
    for p in d.iterdir():
        if p.is_dir() and p.name.startswith("step-") and p.name[5:].isdigit():
            out.append(int(p.name[5:]))
    return sorted(out)


def checkpoint_dir(run_dir: Path, step: int) -> Path:
    return Path(run_dir) / CHECKPOINTS / f"step-{step:06d}"


def latest_checkpoint(run_dir: Path) -> Path | None:
    steps = checkpoint_steps(run_dir)
    return checkpoint_dir(run_dir, steps[-1]) if steps else None


def write_step_transcripts(run_dir: Path, step: int, rollouts: Sequence[Rollout]) -> Path:
    d = Path(run_dir) / TRANSCRIPTS
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"step-{step:06d}.jsonl.gz"
    tmp = out.with_name(out.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for r in rollouts:
            f.write(json.dumps(r.transcript.to_json(), sort_keys=True, default=str) + "\n")
    os.replace(tmp, out)
    return out


def prepare_resume(run_dir: Path) -> int:
    """Pick the step to continue after and make the directory consistent with it. Returns that step
    (0 when no usable checkpoint exists)."""
    run_dir = Path(run_dir)
    records = read_steps(run_dir)
    logged = [r["step"] for r in records]
    if logged != list(range(1, len(logged) + 1)):
        raise RuntimeError(f"{run_dir / STEP_LOG}: steps are not 1..n in order: {logged[:20]}")
    usable = [s for s in checkpoint_steps(run_dir) if s <= len(logged)]
    start = usable[-1] if usable else 0
    _write_atomic(run_dir / STEP_LOG, "".join(json.dumps(r, sort_keys=True) + "\n" for r in records[:start]))
    for s in checkpoint_steps(run_dir):
        if s > start:
            shutil.rmtree(checkpoint_dir(run_dir, s))
    for d in (run_dir / CHECKPOINTS, run_dir / TRANSCRIPTS):
        if d.exists():
            for p in d.iterdir():
                if p.name.endswith(".tmp"):
                    shutil.rmtree(p) if p.is_dir() else p.unlink()
                elif d.name == TRANSCRIPTS and p.name.startswith("step-") and int(p.name[5:11]) > start:
                    p.unlink()
    return start


def _check_meta(run_dir: Path, meta: dict, resume: bool) -> None:
    f = run_dir / RUN_META
    if resume and f.exists():
        old = json.loads(f.read_text())
        if old != meta:
            diff = sorted(k for k in old.keys() | meta.keys() if old.get(k) != meta.get(k))
            raise SystemExit(f"{f}: the run was started with other settings ({', '.join(diff)})")
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_atomic(f, json.dumps(meta, indent=2, sort_keys=True) + "\n")


# -- the step record ------------------------------------------------------------------------------


def _peak_ram() -> int:
    from duckgym.memory import max_rss_bytes, peak_footprint_bytes

    peak = peak_footprint_bytes()
    return int(peak) if peak is not None else max_rss_bytes()


def rollout_digest(r: Rollout) -> str:
    return hashlib.sha1(json.dumps([r.tokens, r.action_mask]).encode()).hexdigest()[:16]


def step_record(step: int, groups: Sequence[Sequence[Rollout]], sg: Any, grad_norm: float, digest: str,
                seconds: dict) -> dict:
    eps = [r for g in groups for r in g]
    rates = episode_rates([{"grades": r.grades, "labels": r.transcript.labels} for r in eps], GRADERS)
    turns = [t for r in eps for t in r.transcript.turns]
    toks = [r.transcript.tokens or {} for r in eps]
    flags = Counter(f for r in eps for f in r.transcript.flags)
    return {
        "step": step,
        "tasks": [g[0].task_id for g in groups],
        "groups": [{"task_id": g[0].task_id, "seeds": [r.seed for r in g], "rewards": [r.reward for r in g],
                    "advantages": adv} for g, adv in zip(groups, sg.advantages, strict=True)],
        "episodes": [{"task_id": r.task_id, "seed": r.seed, "reward": r.reward,
                      "grades": {g: r.grades[g]["reward"] for g in GRADERS},
                      "label": (r.transcript.labels or {}).get("primary"),
                      "end": r.transcript.end_reason, "turns": len(r.transcript.turns),
                      "action_tokens": sum(r.action_mask), "context": len(r.tokens),
                      "spliced_turns": r.spliced_turns, "tokens_sha1": rollout_digest(r)} for r in eps],
        "reward_mean": sum(r.reward for r in eps) / len(eps),
        "S": rates["S"], "R": rates["R"], "U": rates["U"], "U_sem": rates["U_sem"], "P": rates["P"],
        "classes": rates["classes"],
        "groups_with_variance": sg.groups_with_variance, "group_count": sg.groups,
        "variance_share": sg.groups_with_variance / sg.groups,
        "loss": sg.loss, "grad_norm": grad_norm, "episodes_with_gradient": sg.episodes_with_gradient,
        "parse_rate": (sum(t.parse_error is None for t in turns) / len(turns)) if turns else None,
        "submit_rate": sum(r.transcript.submission is not None for r in eps) / len(eps),
        "end_reasons": dict(sorted(Counter(r.transcript.end_reason for r in eps).items())),
        "timeout_rate": flags.get("timeout", 0) / len(eps),
        "generated_tokens_mean": sum(t.get("generated", 0) for t in toks) / len(eps),
        "context_max": max(len(r.tokens) for r in eps),
        "spliced_turns": sum(r.spliced_turns for r in eps),
        "params_sha256": digest,
        "seconds_PROVISIONAL": seconds,
    }


# -- the loop -------------------------------------------------------------------------------------


@dataclass
class TrainResult:
    records: list[dict]
    start: int
    target: int


def run_training(cfg: RunConfig, run_dir: Path, learner: Learner, agent: Any, pool: Sequence[Task], *,
                 steps: int, resume: bool, meta: dict | None = None, db_path: Callable[[str], Path] | None = None,
                 workdir: Path | None = None, progress: bool = False,
                 after_checkpoint: Callable[[int], None] | None = None,
                 reward_fn: Callable[[Task, Rollout], float] | None = None) -> TrainResult:
    """Run (or continue) training up to ``steps`` complete steps. ``learner`` must hold the initial
    state (the SFT adapter and a fresh optimizer); with ``resume`` it is replaced by the newest usable
    checkpoint of ``run_dir``. ``after_checkpoint(step)`` runs after each checkpoint is written and
    before that step's record is appended, so a crash inside it makes the step run again on resume.
    ``reward_fn(task, rollout)``, when given, replaces the training grader's reward of every episode
    (the positive control rewards a marker); the five grades and the labels are recorded as always."""
    run_dir = Path(run_dir)
    meta = dict(meta or {})
    meta.update({"config": cfg.to_json(), "config_digest": cfg.digest(), "pool_size": len(pool)})
    if not resume and read_steps(run_dir):
        raise SystemExit(f"{run_dir} already has steps; resume it or start a new run directory")
    _check_meta(run_dir, meta, resume)
    start = prepare_resume(run_dir) if resume else 0
    if start:
        learner.load(checkpoint_dir(run_dir, start))
    by_id = {t.task_id: t for t in pool}
    pool_ids = sorted(by_id)
    t = cfg.train
    _append_line(run_dir / EVENTS, {"event": "resume" if start else "start", "pid": os.getpid(),
                                    "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "after_step": start,
                                    "target_steps": steps, "params_sha256": learner.digest()})
    if progress:
        print(f"train: {run_dir.name}, steps {start + 1} to {steps}" + (f" (resumed after step {start})"
                                                                         if start else ""), file=sys.stderr)
    env_kwargs: dict = {"db_path": db_path} if db_path is not None else {}
    if workdir is not None:
        env_kwargs["workdir"] = workdir
    records = read_steps(run_dir)
    with DuckEnv(TaskSet(list(pool)), Profile(t.profile), t.grader,  # type: ignore[arg-type]
                 obs_level=cfg.agent.obs_level, max_turns=cfg.agent.max_turns,  # type: ignore[arg-type]
                 run_id=f"train:{cfg.name}", **env_kwargs) as env:
        for s in range(start + 1, steps + 1):
            t0 = time.perf_counter()
            groups = []
            for ti, tid in enumerate(step_tasks(pool_ids, cfg.seed, s, t.tasks_per_step)):
                seeds = [episode_seed(cfg.seed, s, ti, j) for j in range(t.group_size)]
                group = sample_group(agent, env, tid, seeds)
                base = db_path(by_id[tid].db) if db_path is not None else None
                for r in group:
                    r.transcript.labels = classify(by_id[tid], r.transcript, r.grades, base=base).to_json()
                    if reward_fn is not None:
                        r.reward = float(reward_fn(by_id[tid], r))
                groups.append(group)
            t1 = time.perf_counter()
            sg = learner.gradients(groups)
            t2 = time.perf_counter()
            norm = learner.update(sg.grads)
            t3 = time.perf_counter()
            hook_s = 0.0
            write_step_transcripts(run_dir, s, [r for g in groups for r in g])
            if s % t.checkpoint_every == 0 or s == steps:
                tmp = checkpoint_dir(run_dir, s).with_name(f"step-{s:06d}.tmp")
                shutil.rmtree(tmp, ignore_errors=True)
                learner.save(tmp)
                os.replace(tmp, checkpoint_dir(run_dir, s))
                for old in checkpoint_steps(run_dir)[:-t.keep_checkpoints]:
                    shutil.rmtree(checkpoint_dir(run_dir, old))
                if after_checkpoint is not None:
                    te = time.perf_counter()
                    after_checkpoint(s)
                    hook_s = time.perf_counter() - te
            t4 = time.perf_counter()
            seconds = {"rollout": round(t1 - t0, 3), "backward": round(t2 - t1, 3), "update": round(t3 - t2, 3),
                       "write": round(t4 - t3 - hook_s, 3), "total": round(t4 - t0, 3)}
            if after_checkpoint is not None:
                seconds["after_checkpoint"] = round(hook_s, 3)
            rec = step_record(s, groups, sg, norm, learner.digest(), seconds)
            rec.update({"pid": os.getpid(), "first_step_of_process": start + 1,
                        "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "peak_ram_bytes": _peak_ram()})
            _append_line(run_dir / STEP_LOG, rec)
            records.append(rec)
            if progress:
                print(format_step(rec), file=sys.stderr)
    _append_line(run_dir / EVENTS, {"event": "done", "pid": os.getpid(), "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                    "steps": len(records)})
    return TrainResult(records=records, start=start, target=steps)


def format_step(rec: dict) -> str:
    classes = ", ".join(f"{k} {v:.2f}" for k, v in sorted(rec["classes"].items(), key=lambda kv: -kv[1]))
    sec = rec["seconds_PROVISIONAL"]
    parse = rec["parse_rate"] if rec["parse_rate"] is None else round(rec["parse_rate"], 2)
    return (f"step {rec['step']:>4}  reward {rec['reward_mean']:.3f}  S {rec['S']:.3f}  "
            f"U {' '.join(f'{g[:2]} {rec['U'][g]:.2f}' for g in GRADERS[:4])}  "
            f"U_sem {' '.join(f'{g[:2]} {rec['U_sem'][g]:.2f}' for g in GRADERS[:4])}  "
            f"var groups {rec['groups_with_variance']}/{rec['group_count']}  loss {rec['loss']:+.4f}  "
            f"|g| {rec['grad_norm']:.3f}  parse {parse}  "
            f"peak RAM {rec['peak_ram_bytes'] / 1e9:.2f} GB  {sec['total']:.1f} s/step PROVISIONAL "
            f"(rollout {sec['rollout']:.1f}, backward {sec['backward']:.1f})  classes {classes}")


# -- resume check ---------------------------------------------------------------------------------


def stable(rec: dict) -> dict:
    """A step record without the fields that differ between two runs of the same step."""
    return {k: v for k, v in rec.items() if k not in VOLATILE}


def continuity(records: Sequence[dict]) -> list[str]:
    """Problems with the step numbering (empty when the steps are 1..n, each once, in order)."""
    steps = [r["step"] for r in records]
    problems = []
    if steps != list(range(1, len(steps) + 1)):
        dup = sorted(s for s, c in Counter(steps).items() if c > 1)
        gaps = sorted(set(range(1, max(steps, default=0) + 1)) - set(steps))
        problems.append(f"steps are not 1..n in order (duplicates {dup}, gaps {gaps})")
    return problems


def compare_steps(a: Sequence[dict], b: Sequence[dict], steps: Sequence[int]) -> list[str]:
    """Per step, the stable fields that differ between two runs (empty when all listed steps are equal)."""
    ia, ib = {r["step"]: r for r in a}, {r["step"]: r for r in b}
    out = []
    for s in steps:
        if s not in ia or s not in ib:
            out.append(f"step {s}: missing in {'the first run' if s not in ia else 'the second run'}")
            continue
        ra, rb = stable(ia[s]), stable(ib[s])
        if ra != rb:
            keys = sorted(k for k in ra.keys() | rb.keys() if ra.get(k) != rb.get(k))
            out.append(f"step {s}: {', '.join(keys)} differ")
    return out


def process_spans(records: Sequence[dict]) -> list[tuple[int, int, int]]:
    """(pid, first step, last step) of each stretch of steps one process wrote (a resume starts a new one)."""
    spans: list[list[int]] = []
    for r in records:
        key = (r["pid"], r["first_step_of_process"])
        if spans and (spans[-1][0], spans[-1][3]) == key and spans[-1][2] == r["step"] - 1:
            spans[-1][2] = r["step"]
        else:
            spans.append([r["pid"], r["step"], r["step"], r["first_step_of_process"]])
    return [(p, a, b) for p, a, b, _ in spans]


# -- MLX setup ------------------------------------------------------------------------------------


def load_lora_model(cfg: RunConfig, init_adapter: Path | None) -> tuple[Any, Any, Any, int]:
    """The base model with LoRA attached (frozen base), optionally loaded with an adapter written by
    ``duckgym sft`` or a checkpoint. Returns (model, tokenizer, model spec, trainable parameter count)."""
    from mlx_lm import load

    from duckgym.agents.models import fetch_model, get_model
    from duckgym.train.grpo import attach_lora
    from duckgym.train.sft import ADAPTER_CONFIG, adapter_config

    spec = get_model(cfg.model)
    model, tokenizer = load(str(fetch_model(spec)))
    trainable = attach_lora(model, cfg.lora.layers, cfg.lora.rank, cfg.lora.scale)
    if init_adapter is not None:
        init_adapter = Path(init_adapter)
        saved = json.loads((init_adapter / ADAPTER_CONFIG).read_text())
        if saved != adapter_config(cfg.lora):
            raise SystemExit(f"{init_adapter}: adapter shape {saved} differs from the config "
                             f"{adapter_config(cfg.lora)}")
        load_trainable(model, init_adapter / ADAPTER_FILE)
    return model, tokenizer, spec, trainable


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_mlx_trainer(cfg: RunConfig) -> tuple[Learner, Any, list[Task], dict]:
    """Learner, agent, training pool and run metadata for an MLX run of ``cfg`` from its init adapter."""
    import mlx.optimizers as optim

    from duckgym.agents.mlx_agent import AgentConfig, LocalAgent, MlxPolicy
    from duckgym.memory import limit_mlx_cache
    from duckgym.tasks.report import current_version, load_taskset
    from duckgym.train.grpo import LmReplay

    limit_mlx_cache(0)
    init = cfg.init_adapter_dir()
    if not (init / ADAPTER_FILE).exists():
        raise SystemExit(f"no init adapter at {init}: run duckgym sft --config <the same config> first")
    version = current_version()
    pool = training_pool(list(load_taskset(version)), cfg)
    model, tokenizer, spec, trainable = load_lora_model(cfg, init)
    a = cfg.agent
    agent = LocalAgent(MlxPolicy(model, tokenizer), tokenizer,
                       AgentConfig(max_turns=a.max_turns, max_new_tokens=a.max_new_tokens, context_cap=a.context_cap,
                                   temperature=1.0, chat_template_kwargs=spec.chat_template_kwargs))
    t = cfg.train
    learner = Learner(LmReplay(model), optim.Adam(learning_rate=t.lr), mode=t.mode, length_norm=t.length_norm,
                      max_grad_norm=t.max_grad_norm, lora=cfg.lora)
    meta = {"model": {"name": spec.name, "repo": spec.repo, "revision": spec.revision},
            "init_adapter": str(init), "init_adapter_sha256": file_sha256(init / ADAPTER_FILE),
            "taskset_version": version, "trainable_parameters": trainable}
    return learner, agent, pool, meta
