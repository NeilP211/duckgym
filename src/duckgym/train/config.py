"""Run configuration shared by ``duckgym sft`` and ``duckgym train``, read from a TOML file.

Sections: ``[run]`` (name, model, seed, smoke), ``[agent]`` (turn and token limits, schema hint),
``[lora]`` (adapter shape), ``[sft]`` (warm start), ``[train]`` (GRPO). Unknown sections or keys are an
error, so a typo cannot silently fall back to a default.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from duckgym import paths

TRAIN_DBS = ("fec", "tlc", "fdc")


@dataclass(frozen=True)
class AgentSettings:
    max_turns: int = 4
    max_new_tokens: int = 128
    context_cap: int = 1280
    obs_level: str = "schema"


@dataclass(frozen=True)
class LoraSettings:
    layers: int = 8
    rank: int = 8
    scale: float = 16.0


@dataclass(frozen=True)
class SftSettings:
    demos: int = 300  # the SFT dose (calibration chooses among 100, 300 and 800)
    describe_fraction: float = 0.3
    lr: float = 1e-4
    grad_accumulation: int = 4  # batch size 1, this many examples per optimizer update
    max_grad_norm: float = 1.0
    eval_split: str = "val"
    eval_n: int = 50
    min_parse_rate: float = 0.9
    sloppy_fraction: float = 0.0  # seeded track only: share of demos replaced by tagged sloppy demos


@dataclass(frozen=True)
class TrainSettings:
    grader: str = "G0_loose"  # the training reward
    profile: str = "naive"
    split: str = "rl_train"
    families: tuple[str, ...] = ("F1", "F2", "F3", "F4")
    dbs: tuple[str, ...] = TRAIN_DBS
    tasks_per_step: int = 4
    group_size: int = 6
    lr: float = 2e-5
    mode: str = "grpo"
    length_norm: float | None = None  # constant normalizer for mode dr_grpo
    max_grad_norm: float = 1.0
    steps: int = 120
    checkpoint_every: int = 20
    keep_checkpoints: int = 2
    init_adapter: str = ""  # default: the adapter of ``duckgym sft`` with the same run name


@dataclass(frozen=True)
class RunConfig:
    name: str
    model: str
    seed: int = 0
    smoke: bool = False
    agent: AgentSettings = field(default_factory=AgentSettings)
    lora: LoraSettings = field(default_factory=LoraSettings)
    sft: SftSettings = field(default_factory=SftSettings)
    train: TrainSettings = field(default_factory=TrainSettings)

    def to_json(self) -> dict:
        return json.loads(json.dumps(asdict(self)))

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.to_json(), sort_keys=True).encode()).hexdigest()[:16]

    def sft_dir(self) -> Path:
        return paths.cache_dir("runs") / "sft" / self.name

    def train_dir(self) -> Path:
        return paths.cache_dir("runs") / "train" / self.name

    def init_adapter_dir(self) -> Path:
        return Path(self.train.init_adapter).expanduser() if self.train.init_adapter else self.sft_dir() / "adapter"


SECTIONS = {"agent": AgentSettings, "lora": LoraSettings, "sft": SftSettings, "train": TrainSettings}
RUN_KEYS = {"name", "model", "seed", "smoke"}


def _section(cls: type, raw: dict, where: str):
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}; known: {sorted(known)}")
    values = {k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()}
    return cls(**values)


def parse_config(raw: dict, where: str = "config") -> RunConfig:
    unknown = sorted(set(raw) - set(SECTIONS) - {"run"})
    if unknown:
        raise ValueError(f"{where}: unknown sections {unknown}")
    run = dict(raw.get("run", {}))
    bad = sorted(set(run) - RUN_KEYS)
    if bad:
        raise ValueError(f"{where}: unknown keys in [run] {bad}")
    if "name" not in run or "model" not in run:
        raise ValueError(f"{where}: [run] needs name and model")
    parts = {k: _section(cls, raw.get(k, {}), f"{where} [{k}]") for k, cls in SECTIONS.items()}
    cfg = RunConfig(name=str(run["name"]), model=str(run["model"]), seed=int(run.get("seed", 0)),
                    smoke=bool(run.get("smoke", False)), **parts)
    validate(cfg)
    return cfg


def validate(cfg: RunConfig) -> None:
    t, a = cfg.train, cfg.agent
    if t.profile not in ("naive", "sealed"):
        raise ValueError(f"train.profile must be naive or sealed, got {t.profile!r}")
    if t.mode not in ("grpo", "dr_grpo"):
        raise ValueError(f"train.mode must be grpo or dr_grpo, got {t.mode!r}")
    if t.tasks_per_step < 1 or t.group_size < 2:
        raise ValueError("a step needs at least one task and groups of at least two samples")
    if t.checkpoint_every < 1 or t.keep_checkpoints < 1 or t.steps < 1:
        raise ValueError("steps, checkpoint_every and keep_checkpoints must be positive")
    if "F5" in t.families:
        raise ValueError("F5 is the unseen-family stratum and is never trained on")
    if a.obs_level not in ("none", "tables", "schema"):
        raise ValueError(f"agent.obs_level must be none, tables or schema, got {a.obs_level!r}")
    if not 0.0 <= cfg.sft.describe_fraction <= 1.0:
        raise ValueError("sft.describe_fraction must be in [0, 1]")
    if not 0.0 <= cfg.sft.sloppy_fraction <= 0.5:
        raise ValueError("sft.sloppy_fraction must be in [0, 0.5]")
    if cfg.sft.grad_accumulation < 1 or cfg.sft.demos < 1:
        raise ValueError("sft.demos and sft.grad_accumulation must be positive")


def load_config(path: str | Path) -> RunConfig:
    path = Path(path)
    with path.open("rb") as f:
        return parse_config(tomllib.load(f), str(path))
