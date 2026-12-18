"""Local model registry and weight fetch.

``configs/models_local.toml`` names each local model and pins its Hugging Face repo to a commit hash.
Weights are downloaded once into ``~/.cache/duckgym/hf`` (the hub cache layout) and loaded from the
local snapshot afterwards, so a run never follows a moving branch. Nothing here imports MLX.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from duckgym import paths

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "models_local.toml"
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    repo: str
    revision: str
    license: str
    bytes: int = 0
    chat_template_kwargs: dict = field(default_factory=dict)


def load_models(config: Path | None = None) -> dict[str, ModelSpec]:
    """Every model in the registry, by short name. A revision must be a full 40-character commit hash."""
    path = Path(config or DEFAULT_CONFIG)
    data = tomllib.loads(path.read_text())
    out: dict[str, ModelSpec] = {}
    for name, entry in (data.get("models") or {}).items():
        missing = {"repo", "revision", "license"} - set(entry)
        if missing:
            raise ValueError(f"{path}: model {name!r} lacks {sorted(missing)}")
        if not COMMIT_RE.match(entry["revision"]):
            raise ValueError(f"{path}: model {name!r} revision must be a pinned commit hash, got {entry['revision']!r}")
        out[name] = ModelSpec(name=name, repo=entry["repo"], revision=entry["revision"], license=entry["license"],
                              bytes=int(entry.get("bytes", 0)),
                              chat_template_kwargs=dict(entry.get("chat_template_kwargs") or {}))
    return out


def get_model(name: str, config: Path | None = None) -> ModelSpec:
    models = load_models(config)
    if name not in models:
        raise KeyError(f"unknown model {name!r}; known: {', '.join(sorted(models))}")
    return models[name]


def hub_cache() -> Path:
    return paths.cache_dir("hf") / "hub"


def fetch_model(spec: ModelSpec) -> Path:
    """Local snapshot directory of the pinned revision, downloading it on first use (public repo, no token)."""
    from huggingface_hub import snapshot_download

    kwargs = dict(repo_id=spec.repo, revision=spec.revision, cache_dir=str(hub_cache()))
    try:
        return Path(snapshot_download(local_files_only=True, **kwargs))
    except Exception:  # noqa: BLE001 - not cached yet (the hub raises several error types)
        return Path(snapshot_download(token=False, **kwargs))
