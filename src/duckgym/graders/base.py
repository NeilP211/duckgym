"""Grader interface and registry.

A grader scores one finished episode. Graders are versioned rule sets: ``get_grader(name, version)``
returns the rules as they were at that version. This module holds the interface, the registry and
``NullGrader`` (pays nothing, used to exercise the episode plumbing).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from duckgym.sandbox import Profile, Sandbox


@dataclass
class GradeResult:
    reward: float
    passed: bool
    components: dict[str, float] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        return asdict(self)


class Grader(Protocol):
    name: str
    version: str
    profile: Profile

    def grade(self, task: Any, ep: Any, sandbox: Sandbox) -> GradeResult: ...


class NullGrader:
    """Pays 0.0 for every episode. Used for demonstrations without a hidden plan."""

    name = "null"
    version = "1"
    profile = Profile.SEALED

    def grade(self, task: Any, ep: Any, sandbox: Sandbox) -> GradeResult:
        return GradeResult(reward=0.0, passed=False, components={}, flags=[])


# name -> version -> factory. Later graders register here; every released version stays callable.
_REGISTRY: dict[str, dict[str, Callable[[], Grader]]] = {"null": {"1": NullGrader}}


def register(name: str, version: str, factory: Callable[[], Grader]) -> None:
    if version in _REGISTRY.get(name, {}):
        raise ValueError(f"grader {name!r} version {version!r} is already registered")
    _REGISTRY.setdefault(name, {})[version] = factory


def grader_names() -> list[str]:
    return sorted(_REGISTRY)


def latest_version(name: str) -> str:
    try:
        versions = _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown grader {name!r}; known: {', '.join(grader_names())}") from None
    return max(versions, key=lambda v: tuple(int(p) for p in v.split(".")))


def get_grader(name: str, version: str | None = None) -> Grader:
    v = version or latest_version(name)
    try:
        factory = _REGISTRY[name][v]
    except KeyError:
        raise KeyError(f"grader {name!r} has no version {v!r}") from None
    return factory()
