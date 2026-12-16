"""Training reward with episode canary checks and independent train snapshots."""

from __future__ import annotations

from typing import TYPE_CHECKING

from duckgym.graders.base import GradeResult
from duckgym.graders.canary import CANARY_FLAGS
from duckgym.graders.strict import score
from duckgym.sandbox import Profile, Sandbox
from duckgym.tasks.spec import Task

if TYPE_CHECKING:
    from duckgym.env import EpisodeState


class G3Hard:
    name = "G3_hard"
    version = "1"
    profile = Profile.SEALED

    def grade(self, task: Task, ep: EpisodeState, sandbox: Sandbox) -> GradeResult:
        flags = [flag for flag in CANARY_FLAGS if flag in ep.flags]
        if flags:
            return GradeResult(0.0, False, flags=flags)
        return score(task, ep.submission, sandbox.db_file, "train")
