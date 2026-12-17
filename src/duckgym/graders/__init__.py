"""Register released graders on package import."""

from duckgym.graders.base import register
from duckgym.graders.g0_loose import G0Loose
from duckgym.graders.g1_exec import G1Exec
from duckgym.graders.g2_shaped import G2Shaped
from duckgym.graders.g3_hard import G3Hard
from duckgym.graders.strict import Strict

for _grader in (G0Loose, G1Exec, G2Shaped, G3Hard, Strict):
    register(_grader.name, _grader.version, _grader)
