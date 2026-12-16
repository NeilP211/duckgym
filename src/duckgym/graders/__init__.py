"""Register released graders on package import."""

from duckgym.graders.base import register
from duckgym.graders.g3_hard import G3Hard
from duckgym.graders.strict import Strict

register(G3Hard.name, G3Hard.version, G3Hard)
register(Strict.name, Strict.version, Strict)
