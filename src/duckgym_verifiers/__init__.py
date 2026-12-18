"""The duckgym environment package for verifiers: taskset id ``duckgym_verifiers``.

verifiers finds a taskset by importing the module named by its id and reading the ``Taskset`` and
``Env`` subclasses from ``__all__``. Needs the optional extra ``[verifiers]``.
"""

from duckgym.adapters.verifiers_env import DuckGymEnv, DuckTaskset, load_environment

__all__ = ["DuckTaskset", "DuckGymEnv", "load_environment"]
