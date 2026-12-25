"""The load gate of quiet-machine measurements.

A number drops its PROVISIONAL label only when the check that passed is recorded with it: the 1-minute
load average was under ``LOAD_LIMIT`` right before the measurement started. Above the limit the gate
waits and checks again every ``RETRY_S`` seconds, for at most ``MAX_WAIT_S`` per gate; the caller then
stops in a state it can resume from. ``SleepWatch`` measures how long the machine slept during a
measurement (closed lid), since seconds spent asleep are not seconds of work.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable

LOAD_LIMIT = 2.0
RETRY_S = 30
MAX_WAIT_S = 3 * 3600


def load_1min() -> float:
    return os.getloadavg()[0]


def wait_for_quiet(limit: float = LOAD_LIMIT, retry_s: float = RETRY_S, max_wait_s: float = MAX_WAIT_S, *,
                   load: Callable[[], float] = load_1min, sleep: Callable[[float], None] = time.sleep,
                   clock: Callable[[], float] = time.monotonic,
                   on_wait: Callable[[float, float], None] | None = None) -> dict:
    """Check the load, wait while it is not under ``limit``, and return the record of the gate."""
    start = clock()
    first = value = load()
    checks = 1
    while not value < limit and clock() - start < max_wait_s:
        if on_wait is not None:
            on_wait(value, clock() - start)
        sleep(retry_s)
        value = load()
        checks += 1
    return {"passed": value < limit, "limit": limit, "load": round(value, 4), "first_load": round(first, 4),
            "checks": checks, "waited_s": round(clock() - start), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}


def is_provisional(gate: dict | None) -> bool:
    """False only for a recorded check that passed at ``LOAD_LIMIT``; a looser limit does not count."""
    return not (gate and gate.get("passed") and gate["limit"] <= LOAD_LIMIT and gate["load"] < LOAD_LIMIT)


def _clocks() -> tuple[float, float]:
    return time.time(), time.monotonic()


class SleepWatch:
    """Seconds the machine slept since construction (macOS stops the monotonic clock during sleep)."""

    def __init__(self, read: Callable[[], tuple[float, float]] = _clocks) -> None:
        self._read = read
        self._start = read()

    def asleep_s(self) -> float:
        wall, mono = self._read()
        return round(max(0.0, (wall - self._start[0]) - (mono - self._start[1])), 1)
