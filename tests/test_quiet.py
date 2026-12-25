"""The load gate of quiet-machine measurements, with a scripted load average and clock."""

from __future__ import annotations

import pytest

from duckgym.eval import quiet


class Clock:
    def __init__(self) -> None:
        self.t = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


def _gate(loads: list[float], **kwargs) -> tuple[dict, Clock]:
    clock = Clock()
    it = iter(loads)
    last = [loads[-1]]

    def load() -> float:
        last[0] = next(it, last[0])
        return last[0]

    return quiet.wait_for_quiet(load=load, sleep=clock.sleep, clock=clock, **kwargs), clock


def test_passes_at_once_under_the_limit():
    g, clock = _gate([1.4])
    assert g["passed"] and g["checks"] == 1 and g["load"] == 1.4 and g["waited_s"] == 0 and clock.sleeps == []
    assert g["limit"] == quiet.LOAD_LIMIT == 2.0


def test_the_limit_itself_is_not_under_the_limit():
    g, _ = _gate([2.0, 1.99])
    assert g["passed"] and g["checks"] == 2 and g["load"] == 1.99 and g["first_load"] == 2.0


def test_waits_30_seconds_between_checks_until_the_load_falls():
    seen = []
    g, clock = _gate([5.0, 3.0, 2.4, 1.2], on_wait=lambda load, waited: seen.append((load, waited)))
    assert g["passed"] and g["checks"] == 4 and g["waited_s"] == 90
    assert clock.sleeps == [30, 30, 30]
    assert seen == [(5.0, 0), (3.0, 30), (2.4, 60)]


def test_gives_up_after_three_hours_and_says_so():
    g, clock = _gate([6.0])
    assert not g["passed"]
    assert g["waited_s"] == 3 * 3600 == quiet.MAX_WAIT_S
    assert g["checks"] == 3 * 3600 // 30 + 1


def test_a_pass_just_under_the_limit_is_recorded_as_one():
    g, _ = _gate([1.99609375])  # the kernel reports the load in steps of 1/2048
    assert g["passed"] and not quiet.is_provisional(g)


@pytest.mark.parametrize("gate, want", [
    (None, True),
    ({"passed": False, "limit": 2.0, "load": 5.0}, True),
    ({"passed": True, "limit": 2.0, "load": 1.1}, False),
    ({"passed": True, "limit": 50.0, "load": 7.0}, True),  # a passing check against another limit
    ({"passed": True, "limit": 2.0, "load": 2.3}, True),
])
def test_only_a_recorded_passing_check_at_the_limit_drops_the_label(gate, want):
    assert quiet.is_provisional(gate) is want


def test_asleep_seconds_is_the_wall_time_the_monotonic_clock_missed():
    clocks = iter([(100.0, 10.0), (400.0, 190.0)])
    w = quiet.SleepWatch(read=lambda: next(clocks))
    assert w.asleep_s() == 120.0
