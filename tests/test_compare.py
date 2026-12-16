from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from duckgym.graders.compare import equal_lenient, equal_strict
from duckgym.sandbox import ExecResult
from duckgym.tasks.spec import AnswerSpec

CELL = st.one_of(st.none(), st.integers(), st.text(max_size=20), st.floats(allow_nan=False, allow_infinity=False),
                 st.decimals(-100, 100, places=4))
ROWS = st.lists(st.tuples(CELL, CELL), max_size=8)
DIGITS = st.integers(0, 8)
SCALAR = AnswerSpec("scalar", 1, False, 2)


@given(ROWS, ROWS, DIGITS, st.booleans())
def test_reflexive_and_symmetric(a, b, digits, ordered):
    spec = AnswerSpec("table", 2, ordered, digits)
    assert equal_strict(a, a, spec)
    assert equal_strict(a, b, spec) == equal_strict(b, a, spec)


@given(st.lists(st.tuples(st.integers(-100000, 100000), st.integers(-49, 49), CELL),
                min_size=1, max_size=8), DIGITS, st.booleans())
def test_strict_implies_lenient_within_rounding_bins(rows, digits, ordered):
    # Generate a known pairing, including nonzero errors inside the strict tolerance.
    spec = AnswerSpec("table", 2, ordered, digits)
    left, right = [], []
    for cents, delta, cell in rows:
        x = Decimal(cents).scaleb(-2)
        y = x + Decimal(delta).scaleb(-max(4, digits + 2))
        assert round(x, 2) == round(y, 2)
        left.append((x, cell))
        right.append((y, cell))
    if not ordered:
        right.reverse()
    assert equal_strict(left, right, spec)
    assert equal_lenient(left, right)


@pytest.mark.parametrize(("a", "b"), [(3, 3.01), (3.0049, 3.0051), (-3.0051, -3.0049)])
def test_strict_can_cross_a_lenient_rounding_boundary(a, b):
    assert equal_strict([(a,)], [(b,)], SCALAR)
    assert not equal_lenient([(a,)], [(b,)])


@given(ROWS, DIGITS, st.data())
def test_unordered_permutations(rows, digits, data):
    permuted = data.draw(st.permutations(rows))
    assert equal_strict(rows, permuted, AnswerSpec("table", 2, False, digits))
    assert equal_lenient(permuted, rows)


@given(st.integers(-100000, 100000), DIGITS)
def test_value_preserving_representations_imply_two_argument_lenient(n, digits):
    left = [(n, "text "), (None, None)]
    right = [(None, None), (float(n), "text")]
    assert equal_strict(left, right, AnswerSpec("table", 2, False, digits))
    assert equal_lenient(left, right)


@given(st.integers(-100000, 100000), DIGITS)
def test_numeric_by_value_and_inclusive_boundary(n, digits):
    spec = AnswerSpec("scalar", 1, False, digits)
    tol = Decimal(10) ** -digits
    for sign in (1, -1):
        edge = [(n + sign * tol,)]
        assert equal_strict([(n,)], edge, spec)
        assert equal_strict(edge, [(float(n),)], spec)
        assert equal_lenient([(n,)], edge) == (round(edge[0][0], 2) == n)
        assert not equal_strict([(n,)], [(n + sign * tol * Decimal("1.00001"),)], spec)
    assert not equal_strict([(n,)], [(n + 1,)], spec)


@given(CELL)
def test_null_only_equals_null(value):
    assert equal_strict([(None,)], [(value,)], SCALAR) == (value is None)


def test_strict_cell_rules():
    assert equal_strict([(3,)], [(3.0,)], SCALAR)
    assert equal_strict([(3,)], [(3.01,)], SCALAR)
    assert not equal_strict([(3,)], [("3",)], SCALAR)
    assert not equal_strict([(1,)], [(True,)], SCALAR)
    assert equal_strict([("Yes ",)], [("Yes",)], SCALAR)
    for bad in ("yes", " Yes", "Yes\t"):
        assert not equal_strict([(bad,)], [("Yes",)], SCALAR)
    for bad in (float("nan"), float("inf"), Decimal("-Infinity")):
        assert not equal_strict([(bad,)], [(0,)], SCALAR)


def test_strict_shape_column_position_order_and_multiplicity():
    rows = [(1, 2), (1, 2), (3, 4)]
    spec = AnswerSpec("table", 2, False, 2)
    assert not equal_strict(rows, [(1, 2), (3, 4), (3, 4)], spec)
    assert not equal_strict(rows, [(y, x) for x, y in rows], spec)
    assert not equal_strict(rows, rows, SCALAR)
    assert not equal_strict(rows, rows[::-1], AnswerSpec("table", 2, True, 2))
    assert not equal_strict([(1,)], [(1, 2)], SCALAR)


def test_unordered_approximate_matching_can_reassign_an_earlier_match():
    spec = AnswerSpec("table", 1, False, 2)
    a, b = [(1.01,), (1.0,)], [(1.0,), (1.02,)]
    for x in (a, a[::-1]):
        for y in (b, b[::-1]):
            assert equal_strict(x, y, spec) and equal_strict(y, x, spec)


def test_empty_results_need_correct_column_metadata():
    gold = ExecResult(columns=["n"])
    assert equal_strict(ExecResult(columns=["other"]), gold, SCALAR)
    for bad in (None, ExecResult(error="error"), ExecResult(columns=["n"], truncated=True),
                ExecResult(columns=["n", "m"])):
        assert not equal_strict(bad, gold, SCALAR)
        assert not equal_strict(gold, bad, SCALAR)


@pytest.mark.parametrize(("result", "gold", "ok"), [
    ([(1, " Hi ", 3.001), (2, "HI", "3")], [(3.0, "hi")], True),
    ([(None,)], [("",)], True),
    ([(3.02,)], [(3,)], False),
    ([(1, 2), (3, 4)], [(1,), (4,)], False),
    ([(1,), (2,)], [(1,)], False),
    ([(1,)], [(1, 1)], False),
])
def test_lenient_uses_one_consistent_column_projection(result, gold, ok):
    assert equal_lenient(result, gold) is ok
