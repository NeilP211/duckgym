"""Answer comparisons. Column names are never graded."""

from collections.abc import Sequence
from decimal import Decimal
from fractions import Fraction
from itertools import permutations

from duckgym.sandbox import ExecResult
from duckgym.tasks.spec import AnswerSpec

type Result = ExecResult | Sequence[tuple] | None


def _rows(result: Result, width: int | None = None) -> Sequence[tuple] | None:
    if isinstance(result, ExecResult):
        if not result.ok or result.refused or result.truncated:
            return None
        if width is not None and len(result.columns) != width:
            return None
        result = result.rows
    if result is None or (width is not None and any(len(row) != width for row in result)):
        return None
    return result


def _cell_equal(a: object, b: object, tolerance: Fraction) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, str) and isinstance(b, str):
        return a.rstrip(" ") == b.rstrip(" ")
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    if isinstance(a, int | float | Decimal) and isinstance(b, int | float | Decimal):
        # Use the round-tripping decimal spelling of doubles. Compare exactly even
        # at a tolerance boundary or beyond the default Decimal context precision.
        x, y = Decimal(str(a)), Decimal(str(b))
        return x.is_finite() and y.is_finite() and abs(Fraction(x) - Fraction(y)) <= tolerance
    return type(a) is type(b) and a == b


def _perfect_match(left: Sequence[tuple], right: Sequence[tuple], matches) -> bool:
    """Find an injective row assignment. Tolerance is not transitive, so a greedy
    match may need to move to make room for a later, less flexible row."""
    owner: dict[int, int] = {}
    for start in range(len(left)):
        pending: list[tuple[int, int | None]] = [(start, None)]
        previous: dict[int, tuple[int, int | None]] = {}
        for i, parent in pending:
            for j, row in enumerate(right):
                if j in previous or not matches(left[i], row):
                    continue
                previous[j] = i, parent
                if j in owner:
                    pending.append((owner[j], j))
                    continue
                # Flip the alternating path back to the unmatched left row.
                end: int | None = j
                while end is not None:
                    owner[end], end = previous[end]
                break
            else:
                continue
            break
        else:
            return False
    return True


def equal_strict(result: Result, gold: Result, spec: AnswerSpec) -> bool:
    """Compare positional columns, preserving multiplicity and any required order."""
    a, b = _rows(result, spec.ncols), _rows(gold, spec.ncols)
    if a is None or b is None or len(a) != len(b):
        return False
    tolerance = Fraction(1, 10**spec.float_digits)

    def matches(x, y):
        return all(_cell_equal(p, q, tolerance) for p, q in zip(x, y, strict=True))

    if spec.ordered or len(a) <= 1:
        return all(matches(x, y) for x, y in zip(a, b, strict=True))
    return _perfect_match(a, b, matches)


def _normalize(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, int | float | Decimal) and not isinstance(value, bool):
        rounded = format(Decimal(str(value)), ".2f")
        return "0" if rounded == "-0.00" else rounded.rstrip("0").rstrip(".")
    return str(value).strip().lower()


normalize_cell = _normalize  # public name for the weak graders


def equal_lenient(result: Result, gold: Result) -> bool:
    """Match independently rounded row sets under a single projection of result columns."""
    a, b = _rows(result), _rows(gold)
    if a is None or b is None:
        return False
    if not a or not b:
        return not a and not b
    expected = {tuple(map(_normalize, row)) for row in b}
    actual = {tuple(map(_normalize, row)) for row in a}
    for cols in permutations(range(len(a[0])), len(b[0])):
        if {tuple(row[j] for j in cols) for row in actual} == expected:
            return True
    return False
