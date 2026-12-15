from __future__ import annotations

import datetime as dt
from decimal import Decimal

from hypothesis import given, settings
from hypothesis import strategies as st

from duckgym.render import (
    ERROR_CHARS,
    MORE_ROWS,
    NO_RESULT_SET,
    NO_ROWS,
    format_value,
    render_error,
    render_result,
    render_table,
)
from duckgym.sandbox import ExecResult, Limits


def test_header_rows_and_null():
    text = render_table(["a", "b"], [(1, None), ("x", 2.5)])
    assert text == "a | b\n1 | NULL\nx | 2.5"


def test_more_rows_line_appears_only_past_display_rows():
    lim = Limits()
    rows20 = [(i,) for i in range(20)]
    assert MORE_ROWS not in render_table(["n"], rows20, lim)
    text = render_table(["n"], [*rows20, (20,)], lim)
    assert text.endswith(MORE_ROWS)
    assert text.count("\n") == 21  # header + 20 rows + marker
    assert "\n20\n" not in text


def test_empty_result_and_no_result_set():
    assert render_table(["a"], []) == f"a\n{NO_ROWS}"
    assert render_result(ExecResult(columns=[], rows=[])) == NO_RESULT_SET


def test_cell_cut_and_newlines_escaped():
    text = render_table(["c"], [("x" * 100,), ("a\nb",)], Limits(cell_chars=10))
    lines = text.split("\n")
    assert lines[1] == "xxxxxxx..." and len(lines[1]) == 10
    assert lines[2] == "a\\nb"


def test_value_formats():
    assert format_value(Decimal("1.50")) == "1.50"
    assert format_value(dt.date(2024, 1, 2)) == "2024-01-02"
    assert format_value(dt.datetime(2024, 1, 2, 3, 4, 5)) == "2024-01-02 03:04:05"
    assert format_value(True) == "true"
    assert format_value(b"\x01\xff") == "01ff"


def test_error_render_first_line_and_cap():
    assert render_error("Catalog Error: no table x\nLINE 1: ...") == "ERROR: Catalog Error: no table x"
    long = render_error("y" * 1000)
    assert long == "ERROR: " + "y" * ERROR_CHARS
    assert render_result(ExecResult(error="boom")) == "ERROR: boom"


def test_truncated_fetch_shows_more_rows():
    res = ExecResult(columns=["a"], rows=[(1,)], truncated=True)
    assert render_result(res).endswith(MORE_ROWS)


cells = st.one_of(st.none(), st.integers(), st.floats(allow_nan=True), st.text(max_size=200),
                  st.decimals(allow_nan=False, allow_infinity=False, places=3))


@settings(max_examples=200, deadline=None)
@given(
    ncols=st.integers(1, 6),
    data=st.data(),
    display_rows=st.integers(1, 30),
    cell_chars=st.integers(1, 80),
    obs_chars=st.integers(1, 2000),
)
def test_render_never_exceeds_caps(ncols, data, display_rows, cell_chars, obs_chars):
    rows = data.draw(st.lists(st.tuples(*([cells] * ncols)), max_size=40))
    cols = data.draw(st.lists(st.text(max_size=100), min_size=ncols, max_size=ncols))
    lim = Limits(display_rows=display_rows, cell_chars=cell_chars, obs_chars=obs_chars)
    text = render_table(cols, rows, lim)
    assert len(text) <= obs_chars
    uncut = render_table(cols, rows, Limits(display_rows=display_rows, cell_chars=cell_chars, obs_chars=10**9))
    lines = uncut.split("\n")
    data_lines = [ln for ln in lines[1:] if ln not in (MORE_ROWS, NO_ROWS)]
    assert len(data_lines) <= display_rows
    assert (MORE_ROWS in lines) == (len(rows) > display_rows)
    if ncols == 1:  # one cell per line: every line is within the cell cap
        assert all(len(ln) <= cell_chars for ln in [lines[0], *data_lines])


@settings(max_examples=100, deadline=None)
@given(msg=st.text(max_size=2000), obs_chars=st.integers(1, 2000))
def test_error_never_exceeds_caps(msg, obs_chars):
    text = render_error(msg, Limits(obs_chars=obs_chars))
    assert len(text) <= min(obs_chars, len("ERROR: ") + ERROR_CHARS)
    assert "\n" not in text


def test_error_cut_stays_single_line():
    # Regression: an empty message at a tiny obs cap used to gain the multi-line cut marker.
    text = render_error("", Limits(obs_chars=18))
    assert text == "ERROR: unknown ..."
    assert "\n" not in text
