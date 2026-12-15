"""Text rendering of query results and errors for agent observations.

A result renders as a header line, then up to ``display_rows`` data lines, columns joined by `` | ``.
Nulls show as ``NULL``; each cell (header names too) is cut to ``cell_chars``; a line
``... (more rows)`` follows when more rows exist than are shown; an empty result shows ``(no rows)``.
The whole text is cut to ``obs_chars``. Errors render as ``ERROR: `` plus the first line of the
message, at most ``ERROR_CHARS`` characters of message, kept on one line (cut with ``...``).

Rendering is a pure function of its inputs, so two connections that return the same rows produce
byte-identical observations.
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Sequence
from decimal import Decimal

from duckgym.sandbox import DEFAULT_LIMITS, ExecResult, Limits

SEP = " | "
NULL_TEXT = "NULL"
MORE_ROWS = "... (more rows)"
NO_ROWS = "(no rows)"
OBS_CUT = "\n... (output cut)"
ELLIPSIS = "..."
ERROR_PREFIX = "ERROR: "
ERROR_CHARS = 300
NO_RESULT_SET = "OK (statement returned no result set)"


def format_value(v: object) -> str:
    """One cell as text, on one line."""
    if v is None:
        return NULL_TEXT
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, Decimal):
        return str(v)
    if isinstance(v, _dt.datetime | _dt.date | _dt.time):
        return v.isoformat(sep=" ") if isinstance(v, _dt.datetime) else v.isoformat()
    if isinstance(v, bytes | bytearray | memoryview):
        return bytes(v).hex()
    s = str(v)
    return s.replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")


def cut_cell(s: str, cell_chars: int) -> str:
    if len(s) <= cell_chars:
        return s
    if cell_chars <= len(ELLIPSIS):
        return s[:cell_chars]
    return s[: cell_chars - len(ELLIPSIS)] + ELLIPSIS


def cut_total(text: str, obs_chars: int) -> str:
    if len(text) <= obs_chars:
        return text
    if obs_chars <= len(OBS_CUT):
        return text[:obs_chars]
    return text[: obs_chars - len(OBS_CUT)] + OBS_CUT


def render_table(columns: Sequence[str], rows: Sequence[Sequence[object]], limits: Limits = DEFAULT_LIMITS,
                 more: bool = False) -> str:
    """Render rows under the display caps. ``more`` forces the more-rows line (rows cut upstream)."""
    lines = [SEP.join(cut_cell(format_value(c), limits.cell_chars) for c in columns)]
    shown = rows[: limits.display_rows]
    for r in shown:
        lines.append(SEP.join(cut_cell(format_value(v), limits.cell_chars) for v in r))
    if not rows:
        lines.append(NO_ROWS)
    elif more or len(rows) > limits.display_rows:
        lines.append(MORE_ROWS)
    return cut_total("\n".join(lines), limits.obs_chars)


def render_error(message: str, limits: Limits = DEFAULT_LIMITS) -> str:
    msg = message.strip().split("\n", 1)[0] if message.strip() else "unknown error"
    # Errors stay on one line even when cut, so the cut uses the cell ellipsis, not the multi-line marker.
    return cut_cell(ERROR_PREFIX + msg[:ERROR_CHARS], limits.obs_chars)


def render_result(res: ExecResult, limits: Limits = DEFAULT_LIMITS) -> str:
    """Observation text for one ``Sandbox.execute`` result."""
    if res.error is not None:
        return render_error(res.error, limits)
    if not res.columns:
        return cut_total(NO_RESULT_SET, limits.obs_chars)
    return render_table(res.columns, res.rows, limits, more=res.truncated)
