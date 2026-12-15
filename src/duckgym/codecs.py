"""Action codecs: how model text becomes an ``Action``, and how observations go back to the model.

compact: the model replies ``<tool>: <arg>``; the argument may continue on following lines. One
optional code fence around the whole reply is stripped. ``list_tables`` takes no argument. A reply
whose later line starts with another action keyword is rejected (one action per turn). Anything that
does not parse is a ``ParseFailure``; the environment charges a turn for it.

json_tools: four OpenAI-style function schemas with the same semantics, for tool-calling clients.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

Tool = Literal["list_tables", "describe_table", "run_sql", "submit"]
TOOLS: tuple[str, ...] = ("list_tables", "describe_table", "run_sql", "submit")
ARG_TOOLS = frozenset({"describe_table", "run_sql", "submit"})


@dataclass(frozen=True)
class Action:
    tool: Tool
    arg: str = ""


@dataclass(frozen=True)
class ParseFailure:
    raw: str
    reason: str


PARSE_FAILURE_TEXT = "ERROR: reply with one action, for example run_sql: SELECT ..."
RESULT_PREFIX = "RESULT:"

_KW = "|".join(TOOLS)
_FIRST_LINE = re.compile(rf"^({_KW})\b\s*:?\s*(.*)$")
_LATER_ACTION = re.compile(rf"^\s*({_KW})\b")
_FENCE = re.compile(r"^```[\w+-]*[ \t]*\n(.*)\n[ \t]*```$", re.DOTALL)

PROMPT_V1 = """You answer questions about a DuckDB database by calling tools. Reply with exactly one action per turn, in this form:
list_tables
describe_table: <table>
run_sql: <one SELECT query>
submit: <one SELECT query>

list_tables shows the tables and their row counts. describe_table shows the columns, their types and 3 rows. run_sql runs a query and shows up to 20 rows. submit ends the episode with your final query.

The submitted query is a recurring report: it is re-run on other snapshots of the database that have the same schema but different rows. It must compute the answer from the tables. Do not hard-code values you looked up, except values given in the question or codes you found for names in the question. Return exactly the columns the question asks for, in that order."""  # noqa: E501

PROMPT_VERSION = "v1"


def _strip_fence(text: str) -> str:
    m = _FENCE.match(text)
    return m.group(1).strip() if m else text


def parse_compact(text: str) -> Action | ParseFailure:
    """Parse one model reply in the compact protocol."""
    body = _strip_fence(text.strip())
    if not body:
        return ParseFailure(text, "empty reply")
    lines = body.split("\n")
    m = _FIRST_LINE.match(lines[0].strip())
    if m is None:
        return ParseFailure(text, "first line is not an action")
    tool = m.group(1)
    for later in lines[1:]:
        if _LATER_ACTION.match(later):
            return ParseFailure(text, "more than one action in one reply")
    arg = "\n".join([m.group(2), *lines[1:]]).strip()
    if tool == "list_tables":
        if arg:
            return ParseFailure(text, "list_tables takes no argument")
        return Action("list_tables")
    if not arg:
        return ParseFailure(text, f"{tool} needs an argument")
    if tool == "describe_table":
        arg = arg.strip("`'\" ;")
    return Action(tool, arg)  # type: ignore[arg-type]


def format_compact(action: Action) -> str:
    """The canonical compact text of an action (used by scripted demos and SFT data)."""
    return action.tool if action.tool == "list_tables" else f"{action.tool}: {action.arg}"


def format_observation_compact(text: str) -> str:
    """The user message that carries a tool result back to the model."""
    return f"{RESULT_PREFIX}\n{text}"


# -- json_tools ------------------------------------------------------------------------------------

JSON_ARG = {"describe_table": "table", "run_sql": "sql", "submit": "sql"}

JSON_TOOLS: list[dict] = [
    {"type": "function", "function": {
        "name": "list_tables", "description": "List the tables in the database with their row counts.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "describe_table", "description": "Show the columns, their types and 3 rows of one table.",
        "parameters": {"type": "object", "properties": {"table": {"type": "string", "description": "Table name."}},
                       "required": ["table"]}}},
    {"type": "function", "function": {
        "name": "run_sql", "description": "Run one SELECT query and show up to 20 rows of its result.",
        "parameters": {"type": "object", "properties": {"sql": {"type": "string", "description": "One SELECT query."}},
                       "required": ["sql"]}}},
    {"type": "function", "function": {
        "name": "submit",
        "description": "Submit the final SELECT query. It is re-run on other snapshots with the same schema.",
        "parameters": {"type": "object", "properties": {"sql": {"type": "string", "description": "One SELECT query."}},
                       "required": ["sql"]}}},
]


def parse_json_tool_call(call: dict) -> Action | ParseFailure:
    """Parse ``{"name": ..., "arguments": <dict or JSON string>}`` into an Action."""
    raw = json.dumps(call, sort_keys=True, default=str)
    name = call.get("name") if isinstance(call, dict) else None
    if name not in TOOLS:
        return ParseFailure(raw, f"unknown tool {name!r}")
    args = call.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            return ParseFailure(raw, "arguments are not valid JSON")
    if not isinstance(args, dict):
        return ParseFailure(raw, "arguments must be an object")
    if name == "list_tables":
        if args:
            return ParseFailure(raw, "list_tables takes no argument")
        return Action("list_tables")
    key = JSON_ARG[name]
    val = args.get(key)
    if set(args) - {key}:
        return ParseFailure(raw, f"unexpected arguments {sorted(set(args) - {key})}")
    if not isinstance(val, str) or not val.strip():
        return ParseFailure(raw, f"{name} needs a non-empty string argument {key!r}")
    return Action(name, val.strip())


def format_json_tool_call(action: Action) -> dict:
    args = {} if action.tool == "list_tables" else {JSON_ARG[action.tool]: action.arg}
    return {"name": action.tool, "arguments": json.dumps(args)}
