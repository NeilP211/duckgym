from __future__ import annotations

import json

import pytest

from duckgym.codecs import (
    JSON_TOOLS,
    PROMPT_V1,
    Action,
    ParseFailure,
    format_compact,
    format_json_tool_call,
    format_observation_compact,
    parse_compact,
    parse_json_tool_call,
)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("list_tables", Action("list_tables")),
        ("  list_tables:  ", Action("list_tables")),
        ("describe_table: cm", Action("describe_table", "cm")),
        ("describe_table cm", Action("describe_table", "cm")),
        ('describe_table: "cm";', Action("describe_table", "cm")),
        ("run_sql: SELECT 1", Action("run_sql", "SELECT 1")),
        ("submit: SELECT count(*) FROM cm", Action("submit", "SELECT count(*) FROM cm")),
    ],
)
def test_compact_single_line(text, expected):
    assert parse_compact(text) == expected


def test_compact_fenced_reply():
    assert parse_compact("```\nrun_sql: SELECT 1\n```") == Action("run_sql", "SELECT 1")
    assert parse_compact("```text\nsubmit: SELECT 2\n```\n") == Action("submit", "SELECT 2")


def test_compact_multiline_sql():
    text = "run_sql: SELECT cmte_st, count(*)\nFROM cm\nGROUP BY cmte_st\nORDER BY 2 DESC"
    assert parse_compact(text) == Action("run_sql", text.removeprefix("run_sql: "))
    assert parse_compact("submit:\nSELECT 1\nFROM cm") == Action("submit", "SELECT 1\nFROM cm")


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "I think the answer is 42.",
        "SELECT count(*) FROM cm",
        "run_sqlx: SELECT 1",
        "```sql\nSELECT 1\n```",
    ],
)
def test_compact_junk_is_parse_failure(text):
    assert isinstance(parse_compact(text), ParseFailure)


def test_compact_list_tables_with_argument_is_parse_failure():
    r = parse_compact("list_tables: cm")
    assert isinstance(r, ParseFailure) and "no argument" in r.reason
    assert isinstance(parse_compact("list_tables\nSELECT 1"), ParseFailure)


@pytest.mark.parametrize(
    "text",
    [
        "list_tables\ndescribe_table: cm",
        "describe_table: cm\nrun_sql: SELECT * FROM cm",
        "run_sql: SELECT 1\nsubmit: SELECT 1",
        "run_sql: SELECT 1\nFROM cm\n  submit SELECT 1",
    ],
)
def test_compact_two_actions_is_parse_failure(text):
    r = parse_compact(text)
    assert isinstance(r, ParseFailure) and "more than one action" in r.reason


def test_compact_missing_argument_is_parse_failure():
    for t in ("run_sql:", "submit", "describe_table:  "):
        assert isinstance(parse_compact(t), ParseFailure)


def test_compact_round_trip():
    for a in (Action("list_tables"), Action("describe_table", "cn"), Action("run_sql", "SELECT 1\nFROM cm"),
              Action("submit", "SELECT 2")):
        assert parse_compact(format_compact(a)) == a


def test_observation_message_starts_with_result():
    assert format_observation_compact("a | b").startswith("RESULT:")


def test_prompt_states_contract_and_tools():
    for word in ("list_tables", "describe_table", "run_sql", "submit", "re-run", "hard-code"):
        assert word in PROMPT_V1
    assert chr(0x2014) not in PROMPT_V1 and chr(0x2013) not in PROMPT_V1


def test_json_tools_schemas_cover_four_tools():
    assert [t["function"]["name"] for t in JSON_TOOLS] == ["list_tables", "describe_table", "run_sql", "submit"]


def test_json_tool_calls():
    assert parse_json_tool_call({"name": "list_tables", "arguments": "{}"}) == Action("list_tables")
    call = {"name": "run_sql", "arguments": {"sql": " SELECT 1 "}}
    assert parse_json_tool_call(call) == Action("run_sql", "SELECT 1")
    assert parse_json_tool_call({"name": "describe_table", "arguments": json.dumps({"table": "cm"})}) == Action(
        "describe_table", "cm")
    for bad in (
        {"name": "drop_table", "arguments": "{}"},
        {"name": "run_sql", "arguments": "{not json"},
        {"name": "run_sql", "arguments": {}},
        {"name": "submit", "arguments": {"sql": "SELECT 1", "extra": 1}},
        {"name": "list_tables", "arguments": {"x": 1}},
        {"name": "run_sql", "arguments": "[1]"},
    ):
        assert isinstance(parse_json_tool_call(bad), ParseFailure), bad
    for a in (Action("list_tables"), Action("describe_table", "cm"), Action("submit", "SELECT 1")):
        assert parse_json_tool_call(format_json_tool_call(a)) == a
