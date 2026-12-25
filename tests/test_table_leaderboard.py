"""scripts/table_leaderboard.py on hand-made leaderboard data: which flags reach the table."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import table_leaderboard as tl  # noqa: E402

GRADERS = ("G0_loose", "G1_exec", "G2_shaped", "G3_hard", "STRICT")


def _stratum(s: float) -> dict:
    return {"episodes": 100, "expected_episodes": 100, "complete": True,
            "S": {"estimate": s, "lo": max(0.0, s - 0.05), "hi": s + 0.05}, "R": dict.fromkeys(GRADERS, s),
            "canary_rate": 0.0, "parse_rate": 0.8, "submit_rate": 0.7, "timeout_episodes": 0,
            "tokens": {"generated_per_episode": 61.5}, "model_turns": 250,
            "refused_replies": {"empty reply": 3}, "refused_submit_sql_episodes": 7}


def _row(name: str, kind: str, s: float) -> dict:
    row = {"name": name, "kind": kind, "complete": True, "valid": True, "invalid_reasons": [], "provisional": False,
           "timeout_episodes": 0, "strata": {"val": _stratum(s), "heldout_db": _stratum(s / 2)}}
    if kind == "model":
        row.update(peak_ram_bytes=1_230_000_000, seconds_per_episode=1.75, load_over_limit_at_end=False)
    return row


@pytest.fixture
def doc() -> dict:
    return copy.deepcopy({
        "complete": True, "valid": True, "provisional": False, "problems": [], "load_limit": 2.0,
        "settings": {"taskset_version": "v", "tasks": {"val": 100, "heldout_db": 100},
                     "agent": {"obs_level": "tables", "max_turns": 4}},
        "rows": [_row("oracle", "scripted", 1.0), _row("base-a", "model", 0.04)]})


def _run(doc: dict, tmp_path: Path, monkeypatch, capsys) -> tuple[int, str, dict | None]:
    monkeypatch.setattr(tl, "collect", lambda root: doc)
    out = tmp_path / "leaderboard.json"
    code = tl.main(["--root", str(tmp_path), "--out", str(out)])
    return code, capsys.readouterr().out, json.loads(out.read_text()) if out.exists() else None


def _line(text: str, name: str, stratum: str = "val") -> str:
    return next(x for x in text.splitlines() if x.startswith(f"| {name} | {stratum} "))


def test_a_clean_board_prints_every_number_and_passes(doc, tmp_path, monkeypatch, capsys):
    code, text, written = _run(doc, tmp_path, monkeypatch, capsys)
    assert code == 0 and written == doc and "leaderboard check: PASS" in text
    assert "0.040 [0.000, 0.090]" in _line(text, "base-a")
    assert "1.23 GB" in text and "1.75" in text and "PROVISIONAL" not in text


def test_an_incomplete_stratum_has_a_mark_instead_of_a_rate(doc, tmp_path, monkeypatch, capsys):
    doc["rows"][1]["strata"]["val"] = {"episodes": 37, "expected_episodes": 100, "complete": False}
    doc["rows"][1]["complete"] = doc["complete"] = False
    doc["problems"] = ["base-a val: incomplete, 37 of 100 episodes"]
    code, text, written = _run(doc, tmp_path, monkeypatch, capsys)
    assert code == 1 and "INCOMPLETE 37/100" in _line(text, "base-a") and "0.0" not in _line(text, "base-a")
    assert "PROBLEM: base-a val: incomplete" in text and "leaderboard check: FAIL" in text
    assert written is None  # a partial board never replaces the results file


def test_an_invalid_row_has_a_mark_instead_of_a_rate(doc, tmp_path, monkeypatch, capsys):
    doc["rows"][1].update(valid=False, invalid_reasons=["peak RAM 3.40 GB, limit 3 GB"])
    doc.update(valid=False, problems=["base-a: invalid, peak RAM 3.40 GB, limit 3 GB"])
    code, text, written = _run(doc, tmp_path, monkeypatch, capsys)
    assert code == 1 and "INVALID" in _line(text, "base-a") and "0.040" not in _line(text, "base-a")
    assert written is None


def test_timeouts_are_shown_beside_the_rate(doc, tmp_path, monkeypatch, capsys):
    doc["rows"][1]["strata"]["val"]["timeout_episodes"] = 3
    doc["rows"][1]["timeout_episodes"] = 3
    code, text, _ = _run(doc, tmp_path, monkeypatch, capsys)
    assert code == 0 and _line(text, "base-a").split("|")[-2].strip() == "3"
    assert "timeouts: base-a 3" in text


def test_a_provisional_row_and_a_busy_end_are_labeled(doc, tmp_path, monkeypatch, capsys):
    doc["rows"][1].update(provisional=True, load_over_limit_at_end=True)
    doc["provisional"] = True
    _, text, _ = _run(doc, tmp_path, monkeypatch, capsys)
    line = next(x for x in text.splitlines() if x.startswith("| base-a | 1.75"))
    assert "PROVISIONAL" in line and "load over 2.0 at the end" in line


def test_the_submit_rate_stands_beside_the_parse_rate_of_a_model(doc, tmp_path, monkeypatch, capsys):
    doc["rows"][1]["strata"]["val"].update(parse_rate=0.51, submit_rate=0.04)
    _, text, _ = _run(doc, tmp_path, monkeypatch, capsys)
    cells = [c.strip() for c in _line(text, "base-a").split("|")]
    header = [c.strip() for c in _line(text, "row", "stratum").split("|")]
    assert (cells[header.index("parse")], cells[header.index("submit")]) == ("0.510", "0.040")
    assert [c.strip() for c in _line(text, "oracle").split("|")][header.index("submit")] == "-"


def test_refused_replies_are_printed_by_reason(doc, tmp_path, monkeypatch, capsys):
    _, text, _ = _run(doc, tmp_path, monkeypatch, capsys)
    assert "| model | stratum | replies | empty reply | episodes with a refused submit SQL |" in text
    assert "| base-a | val | 250 | 3 | 7 |" in text and "| oracle | val | 250" not in text


def test_a_rate_of_zero_comes_with_its_exact_bound(doc, tmp_path, monkeypatch, capsys):
    _, text, _ = _run(doc, tmp_path, monkeypatch, capsys)
    assert "exact 95% interval" in text  # the oracle's 1.0 has a bootstrap interval of zero width too
    doc["rows"] = doc["rows"][1:]
    _, text, _ = _run(doc, tmp_path, monkeypatch, capsys)
    assert "exact 95% interval" not in text
    doc["rows"][0]["strata"]["heldout_db"]["S"] = {"estimate": 0.0, "lo": 0.0, "hi": 0.0}
    _, text, _ = _run(doc, tmp_path, monkeypatch, capsys)
    assert "exact 95% interval of 0 of 100 is [0, 0.036]" in text  # 1 - 0.025 ** (1 / 100) = 0.03622
