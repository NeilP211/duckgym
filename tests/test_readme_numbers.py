"""The README number check and the dash check: they pass on the repository and catch planted mistakes."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


numbers, text_check = _script("check_readme_numbers"), _script("check_text")


def test_the_readme_and_the_docs_tables_match_the_results(capsys):
    assert numbers.main([]) == 0, capsys.readouterr().out


@pytest.mark.parametrize(("old", "new", "message"), [
    ("1 success in 800 episodes", "2 success in 800 episodes", "does not say"),  # a wrong number
    ("## Limitations", "It reached 0.97 once.\n\n## Limitations", "'0.97'"),  # a number nobody claims
    ("| `dump` | 390 | 0.169", "| `dump` | 390 | 0.269", "table baselines"),  # an edited table cell
])
def test_a_planted_mistake_fails(tmp_path, monkeypatch, capsys, old, new, message):
    text = (ROOT / "README.md").read_text()
    assert text.count(old) == 1
    for d in ("docs", "results"):
        (tmp_path / d).symlink_to(ROOT / d)
    (tmp_path / "README.md").write_text(text.replace(old, new))
    monkeypatch.setattr(numbers, "ROOT", tmp_path)
    assert numbers.main([]) == 1
    assert message in capsys.readouterr().out


def test_a_changed_results_file_fails(monkeypatch, capsys):
    load = numbers.load

    def changed(name):
        d = load(name)
        if name == "grader_validity.json":
            d["graders"]["STRICT"]["total"]["rewrites_passed"] -= 1
        return d

    monkeypatch.setattr(numbers, "load", changed)
    assert numbers.main([]) == 1
    out = capsys.readouterr().out
    assert "table validity" in out and "all 468 other correct queries" in out


def test_only_the_numbers_of_a_claim_are_covered():
    claim = [("scored {} on 3 runs", ["0.5"])]
    problems = numbers.check_prose("It scored 0.5 on 3 runs.", claim)
    assert len(problems) == 1 and "'3'" in problems[0]
    assert numbers.check_prose("It scored 0.5 on\nthree runs of `F10` (G3_hard, 2026-12-25, [x](a/1.md)).",
                               [("scored {} on three", ["0.5"])]) == []


def test_every_claim_reads_its_numbers_from_results(monkeypatch):
    """No claim may carry a digit in its words outside code, where the check would report it as uncovered."""
    for phrase, _ in numbers.claims():
        assert not numbers.NUMERAL.search(numbers.mask_code(phrase)), phrase


def test_the_dash_check(tmp_path, capsys):
    assert text_check.main() == 0, capsys.readouterr().out
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "a.md").write_text(f"fine\nnot {chr(0x2014)} fine\n")
    (tmp_path / "b.bin").write_bytes(b"\xff\xfe\x00")
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)
    assert text_check.main(tmp_path) == 1
    assert "a.md:2: U+2014" in capsys.readouterr().out
