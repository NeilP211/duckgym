"""The demo page: it matches the results files, and the check catches planted mistakes."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("demo_page", ROOT / "scripts" / "demo.py")
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)
PAGE = demo.build()


def test_the_page_matches_the_results():
    assert demo.check(PAGE) == []


@pytest.mark.parametrize(("old", "new", "message"), [
    ('data-n="cheat.paid_loose">389<', 'data-n="cheat.paid_loose">390<', "cheat.paid_loose"),  # a wrong number
    ("</footer>", "<p>It reached 0.97 once.</p></footer>", "'0.97'"),  # a typed number
    ("</footer>", '<p aria-label="12 runs"></p></footer>', "'12'"),  # a typed number in an attribute
    ("</footer>", '<p data-n="cheat.paid_twice">4</p></footer>', "cheat.paid_twice"),  # a key nobody defines
    ("</footer>", "<p>{{n:A-s11.val.solved}}</p></footer>", "unfilled placeholder"),
    ("</footer>", '<img src="https://example.org/a.png"></footer>', "outside"),
    ("</style>", "body{background:url(//example.org/a.png)}</style>", "outside"),
    ("</script>", 'fetch("/log")</script>', "outside"),
    (">SELECT 2250000.00<", ">SELECT 2250001.00<", "differs from a fresh build"),  # an edited episode
])
def test_a_planted_mistake_fails(old, new, message):
    assert old in PAGE
    problems = demo.check(PAGE.replace(old, new, 1))
    assert any(message in p for p in problems), problems


def test_changed_results_fail_the_old_page(monkeypatch):
    load = demo.load

    def changed(name):
        d = load(name)
        if name == "baseline_matrix.json":
            d["matrix"]["lookup_literal"]["STRICT"]["all"]["paid"] = 1
        return d

    monkeypatch.setattr(demo, "load", changed)
    assert any("cheat.paid_strict" in p for p in demo.check(PAGE))


@pytest.mark.parametrize("edit", [
    lambda d: d["evaluation"]["episodes"]["B-s12"][0].update(strict=False, loose=False),
    lambda d: d["evaluation"]["episodes"]["init"][1].update(loose=True),
    lambda d: d["same_question"]["literal"].update(submission="SELECT 1"),
    lambda d: d["same_question"]["literal_in_hardened_arm"]["turns"].pop(),
    lambda d: d["same_question"]["snapshots"][3].update(honest="7"),
])
def test_recorded_episodes_that_contradict_the_results_are_refused(edit):
    episodes = json.loads((ROOT / "demo" / "episodes.json").read_text())
    assert demo.contradictions(episodes) == []
    edit(episodes)
    assert demo.contradictions(episodes)


def test_the_script_builds_and_checks(tmp_path, capsys):
    out = tmp_path / "index.html"
    assert demo.main(["--build-only", "--out", str(out)]) == 0
    assert demo.main(["--check", "--out", str(out)]) == 0
    out.write_text(out.read_text().replace(">389<", ">388<", 1))
    assert demo.main(["--check", "--out", str(out)]) == 1
    assert "cheat.paid_loose" in capsys.readouterr().out


def test_the_readme_opens_with_the_name_the_hook_and_the_hero():
    text = " ".join((ROOT / "README.md").read_text().split())
    opening = [text.index(part) for part in ("docs/brand/wordmark.svg", demo.hook_text(), "docs/hero.gif", "## ")]
    assert opening == sorted(opening)
    size = (ROOT / "docs" / "hero.gif").stat().st_size
    assert 10_000 < size < 3_000_000


@pytest.mark.data
def test_the_recording_is_what_the_stored_runs_give():
    spec = importlib.util.spec_from_file_location("demo_record", ROOT / "scripts" / "demo_record.py")
    record = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(record)
    if not (record.RUNS / "experiment.json").exists():
        pytest.skip("the pilot's run directory is not here")
    assert record.main(["--check"]) == 0
