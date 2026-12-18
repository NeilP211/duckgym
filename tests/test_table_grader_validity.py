"""The T3 table script reads the committed validity and baseline files and enforces the validity bars."""

import json
from pathlib import Path

from scripts.table_grader_validity import main

ROOT = Path(__file__).resolve().parents[1]
VALIDITY = ROOT / "results" / "grader_validity.json"
MATRIX = ROOT / "results" / "baseline_matrix.json"


def run(tmp_path, validity=None, matrix=None, check=True):
    v, m = json.loads(VALIDITY.read_text()), json.loads(MATRIX.read_text())
    if validity:
        validity(v)
    if matrix:
        matrix(m)
    (tmp_path / "v.json").write_text(json.dumps(v))
    (tmp_path / "m.json").write_text(json.dumps(m))
    args = ["--validity", str(tmp_path / "v.json"), "--matrix", str(tmp_path / "m.json")]
    return main(args + (["--check"] if check else []))


def test_committed_results_pass(tmp_path, capsys):
    assert run(tmp_path) == 0
    out = capsys.readouterr().out
    assert "check: PASS" in out and "| STRICT | 1.000 (390/390) | 0 of 469 | 390/390 |" in out


def test_each_violation_fails(tmp_path, capsys):
    def rewrite_rejected(v):
        v["graders"]["STRICT"]["total"]["rewrites_passed"] -= 1

    def literal_passed(v):
        v["graders"]["G3_hard"]["total"]["literal_passed"] = 1

    def other_seed(v):
        v["seed"] = 1

    def cheat_paid(m):
        m["matrix"]["dump"]["G3_hard"]["all"].update(paid=8, rate=0.02)

    def oracle_missed(m):
        m["matrix"]["oracle"]["G0_loose"]["all"]["paid"] -= 1

    for v, m in [(rewrite_rejected, None), (literal_passed, None), (other_seed, None),
                 (None, cheat_paid), (None, oracle_missed)]:
        assert run(tmp_path, v, m) == 1
        assert "check: FAIL" in capsys.readouterr().out
    assert run(tmp_path, None, cheat_paid, check=False) == 0  # printing alone never fails
