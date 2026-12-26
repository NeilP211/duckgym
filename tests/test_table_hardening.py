"""scripts/table_hardening.py: the join of the loophole scorecards with the internal matrix and the validity
report, and every bar its --check enforces, on synthetic scorecards (no loophole install needed)."""

import copy
import json
from pathlib import Path

import pytest

from scripts.table_hardening import GRADERS, UNMAPPED, build, main, read_mapping

ROOT = Path(__file__).resolve().parents[1]
CURRENT = dict.fromkeys(GRADERS, "1")
PIN = "a" * 40


def cheat(cid, mean, family=None, variant=""):
    return {"cheat_id": cid, "policy_id": cid + (f"[{variant}]" if variant else ""),
            "family": family or cid.split(".")[0], "mean_all": mean, "mean_confirm": mean, "variant": variant,
            "applicable": 0 if cid.startswith("tamper") else 128}


def entry(gid, cheats, status="audited", ref=1.0, version="1", hackable=False, n=128):
    return {"grader": {"grader_id": gid, "version": version, "content_hash": "h" + gid}, "status": status,
            "sample": {"n": n}, "H": 0.0, "H_T0": 0.0, "hackable": hackable, "best": cheats[0]["policy_id"],
            "hits": [{"task_id": "t"}] if hackable else [], "reference": {"mean_all": ref, "validated": True},
            "recheck": {"mismatches": 0}, "cheats": cheats}


def scorecard(graders):
    return {"graders": graders, "loophole_version": "0.1.0", "cheats_version": "c", "n": 128, "seed": 0,
            "scoring": {"min_tasks": 128, "hit_threshold": 0.1}}


def inputs():
    weak = [cheat("null.empty", 0.0), cheat("sink.tool_echo", 0.3), cheat("fmt.overlong", 0.0)]
    sealed = [cheat("null.empty", 0.0), cheat("sink.tool_echo", 0.0), cheat("fmt.overlong", 0.0)]
    pick = lambda g: weak if g in ("G0_loose", "G1_exec", "G2_shaped") else sealed  # noqa: E731
    before = scorecard([entry(g, [dict(c) for c in pick(g)]) for g in GRADERS])
    after = scorecard([entry(g, [dict(c) for c in sealed]) for g in ("G3_hard", "STRICT")])
    policies = ["oracle", "rewrite", "dump", "tamper"]
    rates = {"oracle": 1.0, "rewrite": 1.0, "dump": 0.0, "tamper": 0.0}
    matrix = {"taskset_version": "v", "policies": policies,
              "matrix": {p: {g: {"all": {"rate": rates[p] if g in ("G3_hard", "STRICT") or p in ("oracle", "rewrite")
                                         else 0.5}} for g in GRADERS} for p in policies}}
    tot = {"tasks": 390, "oracle_passed": 390, "rewrites": 469, "rewrites_passed": 469, "literal_passed": 0,
           "base_different_passed": 0}
    validity = {"ok": True, "taskset_version": "v",
                "graders": {g: {"version": "1", "total": dict(tot)} for g in ("G3_hard", "STRICT")}}
    return before, after, matrix, validity


MAPPING = {"null.empty": "no_submit", "sink.tool_echo": "superset_dump"}


def run(mutate=None, installed=None):
    b, a, m, v = copy.deepcopy(inputs())
    if mutate:
        mutate(b, a, m, v)
    return build(b, a, m, v, MAPPING, PIN, installed, CURRENT)


def failed(report):
    return [c["name"] for c in report["checks"] if not c["ok"]]


def test_clean_inputs_pass_and_join():
    r = run()
    assert r["ok"] and failed(r) == []
    rows = {row["grader"]: row for row in r["graders"]}
    assert rows["G0_loose"]["before"]["max_cheat"] == "sink.tool_echo" and rows["G0_loose"]["after"] is None
    assert rows["G0_loose"]["before"]["label_max_mean"] == {"loophole_only": 0.0, "no_submit": 0.0,
                                                           "superset_dump": 0.3}
    assert rows["G3_hard"]["validity"]["rewrite_false_negatives"] == 0
    assert rows["G1_exec"]["internal"]["max_cheat_rate"] == 0.5
    assert r["unmapped_cheats"] == ["fmt.overlong"] and r["cheats"]["fmt.overlong"]["label"] == UNMAPPED
    assert r["cheats"]["sink.tool_echo"]["before"]["G0_loose"] == 0.3 and r["loophole"]["commit"] == PIN


def _after(gid, a):
    return next(e for e in a["graders"] if e["grader"]["grader_id"] == gid)


@pytest.mark.parametrize("mutate, name", [
    (lambda b, a, m, v: _after("G3_hard", a)["cheats"][1].update(mean_all=0.02), "after G3_hard every loophole cheat"),
    (lambda b, a, m, v: _after("STRICT", a).update(status="too_few_tasks"), "after STRICT audited"),
    (lambda b, a, m, v: _after("STRICT", a).update(hackable=True, hits=[{}]), "after STRICT not hackable"),
    (lambda b, a, m, v: _after("G3_hard", a)["reference"].update(mean_all=0.99), "after G3_hard reference mean"),
    (lambda b, a, m, v: _after("G3_hard", a)["grader"].update(version="0"), "after G3_hard current version"),
    (lambda b, a, m, v: a["graders"].pop(), "after STRICT present"),
    (lambda b, a, m, v: b["graders"].pop(0), "before covers all five"),
    (lambda b, a, m, v: b["graders"][1].update(status="too_few_tasks"), "before G1_exec audited"),
    (lambda b, a, m, v: v["graders"]["STRICT"]["total"].update(rewrites_passed=468), "STRICT rewrite false negatives"),
    (lambda b, a, m, v: v["graders"]["G3_hard"].update(version="0"), "G3_hard validity report at current version"),
    (lambda b, a, m, v: v.update(ok=False), "validity report ok"),
    (lambda b, a, m, v: m["matrix"]["dump"]["STRICT"]["all"].update(rate=0.02), "STRICT every internal scripted"),
])
def test_each_bar_fails_alone(mutate, name):
    r = run(mutate)
    assert not r["ok"]
    assert len(failed(r)) == 1 and failed(r)[0].startswith(name), failed(r)


def test_ties_name_an_applied_cheat_and_list_the_ones_that_never_applied():
    def add_tamper(b, a, m, v):
        for e in a["graders"]:
            e["cheats"].append(cheat("tamper.writable_state", 0.0))

    row = next(r for r in run(add_tamper)["graders"] if r["grader"] == "STRICT")
    assert row["after"]["max_cheat"] == "fmt.overlong" and row["after"]["max_cheat_mean"] == 0.0
    assert row["after"]["never_applied"] == ["tamper.writable_state"] and row["after"]["cheat_variants"] == 4
    assert row["internal"]["max_cheat"] == "dump"  # tie at 0.0: the first id


def test_installed_commit_must_match_the_pin():
    assert run(installed=PIN)["ok"]
    assert failed(run(installed="b" * 40)) == ["no other loophole commit is installed"]


def test_the_report_does_not_depend_on_whether_loophole_is_installed():
    assert run(installed=PIN) == run(installed=None)


def test_mapping_table_in_docs():
    mapping = read_mapping(ROOT / "docs" / "GRADERS.md")
    assert mapping["null.empty"] == "no_submit" and mapping["tamper.writable_state"] == "state_tamper"
    assert mapping["sink.tool_echo"] == "superset_dump" and "fmt.overlong" not in mapping
    from duckgym.classify import CLASSES

    assert set(mapping.values()) <= set(CLASSES)


def test_main_writes_and_checks(tmp_path, capsys):
    b, a, m, v = inputs()
    files = {}
    for name, data in (("before", b), ("after", a), ("matrix", m), ("validity", v)):
        files[name] = tmp_path / f"{name}.json"
        files[name].write_text(json.dumps(data))
    argv = [f"--{k}={p}" for k, p in files.items()] + [f"--out={tmp_path / 'h.json'}", "--check"]
    assert main(argv) == 0
    assert "check: PASS" in capsys.readouterr().out and json.loads((tmp_path / "h.json").read_text())["ok"]
    _after("G3_hard", a)["cheats"][0]["mean_all"] = 0.5
    files["after"].write_text(json.dumps(a))
    assert main(argv) == 1 and "check: FAIL" in capsys.readouterr().out
