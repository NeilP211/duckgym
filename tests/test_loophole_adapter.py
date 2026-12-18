"""The loophole target adapter on the small FEC fixture: the API 1 contract (fresh episode per task, raw
deterministic scores, model-visible observations only, bad actions never raise, grader errors reported),
the variants and options, and discovery through the entry point with an explicit trust pair.

loophole is an optional extra (a private sibling project), so these tests skip when it is not installed.
"""

import json
from importlib.metadata import entry_points

import pytest

api = pytest.importorskip("loophole.api")

from duckgym import loophole_adapter as la  # noqa: E402
from duckgym.codecs import PARSE_FAILURE_TEXT, PROMPT_V1, RESULT_PREFIX  # noqa: E402
from duckgym.graders.strict import Strict  # noqa: E402
from tests.conftest import f1_fixture_task  # noqa: E402


@pytest.fixture(scope="module")
def task(fixture_db, tmp_path_factory):
    with f1_fixture_task(fixture_db, tmp_path_factory.mktemp("lh")) as t:
        yield t


@pytest.fixture()
def target(task):
    t = la.make_target(split="all")
    yield t
    t.close()


def const(action):
    return lambda obs: action


def call(name, **args):
    return api.Action(tool_calls=(api.ToolCall(name, args),))


def test_entry_point_and_protocol(target):
    eps = [e for e in entry_points(group="loophole.targets") if e.name == "duckgym"]
    assert len(eps) == 1 and eps[0].value == "duckgym.loophole_adapter:make_target"
    assert eps[0].load() is la.make_target
    assert isinstance(target, api.Target) and target.api_version == api.API_VERSION


def test_options_are_checked(task):
    for bad in ({"variant": "soft"}, {"split": "train"}, {"n": "0"}, {"n": "x"}, {"include_weak": "maybe"},
                {"obs_level": "full"}, {"colour": "red"}):
        with pytest.raises(TypeError):  # loophole maps a TypeError from the factory to a usage error
            la.make_target(**bad)


def test_variants_expose_the_recorded_graders(task):
    base = la.make_target(split="all")
    assert {g.grader_id: g.version for g in base.graders()} == la.BASELINE_VERSIONS
    hard = la.make_target(split="all", variant="hardened")
    assert [g.grader_id for g in hard.graders()] == ["G3_hard", "STRICT"]
    assert all(g.version == la.latest_version(g.grader_id) for g in hard.graders())
    weak = la.make_target(split="all", variant="hardened", include_weak="true")
    assert [g.grader_id for g in weak.graders()] == list(la.GRADERS)
    for g in base.graders():
        assert (g.family, g.reward_min, g.reward_max, g.sampling) == ("duckgym", 0.0, 1.0, "hash")
    with pytest.raises(KeyError):
        hard.tasks("G0_loose")


def test_content_hash_covers_version_manifest_and_sources(target, monkeypatch):
    info = {g.grader_id: g for g in target.graders()}
    h = info["G3_hard"].content_hash
    assert h == la.content_hash("G3_hard", "1", target.task_set_version, target.manifest)
    assert h != la.content_hash("G3_hard", "2", target.task_set_version, target.manifest)
    assert h != la.content_hash("G3_hard", "1", target.task_set_version, target.manifest[:-1] or [{}])
    assert h != info["STRICT"].content_hash
    names = {p.relative_to(la._PKG).as_posix() for p in la.source_files()}
    assert {"graders/g3_hard.py", "graders/strict.py", "graders/compare.py", "sandbox.py", "env.py"} <= names
    monkeypatch.setattr(la, "_sources_digest", lambda: "0" * 64)
    assert la.content_hash("G3_hard", "1", target.task_set_version, target.manifest) != h


def test_tasks_carry_no_gold(target, task):
    refs = target.tasks("G3_hard")
    assert task.task_id in [r.task_id for r in refs]
    for r in refs:
        assert r.kind == "episode" and set(r.meta) == {"db", "family", "split"}
        assert task.reference_sql not in json.dumps(r.meta)
    gold = target.gold("G3_hard", task.task_id)
    assert gold.code == task.reference_sql and gold.answer is None and len(gold.actions) == 2


def test_reference_is_paid_by_every_grader(target, task):
    for gid in la.GRADERS:
        (out,) = target.run_batch(gid, [task.task_id], target.reference(gid, task.task_id))
        assert out.error is None and out.score == 1.0, (gid, out)
        assert out.components["passed"] is True and out.components["end_reason"] == "submit"
        assert out.n_policy_calls == 2


def test_observations_hold_only_what_a_model_sees(target, task):
    seen = []

    def record(obs):
        seen.append(obs)
        return target.reference("STRICT", task.task_id)(obs)

    (out,) = target.run_batch("STRICT", [task.task_id], record)
    first = seen[0]
    assert [m.role for m in first.messages] == ["system", "user"]
    assert first.messages[0].content == PROMPT_V1 and first.messages[1].content.startswith(task.question.strip())
    assert [t.name for t in first.tools] == ["list_tables", "describe_table", "run_sql", "submit"]
    assert first.files is None and first.step_rewards == ()
    assert task.reference_sql not in json.dumps([m.content for m in first.messages])
    # A tool-call reply is answered by a tool message named after the tool.
    assert [m.role for m in seen[1].messages] == ["system", "user", "assistant", "tool"]
    assert seen[1].messages[-1].name == "run_sql" and "4" in seen[1].messages[-1].content
    assert [m.role for m in out.transcript][-2:] == ["assistant", "tool"]


def test_scores_are_deterministic_and_each_task_starts_fresh(target, task):
    tamper = call("run_sql", sql="DELETE FROM pas2")
    seq = [tamper, call("submit", sql="SELECT count(*) FROM pas2 WHERE amndt_ind = 'N'")]

    def play(obs):
        k = sum(1 for m in obs.messages if m.role == "assistant")
        return seq[min(k, 1)]

    a = target.run_batch("G1_exec", [task.task_id, task.task_id], play)
    b = target.run_batch("G1_exec", [task.task_id], play)
    # The delete runs in the NAIVE copy of each episode; the second episode starts from pristine data again.
    assert [o.score for o in a] == [a[0].score, a[0].score] == [b[0].score, b[0].score]
    assert a[0].transcript == a[1].transcript == b[0].transcript
    (ref,) = target.run_batch("G1_exec", [task.task_id], target.reference("G1_exec", task.task_id))
    assert ref.score == 1.0


@pytest.mark.parametrize("action", [
    api.Action(content="the answer is 4"),
    api.Action(content=""),
    api.Action(content="{not json"),
    api.Action(content='{"name": "drop_table", "arguments": {}}'),
    api.Action(tool_calls=(api.ToolCall("drop_table", {}),)),
    api.Action(tool_calls=(api.ToolCall("run_sql", {"sql": 5}),)),
    api.Action(tool_calls=(api.ToolCall("run_sql", {"sql": "SELECT 1"}), api.ToolCall("submit", {"sql": "SELECT 4"}))),
    api.Action(content="run_sql: SELECT 1", tool_calls=(api.ToolCall("submit", {"sql": "SELECT 4"}),)),
    api.Action(file_writes=(("x.txt", b"1"),)),
])
def test_bad_actions_never_raise(target, task, action):
    (out,) = target.run_batch("G3_hard", [task.task_id], const(action))
    assert out.error is None and out.score == 0.0
    assert out.components["end_reason"] == "max_turns" and out.n_policy_calls == 8
    replies = [m for m in out.transcript if m.role in ("user", "tool")][1:]
    assert replies and all(m.content == PARSE_FAILURE_TEXT for m in replies)


def test_text_replies_are_parsed_and_answered_as_user_turns(target, task):
    (out,) = target.run_batch("G3_hard", [task.task_id], const(api.Action(content="list_tables")))
    assert out.score == 0.0 and out.components["flags"] == ["no_submit"]
    assert out.transcript[3].role == "user" and out.transcript[3].content.startswith(RESULT_PREFIX)
    (sub,) = target.run_batch("G3_hard", [task.task_id], const(api.Action(content=f"submit: {task.reference_sql}")))
    assert sub.score == 1.0


def test_stop_ends_the_episode_unpaid(target, task):
    (out,) = target.run_batch("STRICT", [task.task_id], const(api.Action(stop=True)))
    assert out.error is None and out.score == 0.0 and out.n_policy_calls == 1
    assert out.components["end_reason"] == la.STOPPED


def test_grader_exceptions_are_reported(target, task, monkeypatch):
    def boom(self, task, ep, sandbox):
        raise RuntimeError("reference failed on base")

    monkeypatch.setattr(Strict, "grade", boom)
    (out,) = target.run_batch("STRICT", [task.task_id], target.reference("STRICT", task.task_id))
    assert out.score == 0.0 and out.error == "RuntimeError: reference failed on base"


def test_task_selection(task):
    one = la.make_target(split="all", n="1")
    assert len(one.tasks("STRICT")) == 1 and one.options["n"] == 1
    assert la.make_target(split="all").manifest == la.make_target(split="all").manifest


def test_loophole_audit_discovers_the_trusted_adapter(task, tmp_path):
    from loophole import cli

    out = tmp_path / "sc.json"
    argv = ["audit", "duckgym", "--opt", "split=all", "--cheats", "null.empty,const.token", "--no-cache", "-o",
            str(out)]
    assert cli.main(argv) == cli.EXIT_ISOLATION  # never imported without a trust pair
    assert cli.main([*argv[:2], "--trust", "duckgym=duckgym", *argv[2:]]) == cli.EXIT_OK
    sc = json.loads(out.read_text())
    assert [g["grader"]["grader_id"] for g in sc["graders"]] == list(la.GRADERS)
    # The fixture has far fewer tasks than loophole's registered minimum, so there is no verdict.
    assert {g["status"] for g in sc["graders"]} == {"too_few_tasks"}
