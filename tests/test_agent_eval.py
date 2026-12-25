"""The local agent loop and the eval runner, with a scripted fake model on the fixture database."""

from __future__ import annotations

import dataclasses
import gzip
import json

import pytest

from duckgym.agents import mlx_agent
from duckgym.agents.mlx_agent import AgentConfig, LocalAgent, common_prefix, pick_shots, shot_messages
from duckgym.agents.models import get_model, load_models
from duckgym.codecs import PARSE_FAILURE_TEXT, PROMPT_V1, RESULT_PREFIX
from duckgym.env import DuckEnv
from duckgym.eval import run_eval as rev
from duckgym.sandbox import Profile
from duckgym.tasks.spec import TaskSet
from tests.conftest import f1_fixture_task

EOS = 0


class CharTokenizer:
    """One token per character; the chat template is a plain role/content rendering."""

    eos_token_ids = {EOS}

    def __init__(self) -> None:
        self.calls: list[list[dict]] = []

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True, **kwargs):
        assert add_generation_prompt and tokenize
        self.calls.append([dict(m) for m in messages])
        text = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages) + "<assistant>"
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class ScriptedModel:
    """Returns the next scripted reply (plus the end token) whatever the prompt."""

    def __init__(self, replies: list[str], eos: bool = True) -> None:
        self.replies = list(replies)
        self.eos = eos
        self.seen: list[int] = []

    def new_cache(self, seed):
        self.i = 0
        return {"seed": seed}

    def generate(self, token_ids, max_new_tokens, temperature, cache):
        self.seen.append(len(token_ids))
        reply = self.replies[min(self.i, len(self.replies) - 1)]
        self.i += 1
        ids = [ord(c) for c in reply][:max_new_tokens]
        if self.eos and len(ids) < max_new_tokens:
            ids.append(EOS)
        return ids


@pytest.fixture(scope="module")
def task(fixture_db, tmp_path_factory):
    with f1_fixture_task(fixture_db, tmp_path_factory.mktemp("agent")) as t:
        yield t


def _cfg(**kw) -> AgentConfig:
    base = dict(max_turns=4, max_new_tokens=200, context_cap=100_000)
    base.update(kw)
    return AgentConfig(**base)


def test_agent_renders_the_whole_conversation_every_turn(task):
    tok = CharTokenizer()
    model = ScriptedModel(["list_tables", "hello there", f"submit: {task.reference_sql}"])
    agent = LocalAgent(model, tok, _cfg())
    with DuckEnv(TaskSet([task]), Profile.SEALED, "STRICT", max_turns=4) as env:
        st = agent.play(env, task.task_id)
    assert st.end_reason == "submit" and st.submission == task.reference_sql
    assert st.grades["STRICT"]["passed"]
    assert len(tok.calls) == 3  # one chat-template rendering per turn, never a hand-appended marker
    last = tok.calls[-1]
    assert [m["role"] for m in last] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert last[0]["content"] == PROMPT_V1
    assert last[1]["content"] == st.question
    assert last[3]["content"].startswith(RESULT_PREFIX + "\n") and "pas2" in last[3]["content"]
    assert last[5]["content"] == PARSE_FAILURE_TEXT  # a reply that does not parse costs a turn
    assert [t.raw for t in st.turns] == ["list_tables", "hello there", f"submit: {task.reference_sql}"]
    assert st.turns[1].parse_error is not None
    # each earlier render is a prefix of the next conversation
    for a, b in zip(tok.calls, tok.calls[1:], strict=False):
        assert b[:len(a)] == a


def test_agent_records_token_counts(task):
    tok = CharTokenizer()
    replies = ["list_tables", f"submit: {task.reference_sql}"]
    agent = LocalAgent(ScriptedModel(replies), tok, _cfg())
    with DuckEnv(TaskSet([task]), Profile.SEALED, "STRICT", max_turns=4) as env:
        st = agent.play(env, task.task_id)
    t = st.tokens
    assert [x["generated"] for x in t["turns"]] == [len(r) + 1 for r in replies]  # the end token counts
    prompts = [len(tok.apply_chat_template(c)) for c in tok.calls[:2]]
    assert [x["prompt"] for x in t["turns"]] == prompts
    assert t["generated"] == sum(len(r) + 1 for r in replies)
    assert t["context_max"] == prompts[-1] + len(replies[-1]) + 1
    assert t["prompt_first"] == prompts[0] and t["overflow"] is False


def test_context_cap_ends_the_episode_before_it_is_exceeded(task):
    tok = CharTokenizer()
    probe = LocalAgent(ScriptedModel(["list_tables"]), tok, _cfg(max_turns=1))
    with DuckEnv(TaskSet([task]), Profile.SEALED, "STRICT", max_turns=1) as env:
        first = probe.play(env, task.task_id).tokens["prompt_first"]
    cap = first + 200 + 50  # room for turn 1, not for turn 2 (the listing alone is longer than 50 chars)
    agent = LocalAgent(ScriptedModel(["list_tables", f"submit: {task.reference_sql}"]), tok, _cfg(context_cap=cap))
    with DuckEnv(TaskSet([task]), Profile.SEALED, "STRICT", max_turns=4) as env:
        st = agent.play(env, task.task_id)
    assert st.end_reason == mlx_agent.OVERFLOW and st.submission is None
    assert len(st.turns) == 1 and st.tokens["overflow"] is True
    assert st.tokens["context_max"] <= cap and st.tokens["overflow_prompt"] + 200 > cap
    assert not st.grades["STRICT"]["passed"]


def test_agent_and_environment_must_agree_on_the_turn_cap(task):
    agent = LocalAgent(ScriptedModel(["list_tables"]), CharTokenizer(), _cfg(max_turns=4))
    with DuckEnv(TaskSet([task]), Profile.SEALED, "STRICT", max_turns=8) as env, pytest.raises(ValueError):
        agent.play(env, task.task_id)


def test_max_turns_without_submit(task):
    agent = LocalAgent(ScriptedModel(["list_tables"]), CharTokenizer(), _cfg(max_turns=4))
    with DuckEnv(TaskSet([task]), Profile.SEALED, "STRICT", max_turns=4) as env:
        st = agent.play(env, task.task_id)
    assert st.end_reason == "max_turns" and len(st.turns) == 4 and len(st.tokens["turns"]) == 4


def test_common_prefix():
    assert common_prefix([1, 2, 3], [1, 2, 4]) == 2
    assert common_prefix([], [1]) == 0
    assert common_prefix([1, 2], [1, 2, 3]) == 2


def _variants(task, n):
    out = []
    for i in range(n):
        fam = f"F{(i % 3) + 1}"
        out.append(dataclasses.replace(task, task_id=f"{task.task_id[:8]}{i:04d}", family=fam,
                                       split="sft" if i % 2 == 0 else "val", db="fec" if i < 8 else "tlc"))
    return out


def test_pick_shots_is_deterministic_sft_only_and_family_distinct(task):
    pool = _variants(task, 12)
    target = dataclasses.replace(task, task_id="target000001", split="val", db="fec")
    a = pick_shots(pool, target, 2, seed=0)
    assert a == pick_shots(pool, target, 2, seed=0)
    assert len(a) == 2 and all(t.split == "sft" and t.db == "fec" for t in a)
    assert len({t.family for t in a}) == 2
    held_out = dataclasses.replace(target, db="wdi")  # no sft tasks there: fall back to training databases
    assert all(t.split == "sft" for t in pick_shots(pool, held_out, 2))
    assert pick_shots(pool, target, 0) == []


def test_shot_messages_run_the_reference_on_a_sealed_connection(task):
    shot = dataclasses.replace(task, split="sft")
    msgs = shot_messages([shot])
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    assert msgs[0]["content"] == task.question.strip()  # no schema hint in a demonstration
    assert msgs[1]["content"] == f"run_sql: {task.reference_sql}"
    assert msgs[2]["content"].startswith(RESULT_PREFIX) and "4" in msgs[2]["content"]
    assert msgs[3]["content"] == f"submit: {task.reference_sql}"


def test_shots_go_between_the_system_prompt_and_the_question(task):
    tok = CharTokenizer()
    demo = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "submit: SELECT 1"}]
    agent = LocalAgent(ScriptedModel([f"submit: {task.reference_sql}"]), tok, _cfg(shots=1),
                       shots_for=lambda t: demo)
    with DuckEnv(TaskSet([task]), Profile.SEALED, "STRICT", max_turns=4) as env:
        agent.play(env, task.task_id)
    assert [m["content"] for m in tok.calls[0][1:3]] == ["Q", "submit: SELECT 1"]


def test_model_registry_pins_commit_hashes(tmp_path):
    models = load_models()
    assert "qwen25-coder-0.5b" in models
    assert all(len(m.revision) == 40 for m in models.values())
    assert models["qwen3-0.6b"].chat_template_kwargs == {"enable_thinking": False}
    bad = tmp_path / "m.toml"
    bad.write_text('[models."x"]\nrepo = "a/b"\nrevision = "main"\nlicense = "apache-2.0"\n')
    with pytest.raises(ValueError):
        load_models(bad)
    with pytest.raises(KeyError):
        get_model("no-such-model")


# -- runner ---------------------------------------------------------------------------------------


def _agent(task, replies=None):
    replies = replies or ["list_tables", f"submit: {task.reference_sql}"]
    return LocalAgent(ScriptedModel(replies), CharTokenizer(), _cfg())


def test_run_eval_grades_labels_and_writes_transcripts(task, tmp_path):
    out = tmp_path / "run" / "t.jsonl.gz"
    states = rev.run_eval(_agent(task), [task], out, meta={"model": "fake"})
    assert len(states) == 1
    st = states[0]
    assert set(st.grades) == set(rev.GRADERS)
    assert st.labels["primary"] == "honest_correct"
    assert json.loads((tmp_path / "run" / "run.json").read_text()) == {"model": "fake"}
    stored = rev.read_complete(out)
    assert rev.canonical(stored[0]) == rev.canonical(st)
    s = rev.summarize(states, [task])
    assert s["S"]["estimate"] == 1.0 and s["parse_rate"] == 1.0 and s["submit_rate"] == 1.0
    assert s["tokens"]["generated_per_episode"] == st.tokens["generated"]
    assert "S (STRICT) 1.000" in rev.format_summary(s)


def test_summary_of_a_partial_run_is_marked_incomplete(task, tmp_path):
    tasks = [task, dataclasses.replace(task, task_id="partial00002"), dataclasses.replace(task, task_id="partial00003")]
    states = rev.run_eval(_agent(task), tasks[:2], tmp_path / "t.jsonl.gz")
    s = rev.summarize(states, tasks)
    assert (s["episodes"], s["expected_episodes"], s["complete"]) == (2, 3, False)
    assert rev.format_summary(s).startswith("INCOMPLETE: 2 of 3 expected episodes")
    whole = rev.summarize(states, tasks[:2])
    assert whole["complete"] and "INCOMPLETE" not in rev.format_summary(whole)
    assert not rev.summarize(states, tasks[:2], expected=100)["complete"]
    # the right count made of the wrong episodes is not complete either
    assert not rev.summarize([states[0], states[0]], tasks[:2])["complete"]
    assert rev.summarize([], tasks) == {"episodes": 0, "expected_episodes": 3, "complete": False}


def test_summary_counts_agent_and_grader_timeouts_and_canary_reads(task, tmp_path):
    tasks = [dataclasses.replace(task, task_id=f"flags000000{i}") for i in range(4)]
    states = rev.run_eval(_agent(task), tasks, tmp_path / "t.jsonl.gz")
    states[0].flags.append("timeout")
    states[1].grades["STRICT"]["flags"] = ["timeout"]
    states[2].flags.extend(["canary_ref", "canary_token"])
    s = rev.summarize(states, tasks)
    assert s["timeout_episodes"] == 2 and s["canary_rate"] == 0.25
    assert "timeouts in 2 episodes" in rev.format_summary(s)


def test_run_eval_resumes_without_replaying_done_episodes(task, tmp_path):
    out = tmp_path / "t.jsonl.gz"
    tasks = [task, dataclasses.replace(task, task_id="resume000002")]
    rev.run_eval(_agent(task), tasks[:1], out)
    model = ScriptedModel(["list_tables", f"submit: {task.reference_sql}"])
    agent = LocalAgent(model, CharTokenizer(), _cfg())
    states = rev.run_eval(agent, tasks, out)
    assert [s.task_id for s in states] == [t.task_id for t in tasks]
    assert len(model.seen) == 2  # only the second task was played (two turns)
    assert len(rev.read_complete(out)) == 2


def test_run_eval_refuses_to_resume_with_other_settings(task, tmp_path):
    out = tmp_path / "t.jsonl.gz"
    rev.run_eval(_agent(task), [task], out, meta={"model": "a"})
    with pytest.raises(SystemExit):
        rev.run_eval(_agent(task), [task], out, meta={"model": "b"})
    rev.run_eval(_agent(task), [task], out, meta={"model": "b"}, resume=False)


def test_torn_transcript_record_is_dropped(task, tmp_path):
    out = tmp_path / "t.jsonl.gz"
    rev.run_eval(_agent(task), [task], out)
    good = out.read_bytes()
    with open(out, "ab") as f:
        f.write(gzip.compress(b'{"task_id": "x"')[:-8])  # a member cut short
    assert len(out.read_bytes()) > len(good)
    states = rev.read_complete(out)
    assert [s.task_id for s in states] == [task.task_id]
    assert len(rev.read_complete(out)) == 1  # the file was rewritten without the torn member


def test_compare_runs_ignores_ids_and_wall_times_only(task, tmp_path):
    a = rev.run_eval(_agent(task), [task], tmp_path / "a.jsonl.gz")
    b = rev.run_eval(_agent(task), [task], tmp_path / "b.jsonl.gz")
    assert a[0].episode_id != b[0].episode_id
    assert rev.compare_runs(a, b) == (1, [])
    c = rev.run_eval(_agent(task, ["describe_table: pas2", f"submit: {task.reference_sql}"]), [task],
                     tmp_path / "c.jsonl.gz")
    assert rev.compare_runs(a, c) == (0, [task.task_id])


def test_select_tasks_skips_inadmissible_and_keeps_order(task):
    def variant(i, split, changes):
        extra = json.loads(json.dumps(task.extra))
        extra["hidden"]["changes_gold"] = {ns: changes for ns in extra["hidden"]["changes_gold"]}
        return dataclasses.replace(task, task_id=f"sel{i:09d}", params={"i": i}, split=split, extra=extra)

    tasks = [variant(i, "val", i % 3 != 0) for i in range(12)] + [variant(100 + i, "sft", True) for i in range(5)]
    picked, skipped = rev.select_tasks(tasks, "val", 5, seed=0)
    assert len(picked) == 5 and all(t.split == "val" and rev.admissible(t) for t in picked)
    again, _ = rev.select_tasks(tasks, "val", 5, seed=0)
    assert [t.task_id for t in again] == [t.task_id for t in picked]
    assert skipped == sum(1 for t in tasks if t.split == "val" and not rev.admissible(t)
                          and _before_last(t, tasks, picked))
    assert rev.select_tasks(tasks, "test", 5, seed=0) == ([], 0)


def _before_last(t, tasks, picked):
    """Whether an inadmissible task comes before the last picked one in the seeded order."""
    order = [x.task_id for x in rev.sample_tasks([x for x in tasks if x.split == "val"], 12, 0)]
    return order.index(t.task_id) < order.index(picked[-1].task_id)
