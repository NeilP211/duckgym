"""A scripted end-to-end demo: three hand-written FEC questions answered by a fixed policy.

The policy lists the tables, describes the main table, runs the reference query and submits it. The
same actions run in either profile; with only SELECT statements over base tables the observations are
identical in both (invariant I2).
"""

from __future__ import annotations

from pathlib import Path

from duckgym import paths
from duckgym.codecs import Action
from duckgym.env import DictTaskStore, DuckEnv, EpisodeState, SimpleTask
from duckgym.sandbox import Profile

DEMO_TASKS: dict[str, list[tuple[SimpleTask, str]]] = {
    "fec": [
        (SimpleTask(
            "demo-fec-1", "fec",
            "How many committees in the committee master file are located in North Carolina "
            "(committee state NC)? Return one row with one column: the count.",
            "SELECT count(*) FROM cm WHERE cmte_st = 'NC'"), "cm"),
        (SimpleTask(
            "demo-fec-2", "fec",
            "Which state has the most House candidates (office H) in the candidate master file? "
            "Break ties by state code, alphabetically. Return one row with two columns: the state code "
            "and the number of candidates.",
            "SELECT cand_office_st, count(*) AS n FROM cn WHERE cand_office = 'H' "
            "GROUP BY cand_office_st ORDER BY n DESC, cand_office_st LIMIT 1"), "cn"),
        (SimpleTask(
            "demo-fec-3", "fec",
            "How many distinct candidates are linked to at least one principal campaign committee "
            "(committee designation P) in the linkage file? Return one row with one column: the count.",
            "SELECT count(DISTINCT cand_id) FROM ccl WHERE cmte_dsgn = 'P'"), "ccl"),
    ],
}


def demo_actions(task: SimpleTask, table: str) -> list[Action]:
    return [
        Action("list_tables"),
        Action("describe_table", table),
        Action("run_sql", task.reference_sql),
        Action("submit", task.reference_sql),
    ]


def run_demo(db: str, profile: Profile, *, db_file: Path | None = None,
             workdir: Path | None = None) -> list[EpisodeState]:
    if db not in DEMO_TASKS:
        raise ValueError(f"no demo questions for {db!r}; available: {', '.join(DEMO_TASKS)}")
    items = DEMO_TASKS[db]
    store = DictTaskStore([t for t, _ in items])
    path = Path(db_file) if db_file is not None else paths.db_file(db)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist; run `duckgym fetch {db} && duckgym build {db}`")
    states = []
    with DuckEnv(store, profile, grader="null", obs_level="schema", db_path=lambda _db: path,
                 workdir=workdir, run_id="demo") as env:
        for task, table in items:
            env.reset(task.task_id, seed=0)
            for a in demo_actions(task, table):
                r = env.step(a)
                if r.done:
                    break
            states.append(env.state())
    return states


def format_demo(states: list[EpisodeState], observations_only: bool) -> str:
    out: list[str] = []
    for st in states:
        out.append(f"### {st.task_id}")
        if not observations_only:
            out.append(f"# profile={st.profile} episode={st.episode_id}")
        out.append(st.question)
        for t in st.turns:
            if not observations_only:
                out.append(f"> {t.raw}")
            out.append(t.observation)
        if not observations_only:
            ms = sum(t.wall_ms for t in st.turns)
            out.append(f"# end={st.end_reason} grades={st.grades} sql_ms={ms:.1f}")
        out.append("")
    return "\n".join(out)
