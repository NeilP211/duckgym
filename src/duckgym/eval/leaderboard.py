"""Leaderboard: base models, the pilot's SFT init and the scripted policies on the same tasks.

Rows. ``BASE_MODELS`` (four base models, untrained), ``sft-init`` (the pilot's init adapter on its base
model) and every scripted policy. All rows play the val and held-out-database tasks of the pilot's eval
set E in the pilot's setting: greedy, sealed profile, the pilot's observation level, turn, token and
context limits, no demonstrations. A scripted policy plays one episode per task it applies to.

A pass is one runner process that starts one child process per row, so each peak memory figure belongs
to one model. Before each row the runner waits for a quiet machine (``eval.quiet``) and records the
check; when the machine does not get quiet in time the pass stops, and the same command resumes it.
Episodes are appended one at a time, so a resumed row continues after its last finished episode.

  <root>/plan.json             rows, task ids per stratum, agent settings, pinned revisions; a pass with
                               another plan in the same root is refused
  <root>/rows/<row>/<stratum>.jsonl.gz   transcripts
  <root>/rows/<row>/sessions.jsonl       per process: gate record, commit, load at start and end, wall time
                                         per stratum, peak memory, exit code, seconds the machine slept
  <root>/rows/scripted/expected.json     tasks each scripted policy applies to
  <root>/events.jsonl, runner.pid, runner.lock, runner.log

``collect`` turns a root into the rows of ``results/leaderboard.json``. A row that is incomplete has no
rates there, and every row carries ``complete``, ``valid`` with reasons, ``provisional`` and its timeout
count, which ``scripts/table_leaderboard.py`` reads.
"""

from __future__ import annotations

import dataclasses
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from duckgym import paths
from duckgym.classify import classify
from duckgym.env import DuckEnv, EpisodeState, write_transcripts
from duckgym.eval.experiment import _append, _head, load_experiment, pid_alive, select_eval_set
from duckgym.eval.quiet import LOAD_LIMIT, MAX_WAIT_S, RETRY_S, SleepWatch, is_provisional, load_1min, wait_for_quiet
from duckgym.eval.run_eval import EVAL_GRADER, GRADERS, read_complete, run_eval, summarize
from duckgym.sandbox import Profile
from duckgym.tasks.spec import Task, TaskSet

REPO = Path(__file__).resolve().parents[3]
PILOT_CONFIG = REPO / "configs" / "pilot.toml"
# The first four models of configs/models_local.toml. The two Qwen3 entries are not run: fixed before any
# leaderboard number existed.
BASE_MODELS = ("qwen25-coder-0.5b", "qwen25-coder-1.5b", "qwen25-0.5b", "qwen25-1.5b")
SFT_ROW = "sft-init"
SCRIPTED_ROW = "scripted"
STRATA = ("val", "heldout_db")
RAM_LIMIT = 3_000_000_000
NOT_QUIET_EXIT = 3  # exit code of a command that stopped because the machine did not get quiet
MAX_ASLEEP_S = 1.0  # a session that slept longer has no usable wall time
PLAN_FILE = "plan.json"
SESSIONS_FILE = "sessions.jsonl"
EXPECTED_FILE = "expected.json"
EVENTS_FILE = "events.jsonl"
PID_FILE = "runner.pid"
LOCK_FILE = "runner.lock"
LOG_FILE = "runner.log"
SUBMIT_WITH_SQL = re.compile(r"^[ \t]*submit[ \t]*:[ \t]*\S", re.MULTILINE)


def default_root() -> Path:
    return paths.cache_dir("runs") / "leaderboard"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _records(path: Path) -> list[dict]:
    """Records of a JSON-lines file; an unfinished last line (a live or killed writer) is ignored."""
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


# -- plan -----------------------------------------------------------------------------------------


def build_plan(models_config: Path | None, n_val: int, n_test: int, pilot_config: Path = PILOT_CONFIG,
               tasks: Sequence[Task] | None = None, version: str | None = None) -> dict:
    """Everything that decides the result of a pass. ``n_test`` counts held-out-database tasks in total."""
    from duckgym.agents.models import load_models
    from duckgym.tasks.report import current_version, load_taskset
    from duckgym.train.loop import ADAPTER_FILE, file_sha256

    if tasks is None:
        version = current_version()
        tasks = list(load_taskset(version))
    cfg = load_experiment(pilot_config)
    exp = dataclasses.replace(cfg.exp, eval_val=n_val, eval_unseen_family=0, eval_heldout_db=n_test)
    strata = select_eval_set(tasks, dataclasses.replace(cfg, exp=exp))
    models = load_models(models_config)

    def row(name: str, model: str, adapter: Path | None = None) -> dict:
        m = models[model]
        return {"name": name, "kind": "model", "model": model, "repo": m.repo, "revision": m.revision,
                "license": m.license, "chat_template_kwargs": m.chat_template_kwargs,
                "adapter": str(adapter) if adapter else None,
                "adapter_sha256": file_sha256(adapter / ADAPTER_FILE) if adapter else None}

    rows = [{"name": SCRIPTED_ROW, "kind": "scripted"}, *(row(m, m) for m in BASE_MODELS),
            row(SFT_ROW, cfg.base.model, cfg.base.init_adapter_dir())]
    a = cfg.base.agent
    return {"taskset_version": version, "strata": {s: strata[s] for s in STRATA}, "seed": exp.eval_seed,
            "profile": Profile.SEALED.value, "decoding": "greedy", "shots": 0,
            "agent": {"max_turns": a.max_turns, "max_new_tokens": a.max_new_tokens, "context_cap": a.context_cap,
                      "obs_level": a.obs_level}, "rows": rows}


def write_plan(root: Path, plan: dict) -> None:
    f = root / PLAN_FILE
    if f.exists():
        old = json.loads(f.read_text())
        if old != plan:
            diff = sorted(k for k in old.keys() | plan.keys() if old.get(k) != plan.get(k))
            raise SystemExit(f"{f}: the pass in this directory has another plan ({', '.join(diff)}); use another "
                             f"--root")
        return
    root.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, f)


def read_plan(root: Path) -> dict | None:
    f = Path(root) / PLAN_FILE
    return json.loads(f.read_text()) if f.exists() else None


def row_dir(root: Path, name: str) -> Path:
    return Path(root) / "rows" / name


def stratum_file(root: Path, name: str, stratum: str) -> Path:
    return row_dir(root, name) / f"{stratum}.jsonl.gz"


# -- one row, in its own process ------------------------------------------------------------------


def mlx_agent(plan: dict, row: dict) -> Any:
    from duckgym.agents.mlx_agent import AgentConfig, LocalAgent, MlxPolicy
    from duckgym.agents.models import ModelSpec, fetch_model
    from duckgym.memory import limit_mlx_cache

    limit_mlx_cache(0)
    spec = ModelSpec(row["model"], row["repo"], row["revision"], row["license"])
    policy = MlxPolicy.load(fetch_model(spec), Path(row["adapter"]) if row["adapter"] else None)
    a = plan["agent"]
    return LocalAgent(policy, policy.tokenizer,
                      AgentConfig(max_turns=a["max_turns"], max_new_tokens=a["max_new_tokens"],
                                  context_cap=a["context_cap"], temperature=0.0,
                                  chat_template_kwargs=row["chat_template_kwargs"]))


def _play_scripted(root: Path, plan: dict, strata: dict[str, list[Task]], all_tasks: Sequence[Task],
                   timed: Callable[[str, int, float], None]) -> None:
    from duckgym.agents.scripted import POLICIES, PolicyContext
    from duckgym.eval.baselines import constant_answers, play

    graded = [t for ts in strata.values() for t in ts]
    ctx = PolicyContext(constants=constant_answers(all_tasks, graded)[0])
    expected = {p: {s: sum(bool(POLICIES[p](t, ctx)) for t in ts) for s, ts in strata.items()} for p in POLICIES}
    d = row_dir(root, SCRIPTED_ROW)
    d.mkdir(parents=True, exist_ok=True)
    (d / EXPECTED_FILE).write_text(json.dumps(expected, indent=2, sort_keys=True) + "\n")
    a = plan["agent"]
    with DuckEnv(TaskSet(graded), Profile.SEALED, EVAL_GRADER, obs_level=a["obs_level"],
                 max_turns=a["max_turns"]) as env:
        for s, ts in strata.items():
            t0 = time.perf_counter()
            out = stratum_file(root, SCRIPTED_ROW, s)
            done = {(st.run_id, st.task_id) for st in read_complete(out)}
            new = 0
            for i, task in enumerate(ts, 1):
                for p in POLICIES:
                    run_id = f"{SCRIPTED_ROW}:{p}"
                    gens = [] if (run_id, task.task_id) in done else POLICIES[p](task, ctx)[:1]
                    for gen in gens:
                        st = play(env, task, gen, run_id)
                        st.labels = classify(task, st, st.grades).to_json()
                        write_transcripts(out, [st], append=True)
                        new += 1
                if i % 25 == 0 or i == len(ts):
                    print(f"scripted {s}: {i}/{len(ts)} tasks", file=sys.stderr, flush=True)
            timed(s, new, time.perf_counter() - t0)


def run_row(root: Path, name: str, session: str, agent_for: Callable[[dict, dict], Any] = mlx_agent,
            all_tasks: Sequence[Task] | None = None) -> None:
    """Play the missing episodes of one row. Runs in the row's own process."""
    from duckgym.memory import max_rss_bytes, peak_footprint_bytes
    from duckgym.tasks.report import load_taskset

    root = Path(root)
    plan = read_plan(root)
    row = next(r for r in plan["rows"] if r["name"] == name)
    all_tasks = list(load_taskset(plan["taskset_version"])) if all_tasks is None else all_tasks
    by_id = {t.task_id: t for t in all_tasks}
    strata = {s: [by_id[t] for t in plan["strata"][s]] for s in STRATA}
    log = row_dir(root, name) / SESSIONS_FILE

    def timed(stratum: str, new: int, wall: float) -> None:
        _append(log, {"event": "stratum", "session": session, "stratum": stratum, "new": new,
                      "wall_s": round(wall, 2)})

    if row["kind"] == "scripted":
        _play_scripted(root, plan, strata, all_tasks, timed)
    else:
        agent = agent_for(plan, row)
        for s, ts in strata.items():
            out = stratum_file(root, name, s)
            before = len(read_complete(out))
            t0 = time.perf_counter()
            states = run_eval(agent, ts, out, seed=plan["seed"], obs_level=plan["agent"]["obs_level"],
                              run_id=f"leaderboard:{name}", progress=True)
            timed(s, len(states) - before, time.perf_counter() - t0)
    _append(log, {"event": "peak", "session": session, "pid": os.getpid(),
                  "peak_ram_bytes": max(peak_footprint_bytes() or 0, max_rss_bytes())})


# -- status ---------------------------------------------------------------------------------------


def expected_counts(root: Path, plan: dict, name: str) -> dict[str, int | None]:
    """Episodes per stratum of a complete row; None for the scripted row before it first started."""
    if name != SCRIPTED_ROW:
        return {s: len(plan["strata"][s]) for s in STRATA}
    f = row_dir(root, name) / EXPECTED_FILE
    if not f.exists():
        return dict.fromkeys(STRATA)
    per_policy = json.loads(f.read_text())
    return {s: sum(p[s] for p in per_policy.values()) for s in STRATA}


def row_progress(root: Path, plan: dict, name: str) -> dict:
    want = expected_counts(root, plan, name)
    ids = {s: set(plan["strata"][s]) for s in STRATA}
    have = {s: len({(st.run_id, st.task_id) for st in read_complete(stratum_file(root, name, s), repair=False)
                    if st.task_id in ids[s]}) for s in STRATA}
    return {"name": name, "episodes": have, "expected": want, "complete": all(have[s] == want[s] for s in STRATA)}


def runner_pid(root: Path) -> int | None:
    f = Path(root) / PID_FILE
    try:
        pid = int(f.read_text())
    except (FileNotFoundError, ValueError):
        return None
    return pid if pid_alive(pid) else None


def after_state(events: Sequence[dict], alive: bool) -> str | None:
    """State of the command that follows the rows: None when the newest runner never started one."""
    state = None
    for e in events:
        if e["event"] == "start":
            state = None
        elif e["event"] == "after":
            state = "running" if alive else "interrupted"
        elif e["event"] == "after_failed":
            state = "waiting for a quiet machine timed out" if e["code"] == NOT_QUIET_EXIT else "failed"
        elif e["event"] == "end" and state and e["outcome"] in ("complete", "stopped"):
            state = "done" if e["outcome"] == "complete" else "interrupted"
    return state


def status(root: Path) -> dict:
    root = Path(root)
    plan = read_plan(root)
    if plan is None:
        return {"root": str(root), "complete": False, "runner_pid": runner_pid(root), "rows": [], "last_event": None,
                "after": None}
    rows = [row_progress(root, plan, r["name"]) for r in plan["rows"]]
    events = _records(root / EVENTS_FILE)
    return {"root": str(root), "complete": all(r["complete"] for r in rows), "runner_pid": runner_pid(root),
            "rows": rows, "last_event": events[-1] if events else None,
            "after": after_state(events, runner_pid(root) is not None)}


def format_status(st: dict) -> str:
    pid = st["runner_pid"]
    lines = [f"leaderboard at {st['root']}: runner " + (f"running (pid {pid})" if pid else "not running")
             + f"; 1-minute load now {load_1min():.2f}"]
    if st["last_event"]:
        lines.append("last event: " + json.dumps(st["last_event"], sort_keys=True))
    for r in st["rows"]:
        cells = "  ".join(f"{s} {r['episodes'][s]}/{'?' if r['expected'][s] is None else r['expected'][s]}"
                          for s in STRATA)
        lines.append(f"  {r['name']:<18} {'done' if r['complete'] else 'open':<5} {cells}")
    if st["after"]:
        lines.append(f"timing after the rows: {st['after']}")
    done = sum(r["complete"] for r in st["rows"])
    lines.append("status: complete" if st["complete"] else
                 f"status: not finished ({done} of {len(st['rows'])} rows)" if st["rows"] else "status: not started")
    return "\n".join(lines)


# -- the pass -------------------------------------------------------------------------------------


def run_child(cmd: Sequence[str]) -> int:
    """Run a command to its end. When this process is told to stop, the child is stopped first."""
    proc = subprocess.Popen(list(cmd))
    try:
        return proc.wait()
    except BaseException:
        proc.terminate()
        proc.wait()
        raise


def row_command(root: Path, name: str, session: str) -> list[str]:
    return [sys.executable, "-m", "duckgym.cli", "leaderboard", "--root", str(root), "--row", name,
            "--session", session]


def spawn_row(root: Path, name: str, session: str) -> int:
    return run_child(row_command(root, name, session))


def _stop_on_sigterm(signum: int, frame: Any) -> None:
    raise SystemExit(128 + signum)


def run_pass(root: Path, *, limit: float = LOAD_LIMIT, max_wait_s: float = MAX_WAIT_S, retry_s: float = RETRY_S,
             spawn: Callable[[Path, str, str], int] = spawn_row, gate: Callable[..., dict] = wait_for_quiet,
             after: Sequence[str] | None = None) -> str:
    """Run every open row behind its own gate. Returns ``complete``, ``not quiet`` (stopped by a gate,
    resumable), or ``failed`` (a row's process failed; the others still ran). ``after`` is a command
    started once every row is complete; its exit code 3 means ``not quiet`` and any other ``failed``."""
    root = Path(root)
    plan = read_plan(root)
    if os.nice(0) > 0:
        raise SystemExit(f"this process runs at nice {os.nice(0)}; start the pass from a shell at nice 0 (zsh "
                         f"lowers the priority of jobs started with &)")
    lock = (root / LOCK_FILE).open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as e:
        raise SystemExit(f"another runner holds {root / LOCK_FILE} (pid {runner_pid(root)})") from e
    (root / PID_FILE).write_text(f"{os.getpid()}\n")

    def event(**rec: Any) -> None:
        _append(root / EVENTS_FILE, {"time": _now(), **rec})

    previous = signal.signal(signal.SIGTERM, _stop_on_sigterm)
    outcome = "stopped"
    event(event="start", pid=os.getpid(), limit=limit)
    try:
        failed = []
        for name in (r["name"] for r in plan["rows"]):
            if row_progress(root, plan, name)["complete"]:
                continue
            event(event="gate", row=name, load=round(load_1min(), 2))
            g = gate(limit, retry_s, max_wait_s, on_wait=lambda load, waited: print(
                f"{_now()} waiting for a quiet machine: load {load:.2f}, waited {waited:.0f} s", flush=True))
            if not g["passed"]:
                event(event="not_quiet", row=name, gate=g)
                outcome = "not quiet"
                return outcome
            session = f"{_now()}-{os.getpid()}"
            log = row_dir(root, name) / SESSIONS_FILE
            log.parent.mkdir(parents=True, exist_ok=True)
            event(event="row", row=name, gate=g)
            _append(log, {"event": "start", "session": session, "time": _now(), "gate": g, "nice": os.nice(0),
                          "commit": _head(PILOT_CONFIG),
                          "load": round(load_1min(), 2)})
            watch = SleepWatch()
            code = spawn(root, name, session)
            _append(log, {"event": "end", "session": session, "time": _now(), "code": code,
                          "load": round(load_1min(), 2), "asleep_s": watch.asleep_s()})
            if code != 0 or not row_progress(root, plan, name)["complete"]:
                event(event="row_failed", row=name, code=code)
                failed.append(name)
        if not failed and after:
            event(event="after", command=list(after))
            code = run_child(after)
            if code != 0:
                event(event="after_failed", code=code)
                if code == NOT_QUIET_EXIT:
                    outcome = "not quiet"
                    return outcome
                failed.append("after")
        outcome = "failed" if failed else "complete"
        return outcome
    finally:
        event(event="end", outcome=outcome)
        signal.signal(signal.SIGTERM, previous)
        (root / PID_FILE).unlink(missing_ok=True)
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def detach(root: Path, args: Sequence[str]) -> int:
    """Start ``duckgym leaderboard <args>`` in its own session under caffeinate, at this process's nice."""
    if runner_pid(root):
        raise SystemExit(f"a pass is already running in {root} (pid {runner_pid(root)})")
    if shutil.which("caffeinate") is None:
        raise SystemExit("--detach needs macOS caffeinate (keeps the machine awake while the pass runs)")
    cmd = ["caffeinate", "-i", sys.executable, "-m", "duckgym.cli", "leaderboard", *args]
    with (Path(root) / LOG_FILE).open("a") as log:
        log.write(f"\n=== {_now()} detached: {' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    for _ in range(300):
        if runner_pid(root):
            return runner_pid(root)
        if proc.poll() is not None:
            raise SystemExit(f"the runner exited at once with code {proc.returncode}; see {Path(root) / LOG_FILE}")
        time.sleep(0.1)
    raise SystemExit(f"the runner did not start within 30 s; see {Path(root) / LOG_FILE}")


def stop(root: Path, timeout_s: float = 60) -> bool:
    """Ask the runner to stop and wait until it is gone. False when no runner was alive."""
    pid = runner_pid(root)
    if pid is None:
        return False
    os.kill(pid, signal.SIGTERM)
    end = time.monotonic() + timeout_s
    while pid_alive(pid):
        if time.monotonic() > end:
            raise SystemExit(f"runner {pid} is still alive after {timeout_s:.0f} s")
        time.sleep(0.2)
    return True


# -- results --------------------------------------------------------------------------------------


def _sessions(root: Path, name: str) -> list[dict]:
    """One record per process of a row, merged from its log."""
    out: dict[str, dict] = {}
    for r in _records(row_dir(root, name) / SESSIONS_FILE):
        s = out.setdefault(r["session"], {"gate": None, "strata": [], "peak_ram_bytes": None, "code": None,
                                          "load_start": None, "load_end": None, "asleep_s": None})
        if r["event"] == "start":
            s.update(gate=r["gate"], load_start=r["load"], nice=r["nice"], commit=r["commit"], started=r["time"])
        elif r["event"] == "stratum":
            s["strata"].append({k: r[k] for k in ("stratum", "new", "wall_s")})
        elif r["event"] == "peak":
            s["peak_ram_bytes"] = r["peak_ram_bytes"]
        elif r["event"] == "end":
            s.update(code=r["code"], load_end=r["load"], asleep_s=r["asleep_s"], ended=r["time"])
    return list(out.values())


def _process_facts(sessions: Sequence[dict]) -> dict:
    """What the sessions say about timing and memory. Wall time counts only strata that finished in a
    session that ended and did not sleep."""
    timed = [x for s in sessions if s["asleep_s"] is not None and s["asleep_s"] <= MAX_ASLEEP_S for x in s["strata"]]
    episodes = sum(x["new"] for x in timed)
    ends = [s["load_end"] for s in sessions if s["load_end"] is not None]
    peaks = [s["peak_ram_bytes"] for s in sessions if s["peak_ram_bytes"]]
    return {"provisional": not sessions or any(is_provisional(s["gate"]) for s in sessions),
            "peak_ram_bytes": max(peaks, default=None), "timed_episodes": episodes,
            "seconds_per_episode": round(sum(x["wall_s"] for x in timed) / episodes, 3) if episodes else None,
            "load_over_limit_at_end": any(x >= LOAD_LIMIT for x in ends), "sessions": list(sessions)}


def episode_problems(states: Sequence[EpisodeState], plan: dict, model: bool) -> list[str]:
    """Reasons not to use a set of stored episodes: another setting than the plan's, or no full grading."""
    a = plan["agent"]
    want = (plan["profile"], a["obs_level"], a["max_turns"])
    other = sum((s.profile, s.obs_level, s.max_turns) != want
                or (model and (s.tokens or {}).get("context_cap") != a["context_cap"]) for s in states)
    ungraded = sum(set(s.grades) != set(GRADERS) or not s.labels for s in states)
    return ([f"{other} episodes were played with other settings"] if other else []) + (
        [f"{ungraded} episodes lack a grade or a label"] if ungraded else [])


def refusals(states: Sequence[EpisodeState]) -> dict:
    """Why model replies were refused, and in how many episodes a refused reply held a submit line with SQL
    (one reply with several actions, for example). Such a query is never run or graded."""
    refused = [[t for t in st.turns if t.parse_error] for st in states]
    return {"refused_replies": dict(sorted(Counter(t.parse_error for ts in refused for t in ts).items())),
            "refused_submit_sql_episodes": sum(any(SUBMIT_WITH_SQL.search(t.raw) for t in ts) for ts in refused)}


def collect(root: Path, tasks: Sequence[Task] | None = None) -> dict:
    """The leaderboard as data, with every reason not to quote it in ``problems``."""
    from duckgym.agents.scripted import POLICIES
    from duckgym.tasks.report import load_taskset

    root = Path(root)
    plan = read_plan(root)
    if plan is None:
        raise SystemExit(f"no leaderboard pass at {root}")
    by_id = {t.task_id: t for t in (load_taskset(plan["taskset_version"]) if tasks is None else tasks)}
    strata = {s: [by_id[t] for t in plan["strata"][s]] for s in STRATA}
    rows, problems = [], []

    def add(name: str, meta: dict, states: dict[str, list[EpisodeState]], expected: dict[str, int],
            facts: dict) -> None:
        cells = {s: summarize(states[s], strata[s], seed=plan["seed"], expected=expected[s])
                 | (refusals(states[s]) if meta["kind"] == "model" else {}) for s in STRATA}
        reasons = episode_problems([st for s in STRATA for st in states[s]], plan, meta["kind"] == "model")
        if (facts.get("peak_ram_bytes") or 0) > RAM_LIMIT:
            reasons.append(f"peak RAM {facts['peak_ram_bytes'] / 1e9:.2f} GB, limit {RAM_LIMIT / 1e9:.0f} GB")
        if name == "oracle" and any(c["episodes"] and c["S"]["estimate"] != 1.0 for c in cells.values()):
            reasons.append("the oracle fails STRICT on some task, so grading did not work as intended")
        for s, c in cells.items():
            if not c["complete"]:
                problems.append(f"{name} {s}: incomplete, {c['episodes']} of {c['expected_episodes']} episodes")
                cells[s] = {k: c[k] for k in ("episodes", "expected_episodes", "complete")}
        problems.extend(f"{name}: invalid, {r}" for r in reasons)
        rows.append({"name": name, **meta, "complete": all(c["complete"] for c in cells.values()),
                     "valid": not reasons, "invalid_reasons": reasons,
                     "timeout_episodes": sum(c.get("timeout_episodes", 0) for c in cells.values()), **facts,
                     "strata": cells})

    for r in plan["rows"]:
        facts = _process_facts(_sessions(root, r["name"]))
        states = {s: read_complete(stratum_file(root, r["name"], s), repair=False) for s in STRATA}
        if r["kind"] == "model":
            meta = {k: r[k] for k in ("kind", "model", "repo", "revision", "adapter_sha256")}
            add(r["name"], meta, states, {s: len(strata[s]) for s in STRATA}, facts)
            continue
        f = row_dir(root, SCRIPTED_ROW) / EXPECTED_FILE
        expected = json.loads(f.read_text()) if f.exists() else {}
        by_policy: dict[str, dict[str, list]] = defaultdict(lambda: {s: [] for s in STRATA})
        for s in STRATA:
            for st in states[s]:
                by_policy[st.run_id.split(":")[1]][s].append(st)
        scripted_job = facts
        for p in POLICIES:
            # one process plays every policy: its load record holds for all, its memory and time for none
            add(p, {"kind": "scripted"}, by_policy[p], expected.get(p, {s: len(strata[s]) for s in STRATA}),
                {"provisional": facts["provisional"]})
    settings = {k: plan[k] for k in ("taskset_version", "seed", "profile", "decoding", "shots", "agent")}
    return {"complete": all(r["complete"] for r in rows), "valid": all(r["valid"] for r in rows),
            "provisional": any(r["provisional"] for r in rows), "problems": problems, "load_limit": LOAD_LIMIT,
            "settings": {**settings, "tasks": {s: len(strata[s]) for s in STRATA}},
            "scripted_job": scripted_job, "rows": rows}
