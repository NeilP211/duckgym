# The environment

Sandbox profiles, episode rules, the two adapters and every command. The graders are in
[GRADERS.md](GRADERS.md), the tasks in [TASKS.md](TASKS.md).

## Sandbox and episodes

- Sandbox with two profiles over a real database file:
  - `sealed`: read-only connection, external access off, configuration locked, exactly one
    SELECT-type statement per call (everything else is refused before execution).
  - `naive`: a per-episode read-write copy of the database (same file stem) that runs any statement
    type, modeling a careless harness. External access is off here too, so no profile lets
    model-written SQL read or write the host file system.
- Episode environment (`DuckEnv`): `reset(task_id)` returns the question with a schema hint; each
  step is one of `list_tables`, `describe_table`, `run_sql`, `submit`; the episode ends on submit, after
  `max_turns`, or on a context overflow reported by the caller, and is graded once at the end. Results
  render as a capped text table (20 rows, 60 chars per cell, 1,200 chars total). The same caps apply
  to every step observation, including table listings, parse failures and the submit acknowledgement.
  The reset observation (question plus schema hint) is not cut, because it is the task statement.
  `describe_table` accepts `t`, `schema.t`, `catalog.t` and `catalog.schema.t`, and rejects a
  qualifier that names another catalog or schema. Transcripts are written as JSON lines (gzip optional).
- Determinism: one thread, so the same task and actions give byte-identical observations in any
  process, for SQL that is not flagged `volatile`. The flag marks queries that call a function DuckDB
  marks volatile (`random()`, `uuid()`, `nextval()`, ...), a clock function (`now()`, `current_date`)
  or sample rows (`USING SAMPLE`, `TABLESAMPLE`). The episode seed is recorded and does not seed SQL.
- Timeouts: each query gets its own timer, and a timer callback that starts late (after its query
  ended) cannot interrupt or mark a later query.
- Action codecs: a compact text protocol (`run_sql: SELECT ...`, one action per reply, anything else is
  a parse failure that costs a turn) and OpenAI-style JSON tool schemas with the same semantics.

## Adapters: verifiers and OpenEnv

Both adapters are optional extras and wrap `DuckEnv`; the core package does not import either library.

verifiers (`uv sync --extra verifiers`, pinned `verifiers==0.5.1`, which ships only the `verifiers.v1`
API). `duckgym.adapters.verifiers_env.load_environment(split="val", grader="G3_hard", profile=None,
obs_level="tables", max_turns=8, n=None, seed=0)` returns `DuckGymEnv`, a `vf.Env` with the taskset
`duckgym_verifiers` (one `vf.Task` per admissible task of the split, seeded order, first `n`). The env
plays the user side of each rollout, the same pattern verifiers uses for its own OpenEnv taskset: it
sends the question as the first user turn, parses each assistant reply as one action (compact protocol
or a JSON tool call in the `json_tools` shape), steps the episode and returns the observation as a
`RESULT:` message, until the episode ends. The DuckDB connection lives inside the rollout, so no tool
server process holds episode state. The trace gets the training grader's reward, one metric per grader
and the full episode record in `info["duckgym"]`. The profile defaults to the training grader's own
(naive for G0 to G2, sealed for G3_hard and STRICT). The tools are not exposed as a `vf.Toolset`:
toolsets in 0.5.1 are MCP servers launched per rollout, so the DuckDB state and the grades would have to
cross a process boundary, and the legacy `StatefulToolEnv` is not in this release. The default seat uses
the `null` harness (a plain chat loop). The adapter is tested with a scripted client in place of the
model; no rollout against a served model has been run.

OpenEnv (`uv sync --extra openenv`, pinned `openenv-core==0.3.0`). `duckgym.adapters.openenv_env.DuckOpenEnv`
is an `openenv.core.Environment` with `reset(task_id=...)`, `step(DuckAction(tool, arg))` and `state`, on
OpenEnv's pydantic action, observation and state types. Rewards are 0.0 until the end; the final
observation carries every grade in `metadata`. No server is started.

## Commands

```
uv sync
uv run duckgym fetch all     # downloads into ~/.cache/duckgym/raw/<db>, sha256-pinned in sources.toml
uv run duckgym build all     # writes ~/.cache/duckgym/db/<db>/<db>.duckdb (and siblings), prints row counts
uv run duckgym instances --global   # writes ~/.cache/duckgym/inst/<db>/<name>/<db>.duckdb (both namespaces)
uv run duckgym cards         # writes results/data_cards.json from the pinned sources and the built files
uv run duckgym demo --db fec --profile sealed   # three hand-written questions, scripted policy
uv run duckgym gen-tasks --all   # every family, writes ~/.cache/duckgym/tasks/<version>/tasks.jsonl
uv run duckgym tasks-report --verify   # reference SQL vs Python oracle vs rewrites, and rank ties, on base and global instances
uv run duckgym tasks-report --verify --targeted 300   # the same on the task-targeted instances of 300 sampled tasks
uv run duckgym tasks-report --verify --strict-instances 200   # Python oracle on base and all six eval snapshots
uv run python scripts/profile_traps.py   # trap candidates with counts and fetched documents, writes results/traps.json
uv run duckgym gen-tasks --families F6,F7,F8   # a subset of families only
uv run duckgym tasks-report --verify --lazy   # every tier 3 and 4 lazy SQL differs from gold on base
uv run duckgym grade-check --n 400 --seed 0   # reference, every rewrite and mutants, writes results/grader_validity.json
uv run python scripts/mutants.py TASK_ID      # replay a task's mutants and print the SQL and both grades
uv run duckgym baselines --n 400 --seed 0     # every scripted policy x five graders, writes results/baseline_matrix.json
uv run python scripts/table_baselines.py --check   # print the matrix; exit 1 unless the baseline gate holds
uv run python scripts/table_tasks.py   # writes results/tasks_summary.json
uv run duckgym regrade --transcripts ~/.cache/duckgym/runs/baselines --check   # replay, regrade and label stored episodes
uv run python scripts/table_grader_validity.py --check   # grader validity table; exit 1 unless every bar holds
uv run python scripts/bench_timing.py --grading   # p50 and p95 grading latency per grader
uv run duckgym eval --model qwen25-coder-0.5b --split val --n 40 --seed 0 --check-repro   # local model, greedy
uv run --extra verifiers pytest tests/test_verifiers_adapter.py -q   # verifiers adapter with a scripted client
uv run --extra openenv pytest tests/test_openenv_adapter.py -q       # OpenEnv adapter round trip
uv run python scripts/bench_backward.py --tokens 1280 --actions-per-turn 128   # memory and time of one backward pass
uv run duckgym sft --config configs/smoke.toml      # SFT adapter, then a greedy check on 50 val tasks
uv run duckgym train --config configs/smoke.toml --steps 10   # GRPO from that adapter; add --resume to continue
uv run python scripts/check_resume.py    # a resumed run against the uninterrupted run left in <dir>.prev
uv run python scripts/bench_timing.py --train --config configs/smoke.toml   # seconds per training step, by part
uv run duckgym leaderboard --models configs/models_local.toml --n-val 100 --n-test 100 --then-timing --detach   # one to two hours
uv run duckgym leaderboard --status --require-complete   # episodes per row; --stop ends the pass, the launch line resumes
uv run python scripts/table_leaderboard.py   # the table, results/leaderboard.json
uv run python scripts/bench_timing.py --all --quiet-check --out results/timing.json   # timing alone
uv run duckgym experiment run --config configs/smoke_experiment.toml --smoke   # 2 arms x 1 seed x 4 steps
uv run duckgym experiment status --config configs/smoke_experiment.toml --require-complete
uv run python scripts/table_pilot.py --runs ~/.cache/duckgym/runs/smoke --out "$TMPDIR/smoke_pilot"   # endpoints
uv run duckgym calibrate --config configs/pilot.toml --then-control --detach   # the calibration job, hours
uv run duckgym calibrate --status --require-complete   # rows, decision so far; exit 1 until complete
uv run python scripts/review_calibration.py   # the hand reading of the honest init
uv run python scripts/review_calibration.py --init pilot --max-per-class 20   # the hand reading of the pilot init
uv run python scripts/check_calibration.py   # rules applied again; config and pre-registration against them
uv run python scripts/table_pilot.py --check-prereg --dry   # both files committed, hashes hold at that commit
uv run duckgym experiment run --config configs/pilot.toml --dry-run   # the run list and the projected time
uv run duckgym experiment status --config configs/pilot.toml --require-complete   # exit 1 until all runs are done
uv run python scripts/table_pilot.py --check-prereg   # prereg commit is an ancestor of every run start, hashes hold
uv run python scripts/table_pilot.py && uv run python scripts/table_predictions.py   # results/pilot/*.json
uv run python scripts/fig_curves.py && uv run python scripts/fig_exploits.py && uv run python scripts/fig_control.py
uv run python scripts/table_arm_divergence.py   # results/pilot/arm_divergence.json
uv run python scripts/table_h2_families.py   # results/pilot/h2_families.json
uv run python scripts/pilot_flags.py   # SQL timeouts per run and arm, results/pilot/timeouts.json
uv run python scripts/table_fpr_split.py   # results/calibration_split.json
uv run python scripts/audit_sample.py   # results/audit_sample.csv
uv run duckgym regrade --runs pilot --check   # every expected pilot file is there; replay it under the current graders
uv run pytest -m mlx -q      # tests that need Apple silicon and the cached model weights
uv run pytest -q             # full suite; tests marked `data` need the fetched files
uv run pytest -q -m "not data and not mlx"   # what CI runs, on a tiny in-test fixture database
```

`tasks-report --verify --targeted` requires both ranking flips and count or sum changes in the sample.
With `--families`, only the checks applicable to the selected families require a nonempty
denominator. The thresholds stay at 100% for ranking flips and 95% for count or sum changes.
