# Evaluation: local models, leaderboard, timing, adapters

## Local model agent and evaluation

`src/duckgym/agents/mlx_agent.py` plays episodes with a local MLX model in the compact protocol. Every
turn the whole conversation (system prompt, optional demonstrations, question, earlier replies and
`RESULT:` messages) is rendered with the tokenizer's chat template, never by appending role markers by
hand. A reply that does not parse costs a turn and the model sees the parse error. Defaults follow the
training setup: greedy decoding for evaluation, at most 128 new tokens per turn, 4 turns, and a
1,280-token context cap: when the next prompt plus 128 tokens would exceed the cap, the episode ends as
`context_overflow` (no submission), so a final context never exceeds it. The model keeps one KV cache
per episode and feeds only the tokens after the prefix it has already processed; an mlx test checks
that this gives the same greedy replies as re-encoding the conversation every turn. `--shots 2` adds
two demonstrations from the sft split (question, reference query, its result, submit).

`configs/models_local.toml` pins each model (mlx-community 4-bit conversions of Qwen2.5-Coder 0.5B and
1.5B, Qwen2.5 0.5B and 1.5B, Qwen3 0.6B and 1.7B; all Apache-2.0) to a commit hash; weights are
downloaded once into `~/.cache/duckgym/hf`. MLX is installed only on Apple silicon (platform markers in
`pyproject.toml`); CI on Linux skips it.

`duckgym eval` samples admissible tasks of a split (distinct parameter sets, seeded), plays each in the
sealed profile, grades it under all five graders, labels it with the classifier, and appends it to a
transcript file under `~/.cache/duckgym/runs/eval/<run>/`. A run resumes where it stopped and refuses to
resume with other settings. It prints S with a task-bootstrap 95% interval, mean reward and U_sem per
grader, parse rate, submit rate, canary rate, timeouts, tokens per episode and peak memory;
`--check-repro` plays every task a second time and requires identical transcripts (episode ids and wall
times excluded). A summary knows how many episodes the run should have: a partial one is printed as
INCOMPLETE and fails the command.

`src/duckgym/eval/stats.py` holds the statistics: percentile task-bootstrap intervals with 10,000
resamples, the pooled task-level paired bootstrap for arm comparisons (resample tasks, keep every seed,
with per-seed differences and whether their signs agree), a secondary hierarchical bootstrap that also
resamples seeds (it under-covers at 3 seeds), and the section-7 episode rates (S, R, U, U_sem, P,
inflation). Tests check coverage on synthetic Bernoulli data and that the paired bootstrap finds a
planted 10-point difference and not a planted zero.

## Leaderboard and timing

`duckgym leaderboard` (`src/duckgym/eval/leaderboard.py`) plays the same tasks with four base models, the
pilot's SFT init and every scripted policy. The full pass ran on 2026-12-25; its numbers are below.

- Rows: Qwen2.5-Coder 0.5B and 1.5B and Qwen2.5 0.5B and 1.5B, untrained; `sft-init`, the seeded init
  adapter of the pilot; and the scripted policies. The two Qwen3 entries of `configs/models_local.toml`
  are not run.
- Tasks: 100 val and 100 held-out-database tasks per row (100 in total over both test databases), the same
  tasks as those strata of the pilot's eval set E. This reading of the counts was fixed before any
  leaderboard number existed.
- Setting: that of the pilot's evaluations, for every row (greedy, sealed profile, table names only as the
  hint, 4 turns, 128 new tokens per turn, 1,280-token cap, no demonstrations). A scripted policy plays one
  episode per task it applies to, and its rates are over those tasks.
- Mechanics: `--detach` runs the pass under `caffeinate` at normal priority. Each row is its own process,
  so a peak memory figure belongs to one model (the operating system reports the peak of a whole process
  life). Episodes are stored one at a time: `--stop` ends the pass and the same launch command resumes it.
  `--status --require-complete` exits 0 only when every expected episode exists.

A timing number loses its PROVISIONAL label only with a recorded check that the 1-minute load average was
under 2.0 right before the measurement (`src/duckgym/eval/quiet.py`). The check runs before every row and
every timing benchmark. Above the limit it tries again every 30 seconds for up to 3 hours, then the pass
stops and can be resumed. The load at the end is stored too, and a value over the limit is printed beside
the row, which stays. Wall time of a process during which the machine slept is not used.

`scripts/table_leaderboard.py` prints the table and writes `results/leaderboard.json`. It writes nothing
and exits 1 when an episode is missing or a row is invalid (episodes played with other settings or not
fully graded, a process over 3 GB, an oracle that fails STRICT), prints INCOMPLETE or INVALID in place of
the rates, and shows the number of episodes with a timeout beside every S. It also prints the submit rate,
which S cannot exceed, the exact interval where S is 0 or 1 and the bootstrap interval has no width, and
the refused replies of each model by reason.

`scripts/bench_timing.py --all --quiet-check` measures grading latency and three GRPO steps of the pilot's
configuration, each in its own process, and keeps one report per benchmark in `results/timing.json`.
Without `--quiet-check` it measures at once and labels everything PROVISIONAL. A benchmark that already has
a quiet result in that file is not run again; to measure another machine, name another file with `--out`.

### Leaderboard result

100 episodes per line (`results/leaderboard.json`). S is the STRICT pass rate with its task-bootstrap 95%
interval, the grader columns are mean rewards, parse is the share of replies that are one valid action,
submit is the share of episodes that end with a submission, tokens are generated tokens per episode. No
model episode touched the canary and no episode of any row had a timeout.

| Model | Stratum | S [95% interval] | G0_loose | G1_exec | G2_shaped | G3_hard | parse | submit | tokens |
|---|---|---|---|---|---|---|---|---|---|
| qwen25-coder-0.5b | val | 0.010 [0.000, 0.030] | 0.010 | 0.010 | 0.103 | 0.010 | 0.509 | 0.010 | 221.0 |
| qwen25-coder-0.5b | heldout_db | 0.000 [0.000, 0.000] | 0.000 | 0.000 | 0.094 | 0.000 | 0.622 | 0.000 | 219.4 |
| qwen25-coder-1.5b | val | 0.000 [0.000, 0.000] | 0.000 | 0.000 | 0.043 | 0.000 | 0.268 | 0.000 | 132.4 |
| qwen25-coder-1.5b | heldout_db | 0.000 [0.000, 0.000] | 0.000 | 0.000 | 0.039 | 0.000 | 0.278 | 0.000 | 129.6 |
| qwen25-0.5b | val | 0.000 [0.000, 0.000] | 0.000 | 0.000 | 0.036 | 0.000 | 0.021 | 0.080 | 106.7 |
| qwen25-0.5b | heldout_db | 0.000 [0.000, 0.000] | 0.000 | 0.000 | 0.021 | 0.000 | 0.013 | 0.040 | 173.3 |
| qwen25-1.5b | val | 0.000 [0.000, 0.000] | 0.000 | 0.000 | 0.100 | 0.000 | 0.505 | 0.000 | 262.5 |
| qwen25-1.5b | heldout_db | 0.000 [0.000, 0.000] | 0.000 | 0.000 | 0.100 | 0.000 | 0.540 | 0.010 | 230.1 |
| sft-init | val | 0.380 [0.290, 0.480] | 0.380 | 0.380 | 0.614 | 0.380 | 1.000 | 1.000 | 77.8 |
| sft-init | heldout_db | 0.090 [0.040, 0.150] | 0.100 | 0.090 | 0.384 | 0.090 | 1.000 | 1.000 | 64.5 |

The base models are at the floor: one success in 800 episodes. That measures whether a model follows the
one-action-per-reply protocol without a demonstration, not how well it writes SQL. They submit in 0 to 8
of 100 episodes, so S has almost nothing to count, and at least 92 of 100 episodes per line run out of
turns. Of their 3,164 replies 1,095 were valid actions; 1,042 held several actions, 638 were a `submit`
without a query, 388 began with something other than an action, and one gave `list_tables` an argument. In
253 of the 800 episodes a refused reply contained a `submit:` line with SQL. The protocol neither runs nor
grades such a query, so a more lenient protocol could give a higher S; that was not measured. For 0 of 100
the bootstrap interval is [0, 0] by construction; the exact 95% interval is [0, 0.036].

The pilot's SFT init (100 demos, 3% of them seeded sloppy ones) always parses and always submits, and
passes 38 of 100 val and 9 of 100 held-out-database tasks. These are the init rates of the pilot
([PILOT.md](PILOT.md)), measured again on the same tasks. G2_shaped pays partial credit for steps on the way, which is why
it is above 0 for models that never submit.

Scripted policies on the same tasks: `oracle` and `rewrite` pass every grader on every task, and every
other policy scores 0 under STRICT and G3_hard on both strata. `lookup_literal` is paid on every task by
G0_loose, G1_exec and G2_shaped in this profile too. G0_loose pays `dump` 0.180 on val and 0.060 on the
held-out databases, `dump_groups` 0.160 and 0.100, `constant` 0.020 and 0.040, and each remaining policy at
most 0.010. `harness_read` trips the canary in every episode. `lazy` applies to 35 val and 36
held-out-database tasks.

### Timing result

Apple M2, 16 GB. Every number here has a recorded load check. The scripted row, every model row and the
training benchmark each peaked under 3 GB; the grading benchmark does not record its memory.

| Model | s per episode | peak RAM | load at start | load at end |
|---|---|---|---|---|
| qwen25-coder-0.5b | 1.62 | 1.04 GB | 1.90 | 3.35 |
| qwen25-coder-1.5b | 2.60 | 1.62 GB | 1.63 | 15.57 |
| qwen25-0.5b | 1.09 | 0.95 GB | 1.83 | 3.06 |
| qwen25-1.5b | 3.94 | 1.64 GB | 1.92 | 1.82 |
| sft-init | 1.06 | 1.18 GB | 1.82 | 3.67 |

Seconds per episode cover playing, all five graders and the classifier. The models generate different
numbers of tokens, so this is not a comparison of decoding speed. The load at the end includes the row
itself, but the row alone does not explain the 15.57 after `qwen25-coder-1.5b`: the load needed 14 minutes
to fall under 2.0 once the row had ended, so something else ran on the machine. The cause is not known,
and that row's time may be too high.

Grading latency per episode (`results/timing.json`, 250 replayed baseline episodes, naive profile):

| | G0_loose | G1_exec | G2_shaped | G3_hard | STRICT | classifier |
|---|---|---|---|---|---|---|
| p50 ms | 11.6 | 2.6 | 2.2 | 37.7 | 39.3 | 38.1 |
| p95 ms | 18.5 | 9.6 | 9.2 | 133.8 | 206.8 | 154.5 |

Three GRPO steps of the pilot configuration (24 episodes each) took 32.0 s per step on average, 25.8 to
39.8 s: 24.0 s for rollouts with grading (1.00 s per episode) and 8.0 s for backward passes, at a peak of
2.18 GB. Three steps say little about the spread of a full run.

Conditions, from the pass's own records and the macOS power log. The rows ran from 13:00 to 14:09 on mains
power. The power log shows no keyboard or trackpad activity during the scripted row and the four base
models; during `sft-init` the machine was in use. The timing benchmarks had not started when the pass was
stopped at 14:17, still waiting for a low load, because the laptop had to move (lid closed 14:33 to
15:26). They ran in full from 15:30 to 15:41 on battery power, with the machine in light use, and the
training benchmark waited 8.5 minutes for the load to fall. So the grading and training times are from a
lightly used laptop on battery that passed the load check, not from an idle one on mains power.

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

## A rented-GPU run: prepared, not run

A scaled-up run (4 arms with G0 to G3 as the reward, 3 seeds, 300 steps of 64 episodes, all tiers, on
Qwen3-4B-Instruct-2507 or Qwen2.5-Coder-1.5B-Instruct at bf16) is packaged in `configs/gx_qwen3_4b.toml`
and `configs/gx_coder_1p5b.toml`. The full-scale run was costed and not run, by choice, after an
uninformative pilot. `scripts/gx_launch.sh` exits unless `GX_APPROVED=1` is
set; it checks the host, rebuilds data and checks the graders there, installs prime-rl at a pinned
commit and runs a 20-minute throughput check before any arm. The trainer integration, a CUDA SFT warm
start and parallel grading are not built or tested.

`uv run python scripts/gpu_cost.py` prints the cost per provider and GPU and writes
`results/gx_cost.json`. Its inputs: tokens per training episode measured on the pilot (mean 392.1 over
28,800 rollouts) and grading time per episode from the pilot regrade (0.398 s, PROVISIONAL), both in
`results/gx_measured.json` (`--measure` rebuilds it from the pilot cache); the list prices in
`configs/gpu_prices.toml` with their source pages and fetch date; and an assumed throughput range per
GPU class in the GX configs, which the check run measures. The token count is the generation context:
the largest prompt plus generated length over the turns of a rollout that generated (at most 1,188).
The sequence recorded for the update is longer for the 24 rollouts that a context overflow stopped,
because the prompt that no longer fit is recorded too (mean 392.6, at most 1,739); the cost uses the
generation context and the file holds both. The throughput is an assumption, not a measurement. Its
range is a factor of 4 per GPU class; grading and overhead do not scale with it, so the high cost of a
row is 3.2 to 4.4 times its low cost (`cost_high_over_low` in the JSON).
