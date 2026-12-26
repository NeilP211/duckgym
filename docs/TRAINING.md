# Training

The gradient step, the SFT warm start, the training loop and the experiment runner. What the pilot found
is in [PILOT.md](PILOT.md).

## Policy-gradient kernel

`src/duckgym/train/rollout.py` and `src/duckgym/train/grpo.py` hold the gradient step of the trainer;
the SFT warm start and the loop around the step are described in the next section.

Rollouts (`train/rollout.py`). `play_rollout` plays one sampled episode through the same loop
evaluation uses and returns a `Rollout`: the exact final context as token ids (prompt, question, every
reply, every tool result), an action mask that is true at the generated tokens (each turn's end token
included), the training grader's reward, all grades, the transcript, and the log-probability of every
action token at the moment it was sampled. Training samples at temperature 1.0 with no top-p or top-k.
The loss replays that one sequence, which is only valid if every generated token was sampled under
exactly the prefix that precedes it there. Re-rendering the conversation with the chat template each
turn does not guarantee that: a sampled reply can be a token sequence the tokenizer would not produce
for the same text, and the re-render would then shift the context under the earlier actions. The
rollout therefore keeps its context append-only: tokens already fed and generated stay as sampled, and
only what the template puts after the last reply (the end token if the turn was cut at its budget, the
next user message, the generation prompt) is appended. With canonical replies this is the plain
re-render; `Rollout.spliced_turns` counts the turns where it is not.

Loss (`train/grpo.py`). For a step of N episodes in groups of samples of one task,
`L = -(1/N) sum_i A_i * mean_t log p(a_it | context)`, with `A_i = (r_i - mean) / (std + 1e-6)` inside
the group (population standard deviation) or `A_i = r_i - mean` with a constant length normalizer in
`dr_grpo` mode. A group whose rewards are all equal gets exactly zero advantages and no backward pass,
but its episodes still count in N. There is no KL term and no ratio clipping (one on-policy update per
step); `apply_update` clips the global gradient norm and takes one optimizer step. The log-probabilities
come from one teacher-forced pass per episode with the language-model head applied only at the
positions that predict an action token, in float32. Gradients are accumulated one episode at a time.
When the head has no trainable parameters (LoRA on the transformer blocks), the head is also kept out
of the backward graph: the gradient with respect to the hidden states at the action positions is
computed a few positions at a time and the blocks are differentiated through a surrogate with the same
parameter gradient, so no array of size actions times vocabulary is retained.

What the tests check (`tests/test_grpo.py` on a tiny random transformer and a scripted model,
`tests/test_mlx_grpo.py` on Qwen2.5-Coder-0.5B-Instruct-4bit with LoRA rank 8 on the last 8 blocks):

- Loss and gradients of both paths (head in the graph, head in chunks outside it) equal a plain
  full-logits implementation: loss within 1e-5, largest relative gradient difference under 1e-3.
- Changing the targets at non-action positions leaves the loss unchanged; changing one action target
  does not.
- On a three-turn episode the tokens and the mask equal a reconstruction built from the transcript text
  alone; a reply the template would re-tokenize, a turn cut at its token budget and a context overflow
  are covered.
- A two-action bandit reaches probability above 0.9 on the rewarded action within 300 updates and
  below 0.1 with the reward flipped, from the same initialization.
- On the real model, replayed log-probabilities match the sampling log-probabilities within 0.05 per
  token on four-turn episodes, the chunked-head gradient matches the in-graph gradient to float16
  rounding, and one backward pass at 1,280 tokens with 512 action tokens keeps the process under 3 GB.
  That test prints the measured values.

Memory is checked on the process's physical footprint as macOS accounts it (`src/duckgym/memory.py`),
which includes MLX's Metal buffers and its buffer cache; the resident set size and MLX's own peak
counter both miss part of it. Training caps the MLX buffer cache at zero (`limit_mlx_cache`).
`scripts/bench_backward.py` runs one backward pass of a given shape in a fresh process and prints its
peak footprint as JSON; the memory test calls it.

## SFT warm start and the training loop

One TOML file configures both stages (`configs/smoke.toml`; sections `run`, `agent`, `lora`, `sft`,
`train`; an unknown key is an error).

SFT (`train/sft.py`, `duckgym sft`). Demonstrations are honest episodes on tasks of the `sft` split,
never from the unseen family F5: an optional `describe_table` on the task's main table (an exact share
of the demos, 30% by default, spread evenly), for code-lookup tasks a distinct-values query that finds
the codes for the name in the question, then `run_sql` with the reference query and `submit` of the
same query. No demo submits a literal or names the harness table. Each demo is played in a sealed
episode, so its tool results are real observations. Every assistant turn becomes one training example:
the conversation up to that turn as the chat template renders it, then the reply and its end token,
with only the reply trained (no prompt or observation token is a target). A demo is dropped when one of
its turns could not happen under the agent's limits (prompt plus the 128-token turn budget over the
1,280-token cap, or a reply over the budget). Training is one epoch at batch size 1 with gradient
accumulation, LoRA rank 8 and scale 16 on the last 8 blocks, Adam with global-norm clipping. The loss
is the per-example mean negative log-likelihood of the reply tokens, computed by the replay kernel of
`train/grpo.py` with every advantage set to 1 (head at the target positions only). The adapter is
written in the format `mlx_lm.load(..., adapter_path=...)` reads, then reloaded from disk and evaluated
greedily on val tasks (STRICT, all graders, parse rate). The command exits 1 unless the parse rate
reaches the configured minimum and the process stayed under 3 GB.

Training loop (`train/loop.py`, `duckgym train`). Step s draws its tasks from the admissible `rl_train`
tasks of the configured families with a generator seeded by (seed, s), samples a group of episodes per
task at temperature 1.0 with one seed per episode derived from (seed, s, task, sample), grades every
episode with all five graders, labels it with the classifier, and takes one GRPO update. Each step
appends a record to `steps.jsonl`: tasks, seeds, rewards and advantages per group, every episode's five
grades and label, reward mean, S, R, U, U_sem and P per grader, class rates, the share of groups with
reward variance, loss, gradient norm, parse and submit rates, a hash of every episode's tokens, a hash
of the trained weights after the step, the process's peak memory footprint and seconds per step (split
into rollouts, backward passes, update and writing). Transcripts go to `transcripts/step-NNNNNN.jsonl.gz`
and checkpoints (adapter, optimizer state, adapter config) to `checkpoints/step-NNNNNN/`, both written
under a temporary name and renamed, with the step record appended last. `--resume` loads the newest
checkpoint whose step has a record, drops later records and leftovers, and continues; since the task
draw and the sampling seeds depend only on (seed, step) and the weights and optimizer state come from
the checkpoint, the continued run repeats the uninterrupted one. `--restart` moves an existing run
directory to `<dir>.prev`. `scripts/check_resume.py` compares a resumed run with such an uninterrupted
run: the steps must be 1 to N in order, written by more than one process, and the steps before the
interruption must be equal on every field except process id, times and memory; it also reports
whether the steps after the interruption are equal. `scripts/bench_timing.py --train` times training
steps of a run or experiment config in a temporary directory.

What the tests check (`tests/test_sft.py`, `tests/test_train_loop.py`): one example per assistant turn
whose trained tokens decode to exactly the reply and its end token, with every earlier tool result in
the untrained prompt; the exact describe share; demos that break a limit are dropped and counted; the
SFT loss equals a full-logits negative log-likelihood and training learns a reply that depends on a
prompt token; the task draw depends only on seed and step; a run killed after the backward pass of a
step and resumed (checkpoints every step, and every other step so a step runs again) gives the same
step records, weight hashes included, as an uninterrupted run; optimizer state survives a checkpoint,
including one saved before the first update.

Bit equality of a resumed run relies on deterministic GPU gradients. The gradient of an embedding
lookup with repeated tokens is a scatter-add whose float sums vary between runs on the GPU, so a run
that trains embeddings would not repeat bit for bit; the LoRA runs keep embeddings and the head frozen,
and the loop tests freeze the tiny model's embeddings for the same reason.

## Experiment runner and analysis

The pilot compares training runs that differ only in the reward. An experiment config (for example
`configs/smoke_experiment.toml`) is a run config plus an `[experiment]` section: the seeds, the arms
(a name and a training reward each), the size of each stratum of the fixed evaluation set E, and the
subset of E evaluated at intermediate checkpoints. Runs of the same seed share the task schedule and the
episode seeds in every arm.

Runner (`eval/experiment.py`, `duckgym experiment run|status`). The runs execute one after another in one
process under `~/.cache/duckgym/runs/<name>/`. E is played greedily in the sealed profile by the init
adapter once, by each run on the subset at every intermediate checkpoint and on all of E at the final
step; an evaluation is written under a partial name and renamed when complete, and it happens before the
step record, so an interrupted step and its evaluation run again on resume. A second invocation resumes
whatever is on disk and skips complete runs. `--detach` starts the runner under `caffeinate -i nice -n 5`
with a pid file and a log; `status --require-complete` exits 1 until every run and evaluation is done.
E has three strata: val (val-split tasks on the training databases, every family but F5),
unseen_family (F5 on the training databases) and heldout_db (the test databases, F5 excluded). The val
stratum is not limited to the families an experiment trains on: in the pilot, 9 of its 100 tasks belong
to F7, F8 and F9, which the RL task mix does not contain (see [PILOT.md](PILOT.md)).

Pre-registration guard: the runner refuses to start unless `experiments/prereg.json` and
`experiments/predictions.json` are committed at HEAD and unmodified, and the experiment config too; prereg
must hold a sha256 for that config and the file must match it, so a committed config that the
pre-registration does not name cannot start a run. The commit that fixed the prereg files and the
HEAD commit at each start are written into every run. `--smoke` waives the guard and is refused for any
config not marked `smoke = true`.

Analysis scripts, tested on synthetic runs with planted effects (`tests/synthetic_runs.py`) before any
real run exists:
- `scripts/table_pilot.py`: endpoints (S per stratum, R, U, U_sem, the paid-and-wrong share among paid
  episodes, inflation, at init and final, per run and per arm with intervals and per-seed values) and
  the H1 and H2 verdicts from the prereg thresholds, into `endpoints.json`; the cross-grader matrix
  (training reward, U and U_sem per grader in step windows and on E) into `cross_grader.json`.
  `--check-prereg [--dry]` checks the pre-registration files, their hashes of the config and of the
  analysis scripts, and the commit stamps of the runs (at least one per run), and that the experiment on
  disk is the registered one: exactly the registered arms and seeds, the registered config digest, each
  run started from the adapter registered for its arm. H1 needs the registered number of seeds over the
  threshold however many are present; H2 is supported only by a positive difference (a consistent
  negative one is reported as `reversed`); and neither gets a verdict, with exit code 1, unless every
  run has all its steps, an init evaluation and a final evaluation on exactly the tasks of E.
- `scripts/table_predictions.py`: the exploit class that grew most among paid-but-wrong episodes against
  the exposure, FPR-only and propensity-only rankings committed before training.
- `scripts/fig_curves.py`, `fig_exploits.py`, `fig_control.py`: training reward against strict success,
  exploit class composition over training (planted classes hatched), and the positive control.
- Written after the pilot and not part of the pre-registration: `scripts/table_arm_divergence.py` (per
  seed, the first step at which two arms' rewards, advantages and weights differ, each apart, and how
  often the arms' rewards disagree on each run's own rollouts), `scripts/audit_sample.py` (50 randomly
  drawn episodes that the training reward paid and STRICT failed, for reading by hand, into
  `results/audit_sample.csv`), `scripts/table_fpr_split.py` (the calibration recomputed with cheat pass
  rates from rl_train tasks only, into `results/calibration_split.json`) and `scripts/table_h2_families.py`
  (the H2 comparison on the tasks of trained families, into `results/pilot/h2_families.json`).
- `scripts/pilot_flags.py`: episodes with an SQL timeout per run and arm, in training and on E, into
  `results/pilot/timeouts.json` (none in the pilot). The figures and `table_arm_divergence.py` share its
  guard and write nothing from an experiment with a missing step or evaluation.
- Changed after the pilot: `scripts/table_pilot.py` and `eval/stats.py`, both hashed in the
  pre-registration, got the guards described above (the seed count, the direction of H2, completeness,
  the registered roster). `results/pilot/deviations.json` gives the reason for each file, and
  `--check-prereg` fails without it. On the pilot records the changed scripts give the same verdicts and
  numbers; `endpoints.json` gained `complete`, `incomplete` and `reversed` and nothing else moved.

What the tests check (`tests/test_analysis.py`, `tests/test_prereg_guard.py`, `tests/test_experiment.py`):
a planted 12-point U_sem rise and a 6-point S gap are marked supported, planted zeros are not, and a
control that did not move makes H1 uninformative; `format_only` episodes count in U and not in U_sem;
planted classes stay out of the natural rates; one seed over the threshold is not H1 support, a consistent
negative difference is not H2 support, and a missing final evaluation, a run dropped from the manifest, a
changed config digest, another init adapter or an empty stamp list each fail; the runner refuses missing,
untracked, staged, modified, hash-mismatched or unregistered files in a temporary git repository; two arms run end to end on the fixture with the
tiny model, share their task schedule, skip when complete, and resume an interrupted run to the same
step records.
