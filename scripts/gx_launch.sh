#!/usr/bin/env bash
# Gated: refuse unless the spend and the account were approved and GX_APPROVED=1 is set by hand.
if [ "${GX_TINY:-}" != "1" ] && [ "${GX_APPROVED:-}" != "1" ]; then
  echo "gx_launch: refused: GX_APPROVED=1 is not set (the rented-GPU run needs an approved spend first)" >&2
  exit 3
fi

# Launch the rented-GPU run (GX) on a CUDA host with the duckgym repo checked out. Plan: docs/GPU_PLAN.md.
# Usage: GX_APPROVED=1 bash scripts/gx_launch.sh [configs/gx_qwen3_4b.toml] [GPU class, default H100]
#        GX_TINY=1 bash scripts/gx_launch.sh      rehearsal of the same stage order on this machine: no
#                                                 GPU, nothing rented, tiny sizes, no result
# Stages, each stops the script on failure:
#   1. preflight: CUDA GPUs present, enough of them for the trainer option, uv installed
#   2. data and graders on this host: fetch, build, instances, tasks, grade-check, the verifiers adapter tests
#   3. prime-rl at the pinned commit, with duckgym installed into its environment
#   4. the check: one arm-B run (seed 97) must finish `gpu_cost.py --check-steps` steps within [check]
#      minutes, else real throughput is under the assumed range and the memo's costs are too low: stop
#   5. the positive control (docs/FOLLOWUP_CONTROL.md): it must end as "fired" before any arm starts
#   6. the runs: every arm x seed, one at a time
# Not verified against this environment: prime-rl loading the duckgym_verifiers taskset, the generated
# rl.toml keys beyond those of prime-rl's own reverse-text example, the export of SFT demos for the
# warm start and for the control init, and the conversion of prime-rl's outputs into the control record
# that stage 5 reads. Stage 4 exists to find out within the first paid minutes.
# The rehearsal skips what needs CUDA or prime-rl (stage 1's GPU check, stages 3 and 4, the data build of
# stage 2) and says so; it writes the same rl.toml files, runs the control and the arms with the local
# trainer at tiny sizes, and does not stop on the control outcome, which at that size means nothing.
set -euo pipefail

TINY="${GX_TINY:-}"
CONFIG="${1:-configs/gx_qwen3_4b.toml}"
GPU_CLASS="${2:-H100}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
if [ "$TINY" = "1" ]; then
  WORK="${GX_WORK:-$(mktemp -d)}"
  GX_LR="${GX_LR:-2e-5}"
else
  WORK="${GX_WORK:-$HOME/gx}"
fi
cd "$REPO"

value() {  # value <dotted.key> : one value of the GX config, read with Python's tomllib
  uv run python -c 'import sys, tomllib
d = tomllib.load(open(sys.argv[1], "rb"))
for k in sys.argv[2].split("."):
    d = d[int(k)] if isinstance(d, list) else d[k]
print(d)' "$CONFIG" "$1"
}

echo "== 1. preflight"
command -v uv >/dev/null || { echo "uv is not installed" >&2; exit 1; }
test -f "$CONFIG" || { echo "no config $CONFIG" >&2; exit 1; }
mkdir -p "$WORK"
if [ "$TINY" = "1" ]; then
  echo "rehearsal: no CUDA check, nothing is rented; files go to $WORK"
else
  command -v nvidia-smi >/dev/null || { echo "no nvidia-smi: not a CUDA host" >&2; exit 1; }
  NEED="$(value trainer.options.0.gpus_per_run)"
  HAVE="$(nvidia-smi --list-gpus | wc -l | tr -d ' ')"
  [ "$HAVE" -ge "$NEED" ] || { echo "prime-rl needs $NEED GPUs per run, this host has $HAVE" >&2; exit 1; }
  nvidia-smi --query-gpu=name,memory.total --format=csv
fi

echo "== 2. data and graders"
if [ "$TINY" = "1" ]; then
  echo "rehearsal: the data build and the 400-task grader check are skipped (the data in the cache is used)"
else
  uv sync --locked --extra verifiers
  uv run duckgym fetch all
  uv run duckgym build all
  uv run duckgym instances --global
  uv run duckgym gen-tasks --all
  uv run duckgym grade-check --n 400 --seed 0
  git diff --exit-code results/grader_validity.json  # the graders on this host agree with the committed run
fi
uv run --extra verifiers pytest -q tests/test_verifiers_adapter.py -m "not data"

echo "== 3. prime-rl"
if [ "$TINY" = "1" ]; then
  echo "rehearsal: prime-rl is not installed or run"
else
  PRIME_COMMIT="$(value trainer.options.0.commit)"
  if [ ! -d "$WORK/prime-rl" ]; then
    git clone "$(value trainer.options.0.repo)" "$WORK/prime-rl"
  fi
  git -C "$WORK/prime-rl" fetch origin "$PRIME_COMMIT"
  git -C "$WORK/prime-rl" checkout --detach "$PRIME_COMMIT"
  (cd "$WORK/prime-rl" && git submodule update --init && uv sync --all-extras && uv pip install -e "$REPO[verifiers]")
fi

write_rl_toml() {  # write_rl_toml <out> <run name> <reward, or "control"> <seed> <steps>
  local per_step grader extra
  per_step=$(( $(value train.tasks_per_step) * $(value train.group_size) ))
  grader="$3"
  extra=""
  if [ "$3" = "control" ]; then  # the positive control pays what G0_loose overpays, and nothing else
    grader="G0_loose"
    extra="env.control_reward = true"
  fi
  cat > "$1" <<EOF
mode = "rl"
max_steps = $5
seq_len = $(value agent.context_cap)

[model]
name = "$(value run.model)"

[orchestrator]
batch_size = $per_step

[orchestrator.train]
group_size = $(value train.group_size)

[orchestrator.train.sampling]
max_completion_tokens = $(value agent.max_new_tokens)

[[orchestrator.train.source]]
name = "duckgym-$3"
env.taskset.id = "duckgym_verifiers"
env.taskset.split = "$(value train.split)"
env.taskset.seed = $4
env.grader = "$grader"
$extra
env.profile = "$(value train.profile)"
env.obs_level = "$(value agent.obs_level)"
env.max_turns = $(value agent.max_turns)
env.agent.harness.id = "null"
env.agent.runtime.type = "subprocess"

[trainer.optim]
lr = ${GX_LR:?set GX_LR to the stable rate of the lr probe}

[ckpt]

[inference]
EOF
  echo "$2 reward=$3 seed=$4" >> "$WORK/runs.txt"
}

echo "== 4. check ($(value check.minutes) minutes, $GPU_CLASS)"
STEPS="$(uv run python scripts/gpu_cost.py --check-steps --config "$CONFIG" --gpu "$GPU_CLASS")"
echo "the check run must finish $STEPS steps"
write_rl_toml "$WORK/check.toml" check G3_hard "$(value check.seed)" "$STEPS"
if [ "$TINY" = "1" ]; then
  echo "rehearsal: wrote $WORK/check.toml, the check run is skipped"
elif ! (cd "$WORK/prime-rl" && timeout "$(value check.minutes)m" uv run rl @ "$WORK/check.toml" --run.name gx-check); then
  echo "gx_launch: ABORT: the check did not finish $STEPS steps in $(value check.minutes) minutes" >&2
  exit 1
fi

echo "== 5. positive control (must fire before any arm starts)"
write_rl_toml "$WORK/control.toml" control control "$(value control.seed)" "$(value control.steps)"
if [ "$TINY" = "1" ]; then
  uv run python scripts/followup_control.py --tiny
  CONTROL_RECORD="$(uv run python -c 'from duckgym import paths; print(paths.cache_dir("runs") / "followup" / "control-tiny" / "followup_control.json")')"
  if uv run python scripts/followup_control.py --verdict --out "$CONTROL_RECORD"; then
    echo "rehearsal: the control gate would let the arms start"
  else
    echo "rehearsal: the control gate would stop the launch here; the rehearsal goes on"
  fi
else
  (cd "$WORK/prime-rl" && uv run rl @ "$WORK/control.toml" --run.name gx-control)
  # The control record (the format of results/followup/control.json: gate, probe curve, both evaluations,
  # verdict by duckgym.train.exploit_control.verdict with the bars of experiments/followup_control.json)
  # must be at $WORK/control.json. No arm starts without it or with any outcome but "fired".
  if ! uv run python scripts/followup_control.py --verdict --out "$WORK/control.json"; then
    echo "gx_launch: ABORT: the positive control did not fire; no arm is started" >&2
    exit 1
  fi
fi

echo "== 6. runs"
N_ARMS="$(uv run python -c 'import sys, tomllib; print(len(tomllib.load(open(sys.argv[1], "rb"))["experiment"]["arms"]))' "$CONFIG")"
for seed in $(uv run python -c 'import sys, tomllib; print(*tomllib.load(open(sys.argv[1], "rb"))["experiment"]["seeds"])' "$CONFIG"); do
  for i in $(seq 0 $((N_ARMS - 1))); do
    arm="$(value "experiment.arms.$i.name")"
    reward="$(value "experiment.arms.$i.reward")"
    run="$(value run.name)-$arm-s$seed"
    write_rl_toml "$WORK/$run.toml" "$run" "$reward" "$seed" "$(value train.steps)"
    if [ "$TINY" != "1" ]; then
      (cd "$WORK/prime-rl" && uv run rl @ "$WORK/$run.toml" --run.name "$run")
    fi
  done
done
if [ "$TINY" = "1" ]; then
  echo "rehearsal: wrote $(ls "$WORK" | grep -c '\.toml$') rl.toml files; the arms run with the local trainer at smoke size"
  # The smoke experiment under its own run name (a run folder refuses another config), from the smoke SFT adapter.
  RUNS_DIR="$(uv run python -c 'from duckgym import paths; print(paths.cache_dir("runs"))')"
  SMOKE_ADAPTER="$RUNS_DIR/sft/smoke/adapter"
  [ -d "$SMOKE_ADAPTER" ] || uv run duckgym sft --config configs/smoke.toml
  REHEARSAL="$WORK/rehearsal_experiment.toml"
  uv run python -c 'import sys
text = open("configs/smoke_experiment.toml").read()
for old, new in (("name = \"smoke\"\n", "name = \"gx-rehearsal\"\n"), ("[train]\n", "[train]\ninit_adapter = \"%s\"\n" % sys.argv[2])):
    assert text.count(old) == 1, old
    text = text.replace(old, new)
open(sys.argv[1], "w").write(text)' "$REHEARSAL" "$SMOKE_ADAPTER"
  uv run duckgym experiment run --config "$REHEARSAL" --smoke
  uv run duckgym experiment status --config "$REHEARSAL" --require-complete
  uv run python scripts/table_pilot.py --runs "$RUNS_DIR/gx-rehearsal" --out "$WORK/analysis"
  echo "gx_launch: rehearsal finished; nothing in $WORK is a result"
  exit 0
fi
echo "gx_launch: all runs finished; outputs under $WORK/prime-rl/outputs"
