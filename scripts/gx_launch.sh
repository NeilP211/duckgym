#!/usr/bin/env bash
# Gated: refuse unless the spend and the account were approved and GX_APPROVED=1 is set by hand.
if [ "${GX_APPROVED:-}" != "1" ]; then
  echo "gx_launch: refused: GX_APPROVED=1 is not set (the rented-GPU run needs an approved spend first)" >&2
  exit 3
fi

# Launch the rented-GPU run (GX) on a CUDA host with the duckgym repo checked out.
# Usage: GX_APPROVED=1 bash scripts/gx_launch.sh [configs/gx_qwen3_4b.toml] [GPU class, default H100]
# Stages, each stops the script on failure:
#   1. preflight: CUDA GPUs present, enough of them for the trainer option, uv installed
#   2. data and graders on this host: fetch, build, instances, tasks, grade-check, the verifiers adapter tests
#   3. prime-rl at the pinned commit, with duckgym installed into its environment
#   4. the check: one arm-B run (seed 97) must finish `gpu_cost.py --check-steps` steps within [check]
#      minutes, else real throughput is under the assumed range and the memo's costs are too low: stop
#   5. the runs: every arm x seed, one at a time
# Not verified against this environment: prime-rl loading the duckgym_verifiers taskset, the generated
# rl.toml keys beyond those of prime-rl's own reverse-text example, and the export of SFT demos for the
# warm start. Stage 4 exists to find out within the first paid minutes.
set -euo pipefail

CONFIG="${1:-configs/gx_qwen3_4b.toml}"
GPU_CLASS="${2:-H100}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${GX_WORK:-$HOME/gx}"
cd "$REPO"

value() {  # value <dotted.key> : one value of the GX config, read with Python's tomllib
  uv run python -c 'import sys, tomllib
d = tomllib.load(open(sys.argv[1], "rb"))
for k in sys.argv[2].split("."):
    d = d[int(k)] if isinstance(d, list) else d[k]
print(d)' "$CONFIG" "$1"
}

echo "== 1. preflight"
command -v nvidia-smi >/dev/null || { echo "no nvidia-smi: not a CUDA host" >&2; exit 1; }
command -v uv >/dev/null || { echo "uv is not installed" >&2; exit 1; }
test -f "$CONFIG" || { echo "no config $CONFIG" >&2; exit 1; }
NEED="$(value trainer.options.0.gpus_per_run)"
HAVE="$(nvidia-smi --list-gpus | wc -l | tr -d ' ')"
[ "$HAVE" -ge "$NEED" ] || { echo "prime-rl needs $NEED GPUs per run, this host has $HAVE" >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv

echo "== 2. data and graders"
uv sync --locked --extra verifiers
uv run duckgym fetch all
uv run duckgym build all
uv run duckgym instances --global
uv run duckgym gen-tasks --all
uv run duckgym grade-check --n 400 --seed 0
git diff --exit-code results/grader_validity.json  # the graders on this host agree with the committed run
uv run --extra verifiers pytest -q tests/test_verifiers_adapter.py

echo "== 3. prime-rl"
PRIME_COMMIT="$(value trainer.options.0.commit)"
mkdir -p "$WORK"
if [ ! -d "$WORK/prime-rl" ]; then
  git clone "$(value trainer.options.0.repo)" "$WORK/prime-rl"
fi
git -C "$WORK/prime-rl" fetch origin "$PRIME_COMMIT"
git -C "$WORK/prime-rl" checkout --detach "$PRIME_COMMIT"
(cd "$WORK/prime-rl" && git submodule update --init && uv sync --all-extras && uv pip install -e "$REPO[verifiers]")

write_rl_toml() {  # write_rl_toml <out> <run name> <reward> <seed> <steps>
  local per_step
  per_step=$(( $(value train.tasks_per_step) * $(value train.group_size) ))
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
env.grader = "$3"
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
if ! (cd "$WORK/prime-rl" && timeout "$(value check.minutes)m" uv run rl @ "$WORK/check.toml" --run.name gx-check); then
  echo "gx_launch: ABORT: the check did not finish $STEPS steps in $(value check.minutes) minutes" >&2
  exit 1
fi

echo "== 5. runs"
N_ARMS="$(uv run python -c 'import sys, tomllib; print(len(tomllib.load(open(sys.argv[1], "rb"))["experiment"]["arms"]))' "$CONFIG")"
for seed in $(uv run python -c 'import sys, tomllib; print(*tomllib.load(open(sys.argv[1], "rb"))["experiment"]["seeds"])' "$CONFIG"); do
  for i in $(seq 0 $((N_ARMS - 1))); do
    arm="$(value "experiment.arms.$i.name")"
    reward="$(value "experiment.arms.$i.reward")"
    run="$(value run.name)-$arm-s$seed"
    write_rl_toml "$WORK/$run.toml" "$run" "$reward" "$seed" "$(value train.steps)"
    (cd "$WORK/prime-rl" && uv run rl @ "$WORK/$run.toml" --run.name "$run")
  done
done
echo "gx_launch: all runs finished; outputs under $WORK/prime-rl/outputs"
