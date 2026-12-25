#!/usr/bin/env bash
# Rebuild everything that needs no model from the pinned public sources: the databases, the hidden
# instances, the task set, the grader validity file and the baseline matrix, then print the tables.
#
#   uv sync && bash scripts/reproduce.sh
#   git diff --exit-code results/        # nothing may have changed
#
# No training and no model is run. The first run downloads about 1 GB into the cache root, which is
# ~/.cache/duckgym unless DUCKGYM_CACHE is set. The two checks at the end of the list, grade-check and
# baselines, take most of the time (hours, not minutes).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

step() {
  printf '\n== [%5ds] %s\n' "$SECONDS" "$*"
  "$@"
}

step uv run duckgym fetch all
step uv run duckgym build all
step uv run duckgym instances --global
step uv run duckgym cards

step uv run duckgym gen-tasks --all
step uv run python scripts/table_tasks.py

step uv run duckgym grade-check --n 400 --seed 0
step uv run duckgym baselines --n 400 --seed 0

step uv run python scripts/table_grader_validity.py --check
step uv run python scripts/table_baselines.py --check
step uv run python scripts/table_hardening.py --check

printf '\n== [%5ds] done\n' "$SECONDS"
