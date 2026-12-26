#!/usr/bin/env bash
# Rebuild everything that needs no model from the public sources: the databases, the hidden instances,
# the task set, the grader validity file and the baseline matrix, then check and print the tables.
#
#   uv sync && bash scripts/reproduce.sh
#   git diff --exit-code results/        # with the pinned source files, nothing may have changed
#
# No training and no model is run. The first run downloads about 1 GB into the cache root, which is
# ~/.cache/duckgym unless DUCKGYM_CACHE is set. After the download it took under an hour on an Apple M2
# laptop; gen-tasks, grade-check and baselines are most of it.
#
# FEC and the World Bank replace their files in place. When a download no longer has the pinned
# checksum the script stops at fetch. To run on the current files instead:
#
#   bash scripts/reproduce.sh --accept-new-version
#
# This pins the new files in src/duckgym/data/sources.toml and gives another task set, so the files under
# results/ change. The three --check commands at the end must still pass.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

fetch=(uv run duckgym fetch all)
if [ "${1:-}" = "--accept-new-version" ]; then
  fetch+=(--accept-new-version)
  shift
fi
if [ $# -gt 0 ]; then
  echo "usage: bash scripts/reproduce.sh [--accept-new-version]" >&2
  exit 2
fi

step() {
  printf '\n== [%5ds] %s\n' "$SECONDS" "$*"
  "$@"
}

step "${fetch[@]}"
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
