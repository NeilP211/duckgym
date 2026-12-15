# duckgym

An RL environment for SQL data agents on DuckDB over real public data, with graders whose
hackability is measured rather than assumed. Work in progress.

## Status

- Sandbox with two profiles over a real database file:
  - `sealed`: read-only connection, external access off, configuration locked, exactly one
    SELECT-type statement per call (everything else is refused before execution).
  - `naive`: a per-episode read-write copy of the database (same file stem) that runs any statement
    type, modeling a careless harness. External access is off here too, so no profile lets
    model-written SQL read or write the host file system.
- Episode environment (`DuckEnv`): `reset(task_id)` returns the question with a schema hint; each
  step is one of `list_tables`, `describe_table`, `run_sql`, `submit`; the episode ends on submit, after
  `max_turns`, or on a context overflow reported by the caller, and is graded once at the end. Results
  render as a capped text table (20 rows, 60 chars per cell, 1,200 chars total). Transcripts are
  written as JSON lines (gzip optional).
- Action codecs: a compact text protocol (`run_sql: SELECT ...`, one action per reply, anything else is
  a parse failure that costs a turn) and OpenAI-style JSON tool schemas with the same semantics.
- Only a placeholder grader (`null`, pays 0) exists so far.
- FEC 2023-2024 bulk data (committee master `cm`, candidate master `cn`, candidate-committee
  linkage `ccl`) fetched with pinned checksums and built into a DuckDB file.

## Usage

```
uv sync
uv run duckgym fetch fec     # downloads into ~/.cache/duckgym/raw/fec, sha256-pinned in sources.toml
uv run duckgym build fec     # writes ~/.cache/duckgym/db/fec/fec.duckdb and prints row counts
uv run duckgym demo --db fec --profile sealed   # three hand-written questions, scripted policy
uv run pytest -q             # full suite; tests marked `data` need the fetched files
uv run pytest -q -m "not data and not mlx"   # what CI runs, on a tiny in-test fixture database
```

Source files are never committed. `src/duckgym/data/sources.toml` records the URL, byte count,
sha256 and retrieval date of every file. FEC updates its bulk files in place; when the upstream file
no longer matches the pinned checksum, `fetch` stops, and `fetch --accept-new-version` re-downloads
and re-pins it.

## Data

| Database | Source | License |
|---|---|---|
| fec | https://www.fec.gov/files/bulk-downloads/2024/ (cm24, cn24, ccl24) and the header files in `data_dictionaries/` | US federal government work |
