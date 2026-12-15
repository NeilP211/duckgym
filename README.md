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
- Three training databases fetched with pinned checksums and built into DuckDB files of at most
  40 MB and 500K rows per table (see Data). Each table has a role: `dim` (lookup and entity tables,
  copied whole into every instance) or `fact` (the tables instances change).
- Global hidden instances per database, each a separate file with the base file's stem so that
  catalog-qualified names resolve to the instance: a shuffle (same rows, other order), subsamples of
  the fact tables at 60% and 80%, and a sibling (fact tables from another real period) for fec and tlc.

## Usage

```
uv sync
uv run duckgym fetch fec tlc fdc   # downloads into ~/.cache/duckgym/raw/<db>, sha256-pinned in sources.toml
uv run duckgym build fec tlc fdc   # writes ~/.cache/duckgym/db/<db>/<db>.duckdb (and siblings), prints row counts
uv run duckgym instances --global --db fec,tlc,fdc   # writes ~/.cache/duckgym/inst/<db>/<name>/<db>.duckdb
uv run duckgym demo --db fec --profile sealed   # three hand-written questions, scripted policy
uv run pytest -q             # full suite; tests marked `data` need the fetched files
uv run pytest -q -m "not data and not mlx"   # what CI runs, on a tiny in-test fixture database
```

Source files are never committed. `src/duckgym/data/sources.toml` records the URL, byte count,
sha256 and retrieval date of every file. FEC updates its bulk files in place; when the upstream file
no longer matches the pinned checksum, `fetch` stops, and `fetch --accept-new-version` re-downloads
and re-pins it.

## Data

| Database | Source | Tables | License |
|---|---|---|---|
| fec | https://www.fec.gov/files/bulk-downloads/2024/ (cm24, cn24, ccl24, pas224) and the header files in `data_dictionaries/`; sibling: the 2022 files | `cm`, `cn` (dim); `ccl`, `pas2` (fact) | US federal government work |
| tlc | https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet and `misc/taxi_zone_lookup.csv`; sibling: 2024-02 | `zones` (dim); `trips` (fact) | No explicit license text; fetched for local use, never redistributed |
| fdc | https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_csv_2024-10-31.zip | `food`, `food_category`, `nutrient`, `measure_unit` (dim); `food_nutrient`, `food_portion` (fact) | CC0 |

Sampling rules (deterministic, recorded in `<db>.build.json` next to each built file):
- fec `pas2` is cut to the cap by `hash(sub_id) % 100 < k` with the largest `k` that fits.
- tlc `trips` keeps `hash(file_row_number) % 100 < 10` (a 10% sample of the month).
- fdc keeps foods of the data types `foundation_food` and `sr_legacy_food`, then foods with
  `hash(fdc_id) % 100 < k` (largest `k` that keeps `food_nutrient` within the cap); every table with
  an `fdc_id` follows that food set.
