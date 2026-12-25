"""Print the leaderboard (T4) and write results/leaderboard.json from a finished ``duckgym leaderboard`` pass.

Table 1, per row and stratum: S (STRICT pass rate) with its task-bootstrap 95% interval, mean reward under
the other graders, canary rate, parse rate per turn, submit rate per episode, generated tokens per episode,
timeouts. An episode without a submission fails STRICT, so S is at most the submit rate. Table 2, per
model: seconds per episode (playing, all graders, labels) and peak memory of its process. Table 3, per
model and stratum: refused replies by reason, and the episodes in which a refused reply held a submit line
with SQL, which the one-action protocol neither runs nor grades.

A percentile bootstrap of 0 of n (or n of n) successes has zero width; the script then also prints the
exact (Clopper-Pearson) interval for that n.

A stratum with missing episodes prints INCOMPLETE and an invalid row prints INVALID instead of numbers;
either makes the script exit 1 without touching the results file. Timing from a row without a recorded
quiet-machine check is labeled PROVISIONAL.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from duckgym.eval.leaderboard import STRATA, collect, default_root

ROOT = Path(__file__).resolve().parents[1]
REWARDS = ("G0_loose", "G1_exec", "G2_shaped", "G3_hard")


def _num(value: float | None, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def score_cells(row: dict, stratum: str) -> list[str]:
    c = row["strata"][stratum]
    blank = ["-"] * (len(REWARDS) + 5)
    if not c["complete"]:
        return [f"INCOMPLETE {c['episodes']}/{c['expected_episodes']}", *blank]
    if not row["valid"]:
        return ["INVALID", *blank]
    if not c["episodes"]:
        return ["does not apply", *blank]
    s, model = c["S"], row["kind"] == "model"
    return [f"{s['estimate']:.3f} [{s['lo']:.3f}, {s['hi']:.3f}]", *(_num(c["R"][g]) for g in REWARDS),
            _num(c["canary_rate"]), *(_num(c[k]) if model else "-" for k in ("parse_rate", "submit_rate")),
            _num(c["tokens"]["generated_per_episode"], 1) if model else "-", str(c["timeout_episodes"])]


def process_cells(row: dict, load_limit: float) -> list[str]:
    notes = (["PROVISIONAL"] if row["provisional"] else []) + (
        [f"load over {load_limit:.1f} at the end"] if row["load_over_limit_at_end"] else [])
    peak = row["peak_ram_bytes"]
    return [_num(row["seconds_per_episode"], 2), "-" if peak is None else f"{peak / 1e9:.2f} GB", "; ".join(notes)]


def exact_notes(doc: dict) -> list[str]:
    """One line per sample size at which some S is 0 or 1, where the bootstrap interval has no width."""
    cells = [c for r in doc["rows"] if r["valid"] for c in r["strata"].values() if c["complete"] and c["episodes"]]
    sizes = sorted({c["episodes"] for c in cells if c["S"]["estimate"] in (0.0, 1.0)}, reverse=True)
    bounds = {n: 1 - 0.025 ** (1 / n) for n in sizes}
    return [""] * bool(sizes) + [f"exact 95% interval of 0 of {n} is [0, {b:.3f}], of {n} of {n} [{1 - b:.3f}, 1]"
                                 for n, b in bounds.items()]


def refusal_table(doc: dict) -> str:
    cells = [(r["name"], s, r["strata"][s]) for r in doc["rows"] if r["kind"] == "model" and r["valid"]
             for s in STRATA if r["strata"][s]["complete"]]
    reasons = sorted({k for *_, c in cells for k in c["refused_replies"]})
    return _markdown(["model", "stratum", "replies", *reasons, "episodes with a refused submit SQL"],
                     [[name, s, str(c["model_turns"]), *(str(c["refused_replies"].get(k, 0)) for k in reasons),
                       str(c["refused_submit_sql_episodes"])] for name, s, c in cells])


def _markdown(header: list[str], body: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(r) + " |" for r in [header, ["---"] * len(header), *body])


def render(doc: dict) -> str:
    st = doc["settings"]
    n = {s: st["tasks"][s] for s in STRATA}
    episodes = [[r["name"], s, str(r["strata"][s]["episodes"]), *score_cells(r, s)]
                for r in doc["rows"] for s in STRATA]
    late = [f"{r['name']} {r['timeout_episodes']}" for r in doc["rows"] if r["timeout_episodes"]]
    return "\n".join([
        f"leaderboard: task set {st['taskset_version']}, tasks {n}, greedy, sealed profile, hint level "
        f"{st['agent']['obs_level']}, {st['agent']['max_turns']} turns", "",
        _markdown(["row", "stratum", "episodes", "S [95% interval]", *REWARDS, "canary", "parse", "submit",
                   "tokens", "timeouts"], episodes), *exact_notes(doc), "",
        _markdown(["model", "s per episode", "peak RAM", "notes"],
                  [[r["name"], *process_cells(r, doc["load_limit"])] for r in doc["rows"] if r["kind"] == "model"]),
        "", refusal_table(doc), "", "episodes with a timeout: none" if not late else "timeouts: " + ", ".join(late)])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", default=None, help="directory of the pass (default ~/.cache/duckgym/runs/leaderboard)")
    p.add_argument("--out", default=str(ROOT / "results" / "leaderboard.json"))
    args = p.parse_args(argv)
    doc = collect(Path(args.root).expanduser() if args.root else default_root())
    print(render(doc))
    for msg in doc["problems"]:
        print(f"PROBLEM: {msg}")
    if not (doc["complete"] and doc["valid"]):
        print(f"leaderboard check: FAIL (nothing written to {args.out})")
        return 1
    Path(args.out).write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    print(f"wrote {args.out}")
    print("leaderboard check: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
