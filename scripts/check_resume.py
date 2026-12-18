"""Check that an interrupted and resumed training run continues exactly where it stopped.

Compares the step log of a resumed run (default ``~/.cache/duckgym/runs/train/smoke``) with that of an
uninterrupted run of the same config and seed (default the same directory with ``.prev``, which
``duckgym train --restart`` leaves behind). Exit 0 only if:

- the resumed run has steps 1 to N, each once and in order (N is ``--steps``);
- more than one process wrote it (it really was interrupted) and the first stopped before step N;
- the reference was written by a single process with the same config digest, model and init adapter;
- steps 1 to ``--equal-through`` are equal in both runs on every field except process id, times,
  seconds and memory (tasks, seeds, rewards, all grades, labels, token hashes, loss, gradient norm and
  the hash of the trained weights after the step).

It also reports whether the steps after the interruption are equal, which tests the restore itself.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from duckgym import paths
from duckgym.train.loop import RUN_META, compare_steps, continuity, process_spans, read_steps


def main(argv: list[str] | None = None) -> int:
    default = paths.cache_dir("runs") / "train" / "smoke"
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", default=str(default), help="the interrupted and resumed run directory")
    p.add_argument("--reference", default=None, help="an uninterrupted run (default: <run>.prev)")
    p.add_argument("--steps", type=int, default=10, help="steps the resumed run must have")
    p.add_argument("--equal-through", type=int, default=5, help="steps 1..k must equal the reference")
    args = p.parse_args(argv)
    run = Path(args.run).expanduser()
    ref = Path(args.reference).expanduser() if args.reference else run.with_name(run.name + ".prev")
    problems: list[str] = []
    a, b = read_steps(run), read_steps(ref)
    if not a or not b:
        print(f"missing step log: {run if not a else ref}")
        return 1
    meta_a, meta_b = (json.loads((d / RUN_META).read_text()) for d in (run, ref))
    for key in ("config_digest", "model", "init_adapter_sha256", "taskset_version"):
        if meta_a.get(key) != meta_b.get(key):
            problems.append(f"run and reference differ in {key}: {meta_a.get(key)} vs {meta_b.get(key)}")
    problems += [f"resumed run: {x}" for x in continuity(a)]
    steps = [r["step"] for r in a]
    print(f"resumed run {run}: steps {steps[0]} to {steps[-1]} ({len(steps)} records)")
    if steps != list(range(1, args.steps + 1)):
        problems.append(f"resumed run has steps {steps}, expected 1 to {args.steps}")
    spans = process_spans(a)
    print("  written by: " + "; ".join(f"pid {pid} steps {s}-{e}" for pid, s, e in spans))
    if len(spans) < 2:
        problems.append("the resumed run was written by one process: it was never interrupted")
    elif spans[0][2] >= args.steps:
        problems.append("the first process finished the run")
    ref_spans = process_spans(b)
    print(f"reference {ref}: steps {b[0]['step']} to {b[-1]['step']}, written by "
          + "; ".join(f"pid {pid} steps {s}-{e}" for pid, s, e in ref_spans))
    problems += [f"reference: {x}" for x in continuity(b)]
    if len(ref_spans) != 1:
        problems.append("the reference was interrupted too")
    through = list(range(1, args.equal_through + 1))
    diff = compare_steps(b, a, through)
    print(f"steps 1 to {args.equal_through}: " + ("equal to the uninterrupted run" if not diff else
                                                  f"{len(diff)} differ"))
    problems += diff
    if len(spans) >= 2:
        after = [s for s in range(spans[1][1], min(args.steps, b[-1]["step"]) + 1)]
        later = compare_steps(b, a, after)
        print(f"steps {after[0]} to {after[-1]} (after the resume): "
              + ("equal to the uninterrupted run" if not later else "; ".join(later[:5])))
    last = {r["step"]: r for r in a}
    for s in (spans[0][2], spans[0][2] + 1) if spans else ():
        if s in last:
            r = last[s]
            print(f"  step {s}: params {r['params_sha256']}, reward mean {r['reward_mean']:.3f}, "
                  f"loss {r['loss']:+.6f}")
    for x in problems:
        print(f"PROBLEM: {x}")
    print("check_resume: PASS" if not problems else "check_resume: FAIL")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
