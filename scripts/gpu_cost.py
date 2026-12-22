"""Cost of the gated rented-GPU run (GX) per provider and GPU, from measured tokens per episode.

Two inputs are measured on the pilot and written by ``--measure`` to results/gx_measured.json: tokens per
training episode and grading seconds per episode (the pilot regrade, which replays and grades every
episode under all five graders; PROVISIONAL, shared machine). Everything else is the GX budget and the
stated assumptions in configs/gx_*.toml, and the prices in configs/gpu_prices.toml.

Tokens per episode, two counts that differ only for rollouts stopped by a context overflow:
- ``episode_tokens`` is the generation context: the largest prompt plus generated length over the turns
  that generated. It is what generation with a prefix cache fills, and it is the count the cost uses
  (GX throughput is defined in these tokens per second).
- ``rollout_sequence_tokens`` is the sequence recorded for the update. When the prompt of a further turn
  no longer fits under the context cap, the rollout is aborted without generating, but that last prompt
  is recorded, so the recorded sequence is longer than the generation context. ``overflow_rollouts``
  counts those rollouts and the tokens they add.

Model, per GX config and priced GPU:
- episodes = training (arms x seeds x steps x episodes per step) + pre-training (lr probe and control steps
  at the same shape, plus the init calibration episodes) + evaluation (E at init and at the end of each run,
  the subset at each intermediate checkpoint)
- GPU time = episodes x tokens per episode / throughput, for the assumed [low, high] throughput
- grading time = episodes x grading seconds per episode / grading workers
- wall hours: low = max(GPU time at high throughput, grading) (grading overlaps), high = GPU time at low
  throughput + grading (grading serial); the one-off overhead hours are added to each end
- cost = wall hours x GPUs per run of the trainer option x price per GPU hour

Default: print the tables and write results/gx_cost.json. ``--check-steps`` prints how many steps the GX
check run must finish (scripts/gx_launch.sh uses it as its abort rule).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import statistics
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRICES = ROOT / "configs" / "gpu_prices.toml"
MEASURED = ROOT / "results" / "gx_measured.json"
OUT = ROOT / "results" / "gx_cost.json"
PILOT = Path("~/.cache/duckgym/runs/pilot")
REGRADE_LINE = re.compile(r"^regrade: (\d+) episodes from \d+ file\(s\), ([0-9.]+) s")


def usd_per_hour(entry: dict) -> float:
    if ("usd_per_hour" in entry) == ("usd_per_second" in entry):
        raise ValueError(f"give exactly one of usd_per_hour and usd_per_second: {entry}")
    return float(entry["usd_per_hour"]) if "usd_per_hour" in entry else float(entry["usd_per_second"]) * 3600


def episode_budget(cfg: dict) -> dict:
    t, x, b = cfg["train"], cfg["experiment"], cfg["budget"]
    runs = len(x["arms"]) * len(x["seeds"])
    per_step = t["tasks_per_step"] * t["group_size"]
    train = runs * t["steps"] * per_step
    pre = b["pre_training_steps"] * per_step + b["pre_training_episodes"]
    eval_per_run = x["eval_full"] + x["eval_subset"] * x["eval_checkpoints"]
    evals = x["eval_full"] + runs * eval_per_run
    return {"runs": runs, "episodes_per_step": per_step, "train": train, "pre_training": pre, "eval": evals,
            "total": train + pre + evals, "per_run": t["steps"] * per_step + eval_per_run}


def hours_range(episodes: float, tokens_per_episode: float, throughput: tuple[float, float],
                grading_seconds: float, workers: int, overhead: tuple[float, float]) -> tuple[float, float]:
    tokens = episodes * tokens_per_episode
    gpu_fast, gpu_slow = tokens / throughput[1] / 3600, tokens / throughput[0] / 3600
    grading = episodes * grading_seconds / workers / 3600
    return max(gpu_fast, grading) + overhead[0], gpu_slow + grading + overhead[1]


def check_steps(cfg: dict, measured: dict, gpu_class: str) -> int:
    """Steps the check run finishes after startup at the LOW end of the assumed throughput."""
    b, c, k = episode_budget(cfg), cfg["cost"], cfg["check"]
    low = c["throughput"][gpu_class][0]
    step = (b["episodes_per_step"] * measured["episode_tokens"]["mean"] / low
            + b["episodes_per_step"] * measured["grading"]["seconds_per_episode"] / c["grading_workers"])
    return math.floor((k["minutes"] - k["startup_minutes"]) * 60 / step)


def cost_table(cfg: dict, measured: dict, prices: dict) -> dict:
    b, c = episode_budget(cfg), cfg["cost"]
    tok, grade = measured["episode_tokens"]["mean"], measured["grading"]["seconds_per_episode"]
    rows, skipped = [], []
    for p in prices["providers"].values():
        for g in p.get("gpus", []):
            thr = c["throughput"].get(g["class"])
            if thr is None:
                skipped.append({"provider": p["name"], "gpu": g["gpu"], "class": g["class"],
                                "reason": "no throughput assumption for this class"})
                continue
            price = usd_per_hour(g)
            wall = hours_range(b["total"], tok, tuple(thr), grade, c["grading_workers"], tuple(c["overhead_hours"]))
            run = hours_range(b["per_run"], tok, tuple(thr), grade, c["grading_workers"], (0.0, 0.0))
            rows.append({
                "provider": p["name"], "gpu": g["gpu"], "class": g["class"], "usd_per_hour": round(price, 4),
                "url": p["url"], "throughput_assumed": list(thr),
                "wall_hours": list(wall), "hours_per_run": list(run),
                "gpu_hours": {o["name"]: [h * o["gpus_per_run"] for h in wall] for o in cfg["trainer"]["options"]},
                "cost_usd": {o["name"]: [h * o["gpus_per_run"] * price for h in wall]
                             for o in cfg["trainer"]["options"]},
                "check_steps": check_steps(cfg, measured, g["class"]) if "check" in cfg else None,
            })
    return {"rows": rows, "skipped": skipped}


def cost_spread(table: dict) -> dict:
    """The smallest and largest ratio of the high to the low cost over the priced rows. The throughput
    range alone would make it the same factor everywhere; the grading term and the overhead hours do not
    scale with throughput, so the ratio differs by row."""
    ratios = [hi / lo for row in table["rows"] for lo, hi in row["cost_usd"].values()]
    return {"min": min(ratios), "max": max(ratios)}


def _stats(values: list[float]) -> dict:
    s = sorted(values)
    return {"mean": statistics.fmean(s), "p50": s[len(s) // 2], "p95": s[min(len(s) - 1, int(0.95 * len(s)))],
            "max": s[-1]}


def measure(root: Path) -> dict:
    """Token counts of every training rollout of the experiment at ``root`` and the regrade timing."""
    root = Path(root).expanduser()
    manifest = json.loads((root / "experiment.json").read_text())
    ctx, seq, gen, prefill, turns = [], [], [], [], []
    for r in manifest["runs"]:
        for path in sorted((root / r["name"] / "transcripts").glob("step-*.jsonl.gz")):
            with gzip.open(path, "rt", encoding="utf-8") as f:
                for line in f:
                    t = json.loads(line)["tokens"]
                    ctx.append(t["context_max"])
                    seq.append(max(t["context_max"], t.get("overflow_prompt") or 0))
                    gen.append(t["generated"])
                    prefill.append(sum(x["prompt"] for x in t["turns"]))
                    turns.append(len(t["turns"]))
    grading = None
    for line in (root / "regrade.log").read_text().splitlines():
        m = REGRADE_LINE.match(line)
        if m:
            n, s = int(m.group(1)), float(m.group(2))
            grading = {"episodes": n, "seconds": s, "seconds_per_episode": s / n, "source": "regrade.log",
                       "label": "PROVISIONAL"}
    if grading is None:
        raise ValueError(f"no final regrade line in {root / 'regrade.log'}")
    over = [s - c for s, c in zip(seq, ctx, strict=True) if s > c]
    return {"episodes": len(ctx), "episode_tokens": _stats(ctx), "rollout_sequence_tokens": _stats(seq),
            "overflow_rollouts": {"count": len(over), "extra_tokens": sum(over)}, "generated_tokens": _stats(gen),
            "prefill_tokens_without_cache": _stats(prefill), "turns": _stats(turns), "grading": grading}


def _money(lo_hi: list[float]) -> str:
    return f"{lo_hi[0]:8.0f} to {lo_hi[1]:6.0f}"


def render(name: str, cfg: dict, measured: dict, table: dict) -> str:
    b = episode_budget(cfg)
    opts = [o["name"] for o in cfg["trainer"]["options"]]
    gpus = ", ".join(f"{o['name']} {o['gpus_per_run']} GPU" for o in cfg["trainer"]["options"])
    out = [f"== {name}: {cfg['run']['model']} ==",
           f"episodes: training {b['train']:,} ({b['runs']} runs x {cfg['train']['steps']} steps x "
           f"{b['episodes_per_step']}), pre-training {b['pre_training']:,}, evaluation {b['eval']:,}, "
           f"total {b['total']:,}",
           f"tokens per episode (pilot, measured generation context): mean {measured['episode_tokens']['mean']:.1f}, "
           f"p95 {measured['episode_tokens']['p95']}; grading {measured['grading']['seconds_per_episode']:.3f} s "
           f"per episode (PROVISIONAL) over {cfg['cost']['grading_workers']} workers (assumed)",
           f"overhead hours (assumed): {cfg['cost']['overhead_hours']}; GPUs per run: {gpus}",
           f"{'provider':<13}{'gpu':<44}{'USD/h':>7}{'tok/s assumed':>16}{'wall h':>16}"
           + "".join(f"{'USD ' + o:>22}" for o in opts) + f"{'check steps':>13}"]
    for r in table["rows"]:
        thr = f"{r['throughput_assumed'][0]:.0f}-{r['throughput_assumed'][1]:.0f}"
        wall = f"{r['wall_hours'][0]:.1f} to {r['wall_hours'][1]:.1f}"
        out.append(f"{r['provider']:<13}{r['gpu'][:43]:<44}{r['usd_per_hour']:>7.2f}{thr:>16}{wall:>16}"
                   + "".join(f"{_money(r['cost_usd'][o]):>22}" for o in opts) + f"{r['check_steps']:>13}")
    out.append("not costed: " + "; ".join(f"{s['provider']} {s['gpu']} ({s['reason']})" for s in table["skipped"]))
    return "\n".join(out)


def free_credit(prices: dict, table: dict) -> list[dict]:
    """GPU hours a monthly free credit buys, per GPU of that provider in the table."""
    out = []
    for p in prices["providers"].values():
        credit = p.get("monthly_free_credit_usd")
        if credit:
            for r in table["rows"]:
                if r["provider"] == p["name"]:
                    out.append({"provider": p["name"], "gpu": r["gpu"], "credit_usd": credit,
                                "gpu_hours": credit / r["usd_per_hour"]})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--measure", action="store_true", help="measure the pilot and write results/gx_measured.json")
    ap.add_argument("--runs", type=Path, default=PILOT, help="experiment directory for --measure")
    ap.add_argument("--check-steps", action="store_true", help="print the steps the check run must finish")
    ap.add_argument("--config", type=Path, help="one GX config (default: every configs/gx_*.toml)")
    ap.add_argument("--gpu", help="GPU class for --check-steps, for example H100")
    a = ap.parse_args(argv)
    if a.measure:
        m = measure(a.runs)
        MEASURED.write_text(json.dumps(m, indent=2) + "\n")
        print(f"measured {m['episodes']} training episodes: generation context mean "
              f"{m['episode_tokens']['mean']:.1f}, p95 {m['episode_tokens']['p95']}, max {m['episode_tokens']['max']}; "
              f"recorded rollout sequence mean {m['rollout_sequence_tokens']['mean']:.1f}, max "
              f"{m['rollout_sequence_tokens']['max']} ({m['overflow_rollouts']['count']} overflow rollouts add "
              f"{m['overflow_rollouts']['extra_tokens']} tokens); grading "
              f"{m['grading']['seconds_per_episode']:.4f} s per episode (PROVISIONAL) -> {MEASURED.relative_to(ROOT)}")
        return 0
    measured = json.loads(MEASURED.read_text())
    configs = [a.config] if a.config else sorted((ROOT / "configs").glob("gx_*.toml"))
    if a.check_steps:
        if not a.config or not a.gpu:
            ap.error("--check-steps needs --config and --gpu")
        print(check_steps(tomllib.loads(a.config.read_text()), measured, a.gpu))
        return 0
    prices = tomllib.loads(PRICES.read_text())
    result = {"prices_fetched": prices["fetched"], "measured": measured, "configs": {}}
    for path in configs:
        cfg = tomllib.loads(path.read_text())
        table = cost_table(cfg, measured, prices)
        name = path.name
        result["configs"][name] = {"model": cfg["run"]["model"], "budget": episode_budget(cfg),
                                   "assumptions": cfg["cost"], "trainer_options": cfg["trainer"]["options"],
                                   "table": table, "free_credit": free_credit(prices, table),
                                   "cost_high_over_low": cost_spread(table)}
        print(render(name, cfg, measured, table))
        spread = result["configs"][name]["cost_high_over_low"]
        print(f"  high over low cost per row: {spread['min']:.3f} to {spread['max']:.3f} (the assumed throughput "
              f"range is a factor of 4; grading and overhead move the ends)")
        for f in result["configs"][name]["free_credit"]:
            print(f"  {f['provider']} {f['credit_usd']:.0f} USD monthly credit buys {f['gpu_hours']:.1f} h "
                  f"of {f['gpu']}")
        print()
    if not a.config:
        OUT.write_text(json.dumps(result, indent=2) + "\n")
        print(f"wrote {OUT.relative_to(ROOT)} (prices fetched {prices['fetched']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
