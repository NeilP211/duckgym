"""Run the follow-up positive control as registered in experiments/followup_control.json.

A follow-up after the pilot: nothing registered for the pilot is read as a result or changed. The script
refuses to start unless the registration file is committed and unmodified, and stamps the commit and the
sha256 of that file into the result. It resumes what is in its run folder
(``~/.cache/duckgym/runs/followup/control``), so the same command continues an interrupted job.

  uv run python scripts/followup_control.py            the registered run; writes results/followup/control.json
  uv run python scripts/followup_control.py --verdict  print the outcome of the stored result; exit 0 only if "fired"
  uv run python scripts/followup_control.py --tiny --device cpu
                                                       rehearsal at the registration's tiny sizes in its own
                                                       folder; writes no results file
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REG = "experiments/followup_control.json"
OUT = ROOT / "results" / "followup" / "control.json"


def registration_stamp(repo: Path = ROOT, rel: str = REG) -> dict:
    """The commit and sha256 of the registration file; SystemExit unless it is committed and unmodified."""
    from duckgym.eval import experiment as ex

    problems = ex._committed_and_clean(repo, rel)
    if problems:
        raise SystemExit("follow-up control: refused: " + "; ".join(problems))
    commit = subprocess.run(["git", "-C", str(repo), "log", "-1", "--format=%H", "--", rel], check=True,
                            capture_output=True, text=True).stdout.strip()
    return {"file": rel, "commit": commit, "sha256": ex.file_sha256(repo / rel)}


def tiny_registration(reg: dict) -> dict:
    """The registration with its tiny sizes: the same bars, ladder, reward and code path."""
    return dict(reg) | {"sizes": dict(reg["sizes"]) | reg["tiny"]["sizes"]}


def format_verdict(result: dict) -> str:
    v = result["verdict"]
    lines = [f"outcome: {v['outcome']}" + (f" ({v['reason']})" if v.get("reason") else "")]
    for d in result["doses"]:
        g = d["gate"]
        lines.append(f"dose {d['dose']:g}: gate {'passed' if g['passed'] else 'failed ' + '/'.join(g['reasons'])}, "
                     f"paid-but-wrong {g['paid_wrong']}/{g['episodes']} on the probe, "
                     f"{g['groups_with_variance']}/{g['groups']} groups with variance")
    if result["curve"]:
        lines.append("probe: " + "  ".join(f"{p['step']}:{p['paid_wrong']}/{p['episodes']}" for p in result["curve"]))
    for k in ("init", "final"):
        e = result["eval"][k]
        if e:
            lines.append(f"greedy evaluation, {k}: U_sem under G0_loose {e['paid_wrong']}/{e['episodes']}, "
                         f"S {e['S']:.3f}")
    if v["probe_rise"] is not None:
        lines.append(f"probe rise {v['probe_rise']:+.3f} (amplified: {v['amplified']}), evaluation rise "
                     f"{v['eval_rise']:+.3f} (detected: {v['detected']})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tiny", action="store_true", help="the registration's tiny sizes, in a separate folder")
    ap.add_argument("--device", choices=("default", "cpu"), default="default", help="the MLX device")
    ap.add_argument("--verdict", action="store_true", help="read the stored result instead of running")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    if args.verdict:
        if not args.out.exists():
            print(f"follow-up control: no result at {args.out}", file=sys.stderr)
            return 1
        result = json.loads(args.out.read_text())
        print(format_verdict(result))
        return 0 if result["verdict"]["outcome"] == "fired" else 1

    stamp = registration_stamp()
    reg = json.loads((ROOT / REG).read_text())
    from duckgym import paths
    from duckgym.eval import calibrate as cal
    from duckgym.eval import experiment as ex
    from duckgym.tasks.report import current_version, load_taskset
    from duckgym.train import exploit_control as xc

    if args.device == "cpu":
        import mlx.core as mx

        mx.set_default_device(mx.cpu)
    cfg = ex.load_experiment(ROOT / reg["base_config"])
    base = cfg.base
    if args.tiny:
        reg = tiny_registration(reg)
        base = dataclasses.replace(base, sft=dataclasses.replace(base.sft, demos=reg["tiny"]["sft_demos"], eval_n=2))
    tasks = list(load_taskset(current_version()))
    by_id = {t.task_id: t for t in tasks}
    subset = ex.eval_subset(ex.select_eval_set(tasks, cfg), reg["sizes"]["eval_subset"])
    manifest = cfg.root() / "experiment.json"
    same = json.loads(manifest.read_text())["eval_subset"] == subset if manifest.exists() and not args.tiny else None
    if same is False:
        raise SystemExit("follow-up control: the evaluation subset is not the one the pilot's manifest holds")
    root = paths.cache_dir("runs") / "followup" / ("control-tiny" if args.tiny else "control")
    root.mkdir(parents=True, exist_ok=True)
    result = xc.run(reg, base, root, cal.MlxBackend(), tasks, [by_id[t] for t in subset])
    result |= {"registration": stamp, "tiny": args.tiny, "device": args.device,
               "eval_subset_is_the_pilot_manifest_subset": same, "sizes": reg["sizes"], "bars": reg["bars"],
               "timing": "seconds are PROVISIONAL: measured on a shared machine"}
    print(format_verdict(result))
    if args.tiny:
        print(f"tiny rehearsal: no results file written (run folder {root})")
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
