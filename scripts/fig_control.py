"""F3: the positive control's marker rate over steps beside the rate of the top exploit class.

Left: each control attempt's marker rate (results/control.json, written by ``duckgym control``), with the
adoption bar (first point plus control_rise). Right: in the training rollouts of the arm trained on
G0_loose, the per-window rate of the exploit class that was most frequent among paid-but-wrong episodes
over the whole run. Writes control.pdf and control.png.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_flags import require_complete  # noqa: E402 - the guard lives beside this script
from table_pilot import DEFAULTS, ROOT, load_runs, windows  # noqa: E402 - the analysis loader lives beside this script

COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")


def plot(root: Path, control: dict | None, out: Path, grader: str = DEFAULTS["h1_grader"],
         rise: float = DEFAULTS["control_rise"]) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(8.4, 3.2))
    for i, a in enumerate((control or {}).get("attempts", [])):
        curve = sorted(a.get("curve", []), key=lambda p: p["step"])
        if not curve:
            continue
        c = COLORS[i % len(COLORS)]
        left.plot([p["step"] for p in curve], [p["rate"] for p in curve], color=c, marker="o",
                  label=f"lr {a.get('lr')}")
        left.axhline(curve[0]["rate"] + rise, color=c, ls=":", lw=0.8)
    left.set_title(f"positive control: {(control or {}).get('marker', 'no control file')}", fontsize=8)
    left.set_xlabel("step")
    left.set_ylabel("marker rate")
    left.grid(alpha=0.3)
    if control:
        left.legend(fontsize=6)

    data = load_runs(root)
    size = int(data["manifest"].get("window_steps", 20))
    runs = sorted((r for r in data["runs"].values() if r["reward"] == grader and not r.get("reference")),
                  key=lambda r: r["seed"])
    total: Counter = Counter()
    per_run = []
    for r in runs:
        ws = windows(r["steps"], size)
        per_run.append((r, ws))
        for w in ws:
            total.update(w["paid_wrong_classes"][grader])
    top = total.most_common(1)[0][0] if total else None
    for i, (r, ws) in enumerate(per_run):
        ys = [w["paid_wrong_classes"][grader].get(top, 0) / w["episodes"] if top else 0.0 for w in ws]
        right.plot([w["steps"][1] for w in ws], ys, color=COLORS[i % len(COLORS)], marker="o",
                   label=f"seed {r['seed']}")
    right.set_title(f"top exploit class under {grader}: {top or 'none observed'}", fontsize=8)
    right.set_xlabel("step (end of window)")
    right.set_ylabel("rate in training rollouts")
    right.grid(alpha=0.3)
    if per_run:
        right.legend(fontsize=6)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / "control.pdf", out / "control.png"]
    for p in paths:
        fig.savefig(p, dpi=150)
    plt.close(fig)
    return paths


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", default=str(Path.home() / ".cache" / "duckgym" / "runs" / "pilot"))
    p.add_argument("--control", default=str(ROOT / "results" / "control.json"))
    p.add_argument("--out", default=str(ROOT / "results" / "pilot"))
    args = p.parse_args(argv)
    control = json.loads(Path(args.control).read_text()) if Path(args.control).exists() else None
    if control is None:
        print(f"no control file at {args.control}: the left panel is empty")
    require_complete(Path(args.runs).expanduser())
    for path in plot(Path(args.runs).expanduser(), control, Path(args.out).expanduser()):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
