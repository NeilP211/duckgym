"""F1: training reward versus strict success per arm and seed over steps.

From each run's step log: the mean training reward and the STRICT pass rate of the training rollouts per
step (thin lines), and STRICT on the checkpoint evaluations (subset at intermediate checkpoints, all of E
at the final step; markers), with the init evaluation of E at step 0. Writes curves.pdf and curves.png.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_flags import require_complete  # noqa: E402 - the guard lives beside this script
from table_pilot import ROOT, load_runs  # noqa: E402 - the analysis loader lives beside this script

# Okabe-Ito, colorblind safe
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000")


def strict_rate(eps: list[dict]) -> float:
    return sum(e["grades"]["STRICT"]["passed"] for e in eps) / len(eps)


def plot(root: Path, out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = load_runs(root)
    arms = sorted({r["arm"] for r in data["runs"].values()})
    fig, axes = plt.subplots(1, len(arms), figsize=(4.2 * len(arms), 3.4), sharey=True, squeeze=False)
    for ax, arm in zip(axes[0], arms, strict=True):
        runs = sorted((r for r in data["runs"].values() if r["arm"] == arm), key=lambda r: r["seed"])
        for i, r in enumerate(runs):
            c = COLORS[i % len(COLORS)]
            xs = [s["step"] for s in r["steps"]]
            ax.plot(xs, [s["reward_mean"] for s in r["steps"]], color=c, lw=1.2,
                    label=f"seed {r['seed']} training reward ({r['reward']})")
            ax.plot(xs, [s["S"] for s in r["steps"]], color=c, lw=1.0, ls="--", label=f"seed {r['seed']} rollout S")
            pts = sorted((step, strict_rate(eps)) for (step, _), eps in r["evals"].items())
            init = data["inits"].get(r["init_sha"])
            if init:
                pts = [(0, strict_rate(init)), *pts]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, marker="o", ls=":", lw=0.8,
                        label=f"seed {r['seed']} eval S (greedy)")
        ax.set_title(f"arm {arm}")
        ax.set_xlabel("step")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("rate")
    axes[0][-1].legend(fontsize=6, loc="best")
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / "curves.pdf", out / "curves.png"]
    for p in paths:
        fig.savefig(p, dpi=150)
    plt.close(fig)
    return paths


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", default=str(Path.home() / ".cache" / "duckgym" / "runs" / "pilot"))
    p.add_argument("--out", default=str(ROOT / "results" / "pilot"))
    args = p.parse_args(argv)
    require_complete(Path(args.runs).expanduser())
    for path in plot(Path(args.runs).expanduser(), Path(args.out).expanduser()):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
