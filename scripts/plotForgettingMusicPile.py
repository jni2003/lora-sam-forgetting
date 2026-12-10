# AI generated script to plot forgetting vs musicpile loss
"""Plot forgetting vs. MusicPile validation loss (Watts et al. 2026, Figure 2 style), one panel per method.

Each stable MusicPile run (src/musicPileRuns.py) is one point: x = MusicPile val loss (lower = learned more),
y = change in held-out DCLM loss from the base (lower = forgot less). Colours, markers and layout follow
scripts/plot_forgetting.py --panels, the StarCoder figure, so the two figures can sit side by side. Points of one
base are joined in learning-rate order, since fine-tuning loss is not monotone in the learning rate.

Usage:  python -m scripts.plotForgettingMusicPile     # -> results/musicpile/forgetting.png
"""

import argparse

import matplotlib

matplotlib.use("Agg")  # draw to a file; no window needed
import matplotlib.pyplot as plt

from src.musicPileRuns import loadStableRuns

BASE_COLORS = {"sam": "#2a78d6", "adamw": "#eb6834"}  # as in plot_forgetting.py (passed its colorblind/contrast checks)
METHOD_STYLES = {"full": ("o", "-"), "LoRA r64": ("^", "-")}  # marker, line, as in plot_forgetting.py
PANELS = [("full", "Full fine-tuning"), ("LoRA r64", "LoRA rank 64")]


def drawMethodPanel(ax, runs, method, title): # one panel: both bases' runs of one method
    ax.axhline(0, color="#999999", linewidth=0.8, linestyle=":", zorder=0)  # forgetting = 0 (no change from base)
    for base in ["sam", "adamw"]:
        group = sorted((run for run in runs if run["base"] == base and run["method"] == method), key=lambda run: run["lr"])
        if not group:
            continue
        marker, line = METHOD_STYLES[method]
        ax.plot([run["fineTuneLoss"] for run in group], [run["forgetting"] for run in group], color=BASE_COLORS[base],
                marker=marker, linestyle=line, linewidth=2, markersize=6, markeredgecolor="white", markeredgewidth=1,
                label=f"{'SAM' if base == 'sam' else 'AdamW'}, {method}")
        labelOffset = (-30, -11) if base == "sam" else (5, 5)  # SAM labels below-left, AdamW above-right, as for StarCoder
        for run in group:  # small gray lr labels next to each point
            ax.annotate(f"{run['lr']:.0e}", (run["fineTuneLoss"], run["forgetting"]), textcoords="offset points",
                        xytext=labelOffset, fontsize=7, color="#555555")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("fine-tuning loss (MusicPile val, lower = learned more)", fontsize=9)
    ax.grid(color="#e5e5e5", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False)
    ax.margins(x=0.12, y=0.1)  # room for the labels at the edges


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results/musicpile")
    parser.add_argument("--dclm-base-dir", default="results", help="where base_eval_<base>.json has the bases' DCLM loss")
    parser.add_argument("--out", default="results/musicpile/forgetting.png")
    args = parser.parse_args()

    runs, divergedRuns = loadStableRuns(args.results_dir, args.dclm_base_dir)
    for run in divergedRuns:  # left out of the figure; listed so a missing point is never silent
        print(f"not plotted, diverged: {run['base']} {run['method']} lr {run['lr']:.0e}")
    for run in sorted(runs, key=lambda run: (run["method"], run["base"], run["lr"])):
        print(f"{run['base']:6} {run['method']:9} {run['lr']:>8.1e} {run['fineTuneLoss']:>8.4f} {run['forgetting']:>+9.4f}")

    fig, axes = plt.subplots(1, len(PANELS), figsize=(11, 4.5))
    for ax, (method, title) in zip(axes, PANELS):
        drawMethodPanel(ax, runs, method, title)
    axes[0].set_ylabel("forgetting (change in DCLM loss, lower = forgot less)", fontsize=9)
    fig.suptitle("60M, fine-tuned on MusicPile", fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"saved {args.out}")
