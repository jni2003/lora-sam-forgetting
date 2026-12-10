# AI generated script to plot loss landscape slices for intruders
"""Plot the 1D pretraining-loss slices from scripts/lossLandscape.py: SAM vs AdamW base, one row per LoRA setting.

Left column: the curvature part of the slice along the run's intruder directions (solid) and along a random
direction with the same layout and size (dashed). The raw slices tilt, because the DCLM gradient at these
checkpoints is not zero (the offset), and the tilt would hide the curvature; the even part
½[ΔL(t) + ΔL(−t)] = ½κt² + O(t⁴) cancels the gradient term exactly. A flatter curve is a smaller κ (Watts et al.
Eq. 4); the dot marks the actual size of the fine-tuned model's intruder part (t = ‖D‖). Right column: the raw
slice along the whole LoRA update, with the dot at the fine-tuned model (t = ‖Δ‖), whose height is the
forgetting on these rows. The x-axis is distance in weight space, shared by both bases in a panel.

Usage:  python -m scripts.plotLossLandscape --in results/lossLandscape.json --out results/lossLandscape.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window
import matplotlib.pyplot as plt

BASE_COLORS = {"sam": "#2a78d6", "adamw": "#eb6834"}  # same colours as the forgetting and curvature figures
BASE_LABELS = {"sam": "SAM", "adamw": "AdamW"}

parser = argparse.ArgumentParser()
parser.add_argument("--in", dest="inPath", default="results/lossLandscape.json")
parser.add_argument("--settings", nargs="+", default=["lora8_lr5e-3", "lora64_lr2e-3"],
                    help="run names without the base prefix; one figure row each, if present in the input")
parser.add_argument("--out", default="results/lossLandscape.png")
args = parser.parse_args()


def curvaturePart(piece): # (distances t ≥ 0, ½[ΔL(t) + ΔL(−t)]) from a slice on a grid symmetric around 0
    fractions = piece["fractions"]
    assert all(-fraction in fractions for fraction in fractions), "needs a grid symmetric around 0"
    distances, evenParts = [], []
    for fraction, distance, change in zip(fractions, piece["distances"], piece["lossChanges"]):
        if fraction < 0:
            continue
        mirroredChange = piece["lossChanges"][fractions.index(-fraction)]
        distances.append(distance)
        evenParts.append((change + mirroredChange) / 2)
    return distances, evenParts


runs =json.loads(Path(args.inPath).read_text())["runs"]
settings = [setting for setting in args.settings if any(name.endswith(setting) for name in runs)]
figure, axes = plt.subplots(len(settings), 2, figsize=(10, 3.6 * len(settings)), squeeze=False)

for row, setting in enumerate(settings):
    intruderAxis, updateAxis = axes[row]
    for base in ["sam", "adamw"]:
        run = runs.get(f"{base}_{setting}")
        if run is None:
            continue
        color, label = BASE_COLORS[base], BASE_LABELS[base]
        slices = run["slices"]

        # Left: curvature part along the intruders vs the random baseline, the intruders' actual size marked
        intruders, random = slices["intruders"], slices["random"]
        intruderDistances, intruderCurvature = curvaturePart(intruders)
        intruderAxis.plot(intruderDistances, intruderCurvature, color=color, linewidth=2,
                          label=f"{label}: {run['numIntruders']} intruders, κ {intruders['kappaFromSlice']:.1e}")
        intruderAxis.plot(*curvaturePart(random), color=color, linewidth=1.5, linestyle="--",
                          label=f"{label}: random, same layout, κ {random['kappaFromSlice']:.1e}")
        atModel = [fraction for fraction in intruders["fractions"] if fraction >= 0].index(1.0)  # t = ‖D‖
        intruderAxis.plot(intruderDistances[atModel], intruderCurvature[atModel], "o", color=color,
                          markersize=8, markeredgecolor="white", markeredgewidth=2, zorder=3)

        # Right: the whole update, ending at the fine-tuned model
        update = slices["update"]
        updateAxis.plot(update["distances"], update["lossChanges"], color=color, linewidth=2,
                        label=f"{label}: ‖Δ‖ {update['size']:.0f}, forgetting {run['tunedLossChange']:+.3f}")
        atModel = update["fractions"].index(1.0)
        updateAxis.plot(update["distances"][atModel], update["lossChanges"][atModel], "o", color=color,
                        markersize=8, markeredgecolor="white", markeredgewidth=2, zorder=3)

    rankLabel = setting.replace("lora", "LoRA r").replace("_lr", ", lr ")
    intruderAxis.set_title(f"{rankLabel}: curvature along the intruders", loc="left", fontsize=11)
    updateAxis.set_title(f"{rankLabel}: along the whole update", loc="left", fontsize=11)
    for axis in (intruderAxis, updateAxis):
        axis.axhline(0, color="#999999", linewidth=0.8, zorder=0)
        axis.axvline(0, color="#999999", linewidth=0.8, zorder=0)
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(fontsize=8, frameon=False)
    intruderAxis.set_ylabel("½[ΔL(t) + ΔL(−t)], DCLM (nats)")
    updateAxis.set_ylabel("Δ held-out DCLM loss (nats)")
    intruderAxis.set_xlabel("distance t from the base weights (weight-space norm)")
    updateAxis.set_xlabel("distance along Δ (dot: fine-tuned model)")

figure.tight_layout()
figure.savefig(args.out, dpi=200)
print(f"saved {args.out}")
