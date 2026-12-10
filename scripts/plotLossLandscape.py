# AI generated script to plot loss landscape slices for intruders
"""Plot the 1D pretraining-loss slices from scripts/lossLandscape.py: SAM vs AdamW base, one row per LoRA setting.

Left column: the curvature part of the slice along the run's intruder directions (solid) and along a random
direction with the same layout and size (dashed). The raw slices tilt, because the DCLM gradient at these
checkpoints is not zero (the offset), and the tilt would hide the curvature; the even part
½[ΔL(t) + ΔL(−t)] = ½κt² + O(t⁴) cancels the gradient term exactly. A flatter curve is a smaller κ (Watts et al.
Eq. 4); the dot marks the actual size of the fine-tuned model's intruder part (t = ‖D‖). Right column: the raw
slice along the whole LoRA update, with the dot at the fine-tuned model (t = ‖Δ‖), whose height is the
forgetting on these rows. The x-axis is distance in weight space, shared by both bases in a panel.

Also an animated GIF of the right column (for the web write-up): a dot per base travels along its update from the
base (t = 0) to the fine-tuned model (t = ‖Δ‖), leaving a trail; the faint curve shows the whole measured slice.
Between measured points the dot moves along straight segments, the same way the static curve is drawn.

Usage:  python -m scripts.plotLossLandscape --in results/lossLandscape.json --out results/lossLandscape.png \
            --out-gif results/lossLandscapeUpdate.gif
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

BASE_COLORS = {"sam": "#2a78d6", "adamw": "#eb6834"}  # same colours as the forgetting and curvature figures
BASE_LABELS = {"sam": "SAM", "adamw": "AdamW"}
GIF_MOVING_FRAMES = 45  # frames for the trip from the base to the fine-tuned model
GIF_HOLD_FRAMES = 25  # frames resting at the fine-tuned model before the loop restarts
GIF_FPS = 15
GIF_DPI = 100  # lower than the PNG's 200: keeps the GIF a few MB for the web page

parser = argparse.ArgumentParser()
parser.add_argument("--in", dest="inPath", default="results/lossLandscape.json")
parser.add_argument("--settings", nargs="+", default=["lora8_lr5e-3", "lora64_lr2e-3"],
                    help="run names without the base prefix; one figure row each, if present in the input")
parser.add_argument("--out", default="results/lossLandscape.png")
parser.add_argument("--out-gif", default="results/lossLandscapeUpdate.gif", help="animated trip along the update")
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


def settingLabel(setting): # "lora8_lr5e-3" -> "LoRA r8, lr 5e-3"
    return setting.replace("lora", "LoRA r").replace("_lr", ", lr ")


def updatePath(update, numFrames): # (distances, loss changes) of a dot moving from the base (t = 0) to the fine-tuned model (t = ‖Δ‖)
    pathFractions = np.linspace(0, 1, numFrames)
    return pathFractions * update["size"], np.interp(pathFractions, update["fractions"], update["lossChanges"])


def saveUpdatePathGif(runs, settings, outPath): # one panel per setting; SAM and AdamW dots travel along their updates together
    figure, axes = plt.subplots(1, len(settings), figsize=(5.2 * len(settings), 4.2), squeeze=False)
    movers = []  # (trail line, dot, path distances, path loss changes) per run
    for axis, setting in zip(axes[0], settings):
        for base in ["sam", "adamw"]:
            run = runs.get(f"{base}_{setting}")
            if run is None:
                continue
            update = run["slices"]["update"]
            axis.plot(update["distances"], update["lossChanges"], color=BASE_COLORS[base], linewidth=2, alpha=0.2)
            trail, = axis.plot([], [], color=BASE_COLORS[base], linewidth=2.5,
                               label=f"{BASE_LABELS[base]}: ends at {run['tunedLossChange']:+.3f} nats")
            dot, = axis.plot([], [], "o", color=BASE_COLORS[base], markersize=9, markeredgecolor="white",
                             markeredgewidth=2, zorder=3)
            movers.append((trail, dot, *updatePath(update, GIF_MOVING_FRAMES)))
        axis.axhline(0, color="#999999", linewidth=0.8, zorder=0)
        axis.axvline(0, color="#999999", linewidth=0.8, zorder=0)
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_title(f"{settingLabel(setting)}: base → fine-tuned model", loc="left", fontsize=11)
        axis.set_xlabel("distance moved along the update Δ (weight-space norm)")
        axis.set_ylabel("Δ held-out DCLM loss (nats)")
        axis.legend(fontsize=9, frameon=False, loc="upper left")

    def drawFrame(frame): # trail up to the dot's position; the dot rests at the end during the hold frames
        step = min(frame, GIF_MOVING_FRAMES - 1)
        for trail, dot, distances, lossChanges in movers:
            trail.set_data(distances[: step + 1], lossChanges[: step + 1])
            dot.set_data([distances[step]], [lossChanges[step]])
        return [artist for trail, dot, _, _ in movers for artist in (trail, dot)]

    figure.tight_layout()
    animation = FuncAnimation(figure, drawFrame, frames=GIF_MOVING_FRAMES + GIF_HOLD_FRAMES)
    animation.save(outPath, writer=PillowWriter(fps=GIF_FPS), dpi=GIF_DPI)
    plt.close(figure)
    print(f"saved {outPath}")


runs = json.loads(Path(args.inPath).read_text())["runs"]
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

    rankLabel = settingLabel(setting)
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

saveUpdatePathGif(runs, settings, args.out_gif)
