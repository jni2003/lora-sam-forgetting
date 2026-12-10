# AI generated script to generate 3d plot of loss surfaces
"""Plot the 2D DCLM-loss surfaces from scripts/lossSurface.py two ways: a 3D surface and a contour map (top view).

One row per LoRA setting, SAM base left, AdamW right. x runs along the run's intruder directions D, y along a
random direction R with the same layout and size, both in weight-space distance from the base. The height is the
curvature part of the loss change, ½[ΔL(a, b) + ΔL(−a, −b)]: the raw surface tilts, because the DCLM gradient at
these checkpoints is not zero (the offset), and the tilt would hide the shape. Point reflection cancels every odd
term of the Taylor expansion, leaving ½ dᵀHd + O(‖d‖⁴) (Watts et al. Eq. 3), and uses only measured grid points,
since the grid is symmetric. Both panels of a row share axes and heights; the black line is the intruder axis and
the dot the fine-tuned model's intruder part (a = 1, b = 0).
Reading them: a bowl rising faster along x than y (contours squashed along x) means the intruders sit in sharper
directions than random ones; a lower bowl (fewer, wider-spaced contours) means a flatter base. The contour map is
the one to read numbers from: the 3D view's perspective distorts steepness.

Also an animated GIF of the 3D figure turning one full circle (for the web write-up), so the bowls' shapes show
from every side rather than from one fixed angle.

Usage:  python -m scripts.plotLossSurface --in-dir results/lossSurface
Writes results/lossSurface.png (3D), results/lossSurfaceContour.png (contours), results/lossSurface.gif (rotating 3D).
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

BASE_LABELS = {"sam": "SAM", "adamw": "AdamW"}
SETTING_LABELS = {"lora8_lr5e-3": "LoRA r8, lr 5e-3", "lora64_lr2e-3": "LoRA r64, lr 2e-3"}
HEIGHT_COLORMAP = "Purples"  # one hue, light to dark = low to high; avoids the SAM blue and AdamW orange of other figures
NUM_CONTOUR_LEVELS = 12  # shared by both bases in a row, so equal levels mean equal loss
VIEW_ELEVATION, VIEW_AZIMUTH = 28, -55  # degrees; the still 3D figure's angle and the GIF's starting angle
GIF_FRAMES = 60  # one full turn in 6° steps
GIF_FPS = 12  # 5 s per turn
GIF_DPI = 70  # keeps the four-panel GIF a few MB for the web page
TITLE = "Held-out DCLM loss around each base, ½[ΔL(d) + ΔL(−d)], in the plane of the intruders and a random direction"

parser = argparse.ArgumentParser()
parser.add_argument("--in-dir", default="results/lossSurface", help="scripts/lossSurface.py outputs, <run>.json")
parser.add_argument("--settings", nargs="+", default=["lora8_lr5e-3", "lora64_lr2e-3"],
                    help="run names without the base prefix; one figure row each")
parser.add_argument("--out", default="results/lossSurface.png", help="3D surface figure")
parser.add_argument("--out-contour", default="results/lossSurfaceContour.png", help="contour-map figure")
parser.add_argument("--out-gif", default="results/lossSurface.gif", help="the 3D figure turning one full circle")
args = parser.parse_args()


def curvatureSurface(run): # (X, Y distances, ½[ΔL(a, b) + ΔL(−a, −b)]) on the run's symmetric grid
    fractions = np.asarray(run["fractions"])
    assert np.allclose(fractions, -fractions[::-1]), "needs a grid symmetric around 0"
    lossChanges = np.asarray(run["lossChanges"])
    evenPart = 0.5 * (lossChanges + lossChanges[::-1, ::-1])  # [::-1, ::-1] maps (a, b) to (−a, −b)
    X, Y = np.meshgrid(fractions * run["intruderSize"], fractions * run["randomSize"], indexing="ij")
    return X, Y, evenPart


def rowLimits(surfaces): # (half-width of the x/y axes, lowest height, highest height) shared by a row's panels
    extent = max(max(np.abs(X).max(), np.abs(Y).max()) for X, Y, _ in surfaces.values())
    heightLow = min(0.0, min(Z.min() for _, _, Z in surfaces.values()))
    heightHigh = max(Z.max() for _, _, Z in surfaces.values())
    return extent, heightLow, heightHigh


def panelTitle(base, setting, run, Z): # e.g. "SAM base · LoRA r8, lr 5e-3: 181 intruders, 0.112 nats at the dot"
    # The dot's height (the intruder part's own curvature cost) is printed because on a shared scale a
    # flat panel shows almost no contours, which would otherwise read as missing data
    dotHeight = Z[list(run["fractions"]).index(1.0), Z.shape[1] // 2]
    return (f"{BASE_LABELS[base]} base · {SETTING_LABELS.get(setting, setting)}:\n"
            f"{run['numIntruders']} intruders, {dotHeight:.3f} nats at the dot")


def drawSurfacePanel(axis, X, Y, Z, run, limits): # 3D surface with the intruder axis and the fine-tuned model's point
    extent, heightLow, heightHigh = limits
    axis.plot_surface(X, Y, Z, cmap=HEIGHT_COLORMAP, vmin=heightLow, vmax=heightHigh,
                      edgecolor="#6f6f6f", linewidth=0.2, alpha=0.95)
    center = Z.shape[1] // 2
    atModel = list(run["fractions"]).index(1.0)
    axis.plot(X[:, center], Y[:, center], Z[:, center], color="black", linewidth=1.4, zorder=10)
    axis.scatter([X[atModel, center]], [0], [Z[atModel, center]], color="black", s=25, zorder=11)
    axis.set_xlim(-extent, extent)
    axis.set_ylim(-extent, extent)
    axis.set_zlim(heightLow, heightHigh)
    axis.view_init(elev=VIEW_ELEVATION, azim=VIEW_AZIMUTH)
    axis.set_box_aspect((1, 1, 0.75), zoom=0.88)  # shrink a little so the height label isn't cut off
    axis.set_xlabel("along intruders D")
    axis.set_ylabel("random direction R")
    axis.set_zlabel("curvature part (nats)")


def drawContourPanel(axis, X, Y, Z, run, levels, extent): # filled contours at shared levels, intruder axis and model point
    filled = axis.contourf(X, Y, Z, levels=levels, cmap=HEIGHT_COLORMAP)
    axis.contour(X, Y, Z, levels=levels, colors="#6f6f6f", linewidths=0.4)
    axis.axhline(0, color="black", linewidth=1.0)
    axis.plot([run["intruderSize"]], [0], "o", color="black", markersize=5)
    axis.set_xlim(-extent, extent)
    axis.set_ylim(-extent, extent)
    axis.set_aspect("equal")  # equal distances look equal, so ring shapes compare directions honestly
    axis.set_xlabel("along intruders D (weight-space distance)")
    axis.set_ylabel("random direction R")
    return filled


rowRuns = [{base: json.loads((Path(args.in_dir) / f"{base}_{setting}.json").read_text()) for base in BASE_LABELS}
           for setting in args.settings]
rowSurfaces = [{base: curvatureSurface(run) for base, run in runs.items()} for runs in rowRuns]

# Figure 1: 3D surfaces, also saved turning as a GIF
figure = plt.figure(figsize=(11, 4.8 * len(args.settings)))
surfaceAxes = []
for rowIndex, (setting, runs, surfaces) in enumerate(zip(args.settings, rowRuns, rowSurfaces)):
    limits = rowLimits(surfaces)
    for columnIndex, (base, (X, Y, Z)) in enumerate(surfaces.items()):
        axis = figure.add_subplot(len(args.settings), 2, 2 * rowIndex + columnIndex + 1, projection="3d")
        drawSurfacePanel(axis, X, Y, Z, runs[base], limits)
        surfaceAxes.append(axis)
        axis.set_title(panelTitle(base, setting, runs[base], Z), fontsize=11)
figure.suptitle(TITLE, fontsize=11)
figure.tight_layout()
figure.savefig(args.out, dpi=200, bbox_inches="tight", pad_inches=0.35)  # padding: tight bounds miss 3D axis labels
print(f"saved {args.out}")
rotation = FuncAnimation(figure, lambda frame: [axis.view_init(elev=VIEW_ELEVATION, azim=VIEW_AZIMUTH + 360 * frame / GIF_FRAMES)
                                                for axis in surfaceAxes], frames=GIF_FRAMES)
rotation.save(args.out_gif, writer=PillowWriter(fps=GIF_FPS), dpi=GIF_DPI)
plt.close(figure)
print(f"saved {args.out_gif}")

# Figure 2: contour maps, one colour bar per row
figure, axes = plt.subplots(len(args.settings), 2, figsize=(11, 5 * len(args.settings)), squeeze=False)
for rowIndex, (setting, runs, surfaces) in enumerate(zip(args.settings, rowRuns, rowSurfaces)):
    extent, heightLow, heightHigh = rowLimits(surfaces)
    levels = np.linspace(heightLow, heightHigh, NUM_CONTOUR_LEVELS + 1)
    for columnIndex, (base, (X, Y, Z)) in enumerate(surfaces.items()):
        filled = drawContourPanel(axes[rowIndex, columnIndex], X, Y, Z, runs[base], levels, extent)
        axes[rowIndex, columnIndex].set_title(panelTitle(base, setting, runs[base], Z), fontsize=11)
    figure.colorbar(filled, ax=axes[rowIndex, :], label="curvature part (nats)", shrink=0.9, format="%.3f")
figure.suptitle(TITLE, fontsize=11)
figure.savefig(args.out_contour, dpi=200, bbox_inches="tight")
print(f"saved {args.out_contour}")
