# AI generated script to generate 3d plot of loss surfaces
"""Plot the 2D DCLM-loss surfaces from scripts/lossSurface.py: one row per LoRA setting, SAM base left, AdamW right.

x runs along the run's intruder directions D, y along a random direction R with the same layout and size, both in
weight-space distance from the base. The height is the curvature part of the loss change,
½[ΔL(a, b) + ΔL(−a, −b)]: the raw surface tilts, because the DCLM gradient at these checkpoints is not zero (the
offset), and the tilt would hide the shape. Point reflection cancels every odd term of the Taylor expansion,
leaving ½ dᵀHd + O(‖d‖⁴) (Watts et al. Eq. 3), and uses only measured grid points, since the grid is symmetric.
A surface rising faster along x than y means the intruders sit in sharper directions than random ones; a lower
surface overall means a flatter base. Both panels of a row share axes and height scale; the black line is the
intruder axis and the dot the fine-tuned model's intruder part (a = 1, b = 0).

Usage:  python -m scripts.plotLossSurface --in-dir results/lossSurface --out results/lossSurface.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window
import matplotlib.pyplot as plt
import numpy as np

BASE_LABELS = {"sam": "SAM", "adamw": "AdamW"}
SETTING_LABELS = {"lora8_lr5e-3": "LoRA r8, lr 5e-3", "lora64_lr2e-3": "LoRA r64, lr 2e-3"}
HEIGHT_COLORMAP = "Purples"  # one hue, light to dark = low to high; avoids the SAM blue and AdamW orange of other figures

parser = argparse.ArgumentParser()
parser.add_argument("--in-dir", default="results/lossSurface", help="scripts/lossSurface.py outputs, <run>.json")
parser.add_argument("--settings", nargs="+", default=["lora8_lr5e-3", "lora64_lr2e-3"],
                    help="run names without the base prefix; one figure row each")
parser.add_argument("--out", default="results/lossSurface.png")
args = parser.parse_args()


def curvatureSurface(run): # (X, Y distances, ½[ΔL(a, b) + ΔL(−a, −b)]) on the run's symmetric grid
    fractions = np.asarray(run["fractions"])
    assert np.allclose(fractions, -fractions[::-1]), "needs a grid symmetric around 0"
    lossChanges = np.asarray(run["lossChanges"])
    evenPart = 0.5 * (lossChanges + lossChanges[::-1, ::-1])  # [::-1, ::-1] maps (a, b) to (−a, −b)
    X, Y = np.meshgrid(fractions * run["intruderSize"], fractions * run["randomSize"], indexing="ij")
    return X, Y, evenPart


rowRuns = [{base: json.loads((Path(args.in_dir) / f"{base}_{setting}.json").read_text()) for base in BASE_LABELS}
           for setting in args.settings]
figure = plt.figure(figsize=(11, 4.8 * len(args.settings)))
for rowIndex, (setting, runs) in enumerate(zip(args.settings, rowRuns)):
    surfaces = {base: curvatureSurface(run) for base, run in runs.items()}
    # Shared axes and height scale within a row, so the two bases compare directly
    extent = max(max(np.abs(X).max(), np.abs(Y).max()) for X, Y, _ in surfaces.values())
    heightLow = min(0.0, min(Z.min() for _, _, Z in surfaces.values()))
    heightHigh = max(Z.max() for _, _, Z in surfaces.values())
    for columnIndex, (base, (X, Y, Z)) in enumerate(surfaces.items()):
        axis = figure.add_subplot(len(args.settings), 2, 2 * rowIndex + columnIndex + 1, projection="3d")
        axis.plot_surface(X, Y, Z, cmap=HEIGHT_COLORMAP, vmin=heightLow, vmax=heightHigh,
                          edgecolor="#6f6f6f", linewidth=0.2, alpha=0.95)
        # Intruder axis (b = 0) and the fine-tuned model's intruder part on it (a = 1)
        center = Z.shape[1] // 2
        atModel = list(runs[base]["fractions"]).index(1.0)
        axis.plot(X[:, center], Y[:, center], Z[:, center], color="black", linewidth=1.4, zorder=10)
        axis.scatter([X[atModel, center]], [0], [Z[atModel, center]], color="black", s=25, zorder=11)
        axis.set_xlim(-extent, extent)
        axis.set_ylim(-extent, extent)
        axis.set_zlim(heightLow, heightHigh)
        axis.view_init(elev=28, azim=-55)
        axis.set_box_aspect((1, 1, 0.75), zoom=0.88)  # shrink a little so the height label isn't cut off
        axis.set_xlabel("along intruders D")
        axis.set_ylabel("random direction R")
        axis.set_zlabel("curvature part (nats)")
        axis.set_title(f"{BASE_LABELS[base]} base · {SETTING_LABELS.get(setting, setting)}: "
                       f"{runs[base]['numIntruders']} intruders", fontsize=11)

figure.suptitle("Held-out DCLM loss around each base, ½[ΔL(d) + ΔL(−d)], in the plane of the intruders and a random direction",
                fontsize=11)
figure.tight_layout()
figure.savefig(args.out, dpi=200, bbox_inches="tight", pad_inches=0.35)  # padding: tight bounds miss 3D axis labels
print(f"saved {args.out}")
