# AI generated script plotting Watts et al.'s quadratic prediction against the exacct loss change
"""How well Watts et al.'s quadratic approximation (Eq. 3) predicts the loss change of each fine-tuned model.

Eq. 3: L(θ+Δ) − L(θ) ≈ gᵀΔ + ½ΔᵀHΔ, with g and H of the DCLM loss at the base weights θ and Δ the whole
fine-tuning update. Watts et al. drop gᵀΔ because pretraining ends near a minimum (g ≈ 0).
Two panels, one point per stable StarCoder run, both against the exact change on the same 8 DCLM rows:
    left:  ½ΔᵀHΔ only (Watts et al.'s forgetting estimate)
    right: gᵀΔ + ½ΔᵀHΔ (the full second-order prediction)
Points on the dashed diagonal are predicted exactly. Predictions above the y-range are drawn at the top
edge as open markers labeled with their values (seed reruns share one label), so the overshoot stays visible
without squashing the rest. An inset zooms into the small updates, where the approximation can hold.

Reads results/curvatureUpdate.json (scripts/curvatureAlongUpdate.py). The DCLM-trained controls
(results/curvatureUpdate_dclmChecks.json) are left out: they aren't forgetting runs.

Usage:  python -m scripts.plotQuadraticCheck --out results/quadraticPredicted_vs_exact.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window
import matplotlib.pyplot as plt

BASE_COLORS = {"sam": "#2a78d6", "adamw": "#eb6834"}  # same colours as the forgetting figures
BASE_LABELS = {"sam": "SAM", "adamw": "AdamW"}
METHOD_MARKERS = {"full": "o", "LoRA r8": "s", "LoRA r64": "^"}
X_LIMITS = (-0.3, 1.7)  # every exact change fits (largest +1.53)
Y_LIMIT = 4.6  # predictions above this are clipped to the top edge; only AdamW full 8e-4 (14.7-19.0) exceeds it
OFF_SCALE_MARGIN = 0.15  # where clipped markers sit, just under the top edge
ZOOM_LIMITS = (-0.25, 0.3)  # inset: small updates, roughly LoRA and low-learning-rate full fine-tuning

parser = argparse.ArgumentParser()
parser.add_argument("--results-dir", default="results")
parser.add_argument("--out", default="results/quadraticPredicted_vs_exact.png")
args = parser.parse_args()
resultsDir = Path(args.results_dir)


def methodOf(runName): # "full", "LoRA r8" or "LoRA r64" from a run name like "sam_lora64_lr2e-3_seed1"
    kind = runName.split("_")[1]
    return "full" if kind == "full" else f"LoRA r{kind.removeprefix('lora')}"


def drawPoints(ax, runs, predictionKey, yLimit): # one marker per run; predictions above yLimit drawn hollow at the top edge
    for runName, run in runs.items():
        exact = run["wholeUpdate"]["exactChangeOnRows"]
        predicted = run["wholeUpdate"][predictionKey]
        isOffScale = predicted > yLimit
        color = BASE_COLORS[run["base"]]
        ax.scatter(exact, yLimit - OFF_SCALE_MARGIN if isOffScale else predicted, marker=METHOD_MARKERS[methodOf(runName)],
                   s=42, linewidth=1.2, zorder=2, facecolor="white" if isOffScale else color,
                   edgecolor=color if isOffScale else "white")


def labelOffScale(ax, runs, predictionKey): # one "↑ values" label per setting, so seed reruns don't overprint
    groups = {}
    for runName, run in runs.items():
        if run["wholeUpdate"][predictionKey] > Y_LIMIT:
            setting = runName.split("_seed")[0]
            groups.setdefault(setting, []).append((run["wholeUpdate"]["exactChangeOnRows"], run["wholeUpdate"][predictionKey]))
    for points in groups.values():
        rightmostExact = max(exact for exact, _ in points)
        values = ", ".join(f"{predicted:.1f}" for _, predicted in sorted(points))
        ax.annotate(f"↑ {values}", (rightmostExact, Y_LIMIT - OFF_SCALE_MARGIN), textcoords="offset points",
                    xytext=(7, -3), fontsize=7, color="#444444")


def drawGuides(ax, low, high): # prediction = exact diagonal and the zero lines
    ax.plot((low, high), (low, high), color="#999999", linewidth=0.8, linestyle="--", zorder=0)
    ax.axhline(0, color="#cccccc", linewidth=0.6, zorder=0)
    ax.axvline(0, color="#cccccc", linewidth=0.6, zorder=0)


def drawPanel(ax, runs, predictionKey, title): # full-range scatter plus an inset zoomed into the small updates
    drawGuides(ax, X_LIMITS[0], Y_LIMIT)
    drawPoints(ax, runs, predictionKey, Y_LIMIT)
    labelOffScale(ax, runs, predictionKey)
    ax.set_xlim(X_LIMITS)
    ax.set_ylim(X_LIMITS[0], Y_LIMIT)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("exact change in DCLM loss on the 8 rows", fontsize=8)
    ax.grid(color="#eeeeee", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=7)

    # Inset in the empty lower right: the same points, zoomed to the small updates
    inset = ax.inset_axes([0.52, 0.06, 0.45, 0.45])
    drawGuides(inset, *ZOOM_LIMITS)
    smallRuns = {name: run for name, run in runs.items() if run["wholeUpdate"]["exactChangeOnRows"] < ZOOM_LIMITS[1]}
    drawPoints(inset, smallRuns, predictionKey, float("inf"))
    inset.set_xlim(ZOOM_LIMITS)
    inset.set_ylim(-0.3, 1.0)  # lowest prediction is -0.24; room so its marker isn't cut
    inset.tick_params(labelsize=6)
    inset.set_title("zoom: small updates", fontsize=7)
    inset.grid(color="#eeeeee", linewidth=0.5)
    ax.indicate_inset_zoom(inset, edgecolor="#bbbbbb")


runs = json.loads((resultsDir / "curvatureUpdate.json").read_text())["runs"]
starcoderRuns = {name: run for name, run in runs.items() if "_dclm_" not in name}  # forgetting runs only

fig, (leftAx, rightAx) = plt.subplots(1, 2, figsize=(9, 4.6))
drawPanel(leftAx, starcoderRuns, "halfDHd", "Watts et al. (g = 0):  ½ ΔᵀHΔ")
drawPanel(rightAx, starcoderRuns, "predictedChange", "with the gradient term:  gᵀΔ + ½ ΔᵀHΔ")
leftAx.set_ylabel("predicted change in DCLM loss", fontsize=8)

# One shared legend: colour = base model, marker = method, plus the reading guides
handles = [plt.Line2D([], [], color=color, marker="o", linestyle="", label=BASE_LABELS[base]) for base, color in BASE_COLORS.items()]
handles += [plt.Line2D([], [], color="#666666", marker=marker, linestyle="", label=method) for method, marker in METHOD_MARKERS.items()]
handles += [plt.Line2D([], [], color="#999999", linestyle="--", label="prediction = exact"),
            plt.Line2D([], [], color="#666666", marker="o", markerfacecolor="white", linestyle="", label="above the axis (value shown)")]
fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=7, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 0.97))
fig.savefig(args.out, dpi=200)
print(f"saved {args.out}")

# The numbers behind the plot, largest exact change first
print(f"{'run':28s} {'exact':>8s} {'½ΔᵀHΔ':>8s} {'gᵀΔ+½ΔᵀHΔ':>11s}")
for runName, run in sorted(starcoderRuns.items(), key=lambda item: -item[1]["wholeUpdate"]["exactChangeOnRows"]):
    whole = run["wholeUpdate"]
    print(f"{runName:28s} {whole['exactChangeOnRows']:+8.3f} {whole['halfDHd']:+8.3f} {whole['predictedChange']:+11.3f}")
