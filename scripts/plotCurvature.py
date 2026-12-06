# AI generated script to plot curvature comparisons between SAM and AdamW: base flatness, intruders vs random, whole update
"""Curvature of the pretraining (DCLM) loss at the base weights: SAM vs AdamW, three views in one figure.

κ(d) = dᵀHd / ‖d‖² is Watts et al.'s curvature along a direction d (Eq. 4), H the Hessian at the base weights.
    (a) whole-model flatness of each base: top Hessian eigenvalue (Lanczos) and average curvature
        trace(H) / #weights (Hutchinson), from results/flatness.json;
    (b) κ along intruder directions u vᵀ (Shuttleworth et al. Algorithm 1, ε below) of four fine-tuned runs,
        next to κ along random unit rank-one directions in the same matrices of each base, from
        results/curvature.json: median and interquartile range, every direction as a faint dot;
    (c) the whole fine-tuning update Δ of every stable StarCoder run: its size ‖Δ‖ against κ(Δ),
        from results/curvatureUpdate.json. Forgetting ≈ ½‖Δ‖²κ(Δ) (Eq. 3), so further right and lower
        trade off against each other.
κ axes are logarithmic; the few directions with κ ≤ 0 (none among intruders or random directions)
are left out and counted in the printed summary.

Usage:  python -m scripts.plotCurvature --out results/curvatureComparison.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window
import matplotlib.pyplot as plt
import numpy as np

BASE_COLORS = {"sam": "#2a78d6", "adamw": "#eb6834"}  # same colours as the forgetting figures
BASE_LABELS = {"sam": "SAM", "adamw": "AdamW"}
METHOD_MARKERS = {"full": "o", "LoRA r8": "s", "LoRA r64": "^"}
INTRUDER_EPS = 0.6  # intruder threshold used throughout the report
JITTER_WIDTH = 0.12  # horizontal spread of the per-direction dots in panel (b)

parser = argparse.ArgumentParser()
parser.add_argument("--results-dir", default="results")
parser.add_argument("--out", default="results/curvatureComparison.png")
args = parser.parse_args()
resultsDir = Path(args.results_dir)


def methodOf(runName): # "full", "LoRA r8" or "LoRA r64" from a run name like "sam_lora64_lr2e-3_seed1"
    kind = runName.split("_")[1]
    return "full" if kind == "full" else f"LoRA r{kind.removeprefix('lora')}"


def styleAxis(ax, title): # shared look: light grid, no top/right frame
    ax.set_title(title, fontsize=9)
    ax.grid(color="#eeeeee", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=7)


def drawBaseFlatness(ax, flatness): # panel (a): two metrics, SAM and AdamW side by side, ratio printed above
    metrics = {"top eigenvalue\n(Lanczos)": lambda base: base["topEigenvalues"][0],
               "average curvature\ntrace / #weights": lambda base: base["averageCurvature"]}
    for position, (label, valueOf) in enumerate(metrics.items()):
        values = {name: valueOf(flatness[name]) for name in BASE_COLORS}
        for offset, (name, value) in zip((-0.12, 0.12), values.items()):
            ax.scatter(position + offset, value, color=BASE_COLORS[name], s=60, edgecolor="white", zorder=2)
        ax.annotate(f"{values['adamw'] / values['sam']:.1f}×", (position, max(values.values())), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8, color="#444444")
    ax.set_yscale("log")
    ax.set_xticks(range(len(metrics)), list(metrics), fontsize=7)
    ax.set_xlim(-0.6, len(metrics) - 0.4)
    ax.set_ylim(1e-4, 1e4)
    ax.set_ylabel("curvature of the DCLM loss at the base weights", fontsize=8)
    styleAxis(ax, "(a) base models: how sharp overall")


def positiveKappas(values): # κ > 0 only (log axis); returns the kept values and how many were dropped
    kept = [value for value in values if value > 0]
    return kept, len(values) - len(kept)


def drawDirectionKappas(ax, curvature, rng): # panel (b): random directions vs each run's intruders, per base
    columns = []  # (label, base, κ values)
    for base in BASE_COLORS:
        randomKappas = [kappa for kappas in curvature["randomBaselines"][base].values() for kappa in kappas]
        columns.append((f"{BASE_LABELS[base]}\nrandom", base, randomKappas))
        for runName in sorted(name for name, run in curvature["runs"].items() if run["base"] == base):
            entries = [entry for matrix in curvature["runs"][runName]["matrices"].values() for entry in matrix]
            intruderKappas = [entry["kappa"] for entry in entries if entry["maxSim"] < INTRUDER_EPS]
            setting = runName.split("_", 1)[1].replace("lora64", "r64").replace("_lr", " ")
            columns.append((f"{setting}\nintruders", base, intruderKappas))

    for position, (label, base, values) in enumerate(columns):
        kept, dropped = positiveKappas(values)
        jitter = rng.uniform(-JITTER_WIDTH, JITTER_WIDTH, len(kept))
        ax.scatter(position + jitter, kept, color=BASE_COLORS[base], s=6, alpha=0.25, linewidth=0, zorder=1)
        lower, median, upper = np.percentile(kept, [25, 50, 75])
        ax.plot([position, position], [lower, upper], color="#222222", linewidth=1.5, zorder=2)  # interquartile range
        ax.scatter(position, median, color=BASE_COLORS[base], s=55, edgecolor="#222222", linewidth=1, zorder=3)
        print(f"(b) {label.replace(chr(10), ' '):28s} n {len(values):4d}  median κ {median:.2e}  dropped κ ≤ 0: {dropped}")
    ax.axvline(len(columns) / 2 - 0.5, color="#cccccc", linewidth=0.8)  # SAM columns | AdamW columns
    ax.set_yscale("log")
    ax.set_xticks(range(len(columns)), [label for label, _, _ in columns], fontsize=6.5)
    ax.set_ylabel(f"κ along the direction (intruders: ε = {INTRUDER_EPS})", fontsize=8)
    styleAxis(ax, "(b) along intruders vs random directions")


def drawWholeUpdate(ax, updates): # panel (c): ‖Δ‖ vs κ(Δ) for every stable StarCoder run
    for runName, run in updates.items():
        if "_dclm_" in runName:
            continue  # DCLM-trained controls aren't forgetting runs
        whole = run["wholeUpdate"]
        ax.scatter(whole["updateNorm"], whole["kappa"], color=BASE_COLORS[run["base"]], marker=METHOD_MARKERS[methodOf(runName)],
                   s=40, edgecolor="white", linewidth=0.8, zorder=2)
    ax.set_yscale("log")
    ax.set_xlabel("size of the whole update ‖Δ‖", fontsize=8)
    ax.set_ylabel("κ(Δ) along the whole update", fontsize=8)
    styleAxis(ax, "(c) whole update: how far vs how sharp")


curvature = json.loads((resultsDir / "curvature.json").read_text())
flatness = json.loads((resultsDir / "flatness.json").read_text())["bases"]
updates = json.loads((resultsDir / "curvatureUpdate.json").read_text())["runs"]

fig, (flatAx, directionAx, updateAx) = plt.subplots(1, 3, figsize=(13, 4.4), gridspec_kw={"width_ratios": [0.7, 1.5, 1]})
drawBaseFlatness(flatAx, flatness)
drawDirectionKappas(directionAx, curvature, np.random.default_rng(0))  # fixed seed: same jitter every run
drawWholeUpdate(updateAx, updates)

# One shared legend: colour = base model, marker = method (panel c)
handles = [plt.Line2D([], [], color=color, marker="o", linestyle="", label=BASE_LABELS[base]) for base, color in BASE_COLORS.items()]
handles += [plt.Line2D([], [], color="#666666", marker=marker, linestyle="", label=f"{method} (panel c)") for method, marker in METHOD_MARKERS.items()]
handles += [plt.Line2D([], [], color="#222222", linewidth=1.5, label="median and interquartile range (panel b)")]
fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=7, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(args.out, dpi=200)
print(f"saved {args.out}")
