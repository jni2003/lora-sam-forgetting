#AI Generated script to plot intruder count vs forgetting
"""Plot intruder count or strength vs. forgetting: one point per fine-tuning run.

x = one intruder measure at threshold eps (--measure):
    count:             number of intruders (out of matrices × k checked vectors: 560 at 60M, 840 at 150M)
    sigmaSquared:      Σσ² over intruders (fine-tuned weight's strength along them)
    updateNormSquared: Σ‖uᵀΔW‖² over intruders = ‖ΔW projected onto the intruders‖², the size that enters
                       Watts et al.'s Eq. 3 share ½‖uᵀΔW‖²κ (needs intruders.json with "updateNorms")
y = forgetting (run's DCLM loss minus its base model's DCLM loss)
Colour = base model, marker = method. Shows whether intruder count tracks forgetting
within a method, and whether it does across methods.

Reads results/intruders.json (scripts/countIntruders.py) and the per-run results JSONs.
Skips diverged runs and controls (same rules as scripts/plot_forgetting.py); seed reruns are averaged.

Usage:  python -m scripts.plotIntruders --eps 0.6 --out results/intruders_vs_forgetting.png
        python -m scripts.plotIntruders --eps 0.6 --measure updateNormSquared --out results/intruderStrength_vs_forgetting.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--results-dir", default="results")
parser.add_argument("--eps", type=float, default=0.6, help="intruder threshold")
parser.add_argument("--measure", default="count", choices=["count", "sigmaSquared", "updateNormSquared"])
parser.add_argument("--out", default="results/intruders_vs_forgetting.png")
args = parser.parse_args()

# How much each intruder adds to the x value, from its saved (σ, ‖uᵀΔW‖)
CONTRIBUTION = {"count": lambda sigma, updateNorm: 1,
                "sigmaSquared": lambda sigma, updateNorm: sigma ** 2,
                "updateNormSquared": lambda sigma, updateNorm: updateNorm ** 2}
AXIS_LABELS = {"count": "intruder dimensions (of {checked}, ε = {eps})",
               "sigmaSquared": "Σσ² over intruders (ε = {eps})",
               "updateNormSquared": "‖ΔW projected onto intruders‖² (ε = {eps})"}
resultsDir = Path(args.results_dir)

intruderRuns = json.loads((resultsDir / "intruders.json").read_text())["runs"]
# Vectors checked per run (matrices × k), the same for every run of one model size: 560 at 60M, 840 at 150M
checkedVectors = sum(len(matrix["maxSims"]) for matrix in next(iter(intruderRuns.values()))["matrices"].values())
baseEval = {base: json.loads((resultsDir / f"base_eval_{base}.json").read_text())["datasets"] for base in ["sam", "adamw"]}

# Collect (base, method, lr) -> list of (intruder measure, forgetting), one entry per seed
runs = {}
for runName, intruderData in intruderRuns.items():
    run = json.loads((resultsDir / f"{runName}.json").read_text())
    if "starcoder" not in run["args"]["train_data"]:
        continue  # DCLM control, not a StarCoder run
    base = intruderData["base"]
    if run["eval"]["starcoder_val"]["loss"] > baseEval[base]["starcoder_val"]["loss"]:
        continue  # diverged
    rank = run["args"]["lora_rank"]
    method = "full" if rank is None else f"LoRA r{rank}"
    if args.measure == "updateNormSquared" and "updateNorms" not in next(iter(intruderData["matrices"].values())):
        raise SystemExit(f"{runName} has no updateNorms: rerun scripts.countIntruders first")
    contribution = CONTRIBUTION[args.measure]
    # Intruders are orthonormal within a matrix and matrices are separate, so squared norms add up exactly
    intruders = sum(contribution(sigma, updateNorm)
                    for matrix in intruderData["matrices"].values()
                    for maxSim, sigma, updateNorm in zip(matrix["maxSims"], matrix["sigmas"],
                                                         matrix.get("updateNorms", [None] * len(matrix["sigmas"])))  # None: older file, unused unless updateNormSquared
                    if maxSim < args.eps)
    forgetting = run["eval"]["dclm_heldout"]["loss"] - baseEval[base]["dclm_heldout"]["loss"]
    runs.setdefault((base, method, run["args"]["lr"]), []).append((intruders, forgetting))

# Average seed reruns into one point
points = [(base, method, lr, sum(r[0] for r in rs) / len(rs), sum(r[1] for r in rs) / len(rs))
          for (base, method, lr), rs in runs.items()]

baseColors = {"sam": "#2a78d6", "adamw": "#eb6834"}  # same colours as the forgetting figure
methodMarkers = {"full": "o", "LoRA r8": "s", "LoRA r64": "^"}

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.axhline(0, color="#999999", linewidth=0.8, linestyle=":", zorder=0)  # no forgetting
for base in ["sam", "adamw"]:
    for method in ["full", "LoRA r8", "LoRA r64"]:
        group = sorted((p for p in points if p[0] == base and p[1] == method), key=lambda p: p[2])
        if not group:
            continue  # e.g. no LoRA r8 at 150M: an empty group would still add a legend entry
        ax.plot([p[3] for p in group], [p[4] for p in group], color=baseColors[base], linewidth=1,
                alpha=0.4, linestyle="-" if method == "full" else "--", zorder=1)  # thin line in lr order, to see each curve
        ax.scatter([p[3] for p in group], [p[4] for p in group], color=baseColors[base], marker=methodMarkers[method],
                   s=50, edgecolor="white", linewidth=1, label=f"{'SAM' if base == 'sam' else 'AdamW'}, {method}")
ax.set_xlabel(AXIS_LABELS[args.measure].format(eps=args.eps, checked=checkedVectors), fontsize=9)
ax.set_ylabel("forgetting (change in DCLM loss, lower = forgot less)", fontsize=9)
ax.grid(color="#e5e5e5", linewidth=0.6)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(args.out, dpi=200)
print(f"saved {args.out}")

for p in sorted(points):
    print(f"{p[0]:6} {p[1]:9} {p[2]:>8.1e} {args.measure} {p[3]:8.1f}  forgetting {p[4]:+.3f}")
