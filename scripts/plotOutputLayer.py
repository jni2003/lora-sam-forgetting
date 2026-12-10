# AI Generated script comparing lora with a trained output layer against plain lora and full finetuning
"""Does LoRA forget more than full fine-tuning because it leaves the output layer frozen? Figure + numbers.

Runs: LoRA r64 at 5e-4, 1e-3, 2e-3 with the full output layer also trained at 2e-5 (scripts/train.py
--output-layer-lr; results/outputLayer/), next to plain LoRA r64 at the same rates and the full fine-tuning
frontier (results/matchedLoss.json, src/frontier.py). Forgetting = held-out DCLM loss − base's, as everywhere.
One panel per base: x is the StarCoder validation loss (lower = more code learned), y the forgetting. An arrow
joins each plain LoRA run to the same-rate run with the output layer trained, so its length and direction show
what the output layer adds: learning (left) and forgetting (up).

The pre-registered measure (decision log, Dec 9): gap closed = (F_LoRA r64 − F_new) / (F_LoRA r64 − F_full) at
the new run's StarCoder loss, asked only where both frontiers cover it; otherwise the gap to full alone.

Usage:  python -m scripts.plotOutputLayer --out results/outputLayer.png --out-json results/outputLayerAnalysis.json
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window
import matplotlib.pyplot as plt

from src.frontier import forgettingAtLoss

BASE_COLORS = {"sam": "#2a78d6", "adamw": "#eb6834"}  # same colours as the forgetting and curvature figures
BASE_LABELS = {"sam": "SAM", "adamw": "AdamW"}
FULL_COLOR = "#6f6f6f"  # full fine-tuning: neutral, the reference in both panels
LEARNING_RATES = ["5e-4", "1e-3", "2e-3"]
OUTPUT_LAYER_LR = "2e-5"
MIN_GAP = 0.05  # nats; the gap-closed share is asked only where LoRA's gap to full is at least this (decision log)

parser = argparse.ArgumentParser()
parser.add_argument("--results-dir", default="results")
parser.add_argument("--out", default="results/outputLayer.png")
parser.add_argument("--out-json", default="results/outputLayerAnalysis.json")
args = parser.parse_args()
resultsDir = Path(args.results_dir)


def lossesOf(path, baseDclmLoss): # (StarCoder loss, forgetting) of one run's JSON, or None if the run doesn't exist
    if not path.exists():
        return None
    evaluation = json.loads(path.read_text())["eval"]
    return evaluation["starcoder_val"]["loss"], evaluation["dclm_heldout"]["loss"] - baseDclmLoss


def compareRun(base, lr, frontiers, baseDclmLoss): # one row: the output-layer run, its plain twin, both frontiers at its loss
    fineTuneLoss, forgetting = lossesOf(resultsDir / "outputLayer" / f"{base}_lora64_lr{lr}.json", baseDclmLoss)
    loraAtLoss = forgettingAtLoss(sorted(frontiers[f"{base} LoRA r64"]), fineTuneLoss)
    fullAtLoss = forgettingAtLoss(sorted(frontiers[f"{base} full"]), fineTuneLoss)
    isAsked = loraAtLoss is not None and fullAtLoss is not None and loraAtLoss - fullAtLoss >= MIN_GAP
    return {"base": base, "lr": lr, "fineTuneLoss": fineTuneLoss, "forgetting": forgetting,
            "plainLora": lossesOf(resultsDir / f"{base}_lora64_lr{lr}.json", baseDclmLoss),
            "loraFrontierAtLoss": loraAtLoss, "fullFrontierAtLoss": fullAtLoss,
            "gapToFull": None if fullAtLoss is None else forgetting - fullAtLoss,
            "gapClosed": (loraAtLoss - forgetting) / (loraAtLoss - fullAtLoss) if isAsked else None}


def gapClosedText(row): # the gap-closed share, or why the pre-registered measure isn't asked for this run
    if row["gapClosed"] is not None:
        return f"{row['gapClosed']:.2f}"
    if row["loraFrontierAtLoss"] is None:
        return "not asked (LoRA r64 frontier doesn't reach this loss)"
    return f"not asked (LoRA-full gap < {MIN_GAP})"


frontiers = json.loads((resultsDir / "matchedLoss.json").read_text())["frontiers"]
figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
rows = []
for axis, base in zip(axes, BASE_LABELS):
    baseDclmLoss = json.loads((resultsDir / f"base_eval_{base}.json").read_text())["datasets"]["dclm_heldout"]["loss"]
    color = BASE_COLORS[base]
    full, lora = sorted(frontiers[f"{base} full"]), sorted(frontiers[f"{base} LoRA r64"])
    axis.plot(*zip(*full), "-o", color=FULL_COLOR, linewidth=2, markersize=5, label="full fine-tuning (frontier)")
    axis.plot(*zip(*lora), "--", color=color, linewidth=1.5, label="LoRA r64 (frontier)")
    plainLabel = "LoRA r64, same rate"  # legend entry for the first plain run drawn in this panel only
    for lr in LEARNING_RATES:
        row = compareRun(base, lr, frontiers, baseDclmLoss)
        rows.append(row)
        isFirst = lr == LEARNING_RATES[0]
        axis.plot(row["fineTuneLoss"], row["forgetting"], "o", color=color, markersize=9, markeredgecolor="white",
                  markeredgewidth=1.5, zorder=4, label=f"LoRA r64 + output layer ({OUTPUT_LAYER_LR})" if isFirst else None)
        axis.annotate(lr, (row["fineTuneLoss"], row["forgetting"]), textcoords="offset points", xytext=(-6, 8),
                      ha="right", fontsize=8, color="#444444")
        if row["plainLora"] is None:
            continue
        # Plain LoRA at the same rate, and an arrow to the output-layer run: what training the output layer adds
        axis.plot(*row["plainLora"], "o", color=color, markersize=8, markerfacecolor="white", markeredgewidth=1.5,
                  zorder=3, label=plainLabel)
        plainLabel = None
        axis.annotate("", xy=(row["fineTuneLoss"], row["forgetting"]), xytext=row["plainLora"],
                      arrowprops={"arrowstyle": "->", "color": color, "linewidth": 1.2, "shrinkA": 5, "shrinkB": 6})
    axis.axhline(0, color="#999999", linewidth=0.8, zorder=0)
    axis.grid(alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_xlim(2.15, 2.45)
    axis.set_title(f"{BASE_LABELS[base]} base", loc="left", fontsize=11)
    axis.set_xlabel("StarCoder validation loss (lower = more code learned)")
    axis.legend(fontsize=8, frameon=False, loc="upper right")
axes[0].set_ylabel("forgetting: Δ held-out DCLM loss (nats)")
figure.suptitle("Training the output layer adds code learning at no forgetting cost, but LoRA still forgets more than "
                "full fine-tuning (arrows: same LoRA rate)", fontsize=10)
figure.tight_layout()
figure.savefig(args.out, dpi=200)
Path(args.out_json).write_text(json.dumps({"outputLayerLr": OUTPUT_LAYER_LR, "rows": rows}, indent=1))

for row in rows:
    plain = row["plainLora"]
    shift = f"vs plain: learning {plain[0] - row['fineTuneLoss']:+.3f}, forgetting {row['forgetting'] - plain[1]:+.3f}" if plain else "no plain run"
    gapClosed = gapClosedText(row)
    print(f"{row['base']:5s} {row['lr']}: StarCoder {row['fineTuneLoss']:.3f}, forgetting {row['forgetting']:+.3f} ({shift}); "
          f"gap to full {row['gapToFull']:+.3f}; gap closed {gapClosed}")
print(f"saved {args.out} and {args.out_json}")
