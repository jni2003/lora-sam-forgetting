# AI generated script to plot where the checkpoint offset lives by weight group
"""Where the released checkpoints' ~0.3-nat offset lives: change in held-out DCLM loss when one weight group of a
constant-learning-rate DCLM run is copied back into its pretrained model.

Background: fine-tuning at low learning rates lowers held-out DCLM loss ("negative forgetting"). To see whether this
is a learning-rate cooldown, each pretrained model was trained further on DCLM at a constant rate: 3e-5 (the
checkpoints' final pretraining rate, so no extra decay) and 3e-6 (much lower). Both rates give about the same drop,
so it isn't a cooldown. scripts/localizeRepair.py then copied each weight group of those runs alone into the
pretrained model and measured the loss change (results/localizeRepair.json). One panel per rate; bars per group,
SAM and AdamW side by side; the attention/MLP tick label gives the relative size of that group's weight change.

Usage:  python -m scripts.plotOffsetLocation --out results/offsetLocation.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window
import matplotlib.pyplot as plt

BASE_COLORS = {"sam": "#2a78d6", "adamw": "#eb6834"}  # same colours as the forgetting figures
BASE_LABELS = {"sam": "SAM", "adamw": "AdamW"}
GROUP_LABELS = {"all": "all weights", "attentionAndMlp": "attention/MLP", "embeddings": "embeddings",
                "outputLayer": "output layer", "norms": "norms"}
LEARNING_RATES = ["3e-5", "3e-6"]  # as spelled in the run names, e.g. sam_constant_dclm_lr3e-6
EVAL_SET = "dclm_heldout"
BAR_WIDTH = 0.38


def groupChanges(localize, base, learningRate): # {group: change in held-out DCLM loss} for one constant-lr run, "all" = whole run
    run = localize["runs"][f"{base}_constant_dclm_lr{learningRate}"]
    assert run["base"] == base, f"run {base}_constant_dclm_lr{learningRate} was trained from {run['base']}"
    changes = {"all": run["fullChange"][EVAL_SET]}
    for group in GROUP_LABELS:
        if group != "all":
            changes[group] = run["groups"][group]["change"][EVAL_SET]
    return changes


def attentionMlpWeightChange(localize, base, learningRate): # ‖ΔW‖ / ‖W‖ of the attention/MLP matrices in that run
    return localize["runs"][f"{base}_constant_dclm_lr{learningRate}"]["groups"]["attentionAndMlp"]["relativeWeightChange"]


def drawPanel(ax, localize, learningRate): # one learning rate: bars per weight group, SAM and AdamW side by side
    groups = list(GROUP_LABELS)
    for offset, base in zip((-BAR_WIDTH / 2, BAR_WIDTH / 2), BASE_COLORS):
        changes = groupChanges(localize, base, learningRate)
        positions = [index + offset for index in range(len(groups))]
        ax.bar(positions, [changes[group] for group in groups], BAR_WIDTH, color=BASE_COLORS[base], label=BASE_LABELS[base])
    # the attention/MLP tick says how much those weights moved: the whole drop needs only a small change
    weightChanges = ", ".join(f"{BASE_LABELS[base]} {100 * attentionMlpWeightChange(localize, base, learningRate):.1f}%"
                              for base in BASE_COLORS)
    tickLabels = {**GROUP_LABELS, "attentionAndMlp": f"attention/MLP\n(weights moved\n{weightChanges})"}
    ax.axhline(0, color="#999999", linewidth=0.8)
    ax.set_xticks(range(len(groups)), [tickLabels[group] for group in groups], fontsize=7)
    ax.set_title(f"constant learning rate {learningRate}", fontsize=9)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=7)


def main(): # draws both panels and prints the plotted values so they can be checked against the JSON
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results", help="holds localizeRepair.json")
    parser.add_argument("--out", default="results/offsetLocation.png")
    args = parser.parse_args()
    localize = json.loads((Path(args.results_dir) / "localizeRepair.json").read_text())

    figure, axes = plt.subplots(1, len(LEARNING_RATES), figsize=(9, 3.4), sharey=True)
    for ax, learningRate in zip(axes, LEARNING_RATES):
        drawPanel(ax, localize, learningRate)
        for base in BASE_COLORS:
            changes = groupChanges(localize, base, learningRate)
            print(f"lr {learningRate} {base}: " + ", ".join(f"{group} {change:+.3f}" for group, change in changes.items()))
    axes[0].set_ylabel("change in held-out DCLM loss (nats)", fontsize=8)
    axes[0].legend(fontsize=7, frameon=False, loc="lower right")
    rows = localize["settings"]["rows"]
    figure.suptitle(f"Copying one weight group from further DCLM training back into each pretrained model ({rows} DCLM rows)",
                    fontsize=9)
    figure.tight_layout()
    figure.savefig(args.out, dpi=200)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
