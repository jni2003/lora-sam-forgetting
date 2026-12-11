# AI generated script to polot forgetting across finetuning lengths
"""Forgetting vs. fine-tuning loss for SAM and AdamW full fine-tuning at three fine-tuning lengths (60M, StarCoder).

Watts et al. (2026) fine-tune for min(dataset, 10M) tokens and compare SAM and AdamW at matched fine-tuning loss
(their Figure 2). This figure asks whether SAM's advantage changes when the same 60M bases fine-tune on more unique
StarCoder tokens: 10M (results/), 40M and 100M (results/long/starcoder_60m_fresh{40m,100m}/, built by
scripts/make_starcoder.py from the same source file, so each longer set extends the shorter one).

Left panel: the three lengths of unique data. Colour = base, marker = length; each (base, length) is one
learning-rate sweep joined in order of learning rate. Read it at a fixed x (matched StarCoder loss): the lower
curve forgets less for the same learning. Longer runs reach lower StarCoder loss, so lengths overlap only in part.
Right panel: the repetition control at 40M tokens, 10M tokens seen 4 times (results/long/starcoder_60m_x4/) against
40M unique tokens. Repeated data learns far less and forgets more (the model memorises its training set), which is
why the length result uses unique data (decision log, 2026-12-10).

Each point is one (base, lr), seeds averaged. Diverged runs (StarCoder loss above the base's) and LoRA runs are
left out: the length result is about full fine-tuning. Forgetting = held-out DCLM loss minus the base model's,
with base losses read from --base-dir for every folder (all folders fine-tune the same two 60M bases).

Usage:  python -m scripts.plotForgettingByLength --out results/long/forgettingByLength.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window
import matplotlib.pyplot as plt

BASES = ("sam", "adamw")
BASE_COLORS = {"sam": "#2a78d6", "adamw": "#eb6834"}  # SAM blue, AdamW orange, as in scripts/plot_forgetting.py
BASE_NAMES = {"sam": "SAM", "adamw": "AdamW"}
UNIQUE_LENGTHS = [  # (label, folder, marker): left panel
    ("10M tokens", "results", "o"),
    ("40M tokens", "results/long/starcoder_60m_fresh40m", "s"),
    ("100M tokens", "results/long/starcoder_60m_fresh100m", "D"),
]
REPETITION_CONTROL = [  # (label, folder, marker): right panel, same token count, repeated vs unique
    ("40M unique", "results/long/starcoder_60m_fresh40m", "s"),
    ("10M × 4 epochs", "results/long/starcoder_60m_x4", "v"),
]


def loadFullFineTuningSweep(folder, baseEvals): # {(base, lr): (fineTuneLoss, forgetting)}, seeds averaged; stable StarCoder full FT runs only
    seedsByRun = {}
    for path in sorted(Path(folder).glob("*.json")):  # not recursive: results/ must not pick up results/long/
        run = json.loads(path.read_text())
        if "trainLosses" not in run or "starcoder" not in run["args"]["train_data"]:
            continue  # base evals, analysis outputs and DCLM-trained controls
        if run["args"]["lora_rank"] is not None:
            continue
        base = path.stem.split("_")[0]
        fineTuneLoss = run["eval"]["starcoder_val"]["loss"]
        if fineTuneLoss > baseEvals[base]["starcoder_val"]["loss"]:
            continue  # diverged: worse on StarCoder than before fine-tuning
        forgetting = run["eval"]["dclm_heldout"]["loss"] - baseEvals[base]["dclm_heldout"]["loss"]
        seedsByRun.setdefault((base, run["args"]["lr"]), []).append((fineTuneLoss, forgetting))
    return {key: (sum(seed[0] for seed in seeds) / len(seeds), sum(seed[1] for seed in seeds) / len(seeds))
            for key, seeds in seedsByRun.items()}


def drawSweeps(ax, lengths, baseEvals, title): # one line per (base, length), joined in order of learning rate; prints the points
    print(f"\n{title}")
    ax.axhline(0, color="#999999", linewidth=0.8, linestyle=":", zorder=0)  # forgetting = 0: no change from the base
    for label, folder, marker in lengths:
        sweep = loadFullFineTuningSweep(folder, baseEvals)
        for base in BASES:
            points = sorted((lr, *values) for (runBase, lr), values in sweep.items() if runBase == base)
            if not points:
                continue  # a length whose runs haven't finished yet
            ax.plot([point[1] for point in points], [point[2] for point in points], color=BASE_COLORS[base],
                    marker=marker, linewidth=1.8, markersize=6, markeredgecolor="white", markeredgewidth=1,
                    label=f"{BASE_NAMES[base]}, {label}")
            for lr, fineTuneLoss, forgetting in points:
                print(f"  {label:15s} {base:5s} lr {lr:<7g} ft {fineTuneLoss:.3f}  forgetting {forgetting:+.3f}")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("fine-tuning loss (StarCoder val, lower = learned more)", fontsize=9)
    ax.grid(color="#e5e5e5", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default="results", help="where base_eval_<base>.json for the 60M bases lives")
    # No default: a default output path once overwrote results/matchedLoss.json
    parser.add_argument("--out", required=True, help="figure to write, e.g. results/long/forgettingByLength.png")
    args = parser.parse_args()
    baseEvals = {base: json.loads((Path(args.base_dir) / f"base_eval_{base}.json").read_text())["datasets"] for base in BASES}

    fig, (axLengths, axRepetition) = plt.subplots(1, 2, figsize=(11, 4.5))
    drawSweeps(axLengths, UNIQUE_LENGTHS, baseEvals, "Full fine-tuning, unique tokens")
    drawSweeps(axRepetition, REPETITION_CONTROL, baseEvals, "40M tokens: unique vs. repeated")
    axLengths.set_ylabel("forgetting (change in DCLM loss, lower = forgot less)", fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"saved {args.out}")
