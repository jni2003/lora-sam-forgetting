# AI generated script to plot SAM's forgetting gap vs adamw's forgetting
"""SAM's forgetting advantage against how much AdamW forgets, for every loss-matched same-rate SAM/AdamW pair.

Watts et al. (2026) compare SAM and AdamW at matched fine-tuning loss. Across our model sizes (60M, 150M),
fine-tuning lengths (10M, 40M, 100M, 140M unique StarCoder tokens) and LoRA ranks (8 to 128) the size of SAM's
advantage varies a lot, so this figure asks what it tracks. Each point is one same-rate pair: x = AdamW's
forgetting (held-out DCLM loss minus its base's), y = AdamW's forgetting minus SAM's (positive = SAM forgot less).
Only pairs whose StarCoder losses are within 0.025 of each other appear (the fingerprint's own loss match,
`isLossMatched`), so neither run looks better by learning less. These are measured runs, with no interpolation
along a frontier.

Input: the `scripts/fingerprintSamVsAdamw.py` outputs, which already list every same-rate pair (`pairs`) and every
seed-averaged run (`runs`). The fingerprints of the longer runs were made in a folder that also held the 10M full FT
2e-5 run, the reference for their damage profile; that borrowed run is a 10M result, so it's dropped there.
Descriptive and post hoc: the figure was planned after the length results were seen.

Usage:  python -m scripts.plotGapVsForgetting --out results/long/gapVsForgetting.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window
import matplotlib.pyplot as plt

DAMAGE_REFERENCE_LR = 2e-5  # full FT rate scripts/fingerprintSamVsAdamw.py subtracts to build the damage profile
SIZE_COLORS = {"60M": "#3a3a8c", "150M": "#c0398a"}  # pairs, not bases, so not the SAM-blue / AdamW-orange pair
RANK_SWEEP_METHODS = ("LoRA r16", "LoRA r32", "LoRA r128")
RANK_SWEEP_40M_METHODS = ("LoRA r8", "LoRA r16", "LoRA r128")
# (size, length label, marker, fingerprint JSON, holds the borrowed 10M 2e-5 reference run, methods shown or None for all).
# Each rank-sweep fingerprint also holds the full FT runs of its length (its profiles must equal that length's), and
# those pairs are already plotted from that length's own source, so only its extra ranks are shown.
SOURCES = [
    ("60M", "10M tokens", "o", "results/fingerprintSamVsAdamw.json", False, None),
    ("60M", "10M tokens, LoRA r16 / r32 / r128", "^", "results/long/starcoder_60m_rank10m/fingerprintSamVsAdamw.json",
     False, RANK_SWEEP_METHODS),
    ("60M", "40M tokens", "s", "results/long/starcoder_60m_fresh40m/fingerprintSamVsAdamw.json", True, None),
    ("60M", "40M tokens, LoRA r8 / r16 / r128", "v", "results/long/starcoder_60m_rank40m/fingerprintSamVsAdamw.json",
     True, RANK_SWEEP_40M_METHODS),
    ("60M", "40M tokens, disjoint slice", "X", "results/long/starcoder_60m_slice40m/fingerprintSamVsAdamw.json", True, None),
    ("60M", "100M tokens", "D", "results/long/starcoder_60m_fresh100m/fingerprintSamVsAdamw.json", True, None),
    ("60M", "140M tokens", "P", "results/long/starcoder_60m_fresh140m/fingerprintSamVsAdamw.json", True, None),
    ("150M", "10M tokens", "o", "results/150m/fingerprintSamVsAdamw.json", False, None),
    ("150M", "40M tokens", "s", "results/long/starcoder_150m_fresh40m/fingerprintSamVsAdamw.json", True, None),
    ("150M", "100M tokens", "D", "results/long/starcoder_150m_fresh100m/fingerprintSamVsAdamw.json", True, None),
]


def loadLossMatchedPairs(path, hasBorrowedReferenceRun): # [(method, lr, adamwForgetting, gap, verdict)] for the loss-matched pairs of one fingerprint JSON
    fingerprint = json.loads(Path(path).read_text())
    adamwForgetting = {(run["method"], run["lr"]): run["forgetting"] for run in fingerprint["runs"] if run["base"] == "adamw"}
    pairs = []
    for pair in fingerprint["pairs"]:
        if not pair["isLossMatched"]:
            continue
        if hasBorrowedReferenceRun and pair["method"] == "full" and pair["lr"] == DAMAGE_REFERENCE_LR:
            continue  # the 10M reference run copied in for the damage profile, not a run at this length
        pairs.append((pair["method"], pair["lr"], adamwForgetting[(pair["method"], pair["lr"])], pair["gap"], pair["verdict"]))
    return pairs


def drawPairs(ax): # one marker per pair: colour = model size, marker = length, hollow = LoRA; prints the points
    ax.axhline(0, color="#999999", linewidth=0.8, linestyle=":", zorder=0)  # no difference between the bases
    ax.axvline(0, color="#999999", linewidth=0.8, linestyle=":", zorder=0)  # right of it AdamW forgets (damage side)
    for size, length, marker, path, hasBorrowedReferenceRun, methodsShown in SOURCES:
        for method, lr, adamwForgetting, gap, _ in loadLossMatchedPairs(path, hasBorrowedReferenceRun):
            if methodsShown is not None and method not in methodsShown:
                continue
            isFull = method == "full"
            ax.scatter(adamwForgetting, gap, marker=marker, s=46, linewidths=1.3, edgecolors=SIZE_COLORS[size],
                       facecolors=SIZE_COLORS[size] if isFull else "white", zorder=3)
            print(f"  {size:4s} {length:27s} {method:8s} lr {lr:<7g} AdamW forgetting {adamwForgetting:+.3f}  gap {gap:+.3f}")
    # Legend built by hand: one entry per size, length and method, instead of one per (size, length, method) combination
    handles = [plt.Line2D([], [], linestyle="", marker="o", color=color, label=size) for size, color in SIZE_COLORS.items()]
    lengthMarkers = {length: marker for _, length, marker, _, _, _ in SOURCES}
    handles += [plt.Line2D([], [], linestyle="", marker=marker, color="#555555", label=length)
                for length, marker in lengthMarkers.items()]
    handles += [plt.Line2D([], [], linestyle="", marker="o", color="#555555", label="full fine-tuning"),
                plt.Line2D([], [], linestyle="", marker="o", markerfacecolor="white", color="#555555", label="LoRA")]
    ax.legend(handles=handles, fontsize=7.5, frameon=False, loc="upper left")
    ax.set_xlabel("AdamW forgetting (change in DCLM loss)", fontsize=9)
    ax.set_ylabel("AdamW minus SAM forgetting (positive = SAM forgot less)", fontsize=9)
    ax.set_title("SAM's advantage vs. how much AdamW forgets (same-rate, loss-matched pairs)", fontsize=10)
    ax.grid(color="#e5e5e5", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # No default: a default output path once overwrote results/matchedLoss.json
    parser.add_argument("--out", required=True, help="figure to write, e.g. results/long/gapVsForgetting.png")
    args = parser.parse_args()
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    drawPairs(ax)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"saved {args.out}")
