# AI generated script to output plot for failed KL experiment
"""Figure: forgetting against output KL on StarCoder for every stable run of one KL analysis, with any DCLM-only runs marked.

Shenfeld, Pari & Agrawal (2025), "RL's Razor": forgetting is predicted by E_{x ~ new task}[KL(π0 ‖ π)], the KL
between the pretrained (π0) and fine-tuned (π) next-token distributions on the new task, whatever the method.
scripts/outputKl.py measured it teacher-forced on 128 StarCoder validation rows (nats per token), and
scripts/analyzeOutputKl.py averaged seeds per (base, method, learning rate) into one analysis file.

Two analyses are plotted:
    - results/outputKlAnalysis.json, the 10M-token runs on the released checkpoints (default);
    - results/repaired/outputKlAnalysis40m.json, the 40M-token runs on the repaired checkpoints (trained further on
      DCLM until its loss stops falling), 976 StarCoder rows. These have no DCLM-only runs: with the leftover
      DCLM loss removed there is nothing for such runs to measure, so the figure draws no band or crosses.

On the released checkpoints the figure shows the two readings of the KL experiment at once:
    - the DCLM-only runs (trained on DCLM, never on code; the offset controls) reach StarCoder KLs inside the range
      of the code fine-tunes, so on these checkpoints KL mixes the DCLM improvement with code learning;
    - at the same KL, LoRA runs sit above full fine-tuning runs, so KL does not put the methods on one curve.

Every plotted run must have ended below its pretrained model's StarCoder loss (the stability rule used throughout);
scripts/outputKl.py measured stable runs only, and an assertion checks that no diverged run slipped in.

Usage:  python -m scripts.plotOutputKl --out results/outputKl.png
        python -m scripts.plotOutputKl --analysis results/repaired/outputKlAnalysis40m.json \
            --base-dir results/long/starcoder_60m_fresh40m_repaired --out results/repaired/outputKl40m.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window
import matplotlib.pyplot as plt

BASES = ["sam", "adamw"]
METHODS = ["full", "LoRA r4", "LoRA r8", "LoRA r16", "LoRA r64"]  # the repaired runs add ranks 4 and 16
BASE_COLORS = {"sam": "#2a78d6", "adamw": "#eb6834"}  # same colours as the forgetting figures
BASE_LABELS = {"sam": "SAM", "adamw": "AdamW"}
# full, r8 and r64 as in results/intruders_vs_forgetting.png
METHOD_MARKERS = {"full": "o", "LoRA r4": "v", "LoRA r8": "s", "LoRA r16": "D", "LoRA r64": "^"}


def finetuningCurves(analysis, baseStarcoderLoss): # {(base, method): [(KL, forgetting)] sorted by KL} over the seed-averaged runs
    curves = {}
    for setting in analysis["settingsAveraged"]:
        base = setting["base"]
        # A method missing from METHODS would be silently left off the figure
        assert setting["method"] in METHODS, f"method {setting['method']!r} has no marker: add it to METHODS and METHOD_MARKERS"
        assert setting["fineTuneLoss"] < baseStarcoderLoss[base], (
            f"diverged run in the KL analysis ({base} {setting['method']} lr {setting['lr']}): "
            "its StarCoder loss ends above the pretrained model's; rerun scripts.outputKl on stable runs only")
        curves.setdefault((base, setting["method"]), []).append((setting["starcoderKl"], setting["forgetting"]))
    return {group: sorted(points) for group, points in curves.items()}


def dclmOnlyPoints(analysis): # {base: [(KL, forgetting)]} for the runs trained on DCLM only (never on code)
    points = {}
    for control in analysis["controls"]:
        points.setdefault(control["base"], []).append((control["starcoderKl"], control["forgetting"]))
    return points


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", default="results/outputKlAnalysis.json", help="scripts/analyzeOutputKl.py output")
    parser.add_argument("--base-dir", default="results", help="where base_eval_<base>.json holds the StarCoder losses")
    parser.add_argument("--out", default="results/outputKl.png")
    args = parser.parse_args()

    analysis = json.loads(Path(args.analysis).read_text())
    baseStarcoderLoss = {base: json.loads((Path(args.base_dir) / f"base_eval_{base}.json").read_text())
                         ["datasets"]["starcoder_val"]["loss"] for base in BASES}
    curves = finetuningCurves(analysis, baseStarcoderLoss)
    controls = dclmOnlyPoints(analysis)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.axhline(0, color="#999999", linewidth=0.8, linestyle=":", zorder=0)  # no forgetting
    # Shade the KL range the DCLM-only runs cover: fine-tunes inside it can't be told apart from offset repair by KL
    controlKls = [kl for points in controls.values() for kl, _ in points]
    if controlKls:  # the repaired analysis has no DCLM-only runs
        ax.axvspan(min(controlKls), max(controlKls), color="#bbbbbb", alpha=0.25, linewidth=0, zorder=0,
                   label="KL range of DCLM-only runs")
    for base in BASES:
        for method in METHODS:
            points = curves.get((base, method), [])
            if not points:
                continue
            kls, forgettings = zip(*points)
            ax.plot(kls, forgettings, color=BASE_COLORS[base], linewidth=1, alpha=0.4,
                    linestyle="-" if method == "full" else "--", zorder=1)  # thin line in KL order, to see each curve
            ax.scatter(kls, forgettings, color=BASE_COLORS[base], marker=METHOD_MARKERS[method], s=50,
                       edgecolor="white", linewidth=1, zorder=2, label=f"{BASE_LABELS[base]}, {method}")
        if base not in controls:
            continue
        kls, forgettings = zip(*controls[base])
        ax.scatter(kls, forgettings, color=BASE_COLORS[base], marker="x", s=45, linewidth=1.5, zorder=2,
                   label=f"{BASE_LABELS[base]}, DCLM only (no code)")
    ax.set_xlabel("output KL on StarCoder, KL(pretrained ‖ fine-tuned) (nats per token)", fontsize=9)
    ax.set_ylabel("forgetting (change in DCLM loss, lower = forgot less)", fontsize=9)
    ax.grid(color="#e5e5e5", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
