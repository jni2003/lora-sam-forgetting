# AI generated script to convert intruder removal findings results into table
"""LaTeX table of the intruder-removal test: forgetting and learning with and without every intruder's piece.

Rows come from results/shrinkIntruders.json (scripts/shrinkIntruders.py: removing d = u uᵀΔW for every intruder,
Shuttleworth et al. Algorithm 1). The last column puts LoRA r8's removal next to the simpler alternative of training
less: the forgetting of LoRA r8's Pareto frontier (results/matchedLoss.json, src/frontier.py) at the StarCoder loss
the model ends at after removal. If that is lower than the forgetting after removal, a lower learning rate is the
better trade-off. Full FT and r64 rows leave it empty: removal changes almost nothing there.

Generated from the result files so no number is typed by hand. Needs \\usepackage{booktabs}.

Usage:  python -m scripts.makeIntruderRemovalTable --out results/intruderRemovalTable.tex
        python -m scripts.makeIntruderRemovalTable --format markdown --out results/intruderRemovalTable.md
"""

import argparse
import json
from pathlib import Path

from src.frontier import forgettingAtLoss

# (base, run-name suffix, label), in the order the table reads: inert settings first, then LoRA r8
ROWS = [("adamw", "full_lr8e-4", r"full FT, $8\times10^{-4}$"), ("sam", "full_lr8e-4", r"full FT, $8\times10^{-4}$"),
        ("adamw", "lora64_lr2e-3", r"LoRA r64, $2\times10^{-3}$"), ("sam", "lora64_lr2e-3", r"LoRA r64, $2\times10^{-3}$"),
        ("adamw", "lora8_lr5e-3", r"LoRA r8, $5\times10^{-3}$"), ("sam", "lora8_lr5e-3", r"LoRA r8, $5\times10^{-3}$")]
BASE_LABELS = {"sam": "SAM", "adamw": "AdamW"}
# plain-text setting labels for the markdown table (GitHub renders no LaTeX inside table cells)
MARKDOWN_LABELS = {"full_lr8e-4": "full FT, 8e-4", "lora64_lr2e-3": "LoRA r64, 2e-3", "lora8_lr5e-3": "LoRA r8, 5e-3"}

parser = argparse.ArgumentParser()
parser.add_argument("--results-dir", default="results", help="holds shrinkIntruders.json and matchedLoss.json")
parser.add_argument("--out", default="results/intruderRemovalTable.tex")
parser.add_argument("--format", choices=["latex", "markdown"], default="latex",
                    help="markdown writes the same rows as a GitHub table, e.g. for the README")
args = parser.parse_args()
resultsDir = Path(args.results_dir)


def frontierCell(frontiers, base, setting, lossAfterRemoval): # LaTeX cell: LoRA r8 frontier forgetting at this StarCoder loss
    if not setting.startswith("lora8"):
        return "--"
    forgetting = forgettingAtLoss(sorted(frontiers[f"{base} LoRA r8"]), lossAfterRemoval)
    return "outside range" if forgetting is None else f"${forgetting:+.3f}$"


def tableRow(run, frontiers, base, setting, label): # one LaTeX row for one run's removal of all its intruders
    together = run["allIntruders"]
    return (f"{BASE_LABELS[base]} & {label} & {len(run['intruders'])} & "
            f"${together['forgettingOnEvalRows']:+.3f} \\to {together['forgettingWithoutIntruders']:+.3f}$ & "
            f"${together['finetuneLoss']:.3f} \\to {together['finetuneLossWithoutIntruders']:.3f}$ & "
            f"{100 * together['learningLostShare']:.1f}\\% & "
            f"{frontierCell(frontiers, base, setting, together['finetuneLossWithoutIntruders'])} \\\\")


def markdownFrontierCell(frontiers, base, setting, lossAfterRemoval): # markdown version of frontierCell, same lookup
    if not setting.startswith("lora8"):
        return "–"
    forgetting = forgettingAtLoss(sorted(frontiers[f"{base} LoRA r8"]), lossAfterRemoval)
    return "outside range" if forgetting is None else f"{forgetting:+.3f}"


def markdownRow(run, frontiers, base, setting): # one markdown row, the same fields and rounding as tableRow
    together = run["allIntruders"]
    return (f"| {BASE_LABELS[base]} | {MARKDOWN_LABELS[setting]} | {len(run['intruders'])} | "
            f"{together['forgettingOnEvalRows']:+.3f} → {together['forgettingWithoutIntruders']:+.3f} | "
            f"{together['finetuneLoss']:.3f} → {together['finetuneLossWithoutIntruders']:.3f} | "
            f"{100 * together['learningLostShare']:.1f}% | "
            f"{markdownFrontierCell(frontiers, base, setting, together['finetuneLossWithoutIntruders'])} |")


removalRuns = json.loads((resultsDir / "shrinkIntruders.json").read_text())["runs"]
frontiers = json.loads((resultsDir / "matchedLoss.json").read_text())["frontiers"]

if args.format == "markdown":
    markdownRows = [markdownRow(removalRuns[f"{base}_{setting}"], frontiers, base, setting) for base, setting, _ in ROWS]
    markdownTable = "\n".join([
        "| base | finetuning | intruders | forgetting: with → without | StarCoder loss: with → without | learning lost "
        "| lower-lr LoRA r8, same loss |",
        "|---|---|---|---|---|---|---|",
        *markdownRows]) + "\n"
    Path(args.out).write_text(markdownTable)
    print(markdownTable + f"saved {args.out}")
    raise SystemExit  # done; stopping here leaves the LaTeX code below exactly as it was (the default output)

rows = [tableRow(removalRuns[f"{base}_{setting}"], frontiers, base, setting, label) for base, setting, label in ROWS]

table = r"""% Generated by scripts/makeIntruderRemovalTable.py from results/shrinkIntruders.json and results/matchedLoss.json
\begin{table}[t]
\centering
\small
\begin{tabular}{llrcccc}
\toprule
Base & Fine-tuning & Intruders & Forgetting: with $\to$ without & StarCoder loss: with $\to$ without & Learning lost & Lower-lr LoRA r8, same loss \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Removing every intruder's piece of the update ($u\,u^\top\Delta W$; Shuttleworth et al.\ Algorithm~1, $\epsilon=0.6$, $k=10$).
Forgetting is the change in held-out DCLM loss (512 rows); learning lost is the share of the StarCoder improvement undone.
Last column: forgetting of a LoRA r8 run trained at a lower learning rate to the same StarCoder loss as the model after removal (Pareto frontier, interpolated).}
\label{tab:intruder-removal}
\end{table}
"""
Path(args.out).write_text(table)
print("\n".join(rows))
print(f"saved {args.out}")
