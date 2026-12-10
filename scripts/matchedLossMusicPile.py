# AI generated script to compare forgetting at matched musicpile loss
"""Forgetting at matched MusicPile loss: SAM vs AdamW within each method, LoRA r64 vs full fine-tuning within each base.

The MusicPile counterpart of scripts/matchedLoss.py (Watts et al. 2026 compare at equal fine-tuning loss, Figure 2).
Each setting (base × method) is one learning-rate sweep, reduced to its Pareto frontier; forgetting is read off
both frontiers at fine-tuning losses both reach (src/frontier.py). Diverged runs (MusicPile loss above the base's)
are left out (src/musicPileRuns.py). Each comparison also gets the verdict of the rule fixed before the runs
(decision log, Dec 10): a gap counts at 0.05 nats.

Usage:  python -m scripts.matchedLossMusicPile      # -> results/musicpile/matchedLoss.json
"""

import argparse
import json
from pathlib import Path

from src.frontier import forgettingAtLoss, paretoFrontier, sharedLosses
from src.musicPileRuns import classifyMatchedGap, isOffsetRegimeOnly, loadStableRuns

LOSS_STEP = 0.05  # spacing of the matched fine-tuning losses, as for StarCoder; the overlap's ends are always included
COMPARISONS = [  # (setting A, setting B): difference reported as B minus A, so positive = A forgets less
    (("sam", "full"), ("adamw", "full")),
    (("sam", "LoRA r64"), ("adamw", "LoRA r64")),
    (("sam", "full"), ("sam", "LoRA r64")),
    (("adamw", "full"), ("adamw", "LoRA r64")),
]


def matchedRows(frontierA, frontierB, nameA, nameB): # [{fineTuneLoss, nameA, nameB, difference}] at every shared loss
    rows = []
    for loss in sharedLosses(frontierA, frontierB, LOSS_STEP):
        forgettingA = forgettingAtLoss(frontierA, loss)
        forgettingB = forgettingAtLoss(frontierB, loss)
        rows.append({"fineTuneLoss": loss, nameA: forgettingA, nameB: forgettingB, "difference": forgettingB - forgettingA})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results/musicpile", help="MusicPile runs and base evals")
    parser.add_argument("--dclm-base-dir", default="results", help="where base_eval_<base>.json has the bases' DCLM loss")
    parser.add_argument("--out", default="results/musicpile/matchedLoss.json")
    args = parser.parse_args()

    runs, divergedRuns = loadStableRuns(args.results_dir, args.dclm_base_dir)
    for run in divergedRuns:
        print(f"left out, diverged: {run['base']} {run['method']} lr {run['lr']:.0e} (MusicPile loss {run['fineTuneLoss']:.3f})")
    sweeps = {}
    for run in runs:
        sweeps.setdefault((run["base"], run["method"]), []).append((run["fineTuneLoss"], run["forgetting"]))
    frontiers = {setting: paretoFrontier(points) for setting, points in sweeps.items()}

    results = {"runs": runs, "divergedRuns": divergedRuns,
               "frontiers": {" ".join(setting): frontier for setting, frontier in frontiers.items()}, "comparisons": []}
    for settingA, settingB in COMPARISONS:
        nameA, nameB = " ".join(settingA), " ".join(settingB)
        rows = []
        if settingA in frontiers and settingB in frontiers:
            rows = matchedRows(frontiers[settingA], frontiers[settingB], nameA, nameB)
        verdict = classifyMatchedGap(rows).replace("A forgets", f"{nameA} forgets").replace("B forgets", f"{nameB} forgets")
        isOffsetOnly = isOffsetRegimeOnly(rows, nameA, nameB)
        results["comparisons"].append({"a": nameA, "b": nameB, "rows": rows, "verdict": verdict, "isOffsetRegimeOnly": isOffsetOnly})

        print(f"\n{nameA} vs {nameB}: {verdict}" + (" (every matched point in the offset regime)" if isOffsetOnly else ""))
        for row in rows:
            print(f"  ft loss {row['fineTuneLoss']:.3f}   {nameA} {row[nameA]:+.3f}   {nameB} {row[nameB]:+.3f}   "
                  f"{nameB} minus {nameA} {row['difference']:+.3f}")

    Path(args.out).write_text(json.dumps(results, indent=1))
    print(f"\nsaved {args.out}")
