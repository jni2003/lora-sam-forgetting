# AI Generated Script tabulating forgetting at matched finetuning loss for SAM vs AdamW and LoRA vs full finetuning
"""Forgetting at matched fine-tuning loss: SAM vs AdamW within each method, and LoRA vs full fine-tuning within each base.

Each setting (base model × method) is one learning-rate sweep. Seed reruns are averaged per learning rate,
the sweep is reduced to its Pareto frontier (src/frontier.py), and forgetting is read off the frontier at
fine-tuning losses that both compared settings reach. Fine-tuning loss = StarCoder validation loss;
forgetting = held-out DCLM loss minus the base model's. Diverged runs (StarCoder loss above the base's)
and runs not trained on StarCoder are left out, as in scripts/plot_forgetting.py.

Usage:  python -m scripts.matchedLoss --out results/matchedLoss.json
        python -m scripts.matchedLoss --results-dir results/150m --out results/150m/matchedLoss.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src.frontier import forgettingAtLoss, paretoFrontier, sharedLosses

LOSS_STEP = 0.05  # spacing of the matched fine-tuning losses; the overlap's two ends are always included
COMPARISONS = [  # (setting A, setting B): forgetting difference reported as B minus A
    (("sam", "full"), ("adamw", "full")),
    (("sam", "LoRA r8"), ("adamw", "LoRA r8")),
    (("sam", "LoRA r64"), ("adamw", "LoRA r64")),
    (("sam", "full"), ("sam", "LoRA r8")),
    (("adamw", "full"), ("adamw", "LoRA r8")),
    (("sam", "full"), ("sam", "LoRA r64")),
    (("adamw", "full"), ("adamw", "LoRA r64")),
]

parser = argparse.ArgumentParser()
parser.add_argument("--results-dir", default="results")
parser.add_argument("--out", default="results/matchedLoss.json")
args = parser.parse_args()
resultsDir = Path(args.results_dir)


def seedAveragedSweeps(): # {(base, method): [(fineTuneLoss, forgetting)]}, one point per learning rate, seeds averaged
    baseEval = {base: json.loads((resultsDir / f"base_eval_{base}.json").read_text())["datasets"] for base in ["sam", "adamw"]}
    seedsByRun = {}  # (base, method, lr) -> [(fineTuneLoss, forgetting)] over seeds
    for path in sorted(resultsDir.glob("*.json")):
        run = json.loads(path.read_text())
        if "args" not in run or "starcoder" not in run["args"].get("train_data", ""):
            continue  # base evals, analysis outputs and DCLM-trained controls
        base = path.stem.split("_")[0]
        fineTuneLoss = run["eval"]["starcoder_val"]["loss"]
        if fineTuneLoss > baseEval[base]["starcoder_val"]["loss"]:
            continue  # diverged: worse on StarCoder than before fine-tuning
        rank = run["args"]["lora_rank"]
        method = "full" if rank is None else f"LoRA r{rank}"
        forgetting = run["eval"]["dclm_heldout"]["loss"] - baseEval[base]["dclm_heldout"]["loss"]
        seedsByRun.setdefault((base, method, run["args"]["lr"]), []).append((fineTuneLoss, forgetting))

    sweeps = {}
    for (base, method, _), seeds in seedsByRun.items():
        sweeps.setdefault((base, method), []).append(tuple(np.mean(seeds, axis=0)))
    return sweeps


frontiers = {setting: paretoFrontier(points) for setting, points in seedAveragedSweeps().items()}
results = {"frontiers": {f"{base} {method}": frontier for (base, method), frontier in frontiers.items()}, "comparisons": []}
for settingA, settingB in COMPARISONS:
    nameA, nameB = " ".join(settingA), " ".join(settingB)
    if settingA not in frontiers or settingB not in frontiers:
        print(f"\n{nameA} vs {nameB}: skipped, no stable runs for one of them")  # e.g. the 150M replication has no LoRA r8
        continue
    rows = []
    for loss in sharedLosses(frontiers[settingA], frontiers[settingB], LOSS_STEP):
        forgettingA = forgettingAtLoss(frontiers[settingA], loss)
        forgettingB = forgettingAtLoss(frontiers[settingB], loss)
        rows.append({"fineTuneLoss": loss, nameA: forgettingA, nameB: forgettingB, "difference": forgettingB - forgettingA})
    results["comparisons"].append({"a": nameA, "b": nameB, "rows": rows})

    print(f"\n{nameA} vs {nameB}" + ("" if rows else ": fine-tuning losses never overlap"))
    for row in rows:
        print(f"  ft loss {row['fineTuneLoss']:.3f}   {nameA} {row[nameA]:+.3f}   {nameB} {row[nameB]:+.3f}   "
              f"{nameB} minus {nameA} {row['difference']:+.3f}")

Path(args.out).write_text(json.dumps(results, indent=1))
print(f"\nsaved {args.out}")
