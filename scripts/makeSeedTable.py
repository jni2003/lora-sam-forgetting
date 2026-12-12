# AI generated script to make the seed check table from run files
"""Markdown table of the seed check: is SAM's lower forgetting bigger than seed-to-seed noise?

Two settings of the 60M StarCoder sweep (full fine-tuning at 3e-4, LoRA rank 64 at 2e-3) were run with four seeds on
each pretrained model: the default seed (run files without a suffix) and seeds 1–3 (`_seed1` … `_seed3`). A seed
changes the data order and, for LoRA, the adapter initialisation. Forgetting = held-out DCLM loss minus the pretrained
model's (results/base_eval_<base>.json), as in scripts/matchedLoss.py. The table reports mean ± sample standard
deviation (n − 1) over seeds, the gap AdamW − SAM in mean forgetting, that gap divided by the larger of the two
standard deviations, and mean StarCoder loss (to show SAM doesn't forget less by learning less).

Generated from the result files so no number is typed by hand.

Usage:  python -m scripts.makeSeedTable --out results/seedTable.md
"""

import argparse
import json
from pathlib import Path

import numpy as np

SETTINGS = [("full_lr3e-4", "full finetuning, lr 3e-4"), ("lora64_lr2e-3", "LoRA rank 64, lr 2e-3")]
EXPECTED_SEEDS = 4  # default seed + seeds 1–3; fewer means a run file is missing


def seedRuns(resultsDir, base, setting): # [(forgetting, StarCoder loss)] over every seed of one base and setting
    baseDclm = json.loads((resultsDir / f"base_eval_{base}.json").read_text())["datasets"]["dclm_heldout"]["loss"]
    paths = [resultsDir / f"{base}_{setting}.json", *sorted(resultsDir.glob(f"{base}_{setting}_seed*.json"))]
    runs = []
    for path in paths:
        evaluation = json.loads(path.read_text())["eval"]
        runs.append((evaluation["dclm_heldout"]["loss"] - baseDclm, evaluation["starcoder_val"]["loss"]))
    assert len(runs) == EXPECTED_SEEDS, f"{base}_{setting}: found {len(runs)} seed files in {resultsDir}, expected {EXPECTED_SEEDS}"
    return runs


def tableRow(resultsDir, setting, label): # one markdown row: forgetting per base, gap, gap / seed SD, StarCoder loss
    stats = {}
    for base in ("sam", "adamw"):
        forgetting, starcoderLoss = np.array(seedRuns(resultsDir, base, setting)).T
        stats[base] = (forgetting.mean(), forgetting.std(ddof=1), starcoderLoss.mean())
    gap = stats["adamw"][0] - stats["sam"][0]
    largerSd = max(stats["sam"][1], stats["adamw"][1])
    return (f"| {label} | {stats['sam'][0]:+.3f} ± {stats['sam'][1]:.3f} | {stats['adamw'][0]:+.3f} ± {stats['adamw'][1]:.3f} "
            f"| {gap:+.3f} | {gap / largerSd:.0f}× | {stats['sam'][2]:.3f} / {stats['adamw'][2]:.3f} |")


def main(): # writes the table and prints it
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out", default="results/seedTable.md")
    args = parser.parse_args()
    resultsDir = Path(args.results_dir)

    lines = ["| setting | SAM-pretrained forgetting | AdamW-pretrained forgetting | gap (AdamW − SAM) | gap / larger seed SD "
             "| StarCoder loss SAM / AdamW |",
             "|---|---|---|---|---|---|"]
    lines += [tableRow(resultsDir, setting, label) for setting, label in SETTINGS]
    table = "\n".join(lines) + "\n"
    Path(args.out).write_text(table)
    print(table + f"saved {args.out}")


if __name__ == "__main__":
    main()
