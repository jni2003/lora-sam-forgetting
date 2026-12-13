# AI generated script to generate intruder counts table from the runs
"""Markdown table of LoRA rank 64 intruder counts, SAM vs AdamW pretrained models, next to each run's forgetting.

Intruder dimensions follow Shuttleworth et al. (2025), "LoRA vs Full Fine-tuning: An Illusion of Equivalence",
Definition 3.1: a top singular vector of a fine-tuned matrix whose largest |cosine| with every singular vector of the
pretrained matrix is below ε. The counts use ε = 0.6, the threshold of every count in this project, over the
maxSims that scripts/countIntruders.py saved (top 10 vectors per attention/MLP matrix).

One row per learning rate at which both pretrained models have counted, stable runs, for each model size and
fine-tuning length. Seeds are averaged. Forgetting = held-out DCLM loss minus the pretrained model's, read from the
same runs' result files, so the table can show whether fewer intruders go with less forgetting. A run whose final
StarCoder loss ends above its pretrained model's diverged and is left out (the stability rule used throughout).

Generated from the result files so no number is typed by hand.

Usage:  python -m scripts.makeIntruderCountTable --out results/intruderCountTable.md
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from src.intruders import countIntruders

EPS = 0.6
RANK = 64  # the rank counted at every size and length; other ranks were counted only in the 10M sweep
BASES = ["sam", "adamw"]
# (model, fine-tuning tokens, intruder counts file, folder with the runs' result files, folder with base evaluations)
SETTINGS = [
    ("60M", "10M", Path("results/intruders.json"), Path("results"), Path("results")),
    ("60M", "40M", Path("results/long/intrudersLora60m.json"), Path("results/long/starcoder_60m_fresh40m"), Path("results")),
    ("60M", "100M", Path("results/long/intrudersLora60m100m.json"), Path("results/long/starcoder_60m_fresh100m"), Path("results")),
    ("150M", "10M", Path("results/150m/intruders.json"), Path("results/150m"), Path("results/150m")),
    ("150M", "40M", Path("results/long/intrudersLora150m.json"), Path("results/long/starcoder_150m_fresh40m"), Path("results/150m")),
]
# e.g. adamw_lora64_lr2e-3_seed1 -> base, learning-rate text; the seed suffix is optional
RUN_NAME = re.compile(rf"(sam|adamw)_lora{RANK}_lr([0-9.]+e-\d+)(?:_seed\d+)?")


def baseLosses(baseDir): # {base: {"dclm_heldout": loss, "starcoder_val": loss}} of the pretrained models
    losses = {}
    for base in BASES:
        datasets = json.loads((baseDir / f"base_eval_{base}.json").read_text())["datasets"]
        losses[base] = {name: datasets[name]["loss"] for name in ("dclm_heldout", "starcoder_val")}
    return losses


def stableRuns(countsPath, runDir, bases): # {(base, rate text): [(intruders, forgetting)]} over stable, counted runs
    runs = {}
    for runName, run in json.loads(countsPath.read_text())["runs"].items():
        match = RUN_NAME.fullmatch(runName)
        if match is None:
            continue
        base, rateText = match.groups()
        evaluation = json.loads((runDir / f"{runName}.json").read_text())["eval"]
        if evaluation["starcoder_val"]["loss"] > bases[base]["starcoder_val"]:
            continue  # diverged: fine-tuning made it worse at code, so neither count nor forgetting means anything
        intruders = sum(countIntruders(matrix["maxSims"], EPS) for matrix in run["matrices"].values())
        forgetting = evaluation["dclm_heldout"]["loss"] - bases[base]["dclm_heldout"]
        runs.setdefault((base, rateText), []).append((intruders, forgetting))
    return runs


def settingRows(model, tokens, runs): # one markdown row per rate where both bases have stable runs
    rows = []
    rates = {rateText for _, rateText in runs}
    for rateText in sorted(rates, key=float):
        if any((base, rateText) not in runs for base in BASES):
            continue
        meanIntruders, meanForgetting = ({base: np.mean([run[index] for run in runs[(base, rateText)]]) for base in BASES}
                                         for index in (0, 1))
        seeds = min(len(runs[(base, rateText)]) for base in BASES)
        ratioText = f"{meanIntruders['sam'] / meanIntruders['adamw']:.2f}" if meanIntruders["adamw"] else "no AdamW intruders"
        rows.append(f"| {model} | {tokens} | {rateText} | {seeds} | {meanIntruders['sam']:.1f} / {meanIntruders['adamw']:.1f} "
                    f"| {ratioText} | {meanForgetting['sam']:+.3f} / {meanForgetting['adamw']:+.3f} "
                    f"| {meanForgetting['adamw'] - meanForgetting['sam']:+.3f} |")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/intruderCountTable.md")
    args = parser.parse_args()

    header = [f"| model | finetuning tokens | learning rate | seeds | intruders SAM / AdamW | SAM ÷ AdamW intruders "
              f"| forgetting SAM / AdamW | AdamW − SAM forgetting |",
              "|---|---|---|---|---|---|---|---|"]
    rows = []
    for model, tokens, countsPath, runDir, baseDir in SETTINGS:
        rows += settingRows(model, tokens, stableRuns(countsPath, runDir, baseLosses(baseDir)))
    table = "\n".join(header + rows) + "\n"
    Path(args.out).write_text(table)
    print(table)


if __name__ == "__main__":
    main()
