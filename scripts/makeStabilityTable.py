# AI generated script to generate the edge of stability table
"""Markdown table of each pretrained model's highest stable LoRA learning rate, per model size and rank.

Edge-of-stability work (Cohen et al. 2021, "Gradient Descent on Neural Networks Typically Occurs at the Edge of
Stability"; Cohen et al. 2022 for adaptive optimizers) ties the largest learning rate that trains stably to the
sharpness of the loss. The AdamW-pretrained model is sharper than the SAM-pretrained one, so the table asks whether
SAM's model tolerates higher LoRA learning rates before fine-tuning breaks down.

A run counts as diverged if its final StarCoder validation loss ends above its pretrained model's own (the base
evaluation in each size's results folder): fine-tuning on code made it worse at code. A rate counts as stable only if
every seed run at that rate is stable. The highest stable rate is the highest tested rate that is stable with every
lower tested rate stable too; the first diverged rate is the next tested rate above it. The ratio SAM / AdamW is
reported only when both models have a diverged rate, because otherwise the grid never found AdamW's (or SAM's) limit.

Runs come from every 10M-token LoRA folder of a size (the main sweep, the rank sweep and the runs added to bracket
each edge), so the grid combines all of them. Generated from the result files so no number is typed by hand.

Usage:  python -m scripts.makeStabilityTable --out results/stabilityTable.md
"""

import argparse
import json
import re
from pathlib import Path

# Per model size: the folder holding its base evaluations, and every folder of 10M-token StarCoder LoRA runs.
SIZES = {
    "60M": (Path("results"), [Path("results"), Path("results/long/starcoder_60m_rank10m"),
                              Path("results/long/starcoder_60m_stability10m")]),
    "150M": (Path("results/150m"), [Path("results/150m"), Path("results/long/starcoder_150m_stability10m")]),
}
BASES = ["sam", "adamw"]
# e.g. adamw_lora64_lr2.5e-3_seed1.json -> base, rank, learning-rate text; the seed suffix is optional
RUN_NAME = re.compile(r"(sam|adamw)_lora(\d+)_lr([0-9.]+e-\d+)(?:_seed\d+)?\.json")


def baseStarcoderLosses(baseDir): # {base: StarCoder validation loss of the pretrained model}
    return {base: json.loads((baseDir / f"base_eval_{base}.json").read_text())["datasets"]["starcoder_val"]["loss"]
            for base in BASES}


def runOutcomes(runDirs, baseLosses): # {(rank, base): {rate text: [isDiverged per seed]}} over every LoRA run file
    outcomes = {}
    for runDir in runDirs:
        for path in sorted(runDir.glob("*_lora*_lr*.json")):
            match = RUN_NAME.fullmatch(path.name)
            if match is None:
                continue
            base, rank, rateText = match.groups()
            finalLoss = json.loads(path.read_text())["eval"]["starcoder_val"]["loss"]
            outcomes.setdefault((int(rank), base), {}).setdefault(rateText, []).append(finalLoss > baseLosses[base])
    return outcomes


def stableEdge(rateOutcomes): # (highest stable rate text or None, first diverged rate text or None)
    highestStable = None
    for rateText in sorted(rateOutcomes, key=float):
        if any(rateOutcomes[rateText]):
            return highestStable, rateText
        highestStable = rateText
    return highestStable, None


def edgeCell(edge): # "3e-3 / 4e-3" (highest stable / first diverged); "none" where the grid has no such rate
    highestStable, firstDiverged = edge
    return f"{highestStable or 'none'} / {firstDiverged or 'none diverged'}"


def ratioCell(samEdge, adamwEdge): # SAM / AdamW highest stable rate, only when both limits were found
    if None in (samEdge[0], samEdge[1], adamwEdge[0], adamwEdge[1]):
        return "limit not found"
    return f"{float(samEdge[0]) / float(adamwEdge[0]):.2f}×"


def tableRows(sizes): # one markdown row per (model size, LoRA rank) that has runs on both pretrained models
    rows = []
    for sizeLabel, (baseDir, runDirs) in sizes.items():
        outcomes = runOutcomes(runDirs, baseStarcoderLosses(baseDir))
        for rank in sorted({rank for rank, _ in outcomes}):
            if any((rank, base) not in outcomes for base in BASES):
                continue
            samEdge, adamwEdge = (stableEdge(outcomes[(rank, base)]) for base in BASES)
            rows.append(f"| {sizeLabel} | {rank} | {edgeCell(samEdge)} | {edgeCell(adamwEdge)} | "
                        f"{ratioCell(samEdge, adamwEdge)} |")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/stabilityTable.md")
    args = parser.parse_args()

    header = ["| model | LoRA rank | SAM-pretrained: highest stable / first diverged rate "
              "| AdamW-pretrained: highest stable / first diverged rate | SAM / AdamW highest stable rate |",
              "|---|---|---|---|---|"]
    table = "\n".join(header + tableRows(SIZES)) + "\n"
    Path(args.out).write_text(table)
    print(table)


if __name__ == "__main__":
    main()
