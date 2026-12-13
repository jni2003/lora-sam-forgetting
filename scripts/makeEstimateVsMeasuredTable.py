# AI generated script to generate the table of Watts et al.'s forgetting estimate vs mesasured forgetting, original vs repaired bases'
"""Markdown table: Watts et al.'s forgetting estimate next to measured forgetting, original vs repaired pretrained models.

Watts et al. (2026), "Sharpness-Aware Pretraining Mitigates Catastrophic Forgetting", Eq. 3:
    L(θ+Δ) − L(θ) ≈ gᵀΔ + ½ΔᵀHΔ,
with g and H the gradient and Hessian of the DCLM loss at the pretrained weights θ and Δ the whole fine-tuning update.
They drop gᵀΔ because pretraining ends near a minimum (g ≈ 0) and use ½ΔᵀHΔ as the forgetting estimate.

On the released checkpoints gᵀΔ is large and negative (the fine-tuning update also moves downhill on DCLM), so ½ΔᵀHΔ
overstates measured forgetting several times. The repaired pretrained models (the released checkpoints trained
further on DCLM, scripts/repairBase.py) have gᵀΔ ≈ 0, so the estimate should come close to measured forgetting.
This table shows both side by side for every run measured on both versions, which is what justifies reading
intruder shares of ½ΔᵀHΔ as shares of forgetting on the repaired models only.

Reads the curvature files written by scripts/curvatureAlongUpdate.py. Their "measuredForgetting" is held-out DCLM loss
minus the pretrained model's (the repaired model's own evaluation for repaired runs), on the full held-out set;
½ΔᵀHΔ and gᵀΔ are on the script's 8 DCLM rows. Seed-0 runs only, as that is what the curvature was measured on.

Usage:  python -m scripts.makeEstimateVsMeasuredTable --out results/estimateVsMeasuredTable.md
"""

import argparse
import json
import re
from pathlib import Path

ORIGINAL_CURVATURE = Path("results/long/curvatureUpdateLora40m.json")
REPAIRED_CURVATURE = Path("results/repaired/curvatureUpdateLora40m.json")
BASE_ORDER = ["sam", "adamw"]  # SAM first, as in the other README tables
BASE_LABELS = {"sam": "SAM", "adamw": "AdamW"}
# e.g. adamw_lora64_lr2e-3 -> base, rank, learning-rate text
RUN_NAME = re.compile(r"(sam|adamw)_lora(\d+)_lr([0-9.]+e-\d+)")


def curvatureRuns(path): # {run name: run summary} from a scripts/curvatureAlongUpdate.py output file
    return json.loads(Path(path).read_text())["runs"]


def runCells(run): # "estimate | gradient term | measured" cells for one run's whole update
    whole = run["wholeUpdate"]
    return f"{whole['halfDHd']:+.3f} | {whole['gradientTerm']:+.3f} | {run['measuredForgetting']:+.3f}"


def tableRows(originalRuns, repairedRuns): # one row per repaired run, next to the same run on the original checkpoints
    missing = sorted(set(repairedRuns) - set(originalRuns))
    assert not missing, f"repaired runs with no original-checkpoint curvature to compare against: {missing}"

    def sortKey(runName):  # SAM before AdamW, then learning rate as a number ("1e-3" < "2e-3" < "1e-2")
        base, _, rateText = RUN_NAME.fullmatch(runName).groups()
        return BASE_ORDER.index(base), float(rateText)

    rows = []
    for runName in sorted(repairedRuns, key=sortKey):
        base, rank, rateText = RUN_NAME.fullmatch(runName).groups()
        rows.append(f"| {BASE_LABELS[base]} | LoRA Rank {rank} | {rateText} "
                    f"| {runCells(originalRuns[runName])} | {runCells(repairedRuns[runName])} |")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/estimateVsMeasuredTable.md")
    args = parser.parse_args()

    header = ["| pretrained model | method | learning rate "
              "| original: estimate ½ΔᵀHΔ | original: gradient term gᵀΔ | original: measured forgetting "
              "| repaired: estimate ½ΔᵀHΔ | repaired: gradient term gᵀΔ | repaired: measured forgetting |",
              "|---|---|---|---|---|---|---|---|---|"]
    rows = tableRows(curvatureRuns(ORIGINAL_CURVATURE), curvatureRuns(REPAIRED_CURVATURE))
    table = "\n".join(header + rows) + "\n"
    Path(args.out).write_text(table)
    print(table)


if __name__ == "__main__":
    main()
