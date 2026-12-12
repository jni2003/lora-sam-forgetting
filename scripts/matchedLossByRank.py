# AI generated script comparing SAM vs adamw forgetting at matched loss for each lora rank
"""SAM-vs-AdamW forgetting at matched fine-tuning loss for every LoRA rank in a folder, and a test of whether rank
changes SAM's advantage beyond how much damage the fine-tuning does.

Matched loss follows Watts et al.'s comparison at equal fine-tuning loss, with the frontier logic of src/frontier.py
(as in scripts/matchedLoss.py, which covers only r8 and r64). Per base and rank, seed reruns are averaged per
learning rate, diverged runs are dropped, and the sweep is reduced to its Pareto frontier. A matched point sits at
every frontier run's StarCoder loss inside the two bases' overlap: one base is measured there, the other is
interpolated along its frontier. Forgetting = held-out DCLM loss minus the base model's.

Rank test (fixed in decision-log.md, 2026-12-11, before job 74383's results): per rank, the matched gap
(AdamW minus SAM forgetting) is read as a function of AdamW's forgetting, linear between that rank's damage-regime
points (both forgettings > 0). Over the AdamW-forgetting range both ranks cover, the difference (high rank minus
low rank) is taken at the two ends and the middle. Comparing at equal AdamW forgetting separates "rank changes the
advantage" from "rank changes how much damage there is, and the advantage follows the damage".

Usage:  python -m scripts.matchedLossByRank --results-dir results/long/starcoder_60m_rank40m --compare 8 128 \
            --out results/long/starcoder_60m_rank40m/matchedLossByRank.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src.frontier import forgettingAtLoss, paretoFrontier

STEEP_SEGMENT_LOSS = 0.03  # an interpolation across a wider loss gap is too uncertain to decide a verdict alone
RANK_EFFECT_THRESHOLD = 0.04  # rank-test margin fixed in the decision log; about twice the seed-to-seed gap spread
MIN_DAMAGE_POINTS = 2  # a gap-vs-damage line needs at least two points


def loadLoraFrontiers(resultsDir): # {(base, rank): Pareto frontier [(fineTuneLoss, forgetting)]} over stable StarCoder LoRA runs, seeds averaged per rate
    # Same filters as scripts/matchedLoss.py (copied, not imported: that script parses arguments at import time)
    baseEval = {base: json.loads((resultsDir / f"base_eval_{base}.json").read_text())["datasets"] for base in ("sam", "adamw")}
    seedsByRun = {}  # (base, rank, lr) -> [(fineTuneLoss, forgetting)] over seeds
    for path in sorted(resultsDir.glob("*.json")):
        run = json.loads(path.read_text())
        if "args" not in run or "starcoder" not in run["args"].get("train_data", "") or run["args"]["lora_rank"] is None:
            continue  # base evals, analysis outputs, DCLM controls and full fine-tuning
        base = path.stem.split("_")[0]
        fineTuneLoss = run["eval"]["starcoder_val"]["loss"]
        if fineTuneLoss > baseEval[base]["starcoder_val"]["loss"]:
            continue  # diverged: worse on StarCoder than before fine-tuning
        forgetting = run["eval"]["dclm_heldout"]["loss"] - baseEval[base]["dclm_heldout"]["loss"]
        seedsByRun.setdefault((base, run["args"]["lora_rank"], run["args"]["lr"]), []).append((fineTuneLoss, forgetting))

    sweeps = {}
    for (base, rank, _), seeds in seedsByRun.items():
        sweeps.setdefault((base, rank), []).append(tuple(np.mean(seeds, axis=0)))
    return {setting: paretoFrontier(points) for setting, points in sweeps.items()}


def segmentSpan(frontier, fineTuneLoss): # loss width of the frontier segment fineTuneLoss lies on; 0.0 when it is a measured run
    losses = [point[0] for point in frontier]
    if fineTuneLoss in losses:
        return 0.0
    upper = int(np.searchsorted(losses, fineTuneLoss))  # first frontier run that learned less than fineTuneLoss
    return losses[upper] - losses[upper - 1]


def matchedPoints(samFrontier, adamwFrontier): # [{fineTuneLoss, sam, adamw, gap, interpolatedSpan}] at each frontier run's loss inside the overlap, sorted by loss
    low = max(samFrontier[0][0], adamwFrontier[0][0])
    high = min(samFrontier[-1][0], adamwFrontier[-1][0])
    losses = sorted({loss for loss, _ in samFrontier + adamwFrontier if low <= loss <= high})
    points = []
    for loss in losses:
        sam, adamw = forgettingAtLoss(samFrontier, loss), forgettingAtLoss(adamwFrontier, loss)
        # At most one side is interpolated except where both frontiers have a run at exactly this loss
        span = max(segmentSpan(samFrontier, loss), segmentSpan(adamwFrontier, loss))
        points.append({"fineTuneLoss": loss, "sam": sam, "adamw": adamw, "gap": adamw - sam, "interpolatedSpan": span})
    return points


def damagePoints(points): # the matched points where both bases forget (both forgettings > 0), sorted by AdamW forgetting
    return sorted((point for point in points if point["sam"] > 0 and point["adamw"] > 0), key=lambda point: point["adamw"])


def gapAtAdamwForgetting(points, adamwForgetting): # matched gap read linearly between damage points at this AdamW forgetting
    return float(np.interp(adamwForgetting, [point["adamw"] for point in points], [point["gap"] for point in points]))


def compareRanks(lowRankPoints, highRankPoints): # {verdict, sharedRange, differences}: the decision-log rank test on two ranks' damage points
    lowDamage, highDamage = damagePoints(lowRankPoints), damagePoints(highRankPoints)
    if len(lowDamage) < MIN_DAMAGE_POINTS or len(highDamage) < MIN_DAMAGE_POINTS:
        return {"verdict": "not tested", "reason": "fewer than two damage-regime matched points for a rank"}
    rangeStart = max(lowDamage[0]["adamw"], highDamage[0]["adamw"])
    rangeEnd = min(lowDamage[-1]["adamw"], highDamage[-1]["adamw"])
    if rangeStart > rangeEnd:
        return {"verdict": "not tested", "reason": "the ranks' AdamW-forgetting ranges don't overlap",
                "ranges": [[lowDamage[0]["adamw"], lowDamage[-1]["adamw"]], [highDamage[0]["adamw"], highDamage[-1]["adamw"]]]}

    # High rank minus low rank, at equal AdamW forgetting: both ends and the middle of the shared range
    checkpoints = [rangeStart, (rangeStart + rangeEnd) / 2, rangeEnd]
    differences = [gapAtAdamwForgetting(highDamage, x) - gapAtAdamwForgetting(lowDamage, x) for x in checkpoints]
    isOwnEffect = all(d >= RANK_EFFECT_THRESHOLD for d in differences) or all(d <= -RANK_EFFECT_THRESHOLD for d in differences)
    isOnlyThroughDamage = all(abs(d) < RANK_EFFECT_THRESHOLD for d in differences)
    verdict = "own effect" if isOwnEffect else "only through damage" if isOnlyThroughDamage else "unclear"
    return {"verdict": verdict, "sharedRange": [rangeStart, rangeEnd], "differences": differences}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--compare", nargs=2, type=int, metavar=("LOW_RANK", "HIGH_RANK"), required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    frontiers = loadLoraFrontiers(Path(args.results_dir))
    ranks = sorted({rank for _, rank in frontiers})
    pointsByRank = {rank: matchedPoints(frontiers[("sam", rank)], frontiers[("adamw", rank)]) for rank in ranks}
    for rank in ranks:
        print(f"\nLoRA r{rank}: SAM vs AdamW at matched loss")
        for point in pointsByRank[rank]:
            steepFlag = "  STEEP (range needed)" if point["interpolatedSpan"] > STEEP_SEGMENT_LOSS else ""
            print(f"  ft loss {point['fineTuneLoss']:.4f}   SAM {point['sam']:+.3f}   AdamW {point['adamw']:+.3f}   "
                  f"gap {point['gap']:+.3f}   interpolated over {point['interpolatedSpan']:.4f}{steepFlag}")

    lowRank, highRank = args.compare
    comparison = compareRanks(pointsByRank[lowRank], pointsByRank[highRank])
    print(f"\nr{highRank} minus r{lowRank} at equal AdamW forgetting: {comparison}")
    # "comparisons" uses scripts/matchedLoss.py's layout (plus interpolatedSpan), so scripts/makeFindingsTable.py reads either file
    comparisons = [{"a": f"sam LoRA r{rank}", "b": f"adamw LoRA r{rank}",
                    "rows": [{"fineTuneLoss": point["fineTuneLoss"], f"sam LoRA r{rank}": point["sam"],
                              f"adamw LoRA r{rank}": point["adamw"], "difference": point["gap"],
                              "interpolatedSpan": point["interpolatedSpan"]} for point in points]}
                   for rank, points in pointsByRank.items()]
    output = {"frontiers": {f"{base} LoRA r{rank}": frontier for (base, rank), frontier in frontiers.items()},
              "comparisons": comparisons,
              "rankComparison": {"lowRank": lowRank, "highRank": highRank, **comparison}}
    Path(args.out).write_text(json.dumps(output, indent=1))
    print(f"saved {args.out}")
