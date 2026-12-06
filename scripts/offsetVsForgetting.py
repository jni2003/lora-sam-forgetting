# AI generated script to test if LoRA vs full finetuining gap is offset or real forgetting
"""Is LoRA's extra forgetting over full fine-tuning at matched StarCoder loss real, or lost offset recovery?

Background: the released checkpoints sit ~0.3 nats above a nearby lower-loss point, so measured forgetting =
offset recovery (negative) + damage from learning code (positive). At the matched losses in
results/matchedLoss.json, low-lr full FT sits at its offset floor; LoRA does not. Two tests, both from existing
result files:

1. Floor-adjusted gap. Each method's floor is the most negative forgetting it reaches in its sweep. Damage is
   never negative, so a LoRA floor caps how much offset LoRA leaves unrecovered; subtracting the floor
   difference from the matched gap gives a conservative (low) estimate of LoRA's extra damage. The LoRA floor is
   the lowest over both ranks, because rank 64 can represent any rank-8 update.
2. Per-file fingerprint (src/offsetFingerprint.py). Splits each run's per-file DCLM change, and each LoRA-minus-
   full gap, into offset-shaped and damage-shaped parts. If LoRA recovers less offset, the gap is offset-shaped.

Usage:  python -m scripts.offsetVsForgetting --out results/offsetVsForgetting.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src.offsetFingerprint import offsetAttributableChange

NUM_FILES = 100  # held-out DCLM files in every eval's lossPerFile
OFFSET_RUN = "constant_dclm_lr3e-6"  # smallest constant-lr DCLM step: offset repair with the least DCLM-specific learning
DAMAGE_HIGH_LR, DAMAGE_LOW_LR = 8e-4, 2e-5  # full FT lrs whose difference gives the damage profile (forgetting ~+1 vs at the floor)
# Pair each LoRA run with the full FT run closest in StarCoder loss, if within this. Across StarCoder losses
# 2.15-2.46, full FT's forgetting varies by only ~0.03, so this mismatch shifts a gap by ≲ 0.01.
MAX_LOSS_MISMATCH = 0.08

parser = argparse.ArgumentParser()
parser.add_argument("--results-dir", default="results")
parser.add_argument("--out", default="results/offsetVsForgetting.json")
args = parser.parse_args()
resultsDir = Path(args.results_dir)
baseEval = {base: json.loads((resultsDir / f"base_eval_{base}.json").read_text())["datasets"] for base in ["sam", "adamw"]}


def perFileChange(evaluation, base): # held-out DCLM loss per file minus the base model's, shape (NUM_FILES,)
    run = evaluation["dclm_heldout"]["lossPerFile"]
    baseLosses = baseEval[base]["dclm_heldout"]["lossPerFile"]
    return np.array([run[str(i)] - baseLosses[str(i)] for i in range(NUM_FILES)])


def seedAveragedStarcoderRuns(): # {(base, method, lr): (fineTuneLoss, per-file change)}, seeds averaged; same exclusions as scripts/matchedLoss.py
    seedsByRun = {}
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
        seedsByRun.setdefault((base, method, run["args"]["lr"]), []).append((fineTuneLoss, perFileChange(run["eval"], base)))
    return {key: (np.mean([s[0] for s in seeds]), np.mean([s[1] for s in seeds], axis=0)) for key, seeds in seedsByRun.items()}


def floorAdjustedGaps(): # matched LoRA-minus-full gaps from matchedLoss.json, minus each base's LoRA-minus-full floor difference
    matched = json.loads((resultsDir / "matchedLoss.json").read_text())
    floor = {name: min(forgetting for _, forgetting in frontier) for name, frontier in matched["frontiers"].items()}
    rows = []
    for comparison in matched["comparisons"]:
        fullName, loraName = comparison["a"], comparison["b"]
        if not (fullName.endswith(" full") and "LoRA" in loraName):
            continue  # SAM-vs-AdamW comparisons
        base = fullName.split()[0]
        loraFloor = min(floor[f"{base} LoRA r8"], floor[f"{base} LoRA r64"])
        floorDifference = loraFloor - floor[fullName]  # offset LoRA may leave unrecovered, at most
        for row in comparison["rows"]:
            rows.append({"comparison": f"{loraName} minus {fullName}", "fineTuneLoss": row["fineTuneLoss"],
                         "gap": row["difference"], "floorDifference": floorDifference,
                         "adjustedGap": row["difference"] - floorDifference})
    return rows


runs = seedAveragedStarcoderRuns()
results = {"floorAdjustedGaps": floorAdjustedGaps(), "profileChecks": [], "runs": [], "gaps": []}

print("1. Floor-adjusted gaps (LoRA minus full at matched StarCoder loss)")
for row in results["floorAdjustedGaps"]:
    print(f"  {row['comparison']:28s} ft {row['fineTuneLoss']:.3f}  gap {row['gap']:+.3f}  "
          f"floor difference {row['floorDifference']:+.3f}  adjusted {row['adjustedGap']:+.3f}")

for base in ["sam", "adamw"]:
    offsetProfile = perFileChange(json.loads((resultsDir / f"{base}_{OFFSET_RUN}.json").read_text())["eval"], base)
    damageProfile = runs[(base, "full", DAMAGE_HIGH_LR)][1] - runs[(base, "full", DAMAGE_LOW_LR)][1]
    print(f"\n{base}: offset profile mean {offsetProfile.mean():+.3f}; "
          f"correlation with damage profile {np.corrcoef(offsetProfile, damageProfile)[0, 1]:.2f}")

    # Check the nats conversion on runs whose change is almost all offset: attributable should match measured
    print("2a. Profile check: offset-attributable vs measured change, runs with almost no damage")
    checkRuns = {"DCLM constant 3e-5": perFileChange(json.loads((resultsDir / f"{base}_constant_dclm_lr3e-5.json").read_text())["eval"], base)}
    checkRuns.update({f"full {lr:g}": runs[(base, "full", lr)][1] for lr in [1e-5, 2e-5]})
    for name, change in checkRuns.items():
        fit = offsetAttributableChange(change, offsetProfile, damageProfile)
        results["profileChecks"].append({"base": base, "run": name, "measured": float(change.mean()), **fit})
        print(f"  {name:20s} measured {change.mean():+.3f}  offset-attributable {fit['offsetAttributable']:+.3f}")

    # Does LoRA's offset share fade as it learns more? Flat offset share + rising damage share = recovery kept
    print("2b. Offset share of each run's change, by learning rate")
    for (runBase, method, lr), (fineTuneLoss, change) in sorted(runs.items(), key=lambda item: (item[0][1], item[0][2])):
        if runBase != base or (method == "full" and lr > 1e-4):
            continue  # high-lr full FT is far from the matched region (and part of the damage profile)
        fit = offsetAttributableChange(change, offsetProfile, damageProfile)
        results["runs"].append({"base": base, "method": method, "lr": lr, "fineTuneLoss": fineTuneLoss,
                                "forgetting": float(change.mean()), **fit})
        print(f"  {method:9s} {lr:<7g} ft {fineTuneLoss:.3f}  forgetting {change.mean():+.3f}  "
              f"offset coef {fit['offsetCoefficient']:.2f} ({fit['offsetAttributable']:+.3f} [{fit['low']:+.3f}, {fit['high']:+.3f}])  "
              f"damage coef {fit['damageCoefficient']:.2f}")

    print("2c. LoRA minus nearest-loss full FT: how much of the gap is offset-shaped")
    fullRuns = [(loss, lr, change) for (runBase, method, lr), (loss, change) in runs.items() if runBase == base and method == "full"]
    for (runBase, method, lr), (loraLoss, loraChange) in sorted(runs.items()):
        if runBase != base or method == "full":
            continue
        fullLoss, fullLr, fullChange = min(fullRuns, key=lambda run: abs(run[0] - loraLoss))
        if abs(fullLoss - loraLoss) > MAX_LOSS_MISMATCH:
            continue  # no full FT run learned about as much
        gap = loraChange - fullChange
        fit = offsetAttributableChange(gap, offsetProfile, damageProfile)
        results["gaps"].append({"base": base, "lora": f"{method} {lr:g}", "full": f"full {fullLr:g}",
                                "loraFineTuneLoss": loraLoss, "fullFineTuneLoss": fullLoss, "gap": float(gap.mean()), **fit})
        print(f"  {method} {lr:g} (ft {loraLoss:.3f}) minus full {fullLr:g} (ft {fullLoss:.3f}): gap {gap.mean():+.3f}, "
              f"offset-attributable {fit['offsetAttributable']:+.3f} [{fit['low']:+.3f}, {fit['high']:+.3f}]")

Path(args.out).write_text(json.dumps(results, indent=1))
print(f"\nsaved {args.out}")
