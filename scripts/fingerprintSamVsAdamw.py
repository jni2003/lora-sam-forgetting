# AI generated script to test if sam's lower forgetting is less damage or more offset recovery
"""Is SAM's lower forgetting less damage, or the same damage with more of the checkpoint offset recovered?

The released checkpoints sit ~0.3 nats above a nearby lower-loss point on held-out DCLM, so measured forgetting =
offset recovery (negative) + damage from learning code (positive). Where both bases' forgettings are below 0, the
SAM-vs-AdamW gap could be either. The per-file fingerprint (src/offsetFingerprint.py, src/pairedFingerprint.py)
splits each same-rate pair's gap into an offset part and a damage part.

Steps, for one model size (one results directory):
1. Per base, an offset profile (per-file DCLM change of constant-lr 3e-6 DCLM training) and a damage profile
   (full FT at the highest stable rate minus full FT 2e-5), seeds averaged.
2. Transfer checks (thresholds fixed in decision-log.md, 2026-12-10, from the 60M values): if any fails, the method
   doesn't transfer to this size and no verdict is given.
3. Each run: forgetting, offset-attributable nats (with its own base's profiles) and damage part.
4. Each same-rate pair whose StarCoder losses match within MAX_LOSS_MISMATCH: AdamW minus SAM gap, offset part and
   damage part with 95% paired-bootstrap intervals, and the rule's verdict. Other same-rate pairs are reported
   with no verdict.

Usage:  python -m scripts.fingerprintSamVsAdamw --results-dir results/150m --out results/150m/fingerprintSamVsAdamw.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src.offsetFingerprint import offsetAttributableChange
from src.pairedFingerprint import classifyPair, pairedSplit

BASES = ("sam", "adamw")
NUM_FILES = 100  # held-out DCLM files in every eval's lossPerFile
OFFSET_RUN = "constant_dclm_lr3e-6"  # smallest constant-lr DCLM step: offset repair with the least DCLM-specific learning
OFFSET_CHECK_RUN = "constant_dclm_lr3e-5"  # second offset run: its profile should reproduce OFFSET_RUN's
DAMAGE_LOW_LR = 2e-5  # low-lr full FT sits at the offset floor, so subtracting it leaves the damage shape
# Same-rate pairs only count when they learned about equally much; never interpolate per-file changes between rates
MAX_LOSS_MISMATCH = 0.025
# Transfer thresholds, fixed before running from the 60M values (offset reproducibility 0.98; offset-damage
# correlation 0.29 / 0.45; attributable-vs-measured disagreement 0.001-0.039)
MIN_OFFSET_REPRODUCIBILITY = 0.90
MAX_PROFILE_CORRELATION = 0.70  # above this the two shapes are too collinear to separate
MAX_CHECK_DISAGREEMENT = 0.06  # ≈ 1.5x the 60M worst


def loadPerFileChange(evaluation, baseEval): # held-out DCLM loss per file minus the base model's, shape (NUM_FILES,)
    run = evaluation["dclm_heldout"]["lossPerFile"]
    baseLosses = baseEval["dclm_heldout"]["lossPerFile"]
    return np.array([run[str(i)] - baseLosses[str(i)] for i in range(NUM_FILES)])


def seedAveragedStarcoderRuns(resultsDir, baseEvals): # {(base, method, lr): (fineTuneLoss, per-file change)}, seeds averaged; exclusions as in scripts/matchedLoss.py
    seedsByRun = {}
    for path in sorted(resultsDir.glob("*.json")):
        run = json.loads(path.read_text())
        if "args" not in run or "starcoder" not in run["args"].get("train_data", ""):
            continue  # base evals, analysis outputs and DCLM-trained controls
        base = path.stem.split("_")[0]
        fineTuneLoss = run["eval"]["starcoder_val"]["loss"]
        if fineTuneLoss > baseEvals[base]["starcoder_val"]["loss"]:
            continue  # diverged: worse on StarCoder than before fine-tuning
        rank = run["args"]["lora_rank"]
        method = "full" if rank is None else f"LoRA r{rank}"
        change = loadPerFileChange(run["eval"], baseEvals[base])
        seedsByRun.setdefault((base, method, run["args"]["lr"]), []).append((fineTuneLoss, change))
    return {key: (float(np.mean([seed[0] for seed in seeds])), np.mean([seed[1] for seed in seeds], axis=0))
            for key, seeds in seedsByRun.items()}


def loadControlChange(resultsDir, baseEvals, base, runName): # per-file change of a constant-lr DCLM control run
    evaluation = json.loads((resultsDir / f"{base}_{runName}.json").read_text())["eval"]
    return loadPerFileChange(evaluation, baseEvals[base])


def buildProfiles(resultsDir, baseEvals, runs, base): # dict with this base's offset and damage profiles and the full FT rate behind the damage
    # Highest stable full FT rate: the strongest damage on this base (unstable runs were already dropped)
    damageHighLr = max(lr for runBase, method, lr in runs if runBase == base and method == "full")
    return {
        "offset": loadControlChange(resultsDir, baseEvals, base, OFFSET_RUN),
        "offsetCheck": loadControlChange(resultsDir, baseEvals, base, OFFSET_CHECK_RUN),
        "damage": runs[(base, "full", damageHighLr)][1] - runs[(base, "full", DAMAGE_LOW_LR)][1],
        "damageHighLr": damageHighLr,
    }


def transferChecks(profiles, runs): # (list of check rows, whether every check passes) for both bases
    rows = []
    for base in BASES:
        offsetProfile, damageProfile = profiles[base]["offset"], profiles[base]["damage"]
        reproducibility = float(np.corrcoef(offsetProfile, profiles[base]["offsetCheck"])[0, 1])
        profileCorrelation = float(np.corrcoef(offsetProfile, damageProfile)[0, 1])
        rows.append({"base": base, "check": "offset profile 3e-6 vs 3e-5 correlation", "value": reproducibility,
                     "passes": reproducibility >= MIN_OFFSET_REPRODUCIBILITY})
        rows.append({"base": base, "check": "offset vs damage profile correlation", "value": profileCorrelation,
                     "passes": profileCorrelation <= MAX_PROFILE_CORRELATION})
        # Runs that are almost all offset: their offset-attributable nats should reproduce the measured change
        nearlyOffsetRuns = {"DCLM constant 3e-5": profiles[base]["offsetCheck"], "full 2e-5": runs[(base, "full", DAMAGE_LOW_LR)][1]}
        for name, change in nearlyOffsetRuns.items():
            fit = offsetAttributableChange(change, offsetProfile, damageProfile)
            disagreement = abs(fit["offsetAttributable"] - float(change.mean()))
            rows.append({"base": base, "check": f"{name}: |offset-attributable - measured|", "value": disagreement,
                         "measured": float(change.mean()), "offsetAttributable": fit["offsetAttributable"],
                         "passes": disagreement <= MAX_CHECK_DISAGREEMENT})
    return rows, all(row["passes"] for row in rows)


def splitEveryRun(profiles, runs): # one row per seed-averaged run: forgetting, offset-attributable (with its interval) and damage part
    rows = []
    for (base, method, lr), (fineTuneLoss, change) in sorted(runs.items(), key=lambda item: (item[0][1], item[0][2], item[0][0])):
        fit = offsetAttributableChange(change, profiles[base]["offset"], profiles[base]["damage"])
        forgetting = float(change.mean())
        rows.append({"base": base, "method": method, "lr": lr, "fineTuneLoss": fineTuneLoss, "forgetting": forgetting,
                     **fit, "damagePart": forgetting - fit["offsetAttributable"]})
    return rows


def splitSameRatePairs(profiles, runs, shouldClassify): # one row per same-rate SAM/AdamW pair: AdamW-minus-SAM split, intervals and verdict
    rows = []
    for method, lr in sorted({(method, lr) for _, method, lr in runs}):
        if ("sam", method, lr) not in runs or ("adamw", method, lr) not in runs:
            continue  # one side diverged or was never run
        samLoss, samChange = runs[("sam", method, lr)]
        adamwLoss, adamwChange = runs[("adamw", method, lr)]
        pair = pairedSplit((adamwChange, profiles["adamw"]["offset"], profiles["adamw"]["damage"]),
                           (samChange, profiles["sam"]["offset"], profiles["sam"]["damage"]))
        isLossMatched = abs(adamwLoss - samLoss) <= MAX_LOSS_MISMATCH
        verdict = classifyPair(pair) if isLossMatched and shouldClassify else None
        rows.append({"method": method, "lr": lr, "samFineTuneLoss": samLoss, "adamwFineTuneLoss": adamwLoss,
                     "isLossMatched": isLossMatched, **pair, "verdict": verdict})
    return rows


def formatInterval(row, name): # "+0.050 [+0.030, +0.070]"
    return f"{row[name]:+.3f} [{row[f'{name}Low']:+.3f}, {row[f'{name}High']:+.3f}]"


parser = argparse.ArgumentParser()
parser.add_argument("--results-dir", required=True, help="one model size's results, e.g. results/150m or results (60M)")
# No default: a default output path once overwrote results/matchedLoss.json
parser.add_argument("--out", required=True, help="JSON file to write, e.g. results/150m/fingerprintSamVsAdamw.json")
args = parser.parse_args()
resultsDir = Path(args.results_dir)
baseEvals = {base: json.loads((resultsDir / f"base_eval_{base}.json").read_text())["datasets"] for base in BASES}
runs = seedAveragedStarcoderRuns(resultsDir, baseEvals)
profiles = {base: buildProfiles(resultsDir, baseEvals, runs, base) for base in BASES}

# 1-2. Profiles and transfer checks, printed before any verdict
print(f"Results: {resultsDir}")
for base in BASES:
    print(f"  {base}: damage profile = full {profiles[base]['damageHighLr']:g} minus full {DAMAGE_LOW_LR:g}; "
          f"offset profile mean {profiles[base]['offset'].mean():+.3f}")
checks, doesMethodTransfer = transferChecks(profiles, runs)
print("Transfer checks (fail → no verdict)")
for check in checks:
    print(f"  {check['base']:5s} {check['check']:50s} {check['value']:.3f}  {'ok' if check['passes'] else 'FAILS'}")
if not doesMethodTransfer:
    print("The method doesn't transfer to these results: per-pair splits below are reported without verdicts.")

# 3. Every run's split
runRows = splitEveryRun(profiles, runs)
print("\nRuns: forgetting = offset-attributable + damage part")
for row in runRows:
    print(f"  {row['base']:5s} {row['method']:9s} {row['lr']:<7g} ft {row['fineTuneLoss']:.3f}  forgetting {row['forgetting']:+.3f}  "
          f"offset {row['offsetAttributable']:+.3f} [{row['low']:+.3f}, {row['high']:+.3f}]  damage {row['damagePart']:+.3f}")

# 4. Same-rate pairs, AdamW minus SAM
pairRows = splitSameRatePairs(profiles, runs, doesMethodTransfer)
for isLossMatched, heading in [(True, f"Same-rate pairs within {MAX_LOSS_MISMATCH} StarCoder loss (AdamW minus SAM)"),
                               (False, "Same-rate pairs outside the loss match: reported, no verdict")]:
    print(f"\n{heading}")
    for row in [row for row in pairRows if row["isLossMatched"] == isLossMatched]:
        print(f"  {row['method']:9s} {row['lr']:<7g} ft {row['samFineTuneLoss']:.3f}/{row['adamwFineTuneLoss']:.3f}  "
              f"gap {formatInterval(row, 'gap')}  offset {formatInterval(row, 'offsetPart')}  "
              f"damage {formatInterval(row, 'damagePart')}  → {row['verdict']}")

results = {"resultsDir": str(resultsDir), "maxLossMismatch": MAX_LOSS_MISMATCH, "doesMethodTransfer": doesMethodTransfer,
           "damageHighLr": {base: profiles[base]["damageHighLr"] for base in BASES},
           "checks": checks, "runs": runRows, "pairs": pairRows}
Path(args.out).write_text(json.dumps(results, indent=1))
print(f"\nsaved {args.out}")
