# AI generated script to answer the output kl questions
"""Does output KL predict forgetting across methods? Questions (a)–(c), decision log Dec 9 (RL's Razor; Shenfeld, Pari & Agrawal 2025).

(a) Within each base, do full FT, LoRA r8 and LoRA r64 forget the same at the same StarCoder KL(π0‖π) (one curve),
    or does each method get its own curve, as with intruder counts?
(b) SAM vs AdamW at matched StarCoder loss, per method: what share of SAM's lower forgetting does its KL explain?
(c) LoRA vs full FT at matched StarCoder loss, per base: what share of LoRA's higher forgetting does its KL explain?
Rules and thresholds live in src/outputKlAnalysis.py. Matched-loss points use each setting's Pareto frontier
(src/frontier.py), as in scripts/matchedLoss.py.

Forgetting axes ("measures"), all reported:
- measured: held-out DCLM loss − base's (run JSON, 20M tokens), as everywhere else;
- offsetCorrected: measured − the offset-attributable part from results/offsetVsForgetting.json (only the runs it
  covers: all LoRA, full FT ≤ 1e-4); removes the checkpoint-offset recovery every run includes;
- dclmKl: KL(π0‖π) on DCLM rows, how far the pretraining-data predictions moved either way; (a) only.
The six DCLM-trained controls set each base's offset KL threshold (src/outputKlAnalysis.OFFSET_KL_MULTIPLE).
That pre-registered rule takes the largest control KL, which is the lr 5e-4 DCLM run's (0.82 SAM / 0.97 AdamW,
~3x the constant-lr runs): that run also learns DCLM, so its KL is more than offset repair, and with it every
comparison falls in the "offset regime". --offset-controls constant uses only the constant-lr runs, the project's
offset reference elsewhere (scripts/offsetVsForgetting.py). That variant was chosen after seeing the data, so it is
exploratory; report it as such.

Repaired bases (decision log Dec 14, Rule O): --offset-controls none. The repaired bases were continued on DCLM
until the checkpoint offset was gone (scripts/repairBase.py), so every run's forgetting is damage and there is
nothing to flag: no offset regime, no offsetCorrected axis, no DCLM controls. Those runs have one seed each, so
--kl-noise supplies the KL noise floor, taken from the released bases' 4-seed settings (seed effects don't depend
on the repair). Methods are read from the runs, so the repaired rank sweep (r4–r64) is covered.

Usage (laptop, after the CPU job):  python -m scripts.analyzeOutputKl --out results/outputKlAnalysis.json
Repaired:  python -m scripts.analyzeOutputKl --kl results/repaired/outputKl40m.json
           --results-dir results/long/starcoder_60m_fresh40m_repaired --offset-controls none --kl-noise 0.0154
           --out results/repaired/outputKlAnalysis40m.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src.frontier import forgettingAtLoss, paretoFrontier, sharedLosses
from src.outputKlAnalysis import (MIN_MATCHED_LOSS_GAP, OFFSET_KL_MULTIPLE, explainedShare, matchedKlGaps,
                                  oneCurveVerdict, quadraticRSquared, shareVerdict, spearman)

LOSS_STEP = 0.05  # matched fine-tuning losses: same grid as scripts/matchedLoss.py
BASES = ["sam", "adamw"]

parser = argparse.ArgumentParser()
parser.add_argument("--kl", default="results/outputKl.json", help="output of scripts/outputKl.py")
parser.add_argument("--results-dir", default="results", help="holds <run>.json, base_eval_<base>.json, offsetVsForgetting.json")
parser.add_argument("--kl-key", default="klBaseTuned", choices=["klBaseTuned", "klTunedBase"],
                    help="KL direction; klBaseTuned = KL(π0‖π), the pre-registered headline")
parser.add_argument("--offset-controls", default="all", choices=["all", "constant", "none"],
                    help="controls that set the offset KL threshold: all six (pre-registered), constant-lr only "
                         "(exploratory), or none (repaired bases: no offset to flag)")
parser.add_argument("--kl-noise", type=float, default=None,
                    help="KL noise floor to use instead of the 4-seed settings' SD (repaired bases have one seed per setting)")
parser.add_argument("--out", default="results/outputKlAnalysis.json")
args = parser.parse_args()
resultsDir = Path(args.results_dir)


def loadRuns(): # (StarCoder runs, DCLM controls): lists of per-run dicts with base, method, lr, losses and both KLs
    klRuns = json.loads(Path(args.kl).read_text())["runs"]
    baseEval = {base: json.loads((resultsDir / f"base_eval_{base}.json").read_text())["datasets"] for base in BASES}
    starcoderRuns, controls = [], []
    for runName, klRun in klRuns.items():
        run = json.loads((resultsDir / f"{runName}.json").read_text())
        base = klRun["base"]
        rank = run["args"]["lora_rank"]
        record = {"name": runName, "base": base, "method": "full" if rank is None else f"LoRA r{rank}",
                  "lr": run["args"]["lr"], "fineTuneLoss": run["eval"]["starcoder_val"]["loss"],
                  "forgetting": run["eval"]["dclm_heldout"]["loss"] - baseEval[base]["dclm_heldout"]["loss"],
                  "starcoderKl": klRun["starcoder_val"][args.kl_key]["mean"], "dclmKl": klRun["dclm_heldout"][args.kl_key]["mean"],
                  "starcoderKlOtherDirection": klRun["starcoder_val"]["klTunedBase" if args.kl_key == "klBaseTuned" else "klBaseTuned"]["mean"]}
        if "starcoder" not in run["args"]["train_data"]:
            controls.append(record)
        elif record["fineTuneLoss"] <= baseEval[base]["starcoder_val"]["loss"]:  # diverged runs left out, as in matchedLoss.py
            starcoderRuns.append(record)
    return starcoderRuns, controls


def seedAveraged(runs): # {(base, method, lr): averaged values + seed count + seed SD of StarCoder KL}
    groups = {}
    for run in runs:
        groups.setdefault((run["base"], run["method"], run["lr"]), []).append(run)
    averaged = {}
    for key, seeds in groups.items():
        averaged[key] = {field: float(np.mean([seed[field] for seed in seeds]))
                         for field in ["fineTuneLoss", "forgetting", "starcoderKl", "dclmKl"]}
        averaged[key]["numSeeds"] = len(seeds)
        averaged[key]["starcoderKlSeedSd"] = float(np.std([seed["starcoderKl"] for seed in seeds], ddof=1)) if len(seeds) > 1 else None
    return averaged


def addOffsetCorrected(averaged): # adds "offsetCorrected" forgetting to the settings offsetVsForgetting.json covers
    fingerprints = json.loads((resultsDir / "offsetVsForgetting.json").read_text())["runs"]
    for fingerprint in fingerprints:
        key = (fingerprint["base"], fingerprint["method"], fingerprint["lr"])
        if key in averaged:
            averaged[key]["offsetCorrected"] = averaged[key]["forgetting"] - fingerprint["offsetAttributable"]


def sweep(averaged, base, method, measure): # [(StarCoder KL, forgetting measure)] for one setting, runs lacking the measure skipped
    return sorted((point["starcoderKl"], point[measure]) for (b, m, _), point in averaged.items()
                  if b == base and m == method and measure in point)


def frontierWithKl(averaged, base, method, measure): # (Pareto frontier of (fine-tuning loss, forgetting), {frontier point: KL})
    points = {(point["fineTuneLoss"], point[measure]): point["starcoderKl"] for (b, m, _), point in averaged.items()
              if b == base and m == method and measure in point}
    return paretoFrontier(list(points)), points


def matchedLossShares(averaged, reference, other, measure, klNoise, offsetKlThreshold): # rows of (b)/(c) at shared fine-tuning losses
    referenceFrontier, referenceKls = frontierWithKl(averaged, *reference, measure)
    otherFrontier, otherKls = frontierWithKl(averaged, *other, measure)
    if not referenceFrontier or not otherFrontier:
        return []
    rows = []
    for loss in sharedLosses(referenceFrontier, otherFrontier, LOSS_STEP):
        # KL at a matched loss is interpolated along the same frontier runs as the forgetting
        referenceKl = forgettingAtLoss([(ft, referenceKls[(ft, f)]) for ft, f in referenceFrontier], loss)
        otherKl = forgettingAtLoss([(ft, otherKls[(ft, f)]) for ft, f in otherFrontier], loss)
        referenceForgetting, otherForgetting = forgettingAtLoss(referenceFrontier, loss), forgettingAtLoss(otherFrontier, loss)
        row = {"fineTuneLoss": loss, "referenceKl": referenceKl, "otherKl": otherKl, "referenceForgetting": referenceForgetting,
               "otherForgetting": otherForgetting, "gap": otherForgetting - referenceForgetting,
               "isOffsetRegime": referenceKl < offsetKlThreshold[reference[0]] or otherKl < offsetKlThreshold[other[0]]}
        row["isAsked"] = abs(row["gap"]) >= MIN_MATCHED_LOSS_GAP and not row["isOffsetRegime"]
        if row["isAsked"]:
            share = explainedShare(sweep(averaged, *reference, measure), referenceKl, referenceForgetting, otherKl, otherForgetting, klNoise)
            row.update(share, verdict=shareVerdict(share))
        rows.append(row)
    return rows


def printShareRows(title, rows): # one line per matched loss: KLs, forgetting gap, share and verdict where asked
    print(f"\n{title}" + ("" if rows else ": fine-tuning losses never overlap"))
    for row in rows:
        reason = "offset regime" if row["isOffsetRegime"] else f"gap below {MIN_MATCHED_LOSS_GAP}"
        outcome = (f"share {row['share']:+.2f}{' (' + row['bound'] + ' bound)' if row['bound'] else ''}"
                   f"{' (KL difference within noise)' if row['isKlDifferenceNoise'] else ''} → {row['verdict']}"
                   if row["isAsked"] else f"not asked: {reason}")
        print(f"  ft {row['fineTuneLoss']:.3f}  KL ref {row['referenceKl']:.4f} other {row['otherKl']:.4f}  "
              f"gap {row['gap']:+.3f}  {outcome}")


def methodOrder(method): # sort key: full first, then LoRA by rank ("LoRA r16" after "LoRA r4", not before)
    return 0 if method == "full" else int(method.removeprefix("LoRA r"))


starcoderRuns, controls = loadRuns()
averaged = seedAveraged(starcoderRuns)
isOffsetFlagged = args.offset_controls != "none"
if isOffsetFlagged:
    addOffsetCorrected(averaged)
methods = sorted({run["method"] for run in starcoderRuns}, key=methodOrder)
loraMethods = [method for method in methods if method != "full"]
# offsetCorrected exists only where offsetVsForgetting.json covers the runs (released bases)
forgettingMeasures = ["forgetting", "offsetCorrected"] if isOffsetFlagged else ["forgetting"]

# Noise and thresholds, both fixed by rule before the job
if args.kl_noise is None:
    fourSeedSds = [point["starcoderKlSeedSd"] for point in averaged.values() if point["numSeeds"] >= 4]
    assert fourSeedSds, "no setting with 4 seeds: pass --kl-noise (the released bases' value is in results/outputKlAnalysis.json)"
    klNoise = max(fourSeedSds)
else:
    klNoise = args.kl_noise
if isOffsetFlagged:
    thresholdControls = [c for c in controls if args.offset_controls == "all" or "constant" in c["name"]]
    offsetKlThreshold = {base: OFFSET_KL_MULTIPLE * max(c["starcoderKl"] for c in thresholdControls if c["base"] == base)
                         for base in BASES}
else:
    offsetKlThreshold = {base: 0.0 for base in BASES}  # a KL is never below 0, so no point is in the offset regime
results = {"settings": vars(args), "klNoise": klNoise, "offsetKlThreshold": offsetKlThreshold,
           "controls": controls, "settingsAveraged": [{"base": b, "method": m, "lr": lr, **point} for (b, m, lr), point in averaged.items()],
           "a": {}, "b": {}, "c": {}}
noiseSource = "4-seed settings, max seed SD" if args.kl_noise is None else "--kl-noise"
print(f"KL key {args.kl_key}; KL noise floor {klNoise:.4f} ({noiseSource}); "
      f"offset KL threshold " + ", ".join(f"{base} {value:.4f}" for base, value in offsetKlThreshold.items()))
print("seed SDs of StarCoder KL: " + ", ".join(f"{b} {m} {lr:g} ({point['numSeeds']}) {point['starcoderKlSeedSd']:.4f}"
                                              for (b, m, lr), point in averaged.items() if point["numSeeds"] > 1))
directionRho = spearman([run["starcoderKl"] for run in starcoderRuns], [run["starcoderKlOtherDirection"] for run in starcoderRuns])
results["directionSpearman"] = directionRho
print(f"rank agreement of the two KL directions over all runs (Spearman): {directionRho:.3f}")

# (a) One curve or one per method: matched-KL gaps within each base, plus pooled vs per-method quadratic fits
for measure in forgettingMeasures + ["dclmKl"]:
    print(f"\n=== (a) forgetting axis: {measure} ===")
    comparisons = []
    for base in BASES:
        for index, methodA in enumerate(methods):
            for methodB in methods[index + 1:]:
                sweepA, sweepB = sweep(averaged, base, methodA, measure), sweep(averaged, base, methodB, measure)
                gaps = matchedKlGaps(sweepA, sweepB, offsetKlThreshold[base]) if sweepA and sweepB else []
                verdict = oneCurveVerdict(gaps) if gaps else "KL ranges don't overlap"
                comparisons.append({"base": base, "a": methodA, "b": methodB, "gaps": gaps, "verdict": verdict})
                print(f"{base} {methodA} vs {methodB}: {verdict}")
                for gap in gaps:
                    print(f"  KL {gap['kl']:.4f}  {methodA} {gap['forgettingA']:+.3f}  {methodB} {gap['forgettingB']:+.3f}  "
                          f"gap {gap['gap']:+.3f}{'  (offset regime)' if gap['isOffsetRegime'] else ''}")
    pointsByMethod = {method: [point for base in BASES for point in sweep(averaged, base, method, measure)] for method in methods}
    allPoints = [point for points in pointsByMethod.values() for point in points]
    fit = quadraticRSquared(pointsByMethod)
    rho = spearman([kl for kl, _ in allPoints], [value for _, value in allPoints])
    results["a"][measure] = {"comparisons": comparisons, "quadraticRSquared": fit, "spearman": rho}
    print(f"quadratic fit R²: one curve for all {fit['pooled']:.2f}, one per method {fit['perGroup']:.2f}; Spearman {rho:.2f}")

# (b) SAM vs AdamW and (c) LoRA vs full FT at matched StarCoder loss; dclmKl is a KL, not a forgetting, so (a) only
for measure in forgettingMeasures:
    print(f"\n=== (b), (c) forgetting axis: {measure} ===")
    results["b"][measure] = {}
    for method in methods:
        rows = matchedLossShares(averaged, ("adamw", method), ("sam", method), measure, klNoise, offsetKlThreshold)
        results["b"][measure][method] = rows
        printShareRows(f"(b) {method}: SAM (other) vs AdamW (reference)", rows)
    results["c"][measure] = {}
    for base in BASES:
        for method in loraMethods:
            rows = matchedLossShares(averaged, (base, "full"), (base, method), measure, klNoise, offsetKlThreshold)
            results["c"][measure][f"{base} {method}"] = rows
            printShareRows(f"(c) {base}: {method} (other) vs full (reference)", rows)

Path(args.out).write_text(json.dumps(results, indent=1))
print(f"\nsaved {args.out}")
