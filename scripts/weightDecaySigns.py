# AI generated script to run weight decay sign test for sam and adamw
"""Is the ~0.3-nat checkpoint offset a weight-decay relaxation? Sign tests on both base models (src/weightSigns.py).

Part 1: the DCLM loss gradient at each base, from two equal halves of the first --rows rows of held-out DCLM; per
weight group, the share of weights whose gradient has the opposite sign to the weight (weight-decay steady state
predicts well above 0.5), with the halves' sign agreement as the power check.
Part 2: for each fine-tuned checkpoint in --updates, Δ = tuned − base; per group, the share of weights that moved in
their own sign's direction (a weight-decay relaxation predicts well above 0.5). Each update is compared with the base
named by its folder prefix (sam_… → olmo-<size>-sam).
Rules and bands were fixed in the decision log (2026-12-10) before this ran; the log lines print the deciding group.

Usage (cluster, CPU partition):
    python -u -m scripts.weightDecaySigns --updates checkpoints/finetuned/{sam,adamw}_constant_dclm_lr{3e-5,3e-6} \
        checkpoints/finetuned/{sam,adamw}_full_lr1e-5 --out results/weightDecaySigns.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import LlamaForCausalLM

from src.convert import load_olmo_as_llama
from src.weightSigns import ATTENTION_MLP, gradientSignStats, halfGradients, updateSignStats

parser = argparse.ArgumentParser()
parser.add_argument("--base-dir", default="checkpoints", help="folder holding olmo-<size>-{sam,adamw}")
parser.add_argument("--model-size", default="60m", help="size of the base pair: 60m or 150m")
parser.add_argument("--data", default="data/dclm_heldout.npy", help="pretraining-distribution rows for Part 1")
parser.add_argument("--rows", type=int, default=1024,
                    help="first rows of --data, split into two halves (the file is shuffled, so a prefix samples all files)")
parser.add_argument("--updates", nargs="*", default=[], help="fine-tuned checkpoint folders for Part 2, named <base>_...")
parser.add_argument("--out", default="results/weightDecaySigns.json")
args = parser.parse_args()


def weightsOf(model): # {parameter name: detached weight}
    return {name: parameter.detach() for name, parameter in model.named_parameters()}


def formatFraction(value): # three decimals, or "n/a" for a group with nothing counted
    return "n/a" if value is None else f"{value:.3f}"


rows = torch.from_numpy(np.load(args.data)[:args.rows].astype(np.int64))
results = {"modelSize": args.model_size, "data": args.data, "rows": len(rows), "gradientSigns": {}, "updateSigns": {}}
for base in ["sam", "adamw"]:
    # Part 1: gradient signs at the base, from two halves of the rows
    started = time.time()
    baseModel = load_olmo_as_llama(f"{args.base_dir}/olmo-{args.model_size}-{base}")
    halfA, halfB = halfGradients(baseModel, rows)
    baseWeights = weightsOf(baseModel)
    results["gradientSigns"][base] = gradientSignStats(baseWeights, halfA, halfB)
    deciding = results["gradientSigns"][base][ATTENTION_MLP]
    print(f"{base} gradient ({time.time() - started:.0f} s): {ATTENTION_MLP} opposite {formatFraction(deciding['oppositeFraction'])}, "
          f"coherent {formatFraction(deciding['oppositeFractionCoherent'])}, halves agree {formatFraction(deciding['splitHalfAgreement'])}",
          flush=True)
    del halfA, halfB

    # Part 2: update signs of this base's fine-tuned checkpoints
    for updateDir in sorted(args.updates):
        runName = Path(updateDir).name
        if runName.split("_")[0] != base:
            continue
        tunedWeights = weightsOf(LlamaForCausalLM.from_pretrained(updateDir))
        assert tunedWeights.keys() == baseWeights.keys(), f"{runName}'s parameters don't line up with base {base}'s"
        results["updateSigns"][runName] = updateSignStats(baseWeights, tunedWeights)
        print(f"  {runName}: {ATTENTION_MLP} same sign {formatFraction(results['updateSigns'][runName][ATTENTION_MLP]['sameSignFraction'])}",
              flush=True)
    del baseModel, baseWeights

# Every group, both parts, for the log
groups = list(results["gradientSigns"]["sam"])
print(f"\n{'group':14s}" + "".join(f"  {base} opp/coh/agree" for base in ["sam", "adamw"]))
for group in groups:
    print(f"{group:14s}" + "".join(
        f"  {formatFraction(results['gradientSigns'][base][group]['oppositeFraction'])}/"
        f"{formatFraction(results['gradientSigns'][base][group]['oppositeFractionCoherent'])}/"
        f"{formatFraction(results['gradientSigns'][base][group]['splitHalfAgreement'])}" for base in ["sam", "adamw"]))
for runName, stats in results["updateSigns"].items():
    print(f"{runName:32s} same sign: " + ", ".join(f"{group} {formatFraction(stats[group]['sameSignFraction'])}" for group in groups))

Path(args.out).write_text(json.dumps(results, indent=1))
print(f"saved {args.out}")
