# AI generated script locating which parameter group is responsible for the loss drop from small finetuning steps
"""Which parameter group carries the loss drop that a few small fine-tuning steps produce on the base models.

Full fine-tuning at a constant, very small learning rate (3e-6 or 3e-5, 151 steps) lowers the base models'
loss on held-out DCLM by ~0.3 and on StarCoder by ~0.4, too fast and too broad to be learning new content.
To locate it: start from the base weights, copy in one group's weights from the fine-tuned model (embeddings,
output layer, norms, or attention/MLP matrices), and measure how much of the full drop that group alone recovers.

The same copy test on StarCoder-trained runs says where full fine-tuning's code learning sits, e.g. whether it
learns mostly through the output layer, which LoRA (attention/MLP only) cannot change. Groups can interact, so
each group is also left out (everything else copied): "all but the output layer and embeddings" is the part of
full fine-tuning's update that LoRA's parameters could hold.

Usage (cluster, CPU partition; forward passes only):
    python -u -m scripts.localizeRepair --runs checkpoints/finetuned/*_constant_dclm_* --out results/localizeRepair.json
    python -u -m scripts.localizeRepair --runs checkpoints/finetuned/{sam,adamw}_full_lr{1e-5,2e-5,5e-5,1e-4,3e-4} \
        --rows 128 --out results/localizeLearning.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import LlamaForCausalLM

from src.convert import load_olmo_as_llama
from src.evaluate import row_losses

MATRIX_TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
PARAMETER_GROUPS = {"embeddings": ["embed_tokens"], "outputLayer": ["lm_head"], "norms": ["norm"],
                    "attentionAndMlp": MATRIX_TYPES}  # same groups as scripts/curvatureAlongUpdate.py

parser = argparse.ArgumentParser()
parser.add_argument("--runs", nargs="+", required=True, help="fine-tuned checkpoint folders")
parser.add_argument("--base-dir", default="checkpoints", help="folder holding olmo-60m-{sam,adamw}")
parser.add_argument("--eval-data", nargs="+", default=["data/dclm_heldout.npy", "data/starcoder_val.npy"])
parser.add_argument("--rows", type=int, default=64, help="rows per eval file (the first rows are a random sample of all files)")
parser.add_argument("--batch-size", type=int, default=4)
parser.add_argument("--out", default="results/localizeRepair.json")
args = parser.parse_args()


def groupOf(name): # the one parameter group a weight belongs to
    matches = [group for group, keys in PARAMETER_GROUPS.items() if any(key in name for key in keys)]
    if len(matches) != 1:
        raise ValueError(f"{name} matches groups {matches}; PARAMETER_GROUPS needs exactly one")
    return matches[0]


def lossesByFile(model, evalRows, device): # {eval file stem: mean loss on its rows}
    return {stem: float(row_losses(model, rows, args.batch_size, device).mean()) for stem, rows in evalRows.items()}


@torch.no_grad()
def lossesWithGroupsCopied(baseModel, tunedWeights, groups, evalRows, device): # losses of the base with these groups' weights replaced; restores them
    parameters = dict(baseModel.named_parameters())
    names = [name for name in parameters if groupOf(name) in groups]
    originalWeights = {name: parameters[name].clone() for name in names}
    for name in names:
        parameters[name].copy_(tunedWeights[name])
    losses = lossesByFile(baseModel, evalRows, device)
    for name in names:
        parameters[name].copy_(originalWeights[name])
    return losses


def relativeChange(baseModel, tunedWeights, group): # ‖W_tuned − W_base‖ / ‖W_base‖ over the group's weights
    pairs = [(weight.detach(), tunedWeights[name]) for name, weight in baseModel.named_parameters() if groupOf(name) == group]
    changeNorm = sum(((tuned - base) ** 2).sum().item() for base, tuned in pairs) ** 0.5
    baseNorm = sum((base ** 2).sum().item() for base, _ in pairs) ** 0.5
    return changeNorm / baseNorm


device = "cuda" if torch.cuda.is_available() else "cpu"
evalRows = {Path(path).stem: np.load(path)[: args.rows] for path in args.eval_data}
startTime = time.time()
results = {"settings": {key: value for key, value in vars(args).items() if key != "runs"}, "bases": {}, "runs": {}}
currentBase = None
for runDir in sorted(args.runs):  # sorted, so runs on the same base come together and each base loads once
    runName = Path(runDir).name
    base = runName.split("_")[0]
    if base != currentBase:
        baseModel = load_olmo_as_llama(f"{args.base_dir}/olmo-60m-{base}").to(device).eval()
        results["bases"][base] = lossesByFile(baseModel, evalRows, device)
        currentBase = base
    baseLosses = results["bases"][base]

    tunedModel = LlamaForCausalLM.from_pretrained(runDir).to(device).eval()
    tunedLosses = lossesByFile(tunedModel, evalRows, device)
    tunedWeights = {name: weight.detach() for name, weight in tunedModel.named_parameters()}
    run = {"base": base, "fullChange": {stem: tunedLosses[stem] - baseLosses[stem] for stem in evalRows}, "groups": {}}

    # One group at a time: what fraction of the full drop does copying only that group recover?
    for group in PARAMETER_GROUPS:
        losses = lossesWithGroupsCopied(baseModel, tunedWeights, [group], evalRows, device)
        run["groups"][group] = {"relativeWeightChange": relativeChange(baseModel, tunedWeights, group),
                                "change": {stem: losses[stem] - baseLosses[stem] for stem in evalRows}}
    # Leave one group out (copy the rest): what is lost without it, interactions with other groups included
    leaveOuts = {group: [group] for group in PARAMETER_GROUPS}
    leaveOuts["embeddingsAndOutputLayer"] = ["embeddings", "outputLayer"]  # what LoRA on attention/MLP can't change
    run["allBut"] = {}
    for name, leftOut in leaveOuts.items():
        losses = lossesWithGroupsCopied(baseModel, tunedWeights, [g for g in PARAMETER_GROUPS if g not in leftOut], evalRows, device)
        run["allBut"][name] = {stem: losses[stem] - baseLosses[stem] for stem in evalRows}
    results["runs"][runName] = run

    print(f"run {runName}: full change " + ", ".join(f"{stem} {change:+.4f}" for stem, change in run["fullChange"].items()))
    for group, summary in run["groups"].items():
        print(f"  only {group:16s} (relative weight change {summary['relativeWeightChange']:.2e}): "
              + ", ".join(f"{stem} {change:+.4f}" for stem, change in summary["change"].items()))
    for name, change in run["allBut"].items():
        print(f"  all but {name:24s}: " + ", ".join(f"{stem} {value:+.4f}" for stem, value in change.items()))

results["settings"]["minutes"] = (time.time() - startTime) / 60
Path(args.out).write_text(json.dumps(results, indent=1))
print(f"done in {results['settings']['minutes']:.1f} min; saved {args.out}")
