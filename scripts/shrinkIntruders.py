# AI generated script testing if removing intruders' share of the update reduces forgetting, predicted vs measured
"""Causal test of intruders: remove each intruder's piece of the fine-tuning update and measure the change in pretraining loss.

Shuttleworth et al. (2025) report that scaling down intruder dimensions reduces forgetting. Watts et al.'s
Eq. 3 (L(θ+Δ) − L(θ) ≈ gᵀΔ + ½ΔᵀHΔ, H and g of the DCLM loss at the base weights θ) predicts by how much.

For each intruder (Shuttleworth et al. Algorithm 1: a top-k left singular vector u of the fine-tuned matrix
with max |cos| < ε to every base singular vector), the removed piece is d = u (uᵀΔW) in that matrix: the
update's component along u, so removing it returns the matrix to its base weights along u. Then:
    predicted: L(θ+Δ−d) − L(θ+Δ) ≈ −gᵀd − ΔᵀHd + ½dᵀHd (src/curvature.removalChangeTerms; ½dᵀHd is the
               per-intruder share, −ΔᵀHd its coupling to the rest of the update)
    exact:     the same difference measured on the same DCLM rows.
Then all intruders at once (D = Σd; the u's in one matrix are orthonormal, so D is the update projected onto
the intruders), again predicted vs exact on the rows, plus forgetting before and after removal on more rows.

Shuttleworth et al.'s claim is a trade-off: removing intruders lowers forgetting while losing little of what was
learned. So the fine-tuning (StarCoder validation) loss is also measured with and without all intruders, next to
the base model's: the share of learning lost = (loss without − loss with) / (base loss − loss with).

Usage (cluster, A100):
    python -u -m scripts.shrinkIntruders --runs checkpoints/finetuned/{sam,adamw}_{full_lr8e-4,lora64_lr2e-3,lora8_lr5e-3} \
        --out results/shrinkIntruders.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import LlamaForCausalLM

from src.convert import load_olmo_as_llama
from src.curvature import lossChange, makeChunkedLanguageModelLosses, meanOverChunks, removalChangeTerms
from src.evaluate import row_losses
from src.intruders import leftSingular, maxSimilarities, topSingularTriplets

MATRIX_TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]  # where intruders are counted

parser = argparse.ArgumentParser()
parser.add_argument("--runs", nargs="+", required=True, help="fine-tuned checkpoint folders")
parser.add_argument("--base-dir", default="checkpoints", help="folder holding olmo-60m-{sam,adamw}")
parser.add_argument("--results-dir", default="results", help="holds <run>.json and base_eval_<base>.json")
parser.add_argument("--data", default="data/dclm_heldout.npy", help="DCLM rows for the pretraining loss")
parser.add_argument("--rows", type=int, default=8, help="rows of 1024 tokens for the derivatives; same batch as the curvature runs")
parser.add_argument("--rows-per-chunk", type=int, default=1, help="rows processed at once; results are averaged (exact)")
parser.add_argument("--eval-rows", type=int, default=512, help="rows for forgetting before/after removing all intruders (forward passes only)")
parser.add_argument("--finetune-data", default="data/starcoder_val.npy", help="fine-tuning validation rows, for how much learning removal costs")
parser.add_argument("--finetune-eval-rows", type=int, default=None,
                    help="default: all rows, the same set as the run JSON's starcoder_val, so the loss with intruders can be checked against it")
parser.add_argument("--eval-batch-size", type=int, default=8)
parser.add_argument("--k", type=int, default=10, help="top-k fine-tuned singular vectors (Shuttleworth: 10)")
parser.add_argument("--eps", type=float, default=0.6, help="intruder threshold")
parser.add_argument("--out", default="results/shrinkIntruders.json")
args = parser.parse_args()
resultsDir = Path(args.results_dir)


def loadBaseModel(base, device): # base model ready for second derivatives: eager attention, float32, on device
    model = load_olmo_as_llama(f"{args.base_dir}/olmo-60m-{base}")
    model.set_attn_implementation("eager")  # fused attention kernels may not support the second backward pass
    return model.to(device)


def updateDirection(baseModel, tunedModel): # {name: ΔW} for every parameter fine-tuning changed
    tunedParameters = dict(tunedModel.named_parameters())
    update = {}
    for name, baseWeight in baseModel.named_parameters():
        change = tunedParameters[name].detach() - baseWeight.detach()
        if change.abs().max() > 0:  # LoRA leaves embeddings, norms and the output layer untouched
            update[name] = change
    return update


def intruderPieces(baseModel, update): # list of intruders with their piece d = u (uᵀΔW), one matrix each
    intruders = []
    for name, baseWeight in baseModel.named_parameters():
        if not any(f".{matrixType}.weight" in name for matrixType in MATRIX_TYPES) or name not in update:
            continue
        # Algorithm 1 on this matrix, on the CPU in float64 as in scripts/countIntruders.py
        W0 = baseWeight.detach().cpu()
        Wt = W0 + update[name].cpu()
        maxSims, sigmas = maxSimilarities(leftSingular(W0)[0], Wt, args.k)
        U, _, _ = topSingularTriplets(Wt, args.k)
        for i in range(args.k):
            if maxSims[i] >= args.eps:
                continue  # not an intruder (Definition 3.1 needs strictly below ε)
            u = U[:, i]
            piece = torch.outer(u, u @ update[name].cpu().double())  # u (uᵀΔW): the update's part along u
            intruders.append({"matrix": name, "index": i, "maxSim": maxSims[i], "sigma": sigmas[i],
                              "updateNorm": piece.norm().item(),
                              "piece": {name: piece.to(dtype=baseWeight.dtype, device=baseWeight.device)}})
    return intruders


def predictedAndExact(baseModel, tunedModel, lossChunks, update, piece): # removalChangeTerms and the exact change, averaged over chunks
    # Derivatives at the base weights, loss change at the fine-tuned weights: Eq. 3 expands around the base
    chunkTerms = [removalChangeTerms(computeLoss, baseModel, update, piece) for computeLoss in lossChunks]
    terms = {key: float(np.mean([chunk[key] for chunk in chunkTerms])) for key in chunkTerms[0]}
    negativePiece = {name: -part for name, part in piece.items()}
    terms["exactChangeOnRows"] = meanOverChunks(lambda computeLoss: lossChange(computeLoss, tunedModel, negativePiece), lossChunks)
    return terms


def evalLoss(model, rows, device): # mean next-token loss on rows (forward passes only)
    return float(row_losses(model, rows, args.eval_batch_size, device).mean())


@torch.no_grad()
def lossWithPieceRemoved(model, piece, rows, device): # mean loss on rows after subtracting piece from the weights; restores them
    parameters = dict(model.named_parameters())
    originalWeights = {name: parameters[name].clone() for name in piece}  # restore exactly, not by adding back (rounding)
    for name, part in piece.items():
        parameters[name] -= part
    loss = evalLoss(model, rows, device)
    for name in piece:
        parameters[name].copy_(originalWeights[name])
    return loss


def sumOfPieces(intruders): # D = Σd as one direction, adding pieces that share a matrix
    total = {}
    for intruder in intruders:
        for name, part in intruder["piece"].items():
            total[name] = total[name] + part if name in total else part.clone()
    return total


device = "cuda" if torch.cuda.is_available() else "cpu"
heldOut = np.load(args.data)
inputIds = torch.from_numpy(heldOut[: args.rows].astype(np.int64)).to(device)
lossChunks = makeChunkedLanguageModelLosses(inputIds, args.rows_per_chunk)  # pretraining (DCLM) loss: H is its Hessian
evalRows = heldOut[: args.eval_rows]  # includes the derivative rows; a bigger sample for the forgetting estimate
finetuneRows = np.load(args.finetune_data)[: args.finetune_eval_rows]  # [:None] keeps every row

startTime = time.time()
results = {"settings": {key: value for key, value in vars(args).items() if key != "runs"}, "runs": {}}
currentBase = None
for runDir in sorted(args.runs):  # sorted, so runs on the same base come together and each base loads once
    runName = Path(runDir).name
    base = runName.split("_")[0]  # "sam" or "adamw" prefix
    if base != currentBase:
        baseModel = loadBaseModel(base, device)
        baseEvalLoss = evalLoss(baseModel, evalRows, device)
        baseFinetuneLoss = evalLoss(baseModel, finetuneRows, device)
        currentBase = base

    tunedModel = LlamaForCausalLM.from_pretrained(runDir).to(device)
    update = updateDirection(baseModel, tunedModel)
    intruders = intruderPieces(baseModel, update)
    print(f"run {runName}: {len(intruders)} intruders at ε {args.eps}")
    if not intruders:
        results["runs"][runName] = {"base": base, "intruders": []}
        continue

    # Each intruder on its own: predicted vs exact change in loss from removing its piece
    for intruder in intruders:
        intruder.update(predictedAndExact(baseModel, tunedModel, lossChunks, update, intruder["piece"]))

    # All intruders together, and what that does to forgetting on the larger eval sample
    allPieces = sumOfPieces(intruders)
    together = predictedAndExact(baseModel, tunedModel, lossChunks, update, allPieces)
    tunedEvalLoss = evalLoss(tunedModel, evalRows, device)
    together["forgettingOnEvalRows"] = tunedEvalLoss - baseEvalLoss
    together["forgettingWithoutIntruders"] = lossWithPieceRemoved(tunedModel, allPieces, evalRows, device) - baseEvalLoss

    # The other side of the trade-off: how much of the StarCoder learning goes with the intruders
    together["baseFinetuneLoss"] = baseFinetuneLoss
    together["finetuneLoss"] = evalLoss(tunedModel, finetuneRows, device)
    together["finetuneLossWithoutIntruders"] = lossWithPieceRemoved(tunedModel, allPieces, finetuneRows, device)
    together["learningLostShare"] = ((together["finetuneLossWithoutIntruders"] - together["finetuneLoss"])
                                     / (baseFinetuneLoss - together["finetuneLoss"]))

    run = json.loads((resultsDir / f"{runName}.json").read_text())
    baseEval = json.loads((resultsDir / f"base_eval_{base}.json").read_text())["datasets"]
    results["runs"][runName] = {
        "base": base,
        "measuredForgetting": run["eval"]["dclm_heldout"]["loss"] - baseEval["dclm_heldout"]["loss"],  # 20M-token eval
        "intruders": [{key: value for key, value in intruder.items() if key != "piece"} for intruder in intruders],
        "allIntruders": together,
    }
    print(f"  per intruder, summed: own part (½dᵀHd) {sum(i['ownPart'] for i in intruders):+.4f}, "
          f"predicted {sum(i['predictedChange'] for i in intruders):+.4f}, exact {sum(i['exactChangeOnRows'] for i in intruders):+.4f}")
    print(f"  all at once: predicted {together['predictedChange']:+.4f} (gradient {together['gradientPart']:+.4f}, "
          f"cross {together['crossPart']:+.4f}, own {together['ownPart']:+.4f}), exact {together['exactChangeOnRows']:+.4f}")
    print(f"  forgetting on {args.eval_rows} eval rows: {together['forgettingOnEvalRows']:+.4f} -> "
          f"{together['forgettingWithoutIntruders']:+.4f} without intruders")
    print(f"  StarCoder loss on {len(finetuneRows)} rows: base {baseFinetuneLoss:.4f}, tuned {together['finetuneLoss']:.4f} "
          f"(run JSON {run['eval']['starcoder_val']['loss']:.4f}), without intruders {together['finetuneLossWithoutIntruders']:.4f} "
          f"-> {100 * together['learningLostShare']:.1f}% of the learning lost")
    del tunedModel

results["settings"]["minutes"] = (time.time() - startTime) / 60
results["settings"]["peakGpuMemoryGB"] = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else None
Path(args.out).write_text(json.dumps(results, indent=1))
print(f"done in {results['settings']['minutes']:.1f} min; saved {args.out}")
