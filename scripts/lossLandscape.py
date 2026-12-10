# AI generated script measuring 1D loss slices along intruders, a random baseline and the update
"""1D slices of the pretraining (DCLM) loss through each base model: along its intruders, a random baseline, and its update.

Picture of the claim "SAM's intruders sit in flatter directions" (Watts et al. Eq. 3-4: forgetting along a
direction d ≈ gᵀd + ½‖d‖²κ(d), κ the curvature of the DCLM loss at the base weights), from measured losses,
in the style of the 1D loss-landscape plots in the SAM literature. For each fine-tuned run, the change in DCLM
loss L(θ + t·d̂) − L(θ) is measured at several distances t along three unit directions d̂ from the base θ:
    intruders: D = Σ u (uᵀΔW) over all of the run's intruders (Shuttleworth et al. Algorithm 1), the same
               pieces scripts/shrinkIntruders.py removes, rebuilt from the (matrix, index) it saved. All
               intruders together, not one: a single "top" intruder isn't typical of the rest.
    random:    the same layout with random content: for each intruder, a random unit rank-one u vᵀ in its
               matrix, scaled to that intruder's ‖u uᵀΔW‖. Separates "intruders are sharp directions" from
               "the base is sharp everywhere".
    update:    the whole fine-tuning update Δ. At t = ‖Δ‖ the weights are the fine-tuned model's.
Distances are multiples of each direction's own size (‖D‖ or ‖Δ‖), so t = 1 is where the fine-tuned model sits.
The slices include the gradient term gᵀd, which is nonzero for these checkpoints (the DCLM offset), so they tilt.

Checks (printed, and stop the run if they fail):
    - every rebuilt intruder piece has the norm shrinkIntruders.json saved (same intruders found);
    - along the update at t = ‖Δ‖, the loss change equals the fine-tuned model's measured change on the same rows.
Also printed: κ along D from a quadratic fit to the slice near t = 0, next to κ from shrinkIntruders.json's
½DᵀHD (an approximate match: that used the first 8 rows and Hessian-vector products).

Usage (cluster, CPU partition; forward passes only):
    python -u -m scripts.lossLandscape --runs checkpoints/finetuned/{sam,adamw}_{lora8_lr5e-3,lora64_lr2e-3} \
        --out results/lossLandscape.json
Plot:  python -m scripts.plotLossLandscape
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from transformers import LlamaForCausalLM

from src.convert import load_olmo_as_llama
from src.curvature import lossChange, makeChunkedLanguageModelLosses, meanOverChunks
from src.intruders import topSingularTriplets

SYMMETRIC_FRACTIONS = np.linspace(-1.5, 1.5, 25)  # multiples of ‖D‖; step 0.125, so 0 and 1 are on the grid
UPDATE_FRACTIONS = np.linspace(-0.5, 1.5, 17)  # multiples of ‖Δ‖; 1 is the fine-tuned model
FIT_HALF_WIDTH = 0.5  # quadratic fit for κ uses |t| ≤ this many ‖D‖: near the base, where Eq. 3's Taylor terms hold
NORM_TOLERANCE = 1e-4  # relative mismatch allowed between a rebuilt intruder piece and shrinkIntruders.json
ENDPOINT_TOLERANCE = 1e-4  # nats allowed between the slice at t = ‖Δ‖ and the fine-tuned model (float32 rounding)

parser = argparse.ArgumentParser()
parser.add_argument("--runs", nargs="+", required=True, help="fine-tuned checkpoint folders with intruders in --intruders")
parser.add_argument("--base-dir", default="checkpoints", help="folder holding olmo-60m-{sam,adamw}")
parser.add_argument("--intruders", default="results/shrinkIntruders.json", help="saved intruders: matrix, index, updateNorm")
parser.add_argument("--data", default="data/dclm_heldout.npy", help="DCLM rows for the pretraining loss")
parser.add_argument("--rows", type=int, default=32, help="rows of 1024 tokens per loss")
parser.add_argument("--rows-per-chunk", type=int, default=1, help="rows per forward pass; results are averaged (exact)")
parser.add_argument("--seed", type=int, default=0, help="seed for the random baseline direction")
parser.add_argument("--out", default="results/lossLandscape.json")
args = parser.parse_args()


def updateDirection(baseModel, tunedModel): # {name: ΔW} for every weight fine-tuning changed (LoRA: attention/MLP only)
    tunedParameters = dict(tunedModel.named_parameters())
    update = {}
    for name, baseWeight in baseModel.named_parameters():
        change = tunedParameters[name].detach() - baseWeight.detach()
        if change.abs().max() > 0:
            update[name] = change
    return update


def intruderDirection(baseModel, update, savedIntruders, k): # D = Σ u (uᵀΔW) over the saved intruders, with each piece's norm checked
    parameters = dict(baseModel.named_parameters())
    direction = {}
    for intruder in savedIntruders:
        name = intruder["matrix"]
        # Same computation as shrinkIntruders.intruderPieces, so the index points at the same singular vector
        tunedWeight = parameters[name].detach() + update[name]
        u = topSingularTriplets(tunedWeight, k)[0][:, intruder["index"]]
        piece = torch.outer(u, u @ update[name].double())
        if abs(piece.norm().item() / intruder["updateNorm"] - 1) > NORM_TOLERANCE:
            raise RuntimeError(f"{name} index {intruder['index']}: rebuilt piece norm {piece.norm().item():.6f} vs saved "
                               f"{intruder['updateNorm']:.6f}. The checkpoint or k differs from the shrinkIntruders run.")
        # Pieces in one matrix come from orthonormal u's, so adding them gives the update projected onto all of them
        direction[name] = direction.get(name, 0) + piece
    return {name: piece.float() for name, piece in direction.items()}


def matchedRandomDirection(baseModel, savedIntruders, generator): # random unit u vᵀ per intruder, in its matrix, scaled to its updateNorm
    parameters = dict(baseModel.named_parameters())
    direction = {}
    for intruder in savedIntruders:
        numRows, numCols = parameters[intruder["matrix"]].shape
        u = torch.randn(numRows, generator=generator, dtype=torch.float64)
        v = torch.randn(numCols, generator=generator, dtype=torch.float64)
        piece = intruder["updateNorm"] * torch.outer(u / u.norm(), v / v.norm())
        direction[intruder["matrix"]] = direction.get(intruder["matrix"], 0) + piece
    return {name: piece.float() for name, piece in direction.items()}


def directionNorm(direction): # ‖d‖ over all of the direction's parameters
    return math.sqrt(sum((part.double() ** 2).sum().item() for part in direction.values()))


def lossSlice(model, lossChunks, direction, fractions): # [L(θ + f·d) − L(θ)] for each f, measured on the rows; weights restored
    return [meanOverChunks(lambda computeLoss: lossChange(computeLoss, model, {name: float(f) * part for name, part in direction.items()}),
                           lossChunks) for f in fractions]


def kappaFromSlice(fractions, lossChanges, size): # κ from a quadratic fit ΔL ≈ a t + ½κ t² on |t| ≤ FIT_HALF_WIDTH·size
    distances = np.asarray(fractions) * size
    nearBase = np.abs(np.asarray(fractions)) <= FIT_HALF_WIDTH
    quadraticCoefficient = np.polyfit(distances[nearBase], np.asarray(lossChanges)[nearBase], 2)[0]
    return 2 * quadraticCoefficient


device = "cpu"  # forward passes of a 60M model; the CPU partition is enough and doesn't wait for GPU nodes
torch.set_grad_enabled(False)  # lossChange restores weights in place; no derivatives needed here
savedRuns = json.loads(Path(args.intruders).read_text())
k = savedRuns["settings"]["k"]
inputIds = torch.from_numpy(np.load(args.data)[: args.rows].astype(np.int64))
lossChunks = makeChunkedLanguageModelLosses(inputIds, args.rows_per_chunk)
generator = torch.Generator().manual_seed(args.seed)

startTime = time.time()
results = {"settings": {key: value for key, value in vars(args).items() if key != "runs"}, "runs": {}}
results["settings"].update({"k": k, "symmetricFractions": SYMMETRIC_FRACTIONS.tolist(), "updateFractions": UPDATE_FRACTIONS.tolist()})
for runDir in sorted(args.runs):
    runName = Path(runDir).name
    base = runName.split("_")[0]  # "sam" or "adamw" prefix
    savedIntruders = savedRuns["runs"][runName]["intruders"]
    baseModel = load_olmo_as_llama(f"{args.base_dir}/olmo-60m-{base}").to(device).eval()
    tunedModel = LlamaForCausalLM.from_pretrained(runDir).to(device).eval()

    # The three directions, each kept at its real size: t = 1 is the fine-tuned model's position along it
    update = updateDirection(baseModel, tunedModel)
    directions = {"intruders": intruderDirection(baseModel, update, savedIntruders, k),
                  "random": matchedRandomDirection(baseModel, savedIntruders, generator),
                  "update": update}
    fractionsByDirection = {"intruders": SYMMETRIC_FRACTIONS, "random": SYMMETRIC_FRACTIONS, "update": UPDATE_FRACTIONS}

    run = {"base": base, "numIntruders": len(savedIntruders), "slices": {}}
    for name, direction in directions.items():
        size = directionNorm(direction)
        lossChanges = lossSlice(baseModel, lossChunks, direction, fractionsByDirection[name])
        run["slices"][name] = {"size": size, "fractions": fractionsByDirection[name].tolist(),
                               "distances": (fractionsByDirection[name] * size).tolist(), "lossChanges": lossChanges}
        print(f"run {runName} {name:9s} ‖d‖ {size:8.3f}: ΔL at t = 1 {lossChanges[list(fractionsByDirection[name]).index(1.0)]:+.4f}", flush=True)

    # Check: the update slice's end point is the fine-tuned model itself
    tunedChange = meanOverChunks(lambda computeLoss: computeLoss(tunedModel).item() - computeLoss(baseModel).item(), lossChunks)
    sliceEnd = run["slices"]["update"]["lossChanges"][list(UPDATE_FRACTIONS).index(1.0)]
    if abs(sliceEnd - tunedChange) > ENDPOINT_TOLERANCE:
        raise RuntimeError(f"{runName}: update slice at ‖Δ‖ gives {sliceEnd:+.6f} but the fine-tuned model gives {tunedChange:+.6f}")
    run["tunedLossChange"] = tunedChange

    # κ along the intruders and the random baseline, from the slices, next to the removal job's ½DᵀHD
    for name in ["intruders", "random"]:
        piece = run["slices"][name]
        run["slices"][name]["kappaFromSlice"] = kappaFromSlice(piece["fractions"], piece["lossChanges"], piece["size"])
    together = savedRuns["runs"][runName]["allIntruders"]
    run["slices"]["intruders"]["kappaFromRemovalJob"] = 2 * together["ownPart"] / run["slices"]["intruders"]["size"] ** 2
    print(f"  check: slice end {sliceEnd:+.5f} = fine-tuned model {tunedChange:+.5f}; κ intruders "
          f"{run['slices']['intruders']['kappaFromSlice']:.2e} (removal job {run['slices']['intruders']['kappaFromRemovalJob']:.2e}), "
          f"κ random {run['slices']['random']['kappaFromSlice']:.2e}", flush=True)
    results["runs"][runName] = run
    del baseModel, tunedModel

results["settings"]["minutes"] = (time.time() - startTime) / 60
Path(args.out).write_text(json.dumps(results, indent=1))
print(f"done in {results['settings']['minutes']:.1f} min; saved {args.out}")
