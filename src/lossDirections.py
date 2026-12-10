# AI generated 3d plot of the loss surfaces
"""Weight-space directions through a base model for loss-landscape pictures (scripts/lossLandscape.py, scripts/lossSurface.py).

Each direction is a {parameter name: tensor} dict over the parameters it touches:
    update:    Δ = fine-tuned weights − base weights.
    intruders: D = Σ u (uᵀΔW) over a run's intruders (Shuttleworth et al. Algorithm 1), rebuilt from the
               (matrix, index) that scripts/shrinkIntruders.py saved, so it is exactly the part that job removed.
    random:    the intruders' layout with random content: per intruder, a random unit rank-one u vᵀ in its matrix,
               scaled to that intruder's ‖u uᵀΔW‖. Separates "intruders are sharp" from "the base is sharp everywhere".
Distances along a direction are in the weight-space norm (Watts et al. Eq. 4 measures curvature per unit of it).
"""

import math

import torch

from src.intruders import topSingularTriplets

NORM_TOLERANCE = 1e-4  # relative mismatch allowed between a rebuilt intruder piece and shrinkIntruders.json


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
