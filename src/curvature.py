# AI generated file for getting Hessian vector product and curvature along a direction with Watts et al.'s Equations 3 and 4'
"""Curvature of a loss along a direction in weight space, using Hessian-vector products.

Watts et al. (Eq. 3-4): forgetting ≈ ½ ΔᵀHΔ = ½ ‖Δ‖² κ(Δ; H), where H is the Hessian of the
pretraining loss at the base weights and κ(d; H) = dᵀHd / ‖d‖² is the curvature along d.

H has one row and column per weight (~10^8 x 10^8), so it is never built: H·d comes from two
backward passes (Pearlmutter's trick).

A direction is a dict {parameter name: tensor with that parameter's shape}. Parameters missing
from the dict are zero in the direction and are skipped, which is exact for dᵀHd.

For real models, load with attn_implementation="eager": fused attention kernels may not support
the second backward pass.
"""

import torch
import torch.nn.functional as F


def innerProduct(directionA, directionB):  # sum over all parameters of the elementwise product
    return sum((directionA[name] * directionB[name]).sum() for name in directionA)


def hessianVectorProduct(computeLoss, model, direction):  # H·d for the loss computeLoss(model), only on the direction's parameters
    parameters = dict(model.named_parameters())
    names = list(direction)
    weights = [parameters[name] for name in names]

    # First backward pass: the gradient g, keeping its graph so we can differentiate it again
    gradients = torch.autograd.grad(computeLoss(model), weights, create_graph=True)
    gradientDotDirection = sum((gradient * direction[name]).sum() for gradient, name in zip(gradients, names))

    # Second backward pass: the gradient of gᵀd with respect to the weights is H·d
    hessianTimesDirection = torch.autograd.grad(gradientDotDirection, weights)
    result = {name: product.detach() for name, product in zip(names, hessianTimesDirection)}
    return result


def directionalCurvature(computeLoss, model, direction):  # (dᵀHd, κ = dᵀHd / ‖d‖²), Watts et al. Eq. 4
    hessianTimesDirection = hessianVectorProduct(computeLoss, model, direction)
    dHd = innerProduct(direction, hessianTimesDirection).item()
    kappa = dHd / innerProduct(direction, direction).item()
    return dHd, kappa


@torch.no_grad()
def finiteDifferenceCurvature(computeLoss, model, direction, eps=1e-3):  # dᵀHd ≈ [L(θ+εd) + L(θ-εd) - 2L(θ)] / ε², from loss values only
    # An independent check of the HVP. Pick eps by trying a few values: too small and rounding
    # noise (divided by ε²) dominates, too large and the quadratic approximation breaks.
    parameters = dict(model.named_parameters())
    originalWeights = {name: parameters[name].clone() for name in direction}

    def lossAfterStep(stepSize):  # loss at θ + stepSize·d
        for name, directionPart in direction.items():
            parameters[name].copy_(originalWeights[name] + stepSize * directionPart)
        return computeLoss(model).item()

    curvature = (lossAfterStep(eps) + lossAfterStep(-eps) - 2 * lossAfterStep(0.0)) / eps**2

    # Restore the exact original weights so the check has no side effects
    for name in direction:
        parameters[name].copy_(originalWeights[name])
    return curvature


def directionalDerivative(computeLoss, model, direction): # gᵀd: the first-order change of the loss along d
    # Watts et al. drop this term because pretraining ends near a minimum (g ≈ 0); measuring it checks that.
    parameters = dict(model.named_parameters())
    names = list(direction)
    gradients = torch.autograd.grad(computeLoss(model), [parameters[name] for name in names])
    gradientDotDirection = sum((gradient * direction[name]).sum() for gradient, name in zip(gradients, names)).item()
    return gradientDotDirection


@torch.no_grad()
def lossChange(computeLoss, model, direction): # L(θ+d) - L(θ): the exact change that Eq. 3 approximates; restores the weights
    parameters = dict(model.named_parameters())
    originalWeights = {name: parameters[name].clone() for name in direction}
    lossBefore = computeLoss(model).item()

    # Take the whole step d, measure, then put the exact original weights back
    for name, directionPart in direction.items():
        parameters[name].copy_(originalWeights[name] + directionPart)
    lossAfter = computeLoss(model).item()
    for name in direction:
        parameters[name].copy_(originalWeights[name])

    change = lossAfter - lossBefore
    return change


def rankOneDirection(model, name, u, sigma, v):  # σ·u vᵀ in one weight matrix, zero elsewhere: one intruder's piece
    weight = dict(model.named_parameters())[name]
    intruderPiece = (sigma * torch.outer(u, v)).to(dtype=weight.dtype, device=weight.device)
    return {name: intruderPiece}


def makeChunkedLanguageModelLosses(inputIds, rowsPerChunk): # one loss function per equal-size chunk of rows
    # The loss is a mean over equal-size chunks, so its Hessian (and κ, and finite differences) is the
    # mean of the chunks' too: averaging per-chunk results is exact and keeps only one chunk's graph in memory.
    if len(inputIds) % rowsPerChunk != 0:
        raise ValueError(f"{len(inputIds)} rows don't split into chunks of {rowsPerChunk}; unequal chunks would be weighted wrongly")
    lossChunks = [makeLanguageModelLoss(chunk) for chunk in inputIds.split(rowsPerChunk)]
    return lossChunks


def meanOverChunks(measure, lossChunks): # average of measure(computeLoss) over the chunks, e.g. κ along one direction
    values = [measure(computeLoss) for computeLoss in lossChunks]
    mean = sum(values) / len(values)
    return mean


def intruderForgettingShare(intruders): # Σ ½ ‖uᵀΔW‖² κ over intruder entries: Watts et al. Eq. 3 per intruder's piece of the update
    # Uses the update's size along u (updateNormAlongU), not σ: σ measures the fine-tuned weight's
    # piece, which for directions the base already had is mostly base weights, not change.
    # Approximate: κ is measured along u vᵀ, the update's piece is u (uᵀΔW); they match when the
    # intruder is nearly new (Δᵀu ≈ σ v). Cross terms between intruders are ignored.
    share = sum(0.5 * entry["updateNormAlongU"] ** 2 * entry["kappa"] for entry in intruders)
    return share


def removalChangeTerms(computeLoss, model, update, piece): # Eq. 3's terms for L(θ+Δ−d) − L(θ+Δ), from derivatives at θ
    # Writing Eq. 3 at both points and subtracting: L(θ+Δ−d) − L(θ+Δ) ≈ −gᵀd − ΔᵀHd + ½dᵀHd.
    # Watts et al.'s per-piece share is only ½dᵀHd; −ΔᵀHd couples the piece to the rest of the
    # update and is reported separately because it can be the larger term.
    # model must hold the base weights θ; piece's parameters must be a subset of update's.
    pieceOverUpdate = {name: piece.get(name, torch.zeros_like(part)) for name, part in update.items()}  # H·d on all of Δ's weights
    hessianTimesPiece = hessianVectorProduct(computeLoss, model, pieceOverUpdate)
    terms = {
        "gradientPart": -directionalDerivative(computeLoss, model, piece),        # −gᵀd
        "crossPart": -innerProduct(update, hessianTimesPiece).item(),             # −ΔᵀHd
        "ownPart": 0.5 * innerProduct(pieceOverUpdate, hessianTimesPiece).item(),  # ½dᵀHd: Watts et al.'s share
    }
    terms["predictedChange"] = terms["gradientPart"] + terms["crossPart"] + terms["ownPart"]
    return terms


def makeLanguageModelLoss(inputIds):  # function: model -> mean next-token loss on fixed token rows
    # Computed here, not with model(labels=...).loss, because transformers casts the scores to
    # float32 there, which hides small loss changes in float64 checks.
    def computeLoss(model):
        logits = model(input_ids=inputIds).logits  # (batch, seqLen, vocab)
        # Position t predicts token t+1, as in src/evaluate.py
        loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), inputIds[:, 1:].flatten())
        return loss

    return computeLoss
