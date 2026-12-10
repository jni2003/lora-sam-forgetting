# AI generated sign tests for a weight decay steady state in the cps
"""Sign tests for a weight-decay steady state in the released checkpoints (decision log, 2026-12-10).

Pretraining used decoupled weight decay λ = 0.1 on every parameter (Loshchilov & Hutter 2019's AdamW update,
w ← w − η(m̂/(√v̂+ε) + λw)). Where that update is ~0, the mean gradient is m̂ ≈ −λ w √v̂, and since √v̂ > 0 the
gradient has the opposite sign to its weight whatever Adam's second moment v is. Fine-tuning without weight decay
then moves each weight in its own sign's direction (Adam's early steps are sign-like: Δ ≈ −η sign(g)).
Two measurements test this without the optimizer state:
  gradientSignStats: share of weights whose loss gradient at the base has the opposite sign to the weight;
  updateSignStats:   share of weights a fine-tuning update moved in the direction of their own sign.
An unrelated gradient or update (e.g. one caused by a data mismatch) gives 0.5 for both.
"""

import torch

from src.curvature import makeLanguageModelLoss

ATTENTION_MLP = "attention/MLP"  # the seven matrix types pooled: where the offset repair lives (decision log, Dec 4)
MATRIX_GROUPS = {"q_proj": "q", "k_proj": "k", "v_proj": "v", "o_proj": "o",
                 "gate_proj": "gate", "up_proj": "up", "down_proj": "down"}


def groupOf(parameterName): # weight group of one Llama parameter: embeddings, q … down, norms or output layer
    if parameterName.startswith("model.embed_tokens"):
        return "embeddings"
    if parameterName.startswith("lm_head"):
        return "output layer"
    if "norm" in parameterName:  # input_layernorm, post_attention_layernorm, model.norm
        return "norms"
    for matrixType, group in MATRIX_GROUPS.items():
        if f".{matrixType}." in parameterName:
            return group
    raise ValueError(f"no weight group for parameter {parameterName}; add its type to src/weightSigns.py")


def groupsOf(parameterName): # the groups a parameter's counts go into: its own, plus the pooled attention/MLP group
    group = groupOf(parameterName)
    return [group, ATTENTION_MLP] if group in MATRIX_GROUPS.values() else [group]


def addCounts(totals, parameterName, counts): # adds one parameter's counts into every group it belongs to (in place)
    for group in groupsOf(parameterName):
        groupTotals = totals.setdefault(group, dict.fromkeys(counts, 0))
        for key, value in counts.items():
            groupTotals[key] += value


def fractionOrNone(hits, total): # hits / total, or None for a group with nothing to count
    return hits / total if total else None


def gradientSignStats(weights, gradientHalfA, gradientHalfB): # {group: fractions}; the full gradient is the halves' mean
    # weights and both halves are {parameter name: tensor}; the halves come from disjoint, equal-size sets of rows.
    totals = {}
    for name, weight in weights.items():
        weightSign = torch.sign(weight)
        signA, signB = torch.sign(gradientHalfA[name]), torch.sign(gradientHalfB[name])
        fullSign = torch.sign(gradientHalfA[name] + gradientHalfB[name])
        counted = (weightSign != 0) & (fullSign != 0)  # w = 0 or g = 0 has no sign to compare
        bothHalvesNonzero = (signA != 0) & (signB != 0)
        coherent = (weightSign != 0) & bothHalvesNonzero & (signA == signB)  # sign reproduced across the two halves
        addCounts(totals, name, {
            "counted": int(counted.sum()),
            "leftOut": weight.numel() - int(counted.sum()),
            "opposite": int((counted & (fullSign == -weightSign)).sum()),
            "halvesCompared": int(bothHalvesNonzero.sum()),
            "halvesAgree": int((bothHalvesNonzero & (signA == signB)).sum()),
            "coherent": int(coherent.sum()),
            "coherentOpposite": int((coherent & (signA == -weightSign)).sum()),
        })
    stats = {}
    for group, counts in totals.items():
        stats[group] = {
            "counted": counts["counted"], "leftOut": counts["leftOut"],
            "oppositeFraction": fractionOrNone(counts["opposite"], counts["counted"]),
            "splitHalfAgreement": fractionOrNone(counts["halvesAgree"], counts["halvesCompared"]),  # power check
            "oppositeFractionCoherent": fractionOrNone(counts["coherentOpposite"], counts["coherent"]),  # primary
        }
    return stats


def updateSignStats(baseWeights, tunedWeights): # {group: {"counted", "leftOut", "sameSignFraction"}} for Δ = tuned − base
    totals = {}
    for name, baseWeight in baseWeights.items():
        weightSign = torch.sign(baseWeight)
        updateSign = torch.sign(tunedWeights[name] - baseWeight)
        counted = (weightSign != 0) & (updateSign != 0)  # unchanged weights (e.g. unused embedding rows) say nothing
        addCounts(totals, name, {"counted": int(counted.sum()), "leftOut": baseWeight.numel() - int(counted.sum()),
                                 "sameSign": int((counted & (updateSign == weightSign)).sum())})
    stats = {group: {"counted": counts["counted"], "leftOut": counts["leftOut"],
                     "sameSignFraction": fractionOrNone(counts["sameSign"], counts["counted"])}
             for group, counts in totals.items()}
    return stats


def halfGradients(model, rows): # (gradient on the first half of rows, gradient on the second half), each {name: tensor}
    # Mean next-token loss per half, accumulated one row at a time so only one row's graph is in memory. Rows have
    # equal length, so the mean of per-row losses is the per-token mean and the halves' average is the full gradient.
    # Leaves every parameter's .grad as None afterwards.
    assert len(rows) % 2 == 0, f"{len(rows)} rows don't split into two equal halves"
    rowsPerHalf = len(rows) // 2
    halves = []
    for half in (rows[:rowsPerHalf], rows[rowsPerHalf:]):
        model.zero_grad(set_to_none=True)
        for row in half:
            computeLoss = makeLanguageModelLoss(row.unsqueeze(0))
            (computeLoss(model) / rowsPerHalf).backward()  # .grad accumulates the half's mean gradient
        halves.append({name: parameter.grad.detach().clone() for name, parameter in model.named_parameters()})
    model.zero_grad(set_to_none=True)
    return halves[0], halves[1]
