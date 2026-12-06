# AI Generated module comparing forgetting at matched finetuning loss along each setting's tradeoff curve
"""Compare forgetting at matched fine-tuning loss, along each setting's forgetting-vs-learning trade-off curve.

Watts et al. compare SAM and AdamW at equal fine-tuning loss so that a model can't look better just by
learning less. A learning-rate sweep traces forgetting against fine-tuning loss, but past the best learning
rate the curve bends back (fine-tuning loss rises again while forgetting keeps growing), so forgetting is not
a function of fine-tuning loss. The Pareto frontier keeps only runs that no other run beats on both axes;
along it forgetting strictly falls as fine-tuning loss rises, so it can be interpolated: "at this much
learning, the least forgetting this setting reaches".
"""

import numpy as np


def paretoFrontier(points): # [(fineTuneLoss, forgetting)] not beaten on both axes by another point, sorted by fineTuneLoss
    frontier = []
    lowestForgettingSoFar = float("inf")
    for fineTuneLoss, forgetting in sorted(points):  # from most learning to least
        # A point that learns less must also forget less than every point that learned more, or it is beaten
        if forgetting < lowestForgettingSoFar:
            frontier.append((fineTuneLoss, forgetting))
            lowestForgettingSoFar = forgetting
    return frontier


def forgettingAtLoss(frontier, fineTuneLoss): # forgetting interpolated linearly along the frontier; None outside its range
    losses = [point[0] for point in frontier]
    if not losses[0] <= fineTuneLoss <= losses[-1]:
        return None  # extrapolating beyond the runs would invent a trade-off nobody measured
    return float(np.interp(fineTuneLoss, losses, [point[1] for point in frontier]))


def sharedLosses(frontierA, frontierB, step): # fine-tuning losses both frontiers cover: the overlap's two ends plus a grid of spacing step inside; [] if none
    low = max(frontierA[0][0], frontierB[0][0])
    high = min(frontierA[-1][0], frontierB[-1][0])
    if low > high:
        return []  # the two settings never reach the same fine-tuning loss
    # Ends stay exact (not rounded): rounding could push one outside a frontier, where forgettingAtLoss refuses
    grid = [float(loss) for loss in np.arange(np.ceil(low / step) * step, high, step) if low < loss < high]
    return sorted({low, *grid, high})
