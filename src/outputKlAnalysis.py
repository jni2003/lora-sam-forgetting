# AI generated decision rules for the output KL forgetting questions
"""Decision rules for the output-KL forgetting test (RL's Razor; Shenfeld, Pari & Agrawal 2025), fixed in the decision log on Dec 9.

Shenfeld et al. report forgetting as one function of E_{x~new task}[KL(π0‖π)] across training methods. Two readouts:
- Matched KL (question a): two methods are on one curve if, at every KL both reach, they forget the same.
- Explained share (questions b, c): two settings reach the same fine-tuning loss with forgetting F_other vs F_ref.
  Moving along the reference's own forgetting-vs-KL sweep from its KL to the other's KL predicts a forgetting
  difference F_ref(KL_other) − F_ref(KL_ref). The share of the actual difference F_other − F_ref it accounts for
  says whether the other setting forgets less because its outputs moved less (share near 1: "closer solution",
  RL's Razor) or because the same output shift spills less onto pretraining data (share near 0, Watts et al.'s
  curvature of the pretraining loss).
A sweep is a list of (KL, forgetting) points, one per learning rate, seeds averaged. Values between points are linear
interpolations; nothing is extrapolated (same rule as src/frontier.py).
"""

import numpy as np

from src.frontier import forgettingAtLoss

ONE_CURVE_GAP = 0.03       # nats; ≈ 3× the seed SD of forgetting (≤ 0.01, Dec 4 seeds)
SEPARATE_CURVES_GAP = 0.05  # nats; the band used for every gap verdict since Dec 5
CLOSER_SOLUTION_SHARE = 0.7
SPILL_OVER_SHARE = 0.3
KL_NOISE_MULTIPLE = 3      # a KL difference counts only beyond 3 seed SDs of KL
MIN_MATCHED_LOSS_GAP = 0.05  # nats; (b) and (c) are asked only where the matched-loss forgetting gap is at least this
OFFSET_KL_MULTIPLE = 2     # flag KLs below 2× the base's largest DCLM-control KL: at least half could be offset repair


def forgettingAtKl(sweep, kl): # forgetting interpolated along a sweep at this KL; None outside its range
    # src/frontier's interpolation works on any (x, forgetting) list sorted by x; here x is KL, not fine-tuning loss
    return forgettingAtLoss(sorted(sweep), kl)


def sharedPoints(sweepA, sweepB): # KL values both sweeps cover: the overlap's ends plus every measured KL inside it; [] if none
    # Measured points rather than a fixed grid: the KL scale isn't known in advance, and at each point one side is a real run
    low = max(min(kl for kl, _ in sweepA), min(kl for kl, _ in sweepB))
    high = min(max(kl for kl, _ in sweepA), max(kl for kl, _ in sweepB))
    if low > high:
        return []
    inside = [kl for kl, _ in sweepA + sweepB if low < kl < high]
    return sorted({low, high, *inside})


def matchedKlGaps(sweepA, sweepB, offsetKlThreshold): # [{kl, forgettingA, forgettingB, gap (B − A), isOffsetRegime}] at shared KLs
    gaps = []
    for kl in sharedPoints(sweepA, sweepB):
        forgettingA, forgettingB = forgettingAtKl(sweepA, kl), forgettingAtKl(sweepB, kl)
        # Below the threshold at least half the KL could be checkpoint-offset repair rather than task learning
        gaps.append({"kl": kl, "forgettingA": forgettingA, "forgettingB": forgettingB,
                     "gap": forgettingB - forgettingA, "isOffsetRegime": kl < offsetKlThreshold})
    return gaps


def oneCurveVerdict(gaps): # "one curve" / "separate curves" / "mixed" / "no deciding points", from points outside the offset regime
    deciding = [abs(gap["gap"]) for gap in gaps if not gap["isOffsetRegime"]]
    if not deciding:
        return "no deciding points"
    if max(deciding) <= ONE_CURVE_GAP:
        return "one curve"
    if min(deciding) >= SEPARATE_CURVES_GAP:
        return "separate curves"
    return "mixed"


def explainedShare(referenceSweep, referenceKl, referenceForgetting, otherKl, otherForgetting, klNoise): # dict: share, bound, flags
    # share = [F_ref(KL_other) − F_ref(KL_ref)] / (F_other − F_ref), with F_ref read on referenceSweep at both KLs.
    # KLs within KL_NOISE_MULTIPLE × klNoise of each other count as equal (share 0). If KL_other lies outside the
    # reference sweep it is read at the nearest end; assuming forgetting keeps rising with KL beyond the sweep, the
    # result is then a bound ("lower" or "upper") rather than a value.
    gap = otherForgetting - referenceForgetting
    isKlDifferenceNoise = abs(otherKl - referenceKl) <= KL_NOISE_MULTIPLE * klNoise
    if isKlDifferenceNoise:
        return {"share": 0.0, "bound": None, "isKlDifferenceNoise": True}
    sweepKls = [kl for kl, _ in referenceSweep]
    readKl = float(np.clip(otherKl, min(sweepKls), max(sweepKls)))
    share = (forgettingAtKl(referenceSweep, readKl) - forgettingAtKl(referenceSweep, referenceKl)) / gap
    bound = None
    if readKl != otherKl:
        # Clamping below the sweep overstates F_ref(KL_other), above it understates it; dividing by a negative gap flips which
        isNumeratorOverstated = otherKl < readKl
        bound = "upper" if isNumeratorOverstated == (gap > 0) else "lower"
    return {"share": float(share), "bound": bound, "isKlDifferenceNoise": False}


def shareVerdict(result): # verdict band for an explainedShare result; a bound decides only if it lies inside a band
    share, bound = result["share"], result["bound"]
    if share >= CLOSER_SOLUTION_SHARE and bound in (None, "lower"):
        return "closer solution"
    if share <= SPILL_OVER_SHARE and bound in (None, "upper"):
        return "same KL, less spill-over"
    if bound is None:
        return "both"
    return "not determinable"


def quadraticRSquared(pointsByGroup): # {"pooled": R² of one quadratic in KL for all points, "perGroup": R² with one quadratic per group}
    # Shenfeld et al. fit forgetting as a quadratic in KL; comparing one shared fit with per-group fits shows how much
    # of the spread needs a separate curve per method
    allPoints = [point for points in pointsByGroup.values() for point in points]
    forgetting = np.array([f for _, f in allPoints])
    totalSquares = ((forgetting - forgetting.mean()) ** 2).sum()

    def residualSquares(points): # squared residuals of the least-squares quadratic through these points
        kls, values = np.array([k for k, _ in points]), np.array([f for _, f in points])
        assert len(points) >= 3, "a quadratic needs at least 3 points"
        return ((np.polyval(np.polyfit(kls, values, 2), kls) - values) ** 2).sum()

    return {"pooled": float(1 - residualSquares(allPoints) / totalSquares),
            "perGroup": float(1 - sum(residualSquares(points) for points in pointsByGroup.values()) / totalSquares)}


def spearman(x, y): # Spearman rank correlation (Pearson correlation of the ranks; ties are not expected for real-valued KLs)
    ranksX, ranksY = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(ranksX, ranksY)[0, 1])
