# AI generated tests for the output kl decision rules
"""Checks for src/outputKlAnalysis.py on hand-made sweeps with known answers (the decision log's Dec 9 rules)."""

import numpy as np
import pytest

from src.outputKlAnalysis import (explainedShare, matchedKlGaps, oneCurveVerdict, quadraticRSquared, shareVerdict,
                                  sharedPoints, spearman)


def test_shared_points_are_the_overlap_ends_plus_every_measured_point_inside():
    sweepA = [(0.1, 0.0), (0.3, 0.2), (0.6, 0.5)]
    sweepB = [(0.2, 0.1), (0.4, 0.3), (0.9, 0.8)]
    assert sharedPoints(sweepA, sweepB) == pytest.approx([0.2, 0.3, 0.4, 0.6])
    assert sharedPoints(sweepA, [(0.7, 0.0), (0.8, 0.1)]) == []  # KL ranges never meet


def test_two_methods_on_the_same_curve_give_one_curve():
    curve = lambda kl: 2 * kl ** 2 - 0.2  # any shared forgetting-vs-KL law
    sweepA = [(kl, curve(kl)) for kl in [0.1, 0.3, 0.5, 0.7]]
    sweepB = [(kl, curve(kl)) for kl in [0.2, 0.4, 0.6]]
    gaps = matchedKlGaps(sweepA, sweepB, offsetKlThreshold=0.0)
    # Linear interpolation of a curved law leaves a small error (here 0.02 between points 0.2 apart); still inside 0.03
    assert all(abs(gap["gap"]) < 0.03 for gap in gaps)
    assert oneCurveVerdict(gaps) == "one curve"


def test_a_shifted_curve_gives_separate_curves_and_a_partial_shift_gives_mixed():
    sweepA = [(0.1, 0.0), (0.5, 0.4)]
    assert oneCurveVerdict(matchedKlGaps(sweepA, [(0.1, 0.1), (0.5, 0.5)], 0.0)) == "separate curves"
    # Gap 0 at one end and 0.1 at the other: neither every gap ≤ 0.03 nor every gap ≥ 0.05
    assert oneCurveVerdict(matchedKlGaps(sweepA, [(0.1, 0.0), (0.5, 0.5)], 0.0)) == "mixed"


def test_points_in_the_offset_regime_are_flagged_and_do_not_decide():
    # Below the threshold the curves differ by 0.2; above it they agree. Only the agreeing part may decide.
    sweepA = [(0.1, 0.0), (0.2, 0.1), (0.5, 0.4)]
    sweepB = [(0.1, 0.2), (0.2, 0.1), (0.5, 0.4)]
    gaps = matchedKlGaps(sweepA, sweepB, offsetKlThreshold=0.15)
    assert [gap["isOffsetRegime"] for gap in gaps] == [True, False, False]
    assert oneCurveVerdict(gaps) == "one curve"
    assert oneCurveVerdict(matchedKlGaps(sweepA, sweepB, offsetKlThreshold=1.0)) == "no deciding points"


def test_share_is_one_when_the_kl_difference_explains_the_whole_gap_and_zero_when_kl_is_equal():
    referenceSweep = [(0.0, 0.0), (1.0, 1.0)]  # reference forgets exactly its KL
    # Other method at matched loss: KL 0.5, forgetting 0.5 = what the reference forgets at KL 0.5 → all explained
    assert explainedShare(referenceSweep, 1.0, 1.0, 0.5, 0.5, klNoise=0.0)["share"] == pytest.approx(1.0)
    # Same KL as the reference but forgets 0.5 less → none explained by KL
    assert explainedShare(referenceSweep, 1.0, 1.0, 1.0, 0.5, klNoise=0.0)["share"] == pytest.approx(0.0)
    # Half the gap from KL: other at KL 0.75 (reference would forget 0.75), forgets 0.5
    assert explainedShare(referenceSweep, 1.0, 1.0, 0.75, 0.5, klNoise=0.0)["share"] == pytest.approx(0.5)


def test_a_kl_difference_within_noise_counts_as_equal_kl():
    referenceSweep = [(0.0, 0.0), (1.0, 1.0)]
    result = explainedShare(referenceSweep, 1.0, 1.0, 0.95, 0.5, klNoise=0.02)  # |ΔKL| 0.05 ≤ 3 × 0.02
    assert result["share"] == 0.0 and result["isKlDifferenceNoise"]


def test_kl_outside_the_reference_sweep_gives_a_bound_not_a_value():
    referenceSweep = [(0.4, 0.4), (1.0, 1.0)]
    below = explainedShare(referenceSweep, 1.0, 1.0, 0.1, 0.2, klNoise=0.0)
    # Read at the sweep's lowest KL (0.4): (1.0 − 0.4) / 0.8 = 0.75; the true KL is lower, so the share is at least that
    assert below["share"] == pytest.approx(0.75) and below["bound"] == "lower"
    above = explainedShare(referenceSweep, 0.4, 0.4, 1.5, 0.1, klNoise=0.0)
    assert above["bound"] == "upper"


def test_share_verdict_bands_and_bounds():
    assert shareVerdict({"share": 0.8, "bound": None}) == "closer solution"
    assert shareVerdict({"share": 0.2, "bound": None}) == "same KL, less spill-over"
    assert shareVerdict({"share": 0.5, "bound": None}) == "both"
    assert shareVerdict({"share": 0.75, "bound": "lower"}) == "closer solution"
    assert shareVerdict({"share": 0.5, "bound": "lower"}) == "not determinable"
    assert shareVerdict({"share": 0.1, "bound": "upper"}) == "same KL, less spill-over"


def test_quadratic_r_squared_is_one_for_an_exact_quadratic_and_pooling_hurts_two_shifted_ones():
    kls = np.linspace(0.1, 1.0, 6)
    groupA = [(kl, 1 + kl + kl ** 2) for kl in kls]
    groupB = [(kl, 2 + kl + kl ** 2) for kl in kls]  # same shape, shifted by 1
    assert quadraticRSquared({"a": groupA})["pooled"] == pytest.approx(1.0)
    fit = quadraticRSquared({"a": groupA, "b": groupB})
    assert fit["perGroup"] == pytest.approx(1.0) and fit["pooled"] < 0.8


def test_spearman_is_one_for_any_increasing_relation():
    assert spearman([0.1, 0.2, 0.5, 0.9], [1, 4, 25, 81]) == pytest.approx(1.0)
    assert spearman([0.1, 0.2, 0.5], [3, 2, 1]) == pytest.approx(-1.0)
