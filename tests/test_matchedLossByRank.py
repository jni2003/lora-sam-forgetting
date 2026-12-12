# AI Generated tests for per rank matched loss and the rank verdict rule
"""Checks for scripts/matchedLossByRank.py on hand-made frontiers and gap curves with known answers."""

import pytest

from scripts.matchedLossByRank import compareRanks, matchedPoints


def makePoints(pairs): # matched points from (adamwForgetting, gap) pairs, with SAM forgetting = AdamW minus gap
    return [{"fineTuneLoss": 2.0, "sam": adamw - gap, "adamw": adamw, "gap": gap, "interpolatedSpan": 0.0} for adamw, gap in pairs]


def test_matched_points_sit_at_each_frontier_run_inside_the_overlap_with_the_other_base_interpolated():
    samFrontier = [(2.00, 0.30), (2.04, 0.10), (2.10, 0.00)]
    adamwFrontier = [(2.02, 0.40), (2.06, 0.20), (2.20, -0.10)]
    points = matchedPoints(samFrontier, adamwFrontier)

    # SAM's 2.00 run is outside the overlap (AdamW never learned that much); AdamW's 2.20 likewise
    assert [point["fineTuneLoss"] for point in points] == pytest.approx([2.02, 2.04, 2.06, 2.10])
    atAdamwRun = points[0]  # SAM read halfway along its 2.00-2.04 segment
    assert atAdamwRun["sam"] == pytest.approx(0.20)
    assert atAdamwRun["gap"] == pytest.approx(0.20)
    assert atAdamwRun["interpolatedSpan"] == pytest.approx(0.04)  # wider than 0.03: flagged as steep
    atSamRun = points[1]  # AdamW read halfway along its 2.02-2.06 segment
    assert atSamRun["adamw"] == pytest.approx(0.30)
    assert points[3]["interpolatedSpan"] == pytest.approx(0.14)  # AdamW's 2.06-2.20 segment


def test_rank_verdicts_follow_the_logged_rule():
    # AdamW forgetting kept well above every gap, so SAM also forgets and every point is in the damage regime
    lowRank = makePoints([(0.2, 0.05), (0.5, 0.10)])
    shifted = makePoints([(0.2, 0.10), (0.5, 0.15)])  # +0.05 everywhere
    nearlySame = makePoints([(0.2, 0.06), (0.5, 0.12)])  # +0.01 to +0.02
    crossing = makePoints([(0.2, 0.00), (0.5, 0.20)])  # -0.05 at one end, +0.10 at the other

    assert compareRanks(lowRank, shifted)["verdict"] == "own effect"
    assert compareRanks(lowRank, nearlySame)["verdict"] == "only through damage"
    assert compareRanks(lowRank, crossing)["verdict"] == "unclear"
    assert compareRanks(lowRank, shifted)["differences"] == pytest.approx([0.05, 0.05, 0.05])


def test_rank_test_refuses_without_two_damage_points_or_a_shared_damage_range():
    lowRank = makePoints([(0.1, 0.05), (0.2, 0.06)])
    farHigher = makePoints([(0.3, 0.10), (0.5, 0.20)])
    oneDamagePoint = makePoints([(-0.1, 0.05), (0.3, 0.10)])  # the first point has AdamW below 0: offset regime

    assert compareRanks(lowRank, farHigher)["verdict"] == "not tested"
    assert compareRanks(lowRank, oneDamagePoint)["verdict"] == "not tested"
