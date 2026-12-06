# AI generated tests for tradoff curve, interpolation, and shared loss range
"""Checks for src/frontier.py on hand-made trade-off curves with known answers."""

import pytest

from src.frontier import forgettingAtLoss, paretoFrontier, sharedLosses


def test_frontier_drops_runs_beaten_on_both_axes():
    # A learning-rate sweep that bends back: (2.0, 0.9) learns less AND forgets more than (1.9, 0.5)
    points = [(2.4, -0.2), (2.1, 0.0), (1.9, 0.5), (2.0, 0.9)]
    assert paretoFrontier(points) == [(1.9, 0.5), (2.1, 0.0), (2.4, -0.2)]


def test_interpolation_is_linear_between_frontier_runs_and_refuses_to_extrapolate():
    frontier = [(2.0, 0.4), (2.2, 0.0)]
    assert forgettingAtLoss(frontier, 2.1) == pytest.approx(0.2)  # halfway between the two runs
    assert forgettingAtLoss(frontier, 2.0) == pytest.approx(0.4)  # endpoints are measured runs
    assert forgettingAtLoss(frontier, 1.95) is None  # learned more than any run did
    assert forgettingAtLoss(frontier, 2.25) is None


def test_shared_losses_span_the_overlap_and_every_one_can_be_read_off_both_frontiers():
    # Ends with many decimals, as real averaged losses have: rounding them once pushed an end outside a frontier
    frontierA = [(2.01834567, 0.3), (2.3, -0.2)]
    frontierB = [(1.9, 0.5), (2.21234567, -0.1)]
    losses = sharedLosses(frontierA, frontierB, 0.05)
    assert losses == pytest.approx([2.01834567, 2.05, 2.10, 2.15, 2.20, 2.21234567])
    assert all(forgettingAtLoss(frontier, loss) is not None for loss in losses for frontier in (frontierA, frontierB))
    assert sharedLosses([(2.5, 0.0), (2.6, -0.1)], frontierB, 0.05) == []  # no overlap
