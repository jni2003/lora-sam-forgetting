# AI generated tests for offset and damage split
"""Checks for src/offsetFingerprint.py on planted per-file profiles with known offset and damage shares."""

import numpy as np
import pytest

from src.offsetFingerprint import offsetAttributableChange, shapeCoefficients

NUM_FILES = 100  # as in the held-out DCLM eval


def plantedProfiles(): # (offset, damage) per-file profiles with the real data's scale and a ~0.35 correlation between them
    rng = np.random.default_rng(1)
    offsetShape, independentShape = rng.normal(size=(2, NUM_FILES))
    offsetProfile = -0.3 + 0.035 * offsetShape  # ~0.3 nat drop, file-to-file spread as measured
    damageProfile = 0.4 + 0.045 * (0.35 * offsetShape + 0.94 * independentShape)
    return offsetProfile, damageProfile


def test_planted_mixture_returns_its_coefficients():
    offsetProfile, damageProfile = plantedProfiles()
    change = 0.8 * offsetProfile + 1.5 * damageProfile
    assert shapeCoefficients(change, offsetProfile, damageProfile) == pytest.approx((0.8, 1.5))


def test_lost_offset_recovery_is_attributed_to_the_offset_with_a_positive_sign():
    # A run that recovers 60% less of the offset than its comparison: the gap is +0.6 * 0.3 nats, all offset
    offsetProfile, damageProfile = plantedProfiles()
    noise = np.random.default_rng(2).normal(scale=0.005, size=NUM_FILES)
    gap = -0.6 * offsetProfile + noise
    result = offsetAttributableChange(gap, offsetProfile, damageProfile, numResamples=500)
    assert result["offsetAttributable"] == pytest.approx(gap.mean(), abs=0.02)
    assert result["low"] > 0.1
    assert abs(result["damageCoefficient"]) < 0.1


def test_pure_damage_gap_gets_no_offset_share():
    offsetProfile, damageProfile = plantedProfiles()
    noise = np.random.default_rng(3).normal(scale=0.005, size=NUM_FILES)
    gap = 0.5 * damageProfile + noise
    result = offsetAttributableChange(gap, offsetProfile, damageProfile, numResamples=500)
    assert result["low"] < 0 < result["high"]
    assert abs(result["offsetAttributable"]) < 0.02
    assert result["damageCoefficient"] == pytest.approx(0.5, abs=0.05)
