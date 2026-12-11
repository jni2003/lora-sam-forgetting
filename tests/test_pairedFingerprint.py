# AI generated tests for the paired offset and damage split
"""Checks for src/pairedFingerprint.py on planted per-file changes whose offset and damage parts are known."""

import numpy as np
import pytest

from src.pairedFingerprint import classifyPair, pairedSplit

NUM_FILES = 100  # as in the held-out DCLM eval
NUM_RESAMPLES = 300  # enough to locate an interval; the planted cases are exact or nearly so


def plantedProfiles(seed): # (offset, damage) per-file profiles at the real data's scale, correlated ~0.35 like the measured ones
    rng = np.random.default_rng(seed)
    offsetShape, independentShape = rng.normal(size=(2, NUM_FILES))
    offsetProfile = -0.33 + 0.035 * offsetShape  # ~0.33-nat drop with the measured file-to-file spread
    damageProfile = 0.6 + 0.05 * (0.35 * offsetShape + 0.94 * independentShape)
    return offsetProfile, damageProfile


def plantedSamChange(offsetProfile, damageProfile): # a SAM run that recovers most of the offset and has a little damage, plus file noise
    noise = np.random.default_rng(7).normal(scale=0.005, size=NUM_FILES)
    return 0.7 * offsetProfile + 0.1 * damageProfile + noise


def test_adding_a_damage_profile_multiple_is_all_damage():
    offsetProfile, damageProfile = plantedProfiles(1)
    samChange = plantedSamChange(offsetProfile, damageProfile)
    damageScale = 0.15
    adamwChange = samChange + damageScale * damageProfile
    pair = pairedSplit((adamwChange, offsetProfile, damageProfile), (samChange, offsetProfile, damageProfile),
                       numResamples=NUM_RESAMPLES)
    # In nats, adding damageScale times the damage profile shifts forgetting by damageScale * mean(damage profile)
    assert pair["damagePart"] == pytest.approx(damageScale * damageProfile.mean())
    assert pair["offsetPart"] == pytest.approx(0, abs=1e-9)
    assert pair["gap"] == pytest.approx(pair["damagePart"])
    assert classifyPair(pair) == "damage"


def test_adding_an_offset_profile_multiple_is_all_offset():
    # AdamW recovers 0.3 of the offset less than SAM (minus sign: the offset profile is a drop)
    offsetProfile, damageProfile = plantedProfiles(2)
    samChange = plantedSamChange(offsetProfile, damageProfile)
    offsetScale = -0.3
    adamwChange = samChange + offsetScale * offsetProfile
    pair = pairedSplit((adamwChange, offsetProfile, damageProfile), (samChange, offsetProfile, damageProfile),
                       numResamples=NUM_RESAMPLES)
    assert pair["offsetPart"] == pytest.approx(offsetScale * offsetProfile.mean())
    assert pair["damagePart"] == pytest.approx(0, abs=1e-9)
    assert pair["offsetPartLow"] > 0
    assert classifyPair(pair) == "offset"


def test_each_run_is_split_on_its_own_base_profiles():
    # Different offset and damage profiles per base; swapping them would break these sums
    samOffset, samDamage = plantedProfiles(3)
    adamwOffset, adamwDamage = plantedProfiles(4)
    adamwOffset = adamwOffset - 0.02  # AdamW's offset 0.02 deeper, as measured at 60M
    samChange = 0.8 * samOffset + 0.2 * samDamage
    adamwChange = 0.6 * adamwOffset + 0.3 * adamwDamage
    pair = pairedSplit((adamwChange, adamwOffset, adamwDamage), (samChange, samOffset, samDamage), numResamples=NUM_RESAMPLES)
    assert pair["offsetPart"] == pytest.approx(0.6 * adamwOffset.mean() - 0.8 * samOffset.mean())
    assert pair["damagePart"] == pytest.approx(0.3 * adamwDamage.mean() - 0.2 * samDamage.mean())


def test_identical_runs_have_a_zero_width_interval_at_zero():
    offsetProfile, damageProfile = plantedProfiles(5)
    run = (plantedSamChange(offsetProfile, damageProfile), offsetProfile, damageProfile)
    pair = pairedSplit(run, run, numResamples=NUM_RESAMPLES)
    for name in ["gap", "offsetPart", "damagePart"]:
        assert pair[name] == pair[f"{name}Low"] == pair[f"{name}High"] == 0


def pairSummary(gap, offsetPart, offsetPartLow, offsetPartHigh): # the fields classifyPair reads, damage part implied by the gap
    return {"gap": gap, "offsetPart": offsetPart, "offsetPartLow": offsetPartLow, "offsetPartHigh": offsetPartHigh,
            "damagePart": gap - offsetPart}


@pytest.mark.parametrize("pair, expected", [
    (pairSummary(0.07, 0.01, -0.01, 0.03), "damage"),   # offset interval includes 0
    (pairSummary(0.08, 0.02, 0.01, 0.03), "damage"),    # offset interval excludes 0, but under half the gap
    (pairSummary(0.07, 0.05, 0.03, 0.07), "offset"),    # offset ≥ half the gap, interval excludes 0
    (pairSummary(0.07, 0.04, -0.01, 0.09), "mixed"),    # offset ≥ half the gap but its interval includes 0
    (pairSummary(0.06, 0.02, -0.01, 0.05), "mixed"),    # damage part 0.04, below 0.05
])
def test_decision_rule(pair, expected):
    assert classifyPair(pair) == expected
