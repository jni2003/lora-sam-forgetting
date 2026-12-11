# AI generated module for splitting sam vs adamw forgetting gaps into offset and damage parts
"""Split a SAM-vs-AdamW forgetting gap into an offset-recovery part and a damage part, with a paired bootstrap over files.

Builds on src/offsetFingerprint.py: a run's per-file change in held-out DCLM loss is fitted on its base's offset and
damage profiles, and its offset-attributable nats are (offset coefficient) x (mean of the offset profile). The rest of
its measured forgetting is the damage part. Each base has its own checkpoint offset, so each run is fitted on its own
base's profiles, and a pair's offset part is the difference of the two offset-attributable values.

Why a paired bootstrap: both runs are scored on the same 100 held-out DCLM files, and some files are harder to
recover or damage for both. Drawing one resample of files per draw and refitting both runs (and their profiles) on it
lets that shared file-to-file variation cancel in the difference, as in a paired test, instead of widening the
interval.
"""

import numpy as np

from src.offsetFingerprint import shapeCoefficients

PART_NAMES = ("gap", "offsetPart", "damagePart")
DAMAGE_THRESHOLD = 0.05  # nats; the gap size the project calls real throughout (seed spread ≤ 0.015)


def splitForgetting(change, offsetProfile, damageProfile): # (forgetting, offset-attributable, damage part) in nats for one run
    offsetCoefficient = shapeCoefficients(change, offsetProfile, damageProfile)[0]
    forgetting = float(change.mean())
    offsetAttributable = offsetCoefficient * float(offsetProfile.mean())
    return forgetting, offsetAttributable, forgetting - offsetAttributable


def pairDifference(adamwRun, samRun, files): # (gap, offset part, damage part), AdamW minus SAM, computed on the given file indices
    adamwSplit = splitForgetting(*(values[files] for values in adamwRun))
    samSplit = splitForgetting(*(values[files] for values in samRun))
    return tuple(adamwValue - samValue for adamwValue, samValue in zip(adamwSplit, samSplit))


def pairedSplit(adamwRun, samRun, numResamples=2000, seed=0): # dict: AdamW-minus-SAM gap, offset part and damage part, each with a 95% paired-bootstrap interval
    # Each run is (per-file change, its base's offset profile, its base's damage profile)
    numFiles = len(adamwRun[0])
    assert all(len(values) == numFiles for values in (*adamwRun, *samRun)), "both runs and their profiles must cover the same files"
    pointEstimate = pairDifference(adamwRun, samRun, np.arange(numFiles))
    rng = np.random.default_rng(seed)
    resampled = np.array([pairDifference(adamwRun, samRun, rng.integers(0, numFiles, numFiles)) for _ in range(numResamples)])
    low, high = np.percentile(resampled, [2.5, 97.5], axis=0)
    result = {}
    for index, name in enumerate(PART_NAMES):
        result[name] = pointEstimate[index]
        result[f"{name}Low"] = float(low[index])
        result[f"{name}High"] = float(high[index])
    return result


def classifyPair(pair): # "damage", "offset" or "mixed" for one pair, by the rule fixed in decision-log.md on 2026-12-10
    halfGap = pair["gap"] / 2
    offsetIntervalIncludesZero = pair["offsetPartLow"] <= 0 <= pair["offsetPartHigh"]
    if pair["damagePart"] >= DAMAGE_THRESHOLD and (offsetIntervalIncludesZero or pair["offsetPart"] < halfGap):
        return "damage"
    if pair["offsetPart"] >= halfGap and not offsetIntervalIncludesZero:
        return "offset"
    return "mixed"
