# AI generated module splitting forgetting into offset recovery and damage by per-file pattern
"""Split a change in held-out DCLM loss into offset recovery and damage, using its pattern across DCLM files.

The released checkpoints sit ~0.3 nats above a nearby point of lower DCLM loss, so any gentle training lowers
held-out DCLM loss. Measured forgetting is therefore offset recovery (negative) plus damage from learning the
fine-tuning task (positive), and its mean alone cannot separate the two. Their patterns across the 100 held-out
DCLM files can:
- the offset profile (per-file loss change after constant-small-lr training on DCLM itself) is reproducible:
  it correlates 0.98 with the same profile from another learning rate and from low-lr StarCoder full FT;
- the damage profile (per-file change of aggressive StarCoder full FT minus low-lr full FT) correlates only
  0.3-0.4 with it.

Method: least-squares regression of a run's centered per-file change on the two centered profiles. Centering
removes the uniform shift across files, which both effects share and which shape cannot attribute. The offset
coefficient a says how much of the offset's shape the change carries; a * mean(offset profile) converts it back
to nats, assuming the offset's uniform part scales with its shape (checked in scripts/offsetVsForgetting.py: it
reproduces the DCLM-trained and low-lr full FT runs' measured drops). A loss gap from lost offset recovery shows
up as a positive offset-attributable change; a gap from damage shows up in the damage coefficient instead.
"""

import numpy as np


def shapeCoefficients(change, offsetProfile, damageProfile): # (offset coefficient, damage coefficient) fitting the centered per-file change
    assert change.ndim == 1 and change.shape == offsetProfile.shape == damageProfile.shape, "one value per file"
    centeredProfiles = np.column_stack([offsetProfile - offsetProfile.mean(), damageProfile - damageProfile.mean()])
    coefficients = np.linalg.lstsq(centeredProfiles, change - change.mean(), rcond=None)[0]
    return float(coefficients[0]), float(coefficients[1])


def offsetAttributableChange(change, offsetProfile, damageProfile, numResamples=2000, seed=0): # dict: offset-attributable nats with a 95% bootstrap interval over files, plus both coefficients
    offsetCoefficient, damageCoefficient = shapeCoefficients(change, offsetProfile, damageProfile)
    # Resample files with replacement, keeping each file's three values together, to get the fit's uncertainty
    rng = np.random.default_rng(seed)
    numFiles = len(change)
    resampled = []
    for _ in range(numResamples):
        files = rng.integers(0, numFiles, numFiles)
        coefficient = shapeCoefficients(change[files], offsetProfile[files], damageProfile[files])[0]
        resampled.append(coefficient * offsetProfile[files].mean())
    low, high = np.percentile(resampled, [2.5, 97.5])
    return {
        "offsetAttributable": offsetCoefficient * float(offsetProfile.mean()),
        "low": float(low),
        "high": float(high),
        "offsetCoefficient": offsetCoefficient,
        "damageCoefficient": damageCoefficient,
    }
