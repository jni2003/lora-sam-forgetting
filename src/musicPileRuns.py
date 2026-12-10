# AI generated module for loading musicpile runs and applying matched loss rule
"""Load the MusicPile fine-tuning runs and apply the matched-loss rule fixed before they ran.

MusicPile is the second fine-tuning task, a replication of the 60M StarCoder comparison (Watts et al. 2026,
Figure 2 shows SAM's benefit on both). Each run is one point: fine-tuning loss = MusicPile validation loss,
forgetting = held-out DCLM loss minus its base model's. Runs are compared at matched fine-tuning loss along
each setting's Pareto frontier (src/frontier.py), as scripts/matchedLoss.py does for StarCoder.

Two inputs per base: results/musicpile/base_eval_<base>.json (MusicPile val loss of the base, for the
stability rule) and results/base_eval_<base>.json (DCLM loss of the same base, from the StarCoder pipeline).
"""

import json
from pathlib import Path

MATCHED_GAP_THRESHOLD = 0.05  # nats; the SAM-advantage threshold of the StarCoder comparison (decision log, Dec 9)


def loadStableRuns(musicPileDir, dclmBaseDir): # (runs, divergedRuns): lists of {base, method, lr, fineTuneLoss, forgetting}
    """A run is stable only if its MusicPile val loss ends below its base's (the StarCoder rule). Seed reruns of
    one (base, method, lr) are averaged into one point, as scripts/matchedLoss.py does for StarCoder; each seed is
    checked for stability on its own, and diverged seeds are listed individually."""
    musicPileDir, dclmBaseDir = Path(musicPileDir), Path(dclmBaseDir)
    baseMusicPile = {base: json.loads((musicPileDir / f"base_eval_{base}.json").read_text())["datasets"]["musicpile_val"]["loss"]
                     for base in ["sam", "adamw"]}
    baseDclm = {base: json.loads((dclmBaseDir / f"base_eval_{base}.json").read_text())["datasets"]["dclm_heldout"]["loss"]
                for base in ["sam", "adamw"]}
    stableSeeds, divergedRuns = {}, []  # stableSeeds: (base, method, lr) -> [(fineTuneLoss, forgetting)] over seeds
    for path in sorted(musicPileDir.glob("*.json")):
        run = json.loads(path.read_text())
        if "trainLosses" not in run or "musicpile" not in run["args"]["train_data"]:
            continue  # base evals and analysis outputs
        base = "sam" if "olmo-60m-sam" in run["args"]["model"] else "adamw"
        rank = run["args"]["lora_rank"]
        point = {"base": base, "method": "full" if rank is None else f"LoRA r{rank}", "lr": run["args"]["lr"],
                 "fineTuneLoss": run["eval"]["musicpile_val"]["loss"],
                 "forgetting": run["eval"]["dclm_heldout"]["loss"] - baseDclm[base]}
        if point["fineTuneLoss"] >= baseMusicPile[base]:
            divergedRuns.append(point)
            continue
        stableSeeds.setdefault((point["base"], point["method"], point["lr"]), []).append(
            (point["fineTuneLoss"], point["forgetting"]))

    # One point per setting: the mean over its stable seeds (a single seed passes through unchanged)
    runs = [{"base": base, "method": method, "lr": lr,
             "fineTuneLoss": sum(seed[0] for seed in seeds) / len(seeds),
             "forgetting": sum(seed[1] for seed in seeds) / len(seeds)}
            for (base, method, lr), seeds in stableSeeds.items()]
    return runs, divergedRuns


def classifyMatchedGap(rows, threshold=MATCHED_GAP_THRESHOLD): # the verdict for one comparison's rows of {difference, <A>, <B>}
    """difference = B minus A forgetting at each matched fine-tuning loss (scripts/matchedLoss.py's convention),
    so a positive difference means A forgets less. Verdicts:
      "no overlap"        the two settings never reach the same fine-tuning loss: not determinable
      "A forgets less"    A lower by >= threshold at one or more matched losses, never B lower by >= threshold
      "B forgets less"    the mirror image
      "mixed"             each lower by >= threshold somewhere
      "within threshold"  |difference| < threshold everywhere
    One matched point suffices because on StarCoder SAM's advantage appeared only at each method's most
    aggressive end."""
    if not rows:
        return "no overlap"
    isALowerSomewhere = any(row["difference"] >= threshold for row in rows)
    isBLowerSomewhere = any(row["difference"] <= -threshold for row in rows)
    if isALowerSomewhere and isBLowerSomewhere:
        return "mixed"
    if isALowerSomewhere:
        return "A forgets less"
    if isBLowerSomewhere:
        return "B forgets less"
    return "within threshold"


def isOffsetRegimeOnly(rows, nameA, nameB): # True if every matched point has both settings below their base's DCLM loss
    """There, forgetting measures recovery of the checkpoint offset (decision log, Dec 5), not damage, so a
    "within threshold" verdict means the comparison wasn't tested rather than that there's no effect."""
    return bool(rows) and all(row[nameA] < 0 and row[nameB] < 0 for row in rows)
