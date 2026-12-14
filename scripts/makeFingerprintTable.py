# AI generated script to make the table splitting SAM's forgetting advantage into recovered offset and less damage
"""Markdown table: each judged SAM-vs-AdamW pair's forgetting advantage split into recovered offset and less damage.

The released checkpoints sit about 0.3 nats above their lowest held-out DCLM loss, and fine-tuning recovers part of
that offset. A lower measured forgetting on the SAM base could therefore mean less damage, or more offset recovered.
scripts/fingerprintSamVsAdamw.py splits each same-rate pair's gap (AdamW forgetting − SAM forgetting) into an
offset-shaped part and a damage-shaped part from the per-file pattern of each run's DCLM loss change
(src/pairedFingerprint.py), with 95% paired-bootstrap intervals over the 100 held-out files.

Only judged pairs are listed: both bases within the script's StarCoder-loss match, and a gap of at least
MIN_JUDGED_GAP nats, the threshold the script's rule uses. Smaller gaps leave no SAM advantage to split.

Usage:  python -m scripts.makeFingerprintTable --out results/fingerprintTable.md
"""

import argparse
import json
from pathlib import Path

FINGERPRINTS = {"60M": Path("results/fingerprintSamVsAdamw.json"), "150M": Path("results/150m/fingerprintSamVsAdamw.json")}
MIN_JUDGED_GAP = 0.05  # nats; the rule in scripts/fingerprintSamVsAdamw.py gives no verdict weight below this
METHOD_LABELS = {"full": "Full Finetuning", "LoRA r8": "LoRA Rank 8", "LoRA r64": "LoRA Rank 64"}
METHOD_ORDER = ["LoRA r8", "LoRA r64", "full"]
# The fingerprint script's verdicts in plain words: "damage" is the rise in DCLM loss caused by learning code
VERDICT_LABELS = {"damage": "smaller rise from learning code", "offset": "more recovery", "mixed": "mixed"}


def rateText(lr): # "2e-4", the spelling the run names and the other README tables use (Python's own gives "2e-04")
    return f"{lr:.0e}".replace("e-0", "e-")


def withInterval(pair, part): # "+0.073 [+0.060, +0.083]" for one split part of a pair
    return f"{pair[part]:+.3f} [{pair[part + 'Low']:+.3f}, {pair[part + 'High']:+.3f}]"


def judgedPairs(pairs): # the loss-matched pairs with a gap ≥ MIN_JUDGED_GAP, sorted by method then learning rate
    judged = [pair for pair in pairs if pair["isLossMatched"] and pair["gap"] >= MIN_JUDGED_GAP]
    return sorted(judged, key=lambda pair: (METHOD_ORDER.index(pair["method"]), pair["lr"]))


def tableRows(pairsBySize): # one markdown row per judged pair, sizes in the order given
    rows = []
    for size, pairs in pairsBySize.items():
        for pair in judgedPairs(pairs):
            assert pair["verdict"] is not None, f"{size} {pair['method']} lr {pair['lr']}: a judged pair has no verdict"
            rows.append(f"| {size} | {METHOD_LABELS[pair['method']]} | {rateText(pair['lr'])} | {pair['gap']:+.3f} | "
                        f"{withInterval(pair, 'offsetPart')} | {withInterval(pair, 'damagePart')} | {VERDICT_LABELS[pair['verdict']]} |")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/fingerprintTable.md")
    args = parser.parse_args()

    pairsBySize = {size: json.loads(path.read_text())["pairs"] for size, path in FINGERPRINTS.items()}
    lines = ["| model size | method | learning rate | SAM advantage (AdamW − SAM forgetting) | "
             "part from recovering more of the 0.3 nats | part from a smaller rise caused by learning code | reading |",
             "|---|---|---|---|---|---|---|", *tableRows(pairsBySize)]
    Path(args.out).write_text("\n".join(lines) + "\n")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
