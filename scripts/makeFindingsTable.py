# AI generated script to build the findings table from the analysis outputs
"""One table of every SAM-vs-AdamW forgetting comparison in the project, for checking numbers while writing the report.

Each row is one setting (model size, task, fine-tuning length) and one fine-tuning method. Two columns are computed
from the analysis outputs, so they can't drift from the results:
- Matched loss (`scripts/matchedLoss.py` / `scripts/matchedLossMusicPile.py` output, Watts et al. 2026's comparison
  at equal fine-tuning loss): the largest AdamW-minus-SAM forgetting gap among matched points where both forgettings
  are above 0 (the "damage regime"). Below 0 both runs sit in the checkpoint offset, where no verdict is drawn.
- Same-rate pairs (`scripts/fingerprintSamVsAdamw.py` output): the gap range over same-rate pairs within 0.025
  fine-tuning loss, and how the per-file fingerprint classifies them (damage / offset / mixed).
The verdict and decision-log columns are copied by hand from the decision log, where each verdict was judged by a
rule fixed before its runs. Matched points can be interpolated on steep frontier segments, so the verdict, not the
largest-gap column, is what to quote (the steep-segment clause asks for a range there).

Usage:  python -m scripts.makeFindingsTable --out results/findingsTable.md
"""

import argparse
import json
from pathlib import Path

from scripts.plotGapVsForgetting import loadLossMatchedPairs

LONG = "results/long"
# (setting, method, matched-loss JSON or None, fingerprint JSON or None, holds borrowed 10M 2e-5 run, verdict,
# decision-log entries). scripts/matchedLoss.py builds frontiers for r8 and r64 only, so the 10M rank sweep has no
# matched-loss JSON and the 40M ranks use scripts/matchedLossByRank.py's output, which has the same layout.
ROWS = [
    ("60M StarCoder, 10M tokens", "full", "results/matchedLoss.json", "results/fingerprintSamVsAdamw.json", False,
     "SAM advantage at the aggressive end: fair gap ~+0.09 at 2.02 (steep AdamW segment); same-rate 3e-4 +0.172 over 4 seeds",
     "2026-12-04 Curvature comparison figure (fair-gap note); 2026-12-04 Seeds 2–3; 2026-12-10 Fingerprint result"),
    ("60M StarCoder, 10M tokens", "LoRA r64", "results/matchedLoss.json", "results/fingerprintSamVsAdamw.json", False,
     "SAM advantage: fair gap +0.07 at 2.295; same-rate 2e-3 +0.135 over 4 seeds (0.028 loss apart)",
     "2026-12-05 LoRA vs full FT at matched loss (job 59449 note); 2026-12-04 Seeds 2–3; 2026-12-10 Fingerprint result"),
    ("60M StarCoder, 10M tokens", "LoRA r8", "results/matchedLoss.json", "results/fingerprintSamVsAdamw.json", False,
     "No advantage beyond 0.05 at matched loss; aggressive end out of reach (7e-3 dominated)",
     "2026-12-09 LoRA r8 7e-3"),
    ("150M StarCoder, 10M tokens", "full", "results/150m/matchedLoss.json", "results/150m/fingerprintSamVsAdamw.json", False,
     "Frontiers stay in the offset regime (+0.069 at 1.832); same-rate 2e-4 / 3e-4 pairs damage-shaped; 2 seeds",
     "2026-12-10 Batch A result; Batch D result; Fingerprint result"),
    ("150M StarCoder, 10M tokens", "LoRA r64", "results/150m/matchedLoss.json", "results/150m/fingerprintSamVsAdamw.json", False,
     "+0.070 at 2.052, offset regime; same-rate 2e-3 damage-shaped; 2 seeds",
     "2026-12-10 Batch D result; Fingerprint result"),
    ("60M MusicPile, 10M tokens", "full", "results/musicpile/matchedLoss.json", None, False,
     "Offset regime only: not determinable; second seeds replicate",
     "2026-12-10 MusicPile verdict; Batch B result"),
    ("60M MusicPile, 10M tokens", "LoRA r64", "results/musicpile/matchedLoss.json", None, False,
     "Offset regime only: not determinable",
     "2026-12-10 MusicPile verdict; Batch B result"),
    ("60M StarCoder, 10M × 4 epochs", "full", f"{LONG}/starcoder_60m_x4/matchedLoss.json", None, False,
     "Repetition effect (memorises the data); no matched damage-regime point",
     "2026-12-10 Longer fine-tuning, first reading"),
    ("60M StarCoder, 10M × 4 epochs", "LoRA r64", f"{LONG}/starcoder_60m_x4/matchedLoss.json", None, False,
     "Repetition effect; frontiers don't overlap",
     "2026-12-10 Longer fine-tuning, first reading"),
    ("150M StarCoder, 10M × 4 epochs", "full", f"{LONG}/starcoder_150m_x4/matchedLoss.json", None, False,
     "Repetition effect; frontiers don't overlap",
     "2026-12-10 Longer fine-tuning, first reading"),
    ("150M StarCoder, 10M × 4 epochs", "LoRA r64", f"{LONG}/starcoder_150m_x4/matchedLoss.json", None, False,
     "Repetition effect; frontiers don't overlap",
     "2026-12-10 150M 4-epoch LoRA r64 complete"),
    ("60M MusicPile, 10M × 4 epochs", "full", f"{LONG}/musicpile_60m_x4/matchedLoss.json", None, False,
     "Repetition effect; offset regime only",
     "2026-12-10 MusicPile 4-epoch"),
    ("60M MusicPile, 10M × 4 epochs", "LoRA r64", f"{LONG}/musicpile_60m_x4/matchedLoss.json", None, False,
     "Repetition effect; offset regime only",
     "2026-12-10 MusicPile 4-epoch"),
    ("60M StarCoder, 40M tokens", "full", f"{LONG}/starcoder_60m_fresh40m/matchedLoss.json",
     f"{LONG}/starcoder_60m_fresh40m/fingerprintSamVsAdamw.json", True,
     "SAM advantage +0.150 at 1.777 (2 seeds), damage-shaped",
     "2026-12-11 Length results complete"),
    ("60M StarCoder, 40M tokens (disjoint slice)", "full", f"{LONG}/starcoder_60m_slice40m/matchedLoss.json",
     f"{LONG}/starcoder_60m_slice40m/fingerprintSamVsAdamw.json", True,
     "Replicates the 40M pair: +0.135, damage-shaped (same-rate pair; each frontier is one point)",
     "2026-12-11 Disjoint 40M data slice"),
    ("60M StarCoder, 40M tokens", "LoRA r64", f"{LONG}/starcoder_60m_fresh40m/matchedLoss.json",
     f"{LONG}/starcoder_60m_fresh40m/fingerprintSamVsAdamw.json", True,
     "SAM advantage, range +0.08 to +0.30 (steep AdamW segment); second seed replicates",
     "2026-12-11 Length results complete; Overnight add-ons read"),
    ("60M StarCoder, 100M tokens", "full", f"{LONG}/starcoder_60m_fresh100m/matchedLoss.json",
     f"{LONG}/starcoder_60m_fresh100m/fingerprintSamVsAdamw.json", True,
     "Within threshold at 1e-4 (+0.04 to +0.09); +0.164 at 2e-4, which supports 'tracks damage'; every pair damage-shaped; 2 seeds",
     "2026-12-11 Length results complete; Overnight add-ons read"),
    ("60M StarCoder, 100M tokens", "LoRA r64", f"{LONG}/starcoder_60m_fresh100m/matchedLoss.json",
     f"{LONG}/starcoder_60m_fresh100m/fingerprintSamVsAdamw.json", True,
     "SAM advantage, range +0.07 to +0.13 (same-rate pairs to matched points on steep segments); damage-shaped; one seed",
     "2026-12-11 Reads: 150M LoRA r64 on 40M (74229), 60M LoRA r64 on 100M (74231), ..."),
    ("60M StarCoder, 140M tokens", "full", f"{LONG}/starcoder_60m_fresh140m/matchedLoss.json",
     f"{LONG}/starcoder_60m_fresh140m/fingerprintSamVsAdamw.json", True,
     ("Shrinking-share test: unclear (both pairs below the 100M gaps, by 0.006 and 0.013 < 0.02); damage-shaped; "
      "one seed. Matched loss +0.038 to -0.021 on two-point steep frontiers, so quote the same-rate pairs"),
     "2026-12-11 Shrinking share read"),
    *[("60M StarCoder, 10M tokens (rank sweep)", method, None, f"{LONG}/starcoder_60m_rank10m/fingerprintSamVsAdamw.json",
       False, "Rank sweep: same line (r16 / r32 / r128 residuals within 0.014 of the 10M reference line)",
       "2026-12-11 LoRA rank sweep read") for method in ("LoRA r16", "LoRA r32", "LoRA r128")],
    ("60M StarCoder, 40M tokens (rank sweep)", "LoRA r8", f"{LONG}/starcoder_60m_rank40m/matchedLossByRank.json",
     f"{LONG}/starcoder_60m_rank40m/fingerprintSamVsAdamw.json", True,
     ("SAM advantage, only just: matched +0.056 / +0.059 (+0.09 / +0.10 before the denser frontier); same-rate pairs "
      "mixed. Rank test (r128 vs r8 at equal AdamW forgetting): not tested, their damage ranges don't overlap"),
     "2026-12-11 Reads: LoRA ranks on 40M tokens; Reads: ... denser r8 / r128 frontiers (74383)"),
    ("60M StarCoder, 40M tokens (rank sweep)", "LoRA r16", f"{LONG}/starcoder_60m_rank40m/matchedLossByRank.json",
     f"{LONG}/starcoder_60m_rank40m/fingerprintSamVsAdamw.json", True,
     "Line rule (residual from the 40M r64 line): unclear",
     "2026-12-11 Reads: LoRA ranks on 40M tokens"),
    ("60M StarCoder, 40M tokens (rank sweep)", "LoRA r128", f"{LONG}/starcoder_60m_rank40m/matchedLossByRank.json",
     f"{LONG}/starcoder_60m_rank40m/fingerprintSamVsAdamw.json", True,
     ("Line rule: unclear. Matched gaps +0.117 to +0.230, within ~0.03 of r64 at the same AdamW forgetting "
      "(descriptive). Rank test vs r8: not tested"),
     "2026-12-11 Reads: LoRA ranks on 40M tokens; Reads: ... denser r8 / r128 frontiers (74383)"),
    ("150M StarCoder, 40M tokens", "full", f"{LONG}/starcoder_150m_fresh40m/matchedLoss.json",
     f"{LONG}/starcoder_150m_fresh40m/fingerprintSamVsAdamw.json", True,
     "SAM advantage, range +0.12 to +0.15, damage-shaped (one seed)",
     "2026-12-11 Overnight add-ons read"),
    ("150M StarCoder, 40M tokens", "LoRA r64", f"{LONG}/starcoder_150m_fresh40m/matchedLoss.json",
     f"{LONG}/starcoder_150m_fresh40m/fingerprintSamVsAdamw.json", True,
     ("SAM advantage from same-rate pairs, seed-averaged (+0.062 at 1.5e-3, +0.096 at 2e-3; SAM learns more in both); "
      "no damage-regime matched point; AdamW's lowest LoRA loss stays above SAM's on both seeds; damage-shaped; "
      "second seed replicates (+0.059, +0.087)"),
     "2026-12-11 Reads: 150M LoRA r64 on 40M (74229), ...; 2026-12-13 Reads: 60M MusicPile LoRA, 150M LoRA r64 seed 1"),
    ("150M StarCoder, 40M tokens", "LoRA r128", f"{LONG}/starcoder_150m_fresh40m/matchedLossByRank.json",
     f"{LONG}/starcoder_150m_fresh40m/fingerprintSamVsAdamw.json", True,
     ("SAM advantage from same-rate pairs (+0.083 at 1e-3, +0.130 at 1.5e-3; SAM learns more in both); no "
      "damage-regime matched point; AdamW's lowest r128 loss stays above SAM's (1.870 vs 1.863); within ~0.02 of r64 "
      "at similar AdamW forgetting (descriptive); damage-shaped; one seed"),
     "2026-12-13 Reads: 150M stability edge, 150M r128 on 40M, LoRA intruder counts"),
    ("150M StarCoder, 100M tokens", "full", f"{LONG}/starcoder_150m_fresh100m/matchedLoss.json",
     f"{LONG}/starcoder_150m_fresh100m/fingerprintSamVsAdamw.json", True,
     ("SAM advantage at 2e-4, +0.13 to +0.19 (same-rate pair to matched point on a steep two-point frontier); "
      "shrinking-share test: unclear (1e-4 pair 0.018 below the 40M gap, margin 0.02); damage-shaped; one seed"),
     "2026-12-11 150M 100M read"),
    ("60M MusicPile, 40M tokens", "full", f"{LONG}/musicpile_60m_fresh40m/matchedLoss.json", None, False,
     "Never reaches the damage regime at matched loss (5e-5 to 5e-4)",
     "2026-12-11 MusicPile 40M fresh tokens; Overnight add-ons read"),
    ("60M MusicPile, 40M tokens", "LoRA r64", f"{LONG}/musicpile_60m_fresh40m/matchedLoss.json", None, False,
     ("Offset regime only: every run forgets < 0 (1e-3 to 3e-3); same-rate gaps -0.011 to +0.002, no SAM advantage; "
      "LoRA barely learns MusicPile (3.00 to 3.03 at every rate); one seed"),
     "2026-12-13 Reads: 60M MusicPile LoRA, 150M LoRA r64 seed 1"),
]


def describeDamageRegimeMatch(matchedLossPath, method): # text: largest AdamW-minus-SAM gap among matched points with both forgettings > 0
    if matchedLossPath is None:
        return "not run"
    comparisons = json.loads(Path(matchedLossPath).read_text())["comparisons"]
    samName, adamwName = f"sam {method}", f"adamw {method}"
    comparison = next(entry for entry in comparisons if entry["a"] == samName and entry["b"] == adamwName)
    if not comparison["rows"]:
        return "none (frontiers don't overlap)"
    damageRows = [row for row in comparison["rows"] if row[samName] > 0 and row[adamwName] > 0]
    if not damageRows:
        return "none with both > 0"
    largest = max(damageRows, key=lambda row: row["difference"])  # difference = AdamW minus SAM
    return f"{largest['difference']:+.3f} at {largest['fineTuneLoss']:.3f} ({len(damageRows)} matched points with both > 0)"


def describeSameRatePairs(fingerprintPath, hasBorrowedReferenceRun, method): # text: gap range and fingerprint verdicts of the loss-matched same-rate pairs
    if fingerprintPath is None:
        return "no fingerprint"
    pairs = [pair for pair in loadLossMatchedPairs(fingerprintPath, hasBorrowedReferenceRun) if pair[0] == method]
    if not pairs:
        return "none within 0.025 loss"
    gaps = [pair[3] for pair in pairs]
    verdicts = [pair[4] for pair in pairs]
    verdictCounts = ", ".join(f"{verdict} {verdicts.count(verdict)}" for verdict in sorted(set(verdicts)))
    gapRange = f"{gaps[0]:+.3f}" if len(gaps) == 1 else f"{min(gaps):+.3f} to {max(gaps):+.3f}"
    pairCount = "1 pair" if len(pairs) == 1 else f"{len(pairs)} pairs"
    return f"{pairCount}: {gapRange}; {verdictCounts}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # No default: a default output path once overwrote results/matchedLoss.json
    parser.add_argument("--out", required=True, help="markdown file to write, e.g. results/findingsTable.md")
    args = parser.parse_args()
    lines = ["| setting | method | largest damage-regime matched gap (AdamW − SAM) | same-rate pairs within 0.025 loss | verdict | decision log |",
             "|---|---|---|---|---|---|"]
    for setting, method, matchedLossPath, fingerprintPath, hasBorrowedReferenceRun, verdict, logEntries in ROWS:
        matched = describeDamageRegimeMatch(matchedLossPath, method)
        sameRate = describeSameRatePairs(fingerprintPath, hasBorrowedReferenceRun, method)
        lines.append(f"| {setting} | {method} | {matched} | {sameRate} | {verdict} | {logEntries} |")
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"saved {args.out}")
