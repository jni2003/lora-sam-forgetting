# AI generated tests for the findings table's cols
"""Checks for scripts/makeFindingsTable.py: which matched points and same-rate pairs its computed columns describe."""

import json

from scripts.makeFindingsTable import describeDamageRegimeMatch, describeSameRatePairs


def writeMatchedLoss(path, rows): # a matched-loss JSON with one SAM-vs-AdamW full FT comparison; rows = [(loss, samForgetting, adamwForgetting)]
    comparison = {"a": "sam full", "b": "adamw full",
                  "rows": [{"fineTuneLoss": loss, "sam full": sam, "adamw full": adamw, "difference": adamw - sam}
                           for loss, sam, adamw in rows]}
    other = {"a": "sam full", "b": "sam LoRA r64", "rows": [{"fineTuneLoss": 2.0, "sam full": 0.9, "sam LoRA r64": 0.1, "difference": -0.8}]}
    path.write_text(json.dumps({"comparisons": [other, comparison]}))


def test_largest_gap_counts_only_points_where_both_bases_forget(tmp_path):
    path = tmp_path / "matchedLoss.json"
    # the 0.40 gap has SAM below 0, so it isn't a damage-regime point; the method-mixing comparison is ignored
    writeMatchedLoss(path, [(1.70, -0.10, 0.30), (1.75, 0.10, 0.25), (1.80, 0.05, 0.10)])

    assert describeDamageRegimeMatch(path, "full") == "+0.150 at 1.750 (2 matched points with both > 0)"


def test_missing_overlap_offset_only_and_no_analysis_are_told_apart(tmp_path):
    noOverlap, offsetOnly = tmp_path / "noOverlap.json", tmp_path / "offsetOnly.json"
    writeMatchedLoss(noOverlap, [])
    writeMatchedLoss(offsetOnly, [(2.0, -0.10, 0.05)])

    assert describeDamageRegimeMatch(noOverlap, "full") == "none (frontiers don't overlap)"
    assert describeDamageRegimeMatch(offsetOnly, "full") == "none with both > 0"
    assert describeDamageRegimeMatch(None, "LoRA r16") == "not run"  # rank sweep: no matched-loss frontiers


def test_same_rate_pairs_are_filtered_by_method(tmp_path):
    path = tmp_path / "fingerprint.json"
    pairs = [("full", 1e-4, 0.07, "damage", 0.3), ("full", 5e-5, 0.02, "mixed", -0.1), ("LoRA r64", 1e-3, 0.30, "damage", 0.4)]
    path.write_text(json.dumps({
        "pairs": [{"method": method, "lr": lr, "isLossMatched": True, "gap": gap, "verdict": verdict}
                  for method, lr, gap, verdict, _ in pairs],
        "runs": [{"base": "adamw", "method": method, "lr": lr, "forgetting": forgetting} for method, lr, _, _, forgetting in pairs],
    }))

    assert describeSameRatePairs(path, False, "full") == "2 pairs: +0.020 to +0.070; damage 1, mixed 1"
    assert describeSameRatePairs(None, False, "full") == "no fingerprint"
