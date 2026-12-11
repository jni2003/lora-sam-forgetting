# AI generated tests for for the gap figure's pair loader
"""Checks for the pair loader of scripts/plotGapVsForgetting.py: which same-rate pairs become points."""

import json

from scripts.plotGapVsForgetting import loadLossMatchedPairs


def writeFingerprint(path, pairs): # a fingerprint JSON with the fields the loader reads; pairs = [(method, lr, isLossMatched, gap, adamwForgetting)]
    fingerprint = {
        "pairs": [{"method": method, "lr": lr, "isLossMatched": isLossMatched, "gap": gap, "verdict": "damage"}
                  for method, lr, isLossMatched, gap, _ in pairs],
        "runs": [{"base": "adamw", "method": method, "lr": lr, "forgetting": forgetting}
                 for method, lr, _, _, forgetting in pairs]
                + [{"base": "sam", "method": method, "lr": lr, "forgetting": -9.0} for method, lr, _, _, _ in pairs],
    }
    path.write_text(json.dumps(fingerprint))


def test_only_loss_matched_pairs_become_points_with_adamw_forgetting(tmp_path):
    path = tmp_path / "fingerprint.json"
    writeFingerprint(path, [("full", 1e-4, True, 0.10, 0.30), ("full", 5e-4, False, 0.60, 1.50),
                            ("LoRA r64", 1e-3, True, 0.07, 0.20)])

    pairs = loadLossMatchedPairs(path, hasBorrowedReferenceRun=False)

    # x comes from AdamW's run, not SAM's (SAM's forgetting is a sentinel -9 here)
    assert pairs == [("full", 1e-4, 0.30, 0.10, "damage"), ("LoRA r64", 1e-3, 0.20, 0.07, "damage")]


def test_borrowed_10m_reference_run_is_dropped_only_from_longer_run_folders(tmp_path):
    path = tmp_path / "fingerprint.json"
    writeFingerprint(path, [("full", 2e-5, True, -0.015, -0.24), ("full", 2e-4, True, 0.12, 0.26),
                            ("LoRA r64", 2e-5, True, 0.01, -0.10)])

    longFolderPairs = loadLossMatchedPairs(path, hasBorrowedReferenceRun=True)
    tenMillionPairs = loadLossMatchedPairs(path, hasBorrowedReferenceRun=False)

    # only full FT 2e-5 is the borrowed reference; a LoRA run at the same rate is a genuine pair
    assert [(method, lr) for method, lr, _, _, _ in longFolderPairs] == [("full", 2e-4), ("LoRA r64", 2e-5)]
    assert len(tenMillionPairs) == 3
