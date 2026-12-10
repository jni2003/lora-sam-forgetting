# AI genereated tests for music pile run loading and verdict
"""Checks for src/musicPileRuns.py on fake result files and hand-made matched-loss rows with known answers."""

import json

import pytest

from src.musicPileRuns import classifyMatchedGap, isOffsetRegimeOnly, loadStableRuns


def writeJson(path, content): # helper: one result file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content))


def fakeRun(base, lr, rank, musicPileLoss, dclmLoss, trainData="data/musicpile_train.npy"): # shaped like scripts/train.py output
    return {"args": {"model": f"checkpoints/olmo-60m-{base}", "lr": lr, "lora_rank": rank, "train_data": trainData},
            "trainLosses": [1.0], "eval": {"musicpile_val": {"loss": musicPileLoss}, "dclm_heldout": {"loss": dclmLoss}}}


@pytest.fixture
def resultDirs(tmp_path): # (musicPileDir, dclmBaseDir) with base evals: SAM DCLM 3.70 / MusicPile 2.5; AdamW 3.80 / 2.6
    musicPileDir, dclmBaseDir = tmp_path / "results" / "musicpile", tmp_path / "results"
    for base, dclm, musicPile in [("sam", 3.70, 2.5), ("adamw", 3.80, 2.6)]:
        writeJson(dclmBaseDir / f"base_eval_{base}.json", {"datasets": {"dclm_heldout": {"loss": dclm}, "starcoder_val": {"loss": 9.0}}})
        writeJson(musicPileDir / f"base_eval_{base}.json", {"datasets": {"musicpile_val": {"loss": musicPile}}})
    return musicPileDir, dclmBaseDir


def test_forgetting_uses_each_runs_own_base_and_diverged_runs_are_set_aside(resultDirs):
    musicPileDir, dclmBaseDir = resultDirs
    writeJson(musicPileDir / "sam_full_lr5e-5.json", fakeRun("sam", 5e-5, None, 1.9, 3.75))
    writeJson(musicPileDir / "adamw_lora64_lr1e-3.json", fakeRun("adamw", 1e-3, 64, 2.0, 3.70))
    writeJson(musicPileDir / "adamw_full_lr8e-4.json", fakeRun("adamw", 8e-4, None, 2.7, 5.0))  # above AdamW base 2.6
    runs, diverged = loadStableRuns(musicPileDir, dclmBaseDir)
    byName = {(run["base"], run["method"]): run for run in runs}
    assert byName[("sam", "full")]["forgetting"] == pytest.approx(0.05)  # 3.75 - SAM base 3.70
    assert byName[("adamw", "LoRA r64")]["forgetting"] == pytest.approx(-0.10)  # 3.70 - AdamW base 3.80
    assert [(run["base"], run["lr"]) for run in diverged] == [("adamw", 8e-4)]


def test_runs_trained_on_other_data_are_ignored(resultDirs):
    musicPileDir, dclmBaseDir = resultDirs
    writeJson(musicPileDir / "sam_full_lr5e-5.json", fakeRun("sam", 5e-5, None, 1.9, 3.75, trainData="data/starcoder_train.npy"))
    assert loadStableRuns(musicPileDir, dclmBaseDir) == ([], [])


def test_seed_reruns_are_averaged_into_one_point_and_diverged_seeds_are_left_out(resultDirs):
    musicPileDir, dclmBaseDir = resultDirs
    writeJson(musicPileDir / "sam_full_lr3e-4.json", fakeRun("sam", 3e-4, None, 1.9, 3.75))
    writeJson(musicPileDir / "sam_full_lr3e-4_seed1.json", fakeRun("sam", 3e-4, None, 1.8, 3.85))
    writeJson(musicPileDir / "sam_full_lr3e-4_seed2.json", fakeRun("sam", 3e-4, None, 2.7, 6.0))  # above SAM base 2.5
    runs, diverged = loadStableRuns(musicPileDir, dclmBaseDir)
    assert runs == [{"base": "sam", "method": "full", "lr": 3e-4,
                     "fineTuneLoss": pytest.approx(1.85), "forgetting": pytest.approx(0.10)}]  # (0.05 + 0.15) / 2
    assert [(run["base"], run["lr"], run["fineTuneLoss"]) for run in diverged] == [("sam", 3e-4, 2.7)]


def rowsWithDifferences(differences): # matched rows where A forgets 0.1 and B forgets 0.1 + difference
    return [{"fineTuneLoss": 2.0 + 0.05 * i, "A": 0.1, "B": 0.1 + d, "difference": d} for i, d in enumerate(differences)]


def test_verdict_bands_follow_the_rule_fixed_before_the_runs():
    assert classifyMatchedGap([]) == "no overlap"
    assert classifyMatchedGap(rowsWithDifferences([0.01, 0.05])) == "A forgets less"  # one point at the threshold suffices
    assert classifyMatchedGap(rowsWithDifferences([0.049, -0.049])) == "within threshold"
    assert classifyMatchedGap(rowsWithDifferences([-0.2, 0.0])) == "B forgets less"
    assert classifyMatchedGap(rowsWithDifferences([0.1, -0.1])) == "mixed"


def test_offset_regime_only_when_every_point_has_both_settings_below_their_base():
    rows = [{"A": -0.2, "B": -0.1}, {"A": -0.05, "B": -0.01}]
    assert isOffsetRegimeOnly(rows, "A", "B")
    assert not isOffsetRegimeOnly(rows + [{"A": -0.1, "B": 0.02}], "A", "B")
    assert not isOffsetRegimeOnly([], "A", "B")  # no overlap is its own verdict, not the offset regime
