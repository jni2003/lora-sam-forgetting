# AI generated tests for the length figure's run loader
"""Checks for the run loader of scripts/plotForgettingByLength.py: which runs become points, and how seeds combine."""

import json

import pytest

from scripts.plotForgettingByLength import loadFullFineTuningSweep

BASE_EVALS = {  # base models' losses: StarCoder for the divergence rule, DCLM for forgetting
    "sam": {"starcoder_val": {"loss": 3.3}, "dclm_heldout": {"loss": 3.7}},
    "adamw": {"starcoder_val": {"loss": 3.4}, "dclm_heldout": {"loss": 3.7}},
}


def writeRun(folder, name, lr, starcoderLoss, dclmLoss, loraRank=None, trainData="data/starcoder_train.npy"): # one results JSON as scripts/train.py writes it (only the fields the loader reads)
    run = {"args": {"lr": lr, "lora_rank": loraRank, "train_data": trainData}, "trainLosses": [1.0],
           "eval": {"starcoder_val": {"loss": starcoderLoss}, "dclm_heldout": {"loss": dclmLoss}}}
    (folder / f"{name}.json").write_text(json.dumps(run))


def test_only_stable_starcoder_full_finetuning_runs_become_points(tmp_path):
    writeRun(tmp_path, "sam_full_lr1e-4", 1e-4, 2.0, 3.8)
    writeRun(tmp_path, "sam_lora64_lr1e-3", 1e-3, 2.2, 3.9, loraRank=64)  # LoRA: not part of the length result
    writeRun(tmp_path, "adamw_full_lr8e-4", 8e-4, 6.5, 5.0)  # diverged: StarCoder loss above the base's 3.4
    writeRun(tmp_path, "sam_constant_dclm_lr3e-6", 3e-6, 3.2, 3.5, trainData="data/dclm_cooldown_train.npy")  # control
    (tmp_path / "base_eval_sam.json").write_text(json.dumps({"datasets": BASE_EVALS["sam"]}))  # no trainLosses

    sweep = loadFullFineTuningSweep(tmp_path, BASE_EVALS)

    assert list(sweep) == [("sam", 1e-4)]
    assert sweep[("sam", 1e-4)] == pytest.approx((2.0, 0.1))  # forgetting = 3.8 - base 3.7


def test_seed_reruns_are_averaged_into_one_point(tmp_path):
    writeRun(tmp_path, "adamw_full_lr2e-4", 2e-4, 1.80, 4.0)
    writeRun(tmp_path, "adamw_full_lr2e-4_seed1", 2e-4, 1.76, 4.2)

    sweep = loadFullFineTuningSweep(tmp_path, BASE_EVALS)

    assert sweep == {("adamw", 2e-4): pytest.approx((1.78, 0.4))}
