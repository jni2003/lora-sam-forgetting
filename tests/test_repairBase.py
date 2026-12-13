"""End-to-end check of scripts/repairBase.py on a tiny random checkpoint: settings come from config.yaml, SAM is
used for a SAM config, and the continued model is saved where every base-loading script can load it."""

import json
import subprocess
import sys

import numpy as np
import torch
import yaml

from src.convert import load_olmo_as_llama
from tests.test_convert import TINY_CFG, tiny_olmo_weights

PRETRAINING_LR, ALPHA_F = 3e-4, 0.1  # as in the real configs: the script should continue at their product


def writeTinyCheckpoint(folder, optimizerName): # a raw OLMo folder with the real configs' optimizer layout
    folder.mkdir(parents=True)
    optimizer = {"name": optimizerName, "learning_rate": PRETRAINING_LR, "weight_decay": 0.1, "betas": [0.9, 0.95],
                 "eps": 1e-8, "sam_rho": 0.05, "sam_base_optimizer": "adamw",
                 "decay_norm_and_bias": True, "decay_embeddings": True}
    config = {"model": TINY_CFG, "optimizer": optimizer, "scheduler": {"alpha_f": ALPHA_F},
              "global_train_batch_size": 4, "max_grad_norm": 1.0}
    (folder / "config.yaml").write_text(yaml.safe_dump(config))
    torch.manual_seed(0)
    torch.save({name: 0.1 * tensor for name, tensor in tiny_olmo_weights(TINY_CFG).items()}, folder / "model.pt")


def runRepair(tmp_path, base, optimizerName): # (results JSON, source model, repaired model)
    writeTinyCheckpoint(tmp_path / "bases" / f"olmo-tiny-{base}", optimizerName)
    rows = np.random.default_rng(0).integers(2, TINY_CFG["embedding_size"], size=(12, 16))
    np.save(tmp_path / "train.npy", rows)
    np.save(tmp_path / "heldout.npy", rows[:4])
    resultsPath = tmp_path / "repair.json"
    subprocess.run([sys.executable, "-m", "scripts.repairBase", "--base", base, "--model-size", "tiny",
                    "--base-dir", str(tmp_path / "bases"), "--out-dir", str(tmp_path / "repaired"),
                    "--train-data", str(tmp_path / "train.npy"), "--grad-data", str(tmp_path / "heldout.npy"),
                    "--grad-rows", "4", "--micro-batch-size", "2", "--results-out", str(resultsPath)], check=True)
    results = json.loads(resultsPath.read_text())
    source = load_olmo_as_llama(tmp_path / "bases" / f"olmo-tiny-{base}")
    repaired = load_olmo_as_llama(tmp_path / "repaired" / f"olmo-tiny-{base}")
    return results, source, repaired


def test_sam_base_continues_with_sam_at_pretrainings_final_rate(tmp_path):
    results, source, repaired = runRepair(tmp_path, "sam", "sam")
    assert results["settings"]["optimizer"] == "sam" and results["settings"]["samRho"] == 0.05
    assert abs(results["settings"]["lr"] - PRETRAINING_LR * ALPHA_F) < 1e-15
    assert results["settings"]["steps"] == 3  # 12 rows / batch of 4 from global_train_batch_size
    assert len(results["perturbationGradNorms"]) == 3
    changed = [not torch.equal(a, b) for a, b in zip(source.state_dict().values(), repaired.state_dict().values())]
    assert all(changed), "every weight trains (weight decay included), so every saved tensor should differ"


def test_adamw_base_continues_with_plain_adamw(tmp_path):
    results, _, _ = runRepair(tmp_path, "adamw", "adamw")
    assert results["settings"]["optimizer"] == "adamw" and results["settings"]["samRho"] is None
    assert results["perturbationGradNorms"] == []
