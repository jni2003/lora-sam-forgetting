"""Checks for src/exportOlmo.py: OLMo → Llama → OLMo returns the identical weights, and a saved folder loads back
through load_olmo_as_llama as the same model."""

import torch
import yaml

from src.convert import convert_state_dict, load_olmo_as_llama
from src.exportOlmo import llamaToOlmoStateDict, saveAsOlmoCheckpoint
from tests.test_convert import TINY_CFG, tiny_olmo_weights


def test_round_trip_returns_identical_weights():
    olmo = tiny_olmo_weights(TINY_CFG)
    roundTrip = llamaToOlmoStateDict(convert_state_dict(olmo, TINY_CFG), TINY_CFG)
    assert set(roundTrip) == set(olmo)
    assert all(torch.equal(roundTrip[name], olmo[name]) for name in olmo)


def test_saved_folder_loads_back_as_the_same_model(tmp_path):
    sourceDir, outDir = tmp_path / "source", tmp_path / "saved"
    sourceDir.mkdir()
    (sourceDir / "config.yaml").write_text(yaml.safe_dump({"model": TINY_CFG}))
    torch.save(tiny_olmo_weights(TINY_CFG), sourceDir / "model.pt")

    model = load_olmo_as_llama(sourceDir)
    saveAsOlmoCheckpoint(model, sourceDir, outDir)
    reloaded = load_olmo_as_llama(outDir)

    inputIds = torch.tensor([[2, 3, 4, 5]])
    assert torch.equal(model(inputIds).logits, reloaded(inputIds).logits)
