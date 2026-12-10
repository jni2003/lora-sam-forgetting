# AI gnereated tests for output-KL script on CPU partition
"""Checks for src/outputKl.py on tiny random Llama models (no download, seconds on CPU, batch size 1 where it matters)."""

import copy
import math

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from src.evaluate import row_losses
from src.outputKl import klPerPosition, rowKlAndLosses

VOCAB = 64


def tinyModel(seed): # tiny random Llama; different seeds give different output distributions
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=VOCAB, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, max_position_embeddings=32, tie_word_embeddings=False,
    )
    return LlamaForCausalLM(config)


def randomRows(numRows=3, seqLen=16): # uint32 token rows, the format of the data/*.npy files
    return np.random.default_rng(0).integers(0, VOCAB, size=(numRows, seqLen)).astype(np.uint32)


def test_kl_of_a_model_with_itself_is_zero():
    # Identical weights give identical log-probabilities, so both KLs must be exactly 0 and the two losses equal.
    model = tinyModel(0)
    perRow = rowKlAndLosses(model, copy.deepcopy(model), randomRows(), batchSize=1, device="cpu")
    assert np.all(perRow["klBaseTuned"] == 0) and np.all(perRow["klTunedBase"] == 0)
    assert np.array_equal(perRow["baseLoss"], perRow["tunedLoss"])


def test_kl_is_positive_for_different_models_in_both_directions():
    perRow = rowKlAndLosses(tinyModel(0), tinyModel(1), randomRows(), batchSize=1, device="cpu")
    assert np.all(perRow["klBaseTuned"] > 0) and np.all(perRow["klTunedBase"] > 0)


def test_kl_matches_hand_computed_two_token_case():
    # Base π0 = (1/2, 1/2), tuned π = (3/4, 1/4). By hand:
    #   KL(π0‖π) = ½ ln(½ / ¾) + ½ ln(½ / ¼) = ½ ln(4/3)
    #   KL(π‖π0) = ¾ ln(¾ / ½) + ¼ ln(¼ / ½) = ¾ ln(3/2) − ¼ ln 2
    # The two differ, so this also catches the directions being swapped (F.kl_div's argument order).
    baseLogProbs = torch.tensor([[0.5, 0.5]]).log()
    tunedLogProbs = torch.tensor([[0.75, 0.25]]).log()
    klBaseTuned, klTunedBase = klPerPosition(baseLogProbs, tunedLogProbs)
    assert abs(klBaseTuned.item() - 0.5 * math.log(4 / 3)) < 1e-6
    assert abs(klTunedBase.item() - (0.75 * math.log(1.5) - 0.25 * math.log(2))) < 1e-6


def test_kl_from_a_uniform_base_matches_closed_form_for_any_batch_size():
    # A zeroed output layer makes the base uniform (π0 = 1/V at every position). Then, from the tuned
    # log-probabilities alone: KL(π0‖π) = −ln V − mean_v log π(v) and KL(π‖π0) = ln V − entropy(π).
    # This checks the model-level code end to end: logits lined up with positions, the per-row mean over
    # positions, and that splitting rows into batches (sizes 1 and 2, last batch smaller) changes nothing.
    base = tinyModel(0)
    torch.nn.init.zeros_(base.lm_head.weight)
    tuned = tinyModel(1)
    rows = randomRows()
    with torch.no_grad():
        tunedLogProbs = tuned(input_ids=torch.from_numpy(rows.astype(np.int64))).logits[:, :-1].log_softmax(dim=-1)
    expectedBaseTuned = (-math.log(VOCAB) - tunedLogProbs.mean(dim=-1)).mean(dim=1).numpy()
    tunedEntropy = -(tunedLogProbs.exp() * tunedLogProbs).sum(dim=-1)
    expectedTunedBase = (math.log(VOCAB) - tunedEntropy).mean(dim=1).numpy()
    for batchSize in [1, 2]:
        perRow = rowKlAndLosses(base, tuned, rows, batchSize, device="cpu")
        assert np.allclose(perRow["klBaseTuned"], expectedBaseTuned, atol=1e-5)
        assert np.allclose(perRow["klTunedBase"], expectedTunedBase, atol=1e-5)


def test_losses_match_src_evaluate():
    # The losses stored next to the KL give forgetting on the same rows; they must equal the project's
    # standard loss (src/evaluate.py), which the run JSONs' forgetting numbers use.
    base, tuned = tinyModel(0), tinyModel(1)
    rows = randomRows()
    perRow = rowKlAndLosses(base, tuned, rows, batchSize=1, device="cpu")
    assert np.allclose(perRow["baseLoss"], row_losses(base, rows, 1, "cpu"), atol=1e-5)
    assert np.allclose(perRow["tunedLoss"], row_losses(tuned, rows, 1, "cpu"), atol=1e-5)
