# AI generated tests for the weight decay sign checks
"""Checks for src/weightSigns.py: planted gradients and updates with known sign fractions, and the two-halves gradient
on a tiny random Llama (no download, seconds on CPU)."""

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from src.weightSigns import ATTENTION_MLP, groupOf, gradientSignStats, halfGradients, updateSignStats

VOCAB = 64


def tinyModel(seed): # tiny random Llama with every parameter type of the real models (untied output layer)
    torch.manual_seed(seed)
    config = LlamaConfig(vocab_size=VOCAB, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                         num_attention_heads=2, max_position_embeddings=32, tie_word_embeddings=False)
    return LlamaForCausalLM(config)


def weightsOf(model): # {parameter name: detached copy}
    return {name: weight.detach().clone() for name, weight in model.named_parameters()}


def bigRandomWeights(seed): # enough random entries that a fraction with no relation to them lands within ~0.01 of 0.5
    generator = torch.Generator().manual_seed(seed)
    return {"model.layers.0.mlp.up_proj.weight": torch.randn(300, 300, generator=generator),
            "model.norm.weight": torch.randn(20000, generator=generator)}


def test_every_parameter_gets_exactly_one_group():
    names = list(weightsOf(tinyModel(0)))
    groups = [groupOf(name) for name in names]
    assert len(groups) == len(names)
    assert set(groups) == {"embeddings", "q", "k", "v", "o", "gate", "up", "down", "norms", "output layer"}


def test_gradient_opposite_to_weights_gives_fraction_one():
    weights = bigRandomWeights(0)
    gradient = {name: -0.1 * w for name, w in weights.items()}  # the weight-decay steady state: g = −λ w √v, here √v = 1
    stats = gradientSignStats(weights, gradient, gradient)
    for group in ["up", "norms", ATTENTION_MLP]:
        assert stats[group]["oppositeFraction"] == 1.0
        assert stats[group]["oppositeFractionCoherent"] == 1.0
        assert stats[group]["splitHalfAgreement"] == 1.0


def test_unrelated_gradient_gives_about_one_half():
    weights = bigRandomWeights(0)
    halfA, halfB = bigRandomWeights(1), bigRandomWeights(2)  # independent of the weights and of each other
    stats = gradientSignStats(weights, halfA, halfB)
    for group in ["up", "norms"]:
        assert abs(stats[group]["oppositeFraction"] - 0.5) < 0.02
        assert abs(stats[group]["splitHalfAgreement"] - 0.5) < 0.02
        assert abs(stats[group]["oppositeFractionCoherent"] - 0.5) < 0.03


def test_coherent_fraction_sees_a_signal_that_noise_dilutes():
    # Half A carries the weight-decay signal plus noise, half B is the same signal plus independent noise. Where the
    # halves agree, the signal decided the sign more often, so the coherent fraction must exceed the plain one.
    weights = bigRandomWeights(0)
    noiseA, noiseB = bigRandomWeights(1), bigRandomWeights(2)
    halfA = {name: -0.5 * w + noiseA[name] for name, w in weights.items()}
    halfB = {name: -0.5 * w + noiseB[name] for name, w in weights.items()}
    stats = gradientSignStats(weights, halfA, halfB)[ATTENTION_MLP]
    assert 0.55 < stats["oppositeFraction"] < stats["oppositeFractionCoherent"]


def test_zeros_are_left_out_and_counted():
    weights = {"model.norm.weight": torch.tensor([1.0, -1.0, 0.0, 2.0])}
    gradient = {"model.norm.weight": torch.tensor([-1.0, 1.0, -1.0, 0.0])}  # entry 2 has w = 0, entry 3 has g = 0
    stats = gradientSignStats(weights, gradient, gradient)["norms"]
    assert stats["counted"] == 2 and stats["leftOut"] == 2
    assert stats["oppositeFraction"] == 1.0


def test_update_along_weights_gives_same_sign_fraction_one_and_random_about_one_half():
    weights = bigRandomWeights(0)
    grown = {name: 1.001 * w for name, w in weights.items()}  # Δ = +0.001·w: every weight grows in its own sign's direction
    assert updateSignStats(weights, grown)[ATTENTION_MLP]["sameSignFraction"] == 1.0
    noise = bigRandomWeights(3)
    shifted = {name: w + 0.01 * noise[name] for name, w in weights.items()}
    assert abs(updateSignStats(weights, shifted)["norms"]["sameSignFraction"] - 0.5) < 0.02


def test_the_two_halves_average_to_the_full_gradient():
    model = tinyModel(0)
    rows = torch.randint(0, VOCAB, (4, 16), generator=torch.Generator().manual_seed(0))
    halfA, halfB = halfGradients(model, rows)
    logits = model(input_ids=rows).logits
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), rows[:, 1:].flatten())
    fullGradient = dict(zip([name for name, _ in model.named_parameters()], torch.autograd.grad(loss, list(model.parameters()))))
    for name, gradient in fullGradient.items():
        torch.testing.assert_close((halfA[name] + halfB[name]) / 2, gradient, rtol=1e-4, atol=1e-6)
    assert all(parameter.grad is None for parameter in model.parameters())  # leaves the model as it found it
