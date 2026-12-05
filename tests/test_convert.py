# AI Generated Test for converting olmo model -> llama
"""Checks for src/convert.py on a tiny random model in OLMo's layout (no download needed).

What these catch: missing or extra weights, wrong shapes, and the split order of the two packed
matrices. Whether the real weights produce a sensible model is checked separately by the
pretraining-loss check on DCLM.
"""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.convert import convert_state_dict, llama_config_from_olmo, read_olmo_config
from transformers import LlamaForCausalLM

# Same architecture flags as the real checkpoints, but tiny sizes.
TINY_CFG = {
    "d_model": 16, "n_heads": 2, "n_layers": 2, "mlp_ratio": 8, "mlp_hidden_size": None,
    "embedding_size": 64, "max_sequence_length": 32, "layer_norm_eps": 1e-6, "rope_theta": 10000,
    "eos_token_id": 0, "pad_token_id": 1,
    "activation_type": "swiglu", "layer_norm_type": "rms", "layer_norm_with_affine": True,
    "include_bias": False, "bias_for_layer_norm": False, "rope": True, "alibi": False,
    "attention_layer_norm": False, "norm_after": False, "block_type": "sequential",
    "weight_tying": False, "clip_qkv": None, "n_kv_heads": None, "multi_query_attention": None,
    "scale_logits": False,
}


def tiny_olmo_weights(cfg):
    """Random weights with OLMo's names and shapes (matching what inspect_checkpoint.py printed)."""
    d, vocab = cfg["d_model"], cfg["embedding_size"]
    ff = cfg["mlp_ratio"] * d  # ff_proj output; half of it is the MLP hidden width
    w = {
        "transformer.wte.weight": torch.randn(vocab, d),
        "transformer.ln_f.weight": torch.randn(d),
        "transformer.ff_out.weight": torch.randn(vocab, d),
    }
    for i in range(cfg["n_layers"]):
        p = f"transformer.blocks.{i}."
        w[p + "att_proj.weight"] = torch.randn(3 * d, d)
        w[p + "attn_out.weight"] = torch.randn(d, d)
        w[p + "ff_proj.weight"] = torch.randn(ff, d)
        w[p + "ff_out.weight"] = torch.randn(d, ff // 2)
        w[p + "attn_norm.weight"] = torch.randn(d)
        w[p + "ff_norm.weight"] = torch.randn(d)
    return w


def test_every_weight_fits_llama():
    """strict=True raises if any Llama weight is missing, any converted weight is unused, or a shape is wrong."""
    model = LlamaForCausalLM(llama_config_from_olmo(TINY_CFG))
    model.load_state_dict(convert_state_dict(tiny_olmo_weights(TINY_CFG), TINY_CFG), strict=True)
    logits = model(torch.tensor([[2, 3, 4]])).logits
    assert logits.shape == (1, 3, TINY_CFG["embedding_size"])


def test_packed_matrices_split_in_the_right_order():
    """q, k, v come out in that order; the first half of ff_proj is 'up', the second is 'gate'."""
    d = TINY_CFG["d_model"]
    olmo = tiny_olmo_weights(TINY_CFG)
    llama = convert_state_dict(olmo, TINY_CFG)
    att, ff = olmo["transformer.blocks.0.att_proj.weight"], olmo["transformer.blocks.0.ff_proj.weight"]
    half = ff.shape[0] // 2
    assert torch.equal(llama["model.layers.0.self_attn.q_proj.weight"], att[:d])
    assert torch.equal(llama["model.layers.0.self_attn.k_proj.weight"], att[d:2 * d])
    assert torch.equal(llama["model.layers.0.self_attn.v_proj.weight"], att[2 * d:])
    assert torch.equal(llama["model.layers.0.mlp.up_proj.weight"], ff[:half])
    assert torch.equal(llama["model.layers.0.mlp.gate_proj.weight"], ff[half:])


# Forward-pass equivalence with the OLMo codebase itself (ai2-olmo). The checks above test names, shapes and
# split order; these test that the converted Llama computes the same function as OLMo's own model, which also
# covers RoPE, normalization and SwiGLU conventions. Skipped where ai2-olmo isn't installed. Its dependency pins
# conflict with ours, so it goes in a separate environment: our pinned torch/transformers/numpy/pyyaml/pytest,
# then `pip install --no-deps ai2-olmo` plus what olmo.model imports (omegaconf, boto3, datasets, requests,
# cached_path, importlib_resources); run with PYTHONPATH=. from the repo root.
CHECKPOINT_DIR = Path("checkpoints/olmo-60m-sam")
DCLM_SAMPLE = Path("data/dclm_tiny.npy")


def buildOlmoModel(cfg): # OLMo's own model (random weights) for a config dict in config.yaml's model format
    olmoConfig = pytest.importorskip("olmo.config")
    olmoModel = pytest.importorskip("olmo.model")
    knownFields = {field.name for field in dataclasses.fields(olmoConfig.ModelConfig)}
    settings = {key: value for key, value in cfg.items() if key in knownFields}
    settings.update(init_device="cpu", flash_attention=False)  # plain PyTorch attention on CPU
    return olmoModel.OLMo(olmoConfig.ModelConfig(**settings)).eval()


def convertedLlama(olmoModel, cfg): # our conversion of the same weights
    llama = LlamaForCausalLM(llama_config_from_olmo(cfg)).eval()
    llama.load_state_dict(convert_state_dict(olmoModel.state_dict(), cfg), strict=True)
    return llama


def test_converted_model_matches_olmo_forward_on_random_weights():
    torch.manual_seed(0)
    olmo = buildOlmoModel({**TINY_CFG, "vocab_size": 60})  # padded embedding (64) larger than the vocabulary, as in the real model
    with torch.no_grad():
        for parameter in olmo.parameters():  # random everywhere, including norm scales, so every weight's role is tested
            parameter.copy_(torch.randn_like(parameter) * 0.3)
    inputIds = torch.randint(0, TINY_CFG["embedding_size"], (2, 24), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        olmoLogits = olmo(inputIds).logits
        llamaLogits = convertedLlama(olmo, TINY_CFG)(inputIds).logits
    assert torch.allclose(olmoLogits, llamaLogits, atol=1e-4, rtol=1e-4), (olmoLogits - llamaLogits).abs().max()


def test_converted_checkpoint_matches_olmo_forward_on_dclm():
    if not (CHECKPOINT_DIR / "model.pt").exists() or not DCLM_SAMPLE.exists():
        pytest.skip("needs the real checkpoint and a DCLM sample")
    cfg = read_olmo_config(CHECKPOINT_DIR)
    olmo = buildOlmoModel(cfg)
    olmo.load_state_dict(torch.load(CHECKPOINT_DIR / "model.pt", map_location="cpu", weights_only=True))
    inputIds = torch.from_numpy(np.load(DCLM_SAMPLE)[:1].astype(np.int64))
    with torch.no_grad():
        olmoLogits = olmo(inputIds).logits
        llamaLogits = convertedLlama(olmo, cfg)(inputIds).logits
    lossOf = lambda logits: F.cross_entropy(logits[0, :-1], inputIds[0, 1:]).item()
    print(f"loss OLMo {lossOf(olmoLogits):.6f}, converted {lossOf(llamaLogits):.6f}, "
          f"max logit difference {(olmoLogits - llamaLogits).abs().max().item():.2e}")
    assert abs(lossOf(olmoLogits) - lossOf(llamaLogits)) < 1e-4
    assert torch.allclose(olmoLogits, llamaLogits, atol=1e-3)
