# AI generated export of llama format weights back to raw OLMo checkpoints
"""Save a Llama-format model back as a raw OLMo checkpoint (model.pt + config.yaml): the inverse of src/convert.py.

Why: a base model trained further here (scripts/repairBase.py) has to be loadable by every script that takes a base,
and all of them load raw OLMo folders through `load_olmo_as_llama` (scripts/train.py --model, scripts/evaluate.py,
the curvature and flatness scripts' --base-dir). Writing the same format means none of them changes.

The packing undoes src/convert.py's splits in the same order:
    att_proj = [q; k; v] along rows        ff_proj = [up; gate] along rows
"""

import shutil
from pathlib import Path

import torch

from src.convert import read_olmo_config


def llamaToOlmoStateDict(llama, cfg): # {OLMo name: tensor} from Llama-named weights; inverse of convert_state_dict
    olmo = {
        "transformer.wte.weight": llama["model.embed_tokens.weight"],
        "transformer.ln_f.weight": llama["model.norm.weight"],
        "transformer.ff_out.weight": llama["lm_head.weight"],
    }
    for i in range(cfg["n_layers"]):
        old = f"transformer.blocks.{i}."
        new = f"model.layers.{i}."
        olmo[old + "att_proj.weight"] = torch.cat([llama[new + f"self_attn.{name}_proj.weight"] for name in "qkv"], dim=0)
        olmo[old + "attn_out.weight"] = llama[new + "self_attn.o_proj.weight"]
        olmo[old + "ff_proj.weight"] = torch.cat([llama[new + "mlp.up_proj.weight"], llama[new + "mlp.gate_proj.weight"]], dim=0)
        olmo[old + "ff_out.weight"] = llama[new + "mlp.down_proj.weight"]
        olmo[old + "attn_norm.weight"] = llama[new + "input_layernorm.weight"]
        olmo[old + "ff_norm.weight"] = llama[new + "post_attention_layernorm.weight"]

    # Every Llama weight must be used exactly once (Llama has 9 per block, OLMo packs them into 6)
    expectedCount = 3 + 9 * cfg["n_layers"]
    if len(llama) != expectedCount:
        raise ValueError(f"Expected {expectedCount} Llama weights, found {len(llama)}: the model isn't a plain Llama")
    return olmo


def saveAsOlmoCheckpoint(model, sourceDir, outDir): # writes outDir/model.pt and a copy of sourceDir/config.yaml
    """sourceDir: the OLMo checkpoint the model was loaded from; its config.yaml describes the same architecture."""
    cfg = read_olmo_config(sourceDir)
    llamaWeights = {name: tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()}
    outDir = Path(outDir)
    outDir.mkdir(parents=True, exist_ok=True)
    torch.save(llamaToOlmoStateDict(llamaWeights, cfg), outDir / "model.pt")
    shutil.copy(Path(sourceDir) / "config.yaml", outDir / "config.yaml")
