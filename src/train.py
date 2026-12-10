# AI Generated helper for full and LoRA finetuning 
"""Fine-tune a model on packed token rows: full fine-tuning or LoRA.

Recipe follows Watts et al.'s fine-tuning code (sft_small.py / artifacts.py), except weight decay,
which their paper tuned to 0 (Appendix C.2, Table 7):
    AdamW, betas (0.9, 0.95), eps 1e-8, weight decay 0, gradient clipping at norm 1.0,
    learning rate: linear warmup over the first 10% of steps, then cosine decay to 10% of the peak,
    batch of 64 rows x 1024 tokens, one pass over the data (10M tokens -> about 152 steps).
Optionally a constant learning rate instead (no warmup, no decay): the annealing control, which
separates a cooldown effect (Hägele et al. 2024) from what the fine-tuning data teaches.

Full fine-tuning updates every weight. LoRA (Hu et al. 2022) freezes the pretrained weights and
learns a low-rank update for each weight matrix W: W + (alpha / rank) * B @ A, where A is
(rank x in) and B is (out x rank). B starts at zero, so training starts from the exact base model.
Optionally LoRA also trains the output layer (lm_head) in full, at its own learning rate: a test of
whether LoRA's extra forgetting vs full fine-tuning comes from leaving the output layer frozen.
"""

import math
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model

# Every weight matrix inside the transformer blocks (attention and MLP). The embeddings and the
# output layer stay frozen, as in standard LoRA setups.
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def add_lora(model, rank, alpha, trainOutputLayer=False):
    """Freeze the model and attach LoRA adapters of the given rank to every block weight matrix.

    trainOutputLayer: also unfreeze the whole output layer (not low-rank). It stays a plain weight
    rather than peft's modules_to_save copy, so merge_and_unload keeps its trained values as they are.
    """
    config = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, target_modules=LORA_TARGETS)
    model = get_peft_model(model, config)
    if trainOutputLayer:
        model.get_output_embeddings().weight.requires_grad_(True)
    return model


def lr_multiplier(step, totalSteps, warmupFrac=0.1, finalFrac=0.1):
    """Learning rate at `step` as a fraction of the peak: linear warmup, then cosine to finalFrac."""
    warmupSteps = max(1, round(warmupFrac * totalSteps))
    if step < warmupSteps:
        return (step + 1) / warmupSteps  # reaches 1.0 at the end of warmup
    progress = (step - warmupSteps) / max(1, totalSteps - warmupSteps)  # 0 -> 1 over the decay
    cosine = 0.5 * (1 + math.cos(math.pi * progress))  # 1 -> 0
    return finalFrac + (1 - finalFrac) * cosine


def train(model, rows, lr, batchSize, microBatchSize, device, seed, isConstantLr=False, outputLayerLr=None, logEvery=10):
    """Train for one pass over `rows` (shuffled). Returns (per-step training losses, per-step learning rates).

    isConstantLr: keep the learning rate at `lr` for every step instead of warmup + cosine decay.
    outputLayerLr: peak learning rate of a trainable output layer (LoRA + output layer); same schedule.

    A batch of 64 x 1024 tokens doesn't fit through the model at once (the output scores alone
    would be 64 x 1024 x 100,352 numbers), so each batch is split into micro-batches whose
    gradients add up before the update ("gradient accumulation"). Same math as one big batch.
    """
    assert batchSize % microBatchSize == 0, "batch size must be a multiple of the micro-batch size"
    accumSteps = batchSize // microBatchSize
    totalSteps = len(rows) // batchSize  # any leftover rows (less than one batch) are skipped

    torch.manual_seed(seed)
    order = np.random.default_rng(seed).permutation(len(rows))

    # Only trainable weights go to the optimizer (with LoRA: just the adapters).
    params = [p for p in model.parameters() if p.requires_grad]
    paramGroups = [{"params": params, "lr": lr}]
    if outputLayerLr is not None:
        # The output layer gets its own learning rate: LoRA's peak rates (1e-3 and up) would be far
        # more aggressive per weight than any full fine-tuning run's on this full matrix.
        outputWeight = model.get_output_embeddings().weight
        assert outputWeight.requires_grad, "outputLayerLr given but the output layer is frozen"
        paramGroups = [{"params": [p for p in params if p is not outputWeight], "lr": lr},
                       {"params": [outputWeight], "lr": outputLayerLr}]
    optimizer = torch.optim.AdamW(paramGroups, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    # No warmup in the constant case either: warming up from a lower rate would itself be a brief
    # anneal, and the control must not anneal at all. Pretraining's cosine ended at 3e-5 (config.yaml),
    # so a constant 3e-5 continues exactly where pretraining stopped.
    multiplier = (lambda step: 1.0) if isConstantLr else (lambda step: lr_multiplier(step, totalSteps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)

    # On the GPU, run the forward pass in bfloat16 (as in pretraining) for speed; weights stay fp32.
    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda"))

    model.train()
    losses, learningRates = [], []
    startTime = time.time()
    for step in range(totalSteps):
        stepLoss = 0.0
        for micro in range(accumSteps):
            start = step * batchSize + micro * microBatchSize
            batchRows = rows[order[start : start + microBatchSize]]
            inputIds = torch.from_numpy(batchRows.astype(np.int64)).to(device)
            with autocast:
                # labels=input_ids: transformers shifts them by one internally (next-token loss).
                loss = model(input_ids=inputIds, labels=inputIds).loss
            (loss / accumSteps).backward()  # divide so the summed gradients equal the batch average
            stepLoss += loss.item() / accumSteps
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        stepLr = scheduler.get_last_lr()[0]  # the learning rate this step uses (the LoRA/main group's)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        losses.append(stepLoss)
        learningRates.append(stepLr)
        if step % logEvery == 0 or step == totalSteps - 1:
            print(f"step {step + 1}/{totalSteps}  loss {stepLoss:.4f}  "
                  f"lr {stepLr:.2e}  {time.time() - startTime:.0f}s", flush=True)
    model.eval()
    return losses, learningRates
