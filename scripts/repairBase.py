# AI generated script continuing a base with its own pretraining optimizer
"""Continue pretraining one base model briefly on DCLM, with its own pretraining optimizer, to remove the offset.

Why: the released checkpoints sit ~0.3 nats above a nearby point of lower DCLM loss (decision log, 2026-12-04:
constant-rate DCLM training lowers held-out DCLM loss by ~0.3 for both bases within ~5 steps). Fine-tuning
picks up part of that drop, so forgetting starts negative and Watts et al.'s Eq. 3 assumption, a base at a
minimum (gradient term gᵀΔ ≈ 0), fails on our data. A base continued past that drop starts fine-tuning near
a minimum, so its forgetting starts at zero.

"Its own optimizer" means the settings in the checkpoint's config.yaml, continuing where pretraining stopped:
  - SAM base: SAM (Foret et al. 2021; src/sam.py) with ρ = sam_rho on an AdamW base optimizer; AdamW base: AdamW.
  - learning rate = pretraining's final rate (peak learning_rate × scheduler alpha_f = 3e-4 × 0.1 = 3e-5),
    constant, no warmup: no further annealing (Hägele et al. 2024), as in the 2026-12-04 control.
  - betas, eps, weight decay (on every weight: decay_norm_and_bias and decay_embeddings are true),
    batch size (global_train_batch_size rows of 1024 tokens) and gradient clipping (max_grad_norm).
The optimizer state starts fresh: the released checkpoints don't include Adam's moments here (optim.pt
is not downloaded), as in the 2026-12-04 control, which repaired both bases by the same amount.

Writes the continued model as a raw OLMo checkpoint (<out-dir>/olmo-<size>-<base>/, src/exportOlmo.py), so every
script that takes a base folder loads it unchanged, and a JSON with the training losses and the held-out DCLM
gradient norm before and after (a small norm after is what "near a minimum" predicts).

Usage (cluster):  python -u -m scripts.repairBase --base sam
Quick test:       add --max-train-rows 4 --batch-size 2 --micro-batch-size 1 --grad-rows 1 --out-dir /tmp/repairSmoke
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.convert import load_olmo_as_llama
from src.exportOlmo import saveAsOlmoCheckpoint
from src.sam import samGradient

parser = argparse.ArgumentParser()
parser.add_argument("--base", required=True, choices=["sam", "adamw"])
parser.add_argument("--model-size", default="60m")
parser.add_argument("--base-dir", default="checkpoints", help="folder holding olmo-<size>-<base>")
parser.add_argument("--out-dir", default="checkpoints/repaired", help="where olmo-<size>-<base>/ is written")
parser.add_argument("--train-data", default="data/dclm_cooldown_train.npy",
                    help="DCLM rows with no file overlap with the held-out slice (the 2026-12-04 control's rows)")
parser.add_argument("--grad-data", default="data/dclm_heldout.npy", help="held-out DCLM rows for the gradient norm")
parser.add_argument("--grad-rows", type=int, default=64)
parser.add_argument("--batch-size", type=int, default=None, help="default: pretraining's global_train_batch_size")
parser.add_argument("--micro-batch-size", type=int, default=8, help="rows per forward pass (memory)")
parser.add_argument("--seed", type=int, default=6198, help="data order, as scripts/train.py")
parser.add_argument("--max-train-rows", type=int, default=None, help="use only the first N rows (quick tests)")
parser.add_argument("--results-out", default=None, help="default: results/repaired/repair_<size>_<base>.json")
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"  # never "mps": it froze the 8 GB Mac
sourceDir = Path(args.base_dir) / f"olmo-{args.model_size}-{args.base}"
outDir = Path(args.out_dir) / f"olmo-{args.model_size}-{args.base}"
resultsOut = Path(args.results_out or f"results/repaired/repair_{args.model_size}_{args.base}.json")


def readPretrainingSettings(configPath): # dict of the optimizer settings this script continues with, from config.yaml
    config = yaml.safe_load(Path(configPath).read_text())
    optimizer, scheduler = config["optimizer"], config["scheduler"]
    assert optimizer["name"] in ("sam", "adamw"), f"unsupported optimizer {optimizer['name']!r}"
    assert optimizer["name"] == "adamw" or optimizer["sam_base_optimizer"] == "adamw", "SAM must wrap AdamW"
    # Weight decay on every weight is what pretraining did; a different setting would need parameter groups
    assert optimizer["decay_norm_and_bias"] and optimizer["decay_embeddings"], "expected decay on every weight"
    settings = {
        "optimizer": optimizer["name"],
        "samRho": optimizer["sam_rho"] if optimizer["name"] == "sam" else None,
        "lr": optimizer["learning_rate"] * scheduler["alpha_f"],  # the rate pretraining's cosine ended at
        "betas": tuple(optimizer["betas"]),
        "eps": optimizer["eps"],
        "weightDecay": optimizer["weight_decay"],
        "batchSize": config["global_train_batch_size"],
        "maxGradNorm": config["max_grad_norm"],
    }
    return settings


def makeGradientAccumulator(model, rows, microBatchSize): # closure: forward + backward over `rows` in micro-batches, returns their mean loss
    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda"))  # as in pretraining and scripts/train.py
    numMicro = len(rows) // microBatchSize
    assert numMicro * microBatchSize == len(rows), "rows must be a multiple of the micro-batch size"

    def accumulateGradient():
        meanLoss = 0.0
        for micro in range(numMicro):
            inputIds = torch.from_numpy(rows[micro * microBatchSize:(micro + 1) * microBatchSize].astype(np.int64)).to(device)
            with autocast:
                loss = model(input_ids=inputIds, labels=inputIds).loss  # next-token loss (labels shifted internally)
            (loss / numMicro).backward()  # divided, so the summed gradients equal the mean over all rows
            meanLoss += loss.item() / numMicro
        return meanLoss
    return accumulateGradient


def heldoutLossAndGradientNorm(model, rows, microBatchSize): # (mean loss, global ‖∇L‖) on held-out rows; leaves no gradients behind
    params = list(model.parameters())
    loss = makeGradientAccumulator(model, rows, microBatchSize)()
    gradNorm = torch.sqrt(sum((p.grad ** 2).sum() for p in params)).item()
    model.zero_grad(set_to_none=True)
    return loss, gradNorm


startTime = time.time()
settings = readPretrainingSettings(sourceDir / "config.yaml")
batchSize = args.batch_size or settings["batchSize"]
print(f"{args.base}: continuing with {settings} (batch {batchSize}) on {device}", flush=True)

model = load_olmo_as_llama(sourceDir).to(device)
params = list(model.parameters())
gradRows = np.load(args.grad_data)[: args.grad_rows]
trainRows = np.load(args.train_data)[: args.max_train_rows]
order = np.random.default_rng(args.seed).permutation(len(trainRows))
totalSteps = len(trainRows) // batchSize  # leftover rows (less than one batch) are skipped
assert totalSteps > 0, f"{len(trainRows)} rows is less than one batch of {batchSize}"

# Held-out DCLM gradient before continuing: large at the released checkpoint if it isn't at a minimum
model.train()
lossBefore, gradNormBefore = heldoutLossAndGradientNorm(model, gradRows, args.micro_batch_size)
print(f"held-out DCLM before: loss {lossBefore:.4f}, ‖∇L‖ {gradNormBefore:.4f}", flush=True)

optimizer = torch.optim.AdamW(params, lr=settings["lr"], betas=settings["betas"], eps=settings["eps"],
                              weight_decay=settings["weightDecay"])
trainLosses, perturbationGradNorms = [], []
for step in range(totalSteps):
    batchRows = trainRows[order[step * batchSize:(step + 1) * batchSize]]
    accumulateGradient = makeGradientAccumulator(model, batchRows, args.micro_batch_size)
    if settings["optimizer"] == "sam":
        loss, gradNorm = samGradient(params, accumulateGradient, settings["samRho"])
        perturbationGradNorms.append(gradNorm)
    else:
        loss = accumulateGradient()
    torch.nn.utils.clip_grad_norm_(params, settings["maxGradNorm"])
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)  # samGradient needs empty gradients at the next step
    trainLosses.append(loss)
    print(f"step {step + 1}/{totalSteps}  loss {loss:.4f}  {time.time() - startTime:.0f}s", flush=True)

lossAfter, gradNormAfter = heldoutLossAndGradientNorm(model, gradRows, args.micro_batch_size)
model.eval()
print(f"held-out DCLM after: loss {lossAfter:.4f}, ‖∇L‖ {gradNormAfter:.4f}", flush=True)

saveAsOlmoCheckpoint(model, sourceDir, outDir)
results = {
    "args": vars(args),
    "settings": {**settings, "batchSize": batchSize, "steps": totalSteps, "tokens": totalSteps * batchSize * trainRows.shape[1]},
    "device": device,
    "trainLosses": trainLosses,
    "perturbationGradNorms": perturbationGradNorms,  # SAM only: ‖g‖ that scaled each step's ascent ε̂
    "heldoutGradRows": len(gradRows),
    "heldoutBefore": {"loss": lossBefore, "gradNorm": gradNormBefore},
    "heldoutAfter": {"loss": lossAfter, "gradNorm": gradNormAfter},
    "minutes": (time.time() - startTime) / 60,
}
resultsOut.parent.mkdir(parents=True, exist_ok=True)
resultsOut.write_text(json.dumps(results, indent=2))
print(f"saved {outDir}/ and {resultsOut}")
