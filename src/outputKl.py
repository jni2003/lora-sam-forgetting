# AI generated helper for computing tok lvl KL between base and finetuned outputs
"""Output KL between a base and a fine-tuned language model, teacher-forced on real token rows.

Shenfeld, Pari & Agrawal (2025, "RL's Razor", arXiv 2509.04259) report that forgetting is predicted by
E_{x~new task}[KL(π0‖π)], the KL between the base model π0 and the fine-tuned model π on the new task's data.
Here x is a row of real text and the KL is taken over the next-token distribution at every position, with the
real tokens as context (teacher forcing), then averaged over positions:
    KL(π0‖π) = Σ_v π0(v) [log π0(v) − log π(v)]   (their stated law's direction)
    KL(π‖π0) = Σ_v π(v)  [log π(v)  − log π0(v)]  (their Theorem 5.2's direction)
Both come from the same two forward passes. The same log-probabilities also give each model's cross-entropy on the
real next tokens (as src/evaluate.py), so forgetting on exactly these rows comes for free.
"""

import numpy as np
import torch
import torch.nn.functional as F


def klPerPosition(baseLogProbs, tunedLogProbs): # (KL(π0‖π), KL(π‖π0)) per position, from log-probabilities of shape (..., vocab)
    # F.kl_div(input, target) computes KL(target‖input), with both given as log-probabilities here.
    klBaseTuned = F.kl_div(tunedLogProbs, baseLogProbs, log_target=True, reduction="none").sum(dim=-1)
    klTunedBase = F.kl_div(baseLogProbs, tunedLogProbs, log_target=True, reduction="none").sum(dim=-1)
    return klBaseTuned, klTunedBase


@torch.no_grad()  # forward passes only
def rowKlAndLosses(baseModel, tunedModel, rows, batchSize, device): # dict of per-row arrays: KL both ways, base and tuned loss
    # rows: uint32 array (numRows, seqLen) of token IDs; every returned value is a mean over a row's seqLen − 1 predictions.
    # Log-probs are vocabulary-wide (100k for OLMo), ~0.4 GB per 1024-token row in float32, so they are reduced to
    # per-row numbers inside each micro-batch; only those numbers are kept across batches.
    baseModel.eval()
    tunedModel.eval()
    perRow = {"klBaseTuned": [], "klTunedBase": [], "baseLoss": [], "tunedLoss": []}
    for start in range(0, len(rows), batchSize):
        inputIds = torch.from_numpy(rows[start : start + batchSize].astype(np.int64)).to(device)
        # Position t predicts token t+1, so drop the last position's scores and the first token (as src/evaluate.py).
        targets = inputIds[:, 1:]
        baseLogProbs = baseModel(input_ids=inputIds).logits[:, :-1].float().log_softmax(dim=-1)
        tunedLogProbs = tunedModel(input_ids=inputIds).logits[:, :-1].float().log_softmax(dim=-1)
        klBaseTuned, klTunedBase = klPerPosition(baseLogProbs, tunedLogProbs)
        perRow["klBaseTuned"].append(klBaseTuned.mean(dim=1).cpu())
        perRow["klTunedBase"].append(klTunedBase.mean(dim=1).cpu())
        # Cross-entropy on the real next tokens = −log-probability the model gave them (same as src/evaluate.py,
        # without a second vocabulary-wide log-softmax).
        for key, logProbs in [("baseLoss", baseLogProbs), ("tunedLoss", tunedLogProbs)]:
            tokenLosses = -logProbs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
            perRow[key].append(tokenLosses.mean(dim=1).cpu())
        del baseLogProbs, tunedLogProbs  # free the vocabulary-wide tensors before the next batch's forward pass
    return {key: torch.cat(values).numpy() for key, values in perRow.items()}
