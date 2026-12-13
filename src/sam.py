# AI Generated SAM gradient step for continuing SAM pretrained bases
"""Sharpness-aware minimization (SAM): the gradient SAM steps with, for continuing a SAM-pretrained model.

Foret et al. 2021 ("Sharpness-Aware Minimization for Efficiently Improving Generalization"), Eq. 2-3:
SAM minimizes max over ‖ε‖ ≤ ρ of L(w + ε). The inner maximum is approximated by one ascent step,
    ε̂(w) = ρ · g / ‖g‖,   g = ∇L(w)   (‖·‖ is the global norm over every trained weight),
and the update uses the gradient taken at the perturbed point, ∇L(w + ε̂), applied at the original w
by the base optimizer (AdamW in Watts et al.'s SAM checkpoints: config.yaml `sam_base_optimizer: adamw`,
`sam_rho: 0.05`).

ε̂ uses the full batch's gradient (every micro-batch accumulated), as in Foret et al.'s Algorithm 1.
"""

import torch

NORM_FLOOR = 1e-12  # keeps ρ · g / ‖g‖ finite if the gradient is exactly zero


def samGradient(params, accumulateGradient, rho):  # (loss at w, ‖g‖ at w); leaves ∇L(w + ε̂) in each p.grad, weights back at w
    """accumulateGradient(): runs forward and backward over the whole batch, adding into each p.grad, and
    returns the batch loss. It is called twice: at w, then at w + ε̂. Each p.grad must be empty on entry."""
    assert all(p.grad is None for p in params), "samGradient needs empty gradients on entry"

    # 1. Gradient at the current weights w
    loss = accumulateGradient()
    gradNorm = torch.sqrt(sum((p.grad ** 2).sum() for p in params))  # in the weights' own precision (fp32 here)

    # 2. Move to w + ε̂, keeping exact copies of w to come back to (adding and subtracting ε̂ in floating
    #    point would not return the identical weights)
    originals = [p.detach().clone() for p in params]
    scale = rho / (gradNorm + NORM_FLOOR)
    with torch.no_grad():
        for p in params:
            p.add_(p.grad * scale)
            p.grad = None

    # 3. Gradient at w + ε̂, then restore w: the base optimizer applies this gradient at w
    accumulateGradient()
    with torch.no_grad():
        for p, original in zip(params, originals):
            p.copy_(original)
    return loss, gradNorm.item()
