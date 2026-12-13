"""Checks for src/sam.py on a quadratic loss, where SAM's gradient has a closed form.

For L(w) = ½ wᵀAw: g = Aw, ε̂ = ρ · Aw / ‖Aw‖, and SAM's gradient is ∇L(w + ε̂) = A(w + ε̂).
"""

import torch

from src.sam import samGradient


def makeQuadratic(seed=0, size=5): # (weights as two parameters, symmetric positive-definite A)
    generator = torch.Generator().manual_seed(seed)
    matrix = torch.randn(size, size, generator=generator, dtype=torch.float64)
    hessian = matrix @ matrix.T + size * torch.eye(size, dtype=torch.float64)
    # Two parameter tensors, so the global norm across parameters is exercised
    params = [torch.nn.Parameter(torch.randn(2, generator=generator, dtype=torch.float64)),
              torch.nn.Parameter(torch.randn(size - 2, generator=generator, dtype=torch.float64))]
    return params, hessian


def quadraticGradientAccumulator(params, hessian): # closure: backward of ½ wᵀAw into each p.grad, returns the loss
    def accumulateGradient():
        weights = torch.cat(params)
        loss = 0.5 * weights @ hessian @ weights
        loss.backward()
        return loss.item()
    return accumulateGradient


def test_sam_gradient_matches_closed_form():
    params, hessian = makeQuadratic()
    rho = 0.05
    weights = torch.cat([p.detach() for p in params])
    gradient = hessian @ weights
    expected = hessian @ (weights + rho * gradient / gradient.norm())

    loss, gradNorm = samGradient(params, quadraticGradientAccumulator(params, hessian), rho)

    assert torch.allclose(torch.cat([p.grad for p in params]), expected, atol=1e-12)
    assert abs(gradNorm - gradient.norm().item()) < 1e-10
    assert abs(loss - (0.5 * weights @ hessian @ weights).item()) < 1e-10


def test_weights_return_exactly_to_where_they_started():
    params, hessian = makeQuadratic(seed=1)
    before = [p.detach().clone() for p in params]
    samGradient(params, quadraticGradientAccumulator(params, hessian), rho=0.5)
    assert all(torch.equal(p.detach(), original) for p, original in zip(params, before))


def test_zero_rho_gives_the_plain_gradient():
    params, hessian = makeQuadratic(seed=2)
    weights = torch.cat([p.detach() for p in params])
    samGradient(params, quadraticGradientAccumulator(params, hessian), rho=0.0)
    assert torch.allclose(torch.cat([p.grad for p in params]), hessian @ weights, atol=1e-12)
