| pretrained model | method | learning rate | original: estimate ½ΔᵀHΔ | original: gradient term gᵀΔ | original: measured forgetting | repaired: estimate ½ΔᵀHΔ | repaired: gradient term gᵀΔ | repaired: measured forgetting |
|---|---|---|---|---|---|---|---|---|
| SAM | LoRA Rank 64 | 1e-3 | +0.479 | -0.501 | +0.128 | +0.417 | -0.033 | +0.410 |
| SAM | LoRA Rank 64 | 2e-3 | +0.819 | -0.541 | +0.328 | +0.735 | -0.044 | +0.611 |
| AdamW | LoRA Rank 64 | 1e-3 | +0.833 | -0.577 | +0.210 | +0.661 | -0.005 | +0.523 |
| AdamW | LoRA Rank 64 | 2e-3 | +1.279 | -0.640 | +0.426 | +1.140 | -0.003 | +0.741 |
