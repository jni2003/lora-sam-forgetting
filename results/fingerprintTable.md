| model size | method | learning rate | SAM advantage (AdamW − SAM forgetting) | part from recovering more of the 0.3 nats | part from a smaller rise caused by learning code | reading |
|---|---|---|---|---|---|---|
| 60M | LoRA Rank 64 | 1e-3 | +0.068 | -0.011 [-0.026, +0.003] | +0.078 [+0.064, +0.094] | smaller rise from learning code |
| 60M | Full Finetuning | 2e-4 | +0.085 | -0.011 [-0.036, +0.011] | +0.095 [+0.073, +0.120] | smaller rise from learning code |
| 60M | Full Finetuning | 3e-4 | +0.172 | +0.009 [-0.028, +0.042] | +0.163 [+0.130, +0.200] | smaller rise from learning code |
| 150M | LoRA Rank 64 | 2e-3 | +0.054 | -0.013 [-0.022, -0.001] | +0.068 [+0.055, +0.077] | smaller rise from learning code |
| 150M | Full Finetuning | 2e-4 | +0.066 | -0.008 [-0.017, +0.006] | +0.073 [+0.060, +0.083] | smaller rise from learning code |
| 150M | Full Finetuning | 3e-4 | +0.117 | -0.001 [-0.010, +0.011] | +0.118 [+0.106, +0.127] | smaller rise from learning code |
