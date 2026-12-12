| base | finetuning | intruders | forgetting: with → without | StarCoder loss: with → without | learning lost | lower-lr LoRA r8, same loss |
|---|---|---|---|---|---|---|
| AdamW | full FT, 8e-4 | 90 | +1.489 → +1.484 | 2.195 → 2.215 | 1.7% | – |
| SAM | full FT, 8e-4 | 16 | +0.902 → +0.900 | 2.053 → 2.053 | 0.0% | – |
| AdamW | LoRA r64, 2e-3 | 74 | +0.175 → +0.173 | 2.288 → 2.291 | 0.2% | – |
| SAM | LoRA r64, 2e-3 | 33 | +0.039 → +0.037 | 2.263 → 2.263 | 0.1% | – |
| AdamW | LoRA r8, 5e-3 | 163 | +0.016 → -0.040 | 2.392 → 2.484 | 9.1% | -0.166 |
| SAM | LoRA r8, 5e-3 | 181 | -0.016 → -0.059 | 2.376 → 2.498 | 12.9% | -0.175 |
