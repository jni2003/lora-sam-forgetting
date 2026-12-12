| setting | SAM-pretrained forgetting | AdamW-pretrained forgetting | gap (AdamW − SAM) | gap / larger seed SD | StarCoder loss SAM / AdamW |
|---|---|---|---|---|---|
| full finetuning, lr 3e-4 | +0.093 ± 0.003 | +0.265 ± 0.009 | +0.172 | 19× | 1.997 / 2.018 |
| LoRA rank 64, lr 2e-3 | +0.042 ± 0.007 | +0.177 ± 0.010 | +0.135 | 14× | 2.265 / 2.293 |
