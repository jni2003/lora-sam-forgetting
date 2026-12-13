| model | LoRA rank | SAM-pretrained: highest stable / first diverged rate | AdamW-pretrained: highest stable / first diverged rate | SAM / AdamW highest stable rate |
|---|---|---|---|---|
| 60M | 8 | 8.5e-3 / 1e-2 | 7e-3 / 8.5e-3 | 1.21× |
| 60M | 16 | 5e-3 / none diverged | 5e-3 / none diverged | limit not found |
| 60M | 32 | 3e-3 / none diverged | 3e-3 / none diverged | limit not found |
| 60M | 64 | 3e-3 / 4e-3 | 2.5e-3 / 3e-3 | 1.20× |
| 60M | 128 | 2e-3 / 3e-3 | 1.5e-3 / 2e-3 | 1.33× |
| 150M | 64 | 3e-3 / 4e-3 | 2e-3 / 2.5e-3 | 1.50× |
| 150M | 128 | 2e-3 / 3e-3 | 1.5e-3 / 2e-3 | 1.33× |
