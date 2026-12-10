#!/bin/bash
# AI generated slurm job for the constant learning-rate annealing control
# Annealing control (TA feedback #1): full fine-tuning on DCLM at a constant learning rate, both bases.
# Fine-tuning on DCLM lowered held-out DCLM loss (SAM -0.12, AdamW -0.07). Two candidate causes:
#   annealing: our decaying schedule ends below pretraining's final 3e-5, acting as an extra cooldown;
#   data mismatch: our DCLM preparation differs from the pretraining data, and any training adapts to it.
# Constant 3e-5 (pretraining's final rate: no further annealing) vs constant 3e-6 (a 10x anneal):
# a drop at 3e-5 too points to data mismatch; a drop only at 3e-6 points to annealing.
#   sbatch --deadline=now+2hours scripts/slurm/annealingControl.sbatch
#   sbatch --export=ALL,MODEL_SIZE=150m --time=01:30:00 scripts/slurm/annealingControl.sbatch   # the 150M pair
# Writes results/{sam,adamw}_constant_dclm_lr{3e-5,3e-6}.json (commit them) and checkpoints/finetuned/<run>/.
# MODEL_SIZE (default 60m) picks the base pair, as in finetune.sbatch: any other size writes to results/<size>/ and
# checkpoints/finetuned/<size>/, so the 60M analyses never mix in other sizes and every 60M command stays as it was.
#SBATCH --job-name=annealing-control
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1  # A100 40GB
#SBATCH --gres=gpu:1
#SBATCH --no-requeue               # ignored for boot failures on this cluster: use sbatch --deadline to cap retries
#SBATCH --time=00:45:00            # 4 runs x ~6.5 min + node boot
#SBATCH --output=slurm-%x-%j.out

set -uo pipefail  # no -e: one failed run shouldn't stop the rest
SIZE=${MODEL_SIZE:-60m}  # model size of the base pair: 60m or 150m
PREFIX=""
if [ "$SIZE" != "60m" ]; then
    PREFIX="$SIZE/"          # scripts/train.py saves under results/<run name>.json, so this lands in results/<size>/
    mkdir -p "results/$SIZE"
fi
nvidia-smi
for BASE in sam adamw; do
    for LR in 3e-5 3e-6; do
        NAME="${PREFIX}${BASE}_constant_dclm_lr${LR}"
        echo "=== run $NAME"
        # Same DCLM training rows as the earlier cooldown runs ({base}_cooldown_dclm_lr5e-4, cosine at 5e-4)
        bash scripts/slurm/run_in_env.sh python -m scripts.train \
            --model checkpoints/olmo-$SIZE-$BASE --lr $LR --constant-lr --run-name $NAME \
            --train-data data/dclm_cooldown_train.npy \
            --eval-data data/dclm_heldout.npy data/starcoder_val.npy || echo "!!! run $NAME failed; continuing"
    done
done
