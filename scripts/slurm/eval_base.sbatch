#!/bin/bash
# AI generated Slurm job to evaluate DCLM and StarCoder loss of both base models (pre-finetuning baseline)
# GPU job: evaluate both base models (the "before fine-tuning" numbers that forgetting is measured from).
#   sbatch scripts/slurm/eval_base.sbatch        (after prepare.sbatch has finished)
#   sbatch --export=ALL,MODEL_SIZE=150m scripts/slurm/eval_base.sbatch   # the 150M pair -> results/150m/base_eval_<base>.json
#SBATCH --job-name=eval_base
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1  # A100 40GB (L4 nodes failed to boot on 2026-11-14)
#SBATCH --gres=gpu:1
#SBATCH --no-requeue           # a failed node boot ends the job instead of retrying (caps GPU-hours)
#SBATCH --time=01:00:00        # includes ~7 min node boot
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
RUN="bash scripts/slurm/run_in_env.sh"
nvidia-smi  # log which GPU we got
SIZE=${MODEL_SIZE:-60m}  # model size of the base pair: 60m or 150m
OUT_DIR=results          # 60M base evals stay at results/base_eval_<base>.json
if [ "$SIZE" != "60m" ]; then
    OUT_DIR="results/$SIZE"  # other sizes sit next to their own runs, where --results-dir results/<size> finds them
fi

for BASE in sam adamw; do
    $RUN python -m scripts.evaluate --model checkpoints/olmo-$SIZE-$BASE \
        --data data/dclm_heldout.npy data/starcoder_val.npy --out $OUT_DIR/base_eval_$BASE.json
done
