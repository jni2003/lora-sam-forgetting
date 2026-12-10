#!/bin/bash
# AI generated slurm job to run the music pile finetunes on one gpu
# GPU job: MusicPile replication of the 60M SAM-vs-AdamW forgetting comparison, several runs in order on one A100.
# First evaluates both 60M bases on MusicPile validation (results/musicpile/base_eval_<base>.json; skipped if it
# exists), because a run counts only if its MusicPile loss ends below its base's. Then one fine-tuning run per
# argument, BASE,LR[,RANK[,SEED]] (RANK "full" or left out = full fine-tuning), with the same settings as the StarCoder
# runs (scripts/train.py defaults: batch 64, cosine with 10% warmup, no weight decay, LoRA alpha = 2 x rank, seed 6198).
# SEED is optional, as in finetune.sbatch: it is passed as --seed and appended to the run name (_seed<SEED>), so a
# rerun never overwrites the default-seed result; src/musicPileRuns.py averages the seeds of one setting.
#   sbatch --deadline=now+5hours scripts/slurm/finetuneMusicPile.sbatch sam,5e-5 adamw,5e-5 sam,1e-3,64 adamw,1e-3,64
#   sbatch --deadline=now+5hours scripts/slurm/finetuneMusicPile.sbatch sam,3e-4,full,1 adamw,3e-4,full,1
# Each run trains on data/musicpile_train.npy and is evaluated on held-out DCLM (forgetting) and MusicPile val
# (learning). Results go to results/musicpile/<base>_<method>_lr<lr>.json, weights to checkpoints/finetuned/musicpile/.
# Base DCLM loss is not re-evaluated here: forgetting uses results/base_eval_<base>.json, the same checkpoints scored
# on the same DCLM rows, which saves ~8 A100-minutes.
#SBATCH --job-name=finetune-musicpile
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1  # A100 40GB
#SBATCH --gres=gpu:1
#SBATCH --no-requeue               # ignored for boot failures on this cluster: use sbatch --deadline to cap retries
#SBATCH --time=01:40:00            # 10 runs x ~6.2 min (StarCoder runs: 360-380 s each) + base eval + node boot
#SBATCH --output=slurm-%x-%j.out

set -uo pipefail  # no -e: one failed run shouldn't stop the rest of the batch
RUN_IN_ENV="bash scripts/slurm/run_in_env.sh"
mkdir -p results/musicpile
nvidia-smi

for BASE in sam adamw; do
    if [ ! -f "results/musicpile/base_eval_$BASE.json" ]; then
        $RUN_IN_ENV python -m scripts.evaluate --model checkpoints/olmo-60m-$BASE \
            --data data/musicpile_val.npy --out results/musicpile/base_eval_$BASE.json
    fi
done

for RUN in "$@"; do
    IFS=',' read -r BASE LR RANK SEED <<< "$RUN"  # split "sam,1e-3,64,1" into its fields
    if [ -z "${RANK:-}" ] || [ "$RANK" = "full" ]; then
        NAME="musicpile/${BASE}_full_lr${LR}"
        LORA_ARGS=""
    else
        NAME="musicpile/${BASE}_lora${RANK}_lr${LR}"
        LORA_ARGS="--lora-rank $RANK"
    fi
    SEED_ARGS=""
    if [ -n "${SEED:-}" ]; then
        NAME="${NAME}_seed${SEED}"
        SEED_ARGS="--seed $SEED"
    fi
    echo "=== run $NAME"
    $RUN_IN_ENV python -m scripts.train --model checkpoints/olmo-60m-$BASE --lr $LR $LORA_ARGS $SEED_ARGS --run-name $NAME \
        --train-data data/musicpile_train.npy --eval-data data/dclm_heldout.npy data/musicpile_val.npy \
        || echo "!!! run $NAME failed; continuing with the rest"
done
