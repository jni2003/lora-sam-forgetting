#!/bin/bash
# AI generated slurm job for longer finetunes over repeated data
# GPU job: longer fine-tuning, EPOCHS passes over the same 10M-token training set, several runs in order on one A100.
# Why: at 10M tokens (Watts et al.'s length, ~150 steps), raising the learning rate on MusicPile and at 150M makes a
# run learn less before its forgetting turns positive, so the matched-loss comparison never reaches the damage
# regime. More steps let a run keep learning at a lower rate while damage accumulates.
# Why repeat the data instead of new tokens: no new data preparation, and the same rows as the 10M-token runs.
# Muennighoff et al. 2023 ("Scaling Data-Constrained Language Models") find up to ~4 epochs of repeated data
# nearly as useful as unique data, so the default is 4.
#   sbatch --export=ALL,TASK=starcoder,MODEL_SIZE=150m scripts/slurm/finetuneLong.sbatch sam,1e-4 adamw,1e-4 sam,1e-3,64
#   sbatch --export=ALL,TASK=musicpile scripts/slurm/finetuneLong.sbatch sam,5e-5 adamw,5e-5
#   sbatch --export=ALL,TASK=starcoder,DATA=fresh40m scripts/slurm/finetuneLong.sbatch sam,1e-4 adamw,1e-4
# DATA (optional) trains instead on unrepeated data in data/<DATA>/<task>_train.npy, built beforehand (e.g. by
# scripts/make_starcoder.py --train-tokens 40000000 --out-dir data/fresh40m); results go to
# results/long/<task>_<size>_<DATA>/. Same token count as 4 epochs, no repetition: the control that tells longer
# training apart from repeating the data.
# Each argument is one run, BASE,LR[,RANK[,SEED]] (RANK "full" or left out = full fine-tuning; SEED optional, passed
# as --seed and added to the run name as _seed<SEED>, as in finetune.sbatch). Settings otherwise as the
# 10M-token runs (scripts/train.py defaults); the cosine schedule spans all EPOCHS passes, because scripts/train.py
# sizes it from the number of training rows.
# The first job of a task builds data/<task>_train_x<EPOCHS>.npy: the training rows repeated EPOCHS times, so every
# row is seen exactly EPOCHS times, in an order shuffled across passes by scripts/train.py.
# Results go to results/long/<task>_<size>_x<EPOCHS>/, a subfolder, so no 10M-token analysis (which reads only its
# own folder, non-recursively) picks them up. Analyse with scripts/matchedLoss.py (StarCoder) or
# scripts/matchedLossMusicPile.py (MusicPile) on that folder, after copying in the matching base_eval_<base>.json.
#SBATCH --job-name=finetune-long
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1  # A100 40GB
#SBATCH --gres=gpu:1
#SBATCH --no-requeue               # ignored for boot failures on this cluster: use sbatch --deadline to cap retries
#SBATCH --time=02:30:00            # per run at 4 epochs: ~21 min at 150M, ~11 min at 60M (eval ~9 / ~4.5 min of that)
#SBATCH --output=slurm-%x-%j.out

set -uo pipefail  # no -e: one failed run shouldn't stop the rest of the batch
RUN_IN_ENV="bash scripts/slurm/run_in_env.sh"
TASK=${TASK:?set TASK=starcoder or TASK=musicpile with sbatch --export=ALL,TASK=...}
SIZE=${MODEL_SIZE:-60m}
EPOCHS=${EPOCHS:-4}
# BASE_DIR (optional) loads the bases from another folder, e.g. checkpoints/repaired (scripts/repairBase.py); the
# results folder then gets that folder's name as a suffix, so these runs never mix with the released bases' runs.
BASE_DIR=${BASE_DIR:-checkpoints}
FOLDER_SUFFIX=""
if [ "$BASE_DIR" != "checkpoints" ]; then
    FOLDER_SUFFIX="_$(basename "$BASE_DIR")"
fi
if [ -n "${DATA:-}" ]; then
    TRAIN_DATA="data/${DATA}/${TASK}_train.npy"  # unrepeated longer data, built beforehand
    FOLDER="long/${TASK}_${SIZE}_${DATA}${FOLDER_SUFFIX}"
else
    TRAIN_DATA="data/${TASK}_train_x${EPOCHS}.npy"
    FOLDER="long/${TASK}_${SIZE}_x${EPOCHS}${FOLDER_SUFFIX}"
fi
mkdir -p "results/$FOLDER"
nvidia-smi

if [ -z "${DATA:-}" ] && [ ! -f "$TRAIN_DATA" ]; then
    # Write under a per-job name, then rename: two jobs of one task can start together, and a rename is atomic,
    # so neither ever loads a file the other is still writing.
    PARTIAL="${TRAIN_DATA%.npy}.partial-${SLURM_JOB_ID:-local}.npy"
    $RUN_IN_ENV python -m scripts.repeatTrainData --input data/${TASK}_train.npy --epochs $EPOCHS --out $PARTIAL \
        && mv "$PARTIAL" "$TRAIN_DATA"
fi

for RUN in "$@"; do
    IFS=',' read -r BASE LR RANK SEED <<< "$RUN"  # split "sam,1e-3,64,1" into its fields
    if [ -z "${RANK:-}" ] || [ "$RANK" = "full" ]; then
        NAME="$FOLDER/${BASE}_full_lr${LR}"
        LORA_ARGS=""
    else
        NAME="$FOLDER/${BASE}_lora${RANK}_lr${LR}"
        LORA_ARGS="--lora-rank $RANK"
    fi
    SEED_ARGS=""
    if [ -n "${SEED:-}" ]; then
        NAME="${NAME}_seed${SEED}"
        SEED_ARGS="--seed $SEED"
    fi
    echo "=== run $NAME"
    $RUN_IN_ENV python -m scripts.train --model $BASE_DIR/olmo-$SIZE-$BASE --lr $LR $LORA_ARGS $SEED_ARGS --run-name $NAME \
        --train-data $TRAIN_DATA --eval-data data/dclm_heldout.npy data/${TASK}_val.npy \
        || echo "!!! run $NAME failed; continuing with the rest"
done
