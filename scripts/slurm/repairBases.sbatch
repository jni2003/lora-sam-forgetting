#!/bin/bash
# AI generated slurm job for stage 1 of repaired base experiment
# Stage 1 of the repaired-base experiment, on one A100: continue each 60M base on DCLM with its own pretraining
# optimizer (scripts/repairBase.py), evaluate both continued bases, and measure their flatness.
# Why each step:
#   repairBase.py   removes the ~0.3-nat offset of the released checkpoints, so fine-tuning starts near a minimum
#   evaluate.py     the continued bases' held-out DCLM, StarCoder and MusicPile losses: the reference every stage-2
#                   forgetting number is measured against, and the check that the offset is gone
#   measureFlatness the SAM base must still be clearly flatter after continuing, or the SAM-vs-AdamW comparison
#                   loses its point (originals: top eigenvalue 1105 vs 71, trace 106,941 vs 23,799; results/flatness.json)
#   sbatch --deadline=now+3hours scripts/slurm/repairBases.sbatch
# Writes checkpoints/repaired/olmo-60m-{sam,adamw}/ (gitignored) and results/repaired/ (commit it):
# repair_60m_{sam,adamw}.json, base_eval_{sam,adamw}.json, flatness.json.
#SBATCH --job-name=repairBases
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1  # A100 40GB
#SBATCH --gres=gpu:1
#SBATCH --no-requeue               # ignored for boot failures on this cluster: use sbatch --deadline to cap retries
#SBATCH --time=01:30:00            # repair ~5-10 min per base (SAM takes two passes per step), eval ~5 min each, flatness ~4 min
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail  # -e: a base that failed to continue must not be evaluated or fine-tuned
RUN_IN_ENV="bash scripts/slurm/run_in_env.sh"
mkdir -p results/repaired
nvidia-smi

for BASE in sam adamw; do
    echo "=== repair $BASE"
    $RUN_IN_ENV python -u -m scripts.repairBase --base $BASE
    echo "=== evaluate repaired $BASE"
    $RUN_IN_ENV python -u -m scripts.evaluate --model checkpoints/repaired/olmo-60m-$BASE \
        --data data/dclm_heldout.npy data/starcoder_val.npy data/musicpile_val.npy \
        --out results/repaired/base_eval_$BASE.json
done
echo "=== flatness of the repaired bases"
$RUN_IN_ENV python -u -m scripts.measureFlatness --base-dir checkpoints/repaired --out results/repaired/flatness.json
