#!/bin/bash
# AI generated slurm job to build the musicpile data
# CPU job: build the MusicPile fine-tuning data (no GPU, so no GPU-hours).
#   sbatch scripts/slurm/prepareMusicPile.sbatch          (from the repo root)
# Writes data/musicpile_{train,val}.npy (+ .json, _docids.npy); the two raw parquet files go to data/musicpile_raw/.
# MusicPile isn't gated, so no Hugging Face terms are needed.
#
# The job's exit code comes from the verify step, not the build. The StarCoder build (prepare.sbatch) crashed at
# Python exit after its files were already saved, so the job showed FAILED with good data. Here the build reads
# local parquet files instead of streaming, which should avoid that crash; if Python still exits non-zero, the
# verify step re-reads the saved files and decides. A finetune job chained with --dependency=afterok therefore
# starts exactly when the data is complete and correct.
#SBATCH --job-name=prepare-musicpile
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G  # n2c48m24 nodes have ~24 GB; this job needs ~1-2 GB
#SBATCH --time=01:00:00  # estimate ~10 min: 2 x 300 MB download + tokenizing 11M tokens (StarCoder took ~3 min)
#SBATCH --output=slurm-%x-%j.out

set -uo pipefail  # no -e: a crash at Python exit after saving must not skip the verify step
RUN="bash scripts/slurm/run_in_env.sh"

$RUN python -m scripts.makeMusicPile || echo "!!! build exited non-zero; verifying the saved files anyway"
$RUN python -m scripts.makeMusicPile --verify-only  # last command: its exit code is the job's
