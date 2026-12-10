#!/bin/bash
# AI generated slurm job for output-KL script on CPU partition
# Output KL between each base model and its fine-tuned runs (scripts/outputKl.py), on the CPU partition (no GPU-hours).
# Forward passes only. Every argument is passed straight to the script, e.g.:
#   sbatch scripts/slurm/outputKl.sbatch --runs checkpoints/finetuned/sam_full_lr3e-4 --rows 4 --out results/outputKl_test.json
#SBATCH --job-name=outputKl
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=n2c48m24  # CPU
#SBATCH --mem=16G             # n2c48m24 nodes have ~24 GB; two 60M models + ~2.5 GB of vocabulary-wide tensors per row
#SBATCH --time=02:30:00       # estimate ~1.5 h for 58 runs at 128 rows per eval file; the limit only caps a hang
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
bash scripts/slurm/run_in_env.sh python -u -m scripts.outputKl "$@"
