# AI generated script to repeat data
"""Write a training file whose rows are the input's rows repeated EPOCHS times, for multi-epoch fine-tuning.

scripts/train.py makes one shuffled pass over its training rows and sizes the cosine schedule from their number,
so training on this file is EPOCHS passes over the same data with one schedule spanning all of them. Every row
appears exactly EPOCHS times; the shuffle mixes the copies across passes. Used by scripts/slurm/finetuneLong.sbatch.
A script rather than `python -c`, because scripts/slurm/run_in_env.sh re-parses its arguments as one shell string,
which breaks quoted Python code.

Usage:  python -m scripts.repeatTrainData --input data/starcoder_train.npy --epochs 4 --out data/starcoder_train_x4.npy
"""

import argparse

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True, help="training rows, e.g. data/starcoder_train.npy")
parser.add_argument("--epochs", type=int, required=True, help="how many copies of every row")
parser.add_argument("--out", required=True)
args = parser.parse_args()

rows = np.load(args.input)
repeated = np.concatenate([rows] * args.epochs)
assert repeated.shape == (args.epochs * len(rows), *rows.shape[1:]) and repeated.dtype == rows.dtype
np.save(args.out, repeated)
print(f"saved {args.out}: {len(rows)} rows x {args.epochs} = {len(repeated)} rows")
