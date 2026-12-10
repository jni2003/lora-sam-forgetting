# AI generated script for measuring output  KL for ea. finetuned run
"""Output KL between each base model and its fine-tuned runs, on StarCoder and DCLM rows (RL's Razor test).

Shenfeld, Pari & Agrawal (2025) report that forgetting is predicted by the KL between the base and the fine-tuned
model's outputs on the new task's data, across training methods, where weight-space measures fail. Our intruder
counts and strength predict forgetting within a method but not across methods, so this measures their quantity
for every run: token-level KL(π0‖π) and KL(π‖π0), teacher-forced on the first --rows rows of each eval file
(src/outputKl.py). StarCoder rows are the new task; DCLM rows give the same shift on pretraining data.

Each run is compared with the base named by its folder prefix (sam_… → checkpoints/olmo-60m-sam). Each base is
loaded once. Its forward pass is repeated for every run rather than cached: one row's base log-probabilities
take ~0.4 GB, so caching 128 rows would need ~50 GB per eval file.

The log prints the loss change on these rows next to the run JSON's change on all rows, as a check that the rows
are representative and the right base was used.

Usage (cluster, CPU partition; forward passes only):
    python -u -m scripts.outputKl --runs checkpoints/finetuned/<run> ... --rows 128 --out results/outputKl.json
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from transformers import LlamaForCausalLM

from src.convert import load_olmo_as_llama
from src.outputKl import rowKlAndLosses

parser = argparse.ArgumentParser()
parser.add_argument("--runs", nargs="+", required=True, help="fine-tuned checkpoint folders, named <base>_...")
parser.add_argument("--base-dir", default="checkpoints", help="folder holding olmo-60m-{sam,adamw}")
parser.add_argument("--results-dir", default="results", help="holds <run>.json and base_eval_<base>.json, for the log's check")
parser.add_argument("--eval-data", nargs="+", default=["data/starcoder_val.npy", "data/dclm_heldout.npy"])
parser.add_argument("--rows", type=int, default=128,
                    help="first rows of each eval file (files are shuffled, so a prefix samples all source files)")
parser.add_argument("--batch-size", type=int, default=1,
                    help="rows per forward pass; ~2.5 GB of logits and log-probs per 1024-token row")
parser.add_argument("--out", default="results/outputKl.json")
args = parser.parse_args()
resultsDir = Path(args.results_dir)


def meanAndStdErr(values): # {"mean", "stdErr", "perRow"} of a per-row array; stdErr across rows
    return {"mean": float(values.mean()),
            "stdErr": float(values.std(ddof=1) / math.sqrt(len(values))),
            "perRow": [float(f"{value:.6g}") for value in values]}  # 6 significant digits keeps the JSON small


def lossChangeOnAllRows(runName, base, stem): # the run JSON's loss change on the whole eval file, or None if not saved
    runPath = resultsDir / f"{runName}.json"
    if not runPath.exists():
        return None
    tunedLoss = json.loads(runPath.read_text())["eval"][stem]["loss"]
    baseLoss = json.loads((resultsDir / f"base_eval_{base}.json").read_text())["datasets"][stem]["loss"]
    return tunedLoss - baseLoss


device = "cuda" if torch.cuda.is_available() else "cpu"
evalRows = {Path(path).stem: np.load(path)[: args.rows] for path in args.eval_data}
runDirs = sorted(args.runs)  # sorted, so runs on the same base come together and each base loads once
startTime = time.time()
results = {"settings": {key: value for key, value in vars(args).items() if key != "runs"}, "bases": {}, "runs": {}}
currentBase = None
for runIndex, runDir in enumerate(runDirs):
    runStart = time.time()
    runName = Path(runDir).name
    base = runName.split("_")[0]
    if base != currentBase:
        baseModel = load_olmo_as_llama(f"{args.base_dir}/olmo-60m-{base}").to(device).eval()
        currentBase = base
    tunedModel = LlamaForCausalLM.from_pretrained(runDir).to(device).eval()

    run = {"base": base}
    for stem, rows in evalRows.items():
        perRow = rowKlAndLosses(baseModel, tunedModel, rows, args.batch_size, device)
        # The base's losses are the same for every run; keep one copy, and check later runs reproduce it
        # (a mismatch would mean the base model was changed in place or the wrong rows were used).
        if stem not in results["bases"].setdefault(base, {}):
            results["bases"][base][stem] = meanAndStdErr(perRow["baseLoss"])
        storedBaseLoss = np.array(results["bases"][base][stem]["perRow"])
        assert np.allclose(perRow["baseLoss"], storedBaseLoss, atol=1e-4), f"{runName}: base losses on {stem} changed"
        run[stem] = {"klBaseTuned": meanAndStdErr(perRow["klBaseTuned"]),
                     "klTunedBase": meanAndStdErr(perRow["klTunedBase"]),
                     "tunedLoss": meanAndStdErr(perRow["tunedLoss"]),
                     "lossChange": float((perRow["tunedLoss"] - perRow["baseLoss"]).mean())}
    run["seconds"] = time.time() - runStart
    results["runs"][runName] = run
    del tunedModel

    print(f"run {runName} ({run['seconds']:.0f} s; about {run['seconds'] * (len(runDirs) - runIndex - 1) / 60:.0f} min left)")
    for stem in evalRows:
        allRowsChange = lossChangeOnAllRows(runName, base, stem)
        allRowsText = "n/a" if allRowsChange is None else f"{allRowsChange:+.4f}"
        print(f"  {stem:14s} KL(base‖tuned) {run[stem]['klBaseTuned']['mean']:.4f} ± {run[stem]['klBaseTuned']['stdErr']:.4f}, "
              f"KL(tuned‖base) {run[stem]['klTunedBase']['mean']:.4f}, "
              f"loss change {run[stem]['lossChange']:+.4f} on these rows vs {allRowsText} on all rows")

results["settings"]["minutes"] = (time.time() - startTime) / 60
Path(args.out).write_text(json.dumps(results, indent=1))
print(f"done in {results['settings']['minutes']:.1f} min; saved {args.out}")
