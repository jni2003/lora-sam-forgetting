# AI generated script measuring the 2d loss surface along intruders and a random direction
"""2D surface of the pretraining (DCLM) loss around each base model, in the plane of its intruders and a random direction.

The 2D version of scripts/lossLandscape.py's slices, in the style of the loss-surface pictures in the SAM
literature (Foret et al. 2021, Figure 1, drawn with Li et al. 2018's two-direction method). Instead of two random
directions, the plane is spanned by
    x: D, all of the run's intruder pieces together (src/lossDirections.intruderDirection), and
    y: R, a random direction with the same layout and size (src/lossDirections.matchedRandomDirection),
so the surface's shape along x vs y shows whether the intruders sit in sharper or flatter directions than a
typical direction in the same matrices, and SAM vs AdamW shows the bases' difference. Measured on a grid:
    L(θ + a·D + b·R) − L(θ),  a, b ∈ GRID_FRACTIONS (multiples of ‖D‖ and ‖R‖; a = 1, b = 0 is the fine-tuned
    model's intruder part).

The rows, seed and saved intruders are lossLandscape's, read from its output, and R is the very random direction
it drew (its generator's draws are replayed in its run order). So the grid's two axes repeat lossLandscape's
intruder and random slices exactly: checked before the rest of the grid is computed, which also makes the two
figures show the same directions.

Usage (cluster, CPU partition; one job per run, ~30 min each at 32 rows):
    python -u -m scripts.lossSurface --runs checkpoints/finetuned/sam_lora8_lr5e-3
Writes results/lossSurface/<run>.json.  Plot:  python -m scripts.plotLossSurface
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import LlamaForCausalLM

from src.convert import load_olmo_as_llama
from src.curvature import lossChange, makeChunkedLanguageModelLosses, meanOverChunks
from src.lossDirections import directionNorm, intruderDirection, matchedRandomDirection, updateDirection

GRID_FRACTIONS = np.linspace(-1.5, 1.5, 13)  # step 0.25: every other point of lossLandscape's slices, so axes can be checked
AXIS_TOLERANCE = 1e-4  # nats; same model, direction and rows as lossLandscape, so only float32 rounding differs
SIZE_TOLERANCE = 1e-6  # relative; the rebuilt D and R must have lossLandscape's sizes

parser = argparse.ArgumentParser()
parser.add_argument("--runs", nargs="+", required=True, help="fine-tuned checkpoint folders that lossLandscape measured")
parser.add_argument("--landscape", default="results/lossLandscape.json", help="scripts/lossLandscape.py output")
parser.add_argument("--out-dir", default="results/lossSurface", help="one <run>.json per run")
args = parser.parse_args()


def lossAt(model, lossChunks, intruders, random, a, b): # L(θ + a·D + b·R) − L(θ) on the rows; weights restored
    # Python floats, as lossLandscape used: a numpy scalar times a tensor can change the dtype
    step = {name: float(a) * intruders[name] + float(b) * random[name] for name in intruders}
    return meanOverChunks(lambda computeLoss: lossChange(computeLoss, model, step), lossChunks)


def landscapeRandomDirection(baseModel, savedRuns, runOrder, runName, seed): # the random direction lossLandscape drew for this run
    # lossLandscape drew every run's direction from one generator, in its run order: replay the earlier runs' draws.
    # Both bases share one architecture, so any base model gives the matrix shapes those draws used.
    generator = torch.Generator().manual_seed(seed)
    for earlierRun in runOrder[: runOrder.index(runName)]:
        matchedRandomDirection(baseModel, savedRuns["runs"][earlierRun]["intruders"], generator)
    return matchedRandomDirection(baseModel, savedRuns["runs"][runName]["intruders"], generator)


def checkSize(direction, landscapeSlice, runName, name): # raises unless the direction has lossLandscape's size
    size = directionNorm(direction)
    if abs(size / landscapeSlice["size"] - 1) > SIZE_TOLERANCE:
        raise RuntimeError(f"{runName} {name}: size {size:.6f} vs lossLandscape's {landscapeSlice['size']:.6f}. "
                           "Not the same direction: check the checkpoint, --landscape and its run order.")
    return size


def checkAxis(axisValues, landscapeSlice, runName, name): # raises unless the grid's axis equals lossLandscape's slice at each fraction
    landscapeFractions = np.asarray(landscapeSlice["fractions"])
    for fraction, value in zip(GRID_FRACTIONS, axisValues):
        index = int(np.argmin(np.abs(landscapeFractions - fraction)))
        assert abs(landscapeFractions[index] - fraction) < 1e-9, "grid fractions must be a subset of lossLandscape's"
        expected = landscapeSlice["lossChanges"][index]
        if abs(value - expected) > AXIS_TOLERANCE:
            raise RuntimeError(f"{runName} {name} axis at {fraction:+.2f}: {value:+.6f} vs lossLandscape's {expected:+.6f}")


torch.set_grad_enabled(False)  # forward passes only; lossChange restores the weights in place
landscape = json.loads(Path(args.landscape).read_text())
settings = landscape["settings"]
runOrder = list(landscape["runs"])  # the order lossLandscape processed runs in, which fixed its random draws
savedRuns = json.loads(Path(settings["intruders"]).read_text())
inputIds = torch.from_numpy(np.load(settings["data"])[: settings["rows"]].astype(np.int64))
lossChunks = makeChunkedLanguageModelLosses(inputIds, settings["rows_per_chunk"])
Path(args.out_dir).mkdir(parents=True, exist_ok=True)
center = len(GRID_FRACTIONS) // 2  # index of fraction 0

for runDir in args.runs:
    startTime = time.time()
    runName = Path(runDir).name
    base = runName.split("_")[0]  # "sam" or "adamw" prefix
    baseModel = load_olmo_as_llama(f"{settings['base_dir']}/olmo-60m-{base}").eval()
    tunedModel = LlamaForCausalLM.from_pretrained(runDir).eval()
    slices = landscape["runs"][runName]["slices"]

    # The plane's two directions, checked to be the ones lossLandscape used
    update = updateDirection(baseModel, tunedModel)
    intruders = intruderDirection(baseModel, update, savedRuns["runs"][runName]["intruders"], savedRuns["settings"]["k"])
    random = landscapeRandomDirection(baseModel, savedRuns, runOrder, runName, settings["seed"])
    intruderSize = checkSize(intruders, slices["intruders"], runName, "intruders")
    randomSize = checkSize(random, slices["random"], runName, "random")
    del tunedModel, update

    # Axes first: they repeat lossLandscape's slices, so a wrong direction or row set stops the job within minutes
    grid = np.full((len(GRID_FRACTIONS), len(GRID_FRACTIONS)), np.nan)  # [intruder fraction a, random fraction b]
    for i, fraction in enumerate(GRID_FRACTIONS):
        grid[i, center] = lossAt(baseModel, lossChunks, intruders, random, fraction, 0.0)
        grid[center, i] = grid[i, center] if i == center else lossAt(baseModel, lossChunks, intruders, random, 0.0, fraction)
    checkAxis(grid[:, center], slices["intruders"], runName, "intruder")
    checkAxis(grid[center, :], slices["random"], runName, "random")
    print(f"run {runName}: axes match lossLandscape; filling the rest of the grid", flush=True)

    # The rest of the plane
    for i, a in enumerate(GRID_FRACTIONS):
        for j, b in enumerate(GRID_FRACTIONS):
            if np.isnan(grid[i, j]):
                grid[i, j] = lossAt(baseModel, lossChunks, intruders, random, a, b)
        print(f"  row {i + 1}/{len(GRID_FRACTIONS)} done, {(time.time() - startTime) / 60:.1f} min", flush=True)

    result = {"run": runName, "base": base, "numIntruders": len(savedRuns["runs"][runName]["intruders"]),
              "landscape": args.landscape, "rows": settings["rows"], "fractions": GRID_FRACTIONS.tolist(),
              "intruderSize": intruderSize, "randomSize": randomSize,
              "lossChanges": grid.tolist(), "minutes": (time.time() - startTime) / 60}
    outPath = Path(args.out_dir) / f"{runName}.json"
    outPath.write_text(json.dumps(result, indent=1))
    print(f"done in {result['minutes']:.1f} min; saved {outPath}", flush=True)
    del baseModel
