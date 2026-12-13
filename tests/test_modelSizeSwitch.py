# AI generated test for the 150m/60m opts
"""Checks the commands that the Slurm job files in scripts/slurm/ build, without Slurm or a GPU.

Each job is run with bash in a temporary folder whose scripts/slurm/run_in_env.sh is a stand-in that only
records the command it was given (and nvidia-smi is a no-op). Two things are pinned:
- with MODEL_SIZE unset, the commands are exactly the ones every 60M result was produced with, so the
  60M runs stay reproducible;
- with MODEL_SIZE=150m, the jobs load checkpoints/olmo-150m-<base> and write under results/150m/, where
  the 60M analyses (which read results/*.json, not subfolders) can't pick the runs up;
- finetuneMusicPile.sbatch without a seed field builds the commands every MusicPile result was produced with,
  and a seed field adds --seed and a _seed<N> run name;
- finetuneLong.sbatch trains on the repeated-data file of its task and writes under results/long/, never next to
  the 10M-token runs.
"""

import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EVAL_DATA = "--eval-data data/dclm_heldout.npy data/starcoder_val.npy"


def recordedCommands(tmpPath, jobFile, args, modelSize=None, extraEnv=None): # run one job with stand-ins; returns the commands it ran, whitespace-normalized
    slurmDir = tmpPath / "scripts" / "slurm"
    slurmDir.mkdir(parents=True, exist_ok=True)
    # The real wrapper joins its arguments into one string and re-parses it with bash -c, so a command that
    # doesn't survive that (quotes or parentheses in an argument) fails on the cluster. The stand-in syntax-checks
    # the joined string the same way, then records it.
    (slurmDir / "run_in_env.sh").write_text('bash -n -c "$*" || exit 1\necho "$*" >> commands.log\n')
    binDir = tmpPath / "bin"
    binDir.mkdir(exist_ok=True)
    (binDir / "nvidia-smi").write_text("#!/bin/bash\n")
    (binDir / "nvidia-smi").chmod(0o755)

    env = {**os.environ, "PATH": f"{binDir}:{os.environ['PATH']}"}
    env.pop("MODEL_SIZE", None)
    if modelSize is not None:
        env["MODEL_SIZE"] = modelSize
    env.update(extraEnv or {})
    subprocess.run(["bash", str(REPO / "scripts" / "slurm" / jobFile), *args], cwd=tmpPath, env=env, check=True,
                   capture_output=True)
    lines = (tmpPath / "commands.log").read_text().splitlines()
    return [" ".join(line.split()) for line in lines]  # empty LORA_ARGS/SEED_ARGS leave double spaces


def test_finetune_default_is_the_60m_command(tmp_path):
    assert recordedCommands(tmp_path, "finetune.sbatch", ["sam", "5e-4"]) == [
        f"python -m scripts.train --model checkpoints/olmo-60m-sam --lr 5e-4 --run-name sam_full_lr5e-4 {EVAL_DATA}"]


def test_finetune_default_lora_with_seed_is_the_60m_command(tmp_path):
    assert recordedCommands(tmp_path, "finetune.sbatch", ["adamw", "2e-3", "64", "1"]) == [
        "python -m scripts.train --model checkpoints/olmo-60m-adamw --lr 2e-3 --lora-rank 64 --seed 1 "
        f"--run-name adamw_lora64_lr2e-3_seed1 {EVAL_DATA}"]


def test_finetune_150m_uses_150m_base_and_subfolder(tmp_path):
    assert recordedCommands(tmp_path, "finetune.sbatch", ["sam", "2e-3", "64"], modelSize="150m") == [
        "python -m scripts.train --model checkpoints/olmo-150m-sam --lr 2e-3 --lora-rank 64 "
        f"--run-name 150m/sam_lora64_lr2e-3 {EVAL_DATA}"]
    assert (tmp_path / "results" / "150m").is_dir()  # scripts/train.py writes there but doesn't create it


def test_eval_base_default_is_the_60m_command(tmp_path):
    assert recordedCommands(tmp_path, "eval_base.sbatch", []) == [
        f"python -m scripts.evaluate --model checkpoints/olmo-60m-{base} --data data/dclm_heldout.npy "
        f"data/starcoder_val.npy --out results/base_eval_{base}.json" for base in ["sam", "adamw"]]


def test_eval_base_150m_writes_next_to_its_runs(tmp_path):
    assert recordedCommands(tmp_path, "eval_base.sbatch", [], modelSize="150m") == [
        f"python -m scripts.evaluate --model checkpoints/olmo-150m-{base} --data data/dclm_heldout.npy "
        f"data/starcoder_val.npy --out results/150m/base_eval_{base}.json" for base in ["sam", "adamw"]]


def annealingControlCommand(modelDir, runName): # the command annealingControl.sbatch runs for one (base, lr)
    return (f"python -m scripts.train --model checkpoints/{modelDir} --lr {runName.rsplit('lr', 1)[1]} --constant-lr "
            f"--run-name {runName} --train-data data/dclm_cooldown_train.npy {EVAL_DATA}")


def test_annealing_control_default_is_the_60m_command(tmp_path):
    assert recordedCommands(tmp_path, "annealingControl.sbatch", []) == [
        annealingControlCommand(f"olmo-60m-{base}", f"{base}_constant_dclm_lr{lr}")
        for base in ["sam", "adamw"] for lr in ["3e-5", "3e-6"]]


def test_annealing_control_150m_uses_150m_base_and_subfolder(tmp_path):
    assert recordedCommands(tmp_path, "annealingControl.sbatch", [], modelSize="150m") == [
        annealingControlCommand(f"olmo-150m-{base}", f"150m/{base}_constant_dclm_lr{lr}")
        for base in ["sam", "adamw"] for lr in ["3e-5", "3e-6"]]
    assert (tmp_path / "results" / "150m").is_dir()


MUSICPILE_DATA = "--train-data data/musicpile_train.npy --eval-data data/dclm_heldout.npy data/musicpile_val.npy"


def test_musicpile_commands_without_a_seed_are_unchanged(tmp_path):
    (tmp_path / "results" / "musicpile").mkdir(parents=True)
    for base in ["sam", "adamw"]:  # base evals present, so the job skips them as it did for every run after the first
        (tmp_path / "results" / "musicpile" / f"base_eval_{base}.json").write_text("{}")
    assert recordedCommands(tmp_path, "finetuneMusicPile.sbatch", ["sam,3e-4", "adamw,1e-3,64", "sam,2e-4,full"]) == [
        f"python -m scripts.train --model checkpoints/olmo-60m-sam --lr 3e-4 --run-name musicpile/sam_full_lr3e-4 {MUSICPILE_DATA}",
        f"python -m scripts.train --model checkpoints/olmo-60m-adamw --lr 1e-3 --lora-rank 64 --run-name musicpile/adamw_lora64_lr1e-3 {MUSICPILE_DATA}",
        f"python -m scripts.train --model checkpoints/olmo-60m-sam --lr 2e-4 --run-name musicpile/sam_full_lr2e-4 {MUSICPILE_DATA}"]


def test_musicpile_seed_field_sets_the_seed_and_the_run_name(tmp_path):
    (tmp_path / "results" / "musicpile").mkdir(parents=True)
    for base in ["sam", "adamw"]:
        (tmp_path / "results" / "musicpile" / f"base_eval_{base}.json").write_text("{}")
    assert recordedCommands(tmp_path, "finetuneMusicPile.sbatch", ["adamw,4e-4,full,1", "sam,1e-3,64,2"]) == [
        f"python -m scripts.train --model checkpoints/olmo-60m-adamw --lr 4e-4 --seed 1 --run-name musicpile/adamw_full_lr4e-4_seed1 {MUSICPILE_DATA}",
        f"python -m scripts.train --model checkpoints/olmo-60m-sam --lr 1e-3 --lora-rank 64 --seed 2 --run-name musicpile/sam_lora64_lr1e-3_seed2 {MUSICPILE_DATA}"]


def test_long_finetune_150m_starcoder_builds_the_repeated_file_then_trains_on_it(tmp_path):
    commands = recordedCommands(tmp_path, "finetuneLong.sbatch", ["sam,1e-4", "adamw,2e-3,64"], modelSize="150m",
                                extraEnv={"TASK": "starcoder", "EPOCHS": "4"})
    # The build reads the 10M rows and writes a per-job partial file, never the final path that a parallel job may load
    assert commands[0] == ("python -m scripts.repeatTrainData --input data/starcoder_train.npy --epochs 4 "
                           "--out data/starcoder_train_x4.partial-local.npy")
    assert commands[1:] == [
        "python -m scripts.train --model checkpoints/olmo-150m-sam --lr 1e-4 --run-name long/starcoder_150m_x4/sam_full_lr1e-4 "
        f"--train-data data/starcoder_train_x4.npy {EVAL_DATA}",
        "python -m scripts.train --model checkpoints/olmo-150m-adamw --lr 2e-3 --lora-rank 64 "
        f"--run-name long/starcoder_150m_x4/adamw_lora64_lr2e-3 --train-data data/starcoder_train_x4.npy {EVAL_DATA}"]
    assert (tmp_path / "results" / "long" / "starcoder_150m_x4").is_dir()


def test_long_finetune_musicpile_reuses_an_existing_repeated_file(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "musicpile_train_x4.npy").write_text("")  # already built by an earlier job
    assert recordedCommands(tmp_path, "finetuneLong.sbatch", ["adamw,5e-5"], extraEnv={"TASK": "musicpile"}) == [
        "python -m scripts.train --model checkpoints/olmo-60m-adamw --lr 5e-5 --run-name long/musicpile_60m_x4/adamw_full_lr5e-5 "
        "--train-data data/musicpile_train_x4.npy --eval-data data/dclm_heldout.npy data/musicpile_val.npy"]



def test_long_finetune_on_fresh_data_trains_on_that_folder_without_building(tmp_path):
    assert recordedCommands(tmp_path, "finetuneLong.sbatch", ["sam,1e-4"], extraEnv={"TASK": "starcoder", "DATA": "fresh40m"}) == [
        "python -m scripts.train --model checkpoints/olmo-60m-sam --lr 1e-4 --run-name long/starcoder_60m_fresh40m/sam_full_lr1e-4 "
        f"--train-data data/fresh40m/starcoder_train.npy {EVAL_DATA}"]
    assert (tmp_path / "results" / "long" / "starcoder_60m_fresh40m").is_dir()


def test_long_finetune_seed_field_sets_the_seed_and_the_run_name(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "starcoder_train_x4.npy").write_text("")
    assert recordedCommands(tmp_path, "finetuneLong.sbatch", ["adamw,1e-4,full,1"], extraEnv={"TASK": "starcoder"}) == [
        "python -m scripts.train --model checkpoints/olmo-60m-adamw --lr 1e-4 --seed 1 "
        f"--run-name long/starcoder_60m_x4/adamw_full_lr1e-4_seed1 --train-data data/starcoder_train_x4.npy {EVAL_DATA}"]


def test_long_finetune_on_repaired_bases_loads_them_and_writes_to_a_suffixed_folder(tmp_path):
    # BASE_DIR loads bases continued by scripts/repairBase.py; their runs must not land beside the released bases' runs
    assert recordedCommands(tmp_path, "finetuneLong.sbatch", ["sam,2e-4", "adamw,1e-3,64"],
                            extraEnv={"TASK": "starcoder", "DATA": "fresh40m", "BASE_DIR": "checkpoints/repaired"}) == [
        "python -m scripts.train --model checkpoints/repaired/olmo-60m-sam --lr 2e-4 "
        f"--run-name long/starcoder_60m_fresh40m_repaired/sam_full_lr2e-4 --train-data data/fresh40m/starcoder_train.npy {EVAL_DATA}",
        "python -m scripts.train --model checkpoints/repaired/olmo-60m-adamw --lr 1e-3 --lora-rank 64 "
        f"--run-name long/starcoder_60m_fresh40m_repaired/adamw_lora64_lr1e-3 --train-data data/fresh40m/starcoder_train.npy {EVAL_DATA}"]
    assert (tmp_path / "results" / "long" / "starcoder_60m_fresh40m_repaired").is_dir()
