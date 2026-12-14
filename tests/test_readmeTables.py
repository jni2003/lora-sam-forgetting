# AI generated tests for main tables and figures
"""Checks that the README's generated figure and tables read the right numbers from the result files:
scripts/plotOffsetLocation.py, scripts/makeSeedTable.py, scripts/makeStabilityTable.py, scripts/makeIntruderCountTable.py,
scripts/makeEstimateVsMeasuredTable.py, scripts/plotOutputKl.py, scripts/makeFingerprintTable.py and the markdown option of
scripts/makeIntruderRemovalTable.py."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.makeEstimateVsMeasuredTable import tableRows as estimateRows
from scripts.makeIntruderCountTable import settingRows, stableRuns
from scripts.makeSeedTable import seedRuns, tableRow
from scripts.makeStabilityTable import ratioCell, runOutcomes, stableEdge
from scripts.makeFingerprintTable import tableRows as fingerprintRows
from scripts.plotOffsetLocation import groupChanges
from scripts.plotOutputKl import dclmOnlyPoints, finetuningCurves

REPO_ROOT = Path(__file__).resolve().parent.parent


def writeLocalizeRun(path, base, learningRate, fullChange, groupChange): # localizeRepair.json with one run; every group gets groupChange[group]
    groups = {group: {"relativeWeightChange": 0.01, "change": {"dclm_heldout": change, "starcoder_val": 0.0}}
              for group, change in groupChange.items()}
    run = {"base": base, "fullChange": {"dclm_heldout": fullChange, "starcoder_val": 0.0}, "groups": groups}
    path.write_text(json.dumps({"settings": {"rows": 64}, "runs": {f"{base}_constant_dclm_lr{learningRate}": run}}))


def writeSeedRuns(resultsDir, base, setting, dclmLosses, starcoderLosses, baseDclm): # base eval + one run file per seed
    (resultsDir / f"base_eval_{base}.json").write_text(json.dumps({"datasets": {"dclm_heldout": {"loss": baseDclm}}}))
    suffixes = [""] + [f"_seed{seed}" for seed in range(1, len(dclmLosses))]
    for suffix, dclm, starcoder in zip(suffixes, dclmLosses, starcoderLosses):
        evaluation = {"dclm_heldout": {"loss": dclm}, "starcoder_val": {"loss": starcoder}}
        (resultsDir / f"{base}_{setting}{suffix}.json").write_text(json.dumps({"eval": evaluation}))


def test_offset_figure_reads_held_out_dclm_change_per_group(tmp_path):
    path = tmp_path / "localizeRepair.json"
    changes = {"embeddings": -0.01, "outputLayer": -0.02, "norms": -0.001, "attentionAndMlp": -0.29}
    writeLocalizeRun(path, "sam", "3e-6", -0.30, changes)

    assert groupChanges(json.loads(path.read_text()), "sam", "3e-6") == {"all": -0.30, **changes}


def test_seed_table_measures_forgetting_from_the_base_and_uses_sample_sd(tmp_path):
    # DCLM losses 3.1, 3.2, 3.3, 3.4 over a base at 3.0: forgetting 0.1–0.4, mean 0.25, sample SD 0.129
    writeSeedRuns(tmp_path, "sam", "full_lr3e-4", [3.1, 3.2, 3.3, 3.4], [2.0, 2.0, 2.0, 2.0], baseDclm=3.0)
    writeSeedRuns(tmp_path, "adamw", "full_lr3e-4", [3.5, 3.5, 3.5, 3.5], [2.1, 2.1, 2.1, 2.1], baseDclm=3.0)

    assert [round(forgetting, 3) for forgetting, _ in seedRuns(tmp_path, "sam", "full_lr3e-4")] == [0.1, 0.2, 0.3, 0.4]
    # gap 0.5 − 0.25 = 0.25; larger SD 0.129 (AdamW's is 0), so gap / SD = 2×
    assert tableRow(tmp_path, "full_lr3e-4", "full") == "| full | +0.250 ± 0.129 | +0.500 ± 0.000 | +0.250 | 2× | 2.000 / 2.100 |"


def test_seed_table_refuses_a_missing_seed(tmp_path):
    writeSeedRuns(tmp_path, "sam", "full_lr3e-4", [3.1, 3.2, 3.3], [2.0, 2.0, 2.0], baseDclm=3.0)

    with pytest.raises(AssertionError, match="found 3 seed files"):
        seedRuns(tmp_path, "sam", "full_lr3e-4")


def numbersPerCell(row, separator): # numbers in each cell after the two label cells, so LaTeX and markdown rows compare
    cells = row.strip(" |\\").split(separator)[2:]
    return [re.findall(r"[+-]?\d+\.\d+|\d+", cell) for cell in cells]


def test_markdown_intruder_removal_table_has_the_latex_numbers(tmp_path):
    rowsByFormat = {}
    for tableFormat in ("latex", "markdown"):
        out = tmp_path / f"table.{tableFormat}"
        subprocess.run([sys.executable, "-m", "scripts.makeIntruderRemovalTable", "--format", tableFormat, "--out", str(out)],
                       cwd=REPO_ROOT, check=True, capture_output=True)
        rowsByFormat[tableFormat] = [line for line in out.read_text().splitlines() if line.startswith(("SAM", "AdamW", "| SAM", "| AdamW"))]

    assert len(rowsByFormat["latex"]) == len(rowsByFormat["markdown"]) == 6
    for latexRow, markdownRow in zip(rowsByFormat["latex"], rowsByFormat["markdown"]):
        assert numbersPerCell(latexRow, "&") == numbersPerCell(markdownRow, "|")


def test_stable_edge_needs_every_seed_and_every_lower_rate_stable():
    # 2e-3 has one diverged seed, so it is the first diverged rate; the stable run at 3e-3 above it doesn't count
    outcomes = {"1e-3": [False], "2e-3": [False, True], "3e-3": [False]}
    assert stableEdge(outcomes) == ("1e-3", "2e-3")
    # rates compare as numbers, not text ("1e-2" sorts before "5e-3" as text)
    assert stableEdge({"5e-3": [False], "1e-2": [True]}) == ("5e-3", "1e-2")
    assert stableEdge({"5e-4": [False], "2e-3": [False]}) == ("2e-3", None)


def test_stability_marks_a_run_diverged_when_it_ends_above_the_base_starcoder_loss(tmp_path):
    for base, finalLoss in [("sam", 2.9), ("adamw", 3.1)]:  # both bases at 3.0 before fine-tuning
        (tmp_path / f"{base}_lora64_lr2.5e-3_seed1.json").write_text(
            json.dumps({"eval": {"starcoder_val": {"loss": finalLoss}}}))

    outcomes = runOutcomes([tmp_path], {"sam": 3.0, "adamw": 3.0})
    assert outcomes == {(64, "sam"): {"2.5e-3": [False]}, (64, "adamw"): {"2.5e-3": [True]}}


def test_stability_ratio_needs_both_limits_found():
    assert ratioCell(("3e-3", "4e-3"), ("2e-3", "3e-3")) == "1.50×"
    assert ratioCell(("3e-3", None), ("2e-3", "3e-3")) == "limit not found"


def writeCountedRun(runDir, counts, runName, maxSims, starcoderLoss, dclmLoss): # one run in a counts file + its result file
    counts["runs"][runName] = {"matrices": {"q_proj": {"maxSims": maxSims}}}
    evaluation = {"starcoder_val": {"loss": starcoderLoss}, "dclm_heldout": {"loss": dclmLoss}}
    (runDir / f"{runName}.json").write_text(json.dumps({"eval": evaluation}))


def test_intruder_count_table_averages_seeds_and_drops_diverged_runs(tmp_path):
    counts = {"k": 3, "runs": {}}
    writeCountedRun(tmp_path, counts, "sam_lora64_lr2e-3", [0.9, 0.5, 0.59], 2.0, 3.1)        # 2 intruders (< 0.6)
    writeCountedRun(tmp_path, counts, "sam_lora64_lr2e-3_seed1", [0.9, 0.9, 0.5], 2.0, 3.3)   # 1 intruder
    writeCountedRun(tmp_path, counts, "adamw_lora64_lr2e-3", [0.5, 0.5, 0.5], 2.0, 3.4)       # 3 intruders
    writeCountedRun(tmp_path, counts, "adamw_lora64_lr3e-3", [0.1, 0.1, 0.1], 3.5, 9.0)       # diverged: above base 3.0
    writeCountedRun(tmp_path, counts, "sam_lora64_lr3e-3", [0.9, 0.9, 0.9], 2.0, 3.0)
    (tmp_path / "counts.json").write_text(json.dumps(counts))
    bases = {base: {"dclm_heldout": 3.0, "starcoder_val": 3.0} for base in ("sam", "adamw")}

    runs = stableRuns(tmp_path / "counts.json", tmp_path, bases)
    assert ("adamw", "3e-3") not in runs
    # 3e-3 has no stable AdamW run, so only 2e-3 gets a row: SAM 1.5 intruders and forgetting 0.2 (seed means), one decimal so the count matches its ratio
    assert settingRows("60M", "10M", runs) == ["| 60M | 10M | 2e-3 | 1 | 1.5 / 3.0 | 0.50 | +0.200 / +0.400 | +0.200 |"]


def curvatureRun(halfDHd, gradientTerm, measuredForgetting): # one run summary as scripts/curvatureAlongUpdate.py writes it
    return {"measuredForgetting": measuredForgetting, "wholeUpdate": {"halfDHd": halfDHd, "gradientTerm": gradientTerm}}


def test_estimate_table_pairs_each_repaired_run_with_its_original_run():
    original = {"adamw_lora64_lr2e-3": curvatureRun(1.28, -0.64, 0.43),
                "sam_lora64_lr1e-2": curvatureRun(0.9, -0.5, 0.3),
                "sam_lora64_lr2e-3": curvatureRun(0.82, -0.50, 0.33),
                "sam_lora64_lr5e-4": curvatureRun(0.3, -0.4, 0.0)}  # original only: no repaired run, so no row
    repaired = {"adamw_lora64_lr2e-3": curvatureRun(1.14, 0.004, 0.74),
                "sam_lora64_lr1e-2": curvatureRun(1.0, 0.0, 0.9),
                "sam_lora64_lr2e-3": curvatureRun(0.74, 0.044, 0.61)}

    # SAM before AdamW, and 2e-3 before 1e-2 (rates compare as numbers, not text)
    assert estimateRows(original, repaired) == [
        "| SAM | LoRA Rank 64 | 2e-3 | +0.820 | -0.500 | +0.330 | +0.740 | +0.044 | +0.610 |",
        "| SAM | LoRA Rank 64 | 1e-2 | +0.900 | -0.500 | +0.300 | +1.000 | +0.000 | +0.900 |",
        "| AdamW | LoRA Rank 64 | 2e-3 | +1.280 | -0.640 | +0.430 | +1.140 | +0.004 | +0.740 |"]


def test_estimate_table_refuses_a_repaired_run_without_an_original():
    repaired = {"sam_lora64_lr2e-3": curvatureRun(0.74, 0.044, 0.61)}

    with pytest.raises(AssertionError, match="no original-checkpoint curvature"):
        estimateRows({}, repaired)


def klSetting(base, method, lr, kl, forgetting, fineTuneLoss=2.0): # one seed-averaged run as scripts/analyzeOutputKl.py writes it
    return {"base": base, "method": method, "lr": lr, "starcoderKl": kl, "forgetting": forgetting, "fineTuneLoss": fineTuneLoss}


def test_kl_figure_keeps_dclm_only_runs_apart_and_sorts_each_curve_by_kl():
    analysis = {"settingsAveraged": [klSetting("sam", "full", 3e-4, 1.7, 0.09), klSetting("sam", "full", 1e-5, 0.6, -0.18),
                                     klSetting("adamw", "LoRA r64", 2e-3, 1.1, 0.18)],
                "controls": [{"base": "sam", "starcoderKl": 0.3, "forgetting": -0.31}]}
    baseLosses = {"sam": 3.0, "adamw": 3.0}

    assert finetuningCurves(analysis, baseLosses) == {("sam", "full"): [(0.6, -0.18), (1.7, 0.09)],
                                                      ("adamw", "LoRA r64"): [(1.1, 0.18)]}
    assert dclmOnlyPoints(analysis) == {"sam": [(0.3, -0.31)]}


def test_kl_figure_refuses_a_diverged_run():
    analysis = {"settingsAveraged": [klSetting("adamw", "LoRA r64", 3e-3, 2.5, 1.0, fineTuneLoss=6.0)], "controls": []}

    with pytest.raises(AssertionError, match="diverged run"):
        finetuningCurves(analysis, {"sam": 3.0, "adamw": 3.0})


def fingerprintPair(method, lr, gap, isLossMatched=True, verdict="damage"): # one SAM-vs-AdamW pair as scripts/fingerprintSamVsAdamw.py writes it
    parts = {f"{part}{end}": value for part, value in [("offsetPart", -0.01), ("damagePart", gap + 0.01)]
             for end, value in [("", value), ("Low", value - 0.01), ("High", value + 0.01)]}
    return {"method": method, "lr": lr, "gap": gap, "isLossMatched": isLossMatched, "verdict": verdict, **parts}


def test_fingerprint_table_lists_only_loss_matched_pairs_with_a_real_sam_advantage():
    pairs = [fingerprintPair("full", 3e-4, 0.17), fingerprintPair("LoRA r64", 1e-3, 0.07),
             fingerprintPair("full", 1e-4, 0.015, verdict="mixed"),           # gap too small to judge
             fingerprintPair("full", 8e-4, 0.31, isLossMatched=False, verdict=None)]  # StarCoder losses too far apart

    rows = fingerprintRows({"60M": pairs})

    assert [row.split(" | ")[1:3] for row in rows] == [["LoRA Rank 64", "1e-3"], ["Full Finetuning", "3e-4"]]
    assert "+0.080 [+0.070, +0.090]" in rows[0]


def test_fingerprint_table_refuses_a_judged_pair_without_a_verdict():
    with pytest.raises(AssertionError, match="no verdict"):
        fingerprintRows({"150M": [fingerprintPair("full", 2e-4, 0.07, verdict=None)]})


def test_kl_figure_accepts_an_analysis_without_dclm_only_runs_and_with_ranks_4_and_16():
    analysis = {"settingsAveraged": [klSetting("sam", "LoRA r4", 5e-3, 0.72, 0.30), klSetting("sam", "LoRA r16", 2e-3, 0.90, 0.45)],
                "controls": []}  # the repaired analysis: no DCLM-only runs

    assert set(finetuningCurves(analysis, {"sam": 3.0, "adamw": 3.0})) == {("sam", "LoRA r4"), ("sam", "LoRA r16")}
    assert dclmOnlyPoints(analysis) == {}


def test_kl_figure_refuses_a_method_it_has_no_marker_for():
    analysis = {"settingsAveraged": [klSetting("sam", "LoRA r32", 2e-3, 0.95, 0.4)], "controls": []}

    with pytest.raises(AssertionError, match="no marker"):
        finetuningCurves(analysis, {"sam": 3.0, "adamw": 3.0})
