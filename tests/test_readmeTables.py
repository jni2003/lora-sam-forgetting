# AI generated tests for main tables and figures
"""Checks that the README's generated figure and tables read the right numbers from the result files:
scripts/plotOffsetLocation.py, scripts/makeSeedTable.py and the markdown option of scripts/makeIntruderRemovalTable.py."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.makeSeedTable import seedRuns, tableRow
from scripts.plotOffsetLocation import groupChanges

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
