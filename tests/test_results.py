"""Recompute the saved tables from saved raw outputs with the current code.

These tests need no dataset or GPU. They fail if the evaluation code, the
metric definitions or the saved files change.
"""
import shutil

import numpy as np
import pandas as pd
import pytest

from driveforge import headroom, pilot_report, speed, study
from driveforge.contracts import read_json
from driveforge.results import RESULTS, official_table, verify_checksums


def test_saved_files_intact():
    failures = verify_checksums()
    assert failures.empty, failures.to_string()


def test_stage6_pilot_rescored(tmp_path):
    run = tmp_path / "pilot"
    shutil.copytree(RESULTS / "stage06_pilot", run)
    pilot_report.score_run(run)
    for name in ("summary.csv", "per_class.csv", "per_frame.csv", "per_frame_class.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(run / name), pd.read_csv(RESULTS / "stage06_pilot" / name))


def test_stage6_headline_counts():
    summary = pd.read_csv(RESULTS / "stage06_pilot/summary.csv")
    focus = summary[summary.scope == "cars_and_pedestrians"].set_index("method")
    assert focus.loc["full", ["tp", "fp", "fn"]].tolist() == [150, 42, 10]
    assert focus.loc["random", ["tp", "fp", "fn"]].tolist() == [133, 32, 27]


def test_stage10_tables_from_per_frame_rows():
    folder = RESULTS / "stage08_10_sampling_study"
    saved = pd.read_csv(folder / "comparison.csv", index_col=0)
    for name, column in (("pilot", "Recall"), ("expanded", "Expanded recall")):
        rows = pd.read_csv(folder / f"{name}_per_frame.csv")
        table = study.summarize(rows)
        names = {"full": "Full LiDAR", "uniform": "Uniform random", "learned": "Learned (PointNet++)"}
        for config, label in names.items():
            assert table.loc[config, "recall"] == pytest.approx(saved.loc[label, column], abs=1e-12)
    expanded = pd.read_csv(folder / "expanded_per_frame.csv")
    gain = study.paired_recall_gain(expanded, "T+V")
    assert gain["recall_gain"] == pytest.approx(saved.loc["Combined T+V", "Gain"], abs=1e-12)


def test_stage11_ap_from_match_tables():
    folder = RESULTS / "stage11_headroom"
    pred = pd.read_csv(folder / "evaluation/predictions.csv.gz", keep_default_na=False)
    truth = pd.read_csv(folder / "evaluation/ground_truth_matches.csv.gz")
    ap = headroom.seed_mean_ap(pred, truth)
    saved = pd.read_csv(folder / "ap.csv")
    # Exact with pandas 3.1; pandas 2.2 (Colab) sums the seed means differently and
    # can differ in the last bit, so allow rtol=1e-12 (approved by Adi 2026-12-05).
    pd.testing.assert_frame_equal(ap[["config", "label", "threshold", "ap", "seeds"]],
                                  saved[["config", "label", "threshold", "ap", "seeds"]],
                                  check_exact=False, rtol=1e-12, atol=0)
    assert truth[truth.method == "full"].token.nunique() == 158


def test_official_scores():
    table = official_table()
    saved = read_json(RESULTS / "official_mini_val/official.json")
    for method, record in saved.items():
        name = method.split("__s")[0]
        assert table.loc[name, "mAP"] == record["mAP"] and table.loc[name, "NDS"] == record["NDS"]
    assert round(table.loc["full", "mAP"], 3) == 0.513 and round(table.loc["T+V 0.25m", "mAP"], 3) == 0.475
    assert round(table.loc["full", "NDS"], 3) == 0.543 and round(table.loc["T+V 0.25m", "NDS"], 3) == 0.526


def test_stage12_latency_tables():
    folder = RESULTS / "stage12_latency"
    frames = read_json(folder / "latency_frames.json")
    assert len(frames) == 81
    assert all(f["indices_identical"] and f["matches_saved_selection"] and f["selected_predictions_match_saved"]
               for f in frames)
    stages = speed.stage_table(frames)
    saved = pd.read_csv(folder / "pipeline_latency.csv", index_col=0)
    np.testing.assert_allclose(stages.to_numpy(), saved.to_numpy(), rtol=1e-12)
    assert round(saved.loc["Full LiDAR", "end-to-end median ms"], 1) == 185.7
    assert round(saved.loc["CUDA (PyTorch)", "end-to-end median ms"], 1) == 93.0
    assert round(saved.loc["CUDA (PyTorch)", "selector ms"], 1) == 7.2
