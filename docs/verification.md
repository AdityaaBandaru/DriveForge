# Verification of the 1.0.0 cleanup (2026-12-05)

The cleanup was required not to change any selected row, metric or saved
result. These checks were run on the original bundled source (SHA-256
`8fa9ca19…`, the first commit of this repository) and on the cleaned source.
No GPU was used.

## 1. Unit tests

| Source | Result |
|---|---|
| Bundle `8fa9ca19`, Colab-like environment without nuscenes-devkit | 458 passed, 1 skipped |
| Bundle `8fa9ca19`, with nuscenes-devkit 1.2.0 installed | 459 passed |
| Cleaned source, with nuscenes-devkit 1.2.0 installed | 471 passed |
| Cleaned source `9f3806a`, Colab CPU runtime (pandas 2.2, no devkit) | 470 passed, 1 skipped |

The skipped test compares `evaluation.py` with the devkit's own AP code and
needs nuscenes-devkit. No original test was removed or loosened. One new test, the stage 11 AP
recompute, compares with `rtol=1e-12` instead of exactly: pandas 2.2 (Colab)
sums the seed means in a different order from pandas 3.1 and one value
differs in the 16th digit. Adi approved this on 2026-12-05. The 12 new tests are
in `tests/test_config.py` and `tests/test_results.py`. Environment: Python
3.13, NumPy 2.5, SciPy 1.18, pandas 3.1, PyTorch 2.15 (CPU).

## 2. Old and new selectors give identical outputs

`scripts/selection_digests.py` hashes the output of every sampler
configuration of the experiments (single-component, headroom including the
oracle, and both ablation grids; 29 configurations), for seeds 42 and 43, on
14 synthetic clouds from 0 to 250,000 points with and without heavy voxel
duplication. It covers the reference `select_points`, `select_points_fast`,
`TorchSelector` on the CPU, `random_indices`, `ranked_indices`,
`hybrid_select` and `band_quotas`.

    PYTHONPATH=<bundle> python scripts/selection_digests.py old.json
    PYTHONPATH=.        python scripts/selection_digests.py new.json

Result: **1,164 of 1,164 digests identical.**

## 3. Function bodies are unchanged

An AST comparison of every function and method of the bundle with the
cleaned package, ignoring docstrings and formatting:

| Module | Functions | Different |
|---|---:|---|
| contracts, data, sampling, fast_sampling, hybrid, voxels, selector, train, evaluation, study, headroom, pilot_report, pilot_detector, official_eval | 99 | none |
| detector | 4 | `CenterPoint.__init__`: config constant renamed to `DETECTOR_CONFIG` |
| metrics | 6 | `official`: `read_json` imported at module level |
| latency | 6 | `machine`: `os` imported at module level; file closed with `with` |
| detector_audit | 3 | `main`: print split over two lines |
| speed | 4 | `plot_latency` moved to `figures.py` unchanged |
| audit | 5 | `run`, `proxy_counts`, `main` moved to `archive/audit_replay.py` |

The sampler configurations now load from `configs/sampling.yaml`;
`tests/test_config.py` checks that every loaded configuration equals, field by
field and type by type, the literal definition from the bundle.

## 4. Saved results recomputed with the new code

`tests/test_results.py`, on CPU from the files in `results/`:

* all 76 saved result files match `results/SHA256SUMS`, and those checksums
  were matched against the export `DriveForge-pilot-41fcy69_.zip` (60 files)
  and the project's `results/` and `speed/a100_run/` folders (16 files);
* stage 6: `pilot_report.score_run` on the saved selections and predictions
  rewrites `summary.csv`, `per_class.csv`, `per_frame.csv` and
  `per_frame_class.csv` identically (full 150/42/10, random 133/32/27);
* stages 8–10: `study.summarize` and `study.paired_recall_gain` on the saved
  per-frame rows reproduce the saved recall and gain columns;
* stage 11: `headroom.seed_mean_ap` on the saved match tables reproduces
  `ap.csv` exactly (158 frames);
* official: mAP 0.513 / NDS 0.543 (full) and 0.475 / 0.526 (T+V 0.25 m) from
  the devkit summaries;
* stage 12: `speed.stage_table` reproduces `pipeline_latency.csv`
  (185.7 ms full, 93.0 ms CUDA end to end, 7.2 ms CUDA selector) and all 81
  frames record identical indices and bit-identical predictions.

## 5. Real nuScenes-mini frames

Run on 2026-12-05 in Colab on a CPU runtime (no GPU), from a fresh clone of
commit `1d6b290`, with nuScenes-mini downloaded into the runtime:

    python scripts/verify_selection.py --data /content/driveforge-work/nuscenes --out /content/driveforge-work/selection-check

Output:

    reference_matches_saved    81
    fast_cpu_matches_saved     81
    torch_cpu_matches_saved    81
    points_match_saved         81
    All 81 frames match the saved indices (74fbd7aa59668b49)

The merged ten-sweep clouds have the saved point counts, and the reference
NumPy selector, the fast NumPy selector and the PyTorch selector on CPU all
reproduce the index checksums in `reference/tv025_baseline.json` for all 81
official mini_val frames. Those checksums come from the run behind the
official 0.475 mAP / 0.526 NDS and match the CUDA selector's indices recorded
in `results/stage12_latency/latency_frames.json`. The CUDA path was not rerun
here, to avoid spending GPU compute.
