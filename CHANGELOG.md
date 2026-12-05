# Changelog

## 1.0.0 (2026-12-05): repository cleanup

A software-quality release. No sampling algorithm, seed, budget rule, voxel
size, coordinate convention, checkpoint, detector configuration, metric
definition or saved result changed. `docs/verification.md` has the evidence.

### Source
* The code moved out of the Base64 archive embedded in the Colab notebook
  (bundle SHA-256 `8fa9ca19…`) into this repository. The first commit is the
  bundle exactly as it was; the second holds the cleanup, so `git diff` shows
  every change.
* New `configs/sampling.yaml` holds every sampler configuration of the
  experiments and the default pipeline; `configs/evaluation.yaml` documents the
  five evaluation protocols (frames, seeds, metric, result folder).
  `tests/test_config.py` pins both to the values that produced the saved
  results.
* New `driveforge/config.py`: loads the YAML files, defines `DEFAULT_CONFIG`
  (keyframe-first + 0.25 m voxels, detector-grid origin, seed 42) and
  `default_selector()`, which uses the CUDA selector when a GPU is present and
  the identical fast NumPy selector otherwise. `study.SINGLE_COMPONENT`,
  `headroom.CONFIGS` and `latency.CONFIG` now come from it.
* New `driveforge/results.py` (checksum verification and the official
  per-class table) and `driveforge/figures.py` (the notebook figures, which used
  to be inline notebook code; `speed.plot_latency` moved here).
  `study.paired_precision_change` replaces an inline notebook function.
* `audit.py` keeps only `check_training` and `verify_frame`. The replay of
  archived Full25 detections (`run`, `proxy_counts`, `main`) needed files that
  were never shipped and could not run; it is preserved unchanged in
  `archive/audit_replay.py`.
* `contracts.CONFIG` (the CenterPoint config path) is now
  `contracts.DETECTOR_CONFIG`, so it is not confused with sampler configs.
* Unused constants removed: `headroom.T_V`, `headroom.DET_ORIGIN`,
  `headroom.REFERENCE_SCENES`.
* Module and function docstrings added or rewritten to explain the coordinate
  transforms, tie-breaking, the budget rule and which interpreter runs each
  module. PEP 8 blank lines and spacing fixed; `pyflakes` and `pycodestyle`
  (120 columns) are clean. Function bodies are otherwise unchanged: an AST
  comparison finds only three edited functions (an import moved in
  `metrics.official` and `latency.machine`, the renamed constant in
  `CenterPoint.__init__`) besides the split of `detector_audit.main`'s print.

### Tests
* 459 tests before the cleanup (458 passed and 1 skipped where
  nuscenes-devkit is missing, as on Colab's Python); 471 now (470 and 1
  skipped without the devkit). None was removed or weakened.
* New `tests/test_config.py` (configurations, protocols, default selector) and
  `tests/test_results.py` (checksums of every saved result file; stage 6 pilot
  re-scored from saved predictions; stage 10 recall and gain from saved
  per-frame rows; stage 11 AP from saved match tables, to rtol 1e-12 because pandas 2.2 and 3.1
  differ in the last bit; official scores; stage 12
  latency tables).
* New `scripts/selection_digests.py` compares selector and metric outputs of
  two source trees; `scripts/verify_selection.py` replays the default selectors
  on the 81 mini_val frames against the saved checksums.

### Notebook
* `notebooks/DriveForge.ipynb` replaces the 47-cell notebook. It clones the
  private repository with a token from Colab Secrets instead of unpacking a
  Base64 archive, runs on a CPU runtime by default, verifies and reads the saved
  results, and repeats the dataset and GPU experiments only behind explicit
  switches. Debug output, duplicated setup, the repeated detector setup guard
  and inline helper functions are gone.

### Results
* `results/` collects the saved outputs of stages 6, 8–10, 11 and 12 and the
  official devkit summaries with a `SHA256SUMS` file. Every file was copied
  without modification and checked against the original export and project
  files.
