# Saved results

Every number in the README and the notebook comes from a file in this folder.
The files are copies of the outputs of three Colab runs and were not edited.
`SHA256SUMS` lists their checksums; `driveforge.results.verify_checksums()` (and
the first cell of the notebook's results section) checks them.

Do not pool numbers across folders: they differ in frames, seeds, metric and
hardware. `configs/evaluation.yaml` defines each protocol.

| Folder | Protocol | Frames | Seeds | Metric | Source run |
|---|---|---:|---|---|---|
| `stage06_pilot/` | Original pilot: full, uniform random, PointNet++ learned, hybrid | 5 mini_val | 42 (random) | Pilot matcher (score ≥ 0.30, < 2 m), cars + pedestrians and all ten classes | `pilot-41fcy69_`, A100 |
| `stage08_10_sampling_study/` | Temporal and spatial rules, tuning and ablation | 16 mini_train (tuning), 5 pilot, 74 expanded mini_val | 42–44 (tuning, expanded), 42–46 (pilot) | Pilot matcher, cars + pedestrians | `pilot-34oz_dkp`, Colab GPU (type not recorded in these files) |
| `stage11_headroom/` | Detector-aligned variants, recent sweeps, label oracle, voxel audit | 158 held-out (scene-0103, 0553, 0796, 0916); 12 tuning frames | 42–44 | nuScenes-style AP at 0.5/1/2/4 m, cars + pedestrians | `pilot-41fcy69_`, A100 |
| `official_mini_val/` | Every stage 11 configuration on all of mini_val | 81 mini_val | 42 | Official nuscenes-devkit 1.2.0 mAP, NDS, ten-class AP | `pilot-41fcy69_`, A100 |
| `stage12_latency/` | Reference, fast NumPy and CUDA selectors for T+V 0.25 m; CenterPoint timing | 81 mini_val | 42 | Wall-clock latency; index and prediction checksums | Stage 12 run, A100-SXM4-40GB |

## Contents

* `stage06_pilot/`: `summary.csv`, `per_class.csv`, `per_frame*.csv` from
  `driveforge.pilot_report.score_run`; `selection/<token>.npz` (selected row
  indices and PointNet++ logits) and `predictions/<method>/<token>.npz` (raw
  CenterPoint boxes, scores, labels, detector seconds), so the stage 6 table can
  be re-scored on a CPU; `selection.json`, `ground_truth.json`, `detector.json`
  and `selector_training.json` describe the run.
* `stage08_10_sampling_study/`: per-frame rows of the tuning, pilot and expanded
  runs and the derived tables (`comparison.csv`, `class_and_distance.csv`,
  `ablation_effects.csv`, `comparison.png`). Stages 8–10 were run before stage 11
  and their raw predictions were not exported.
* `stage11_headroom/`: `summary.csv` (AP, ΔAP vs T+V 0.5 m with block-bootstrap
  intervals, operating point, timing), `ap.csv` (AP per configuration, class and
  threshold), `voxel_audit.csv`, `pr_curves.png`; `evaluation/` holds the
  per-prediction and per-object match tables (`predictions.csv.gz`,
  `ground_truth_matches.csv.gz`), the voxel audit tables, ground truth and
  `selection.json` with a SHA-256 of every selected index array; `tuning/`
  holds the detector preprocessing check (`detector_preprocessing.json`: the
  NumPy voxel replica matched CenterPoint's voxel layer on 18 inputs).
* `official_mini_val/`: `official.json` (mAP, NDS, car and pedestrian AP per
  configuration), `devkit/<method>/metrics_summary.json` (the devkit's own
  summary, including all ten per-class APs) and `selection.json` with index
  checksums for the 81 frames. `reference/tv025_baseline.json` holds the T+V
  0.25 m index and prediction checksums taken from this run.
* `stage12_latency/`: `latency_frames.json` (every timed repeat per frame),
  `latency_frames.csv`, `pipeline_latency.csv`, `latency_spread.csv`,
  `latency_config.json` (hardware, versions, repeats), `saved_selection_checks.csv`
  (CPU replay of the saved indices), `latency.log` and `latency.png`.
* `export_manifest.json`: the manifest of the `DriveForge-pilot-41fcy69_.zip`
  export (SHA-256 `2a3f4347ba1a1c413b4f4e51e80446ac852cca616898590d9cd7f56d1f3545f7`),
  which also holds the raw stage 11 CenterPoint predictions, not copied here.

## What is not here

Merged point clouds and the stage 11 index arrays are regenerated from
nuScenes-mini on demand; `selection.json` checksums prove a rerun selected the
same rows. The raw stage 11 CenterPoint outputs stay in the export ZIP above.
