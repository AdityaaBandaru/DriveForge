# DriveForge

DriveForge asks how much of a multi-sweep LiDAR cloud a 3D object detector
actually needs. It keeps 25% of the points of a ten-sweep nuScenes-mini cloud,
feeds them to a frozen, publicly released CenterPoint model, and measures how
much detection accuracy and latency change compared with the full cloud.

This repository is V1 of an undergraduate research project. It contains the
source, the tests, the Colab notebook and the saved results of every
experiment reported below.

## Research question

At a fixed budget of `round(0.25 N)` points, which points should be kept so a
detector that was trained on full clouds loses as little accuracy as possible,
and does the smaller input make the whole pipeline faster?

The detector is not retrained or fine-tuned. Only its input changes.

## Setup

* **Data.** nuScenes v1.0-mini (10 scenes; mini_train 8, mini_val 2), LIDAR_TOP only.
* **Input.** Each keyframe is merged with up to nine older sweeps (ten sweeps,
  about 0.5 s) in the current sweep's LiDAR frame, as CenterPoint's own
  `LoadPointsFromMultiSweeps` does. Each row has five features: x, y, z,
  intensity and `time_lag`, the age of its sweep in seconds (0 for the current
  sweep). A merged cloud holds roughly 220,000 to 290,000 points.
* **Budget.** Exactly `round(0.25 N)` unique rows (Python round-half-to-even),
  all five features unchanged, in their original order.
* **Detector.** CenterPoint, 0.075 m voxels, SECOND + SECFPN, circle NMS, the
  public MMDetection3D checkpoint (SHA-256 `04cb3a3b…`) at commit `fe25f7a5`.
  It runs in its own pinned Python 3.10 environment (`requirements-detector.txt`).
* **Scene split caveat.** The checkpoint was trained on the full nuScenes train
  split, which contains six of the eight mini_train scenes. Only scene-0103,
  scene-0553, scene-0796 and scene-0916 are unseen by the detector, so held-out
  results use those four scenes and tuning uses the other six.

## Sampling methods

All rule-based samplers share one mechanism (`driveforge/sampling.py`): each
point draws a random key `log(u) / w` and the largest keys are kept, which is
weighted sampling without replacement. Optional components reorder the ranking.

| Method | Rule | Where |
|---|---|---|
| Uniform random | Seeded sample without replacement; the baseline | `contracts.random_indices` |
| Keyframe-first | Every current-sweep point before any older point, random fill | `SamplerConfig(keyframe_first=True)` |
| Time-weighted | Weight `w = exp(-λ · time_lag)`, λ = 2, 5 or 10 | `time_decay` |
| Voxel-aware | One random point per occupied voxel first, then random fill | `voxel_m` |
| Distance-stratified | Budget split over 0–20, 20–40, 40 m+ in proportion to their points | `distance_bands` |
| Recent sweeps | Whole sweeps from newest backwards | `recent_sweeps` |
| Keyframe + voxel (T+V) | Current-sweep voxel representatives, other current-sweep points, older representatives, the rest | `keyframe_first` + `voxel_m` |
| Detector-voxel coverage | One point per occupied CenterPoint voxel first | `coverage_first`, `detector_range` |
| PointNet++ learned | Highest scores of a small PointNet++-style scorer trained on mini_train | `selector.py`, `train.py` |
| Hybrid learned-geometric | Learned rank plus voxel sparsity inside distance bands | `hybrid.py` |
| Ground-truth oracle | Points inside annotated boxes (+1 m) first. **Uses labels; not deployable** | `oracle=True` |

Every configuration used in the experiments is listed in `configs/sampling.yaml`.

## The selected algorithm: keyframe-first + 0.25 m voxel coverage

The default pipeline (`driveforge/config.py`) uses T+V with 0.25 m voxels on a
grid anchored at CenterPoint's range corner (-54, -54, -5 m), seed 42:

1. every occupied 0.25 m voxel of the current sweep keeps one random point;
2. the remaining current-sweep points come next;
3. then one random point per occupied voxel of the older sweeps;
4. the budget is filled from the remaining older points at random.

**Why recency.** Older sweeps are motion-compensated only for the ego vehicle,
so moving objects appear smeared along their path. The current sweep shows them
where the annotation is. It is only 12–16% of the merged cloud, so it always
fits in the budget.

**Why voxel coverage.** Uniform sampling copies the cloud's density, spending
most of the budget on dense nearby surfaces. One point per voxel moves points
to sparse, distant regions where a single return can decide whether an object is
detected at all.

## CPU and CUDA implementations

`sampling.select_points` is the reference: two full `np.lexsort` calls over the
whole cloud, about 139 ms per frame. `fast_sampling.py` returns the same rows:

* **NumPy** (`select_points_fast`): one integer sort by voxel with a segmented
  maximum of the keys, then the four tiers filled in order with a partial
  selection only in the tier that crosses the budget. About 20 ms.
* **CUDA** (`TorchSelector`): the same ordering with PyTorch stable sorts on the
  GPU. Keys are still drawn with NumPy from the same seed, so the random stream
  is unchanged. About 7.2 ms including host staging and copies.

Ties are broken exactly as the stable lexsort breaks them, and the tests check
equality row for row (including heavy-tie and boundary cases). On the 81
mini_val frames all three implementations returned identical indices, and
CenterPoint's predictions on them were bit-identical to the saved run.

```python
from driveforge.config import default_selector, reduce_cloud

select = default_selector()          # CUDA if available, else fast NumPy
reduced = reduce_cloud(points, select=select)   # points: float32 [N, 5]
```

## Results

All numbers are read from `results/` (see `results/README.md`); none are
re-typed estimates. Protocols are not mixed.

**Official nuScenes devkit, all ten classes, all 81 mini_val samples, seed 42**
(`results/official_mini_val`):

| Input | Points | mAP | NDS |
|---|---:|---:|---:|
| Full LiDAR | 100% | 0.513 | 0.543 |
| Uniform random | 25% | 0.418 | 0.487 |
| T+V 0.5 m | 25% | 0.456 | 0.512 |
| **T+V 0.25 m (DriveForge default)** | **25%** | **0.475** | **0.526** |
| Detector-voxel coverage | 25% | 0.478 | 0.532 |
| Ground-truth oracle (not deployable) | 25% | 0.504 | 0.539 |

These 81 frames come from two scenes and one seed, so differences of a few
thousandths between the reduced inputs are within noise.

**Cars and pedestrians on the 158 held-out frames, nuScenes-style AP at 2 m,
seeds 42–44** (`results/stage11_headroom`):

| Input | AP car | AP pedestrian |
|---|---:|---:|
| Full LiDAR | 0.885 | 0.929 |
| Uniform random | 0.836 | 0.877 |
| T+V 0.5 m | 0.883 | 0.923 |
| T+V 0.25 m | 0.884 | 0.925 |

This AP uses the devkit's matching rule but the project's own ground-truth
filter and frames, so it is not an official score.

**Latency on an NVIDIA A100-SXM4-40GB, 81 mini_val frames, median per frame**
(`results/stage12_latency`):

| Input | Selector | Detector | Selection + packing + detector |
|---|---:|---:|---:|
| Full LiDAR | – | 179.1 ms | 185.7 ms |
| T+V 0.25 m, NumPy reference | 138.8 ms | 80.4 ms | 224.9 ms |
| T+V 0.25 m, fast NumPy | 20.0 ms | 80.4 ms | 106.7 ms |
| **T+V 0.25 m, CUDA** | **7.2 ms** | **80.4 ms** | **93.0 ms** |

End to end, the CUDA pipeline is about 2× faster than full input in this
measured setup (one process, clouds already in memory, disk reads excluded).
That is a property of this benchmark, not a claim about a complete driving
stack, where sensor I/O, other models and scheduling also cost time.

Earlier stages are in `results/stage06_pilot` (five-frame pilot) and
`results/stage08_10_sampling_study` (temporal and spatial rules on 5 + 74
mini_val frames: at a fixed 0.30 score threshold, car and pedestrian recall
rose from 84.5% for uniform random to 91.8% for T+V 0.5 m, against 93.0% for
full input, with lower precision). The PointNet++ selector recalled far fewer
objects than uniform random (41% vs 83% on the pilot frames) and is kept only
as a documented baseline.

## Repository layout

```text
configs/            sampling.yaml (every sampler configuration), evaluation.yaml (protocols)
driveforge/         the package
  contracts.py      point-cloud format, budget rule, scene split, pinned detector ids, I/O helpers
  data.py           nuScenes-mini tables and ten-sweep merging
  sampling.py       reference rule-based samplers (SamplerConfig, select_points)
  fast_sampling.py  identical fast NumPy and PyTorch/CUDA selectors
  config.py         YAML loading, DEFAULT_CONFIG, default_selector, reduce_cloud
  hybrid.py         distance-band quotas and the hybrid selector
  selector.py       PointNet++-style scorer; train.py trains and loads it
  voxels.py         NumPy replica of CenterPoint's hard voxelization
  metrics.py        pilot matcher, result records, official devkit wrapper
  evaluation.py     nuScenes-style AP, block bootstrap
  study.py          stages 7-10: selection runs, scoring, summaries
  headroom.py       stage 11: AP tables, voxel audit
  speed.py          stage 12: saved-selection replay and latency tables
  results.py        reading and checksum-checking results/
  figures.py        notebook figures
  audit.py          Full25 scan and checkpoint checks
  detector.py       CenterPoint adapter            (detector environment)
  pilot_detector.py detector worker for every run  (detector environment)
  detector_audit.py voxel replica vs. model check  (detector environment)
  official_eval.py  official devkit scoring        (detector environment)
  latency.py        selector and pipeline timing   (detector environment)
notebooks/DriveForge.ipynb   the Colab notebook
scripts/            prepare_data.py, setup_detector.py, verify_selection.py, selection_digests.py
tests/              unit and regression tests
reference/          Full25 manifest and T+V 0.25 m checksums
starter/selector.pt PointNet++ checkpoint (48 mini_train frames)
results/            saved results with SHA256SUMS
archive/            retired code kept for provenance
```

## Running it

### Tests (any machine, no data, no GPU)

```bash
git clone https://github.com/AdityaaBandaru/DriveForge.git && cd DriveForge
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

The suite checks the samplers' contract (exact budget, unique sorted indices,
five features untouched, seeded determinism), row-for-row equality of the fast
and CUDA selectors with the reference (CUDA cases run only when a GPU is
present), that the YAML configurations equal the ones behind the saved
results, and recomputes the saved stage 6, 10, 11 and 12 tables from the saved
raw outputs.

### The notebook

Open `notebooks/DriveForge.ipynb` in Colab (File → Open notebook → GitHub).
Because the repository is private, the first cell clones it with a GitHub token
read from Colab Secrets:

1. Create a fine-grained token on GitHub with read-only *Contents* access to
   this repository.
2. In Colab, open the key icon (Secrets), add `GITHUB_TOKEN`, and allow
   notebook access.

The token is never printed or written into the notebook. Outside Colab, set
`DRIVEFORGE_SOURCE` to a local checkout instead.

By default the notebook runs on a CPU runtime: it verifies the saved results,
recomputes the tables from saved outputs and draws the figures. Three switches
at the top enable the expensive parts:

* `CHECK_SELECTIONS = True` downloads nuScenes-mini (about 4 GB; CPU is enough)
  and replays the default selectors on the 81 mini_val frames against the saved
  checksums.
* `RUN_DETECTOR = True` (GPU) installs the pinned CenterPoint environment and
  repeats the stage 11 held-out and official runs (about 1.5 h on an A100).
* `RUN_BENCHMARK = True` (GPU) repeats the A100 latency benchmark (about 10 min).

### Reproducing the evaluation without the notebook

```bash
python scripts/prepare_data.py --data ~/nuscenes            # or --archive v1.0-mini.tgz
python scripts/verify_selection.py --data ~/nuscenes --out /tmp/selection-check
python scripts/setup_detector.py --base ~/detector          # Linux x86_64 + NVIDIA GPU
```

The detector-side modules run with the detector interpreter
(`~/detector/env/bin/python -m driveforge.<module>`); the notebook's GPU
section shows the exact calls.

## Known limitations

* nuScenes-mini is small: 81 official evaluation samples from two scenes, and
  158 held-out frames from four. Consecutive keyframes are strongly correlated.
* One public checkpoint and one detector. The ranking of samplers may differ
  for detectors trained on reduced input or with other voxel sizes.
* The official mAP/NDS comparison uses one seed. The three-seed comparison
  covers only cars and pedestrians with nuScenes-style AP.
* Voxel size and the temporal rule were chosen on frames from scenes the
  detector was trained on (12–16 frames).
* Latency was measured on one A100 runtime with clouds in memory. The 2× figure
  is for selection + packing + detector only.
* The CUDA selector still draws its random keys on the host with NumPy (about
  4.7 of its 7.2 ms) so that it matches the reference exactly.

## Future directions

* Evaluate on the full nuScenes validation split with several seeds.
* Use the previous frame's detections, moved by ego motion, as a deployable
  prior for which regions to keep.
* Fine-tune the detector on reduced input and re-check the ranking.
* Generate the random keys on the GPU once exact reproduction of the saved
  selections is no longer required.

## Changes in this version

See `CHANGELOG.md`.
