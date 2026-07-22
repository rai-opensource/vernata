# TartanGround Dataset Creation

This directory contains the three-stage pipeline for creating the processed TartanGround dataset,
starting from downloading raw TartanAir data and producing a feature-rich WebDataset ready for
training and evaluation.

```
[TartanAir Hub]  ──(download.py)──►  [Local: raw zips]  ──(prepare_dataset.py)──►  [Local: processed .tar]  ──(to_webdataset_loftup.py)──►  [Local: WebDataset]
  conda: vernata                      conda: vernata                                conda: vernata
```

> **Three scripts, one conda environment.** All scripts run in the [`vernata`](../../../../install/vernata/README.md) environment,
> which includes `faiss-gpu-cu12`, `open3d`, and the full ML stack.
>
> | Stage | Script | Conda env | Key dependencies |
> |---|---|---|---|
> | 1 | `download.py` | [`vernata`](../../../../install/vernata/README.md) | `tartanair` |
> | 2 | `prepare_dataset.py` | [`vernata`](../../../../install/vernata/README.md) | `faiss-gpu-cu12`, `open3d`, `flask`, `scipy`, `opencv`, `torch`, `webdataset` |
> | 3 | `to_webdataset_loftup.py` | [`vernata`](../../../../install/vernata/README.md) | `loftup`, `torch` (CUDA), `webdataset` |

Two split scales are provided:

| File | Train scenes | Val scenes |
|---|---|---|
| `splits.yaml` | 43 | 6 |
| `splits_small.yaml` | 9 | 6 |

## Three dataset variants

**You need to build at least two versions of the dataset:**

| Variant | Output directory | Split config | `--no_image_features` | Used for |
|---|---|---|---|---|
| **SSL pretraining** | `tartanground_loftup_webdataset` | `splits.yaml` (43 train / 6 val) | *(omit — features extracted)* | SSL pretraining with LoftUp image feature distillation |
| **Downstream segmentation** | `tartanground_webdataset_small` | `splits_small.yaml` (9 train / 6 val) | ✓ | Linear probing / supervised fine-tuning on the highest-quality scenes |

- The **SSL pretraining** variant extracts DINOv2/LoftUp image features for distillation
  and uses the full 43-scene split.
- The **downstream segmentation** variant uses `splits_small.yaml`, which restricts training
  to the 9 highest-quality scenes for cleaner semantic labels. Image features are not needed.

> **Optional:** When training without image feature distillation you can also create a
> `tartanground_webdataset_large` variant by passing `--no_image_features` with `splits.yaml`.
> This produces significantly smaller shards than the LoftUp variant and is faster to load.

---

## Prerequisites

The TartanGround pipeline depends on the [`tartanairpy`](https://github.com/castacks/tartanairpy)
library, which is included as a **git submodule**. You must initialise it before running
Stage 1 or Stage 2:

```bash
git submodule update --init --recursive source/third_party/tartanairpy
```

---

## Stage 1: `download.py` — Raw Data Download

### What it does

Downloads the required raw data files for every scene in `splits.yaml` (union of train + val)
from the TartanAir dataset server using the `tartanairpy` library's built-in multi-threaded
downloader.

- Downloads robots `omni` and `anymal` for each scene.
- Downloads trajectories `P0000` through `P{num_trajectories-1}` (e.g., `P0000`–`P0005` for
  `--num_trajectories 6`).
- Downloads modalities: `meta`, `sem_pcd`, `seg_labels`, `image`, `depth`.
- Downloads all 6 camera views: `lcam_front`, `lcam_back`, `lcam_left`, `lcam_right`,
  `lcam_top`, `lcam_bottom`.
- Files are downloaded as `.zip` archives without automatic extraction (`unzip=False`).
- Pass `--partial` to download only `House / P0000` for a quick smoke test.

### Default command

```bash
conda activate vernata

export TTG_OUTPUT_FOLDER=/path/to/tartanground
export DOWNLOAD_OUTPUT_FOLDER=${TTG_OUTPUT_FOLDER}/tartanground_original

python download.py \
    --output_folder "$DOWNLOAD_OUTPUT_FOLDER" \
    --num_workers 8 \
    --num_trajectories 6
```

### Arguments

| Argument | Default | Description |
|---|---|---|
| `--output_folder` | *(required)* | Local directory where all downloaded zip archives are saved. |
| `--num_workers` | *(required)* | Number of parallel download threads. |
| `--num_trajectories` | *(required)* | Number of trajectories to download per scene, starting from `P0000`. |
| `--partial` | `False` | If set, downloads only `House / P0000` for a quick test. |

---

## Stage 2: `prepare_dataset.py` — Point Cloud Processing and Packaging

### What it does

Reads the raw zip archives downloaded in Stage 1 and converts them into a cleaned,
processed dataset of per-trajectory `.tar` archives. Operates in two phases:

**Phase 1 — Scene PCD preparation** (parallel, one worker per scene):
- Extracts the scene-level semantic point cloud (`.pcd`) from the raw zip.
- Estimates surface normals using Open3D (radius 0.1 m, max 30 neighbours)
- Caches downsampled semantic point clouds to `<output_dir>/cache/<scene>_sem.pcd`.
- Builds a Faiss `IndexIVFFlat` (L2) index over the scene PCD and caches it to
  `<output_dir>/cache/<scene>_sem_flatl2.faiss`. The number of centroids is chosen
  dynamically based on point count.

**Phase 2 — Trajectory processing** (parallel, one worker per trajectory):
- Discovers all complete scene/vehicle/trajectory combinations by verifying all required
  zip files are present.
- For each trajectory:
  1. **Stages** all required zips (metadata, images, depth) into a temporary directory.
  2. **Extracts** the zips and removes the originals.
  3. **Processes** each timestep:
     - **Simulates LiDAR** by generating ray directions on a spherical grid
       and projects those rays onto the 6 camera images via the pinhole model to
       obtain (u, v) pixel correspondences. This projection is computed once and
       reused for every timestep.
     - Samples depth and RGB at the projected pixels, then unprojects back to 3D
       using the per-camera depth maps and intrinsics.
     - Transforms points into the robot base frame using fixed camera extrinsics.
     - Looks up per-point semantic labels and normals from the cached scene PCD via
       the Faiss index.
     - Saves `pose.npy`, `coord.npy`, `color.npy`, `normal.npy`, `segment.npy`,
       per-camera `.png` images, `projections.npy`, and `seg_label_map.json`.
  4. **Packages** all timesteps for the trajectory into a single `.tar` archive.
- Cleans up all temporary extraction directories on completion.
- Output archives are written to `<output_dir>/tartanground_processed/`.

> **⏱ Expect long runtimes.** Phase 1 (scene PCD caching) involves loading large
> point clouds, estimating normals, and building Faiss indices — this can take
> significant time per scene. Phase 2 processes every timestep of every trajectory,
> so total wall-clock time scales with the number of scenes and trajectories.

### Default command

```bash
conda activate vernata

export PREP_LOCAL_DATA_ROOT=$DOWNLOAD_OUTPUT_FOLDER
export PREP_OUTPUT_DIR=${TTG_OUTPUT_FOLDER}/tartanground_processed

python prepare_dataset.py \
    --local_data_root "$PREP_LOCAL_DATA_ROOT" \
    --output_dir "$PREP_OUTPUT_DIR" \
    --missions all \
    --num_pcd_workers 8 \
    --num_workers 8
```

### Arguments

| Argument | Default | Description |
|---|---|---|
| `--local_data_root` | *(required)* | Local root directory containing the downloaded zip archives from Stage 1. |
| `--output_dir` | *(required)* | Local output directory. Processed archives go into `<output_dir>/tartanground_processed/`, caches into `<output_dir>/cache/`, and temporaries into `<output_dir>/temp/`. |
| `--missions` | *(required)* | Space-separated list of missions in `Scene_vehicle_trajectory` format (e.g., `House_omni_P0000`). Pass `all` to auto-discover all complete trajectories. |
| `--num_pcd_workers` | `min(4, cpu_count)` | Number of parallel processes for Phase 1 (scene PCD preparation). |
| `--num_workers` | `min(4, cpu_count)` | Number of parallel processes for Phase 2 (trajectory processing). |
| `--debug` | `False` | Run Phase 2 in single-threaded mode for easier debugging. |
| `--log_level` | `INFO` | Logging verbosity. Choices: `DEBUG`, `INFO`, `WARNING`, `ERROR`. |

### Output structure

```
<output_dir>/
  tartanground_processed/
    House_omni_P0000.tar
    House_omni_P0001.tar
    House_diff_P0000.tar
    ...
  cache/
    House_sem.pcd
    House_sem_flatl2.faiss
    ...
  temp/                        ← cleaned up on completion
```

Each `.tar` archive contains per-timestep directories alongside shared metadata:
```
House_omni_P0000/
  seg_label_map.json
  projections.npy
  000000/
    pose.npy
    coord.npy
    color.npy
    normal.npy
    segment.npy
    lcam_front.png
    lcam_right.png
    lcam_back.png
    lcam_left.png
    lcam_top.png
    lcam_bottom.png
  000001/
    ...
```

---

## Stage 3: `to_webdataset_loftup.py` — Feature Extraction and WebDataset Creation

### What it does

Reads the per-trajectory `.tar` archives from Stage 2, extracts LoftUp DINOv2 features, and
writes a final WebDataset with train/val split sub-directories:

1. **Reads** `splits.yaml` (or the path passed via `--split_yaml_path`) to map scene names
   to `train` / `val`, and creates the corresponding output sub-directories.
2. **Skips** already-processed missions (checks for any `{mission_id}_*.tar` in the output
   split directory), unless `--overwrite` is set.
3. **Applies windowing and striding** (`--window_size`, `--stride`) to sub-sample timesteps:
   timestep `t` is kept if `(t % stride) < window_size`.
4. **Filters** each frame's point cloud to the bounding box
   `[min_bound, max_bound]` (default ±50 m XY, ±10 m Z).
5. **Extracts LoftUp features** per frame:
   - All 6 camera images (`lcam_front`, `lcam_right`, `lcam_back`, `lcam_left`, `lcam_top`,
     `lcam_bottom`) are resized to the nearest multiple of the DINOv2 patch size and processed
     in a single batched forward pass through the featurizer and LoftUp upsampler.
   - High-resolution per-pixel features are projected onto 3D points at the stored (u, v) projection coordinates.
   - Camera priority on overlap: `lcam_front` > `lcam_right` > `lcam_back` > `lcam_left` >
     `lcam_top` > `lcam_bottom` (earlier cameras overwrite via reverse-iteration).
6. **Writes WebDataset shards** (`.tar` capped at `--max_samples_per_tar` samples) into
   `<output_dir>/<split>/`. Each sample contains:
   - `coord.npy` — (N, 3) filtered point coordinates
   - `color.npy` — (N, 3) RGB colors
   - `normal.npy` — (N, 3) surface normals
   - `segment.npy` — (N,) semantic segmentation labels
   - `pose.npy` — 4×4 world-from-base transformation matrix
   - `point_features.npy` — (N, D) LoftUp feature vectors
   - `seg_label_map.json` — mapping from label index to class name
7. **Writes an index file** (`tartanground_processed_index.txt`) listing every
   `split/shard.tar/timestep` entry. On resume (without `--overwrite`), existing index
   entries are merged with new results.

### Default commands

**SSL pretraining** (LoftUp image features required):

```bash
conda activate vernata

export WEBDATASET_INPUT_DIR=$PREP_OUTPUT_DIR/tartanground_processed
export WEBDATASET_OUTPUT_DIR=${TTG_OUTPUT_FOLDER}/tartanground_loftup_webdataset

python to_webdataset_loftup.py \
    --input_dir $WEBDATASET_INPUT_DIR \
    --output_dir $WEBDATASET_OUTPUT_DIR \
    --num_workers 2 \
    --max_samples_per_tar 99 \
    --featurizer_class "dinov2s_reg" \
    --split_yaml_path splits.yaml \
    --window_size 3 \
    --stride 15
```

**Downstream segmentation** (geometry only, small split):

Uses only the 9 highest-quality scenes (`splits_small.yaml`) for cleaner semantic labels
during supervised fine-tuning.

```bash
conda activate vernata

python to_webdataset_loftup.py \
    --input_dir $WEBDATASET_INPUT_DIR \
    --output_dir ${TTG_OUTPUT_FOLDER}/tartanground_webdataset_small \
    --num_workers 8 \
    --max_samples_per_tar 99 \
    --split_yaml_path splits_small.yaml \
    --window_size 3 \
    --stride 15 \
    --no_image_features
```

> **Optional: geometry-only large variant.** To create `tartanground_webdataset_large`
> (full 43-scene split without LoftUp features), run the same command with
> `--split_yaml_path splits.yaml` and `--no_image_features`. This is smaller than the
> LoftUp variant and more convenient when training without image feature distillation.

### Arguments

| Argument | Default | Description |
|---|---|---|
| `--input_dir` | *(required)* | Directory containing the processed `.tar` archives from Stage 2. |
| `--output_dir` | *(required)* | Local directory for output WebDataset shards. Sub-directories `train/` and `val/` are created automatically. |
| `--split_yaml_path` | *(required)* | Path to the split YAML file (`splits.yaml` or `splits_small.yaml`). |
| `--index_file` | `tartanground_processed_index.txt` | Filename for the output index listing all processed frame keys. |
| `--num_workers` | `min(4, cpu_count)` | Number of parallel worker processes. Set low (e.g., `2`) when GPU memory is the bottleneck. |
| `--max_samples_per_tar` | `1000` | Maximum number of samples written into a single output `.tar` shard before opening a new one. |
| `--featurizer_class` | `dinov2s_reg` | DINOv2 backbone variant to use with LoftUp. Choices: `dinov2s`, `dinov2b`, `dinov2s_reg`, `dinov2b_reg`. |
| `--no_image_features` | `False` | Skip LoftUp feature extraction (geometry-only output). Use this for downstream fine-tuning datasets (see above). |
| `--window_size` | `1` | Number of consecutive timesteps kept within each stride period. |
| `--stride` | `1` | Period (in timesteps) of the sliding window. E.g., `stride=15, window_size=3` keeps timesteps 0–2, 15–17, 30–32, … |
| `--min_bound` | `(-50, -50, -10)` | XYZ lower bound for point cloud cropping. |
| `--max_bound` | `(50, 50, 10)` | XYZ upper bound for point cloud cropping. |
| `--overwrite` | `False` | If set, reprocess and overwrite existing output shards. |

### Output structure

```
<output_dir>/
  train/
    House_omni_P0000_000000.tar
    House_omni_P0000_000099.tar
    ...
  val/
    ...
  tartanground_processed_index.txt    ← lists all "split/shard.tar/timestep" entries
```

---

## Full end-to-end examples

### SSL pretraining (with LoftUp features)

```bash
export TTG_ROOT_FOLDER=/path/to/tartanground_data

# ── Stage 1: download raw data from TartanAir ─────────────────────────────────
conda activate vernata

python download.py \
    --output_folder "$TTG_ROOT_FOLDER"/tartanground_original \
    --num_workers 8 \
    --num_trajectories 5

# ── Stage 2: process point clouds and package trajectories ────────────────────
conda activate vernata

python prepare_dataset.py \
    --local_data_root "$TTG_ROOT_FOLDER"/tartanground_original \
    --output_dir "$TTG_ROOT_FOLDER" \
    --missions all \
    --num_pcd_workers 8 \
    --num_workers 8

# ── Stage 3: extract LoftUp features and create WebDataset ───────────────────
conda activate vernata

python to_webdataset_loftup.py \
    --input_dir "$TTG_ROOT_FOLDER"/tartanground_processed \
    --output_dir "$TTG_ROOT_FOLDER"/tartanground_loftup_webdataset \
    --num_workers 2 \
    --max_samples_per_tar 99 \
    --featurizer_class "dinov2s_reg" \
    --split_yaml_path splits.yaml \
    --window_size 3 \
    --stride 15
```

### Downstream segmentation (geometry only, small split)

```bash
export TTG_ROOT_FOLDER=/path/to/tartanground_data

# ── Stages 1 & 2 are identical (skip if already done) ────────────────────────

# ── Stage 3: create WebDataset with small split ──────────────────────────────
conda activate vernata

python to_webdataset_loftup.py \
    --input_dir "$TTG_ROOT_FOLDER"/tartanground_processed \
    --output_dir "$TTG_ROOT_FOLDER"/tartanground_webdataset_small \
    --num_workers 8 \
    --max_samples_per_tar 99 \
    --split_yaml_path splits_small.yaml \
    --window_size 3 \
    --stride 15 \
    --no_image_features
```

