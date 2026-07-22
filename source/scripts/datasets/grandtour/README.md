# Grand Tour Dataset Creation

This directory contains the two-stage pipeline for creating the processed Grand Tour dataset,
starting from the raw data on Hugging Face and producing a feature-rich WebDataset ready for
training and evaluation.

```
[Hugging Face Hub]
        │
        │  align.py          (conda: vernata)
        ▼
[Local: raw .tar archives]
        │
        │  to_webdataset_loftup.py   (conda: vernata)
        ▼
[Local: WebDataset shards]
```

### Conda environment requirements

| Stage | Script | Conda env | Key dependencies |
|---|---|---|---|
| 1 | `align.py` | [`vernata`](../../../../install/vernata/README.md) | `zarr`, `huggingface-hub`, `pandas`, `opencv`, `scipy` |
| 2 | `to_webdataset_loftup.py` | [`vernata`](../../../../install/vernata/README.md) | `torch+CUDA`, LoftUp (torch.hub), `huggingface-hub` |

## Two dataset variants

**You need to build at least one version of the dataset:**

| Variant | Output directory | LoftUp features | Used for |
|---|---|---|---|
| **SSL pretraining (with distillation)** | `grandtour_loftup_webdataset` | ✅ Yes | SSL pretraining with LoftUp image feature distillation |
| **SSL pretraining (geometry only)** | `grandtour_webdataset` | ❌ No | SSL pretraining without image feature distillation |

- The **with distillation** variant extracts DINOv2/LoftUp image features as distillation
  targets. This is the more expensive build due to GPU-intensive feature extraction.
- The **geometry only** variant skips LoftUp extraction (`--no_image_features`), producing
  significantly smaller shards that are faster to process and load.

> **Note:** Grand Tour has no semantic labels, so there is no separate downstream
> segmentation variant.

---

## Stage 1: `align.py` — Raw Data Alignment and Packaging

### What it does

For each mission (a timestamped robot recording session), this script:

1. **Downloads** the required sensor data from Hugging Face Hub:
   - `dlio_hesai_points_undistorted.tar` — undistorted Hesai LiDAR point clouds with DLIO poses
   - `livox_points_undistorted.tar` — undistorted Livox LiDAR point clouds
   - `hdr_left.tar`, `hdr_front.tar`, `hdr_right.tar` — HDR camera images
   - All calibration YAML files from `metadata/`
2. **Extracts** the downloaded archives into a temporary local Zarr store.
3. **Synchronizes** all sensor streams (DLIO LiDAR, Livox LiDAR, three cameras) by
   nearest-timestamp matching with a 50 ms tolerance, then drops any timesteps with missing data.
4. **Processes** each synchronized timestep:
   - Aggregates both LiDARs (Hesai + Livox) into a single point cloud in the robot's base frame.
   - Projects the combined 3D cloud onto all three cameras using the calibrated
     intrinsics and extrinsics.
   - Colors each point by sampling the pixel it projects onto (first-valid-camera rule).
   - Computes the per-timestep world pose from the DLIO odometry.
5. **Saves** the following per-timestep files into a staging directory:
   - `pose.npy` — 4×4 world-from-base transformation matrix
   - `points.npy` — (N, 3) point coordinates in the base frame
   - `intensities.npy` — (N,) LiDAR intensity values
   - `colors.npy` — (N, 3) RGB colors sampled from the camera images
   - `projections.npy` — (num_cameras, N, 3) projection validity and (u, v) pixel coordinates
   - `{idx}_{camera_name}.jpeg` — copies of the corresponding camera images
6. **Packs** all timestep directories for the mission into a single `.tar` archive and
   removes the intermediate staging directory.

### Default command

```bash
conda activate vernata

export GRT_INT_OUTPUT_DIR=/path/to/grandtour_data

# Download and process all missions
python align.py \
    --repo_id leggedrobotics/grandtour_dataset \
    --local_save_dir "$GRT_INT_OUTPUT_DIR" \
    --missions all \
    --num_workers 6 \
    --max_download_workers 2

# Quick test: download and process only the first mission
python align.py \
    --repo_id leggedrobotics/grandtour_dataset \
    --local_save_dir "$GRT_INT_OUTPUT_DIR" \
    --missions all \
    --num_workers 1 \
    --max_download_workers 2 \
    --partial
```

### Arguments

| Argument | Default | Description |
|---|---|---|
| `--repo_id` | `leggedrobotics/grandtour_dataset` | Hugging Face dataset repository ID. |
| `--local_save_dir` | *(required)* | Root directory for all downloaded and processed data. Raw Hugging Face files are cached in `<dir>/huggingface/`, temporary extraction in `<dir>/zarr/`, and final archives in `<dir>/grandtour_original/`. |
| `--missions` | *(required)* | Space-separated list of mission IDs (e.g., `2024-11-02-17-18-32`). Pass `all` to automatically detect and process every mission in the repository. |
| `--num_workers` | `min(4, cpu_count)` | Number of parallel worker processes (one mission per worker). |
| `--max_download_workers` | `8` | Number of concurrent download threads per worker process. |
| `--partial` | `False` | If set, download and process only the first mission. Useful for testing the pipeline end-to-end. |

### Output

One `.tar` file per mission is written to `<local_save_dir>/grandtour_original/`:
```
grandtour_original/
  2024-11-02-17-18-32.tar
  2024-11-03-07-52-45.tar
  ...
```

Each archive contains per-timestep directories:
```
2024-11-02-17-18-32/
  1730564312000000000/
    pose.npy
    points.npy
    intensities.npy
    colors.npy
    projections.npy
    0_hdr_front.jpeg
    1_hdr_left.jpeg
    2_hdr_right.jpeg
  1730564312100000000/
    ...
```

These archives are used directly by Stage 2 via `--source_local_dir`.

---

## Stage 2: `to_webdataset_loftup.py` — Feature Extraction and WebDataset Creation

### What it does

Reads the per-mission `.tar` archives produced by Stage 1 from local disk, and in a **single streaming
pass** per mission:

1. **Reads split assignments** from `splits.yaml`, which maps each mission ID to `train`, `val`,
   or `test`.
2. **Downloads** the mission `.tar` into a temporary file.
3. **Processes frames in overlapping chunks** (controlled by `--chunk_size_for_normal_estimation`
   and `--overlap`) to improve normal estimation quality at chunk boundaries:
   - All frames in a chunk are transformed into a common **reference frame** (the middle frame
     of the chunk) so that normals are estimated on a spatially coherent combined cloud.
   - **Surface normals** are estimated on the combined (multi-frame) point cloud using Open3D's
     KD-tree hybrid search (radius 0.5 m, max 75 neighbours), then reoriented toward the sensor
     origin and aligned with gravity using a yaw-only leveling correction.
4. **Extracts LoftUp features** for each downsampled point cloud:
   - Camera images are resized to the nearest multiple of the DINOv2 patch size and passed
     through the chosen featurizer (e.g., `dinov2s_reg`) to produce low-resolution patch features.
   - The LoftUp upsampler network maps these to high-resolution per-pixel features at the
     original image size.
   - Features are projected onto 3D points by sampling the feature map at the projected (u, v)
     coordinates. Points visible in multiple cameras use the
     first-camera-wins rule.
5. **Applies windowing and striding** (`--window_size`, `--stride`) to sub-sample which frames
   within each chunk are written to the output (e.g., `window_size=3, stride=15` keeps frames
   0–2, 15–17, 30–32, … of each mission).
6. **Gravity-aligns** each output frame: the point cloud and pose are rotated to remove roll
   and pitch, keeping only the yaw component of the robot's orientation.
7. **Writes WebDataset shards** (`.tar` files capped at `--max_samples_per_tar` samples) into
   `<output_dir>/<split>/`. Each sample contains:
   - `coord.npy` — (N, 3) downsampled, gravity-aligned point coordinates
   - `normal.npy` — (N, 3) estimated surface normals (gravity-aligned)
   - `pose.npy` — 4×4 gravity-aligned world-from-base pose
   - `color.npy` — (M, 3) RGB colors for the subset of points with a camera projection
   - `strength.npy` — (N, 1) normalised LiDAR intensities
   - `has_color_index.npy` — indices into `coord` of the colored points
   - `downsampled_index.npy` — indices into the original (pre-downsample) cloud
   - `context_timestamps.npy` — nanosecond timestamps of all frames in the chunk
   - `point_features.npy` — (M, D) LoftUp feature vectors for the colored points
8. **Writes an index file** (`grandtour_processed_index.txt`) listing every `split/shard/key`
   entry across all splits.
9. **Creates a success marker** (`.{mission_name}.success`) so that already-processed missions
   are skipped on re-runs.

### Default commands

**SSL pretraining with distillation** (LoftUp image features required):

```bash
conda activate vernata

export GRT_WEBDATASET_INPUT_DIR=${GRT_INT_OUTPUT_DIR}/grandtour_original
export GRT_WEBDATASET_OUTPUT_DIR=${GRT_INT_OUTPUT_DIR}/grandtour_loftup_webdataset

python to_webdataset_loftup.py \
    --source_local_dir "$GRT_WEBDATASET_INPUT_DIR" \
    --split_yaml_path "splits.yaml" \
    --output_dir "$GRT_WEBDATASET_OUTPUT_DIR" \
    --num_workers 1 \
    --grid_size 0.1 \
    --chunk_size_for_normal_estimation 10 \
    --overlap 0 \
    --max_samples_per_tar 99 \
    --window_size 3 \
    --stride 15 \
    --featurizer_class "dinov2s_reg" \
    --verbose
```

**SSL pretraining without distillation** (geometry only):

Skips LoftUp feature extraction — significantly faster processing, smaller shards,
and faster data loading.

```bash
conda activate vernata

python to_webdataset_loftup.py \
    --source_local_dir "$GRT_WEBDATASET_INPUT_DIR" \
    --split_yaml_path "splits.yaml" \
    --output_dir "${GRT_INT_OUTPUT_DIR}/grandtour_webdataset" \
    --num_workers 8 \
    --grid_size 0.1 \
    --chunk_size_for_normal_estimation 10 \
    --overlap 0 \
    --max_samples_per_tar 99 \
    --window_size 3 \
    --stride 15 \
    --no_image_features \
    --verbose
```

### Arguments

| Argument | Default | Description |
|---|---|---|
| `--source_local_dir` | *(required)* | Local directory containing the Stage 1 `.tar` archives. |
| `--split_yaml_path` | `splits.yaml` | Path to the YAML file that maps mission IDs to `train`/`val`/`test`. |
| `--output_dir` | *(required)* | Local directory for output WebDataset shards and the index file. Sub-directories `train/`, `val/`, `test/` are created automatically. |
| `--index_file` | `grandtour_processed_index.txt` | Filename for the final index listing all processed frame keys. |
| `--num_workers` | *(required)* | Number of parallel worker processes (one mission per worker). Set to `1` when GPU memory is limited. |
| `--grid_size` | *(required)* | Voxel size (metres) for point cloud downsampling. `0.1` = 10 cm voxels. |
| `--chunk_size_for_normal_estimation` | *(required)* | Number of consecutive frames aggregated into one chunk for joint normal estimation. Larger values give smoother normals at the cost of memory. |
| `--overlap` | *(required)* | Number of frames shared between consecutive chunks (must be < `chunk_size_for_normal_estimation`). `0` = no overlap. |
| `--combine_timestamps` | `False` | If set, the entire chunk is merged into a single output sample (keyed by the middle frame). Otherwise each frame is saved individually (subject to windowing). |
| `--max_samples_per_tar` | *(required)* | Maximum number of samples written into a single output `.tar` shard before opening a new one. |
| `--window_size` | `1` | Number of consecutive frames kept within each stride period. Together with `--stride`, implements periodic subsampling: frames whose position within each stride period is `< window_size` are kept. |
| `--stride` | `1` | Period (in frames) of the sliding window. E.g., `stride=15, window_size=3` keeps 3 out of every 15 frames. |
| `--featurizer_class` | `dinov2s_reg` | DINOv2 backbone variant to use with LoftUp. Choices: `dinov2s`, `dinov2b`, `dinov2s_reg`, `dinov2b_reg`. |
| `--no_image_features` | `False` | Skip LoftUp feature extraction entirely (useful for testing the geometry pipeline). |
| `--verbose` | `False` | Enable INFO-level logging. Without this flag only warnings and errors are shown. |
| `--debug` | `False` | Run in single-process mode (no `ProcessPoolExecutor`) and load models in the main process. Useful for step-through debugging. |

### Output structure

```
<output_dir>/
  train/
    2024-10-01-11-29-55_1727774995000000000.tar
    2024-10-01-11-29-55_1727775094000000000.tar
    ...
    .2024-10-01-11-29-55.success          ← marker; mission is skipped on re-run
  val/
    ...
  test/
    ...
  grandtour_processed_index.txt           ← lists all "split/shard.tar/timestamp" entries
```

### `splits.yaml` format

```yaml
mission_to_split:
  2024-11-02-17-18-32: test
  2024-11-03-07-52-45: train
  ...

split_to_missions:
  train:
    - 2024-11-03-07-52-45
    ...
```

---

## Full end-to-end examples

### SSL pretraining with distillation (with LoftUp features)

```bash
export GRT_ROOT_FOLDER=/path/to/grandtour_data

# ── Stage 1: download from Hugging Face and align ──────────────────────────────
conda activate vernata

python align.py \
    --repo_id leggedrobotics/grand_tour_dataset \
    --local_save_dir "$GRT_ROOT_FOLDER" \
    --missions all \
    --num_workers 6 \
    --max_download_workers 2

# ── Stage 2: extract LoftUp features and create WebDataset ───────────────────
conda activate vernata

python to_webdataset_loftup.py \
    --source_local_dir "$GRT_ROOT_FOLDER/grandtour_original" \
    --split_yaml_path "splits.yaml" \
    --output_dir "$GRT_ROOT_FOLDER/grandtour_loftup_webdataset" \
    --num_workers 1 \
    --grid_size 0.1 \
    --chunk_size_for_normal_estimation 10 \
    --overlap 0 \
    --max_samples_per_tar 99 \
    --window_size 3 \
    --stride 15 \
    --featurizer_class "dinov2s_reg" \
    --verbose
```

### SSL pretraining without distillation (geometry only)

```bash
export GRT_ROOT_FOLDER=/path/to/grandtour_data

# ── Stage 1 is identical (skip if already done) ──────────────────────────────

# ── Stage 2: create WebDataset without LoftUp features ───────────────────────
conda activate vernata

python to_webdataset_loftup.py \
    --source_local_dir "$GRT_ROOT_FOLDER/grandtour_original" \
    --split_yaml_path "splits.yaml" \
    --output_dir "$GRT_ROOT_FOLDER/grandtour_webdataset" \
    --num_workers 8 \
    --grid_size 0.1 \
    --chunk_size_for_normal_estimation 10 \
    --overlap 0 \
    --max_samples_per_tar 99 \
    --window_size 3 \
    --stride 15 \
    --no_image_features \
    --verbose
```
