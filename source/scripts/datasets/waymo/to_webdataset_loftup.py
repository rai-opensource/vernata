# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
"""
Processing Script for Waymo Intermediate Dataset to Add LoftUp Features

This script reads the intermediate .tar files produced by 'waymo_to_intermediate.py'
and applies the LoftUp feature extraction logic from the 'grandtour_to_webdataset.py'
script.

It processes each frame, extracts LoftUp features from the 5 camera images,
projects them onto the pre-computed point cloud, and saves a new .tar file
containing all original data *plus* the new 'point_features.npy' file.

--- USAGE ---

# 1. Run the script to process the intermediate data and add features
python waymo_intermediate_to_loftup.py \
    --source_dir "/path/data/data/waymo" \
    --output_dir "/path/data/data/waymo_loftup" \
    --splits training validation \
    --num_workers 16 \
    --featurizer_class "dinov2s_reg" \
    --verbose

# 2. To run without feature extraction (e.g., to test the pipeline)
python waymo_intermediate_to_loftup.py \
    --source_dir "/path/data/data/waymo" \
    --output_dir "/path/data/data/waymo_loftup_no_features" \
    --splits training \
    --num_workers 16 \
    --no_image_features
"""

import gc
import os
import time
import warnings

# IMPORTANT: Set log levels BEFORE importing TensorFlow/Torch to suppress noisy logs
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*torch.meshgrid: in an upcoming release.*")

import argparse
import io
import logging
import multiprocessing as mp
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from typing import Any

# --- PyTorch & DL Imports ---
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import webdataset as wds

# --- LoftUp Imports (Replaced Jafar) ---
from loftup.featurizers import get_featurizer
from loftup.upsamplers import norm
from PIL import Image
from tqdm import tqdm

# --- Waymo Camera Name to Enum Mapping ---
# From waymo_open_dataset.dataset_pb2.CameraName.Name
WAYMO_CAMERA_NAME_TO_ENUM = {
    "UNKNOWN": 0,
    "FRONT": 1,
    "FRONT_LEFT": 2,
    "FRONT_RIGHT": 3,
    "SIDE_LEFT": 4,
    "SIDE_RIGHT": 5,
}

# --- Logger Setup ---
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.WARNING, format="%(asctime)s - %(levelname)s - %(message)s"
)
# Suppress verbose logs from other libraries
logging.getLogger("google.auth").setLevel(logging.ERROR)
logging.getLogger("google.cloud").setLevel(logging.ERROR)
logging.getLogger("PIL").setLevel(logging.WARNING)


# =================================================================================
# Image Transformation (Copied from Grand Tour script)
# =================================================================================
class ResizeToMultiple(object):
    """
    Resizes an image so its height and width are the nearest multiple of a given number.
    This is required for patch-based models like DINOv2.
    """

    def __init__(
        self,
        multiple_of: int,
        load_size: int,
        interpolation=T.InterpolationMode.BILINEAR,
        antialias=True,
    ):
        self.multiple_of = multiple_of
        self.load_size = load_size
        self.interpolation = interpolation
        self.antialias = antialias

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if h < w:
            new_h = self.load_size
            new_w = w * (self.load_size / h)
        else:
            new_w = self.load_size
            new_h = h * (self.load_size / w)

        final_h = int(round(new_h / self.multiple_of) * self.multiple_of)
        final_w = int(round(new_w / self.multiple_of) * self.multiple_of)
        final_h = max(final_h, self.multiple_of)
        final_w = max(final_w, self.multiple_of)

        return T.functional.resize(
            img,
            [final_h, final_w],
            interpolation=self.interpolation,
            antialias=self.antialias,
        )


# =================================================================================
# Feature Extraction and Projection (LoftUp Version)
# =================================================================================
def project_features_to_points(
    points: np.ndarray,
    projections: np.ndarray,
    images: list[Image.Image],
    worker_models: dict[str, Any],
) -> np.ndarray:
    """
    Projects LoftUp features from a list of images onto a single point cloud.
    Handles multiple cameras and batches feature extraction for efficiency.
    """
    num_points = points.shape[0]
    num_images = len(images)
    feature_dim = worker_models["dim"]

    if num_points == 0 or not images:
        return np.empty((0, feature_dim), dtype=np.float32)

    assert (num_images, num_points) == projections.shape[:2], (
        f"Shape mismatch: Projections shape {(num_images, num_points)} "
        f"vs images length {len(images)} and points length {num_points}"
    )

    featurizer = worker_models["featurizer"]
    upsampler = worker_models["upsampler"]
    transform = worker_models["transform"]
    device = worker_models["device"]

    # --- Process each image INDIVIDUALLY (to handle different aspect ratios) ---
    image_dimensions = []
    hr_feats_batch = []  # This will be a LIST of tensors, not a stacked tensor

    with torch.no_grad():
        for img in images:
            image_dimensions.append((img.height, img.width))  # (H, W)

            # Transform the single image, add a batch dim [1, C, H, W], and send to GPU
            img_tensor = transform(img).unsqueeze(0).to(device)

            # Run inference on the single image
            lr_feats = featurizer(img_tensor)
            hr_feats = upsampler(
                lr_feats, img_tensor
            )  # Shape [1, C_feat, H_feat, W_feat]

            # Store the resulting feature map, removing the batch dim
            hr_feats_batch.append(hr_feats[0])

    point_features = np.zeros((num_points, feature_dim), dtype=np.float32)

    # --- Project features from each camera ---
    # We iterate in reverse order so that projections from earlier cameras (e.g., front)
    # overwrite those from later cameras in case of point overlap.
    for cam_idx in reversed(range(len(images))):
        cam_projection = projections[cam_idx]
        feat_map = hr_feats_batch[cam_idx]
        h_orig, w_orig = image_dimensions[cam_idx]

        # Filter for points that have a valid projection onto this camera
        valid_mask = cam_projection[:, 0] > 0
        if not np.any(valid_mask):
            continue

        valid_projections = cam_projection[valid_mask]
        u_coords, v_coords = valid_projections[:, 1], valid_projections[:, 2]

        # Create a grid of (u, v) coordinates for sampling
        grid = torch.from_numpy(np.stack([u_coords, v_coords], axis=1)).to(
            device, torch.float32
        )

        # Normalize coordinates to [-1, 1] for grid_sample
        grid[:, 0] = 2.0 * grid[:, 0] / (w_orig - 1) - 1.0  # u -> x
        grid[:, 1] = 2.0 * grid[:, 1] / (h_orig - 1) - 1.0  # v -> y

        # Reshape for grid_sample: [N, H_out, W_out, 2] -> [1, 1, num_points, 2]
        grid = grid.view(1, 1, -1, 2)
        # Reshape feature map: [C, H, W] -> [1, C, H, W]
        feat_map_batch = feat_map.unsqueeze(0)

        # Sample all features at once
        with torch.no_grad():
            sampled_features = F.grid_sample(
                feat_map_batch,
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )

        # Reshape output and place into the main array
        features_np = (
            sampled_features.squeeze((0, 2))
            .permute(1, 0)
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        point_features[valid_mask] = features_np

    return point_features


# =================================================================================
# Data Loading and Serialization Utilities
# =================================================================================
def serialize_numpy(array: np.ndarray) -> bytes:
    mem_buffer = io.BytesIO()
    np.save(mem_buffer, array)
    return mem_buffer.getvalue()


def transform_waymo_projections(waymo_projections: np.ndarray) -> np.ndarray:
    """
    Converts Waymo (N, 6) projection format to LoftUp's (num_cams, N, 3) format.
    (This function is identical for Jafar and LoftUp)

    Waymo format: [cam_enum, u, v, cam_enum_r2, u_r2, v_r2]
    LoftUp format: (num_cams, N, 3) where [cam_idx, point_idx, (valid, u, v)]

    Args:
        waymo_projections (np.ndarray): Shape (N, 6). We only use the first 3 cols.

    Returns:
        np.ndarray: Shape (5, N, 3) for the 5 Waymo cameras.
    """
    num_points = waymo_projections.shape[0]
    num_cams = 5  # FRONT, FRONT_LEFT, FRONT_RIGHT, SIDE_LEFT, SIDE_RIGHT

    # This is the order of images we will pass to LoftUp
    loftup_camera_order = [
        "FRONT",
        "FRONT_LEFT",
        "FRONT_RIGHT",
        "SIDE_LEFT",
        "SIDE_RIGHT",
    ]

    # Get the corresponding Waymo enum integer for each camera name
    loftup_index_to_waymo_enum = [
        WAYMO_CAMERA_NAME_TO_ENUM[name] for name in loftup_camera_order
    ]

    output_projections = np.zeros((num_cams, num_points, 3), dtype=np.float32)

    # Get the camera and (u, v) coordinates for the *first return*
    waymo_cam_enums = waymo_projections[:, 0].astype(int)
    waymo_uvs = waymo_projections[:, 1:3]

    for loftup_idx in range(num_cams):
        waymo_enum = loftup_index_to_waymo_enum[loftup_idx]

        # Find all points that project onto this specific camera
        points_for_this_cam_mask = waymo_cam_enums == waymo_enum

        # Set the 'valid' flag for these points
        output_projections[loftup_idx, points_for_this_cam_mask, 0] = 1.0
        # Set the (u, v) coordinates
        output_projections[loftup_idx, points_for_this_cam_mask, 1:3] = waymo_uvs[
            points_for_this_cam_mask
        ]

    return output_projections


# =================================================================================
# Worker Initialization and Main Processing Function
# =================================================================================
worker_models = {}


def init_worker(featurizer_class: str, log_level: int = logging.INFO):
    """
    Initializer for each worker process. Loads LoftUp models into the worker's memory.
    """
    # --- Configure logging for this specific worker process ---
    worker_logger = logging.getLogger()
    worker_logger.setLevel(log_level)
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s - PID:%(process)d - %(levelname)s - %(message)s"
    )
    handler.setFormatter(formatter)
    worker_logger.addHandler(handler)

    pid = os.getpid()
    logger.info(f"[{pid}] Initializing worker and loading models...")
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # --- Featurizer (LoftUp) ---
        model, patch_size, dim = get_featurizer(featurizer_class)
        model = model.to(device).eval()

        # --- Upsampler (LoftUp) ---
        torch_hub_name = f"loftup_{featurizer_class}"
        upsampler = torch.hub.load("andrehuang/loftup", torch_hub_name, pretrained=True)
        upsampler = upsampler.to(device).eval()

        # --- Image Transform (LoftUp) ---
        transform = T.Compose(
            [
                ResizeToMultiple(
                    multiple_of=patch_size,
                    load_size=224,
                    interpolation=T.InterpolationMode.BILINEAR,
                    antialias=True,
                ),
                T.ToTensor(),
                norm,
            ]
        )

        worker_models["featurizer"] = model
        worker_models["upsampler"] = upsampler
        worker_models["transform"] = transform
        worker_models["dim"] = dim
        worker_models["device"] = device
        # Note: patch_size is not strictly needed by LoftUp projection logic
        # but good to have if ResizeToMultiple needs it.
        worker_models["patch_size"] = patch_size
        logger.info(f"[{pid}] Models loaded successfully on device '{device}'.")
    except Exception as e:
        logger.error(
            f"[{pid}] FATAL ERROR during worker initialization: {e}\n{traceback.format_exc()}",
        )


def process_segment(
    segment_tar_path: Path,
    output_dir: str,
    no_image_features: bool,
) -> tuple[str, list[str]]:
    """
    Processes a single intermediate Waymo .tar file.
    Reads each frame, applies LoftUp, and writes to a new .tar file.
    """
    pid = os.getpid()
    processed_keys = []

    try:
        split = segment_tar_path.parent.name
        segment_name = segment_tar_path.stem  # e.g., 'segment-12345'

        output_split_dir = Path(output_dir) / split
        output_tar_path = output_split_dir / segment_tar_path.name
        success_marker_path = output_split_dir / f".{segment_name}.success"

        # --- Case 1: Already processed. ---
        if success_marker_path.exists():
            logger.info(f"[{pid}] SKIPPING {segment_name}: Already processed.")
            try:
                # Need to read the keys to return them for the index
                with wds.WebDataset(
                    str(output_tar_path), shardshuffle=False
                ) as dataset:
                    for sample in dataset:
                        processed_keys.append(
                            f"{split}/{segment_name}/{sample['__key__']}"
                        )
                return split, processed_keys
            except Exception as e:
                logger.error(
                    f"[{pid}] FAILED to read keys from {output_tar_path}: {e}. Re-processing."
                )
                success_marker_path.unlink(missing_ok=True)

        # --- Case 2: Not processed yet. ---
        output_split_dir.mkdir(parents=True, exist_ok=True)

        cam_names = [
            "FRONT",
            "FRONT_LEFT",
            "FRONT_RIGHT",
            "SIDE_LEFT",
            "SIDE_RIGHT",
        ]

        dataset = wds.WebDataset(str(segment_tar_path))
        with wds.TarWriter(str(output_tar_path)) as writer:
            for sample in dataset:
                # Copy all original data. sample contains byte streams.
                new_sample = sample.copy()
                sample_key = sample["__key__"]

                if no_image_features:
                    writer.write(new_sample)
                    processed_keys.append(f"{split}/{segment_name}/{sample_key}")
                    continue

                # --- Load data needed for feature extraction ---
                try:
                    # Decode numpy arrays from byte streams
                    coord = np.load(io.BytesIO(sample["coord.npy"]))
                    projections_waymo = np.load(io.BytesIO(sample["projections.npy"]))
                    has_color_index = np.load(io.BytesIO(sample["has_color_index.npy"]))

                    # Decode images from byte streams
                    images = []
                    for name in cam_names:
                        name = name.lower()
                        img_bytes = sample.get(f"{name}.png")
                        if img_bytes is None:
                            logger.warning(
                                f"[{pid}] Missing image {name}.png in {segment_name}/{sample_key}"
                            )
                            # Add a placeholder? For now, let's break this frame.
                            raise FileNotFoundError(f"Missing image {name}.png")
                        images.append(Image.open(io.BytesIO(img_bytes)))

                except Exception as e:
                    logger.error(
                        f"[{pid}] FAILED to load data for frame {segment_name}/{sample_key}: {e}. Skipping frame."
                    )
                    # Write the original sample without features
                    writer.write(sample)
                    processed_keys.append(f"{split}/{segment_name}/{sample_key}")
                    continue

                # --- Run Feature Extraction ---
                if coord.shape[0] == 0:
                    # No points, save empty features
                    features_sparse = np.empty(
                        (0, worker_models["dim"]), dtype=np.float32
                    )
                else:
                    # 1. Transform projections
                    loftup_projections = transform_waymo_projections(projections_waymo)

                    # 2. Project features
                    features_dense = project_features_to_points(
                        coord, loftup_projections, images, worker_models
                    )

                    # 3. Filter to match 'color.npy'
                    features_sparse = features_dense[has_color_index]

                # 4. Add new features to the sample
                new_sample["point_features.npy"] = serialize_numpy(
                    features_sparse.astype(np.float32)
                )

                # Write the combined sample
                writer.write(new_sample)
                processed_keys.append(f"{split}/{segment_name}/{sample_key}")

        success_marker_path.touch()

    except Exception as e:
        logger.error(
            f"[{pid}] FATAL ERROR processing {segment_tar_path.name}: {e}\n{traceback.format_exc()}",
        )
        return None, []

    return split, processed_keys


def main():
    parser = argparse.ArgumentParser(
        description="Add LoftUp features to Waymo Intermediate Dataset."
    )
    # --- I/O Arguments ---
    parser.add_argument(
        "--source_dir",
        required=True,
        help="Local source directory of Waymo intermediate .tar files (e.g., /path/to/waymo).",
    )
    parser.add_argument(
        "--output_dir", required=True, help="Local output directory for new .tar files."
    )
    parser.add_argument(
        "--splits",
        required=True,
        nargs="+",
        choices=["training", "validation", "testing"],
        help="Splits to process.",
    )
    parser.add_argument(
        "--index_file",
        default="waymo_processed_index.txt",
        help="Name for the output index file.",
    )

    # --- Processing Arguments ---
    parser.add_argument(
        "--num_workers",
        default=mp.cpu_count(),
        type=int,
        help="Number of worker processes.",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Enable detailed (INFO level) logging."
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Run in single-process mode for easier debugging.",
    )

    # --- Feature Extraction Arguments ---
    parser.add_argument(
        "--no_image_features",
        action="store_true",
        help="If set, skip feature extraction (just copies data).",
    )
    # --- Replaced Jafar args with LoftUp arg ---
    parser.add_argument(
        "--featurizer_class",
        default="dinov2s_reg",
        choices=["dinov2s", "dinov2b", "dinov2s_reg", "dinov2b_reg"],
        help="Base featurizer model to use with LoftUp.",
    )

    config = parser.parse_args()

    # --- Setup Logging ---
    log_level = logging.INFO if config.verbose else logging.WARNING
    main_logger = logging.getLogger()
    main_logger.setLevel(log_level)
    main_handler = logging.StreamHandler()
    main_formatter = logging.Formatter(
        "%(asctime)s - PID:%(process)d - %(levelname)s - %(message)s"
    )
    main_handler.setFormatter(main_formatter)
    main_logger.addHandler(main_handler)

    # --- Setup Multiprocessing ---
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    if not config.no_image_features and not torch.cuda.is_available():
        logger.warning("CUDA not available. Feature extraction will run on CPU.")

    # --- Find Source Files ---
    source_tar_files = []
    for split in config.splits:
        split_dir = Path(config.source_dir) / split
        if not split_dir.exists():
            logger.warning(f"Split directory not found: {split_dir}. Skipping.")
            continue
        files_in_split = list(split_dir.glob("segment-*.tar"))
        source_tar_files.extend(files_in_split)
        logger.info(f"Found {len(files_in_split)} .tar files in split '{split}'.")

    if not source_tar_files:
        logger.error(
            f"No source .tar files found in {config.source_dir} for splits: {config.splits}. Exiting."
        )
        exit(1)

    logger.warning(f"Found {len(source_tar_files)} total .tar files to process.")

    # --- Pre-load LoftUp models (if needed) ---
    if not config.no_image_features:
        logger.info("Pre-loading models for caching...")
        temp_model, _, _ = get_featurizer(config.featurizer_class)
        torch_hub_name = f"loftup_{config.featurizer_class}"
        upsampler = torch.hub.load("andrehuang/loftup", torch_hub_name, pretrained=True)

        del temp_model, upsampler
        gc.collect()
        torch.cuda.empty_cache()
        logger.info("Done loading models for caching...")
        time.sleep(2)  # Short pause

    # --- Start Processing ---
    all_frame_keys_by_split = defaultdict(list)
    start_time = time.time()
    process_partial = partial(
        process_segment,
        output_dir=config.output_dir,
        no_image_features=config.no_image_features,
    )

    if config.debug:
        logger.warning("Running in single-process DEBUG mode.")
        if not config.no_image_features:
            init_worker(config.featurizer_class, log_level)
        for tar_path in tqdm(source_tar_files, desc="Processing (Debug)"):
            split, keys = process_partial(tar_path)
            if split and keys:
                all_frame_keys_by_split[split].extend(keys)
    else:
        logger.warning(f"Starting data processing with {config.num_workers} workers...")
        init_args = ()
        if not config.no_image_features:
            init_args = (config.featurizer_class, log_level)

        with ProcessPoolExecutor(
            max_workers=config.num_workers,
            initializer=init_worker if not config.no_image_features else None,
            initargs=init_args,
        ) as pool:
            futures = {
                pool.submit(process_partial, tar_path): tar_path
                for tar_path in source_tar_files
            }

            pbar = tqdm(total=len(futures), desc="Processing segments")
            for future in as_completed(futures):
                segment_name = futures[future].stem
                try:
                    split, keys = future.result()
                    if split and keys:
                        all_frame_keys_by_split[split].extend(keys)
                        pbar.set_description(f"Completed {segment_name}")
                    else:
                        logger.warning(f"Skipped/Empty {segment_name}")
                except Exception as e:
                    logger.error(
                        f"FAILED: ({segment_name}): {e}\n{traceback.format_exc()}"
                    )
                pbar.update(1)
            pbar.close()

    # --- Write Final Index File ---
    logger.warning("All segments processed. Writing final index file...")
    index_file_path = Path(config.output_dir) / config.index_file
    total_keys = 0
    with open(index_file_path, "w") as f:
        for split in sorted(all_frame_keys_by_split.keys()):
            keys = all_frame_keys_by_split[split]
            if keys:
                for key in sorted(keys):
                    f.write(f"{key}\n")
                logger.warning(
                    f"Finished {split.upper()} split. Appended {len(keys)} entries."
                )
                total_keys += len(keys)

    logger.warning(
        f"All processing complete. Final index with {total_keys} entries saved to {index_file_path}"
    )


if __name__ == "__main__":
    main()
