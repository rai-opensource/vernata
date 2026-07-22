# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
"""
Preprocessing Script for Grand Tour Dataset (Modified for Webdataset Output)

Original structure based on a Waymo Open Dataset script by Xiaoyang Wu.
Modifications to:
 - Adapt for the Grand Tour dataset format (.tar archives).
 - Read source data from Google Cloud Storage (GCS) or local disk.
 - Integrate LoftUp feature extraction for point clouds. (Re-integrated from Jafar)
 - Use a chunked processing strategy for normals and features.
 - Generate a single-pass webdataset output with a final index file.
 - Implement efficient, batched, per-worker model inference.
 - Refine logging and add command-line controls.
 - Added window/stride functionality and robustness checks from Jafar version.

--- USAGE ---

# Option A: Read source .tar files from a local directory
python to_webdataset_loftup.py \
    --source_local_dir "/path/to/grandtour_original" \
    --split_yaml_path "splits.yaml" \
    --output_dir "/path/to/output" \
    --num_workers 1 \
    --grid_size 0.1 \
    --chunk_size_for_normal_estimation 10 \
    --overlap 0 \
    --max_samples_per_tar 500 \
    --featurizer_class "dinov2s_reg" \
    --verbose

# Option B: Read source .tar files from GCS
# 1. Authenticate with Google Cloud
# gcloud auth application-default login --no-launch-browser
# 2. Run the script
python to_webdataset_loftup.py \
    --source_gcs_bucket "<your-gcs-bucket>" \
    --source_gcs_prefix "<your-prefix>/datasets/grandtour" \
    --split_yaml_path "splits.yaml" \
    --output_dir "/path/to/output" \
    --num_workers 1 \
    --grid_size 0.1 \
    --chunk_size_for_normal_estimation 10 \
    --overlap 0 \
    --max_samples_per_tar 500 \
    --featurizer_class "dinov2s_reg" \
    --verbose \
    --debug
"""

import gc
import itertools
import os
import time
import warnings

import yaml

# IMPORTANT: Set log levels BEFORE importing TensorFlow/Torch to suppress noisy logs
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*torch.meshgrid: in an upcoming release.*")

import argparse
import collections
import io
import logging
import multiprocessing as mp
import tarfile
import tempfile
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from typing import Any, Iterator

# --- PyTorch & DL Imports ---
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import webdataset as wds

try:
    from google.cloud import storage as gcs_storage
except ImportError:
    gcs_storage = None
from loftup.featurizers import get_featurizer
from loftup.upsamplers import norm
from PIL import Image
from scipy.spatial.transform import Rotation
from tqdm import tqdm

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
# Image Transformation for LoftUp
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
# Point Cloud Processing Functions
# =================================================================================


def transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    """
    Applies a 4x4 transformation matrix to a set of 3D points.

    Args:
        transform (np.ndarray): A 4x4 transformation matrix.
        points (np.ndarray): A NumPy array of shape (N, 3) representing the 3D points.

    Returns:
        np.ndarray: Transformed points as a NumPy array of shape (N, 3).
    """
    if transform.shape != (4, 4):
        raise ValueError("Transform must be a 4x4 matrix.")

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Points must be a 2D array with shape (N, 3).")

    # Convert points to homogeneous coordinates
    points_h = np.hstack((points, np.ones((points.shape[0], 1))))

    # Apply the transformation
    transformed_points_h = (transform @ points_h.T).T
    transformed_points = transformed_points_h[:, :3]
    return transformed_points


def grid_downsample_mask(
    points: np.ndarray, grid_size: float, min_bound: np.ndarray, max_bound: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Crops and downsamples a point cloud, returning the points and the boolean mask.
    The order of the returned points is guaranteed to be consistent with applying
    the returned mask to the original `points` array.
    """
    crop_mask = np.all((points >= min_bound) & (points <= max_bound), axis=1)
    original_indices = np.where(crop_mask)[0]
    cropped_points = points[crop_mask]

    if len(cropped_points) == 0:
        return np.array([]).reshape(0, 3), np.zeros(len(points), dtype=bool)

    # Voxelize by hashing coordinates
    scaled_coords = np.floor(cropped_points / grid_size).astype(int)
    grid_coords = scaled_coords - scaled_coords.min(0)
    max_coords = grid_coords.max(0) + 1
    hash_key = (
        grid_coords[:, 0].astype(np.int64) * max_coords[1] + grid_coords[:, 1]
    ) * max_coords[2] + grid_coords[:, 2]

    # Sort by hash to group points in the same voxel
    idx_sort = np.argsort(hash_key)
    sorted_hash_key = hash_key[idx_sort]

    # Find unique voxels and counts
    _, unique_indices, counts = np.unique(
        sorted_hash_key, return_index=True, return_counts=True
    )

    # Select a random point from each voxel
    random_offsets = (np.random.rand(len(counts)) * counts).astype(int)
    selected_sorted_indices = unique_indices + random_offsets
    kept_indices_in_cropped = idx_sort[selected_sorted_indices]

    # Map indices back to the original point cloud
    final_kept_indices = original_indices[kept_indices_in_cropped]
    final_mask = np.zeros(len(points), dtype=bool)
    final_mask[final_kept_indices] = True

    # Get downsampled points directly from the final mask to ensure order consistency
    downsampled_points = points[final_mask]

    return downsampled_points, final_mask


def compute_normals_and_downsample(
    points_list: list[np.ndarray],
    projections_list: list[np.ndarray],
    grid_size: float,
    radius: float,
    max_nn: int,
    downsample_combined_points: bool,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
    """
    Processes a list of point clouds from a chunk to compute normals and downsample.
    Normals are computed on the combined cloud for better stability at boundaries.

    Args:
        points_list (list[np.ndarray]): List of point clouds (N_i, 3).
        projections_list (list[np.ndarray]): List of projection arrays (num_cams, N_i, 3).
        grid_size (float): Voxel size for downsampling.
        radius (float): Search radius for normal estimation.
        max_nn (int): Maximum nearest neighbors for normal estimation.
        downsample_combined_points (bool): If True, downsample the combined cloud.
            If False, downsample each cloud individually (better if we want to
            save each point cloud individually).
    """
    if not points_list:
        return [], [], np.array([]), np.array([])

    combined_points = np.vstack(points_list)
    if combined_points.shape[0] == 0:
        return [], [], np.array([]), np.array([])

    # Estimate normals on the combined point cloud using Open3D
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(combined_points)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn)
    )
    pcd.orient_normals_towards_camera_location()
    combined_normals = np.asarray(pcd.normals)

    # Downsample the combined points and get the mask
    if downsample_combined_points:
        downsampled_points, final_mask = grid_downsample_mask(
            points=combined_points,
            grid_size=grid_size,
            min_bound=np.array([-80, -80, -10]),
            max_bound=np.array([80, 80, 10]),
        )
    else:
        downsampled_points_list = []
        final_mask_list = []
        for pts in points_list:
            downsampled_points, final_mask = grid_downsample_mask(
                points=pts,
                grid_size=grid_size,
                min_bound=np.array([-80, -80, -10]),
                max_bound=np.array([80, 80, 10]),
            )
            downsampled_points_list.append(downsampled_points)
            final_mask_list.append(final_mask)
        downsampled_points = np.concatenate(downsampled_points_list)
        final_mask = np.concatenate(final_mask_list)

    downsampled_normals = combined_normals[final_mask]

    # --- Split the downsampled data back into per-frame lists ---
    original_cloud_sizes = [p.shape[0] for p in points_list]
    split_indices_for_mask = np.cumsum(original_cloud_sizes[:-1])
    per_cloud_masks = np.split(final_mask, split_indices_for_mask)

    downsampled_projections_list = [
        proj[:, mask] for proj, mask in zip(projections_list, per_cloud_masks)
    ]

    # **MAINTAINED FIX from Jafar version**
    if len(points_list) <= 1:
        downsampled_points_list = [downsampled_points]
        downsampled_normals_list = [downsampled_normals]
        final_mask_list = [final_mask]
    else:
        downsampled_cloud_sizes = [mask.sum() for mask in per_cloud_masks]
        split_indices_for_points = np.cumsum(downsampled_cloud_sizes[:-1])
        downsampled_points_list = np.split(downsampled_points, split_indices_for_points)
        downsampled_normals_list = np.split(
            downsampled_normals, split_indices_for_points
        )
        final_mask_list = np.split(final_mask, split_indices_for_mask)

    return (
        downsampled_points_list,
        downsampled_projections_list,
        downsampled_normals_list,
        final_mask_list,
    )


# =================================================================================
# Feature Extraction and Projection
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
        # **Use Jafar version's robust empty return**
        return np.empty((0, feature_dim), dtype=np.float32)

    assert (num_images, num_points) == projections.shape[:2], (
        f"Shape mismatch: Projections shape {(num_images, num_points)} "
        f"vs images length {len(images)} and points length {num_points}"
    )

    featurizer = worker_models["featurizer"]
    upsampler = worker_models["upsampler"]
    transform = worker_models["transform"]
    device = worker_models["device"]

    # --- Batch Feature Extraction for all images in the frame ---
    image_tensors = []
    image_dimensions = []
    for img in images:
        image_dimensions.append((img.height, img.width))  # (H, W)
        image_tensors.append(transform(img))

    image_tensors_stacked = torch.stack(image_tensors).to(device)

    with torch.no_grad():
        lr_feats_batch = featurizer(image_tensors_stacked)
        hr_feats_batch = upsampler(lr_feats_batch, image_tensors_stacked)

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
def load_numpy_from_tar(tar: tarfile.TarFile, path: str) -> np.ndarray:
    """Loads a numpy array from a tar archive."""
    file_bytes = tar.extractfile(path).read()
    return np.load(io.BytesIO(file_bytes))


def load_jpeg_from_tar(tar: tarfile.TarFile, path: str) -> Image.Image:
    """Loads a JPEG image from a tar archive."""
    file_bytes = tar.extractfile(path).read()
    return Image.open(io.BytesIO(file_bytes))


def serialize_numpy(array: np.ndarray) -> bytes:
    """Serializes a numpy array into bytes for writing to webdataset."""
    mem_buffer = io.BytesIO()
    np.save(mem_buffer, array)
    return mem_buffer.getvalue()


# =================================================================================
# Chunking Logic (from notebook)
# =================================================================================


def stream_chunk_generator(
    tar: tarfile.TarFile, chunk_size_for_normal_estimation: int, overlap: int
):
    """
    Reads a tarfile frame-by-frame and yields overlapping chunks of data.
    """
    if overlap >= chunk_size_for_normal_estimation:
        raise ValueError("Overlap must be less than chunk_size_for_normal_estimation")

    # A deque is a double-ended queue, perfect for an efficient sliding window.
    buffer = collections.deque(maxlen=chunk_size_for_normal_estimation)
    step_size = chunk_size_for_normal_estimation - overlap

    global_idx = 0
    # Use itertools.groupby to process the tar file sequentially by timestamp
    members = sorted(tar.getmembers(), key=lambda m: m.name)
    for timestamp, member_group in itertools.groupby(
        members, key=lambda m: get_timestamp(m.name)
    ):
        if timestamp is None:
            continue

        # Load data for the current timestamp just once
        current_frame_data = {"__timestamp__": timestamp}
        for member in member_group:
            if not member.isfile():
                continue
            filename, ext = os.path.splitext(Path(member.name).name)
            if ext == ".npy":
                data = load_numpy_from_tar(tar, member.name)
            elif ext in {".jpg", ".jpeg"}:
                data = load_jpeg_from_tar(tar, member.name)
            else:
                continue
            current_frame_data[filename] = data

        # Add the newly loaded frame to our sliding window buffer
        buffer.append(current_frame_data)

        # Once the buffer is full, we have a complete chunk to process
        if len(buffer) == chunk_size_for_normal_estimation:
            # Yield the chunk for processing. We create a list from the deque.
            chunk_to_process = list(buffer)
            timestamps_to_process = [d["__timestamp__"] for d in chunk_to_process]
            yield timestamps_to_process, chunk_to_process, global_idx

            # Slide the window: remove `step_size` items from the left.
            # The deque handles this efficiently.
            for _ in range(step_size):
                buffer.popleft()

            global_idx += step_size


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

        # --- Featurizer ---
        model, patch_size, dim = get_featurizer(featurizer_class)
        model = model.to(device).eval()

        # --- Upsampler ---
        torch_hub_name = f"loftup_{featurizer_class}"
        upsampler = torch.hub.load("andrehuang/loftup", torch_hub_name, pretrained=True)
        upsampler = upsampler.to(device).eval()

        # --- Image Transform ---
        transform = T.Compose(
            [
                ResizeToMultiple(
                    multiple_of=patch_size,
                    load_size=224,  # Using 224 as specified in original LoftUp script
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
        logger.info(f"[{pid}] Models loaded successfully on device '{device}'.")
    except Exception as e:
        logger.error(
            f"[{pid}] FATAL ERROR during worker initialization: {e}", exc_info=True
        )


def get_timestamp(member_name):
    """
    Gets timestamp from path.
    **MAINTAINED from Jafar version** (returns int)
    """
    try:
        return int(Path(member_name).parts[1])
    except (IndexError, TypeError, ValueError):
        return None


def level_point_cloud(points, world_tform_base):
    """
    Rotates a point cloud to be level with the world's XY plane and adjusts its transform.
    (Identical in both versions)
    """
    # 1. Extract the original rotation matrix and translation vector
    R = world_tform_base[:3, :3]
    t = world_tform_base[:3, 3]

    # 2. Create the "yaw-only" rotation matrix (leveled version)
    # Get the robot's forward vector (base X-axis) in world coordinates
    forward_vec = R[:, 0]

    # Project the forward vector onto the world's XY plane to get the heading
    heading_vec = np.array([forward_vec[0], forward_vec[1], 0])

    # Avoid division by zero if the robot is pointing straight up or down
    norm = np.linalg.norm(heading_vec)
    if norm < 1e-6:
        # Default to world X-axis if heading is undefined
        x_new = np.array([1, 0, 0])
    else:
        x_new = heading_vec / norm

    # The new Z-axis is the world's Z-axis (aligned with gravity)
    z_new = np.array([0, 0, 1])

    # The new Y-axis is the cross product
    y_new = np.cross(z_new, x_new)

    # Combine into the new, leveled rotation matrix
    R_yaw = np.stack([x_new, y_new, z_new], axis=1)

    # 3. Calculate the corrective rotation
    # This matrix transforms from the original tilted frame to the new leveled frame.
    # R_correction = R_yaw_inverse * R = R_yaw.T * R
    R_correction = R_yaw.T @ R

    # 4. Apply the corrective rotation to the points
    # We transform from the original base frame to the new leveled base frame.
    # p_aligned = R_correction * p
    points_aligned = (R_correction @ points.T).T

    # 5. Create the new adjusted 4x4 transformation matrix
    world_tform_base_aligned = np.eye(4)
    world_tform_base_aligned[:3, :3] = R_yaw  # The rotation is now just the yaw
    world_tform_base_aligned[:3, 3] = t  # The translation remains the same

    return points_aligned, world_tform_base_aligned, R_correction


def create_sample(
    sample_key: str,
    downsampled_points_list: list[np.ndarray],
    colors_list: list[np.ndarray],
    downsampled_normals_list: list[np.ndarray],
    downsampled_features_list: list[np.ndarray],
    intensities_list: list[np.ndarray],
    world_tform_base: np.ndarray,
    mask_list: list[np.ndarray],
    timestamps: list[int],
) -> dict[str, Any]:
    """
    Creates a single webdataset sample.
    **MAINTAINED from Jafar version** (handles conditional feature saving)
    """
    downsample_mask = np.concatenate(mask_list)

    # Concatenate points, colors, normals, and features
    points = np.concatenate(downsampled_points_list)
    color_dense = np.concatenate(colors_list)[downsample_mask]
    normals = np.concatenate(downsampled_normals_list)
    features_dense = np.concatenate(downsampled_features_list)
    timestamps_np = np.array(timestamps, dtype=np.int64)

    # Strength
    strength = np.concatenate(intensities_list)
    strength = strength[downsample_mask].reshape(-1, 1) / 255.0  # Normalize

    # Get indices for downsamples and whether has color
    has_color_mask = np.any(color_dense != 0, axis=1)
    has_color_index = np.argwhere(has_color_mask).flatten()
    color = color_dense[has_color_index]
    # Handle empty features
    features = (
        features_dense[has_color_index] if features_dense.size > 0 else np.array([])
    )
    downsampled_index = np.argwhere(downsample_mask).flatten()

    # Align gravity vector
    points_galigned, world_tform_base_galigned, R_correction = level_point_cloud(
        points=points, world_tform_base=world_tform_base
    )
    normals_galigned = (R_correction @ normals.T).T

    # Reorient normals
    view_vectors = -points
    dot_products = np.einsum("ij,ij->i", normals_galigned, view_vectors)
    indices_to_flip = np.where(dot_products < 0)
    normals_galigned[indices_to_flip] *= -1

    sample = {
        "__key__": sample_key,
        "coord.npy": serialize_numpy(points_galigned.astype(np.float32)),
        "normal.npy": serialize_numpy(normals_galigned.astype(np.float32)),
        "pose.npy": serialize_numpy(world_tform_base_galigned.astype(np.float32)),
        "color.npy": serialize_numpy(color),
        "strength.npy": serialize_numpy(strength.astype(np.float32)),
        "has_color_index.npy": serialize_numpy(has_color_index.astype(np.int32)),
        "downsampled_index.npy": serialize_numpy(downsampled_index.astype(np.int32)),
        "context_timestamps.npy": serialize_numpy(timestamps_np),
    }

    # Conditionally add features
    if features.size > 0:
        sample["point_features.npy"] = serialize_numpy(features.astype(np.float32))

    return sample


def create_samples(
    downsampled_points_list: list[np.ndarray],
    colors_list: list[np.ndarray],
    downsampled_normals_list: list[np.ndarray],
    downsampled_features_list: list[np.ndarray],
    intensities_list: list[np.ndarray],
    mask_list: list[np.ndarray],
    world_tform_base_list: list[np.ndarray],
    reference_base_tform_base_list: list[np.ndarray],
    timestamps: list[int],
    reference_idx: int,
    combine_timestamps: bool,
    window_size: int,
    stride: int,
    global_idx: int,
) -> Iterator[dict[str, Any]]:
    """
    Generates webdataset samples from a chunk.
    **MAINTAINED from Jafar version** (includes window/stride logic)
    """
    if combine_timestamps:
        sample_key = str(timestamps[reference_idx])
        world_tform_base = world_tform_base_list[reference_idx]
        sample = create_sample(
            sample_key=sample_key,
            downsampled_points_list=downsampled_points_list,
            colors_list=colors_list,
            downsampled_normals_list=downsampled_normals_list,
            downsampled_features_list=downsampled_features_list,
            intensities_list=intensities_list,
            world_tform_base=world_tform_base,
            mask_list=mask_list,
            timestamps=timestamps,
        )
        yield sample
        return

    for i in range(len(downsampled_points_list)):
        timestamp = timestamps[i]
        # Apply windowing and stride logic
        current_global_idx = global_idx + i
        if (current_global_idx % stride) >= window_size:
            continue

        sample_key = str(timestamp)
        downsampled_points_ref = downsampled_points_list[i]
        colors = colors_list[i]
        downsampled_normals_ref = downsampled_normals_list[i]
        # Handle case where feature list might be empty (if --no_image_features)
        downsampled_features = (
            downsampled_features_list[i] if downsampled_features_list else np.array([])
        )
        intensities = intensities_list[i]
        world_tform_base = world_tform_base_list[i]
        mask = mask_list[i]

        # Transform out of reference frame to base
        reference_base_tform_base = reference_base_tform_base_list[i]
        base_tform_reference_base = np.linalg.inv(reference_base_tform_base)
        downsampled_points = transform_points(
            transform=base_tform_reference_base,
            points=downsampled_points_ref,
        )
        base_rot_ref = base_tform_reference_base[:3, :3]
        downsampled_normals = (base_rot_ref @ downsampled_normals_ref.T).T
        sample = create_sample(
            sample_key=sample_key,
            downsampled_points_list=[downsampled_points],
            colors_list=[colors],
            downsampled_normals_list=[downsampled_normals],
            downsampled_features_list=[downsampled_features],
            intensities_list=[intensities],
            world_tform_base=world_tform_base,
            mask_list=[mask],
            timestamps=timestamps,
        )
        yield sample


def process_segment(
    source_tar_identifier: str,
    source_bucket_name: str | None,
    output_dir: str,
    grid_size: float,
    chunk_size_for_normal_estimation: int,
    overlap: int,
    combine_timestamps: bool,
    max_samples_per_tar: int,
    mission_to_split: dict[str, str],
    no_image_features: bool,
    window_size: int,
    stride: int,
) -> tuple[str, list[str]]:
    """
    Processes a single mission .tar file (a "segment") from GCS or local disk.

    Args:
        source_tar_identifier: Either a GCS object name (when source_bucket_name is set)
            or a local file path to the .tar archive.
        source_bucket_name: GCS bucket name, or None to read from local disk.
    """
    processed_keys = []
    file_basename = os.path.basename(source_tar_identifier)
    mission_name, _ = os.path.splitext(file_basename)

    # --- Determine the split for this mission ---
    split = mission_to_split.get(mission_name)
    if not split:
        logger.warning(
            f"[{os.getpid()}] SKIPPING {mission_name}: Not found in split YAML file."
        )
        return None, []  # Return None for the split

    # --- Define output paths based on the split ---
    split_output_dir = Path(output_dir) / split  # NEW: create path with split
    success_marker_path = split_output_dir / f".{mission_name}.success"

    # --- Case 1: Already processed. Skip and just collect keys. ---
    if success_marker_path.exists():
        logger.info(f"[{os.getpid()}] SKIPPING {mission_name}: Already processed.")
        try:
            mission_tars = list(split_output_dir.glob(f"{mission_name}_*.tar"))
            if not mission_tars:
                logger.warning(
                    f"Found success marker for {mission_name} but no output .tar files found."
                )
                return None, []

            for tar_path in mission_tars:
                with wds.WebDataset(str(tar_path), shardshuffle=False) as dataset:
                    for sample in dataset:
                        processed_keys.append(f"{tar_path.name}/{sample['__key__']}")

            if not processed_keys:
                logger.warning(
                    f"Found success marker for {mission_name} but output .tar files are empty."
                )
            return split, processed_keys
        except Exception as e:
            logger.error(
                f"FAILED to read keys from existing tars for {mission_name}: {e}. Re-processing."
            )
            success_marker_path.unlink(missing_ok=True)

    # --- Case 2: Not processed yet. ---
    split_output_dir.mkdir(parents=True, exist_ok=True)

    writer = None
    current_output_count = 0
    current_output_tar_path = None
    _temp_tar_path = None  # Track temp file for cleanup

    try:
        # Resolve the source .tar to a local path (download from GCS if needed)
        if source_bucket_name is not None:
            _temp_tar_path = tempfile.mkstemp(suffix=".tar")
            logger.info(
                f"[{os.getpid()}] DOWNLOADING gs://{source_bucket_name}/{source_tar_identifier}"
            )
            storage_client = gcs_storage.Client()
            source_bucket = storage_client.bucket(source_bucket_name)
            source_blob = source_bucket.blob(source_tar_identifier)
            source_blob.download_to_filename(_temp_tar_path)
            logger.info(f"[{os.getpid()}] DOWNLOADED {mission_name}")
            local_tar_path = _temp_tar_path
        else:
            local_tar_path = source_tar_identifier
            logger.info(f"[{os.getpid()}] Reading local file: {local_tar_path}")

        with tarfile.open(local_tar_path, "r") as tar:
            logger.info(
                f"[{os.getpid()}] Starting stream processing for {mission_name}..."
            )

            chunk_processor = stream_chunk_generator(
                tar, chunk_size_for_normal_estimation, overlap
            )

            num_chunks = 0
            for timestamps, chunk, global_idx in chunk_processor:
                num_chunks += 1
                if writer is None or current_output_count >= max_samples_per_tar:
                    if writer is not None:
                        writer.close()
                        logger.info(
                            f"[{os.getpid()}] Closed tar file. Starting new one."
                        )

                    first_timestamp_in_tar = timestamps[0]
                    current_output_tar_path = (
                        split_output_dir
                        / f"{mission_name}_{first_timestamp_in_tar}.tar"
                    )
                    writer = wds.TarWriter(str(current_output_tar_path))
                    current_output_count = 0
                    logger.info(
                        f"[{os.getpid()}] Opened new output file: {current_output_tar_path}"
                    )

                # Get the points and transform them into the reference frame
                reference_idx = (chunk_size_for_normal_estimation - 1) // 2
                points_list = [d["points"] for d in chunk]
                world_tform_bases_list = [d["pose"] for d in chunk]
                world_tform_reference_base = world_tform_bases_list[reference_idx]
                reference_base_tform_world = np.linalg.inv(world_tform_reference_base)
                reference_base_tform_bases = [
                    reference_base_tform_world @ world_tform_base
                    for world_tform_base in world_tform_bases_list
                ]
                points_list = [
                    transform_points(reference_base_tform_base, points)
                    for reference_base_tform_base, points in zip(
                        reference_base_tform_bases, points_list
                    )
                ]
                # Get projections, images, and colors
                projections_list = [d["projections"] for d in chunk]
                images_list = [
                    [
                        d.get("0_hdr_front"),
                        d.get("1_hdr_left"),
                        d.get("2_hdr_right"),
                    ]
                    for d in chunk
                ]
                colors_list = [d["colors"] for d in chunk]

                # 2. Compute normals and downsample the entire chunk together
                (
                    downsampled_points_list,
                    downsampled_projections_list,
                    downsampled_normals_list,
                    downsample_mask_list,
                ) = compute_normals_and_downsample(
                    points_list,
                    projections_list,
                    grid_size,
                    radius=0.5,
                    max_nn=75,
                    downsample_combined_points=combine_timestamps,
                )

                downsampled_features_list = []
                # **MAINTAINED from Jafar version** (robustness checks)
                if not no_image_features:
                    for pts, proj, imgs in zip(
                        downsampled_points_list,
                        downsampled_projections_list,
                        images_list,
                    ):
                        # Filter out frames with missing images
                        if any(img is None for img in imgs):
                            features = np.empty(
                                (pts.shape[0], worker_models["dim"]),
                                dtype=np.float32,
                            )
                        else:
                            # **CALLING LOFTUP VERSION**
                            features = project_features_to_points(
                                pts, proj, imgs, worker_models
                            )
                        downsampled_features_list.append(features)

                # 4. Check if the entire chunk produced any features at all
                if not no_image_features and not downsampled_features_list:
                    logger.warning(
                        f"[{os.getpid()}] Skipping sample starting with {timestamps[0]} in {mission_name} because no features could be generated for the entire chunk."
                    )
                    continue

                intensities_list = [d["intensities"] for d in chunk]
                samples_generator = create_samples(
                    downsampled_points_list=downsampled_points_list,
                    colors_list=colors_list,
                    downsampled_normals_list=downsampled_normals_list,
                    downsampled_features_list=downsampled_features_list,
                    intensities_list=intensities_list,
                    mask_list=downsample_mask_list,
                    world_tform_base_list=world_tform_bases_list,
                    reference_base_tform_base_list=reference_base_tform_bases,
                    timestamps=timestamps,
                    reference_idx=reference_idx,
                    combine_timestamps=combine_timestamps,
                    window_size=window_size,  # Pass through
                    stride=stride,  # Pass through
                    global_idx=global_idx,
                )

                for sample in samples_generator:
                    writer.write(sample)
                    sample_key = sample["__key__"]
                    processed_keys.append(
                        f"{current_output_tar_path.name}/{sample_key}"
                    )
                    current_output_count += 1

                    logger.info(
                        f"[{os.getpid()}] Wrote frame to {current_output_tar_path.name}/{sample_key} ({current_output_count}/{max_samples_per_tar})"
                    )

            logger.info(
                f"[{os.getpid()}] Wrote {num_chunks} chunks for {mission_name}."
            )

        success_marker_path.touch()

    except Exception as e:
        logger.error(
            f"[{os.getpid()}] FATAL ERROR processing {source_tar_identifier}: {e}\n{traceback.format_exc()}",
        )
        return None, []
    finally:
        if writer is not None:
            writer.close()
            logger.info(f"[{os.getpid()}] Final writer for {mission_name} closed.")
        # Clean up the temporary file if we downloaded from GCS
        if _temp_tar_path is not None:
            try:
                os.unlink(_temp_tar_path)
            except OSError:
                pass

    return split, processed_keys


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess Grand Tour Dataset to WebDataset format with LoftUp features."
    )
    # --- I/O Arguments ---
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--source_gcs_bucket",
        help="Source GCS bucket name. Use together with --source_gcs_prefix.",
    )
    source_group.add_argument(
        "--source_local_dir",
        help="Local directory containing mission .tar files (alternative to GCS).",
    )
    parser.add_argument(
        "--source_gcs_prefix",
        default="",
        help="Prefix in source GCS bucket for mission .tar files.",
    )
    parser.add_argument(
        "--split_yaml_path",
        default="splits.yaml",
        help="Path to YAML file defining train/val/test splits.",
    )
    parser.add_argument("--output_dir", required=True, help="Local output directory.")
    parser.add_argument(
        "--index_file",
        default="grandtour_processed_index.txt",
        help="Name for the output index file.",
    )

    # --- Processing Arguments ---
    parser.add_argument(
        "--num_workers",
        type=int,
        help="Number of worker processes.",
    )
    parser.add_argument(
        "--grid_size",
        type=float,
        help="Downsample grid size for point clouds.",
    )
    parser.add_argument(
        "--chunk_size_for_normal_estimation",
        type=int,
        help="Number of frames to process in a chunk.",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        help="Number of frames to overlap between chunks.",
    )
    parser.add_argument(
        "--combine_timestamps",
        default=False,
        action="store_true",
        help="Whether to combine timestamps for each chunk.",
    )
    parser.add_argument(
        "--max_samples_per_tar",
        type=int,
        help="Maximum number of samples per output .tar file.",
    )
    # **MAINTAINED from Jafar version**
    parser.add_argument(
        "--window_size",
        type=int,
        default=1,
        help="Number of consecutive frames to process in a window.",
    )
    # **MAINTAINED from Jafar version**
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Step size between the start of each window.",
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
    # **MAINTAINED from Jafar version**
    parser.add_argument(
        "--no_image_features",
        action="store_true",
        help="If set, skip feature extraction.",
    )
    # **REVERTED to LoftUp version**
    parser.add_argument(
        "--featurizer_class",
        default="dinov2s_reg",
        choices=["dinov2s", "dinov2b", "dinov2s_reg", "dinov2b_reg"],
        help="Base featurizer model to use with LoftUp.",
    )

    config = parser.parse_args()

    # --- Configure logging for the MAIN process ---
    log_level = logging.INFO if config.verbose else logging.WARNING

    main_logger = logging.getLogger()
    main_logger.setLevel(log_level)
    main_handler = logging.StreamHandler()
    main_formatter = logging.Formatter(
        "%(asctime)s - PID:%(process)d - %(levelname)s - %(message)s"
    )
    main_handler.setFormatter(main_formatter)
    main_logger.addHandler(main_handler)

    # --- Load Split Information ---
    try:
        with open(config.split_yaml_path, "r") as f:
            splits_data = yaml.safe_load(f)
        mission_to_split = splits_data["mission_to_split"]
        logger.info(
            f"Loaded split information for {len(mission_to_split)} missions from {config.split_yaml_path}"
        )
    except Exception as e:
        logger.error(
            f"Failed to load or parse split YAML file at {config.split_yaml_path}. Error: {e}"
        )
        exit(1)

    # --- Set start method for CUDA in multiprocessing ---
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        logger.info("Multiprocessing start method already set to 'spawn'.")
        pass

    if not torch.cuda.is_available():
        logger.warning(
            "CUDA not available. Feature extraction will run on CPU and may be very slow."
        )

    # --- List files to process ---
    source_tar_list = []
    source_bucket_name = None  # None means local mode

    if config.source_gcs_bucket:
        if gcs_storage is None:
            logger.error(
                "google-cloud-storage is not installed. "
                "Install it with: pip install google-cloud-storage, "
                "or use --source_local_dir instead."
            )
            exit(1)
        source_bucket_name = config.source_gcs_bucket
        try:
            storage_client = gcs_storage.Client()
            logger.info("Listing source files from GCS...")
            blobs = storage_client.list_blobs(
                config.source_gcs_bucket, prefix=config.source_gcs_prefix
            )
            source_tar_list = [
                blob.name for blob in blobs if blob.name.endswith(".tar")
            ]
            if not source_tar_list:
                logger.error(
                    f"No .tar files found in gs://{config.source_gcs_bucket}/{config.source_gcs_prefix}. Exiting."
                )
                exit(1)
        except Exception as e:
            logger.error(f"Failed to list files from GCS. Check auth. Error: {e}")
            exit(1)
    else:
        local_dir = Path(config.source_local_dir)
        if not local_dir.is_dir():
            logger.error(f"Source local directory not found: {local_dir}. Exiting.")
            exit(1)
        source_tar_list = sorted([str(p) for p in local_dir.glob("*.tar")])
        if not source_tar_list:
            logger.error(f"No .tar files found in {local_dir}. Exiting.")
            exit(1)

    logger.warning(f"Found {len(source_tar_list)} mission TAR files to process.")

    # --- Pre-load models for caching (LoftUp version) ---
    if not config.no_image_features:
        logger.info("Pre-loading models for caching...")
        temp_model, _, _ = get_featurizer(config.featurizer_class)
        torch_hub_name = f"loftup_{config.featurizer_class}"
        upsampler = torch.hub.load("andrehuang/loftup", torch_hub_name, pretrained=True)

        del temp_model, upsampler
        gc.collect()
        torch.cuda.empty_cache()
        logger.info("Done loading models for caching...")
        time.sleep(5)
    else:
        logger.info("Skipping model pre-loading (--no_image_features is set).")

    # --- Start Processing ---
    all_frame_keys_by_split = defaultdict(list)
    start_time = time.time()

    # **MAINTAINED from Jafar version** (pass all new args)
    process_partial = partial(
        process_segment,
        source_bucket_name=source_bucket_name,
        output_dir=config.output_dir,
        grid_size=config.grid_size,
        chunk_size_for_normal_estimation=config.chunk_size_for_normal_estimation,
        overlap=config.overlap,
        combine_timestamps=config.combine_timestamps,
        max_samples_per_tar=config.max_samples_per_tar,
        mission_to_split=mission_to_split,
        no_image_features=config.no_image_features,
        window_size=config.window_size,
        stride=config.stride,
    )

    if config.debug:
        # --- DEBUG MODE: Run in a single process ---
        logger.warning(
            "Running in single-process DEBUG mode. All tasks will run sequentially."
        )

        # Manually initialize models in the main process
        if not config.no_image_features:
            # **Use LoftUp init**
            init_worker(config.featurizer_class, log_level=log_level)

        # Create a tqdm progress bar for the sequential loop
        progress_bar = tqdm(source_tar_list, desc="Processing segments (Debug Mode)")
        for tar_identifier in progress_bar:
            try:
                # Call partial function
                split, keys = process_partial(source_tar_identifier=tar_identifier)

                if split and keys:
                    all_frame_keys_by_split[split].extend(keys)
                segment_name = os.path.basename(tar_identifier).split(".")[0]
                progress_bar.set_postfix_str(f"Completed {segment_name}")
            except Exception as e:
                segment_name = os.path.basename(tar_identifier).split(".")[0]
                logger.error(
                    f"FAILED: Segment {segment_name} failed in debug mode: {e}\n{traceback.format_exc()}"
                )

    else:
        # --- NORMAL MODE: Run with multiprocessing ---
        logger.warning(f"Starting data processing with {config.num_workers} workers...")

        # **Use LoftUp init args**
        init_args = ()
        if not config.no_image_features:
            init_args = (config.featurizer_class, log_level)

        total_segments = len(source_tar_list)
        with ProcessPoolExecutor(
            max_workers=config.num_workers,
            # **Use LoftUp init function**
            initializer=init_worker if not config.no_image_features else None,
            initargs=init_args,
        ) as pool:
            futures = {
                pool.submit(process_partial, name): name for name in source_tar_list
            }

            for i, future in enumerate(as_completed(futures)):
                completed_count = i + 1
                elapsed_time = time.time() - start_time
                avg_time_per_segment = elapsed_time / completed_count
                remaining_segments = total_segments - completed_count
                eta_seconds_total = remaining_segments * avg_time_per_segment
                eta_hours, rem = divmod(eta_seconds_total, 3600)
                eta_min, eta_sec = divmod(rem, 60)
                segment_name = os.path.basename(futures[future]).split(".")[0]

                try:
                    split, keys = future.result()
                    if split and keys:
                        all_frame_keys_by_split[split].extend(keys)
                        print(
                            f"{completed_count}/{total_segments} | "
                            f"Avg: {avg_time_per_segment:.1f}s/seg | "
                            f"ETA: {int(eta_hours)}h {int(eta_min)}m {int(eta_sec)}s "
                            f"({segment_name})"
                        )
                    else:
                        # This can happen if a segment was skipped or failed
                        print(
                            f"{completed_count}/{total_segments} | "
                            f"SKIPPED/EMPTY | "
                            f"ETA: {int(eta_hours)}h {int(eta_min)}m {int(eta_sec)}s "
                            f"({segment_name})"
                        )
                except Exception as e:
                    logger.error(
                        f"FAILED: Segment {completed_count}/{total_segments} ({segment_name}) failed: {e}\n{traceback.format_exc()}"
                    )

    # --- Final Indexing By Split ---
    logger.warning(
        "All missions processed. Writing final index files for each split..."
    )
    split_to_missions = splits_data.get("split_to_missions", {})
    base_output_dir = Path(config.output_dir)
    index_file_name = config.index_file
    index_file_path = base_output_dir / index_file_name

    # Create the base output directory if it doesn't exist
    base_output_dir.mkdir(parents=True, exist_ok=True)

    with open(index_file_path, "w") as f:
        # Use keys from all_frame_keys_by_split, which is more robust
        all_splits_found = sorted(all_frame_keys_by_split.keys())

        if not all_splits_found:
            logger.warning(
                f"No splits processed. No index file will be written to {index_file_path}."
            )

        for split in all_splits_found:
            keys = all_frame_keys_by_split.get(split, [])
            if not keys:
                logger.warning(
                    f"No keys found for split {split}. Skipping index file creation for this split."
                )
                continue

            keys.sort()
            for key in keys:
                # The path format is "split/tar_filename/sample_key"
                f.write(f"{split}/{key}\n")

            logger.warning(
                f"Finished {split.upper()} split. Appended {len(keys)} entries to {index_file_path}"
            )

    logger.warning("All processing complete.")


if __name__ == "__main__":
    main()
