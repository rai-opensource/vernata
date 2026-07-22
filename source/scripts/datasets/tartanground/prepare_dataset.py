#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

"""
Tartan Ground Dataset Processing Script (Simplified & Unified)

This script automates the processing and packaging of a TartanAir-based
dataset from a local directory or a Google Cloud Storage bucket. It uses the
`concurrent.futures` library to process multiple scenes in parallel.

This version has been refactored for simplicity and a unified data workflow.

Simplified Workflow:
1.  Discovers all complete scenes and their trajectories from the data source.
2.  **Phase 1 (Parallel):** Caches all scene-level point clouds and Faiss indices.
3.  **Phase 2 (Parallel):** Creates a process pool to handle trajectories concurrently.
4.  Each trajectory worker process is assigned a single scene and executes the following:
    a. Loads the pre-cached semantic point cloud and Faiss index for its scene.
    b. For each trajectory in the scene:
        i.  **Staging:** All required zip files (metadata, images, depth) for
            that trajectory are downloaded (from GCS) or copied (from local)
            to a dedicated temporary directory.
        ii. **Extraction:** All staged zip files are extracted. The original
            zip files are then deleted.
        iii. **Processing:** A generator iterates through each timestep, reading
             the now-local, uncompressed files to produce processed data
             (points, colors, normals, pose, etc.).
        iv. **Packaging:** The worker saves the processed data for each timestep
            and packages the entire trajectory into a .tar archive upon completion.
    c. All temporary directories are automatically cleaned up.
    
The camera order is:
 - lcam_front
 - lcam_right
 - lcam_back
 - lcam_left
 - lcam_top
 - lcam_bottom

python prepare_dataset.py \
    --local_data_root /path/to/tartanground_original \
    --output_dir /path/to/tartanground_processed \
    --missions all \
    --num_pcd_workers 4 \
    --num_workers 4 \
    --debug \
    --log_level INFO
"""

import argparse
import concurrent.futures
import functools
import gc
import importlib
import io
import json
import logging
import multiprocessing as mp
import os
import re
import shutil
import tarfile
import tempfile
import time
import zipfile
from collections import defaultdict
from multiprocessing import cpu_count
from pathlib import Path

import cv2
import faiss
import numpy as np
import open3d as o3d
import torch
from google.cloud import storage
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation
from tqdm import tqdm

# #####################################################################################
# # SCRIPT CONFIGURATION
# #####################################################################################

# Logging is now configured in the main() function based on command-line arguments.

# --- File layout produced by tartanairpy's downloader ---
#   <root>/<scene>/seg_labels.zip
#   <root>/<scene>/<scene>_sem_pcd.zip
#   <root>/<scene>/Data_<vehicle>/<trajectory>/metadata.zip
#   <root>/<scene>/Data_<vehicle>/<trajectory>/image_<camera>.zip
#   <root>/<scene>/Data_<vehicle>/<trajectory>/depth_<camera>.zip
REQUIRED_TRAJECTORY_ZIPS = [
    r"{scene}/Data_{vehicle}/{trajectory}/metadata.zip",
    r"{scene}/{scene}_sem_pcd.zip",
    r"{scene}/seg_labels.zip",
    r"{scene}/Data_{vehicle}/{trajectory}/image_{camera}.zip",
    r"{scene}/Data_{vehicle}/{trajectory}/depth_{camera}.zip",
]
CAMERAS = [
    "lcam_front",
    "lcam_right",
    "lcam_back",
    "lcam_left",
    "lcam_top",
    "lcam_bottom",
]
PROJECTIONS = None

# ####################3################################################################
# # CONSTANTS
# #####################################################################################

BASE_TFORM_CAMERAS = {
    "lcam_front": np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]]),
    "lcam_right": np.array([[-1, 0, 0, 0], [0, 0, -1, 0], [0, -1, 0, 0], [0, 0, 0, 1]]),
    "lcam_back": np.array([[0, 0, -1, 0], [1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]]),
    "lcam_left": np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]]),
    "lcam_top": np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]),
    "lcam_bottom": np.array(
        [[0, -1, 0, 0], [-1, 0, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]]
    ),
}
K = np.array([[320.0, 0.0, 320.0], [0.0, 320.0, 320.0], [0.0, 0.0, 1.0]])

# #####################################################################################
# # DISCOVERY FUNCTIONS (Largely Unchanged)
# #####################################################################################


def find_complete_trajectories(
    filenames: list[str],
) -> dict[str, list[tuple[str, str]]]:
    """
    Parses a list of filenames to find all complete scene/vehicle/trajectory combinations.
    A trajectory is complete if all its required zip files are present.
    """

    def _get_expected_zips_for_trajectory(
        scene: str, vehicle: str, trajectory: str
    ) -> list[str]:
        """Generates all expected zip filenames for a single trajectory."""
        expected = []
        format_map = {"scene": scene, "vehicle": vehicle, "trajectory": trajectory}
        for pattern in REQUIRED_TRAJECTORY_ZIPS:
            if "{camera}" in pattern:
                for cam in CAMERAS:
                    expected.append(pattern.format(camera=cam, **format_map))
            else:
                required_keys = re.findall(r"\{(.*?)\}", pattern)
                sub_map = {key: format_map[key] for key in required_keys}
                expected.append(pattern.format(**sub_map))
        return expected

    # Regex to find potential scene/vehicle/trajectory combos from filenames
    # We only need to match one file type to identify a potential trajectory
    pattern_str = REQUIRED_TRAJECTORY_ZIPS[0]  # Use metadata zip as the key
    regex_str = (
        pattern_str.replace("{scene}", r"(?P<scene>.+?)")
        .replace("{vehicle}", r"(?P<vehicle>.+?)")
        .replace("{trajectory}", r"(?P<trajectory>.+?)")
    )
    compiled_pattern = re.compile(regex_str)

    potential_combos = set()
    for name in filenames:
        match = compiled_pattern.fullmatch(name)
        if match:
            data = match.groupdict()
            potential_combos.add((data["scene"], data["vehicle"], data["trajectory"]))

    # Verify that all required files exist for each potential combo
    filenames_set = set(filenames)
    complete_combos = defaultdict(list)
    for scene, vehicle, trajectory in potential_combos:
        expected_files = _get_expected_zips_for_trajectory(scene, vehicle, trajectory)
        if all(f in filenames_set for f in expected_files):
            complete_combos[scene].append((vehicle, trajectory))

    # Sort the results for consistent processing order
    traj_pattern = re.compile(r"P(?P<trajectory_num>\d+)")
    final_dict = {
        scene: sorted(
            combos,
            key=lambda vt: int(traj_pattern.search(vt[1]).group("trajectory_num")),
        )
        for scene, combos in complete_combos.items()
    }
    return dict(sorted(final_dict.items()))


def discover_missions_gcs(bucket: storage.Bucket, prefix: str) -> dict:
    """Scans a GCS bucket prefix to find all available missions."""
    logging.info(f"Scanning GCS path 'gs://{bucket.name}/{prefix}'...")
    blobs = list(bucket.list_blobs(prefix=f"{prefix.strip('/')}/"))
    prefix_stripped = prefix.strip("/") + "/"
    names = [
        blob.name[len(prefix_stripped) :]
        for blob in blobs
        if blob.name.startswith(prefix_stripped)
    ]
    complete_trajectory_dict = find_complete_trajectories(names)
    if not complete_trajectory_dict:
        raise ValueError("No complete trajectories found in the specified GCS path.")
    num_trajectories = sum(len(v) for v in complete_trajectory_dict.values())
    logging.info(
        f"Found {len(complete_trajectory_dict)} scenes with {num_trajectories} complete trajectories."
    )
    return complete_trajectory_dict


def discover_missions_local(local_path: str) -> dict:
    """Scans a local path to find all available missions."""
    logging.info(f"Scanning local directory '{local_path}'...")
    local_root = Path(local_path)
    all_files = [
        str(Path(root, name).relative_to(local_root))
        for root, _, files in os.walk(local_path)
        for name in files
    ]
    complete_trajectory_dict = find_complete_trajectories(all_files)
    if not complete_trajectory_dict:
        raise ValueError("No complete trajectories found in the specified local path.")
    num_trajectories = sum(len(v) for v in complete_trajectory_dict.values())
    logging.info(
        f"Found {len(complete_trajectory_dict)} scenes with {num_trajectories} complete trajectories."
    )
    return complete_trajectory_dict


# #####################################################################################
# # UTILITY AND TRANSFORMATION FUNCTIONS (Largely Unchanged)
# #####################################################################################


def read_decode_depth(depthpath: str) -> np.ndarray:
    """Reads a 4-channel PNG and decodes it into a float32 depth map."""
    depth_rgba = cv2.imread(depthpath, cv2.IMREAD_UNCHANGED)
    if depth_rgba is None:
        raise FileNotFoundError(f"Could not read depth image at {depthpath}")
    depth = depth_rgba.view("<f4")
    return np.squeeze(depth, axis=-1)


def sample_pixel_values(
    u_coords: np.ndarray,
    v_coords: np.ndarray,
    depth_image: np.ndarray,
    rgb_image: np.ndarray,
    depth_grad_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Samples depth, color values from images at given float coordinates."""
    coords = np.vstack((v_coords, u_coords))
    r = map_coordinates(rgb_image[..., 0], coords, order=1, cval=0)
    g = map_coordinates(rgb_image[..., 1], coords, order=1, cval=0)
    b = map_coordinates(rgb_image[..., 2], coords, order=1, cval=0)
    colors_final = np.vstack((r, g, b)).T
    grad_v, grad_u = np.gradient(depth_image)
    grad_magnitude = np.sqrt(grad_v**2 + grad_u**2)
    sampled_grad_mag = map_coordinates(grad_magnitude, coords, order=1, cval=0)
    is_on_edge = sampled_grad_mag > depth_grad_threshold
    depths_bilinear = map_coordinates(depth_image, coords, order=1, cval=0)
    depths_nearest = map_coordinates(depth_image, coords, order=0, mode="nearest")
    depths_final = np.where(is_on_edge, depths_nearest, depths_bilinear)
    return depths_final, colors_final, sampled_grad_mag


def unproject_pinhole_to_cartesian(
    u_coords: np.ndarray,
    v_coords: np.ndarray,
    depths: np.ndarray,
    K: np.ndarray,
    D: np.ndarray = None,
) -> np.ndarray:
    """Unprojects 2D pinhole camera coordinates into 3D Cartesian coordinates."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    distorted_points = np.vstack((u_coords, v_coords)).T.astype(np.float32)
    if D is not None and np.any(D):
        undistorted = cv2.undistortPoints(
            distorted_points.reshape(-1, 1, 2), K, D, P=K
        ).reshape(-1, 2)
        u_undistorted, v_undistorted = undistorted[:, 0], undistorted[:, 1]
    else:
        u_undistorted, v_undistorted = u_coords, v_coords
    X = (u_undistorted - cx) * depths / fx
    Y = (v_undistorted - cy) * depths / fy
    return np.vstack((X, Y, depths)).T


def level_point_cloud(
    points: np.ndarray, world_tform_base: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotates a point cloud to be level with the world's XY plane."""
    R, t = world_tform_base[:3, :3], world_tform_base[:3, 3]
    forward_vec = R[:, 0]
    heading_vec = np.array([forward_vec[0], forward_vec[1], 0])
    norm = np.linalg.norm(heading_vec)
    x_new = heading_vec / norm if norm > 1e-6 else np.array([1, 0, 0])
    z_new = np.array([0, 0, 1])
    y_new = np.cross(z_new, x_new)
    R_yaw = np.stack([x_new, y_new, z_new], axis=1)
    R_correction = R_yaw.T @ R
    points_aligned = (R_correction @ points.T).T
    world_tform_base_aligned = np.eye(4)
    world_tform_base_aligned[:3, :3], world_tform_base_aligned[:3, 3] = R_yaw, t
    return points_aligned, world_tform_base_aligned, R_correction


def project_lidar_on_images_vectorized(
    pointss: list[np.ndarray],
    base_tform_lidars: list[np.ndarray],
    base_tform_cameras: list[np.ndarray],
    Ks: list[np.ndarray],
    Ds: list[np.ndarray],
    image_width: int,
    image_height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Projects 3D LiDAR points onto multiple 2D images using vectorized transformations."""
    num_images = len(base_tform_cameras)
    all_points_base_h = []
    for points, base_tform_lidar in zip(pointss, base_tform_lidars):
        if points.shape[0] == 0:
            continue
        points_h = np.hstack((points, np.ones((points.shape[0], 1))))
        all_points_base_h.append((base_tform_lidar @ points_h.T).T)

    if not all_points_base_h:
        return np.empty((num_images, 0, 3)), np.empty((0, 3))

    all_points_base_h = np.concatenate(all_points_base_h, axis=0)
    num_points = all_points_base_h.shape[0]
    inv_base_tform_cameras = np.linalg.inv(np.array(base_tform_cameras))
    points_in_cams_h = (inv_base_tform_cameras @ all_points_base_h.T).transpose(0, 2, 1)
    output_projections = np.zeros((num_images, num_points, 3), dtype=np.float32)

    for i in range(num_images):
        points_in_cam = points_in_cams_h[i, :, :3]
        front_mask = points_in_cam[:, 2] > 1e-6
        if not np.any(front_mask):
            continue

        points_to_project = points_in_cam[front_mask].reshape(-1, 1, 3)
        original_indices = np.where(front_mask)[0]

        projected, _ = cv2.projectPoints(
            points_to_project, np.zeros(3), np.zeros(3), Ks[i], Ds[i]
        )
        projected = projected.reshape(-1, 2)

        u, v = projected[:, 0], projected[:, 1]
        bounds_mask = (u >= 0) & (u < image_width) & (v >= 0) & (v < image_height)

        final_indices = original_indices[bounds_mask]
        output_projections[i, final_indices, 0] = 1.0
        output_projections[i, final_indices, 1:] = projected[bounds_mask]

    return output_projections, all_points_base_h[:, :3]


# #####################################################################################
# # CORE DATA GENERATION & WORKFLOW
# #####################################################################################


def get_temp_dir(config: dict) -> Path:
    """Creates and returns a base temporary directory for processing."""
    base_temp_dir = Path(config["output_dir"]) / "temp"
    os.makedirs(base_temp_dir, exist_ok=True)
    return base_temp_dir


def get_cache_dir(config: dict) -> Path:
    """Creates and returns a base cache directory for processed point clouds."""
    base_cache_dir = Path(config["output_dir"]) / "cache"
    os.makedirs(base_cache_dir, exist_ok=True)
    return base_cache_dir


def grid_sample(points: np.ndarray, voxel_size: float):
    """
    Downsamples a point cloud by taking the first point from each voxel
    of a specified size.

    Args:
        points (np.ndarray): The input point cloud, with shape (N, D),
                             where N is the number of points and D is the dimension.
        voxel_size (float): The side length of each voxel.

    Returns:
        tuple[np.ndarray, np.ndarray]:
        - A NumPy array of the downsampled points.
        - A NumPy array of the indices of the sampled points from the
          original array.
    """
    # 1. Compute non-unique grid indices for each point
    grid_indices = np.floor(points / voxel_size).astype(int)

    # 2. Find the indices of the first occurrence of each unique grid index
    _, first_occurrence_indices = np.unique(grid_indices, axis=0, return_index=True)

    # 3. Use these indices to select the points and return them
    sampled_points = points[first_occurrence_indices]

    return sampled_points, first_occurrence_indices


def calculate_nlist(num_points):
    """
    Calculates a dynamic number of centroids (nlist) for Faiss IndexIVFFlat.

    Args:
        num_points (int): The number of points available for training.

    Returns:
        int: A suggested nlist value.
    """
    if num_points < 1000:
        # For very small datasets, a single list is often sufficient.
        # IndexIVFFlat requires at least 1, but a few lists are better.
        return min(4, num_points)

    # Rule 1: Based on Faiss's general recommendation (4*sqrt(N) to 16*sqrt(N))
    # We'll use the lower end of the range for a conservative estimate.
    nlist_suggestion = int(5 * np.sqrt(num_points))

    # Rule 2: Ensure we have at least ~40 points per centroid for good training.
    # This sets an upper bound on nlist based on the training set size.
    nlist_max_for_training = num_points // 40

    # We must satisfy both constraints, so we take the minimum of the two.
    # This ensures our nlist is both effective for searching and trainable.
    nlist = min(nlist_suggestion, nlist_max_for_training)

    # nlist must be at least 1.
    return max(1, nlist)


def compute_pcd_normals(scene: str, config: dict) -> Path:
    """
    Computes normals and Faiss index for a scene's point cloud, caching the result.
    This function is designed to be run in a separate worker process.
    """
    scene_temp_path = get_temp_dir(config)
    cache_path = get_cache_dir(config)
    pcd_cache_path = cache_path / f"{scene}_sem.pcd"
    faiss_index_path = cache_path / f"{scene}_sem_flatl2.faiss"

    logging.info(f"[{scene}] Preparing semantic point cloud...")
    if os.path.exists(pcd_cache_path) and os.path.exists(faiss_index_path):
        logging.info(f"[{scene}] Semantic PCD and index already cached. Skipping.")
        return cache_path

    pcd_zip_name = f"{scene}_sem_pcd.zip"
    pcd_zip_path = scene_temp_path / pcd_zip_name
    if "gcs_bucket" in config:
        client = storage.Client()
        bucket = client.get_bucket(config["gcs_bucket"])
        pcd_blob_name = f"{config['gcs_prefix'].strip('/')}/{scene}/{pcd_zip_name}"
        pcd_blob = bucket.get_blob(pcd_blob_name)
        if not pcd_blob:
            raise FileNotFoundError(f"GCS blob not found: {pcd_blob_name}")
        pcd_blob.download_to_filename(pcd_zip_path)

        # Extract downloaded files
        with zipfile.ZipFile(pcd_zip_path, "r") as zip_ref:
            zip_ref.extractall(scene_temp_path)
    else:
        pcd_source_path = Path(config["local_data_root"]) / scene / pcd_zip_name
        if not pcd_source_path.exists():
            raise FileNotFoundError(f"Local file not found: {pcd_source_path}")

        # Directly extract from the source location to the temporary directory
        with zipfile.ZipFile(pcd_source_path, "r") as zip_ref:
            zip_ref.extractall(scene_temp_path)

    pcd_path = scene_temp_path / f"{scene}_sem.pcd"
    pcd = o3d.io.read_point_cloud(str(pcd_path))

    logging.info(f"[{scene}] Start estimating normals...")
    start_time = time.time()
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(max_nn=30, radius=0.1))
    pcd.orient_normals_towards_camera_location()
    end_time = time.time()
    logging.info(
        f"[{scene}] Normal estimation took {end_time - start_time:.2f} seconds."
    )

    logging.info(f"[{scene}] Semantic PCD and normals computed successfully.")
    _, sample_indices = grid_sample(np.asarray(pcd.points), voxel_size=0.1)
    pcd = pcd.select_by_index(sample_indices)
    o3d.io.write_point_cloud(str(pcd_cache_path), pcd)

    start_time = time.time()
    points = np.asarray(pcd.points).astype("float32")
    num_points, dimension = points.shape[:2]
    quantizer = faiss.IndexFlatL2(dimension)
    nlist = calculate_nlist(num_points)
    cpu_index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_L2)

    logging.info(f"[{scene}] Training index on {points.shape[0]} points ({nlist=})...")
    cpu_index.train(points)

    logging.info(f"[{scene}] Adding points to index...")
    cpu_index.add(points)
    end_time = time.time()
    logging.info(
        f"[{scene}] Faiss CPU index built successfully in {end_time - start_time:.2f} seconds."
    )
    faiss.write_index(cpu_index, str(faiss_index_path))

    return cache_path


def _prepare_scene_pcd(
    scene: str, config: dict, cache_path: Path, scene_temp_path: Path
):
    """Downloads/copies and loads the semantic PCD for a single scene."""
    logging.info(f"[{scene}] Staging and loading semantic point cloud...")
    seg_labels_zip_name = f"seg_labels.zip"
    seg_labels_zip_path = scene_temp_path / seg_labels_zip_name

    if "gcs_bucket" in config:
        client = storage.Client()
        bucket = client.get_bucket(config["gcs_bucket"])
        seg_blob_name = (
            f"{config['gcs_prefix'].strip('/')}/{scene}/{seg_labels_zip_name}"
        )
        seg_blob = bucket.get_blob(seg_blob_name)
        if not seg_blob:
            raise FileNotFoundError(f"GCS blob not found: {seg_blob_name}")
        seg_blob.download_to_filename(seg_labels_zip_path)
        # Extract downloaded files
        with zipfile.ZipFile(seg_labels_zip_path, "r") as zip_ref:
            zip_ref.extractall(scene_temp_path)
    else:
        seg_labels_source_path = (
            Path(config["local_data_root"]) / scene / seg_labels_zip_name
        )
        if not seg_labels_source_path.exists():
            raise FileNotFoundError(f"Local file not found: {seg_labels_source_path}")
        # Directly extract from the source location to the temporary directory
        with zipfile.ZipFile(seg_labels_source_path, "r") as zip_ref:
            zip_ref.extractall(scene_temp_path)

    logging.info(f"[{scene}] Start loading semantic PCD and Faiss Index...")
    start_time = time.time()
    pcd_cache_path = cache_path / f"{scene}_sem.pcd"

    # --- FAISS CHANGE: Load Faiss index from disk ---
    faiss_index_path = cache_path / f"{scene}_sem_flatl2.faiss"
    cpu_index = faiss.read_index(str(faiss_index_path))
    # ------------------------------------------------

    pcd = o3d.io.read_point_cloud(str(pcd_cache_path))

    end_time = time.time()
    logging.info(
        f"[{scene}] Semantic PCD and Faiss index loaded in {end_time - start_time:.2f} seconds."
    )
    normals = np.asarray(pcd.normals)
    normals = (normals / np.linalg.norm(normals, axis=1, keepdims=True)).astype(
        np.float32
    )

    # Load semantic info
    seg_label_map_path = scene_temp_path / "seg_label_map.json"
    with open(seg_label_map_path, "r") as f:
        seg_label_map = json.load(f)
    seg_rgb_path = importlib.resources.files("tartanairpy.tartanair") / "seg_rgbs.txt"
    with open(seg_rgb_path, "r") as f:
        lines = f.readlines()

    # Create the map using a dictionary comprehension for a concise solution
    logging.debug(f"[{scene}] Creating color to class mapping...")
    color_to_class_map = {}
    for class_name, line_index in seg_label_map["name_map"].items():
        if line_index >= len(lines):
            raise IndexError(
                f"Line index {line_index} for class '{class_name}' exceeds available lines in seg_rgbs.txt"
            )
        # The key is the color tuple, the value is the class name
        line = lines[line_index].strip()
        color = tuple(int(channel) for channel in line.split(", "))
        color = np.array(color, dtype=np.uint8)
        # Convert RGB to BGR
        color = color[::-1]
        color_info = {
            "class_index": line_index,
            "color": color,
        }
        color_to_class_map[class_name] = color_info

    colors = (np.asarray(pcd.colors) * 255).astype(np.uint8)
    logging.debug(f"[{scene}] Assigning semantic labels to point cloud...")
    segs = create_segs_performant(colors, color_to_class_map)
    # Check segmentation
    if segs.min() < 0:
        num_unlabeled = np.sum(segs < 0)
        logging.error(
            f"[{scene}] Warning: {num_unlabeled} points were not assigned a semantic label. "
        )
        if segs.min() < -1:
            logging.critical(
                f"[{scene}] Some points have invalid negative labels (< -1). This indicates a serious issue with the color to class mapping. Stopping."
            )
            return None, None, None, None
        else:
            logging.warning(
                f"[{scene}] Since the minimum label is -1, these points are marked as 'unlabeled'."
            )
    segs = segs.astype(np.uint8)

    logging.info(f"[{scene}] Semantic PCD and labels staged successfully.")
    return cpu_index, normals, segs, seg_label_map


def _prepare_trajectory_data(
    scene: str, vehicle: str, trajectory: str, config: dict, base_temp_dir: Path
) -> Path:
    """
    Stages all data for a single trajectory. Downloads from GCS or copies
    from local disk into a temporary directory, then unzips everything.
    Returns the path to the prepared, unzipped data.
    """
    mission_id = f"{scene}_{vehicle}_{trajectory}"
    traj_temp_path = base_temp_dir / mission_id
    os.makedirs(traj_temp_path, exist_ok=True)
    logging.info(f"[{mission_id}] Staging data...")

    # 1. Determine list of required zip files (as relative paths from the data root)
    zip_rel_paths = []
    for pattern in REQUIRED_TRAJECTORY_ZIPS:
        if "{camera}" in pattern:
            for cam in CAMERAS:
                zip_rel_paths.append(
                    pattern.format(
                        scene=scene, vehicle=vehicle, trajectory=trajectory, camera=cam
                    )
                )
        else:
            zip_rel_paths.append(
                pattern.format(scene=scene, vehicle=vehicle, trajectory=trajectory)
            )

    # 2. Download or Copy all zip files to the temporary directory
    if "gcs_bucket" in config:
        client = storage.Client()
        bucket = client.get_bucket(config["gcs_bucket"])
        prefix = config["gcs_prefix"].strip("/")
        for rel_path in zip_rel_paths:
            blob = bucket.get_blob(f"{prefix}/{rel_path}")
            if not blob:
                raise FileNotFoundError(
                    f"Required GCS blob not found: {prefix}/{rel_path}"
                )
            dest = traj_temp_path / os.path.basename(rel_path)
            blob.download_to_filename(dest)
    else:
        local_root = Path(config["local_data_root"])
        for rel_path in zip_rel_paths:
            source_path = local_root / rel_path
            if not source_path.exists():
                raise FileNotFoundError(f"Required local file not found: {source_path}")
            shutil.copy(source_path, traj_temp_path)

    # 3. Unzip all files and then clean up the zips
    for zip_path in traj_temp_path.glob("*.zip"):
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(traj_temp_path)
        os.remove(zip_path)  # Clean up zip file after extraction

    logging.info(f"[{mission_id}] Staging complete.")
    return traj_temp_path


def create_segs_performant(colors: np.ndarray, color_to_class_map: dict) -> np.ndarray:
    """Creates segmentation labels from colors using a performant lookup table approach.

    Args:
        colors (np.ndarray): Nx3 array of uint8 RGB colors
        color_to_class_map (dict): Mapping from class names to color and index info.
            - Keys are class names
            - Values are dicts with keys "color" (np.ndarray of uint8s of shape (3,)) and "class_index" (int)

    Returns:
        np.ndarray: Segmentation labels for each pixel in the input colors.
    """
    num_classes = len(color_to_class_map)
    map_colors_int = np.zeros((num_classes, 3), dtype=np.uint8)
    map_indices = np.zeros(num_classes, dtype=np.int16)
    for i, (_, color_info) in enumerate(color_to_class_map.items()):
        map_colors_int[i] = color_info["color"]
        map_indices[i] = color_info["class_index"]

    # Create a lookup table for fast color to class index mapping
    # Essentially the index into the lookup table is the packed RGB value (key)
    # and the value at that index is the class index (value)
    packed_map_colors = (
        map_colors_int[:, 0].astype(np.uint32) * (256**2)
        + map_colors_int[:, 1].astype(np.uint32) * 256
        + map_colors_int[:, 2].astype(np.uint32)
    )
    max_packed_color = packed_map_colors.max() if len(packed_map_colors) > 0 else 0
    lookup_table = np.full(max_packed_color + 1, -1, dtype=np.int16)
    lookup_table[packed_map_colors] = map_indices

    # Now create the same packed color keys for the input colors
    # and use the lookup table to get class indices
    packed_colors = (
        colors[:, 0].astype(np.uint32) * (256**2)
        + colors[:, 1].astype(np.uint32) * 256
        + colors[:, 2].astype(np.uint32)
    )
    segs = lookup_table[packed_colors]
    return segs


def create_point_cloud_from_images(
    projections: np.ndarray,
    base_tform_cameras: list,
    rgb_paths: list,
    depth_paths: list,
    K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Creates a point cloud by sampling and unprojecting from multiple cameras."""
    num_images, num_points, _ = projections.shape
    source_image_indices = np.full(num_points, -1, dtype=int)
    has_projection_mask = np.any(projections[:, :, 0] == 1.0, axis=0)

    # Assign each 3D point to the first camera it projects into
    if np.any(has_projection_mask):
        first_valid_indices = np.argmax(projections[:, :, 0], axis=0)
        source_image_indices[has_projection_mask] = first_valid_indices[
            has_projection_mask
        ]

    point_coords = np.zeros((num_points, 3), dtype=np.float32)
    point_colors = np.zeros((num_points, 3), dtype=np.uint8)

    for i in range(num_images):
        mask = source_image_indices == i
        if not np.any(mask):
            continue

        depth_img = read_decode_depth(str(depth_paths[i]))
        rgb_img = cv2.cvtColor(cv2.imread(str(rgb_paths[i])), cv2.COLOR_BGR2RGB)

        uv_coords = projections[i, mask, 1:]
        depths, colors, _ = sample_pixel_values(
            uv_coords[:, 0], uv_coords[:, 1], depth_img, rgb_img, 0.4
        )

        coords_camera = unproject_pinhole_to_cartesian(
            uv_coords[:, 0], uv_coords[:, 1], depths, K
        )
        coords_camera_h = np.hstack(
            (coords_camera, np.ones((coords_camera.shape[0], 1)))
        )

        coords_base_h = (base_tform_cameras[i] @ coords_camera_h.T).T
        point_coords[mask] = coords_base_h[:, :3]
        point_colors[mask] = colors

    return point_coords, point_colors


def generate_timestep_data(prepared_data_path: Path, trajectory: str, mission_id: str):
    """
    Generator that yields raw data for each timestep from a prepared, unzipped directory.
    This function is now unified and does not care about the original data source.
    """
    # --- Load trajectory-wide metadata ---
    with open(prepared_data_path / f"{trajectory}_metadata.json", "r") as f:
        num_poses = json.load(f)["num_poses"]

    cam_poses = {name: [] for name in CAMERAS}
    for name in CAMERAS:
        with open(prepared_data_path / f"pose_{name}.txt", "r") as f:
            for line in f:
                pose = np.fromstring(line, dtype=float, sep=" ")
                world_tform_cam = np.eye(4)
                world_tform_cam[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
                world_tform_cam[:3, 3] = pose[:3]
                cam_poses[name].append(world_tform_cam)

    # --- Pre-calculate LiDAR projections (constant for the dataset) ---
    LIDAR_config = [
        {"id": i, "E": -16.0 + i, "flagFlip": True, "resA": 0.18, "offA": 0.0}
        for i in range(32)
    ] + [
        {"id": 32 + i, "E": angle, "flagFlip": True, "resA": 0.18, "offA": 0.0}
        for i, angle in enumerate(np.arange(-30.0, -16.0, 1.5))
    ]

    def spherical_to_cartesian(dist, elev, azim):
        x = dist * np.cos(elev) * np.cos(azim)
        y = dist * np.cos(elev) * np.sin(azim)
        z = dist * np.sin(elev)
        return np.stack((x, y, z), axis=-1)

    points = []
    for azim_deg in np.arange(0, 360, LIDAR_config[0]["resA"]):
        for laser in LIDAR_config:
            xyz = spherical_to_cartesian(
                100.0, np.radians(laser["E"]), np.radians(azim_deg + laser["offA"])
            )
            points.append(xyz.flatten())
    lidar_points = np.array(points, dtype=np.float32)

    global PROJECTIONS
    if PROJECTIONS is None:
        proj_start_time = time.time()
        logging.debug(f"[{mission_id}] Calculating global LiDAR projections...")
        PROJECTIONS, _ = project_lidar_on_images_vectorized(
            [lidar_points],
            [np.eye(4)],
            list(BASE_TFORM_CAMERAS.values()),
            [K] * len(CAMERAS),
            [np.zeros(4)] * len(CAMERAS),
            640,
            640,
        )
        proj_end_time = time.time()
        logging.debug(
            f"[{mission_id}] Global projections calculated in {proj_end_time - proj_start_time:.4f}s"
        )

    # --- Yield data for each timestep ---
    for pose_num in range(num_poses):
        image_paths = {
            name: prepared_data_path / f"image_{name}/{pose_num:06d}_{name}.png"
            for name in CAMERAS
        }
        depth_paths = {
            name: prepared_data_path / f"depth_{name}/{pose_num:06d}_{name}_depth.png"
            for name in CAMERAS
        }

        # Detailed timing for point cloud generation from images
        pcd_gen_start = time.time()
        coords, colors = create_point_cloud_from_images(
            PROJECTIONS,
            list(BASE_TFORM_CAMERAS.values()),
            list(image_paths.values()),
            list(depth_paths.values()),
            K,
        )
        pcd_gen_end = time.time()
        logging.debug(
            f"[{mission_id}:{pose_num:06d}] Raw point cloud creation took {pcd_gen_end - pcd_gen_start:.4f}s"
        )

        # Choose a reference camera for the world to base transformation
        name = "lcam_front"
        base_tform_cam = BASE_TFORM_CAMERAS[name]
        cam_tform_base = np.linalg.inv(base_tform_cam)
        world_tform_cam = cam_poses[name][pose_num]
        # Dont use cam_tform_base
        world_tform_base = world_tform_cam

        yield {
            "pose_num": pose_num,
            "images": {
                name: Image.open(path).convert("RGB")
                for name, path in image_paths.items()
            },
            "coord": coords,
            "color": colors,
            "pose": world_tform_base,
        }


def _process_single_timestep(
    sample: dict,
    gpu_index: faiss.IndexFlatL2,
    seg_normals: np.ndarray,
    segs: np.ndarray,
    mission_id: str,
):
    """Processes a single timestep's data to generate the final outputs."""
    pose_num = sample["pose_num"]
    log_prefix = f"[{mission_id}:{pose_num:06d}]"
    logging.debug(f"{log_prefix} Processing timestep...")

    # --- Step 1: Coordinate System Alignment ---
    t0 = time.time()
    coords_base, world_tform_base = sample["coord"], sample["pose"]
    reflection = np.diag([1, -1, -1, 1])
    original_world_tform_base = world_tform_base.copy()
    world_tform_base = world_tform_base @ reflection
    coords_base_h = np.hstack((coords_base, np.ones((coords_base.shape[0], 1))))
    coord_world = (world_tform_base @ coords_base_h.T).T[:, :3]
    t1 = time.time()
    logging.debug(f"{log_prefix} |-> Coord alignment: {t1 - t0:.4f}s")

    # --- Step 2: Query KD-Tree for Neighbors ---
    # Faiss requires float32 queries
    gpu_index.nprobe = 32
    coord_world_faiss = coord_world.astype("float32")
    _, indices_2d = gpu_index.search(coord_world_faiss, k=1)
    indices = indices_2d.flatten()
    t2 = time.time()
    num_points_index = gpu_index.ntotal
    num_points_query = coord_world.shape[0]
    logging.debug(
        f"{log_prefix} |-> Faiss GPU query: {t2 - t1:.4f}s, {num_points_query} points queried, {num_points_index} points in index"
    )

    # --- Step 3: Get and Transform Normals ---
    normal_seg = seg_normals[indices]
    base_tform_world = np.linalg.inv(world_tform_base)
    normal_base = (base_tform_world[:3, :3] @ normal_seg.T).T
    t3 = time.time()
    logging.debug(f"{log_prefix} |-> Normal transform: {t3 - t2:.4f}s")

    # --- Step 4: Get Segmentation Labels ---
    segs_base = segs[indices]
    t4 = time.time()
    logging.debug(f"{log_prefix} |-> Segmentation lookup: {t4 - t3:.4f}s")

    # --- Step 5: Level Point Cloud and Re-orient Normals ---
    points_aligned, original_world_tform_base_aligned, R_correction = level_point_cloud(
        coords_base, original_world_tform_base
    )
    world_tform_base_aligned = original_world_tform_base_aligned @ reflection
    normal_galigned = (R_correction @ normal_base.T).T
    view_vectors = -points_aligned
    dot_products = np.einsum("ij,ij->i", normal_galigned, view_vectors)
    normal_galigned[dot_products < 0] *= -1
    t5 = time.time()
    logging.debug(f"{log_prefix} |-> Leveling & normal re-orientation: {t5 - t4:.4f}s")

    return {
        "pose_num": sample["pose_num"],
        "pose": world_tform_base_aligned,
        "points": points_aligned,
        "colors": sample["color"],
        "normals": normal_galigned,
        "segments": segs_base,
        "images": sample["images"],
    }


# #####################################################################################
# # ORCHESTRATION & FILE I/O
# #####################################################################################


def process_and_archive_trajectory(
    scene: str,
    vehicle: str,
    trajectory: str,
    config: dict,
    gpu_index: faiss.IndexFlatL2,
    seg_normals: np.ndarray,
    segs: np.ndarray,
    seg_label_map: dict,
):
    """
    Processes a trajectory and writes directly to a final .tar archive,
    avoiding intermediate files. This is the core logic inside the worker.
    """
    mission_id = f"{scene}_{vehicle}_{trajectory}"
    processed_data_dir = Path(config["output_dir"]) / "tartanground_processed"
    final_tar_path = processed_data_dir / f"{mission_id}.tar"

    if final_tar_path.exists():
        logging.info(f"[{mission_id}] Archive already exists. Skipping.")
        return

    # Use a context manager for the temporary trajectory source data
    with tempfile.TemporaryDirectory(dir=get_temp_dir(config)) as traj_temp_dir:
        prepared_data_path = _prepare_trajectory_data(
            scene, vehicle, trajectory, config, Path(traj_temp_dir)
        )

        logging.info(f"[{mission_id}] Processing and archiving to {final_tar_path}...")
        with tarfile.open(final_tar_path, "w") as tar:
            data_generator = generate_timestep_data(
                prepared_data_path, trajectory, mission_id
            )

            for i, raw_sample in enumerate(data_generator):
                frame_start_time = time.time()

                processed_data = _process_single_timestep(
                    raw_sample, gpu_index, seg_normals, segs, mission_id
                )
                processing_end_time = time.time()

                # A. Handle NumPy arrays
                for name, arr in {
                    "pose": processed_data["pose"],
                    "coord": processed_data["points"],
                    "color": processed_data["colors"],
                    "normal": processed_data["normals"],
                    "segment": processed_data["segments"],
                }.items():
                    with io.BytesIO() as buffer:
                        np.save(buffer, arr)
                        buffer.seek(0)
                        tarinfo = tarfile.TarInfo(
                            name=f"{mission_id}/{processed_data['pose_num']}/{name}.npy"
                        )
                        tarinfo.size = len(buffer.getbuffer())
                        tar.addfile(tarinfo, buffer)

                # B. Handle images
                for cam_name, image in processed_data["images"].items():
                    with io.BytesIO() as buffer:
                        image.save(buffer, format="PNG")
                        buffer.seek(0)
                        tarinfo = tarfile.TarInfo(
                            name=f"{mission_id}/{processed_data['pose_num']}/{cam_name}.png"
                        )
                        tarinfo.size = len(buffer.getbuffer())
                        tar.addfile(tarinfo, buffer)

                # C. Handle one-off files (only on the first timestep)
                if i == 0:
                    seg_json_bytes = json.dumps(seg_label_map, indent=2).encode("utf-8")
                    tarinfo = tarfile.TarInfo(name=f"{mission_id}/seg_label_map.json")
                    tarinfo.size = len(seg_json_bytes)
                    tar.addfile(tarinfo, io.BytesIO(seg_json_bytes))

                    global PROJECTIONS
                    with io.BytesIO() as buffer:
                        np.save(buffer, PROJECTIONS)
                        buffer.seek(0)
                        tarinfo = tarfile.TarInfo(name=f"{mission_id}/projections.npy")
                        tarinfo.size = len(buffer.getbuffer())
                        tar.addfile(tarinfo, buffer)

                archiving_end_time = time.time()

                # Log per-frame timing summary
                total_time = archiving_end_time - frame_start_time
                proc_time = processing_end_time - frame_start_time
                arch_time = archiving_end_time - processing_end_time
                logging.debug(
                    f"[{mission_id}:{raw_sample['pose_num']:06d}] Frame processed in {total_time:.4f}s "
                    f"(Proc: {proc_time:.4f}s, Arch: {arch_time:.4f}s)"
                )

    logging.info(f"[{mission_id}] Successfully archived.")


# Per-process variables for caching
WORKER_CONFIG = None
GPU_RESOURCES = None
# A manual cache to hold the currently loaded scene data for a worker
WORKER_SCENE_CACHE = {"scene_name": None, "data": None}


# This function will be called by each worker.
def get_scene_data(scene: str):
    """
    Loads and returns the data for a given scene.
    This function's result is cached on a per-process basis with a max size of 1.
    """
    logging.info(f"[Worker {os.getpid()}] Loading scene '{scene}' data...")
    global WORKER_CONFIG
    config = WORKER_CONFIG
    cache_path = get_cache_dir(config)

    # Lazily initialize the GPU resources once per worker process
    global GPU_RESOURCES
    if GPU_RESOURCES is None:
        logging.info(f"[Worker {os.getpid()}] Initializing Faiss GPU resources...")
        GPU_RESOURCES = faiss.StandardGpuResources()

    # Use a temporary directory for extracting supporting files (like seg_labels.zip)
    # This directory is cleaned up immediately after the data is loaded into memory.
    with tempfile.TemporaryDirectory(dir=get_temp_dir(config)) as scene_temp_dir:
        pcd_data = _prepare_scene_pcd(
            scene=scene,
            config=config,
            cache_path=cache_path,
            scene_temp_path=Path(scene_temp_dir),
        )

    if pcd_data[0] is None:
        raise RuntimeError(f"Failed to load PCD for scene {scene}")

    # --- FAISS CHANGE: Transfer loaded index to GPU ---
    cpu_index, normals, segs, seg_label_map = pcd_data

    logging.info(
        f"[Worker {os.getpid()}] Transferring Faiss index for '{scene}' to GPU..."
    )
    # 2. Define the GPU device ID (0 for the first GPU)
    gpu_device = 0
    # 3. Transfer the CPU index to the GPU
    gpu_index = faiss.index_cpu_to_gpu(GPU_RESOURCES, gpu_device, cpu_index)
    logging.info(f"[Worker {os.getpid()}] Index for '{scene}' is now on GPU.")

    # Return the GPU index instead of the CPU one
    return gpu_index, normals, segs, seg_label_map


def process_trajectory_worker(args_tuple: tuple):
    """
    A self-contained worker that processes a SINGLE trajectory. It uses a
    cache-enabled helper function to load scene data efficiently.
    """
    scene, vehicle, trajectory, config = args_tuple
    mission_id = f"{scene}_{vehicle}_{trajectory}"

    global WORKER_CONFIG
    if WORKER_CONFIG is None:
        WORKER_CONFIG = config

    # --- EXPLICIT CACHE MANAGEMENT ---
    global WORKER_SCENE_CACHE

    # 1. Check if the required scene is already loaded in this worker
    if WORKER_SCENE_CACHE.get("scene_name") != scene:
        # 2. If not, explicitly clean up the old data to free VRAM
        if WORKER_SCENE_CACHE.get("data") is not None:
            old_scene = WORKER_SCENE_CACHE["scene_name"]
            logging.info(
                f"[Worker {os.getpid()}] Evicting '{old_scene}' data. Freeing VRAM..."
            )
            # Deleting the reference to the GPU index is crucial.
            # This triggers its __del__ method, releasing the VRAM.
            del WORKER_SCENE_CACHE["data"]
            WORKER_SCENE_CACHE["data"] = None

        # 2a. Delete the GPU RESOURCES to free up GPU memory
        global GPU_RESOURCES
        if GPU_RESOURCES is not None:
            del GPU_RESOURCES
            GPU_RESOURCES = None  # Will be re-initialized in get_scene_data

        # 3. Load the new scene data
        new_scene_data = get_scene_data(scene)

        # 4. Update the cache
        WORKER_SCENE_CACHE["scene_name"] = scene
        WORKER_SCENE_CACHE["data"] = new_scene_data

    # --- Use the cached scene data ---
    # 1. Get the scene data using the LRU-cached function.
    # This will either load from disk or hit the worker's single-item cache.
    gpu_index, seg_normals, segs, seg_label_map = get_scene_data(scene)

    # 2. Process the trajectory and archive it directly
    process_and_archive_trajectory(
        scene,
        vehicle,
        trajectory,
        config,
        gpu_index,
        seg_normals,
        segs,
        seg_label_map,
    )

    del gpu_index, seg_normals, segs, seg_label_map
    gc.collect()
    torch.cuda.empty_cache()


# #####################################################################################
# RUN LOGIC
# #####################################################################################


def run(args: argparse.Namespace, missions_dict: dict, base_config: dict):
    # --- Phase 1: Prepare all scene-level PCDs in parallel (caching to disk) ---
    logging.info(
        f"--- Starting Phase 1: Caching scene point clouds with {args.num_pcd_workers} workers ---"
    )
    # Create a partial function to pass the config dictionary to each worker call
    pcd_worker_func = functools.partial(compute_pcd_normals, config=base_config)
    scenes = list(missions_dict.keys())

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.num_pcd_workers
    ) as executor:
        # Use tqdm to create a progress bar over the map iterator
        list(
            tqdm(
                executor.map(pcd_worker_func, scenes),
                total=len(scenes),
                desc="Caching Scene PCDs",
            )
        )
    logging.info("--- Phase 1 Complete ---")

    # --- Phase 2: Create a flat list of all trajectory tasks ---
    tasks = []
    for scene, trajectories in missions_dict.items():
        for vehicle, trajectory in trajectories:
            tasks.append((scene, vehicle, trajectory, base_config))

    # --- Execute tasks based on debug flag ---
    if args.debug or len(tasks) <= 1:
        logging.info(f"Running in debug mode ({len(tasks)} trajectories)...")
        for task in tqdm(tasks, desc="Processing Trajectories (Debug)"):
            process_trajectory_worker(task)
    else:
        logging.info(
            f"Starting parallel processing of {len(tasks)} trajectories with {args.num_workers} workers."
        )
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.num_workers
        ) as executor:
            list(
                tqdm(
                    executor.map(process_trajectory_worker, tasks),
                    total=len(tasks),
                    desc="Processing Trajectories",
                )
            )


# #####################################################################################
# # SCRIPT ENTRYPOINT
# #####################################################################################


def main():
    parser = argparse.ArgumentParser(
        description="Process Tartan Ground dataset from a local directory or GCS bucket."
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--local_data_root",
        type=str,
        help="Local root directory containing the raw Tartan Ground scene folders.",
    )
    source_group.add_argument(
        "--gcs_bucket", type=str, help="Google Cloud Storage bucket name."
    )
    parser.add_argument(
        "--gcs_prefix", type=str, default="", help="Path prefix within the GCS bucket."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Local directory to save all processed data.",
    )
    parser.add_argument(
        "--missions",
        nargs="+",
        required=True,
        help="List of missions (e.g., 'NordicHarbor_anymal_P2001'). Use 'all' to scan.",
    )
    parser.add_argument(
        "--num_pcd_workers",
        type=int,
        default=min(4, cpu_count()),
        help="Number of parallel processes for scene PCD preparation.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=min(4, cpu_count()),
        help="Number of parallel processes for trajectory processing.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Run in single-threaded mode for easier debugging.",
    )
    # --- NEW: Argument to control logging verbosity ---
    parser.add_argument(
        "--log_level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Set the logging level.",
    )
    args = parser.parse_args()

    # --- Setup Logging ---
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    # --- Set Multiprocessing Start Method ---
    # Set the start method to 'spawn' to ensure clean CUDA initialization in workers.
    try:
        # Check if the context is already set and if it's what we want
        if mp.get_start_method(allow_none=True) != "spawn":
            mp.set_start_method("spawn", force=True)
            logging.info("Multiprocessing start method set to 'spawn'.")
    except (RuntimeError, ValueError) as e:
        # The context can only be set once. This is to prevent errors if
        # the script is run in an environment where it's already set.
        logging.warning(f"Could not set start method to 'spawn': {e}")
        pass

    # --- Setup Directories ---
    output_dir = Path(args.output_dir)
    temp_base_dir = output_dir / "temp"
    processed_data_dir = output_dir / "tartanground_processed"
    os.makedirs(temp_base_dir, exist_ok=True)
    os.makedirs(processed_data_dir, exist_ok=True)

    # --- Discover missions ---
    missions_dict = defaultdict(list)
    if args.missions == ["all"]:
        if args.gcs_bucket:
            client = storage.Client()
            bucket = client.get_bucket(args.gcs_bucket)
            missions_dict = discover_missions_gcs(bucket, args.gcs_prefix)
        else:
            missions_dict = discover_missions_local(args.local_data_root)
    else:
        for mission_str in args.missions:
            scene, vehicle, trajectory = mission_str.split("_")
            missions_dict[scene].append((vehicle, trajectory))

    if not missions_dict:
        logging.error("No valid missions found or provided. Exiting.")
        return

    # --- Configure and Run Processing ---
    base_config = {"output_dir": str(args.output_dir)}
    if args.gcs_bucket:
        base_config.update(
            {"gcs_bucket": args.gcs_bucket, "gcs_prefix": args.gcs_prefix}
        )
    else:
        base_config["local_data_root"] = args.local_data_root

    # The run function now handles task creation internally.
    run(args=args, missions_dict=missions_dict, base_config=base_config)

    # --- Final Cleanup ---
    if temp_base_dir.exists():
        logging.info("Cleaning up temporary directory...")
        shutil.rmtree(temp_base_dir)

    logging.info("\nAll missions processed successfully!")


if __name__ == "__main__":
    main()
