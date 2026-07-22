#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

"""
Grand Tour Dataset Processing Script

This script automates the fetching, processing, and packaging of the Grand Tour dataset
from Hugging Face. It is designed to handle multiple missions in parallel, producing
a clean, synchronized, and ready-to-use dataset for robotics and computer vision tasks.

Workflow for each mission:
1.  **Fetches** required data (LiDAR, images, metadata) from the Hugging Face Hub.
2.  **Extracts** the data from .tar archives into a temporary local directory.
3.  **Loads and Synchronizes** sensor data streams (DLIO, Livox, Cameras) based on timestamps.
4.  **Processes** each synchronized timestep:
    a. Aggregates and spatially aligns LiDAR point clouds using DLIO poses.
    b. Projects 3D points onto all three camera images to get pixel correspondences.
    c. Colors the point cloud by sampling pixel values from the images.
5.  **Packages** the results for each timestep (points, intensities, colors, projections, images)
    into a single .tar archive per mission.
    
    
python align.py \
    --repo_id leggedrobotics/grand_tour_dataset \
    --local_save_dir /path/data/data/grand_tour/ \
    --missions all \
    --num_workers 6 \
    --max_download_workers 2 \
    --partial
"""

import argparse
import os
import shutil
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool, cpu_count
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
import zarr
from huggingface_hub import HfApi, hf_hub_download
from scipy.spatial.transform import Rotation
from tqdm import tqdm
from zarr import storage

# #####################################################################################
# # UTILITY AND TRANSFORMATION FUNCTIONS
# #####################################################################################


def transform_points(
    transformation_matrix: np.ndarray, points: np.ndarray
) -> np.ndarray:
    """Applies a transformation matrix to a set of 3D points.

    Args:
        transformation_matrix (np.ndarray): 4x4 transformation matrix.
        points (np.ndarray): Array of shape (N, 3) representing N 3D points.

    Returns:
        np.ndarray: Transformed points of shape (N, 3).
    """
    assert transformation_matrix.shape == (4, 4), "Transformation matrix must be 4x4."
    assert points.ndim == 2 and points.shape[1] == 3, "Points must be of shape (N, 3)."

    # Add a column of ones to the points to make them homogeneous
    points_homogeneous = np.hstack([points, np.ones((points.shape[0], 1))])
    transformed_points_h = (transformation_matrix @ points_homogeneous.T).T
    transformed_points = transformed_points_h[:, :3]
    return transformed_points


def homogenous_transformation_matrix_from_qt(
    quaternion: np.ndarray, translation: np.ndarray
) -> np.ndarray:
    """
    Constructs a 4x4 homogeneous transformation matrix from a quaternion and a translation vector.

    Args:
        quaternion (np.ndarray): The quaternion in (x, y, z, w) format.
        translation (np.ndarray): The translation vector (x, y, z).

    Returns:
        np.ndarray: The resulting 4x4 transformation matrix.
    """
    rot = Rotation.from_quat(quaternion, scalar_first=False)
    R_matrix = rot.as_matrix()

    T = np.eye(4)
    T[:3, :3] = R_matrix
    T[:3, 3] = translation
    return T


def homogenous_transformation_matrix(calib_data: dict) -> np.ndarray:
    """
    Generates a 4x4 homogeneous transformation matrix from a calibration data dictionary.

    Args:
        calib_data (dict): Dictionary containing 'rotation' (w, x, y, z) and 'translation' (x, y, z).

    Returns:
        np.ndarray: The resulting 4x4 transformation matrix.
    """
    quaternion = np.array(
        [
            calib_data["rotation"]["x"],
            calib_data["rotation"]["y"],
            calib_data["rotation"]["z"],
            calib_data["rotation"]["w"],
        ]
    )
    translation = np.array(
        [
            calib_data["translation"]["x"],
            calib_data["translation"]["y"],
            calib_data["translation"]["z"],
        ]
    )
    return homogenous_transformation_matrix_from_qt(quaternion, translation)


def project_lidar_on_images_vectorized(
    pointss: list[np.ndarray],
    base_tform_lidars: list[np.ndarray],
    base_tform_cameras: list[np.ndarray],
    Ks: list[np.ndarray],
    Ds: list[np.ndarray],
    image_width: int,
    image_height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Projects a set of 3D LiDAR points onto multiple 2D images using vectorized transformations.

    Args:
        pointss: A list of NumPy arrays, each representing 3D points from a LiDAR.
        base_tform_lidars: A list of 4x4 transformation matrices for each LiDAR.
        base_tform_cameras: A list of 4x4 transformation matrices for each camera.
        Ks: A list of 3x3 camera intrinsic matrices.
        Ds: A list of 4x1 vectors of fisheye distortion coefficients.
        image_width: The width of the images.
        image_height: The height of the images.

    Returns:
        A tuple containing:
        - output_projections: An array of shape (num_images, num_points, 3) where each
          entry is [valid_flag, u, v].
        - all_points_base: An array of shape (num_points, 3) containing all points
          aggregated in the base frame.
    """
    num_images = len(base_tform_cameras)
    if not (num_images == len(Ks) == len(Ds)):
        raise ValueError(
            "The number of camera poses, intrinsic matrices, and distortion vectors must be the same."
        )

    # 1. Aggregate points from all LiDARs into a single array in the base frame
    all_points_base_h = []
    for points, base_tform_lidar in zip(pointss, base_tform_lidars):
        if points.shape[0] == 0:
            continue
        points_h = np.hstack((points, np.ones((points.shape[0], 1))))
        points_base_h = (base_tform_lidar @ points_h.T).T
        all_points_base_h.append(points_base_h)

    if not all_points_base_h:
        return np.empty((num_images, 0, 3), dtype=np.float32), np.empty(
            (0, 3), dtype=np.float32
        )

    all_points_base_h = np.concatenate(all_points_base_h, axis=0)
    num_points = all_points_base_h.shape[0]
    all_points_base = all_points_base_h[:, :3]

    # 2. Vectorized Transformation to all Camera Frames
    inv_base_tform_cameras = np.linalg.inv(np.array(base_tform_cameras))
    # Shape: (num_images, num_points, 4)
    points_in_all_cameras_h = (inv_base_tform_cameras @ all_points_base_h.T).transpose(
        0, 2, 1
    )
    points_in_all_cameras = points_in_all_cameras_h[..., :3]

    # 3. Initialize output array and projection parameters
    output_projections = np.zeros((num_images, num_points, 3), dtype=np.float32)
    rvec = np.zeros(3)
    tvec = np.zeros(3)

    # 4. Loop through images to perform projection and filtering
    for i in range(num_images):
        points_in_cam_frame = points_in_all_cameras[i]
        K_i, D_i = Ks[i], Ds[i]

        front_mask = points_in_cam_frame[:, 2] > 0
        points_to_project = points_in_cam_frame[front_mask]
        original_indices = np.where(front_mask)[0]

        if points_to_project.shape[0] == 0:
            continue

        projected_points, _ = cv2.fisheye.projectPoints(
            points_to_project.reshape(-1, 1, 3), rvec, tvec, K_i, D_i
        )
        projected_points = projected_points.reshape(-1, 2)

        u, v = projected_points[:, 0], projected_points[:, 1]
        bounds_mask = (u >= 0) & (u < image_width) & (v >= 0) & (v < image_height)

        final_uv = projected_points[bounds_mask]
        final_indices = original_indices[bounds_mask]

        # Mark as valid and store coordinates
        output_projections[i, final_indices, 0] = 1.0
        output_projections[i, final_indices, 1:] = final_uv

    return output_projections, all_points_base


def create_colored_point_cloud(
    projections: np.ndarray, image_paths: list[str]
) -> np.ndarray:
    """
    Creates a colored point cloud from projection data. Points are colored based on
    the pixel they project onto. If a point doesn't project into any image, it is
    colored black. If it projects into multiple, the color from the image with the
    lowest index is used.

    Args:
        projections: Output from project_lidar_on_images_vectorized.
        points: The original array of LiDAR points (for XYZ data).
        image_paths: A list of paths to the image files for color sampling.

    Returns:
        A NumPy array of shape (num_points, 3) representing the RGB colors.
    """
    num_images, num_points, _ = projections.shape

    # Determine the source image for each point ("first valid" rule)
    source_image_indices = np.full(num_points, -1, dtype=int)
    has_projection_mask = np.any(projections[:, :, 0] == 1.0, axis=0)

    if np.any(has_projection_mask):
        first_valid_indices = np.argmax(projections[:, :, 0], axis=0)
        source_image_indices[has_projection_mask] = first_valid_indices[
            has_projection_mask
        ]

    colors_rgb = np.zeros((num_points, 3), dtype=np.uint8)

    # Loop through each image, load it once, and color all points assigned to it
    for i in range(num_images):
        points_from_this_image_mask = source_image_indices == i
        if not np.any(points_from_this_image_mask):
            continue

        image = cv2.imread(str(image_paths[i]))
        if image is None:
            print(
                f"Warning: Could not load image {image_paths[i]}. Points will be black."
            )
            continue

        # Get the ACTUAL image dimensions for a robust bounds check
        image_height, image_width, _ = image.shape
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Get the (u, v) coordinates for this subset of points
        uv_coords = projections[i, points_from_this_image_mask, 1:].astype(int)
        u, v = uv_coords[:, 0], uv_coords[:, 1]

        # **FIX: Add a robust bounds check before indexing**
        # This ensures all coordinates are strictly within the loaded image's dimensions.
        in_bounds_mask = (u < image_width) & (v < image_height) & (u >= 0) & (v >= 0)

        # Apply the mask to get only the valid coordinates and their original indices
        u_valid = u[in_bounds_mask]
        v_valid = v[in_bounds_mask]

        # Get the indices of the points that are in bounds
        original_indices = np.where(points_from_this_image_mask)[0]
        final_indices_to_color = original_indices[in_bounds_mask]

        if final_indices_to_color.size == 0:
            continue

        # Sample the colors from the image using only valid coordinates
        point_colors = image_rgb[v_valid, u_valid]

        # Assign these sampled colors to the correct rows in our main color array
        colors_rgb[final_indices_to_color] = point_colors

    return colors_rgb


# #####################################################################################
# # New helper function for threaded downloading
# #####################################################################################
def download_file(args):
    """Helper function to download a single file using hf_hub_download."""
    repo_id, file_path, local_dir = args
    hf_hub_download(
        repo_id=repo_id,
        filename=file_path,
        local_dir=local_dir,
        force_download=False,  # This is important for caching
        repo_type="dataset",
    )
    return file_path  # Return the path to show progress


# #####################################################################################
# # MISSION PROCESSING WORKER
# #####################################################################################


def process_mission(args):
    """
    Main worker function to process a single mission.
    """
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["HF_DATASETS_DISABLE_PROGRESS_BARS"] = "1"

    mission, repo_id, local_save_dir, max_download_workers = args
    print(f"Starting processing for mission: {mission}")

    # 1. --- Setup Directories ---
    base_dir = Path(local_save_dir)
    hf_cache_dir = base_dir / "huggingface"
    zarr_cache_dir = base_dir / "zarr" / mission
    output_dir = base_dir / "grandtour_original"
    mission_output_dir = output_dir / mission
    final_tar_path = output_dir / f"{mission}.tar"

    if final_tar_path.exists():
        print(
            f"Output file {final_tar_path} already exists. Skipping mission {mission}."
        )
        return

    os.makedirs(hf_cache_dir, exist_ok=True)
    os.makedirs(zarr_cache_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    if os.path.exists(mission_output_dir):
        shutil.rmtree(mission_output_dir)
    os.makedirs(mission_output_dir)

    # 2. --- Fetch Data from Hugging Face ---
    print(f"[{mission}] Fetching data from Hugging Face...")
    api = HfApi()
    all_repo_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")

    desired_data_sensors = {
        "dlio_hesai_points_undistorted.tar",
        "dlio_tf.tar",
        "livox_points_undistorted.tar",
        "hdr_left.tar",
        "hdr_front.tar",
        "hdr_right.tar",
    }
    desired_image_sensors = {"hdr_left.tar", "hdr_front.tar", "hdr_right.tar"}

    files_to_download = []
    for file_path in all_repo_files:
        # Rule 1: Download specific files in data/
        if file_path.startswith(f"{mission}/data/"):
            file_name = os.path.basename(file_path)
            if file_name in desired_data_sensors:
                files_to_download.append(file_path)

        # Rule 2: Download everything in metadata/
        elif file_path.startswith(f"{mission}/metadata/"):
            files_to_download.append(file_path)

        # Rule 3: Download specific files from images/
        elif file_path.startswith(f"{mission}/images/"):
            file_name = os.path.basename(file_path)
            if file_name in desired_image_sensors:
                files_to_download.append(file_path)

    download_tasks = [(repo_id, file, hf_cache_dir) for file in files_to_download]

    print(
        f"[{mission}] Downloading {len(download_tasks)} files using {max_download_workers} threads..."
    )
    with ThreadPoolExecutor(max_workers=max_download_workers) as executor:
        # Use tqdm to show progress as each future completes
        results = list(
            tqdm(
                executor.map(download_file, download_tasks),
                total=len(download_tasks),
                desc=f"[{mission}] Downloading",
            )
        )

    # 3. --- Extract and Prepare Data ---
    print(f"[{mission}] Extracting archives...")
    mission_hf_path = hf_cache_dir / mission
    for subdir_name in ["data", "images", "metadata"]:
        source_subdir = mission_hf_path / subdir_name
        if not source_subdir.exists():
            continue

        target_subdir = zarr_cache_dir / subdir_name
        os.makedirs(target_subdir, exist_ok=True)

        for item in os.listdir(source_subdir):
            source_item_path = source_subdir / item
            if item.endswith(".tar"):
                with tarfile.open(source_item_path) as tar:
                    tar.extractall(path=target_subdir)
            elif item.endswith(".yaml"):
                shutil.copy2(source_item_path, target_subdir / item)

    # 4. --- Load Data into Memory ---
    print(f"[{mission}] Loading data into memory...")
    store = storage.LocalStore(zarr_cache_dir / "data")
    mission_root = zarr.group(store=store, zarr_version=2)
    metadata_dir = zarr_cache_dir / "metadata"

    # Load and process DLIO data
    dlio_hesai_timestamp = (
        mission_root["dlio_hesai_points_undistorted/timestamp"][:] * 1e9
    ).astype(np.int64)
    dlio_points_all = mission_root["dlio_hesai_points_undistorted/points"][:]
    dlio_intensities_all = mission_root["dlio_hesai_points_undistorted/intensity"][:]
    dlio_valid = mission_root["dlio_hesai_points_undistorted/valid"][:]
    dlio_hesai_df = (
        pd.DataFrame(
            {
                "timestamp": dlio_hesai_timestamp,
                "dlio_points": [p[: v[0]] for p, v in zip(dlio_points_all, dlio_valid)],
                "dlio_intensities": [
                    i[: v[0]] for i, v in zip(dlio_intensities_all, dlio_valid)
                ],
            }
        )
        .set_index("timestamp")
        .sort_index()
    )

    dlio_tf_df = (
        pd.DataFrame(
            {
                "timestamp": (mission_root["dlio_tf/timestamp"][:] * 1e9).astype(
                    np.int64
                ),
                "dlio_tf_rotation": list(mission_root["dlio_tf/rotation"][:]),
                "dlio_tf_translation": list(mission_root["dlio_tf/translation"][:]),
            }
        )
        .set_index("timestamp")
        .sort_index()
    )

    # Load and process Livox data
    livox_timestamp = (
        mission_root["livox_points_undistorted/timestamp"][:] * 1e9
    ).astype(np.int64)
    livox_points_all = mission_root["livox_points_undistorted/points"][:]
    livox_intensities_all = mission_root["livox_points_undistorted/intensity"][:]
    livox_valid = mission_root["livox_points_undistorted/valid"][:]
    livox_df = (
        pd.DataFrame(
            {
                "timestamp": livox_timestamp,
                "livox_points": [
                    p[: v[0]] for p, v in zip(livox_points_all, livox_valid)
                ],
                "livox_intensities": [
                    i[: v[0]] for i, v in zip(livox_intensities_all, livox_valid)
                ],
            }
        )
        .set_index("timestamp")
        .sort_index()
    )

    # Load and process HDR camera data
    hdr_dfs = {}
    for name in ["front", "left", "right"]:
        hdr_name = f"hdr_{name}"
        timestamps = (mission_root[f"{hdr_name}/timestamp"][:] * 1e9).astype(np.int64)
        image_paths = sorted((zarr_cache_dir / "images" / hdr_name).glob("*.jpeg"))
        if len(timestamps) != len(image_paths):
            print(
                f"[{mission}] Warning: Mismatch in timestamps ({len(timestamps)}) and images ({len(image_paths)}) for {hdr_name}. Skipping this camera."
            )
            continue
        hdr_dfs[hdr_name] = (
            pd.DataFrame(
                {
                    "timestamp": timestamps,
                    f"{hdr_name}_image_path": image_paths,
                }
            )
            .set_index("timestamp")
            .sort_index()
        )

    # 5. --- Synchronize DataFrames ---
    print(f"[{mission}] Synchronizing sensor data...")
    tolerance = int(50 * 1e6)  # 50 ms in nanoseconds
    merged_df = dlio_hesai_df

    secondary_dfs = {"dlio_tf": dlio_tf_df, "livox": livox_df, **hdr_dfs}

    for name, df in secondary_dfs.items():
        merged_df = pd.merge_asof(
            left=merged_df,
            right=df,
            left_index=True,
            right_index=True,
            direction="nearest",
            tolerance=tolerance,
        )
    merged_df.dropna(inplace=True)
    print(f"[{mission}] Found {len(merged_df)} synchronized timesteps.")

    # 6. --- Load Calibration and Transformation Matrices ---
    print(f"[{mission}] Loading calibration data...")
    # Load LiDAR extrinsics
    with open(metadata_dir / "dlio_hesai_points_undistorted.yaml", "r") as f:
        dlio_calib = yaml.safe_load(f)["transform"]
    with open(metadata_dir / "livox_points_undistorted.yaml", "r") as f:
        livox_calib = yaml.safe_load(f)["transform"]

    dlio_tform_base = homogenous_transformation_matrix(dlio_calib)
    livox_tform_base = homogenous_transformation_matrix(livox_calib)

    base_tform_dlio = np.linalg.inv(dlio_tform_base)
    base_tform_livox = np.linalg.inv(livox_tform_base)

    # Load camera extrinsics and intrinsics
    hdr_matrices = {}
    for name in ["front", "left", "right"]:
        hdr_name = f"hdr_{name}"
        with open(metadata_dir / f"{hdr_name}.yaml", "r") as f:
            extrinsics = yaml.safe_load(f)["transform"]
        with open(metadata_dir / f"{hdr_name}_caminfo.yaml", "r") as f:
            intrinsics = yaml.safe_load(f)["camera_info"]

        camera_tform_base = homogenous_transformation_matrix(extrinsics)
        base_tform_camera = np.linalg.inv(camera_tform_base)

        hdr_matrices[hdr_name] = {
            "base_tform_camera": base_tform_camera,
            "K": np.array(intrinsics["K"]).reshape(3, 3),
            "D": np.array(intrinsics["D"]),
            "width": intrinsics["width"],
            "height": intrinsics["height"],
        }

    # 7. --- Per-Sample Processing and Saving ---
    print(f"[{mission}] Processing {len(merged_df)} samples...")
    for timestamp, row in tqdm(
        merged_df.iterrows(),
        total=len(merged_df),
        desc=f"[{mission}] Processing samples",
    ):
        sample_output_dir = mission_output_dir / str(timestamp)
        os.makedirs(sample_output_dir, exist_ok=True)

        # Aggregate points and prepare for projection
        pointss = [row["dlio_points"], row["livox_points"]]
        intensitiess = [row["dlio_intensities"], row["livox_intensities"]]
        base_tform_lidars = [base_tform_dlio, base_tform_livox]

        image_paths = {}
        base_tform_cameras, Ks, Ds = [], [], []
        for idx, cam_name in enumerate(["front", "left", "right"]):
            hdr_name = f"hdr_{cam_name}"
            if f"{hdr_name}_image_path" not in row:
                continue

            key = f"{idx}_{hdr_name}"
            image_paths[key] = row[f"{hdr_name}_image_path"]
            base_tform_cameras.append(hdr_matrices[hdr_name]["base_tform_camera"])
            Ks.append(hdr_matrices[hdr_name]["K"])
            Ds.append(hdr_matrices[hdr_name]["D"])

        projections, points_base = project_lidar_on_images_vectorized(
            pointss=pointss,
            base_tform_lidars=base_tform_lidars,
            base_tform_cameras=base_tform_cameras,
            Ks=Ks,
            Ds=Ds,
            image_width=hdr_matrices["hdr_front"]["width"],
            image_height=hdr_matrices["hdr_front"]["height"],
        )
        projections = projections.astype(np.int32)

        image_paths_list = list(image_paths.values())
        colors_rgb = create_colored_point_cloud(projections, image_paths_list)

        # Get DLIO pose for spatial alignment
        dlio_tform_world = homogenous_transformation_matrix_from_qt(
            row["dlio_tf_rotation"], row["dlio_tf_translation"]
        )
        base_tform_world = base_tform_dlio @ dlio_tform_world
        world_tform_base = np.linalg.inv(base_tform_world)

        # The problem is that all the points are currently flipped along
        # the y- and z-axis, so we need to apply a correction.
        flip_rotation = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        points_base = transform_points(flip_rotation, points_base)
        # Apply the same transformation to the world_tform_base so as to
        # cancel out the flip.
        world_tform_base = world_tform_base @ flip_rotation

        # Save processed data
        np.save(sample_output_dir / "pose.npy", world_tform_base)
        np.save(sample_output_dir / "points.npy", points_base)
        np.save(sample_output_dir / "intensities.npy", np.concatenate(intensitiess))
        np.save(sample_output_dir / "colors.npy", colors_rgb)
        np.save(sample_output_dir / "projections.npy", projections)
        for image_name, path in image_paths.items():
            shutil.copy(path, sample_output_dir / f"{image_name}.jpeg")

    # 8. --- Final Archiving and Cleanup ---
    print(f"[{mission}] Creating final archive...")
    with tarfile.open(final_tar_path, "w") as tar:
        tar.add(mission_output_dir, arcname=mission)

    print(f"[{mission}] Cleaning up temporary files...")
    shutil.rmtree(mission_output_dir)
    shutil.rmtree(zarr_cache_dir)

    print(f"Successfully processed mission: {mission}. Output at: {final_tar_path}")


# #####################################################################################
# # SCRIPT ENTRYPOINT AND PARALLEL ORCHESTRATOR
# #####################################################################################


def main():
    """
    Parses command-line arguments and orchestrates the parallel processing of missions.
    """
    parser = argparse.ArgumentParser(
        description="Process Grand Tour dataset from Hugging Face."
    )
    parser.add_argument(
        "--repo_id",
        type=str,
        default="leggedrobotics/grand_tour_dataset",
        help="Hugging Face repository ID.",
    )
    parser.add_argument(
        "--local_save_dir",
        type=str,
        required=True,
        help="Local base directory to save all downloaded and processed data.",
    )
    parser.add_argument(
        "--missions",
        nargs="+",
        required=True,
        help="A list of mission IDs to process (e.g., 2024-11-02-17-18-32).",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=min(4, cpu_count()),
        help="Number of parallel processes to use.",
    )
    parser.add_argument(
        "--max_download_workers",
        type=int,
        default=8,
        help="Maximum number of download workers to use.",
    )
    parser.add_argument(
        "--partial",
        action="store_true",
        default=False,
        help="If set, download and process only the first mission.",
    )
    args = parser.parse_args()

    # --- Read missions from Hugging Face if 'all' is specified ---
    if args.missions == ["all"]:
        print(f"Detecting all available missions in repository '{args.repo_id}'...")
        try:
            api = HfApi()
            repo_files = api.list_repo_files(repo_id=args.repo_id, repo_type="dataset")

            # Extract top-level directory names (mission IDs) from all file paths
            # A set automatically handles duplicates.
            all_missions = sorted(
                list(
                    {
                        file_path.split("/")[0]
                        for file_path in repo_files
                        if "/" in file_path and not file_path.startswith(".")
                    }
                )
            )

            if not all_missions:
                print(
                    "Could not find any missions in the repository. Please check the repo ID and structure."
                )
                return

            print(
                f"Found {len(all_missions)} missions. Preparing to process all of them."
            )
            args.missions = all_missions

        except Exception as e:
            print(f"Error fetching mission list from Hugging Face Hub: {e}")
            return

    # --- Limit to a single mission if --partial is set ---
    if args.partial:
        args.missions = args.missions[:1]
        print(f"Partial mode: processing only mission '{args.missions[0]}'.")

    # Prepare arguments for each mission process
    tasks = [
        (mission, args.repo_id, args.local_save_dir, args.max_download_workers)
        for mission in args.missions
    ]

    start_time = time.time()

    # Use a multiprocessing Pool to run tasks in parallel
    print(
        f"Starting parallel processing for {len(tasks)} mission(s) with {args.num_workers} workers..."
    )
    with Pool(processes=args.num_workers) as pool:
        pool.map(process_mission, tasks)

    end_time = time.time()
    print(f"\nAll missions processed in {end_time - start_time:.2f} seconds.")


if __name__ == "__main__":
    main()
