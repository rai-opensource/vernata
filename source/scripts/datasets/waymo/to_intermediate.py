# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
"""
Preprocessing Script for Waymo Open Dataset (Modified for Webdataset Output and Local Storage)

Original Author: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com)
Modifications:
 - Use a single-pass webdataset output with indexing.
 - Save point cloud projections (c_proj.npy).
 - Refine logging and add command-line controls.
 - Support reading .tfrecord files from GCS or local disk.

Please cite the original work if the code is helpful to you.

--- USAGE ---

# Option A: Read .tfrecord files from a local directory
python to_intermediate.py \
    --source_local_dir "/path/to/waymo_tfrecords" \
    --output_dir "/path/to/waymo" \
    --splits training validation \
    --num_workers 16 \
    --grid_size 0.1 \
    --verbose

# Option B: Read .tfrecord files from GCS
# 1. Authenticate with Google Cloud
# gcloud auth application-default login --no-launch-browser
python to_intermediate.py \
    --source_gcs_bucket "waymo_open_dataset_v_1_4_3" \
    --source_gcs_prefix "individual_files" \
    --output_dir "/path/to/waymo" \
    --splits training validation \
    --num_workers 16 \
    --grid_size 0.1 \
    --verbose
"""

import gc
import os
import time
import warnings

# IMPORTANT: Set log levels BEFORE importing TensorFlow/Torch to suppress noisy logs
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # Suppress C++ level logs
warnings.filterwarnings("ignore", category=DeprecationWarning)

import argparse
import io
import logging
import multiprocessing as mp
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

# --- SENSOR DATA Imports ---
from open3d.geometry import KDTreeSearchParamHybrid, PointCloud
from open3d.utility import Vector3dVector
from PIL import Image

# Set up the main logger
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.WARNING, format="%(asctime)s - %(levelname)s - %(message)s"
)
# Suppress verbose Python logs from other libraries
logging.getLogger("tensorflow").setLevel(logging.ERROR)
logging.getLogger("google.auth").setLevel(logging.ERROR)
logging.getLogger("google.cloud").setLevel(logging.ERROR)
logging.getLogger("PIL").setLevel(logging.WARNING)


import numpy as np
import tensorflow.compat.v1 as tf
import webdataset as wds

try:
    from google.cloud import storage as gcs_storage
except ImportError:
    gcs_storage = None
from tqdm import tqdm
from waymo_open_dataset import dataset_pb2 as open_dataset
from waymo_open_dataset.utils import frame_utils, range_image_utils, transform_utils


def grid_downsample_mask(
    points: np.ndarray, grid_size: float, min_bound: np.ndarray, max_bound: np.ndarray
):
    """
    Crops and downsamples a point cloud with a consistent return order.
    """
    crop_mask = np.all((points >= min_bound) & (points <= max_bound), axis=1)
    original_indices = np.where(crop_mask)[0]
    cropped_points = points[crop_mask]

    if len(cropped_points) == 0:
        return np.array([]).reshape(0, 3), np.zeros(len(points), dtype=bool)

    scaled_coords = cropped_points / grid_size
    grid_coords = np.floor(scaled_coords).astype(int)
    grid_coords -= grid_coords.min(0)

    max_coords = grid_coords.max(0) + 1
    hash_key = (
        grid_coords[:, 0].astype(np.int64) * max_coords[1] + grid_coords[:, 1]
    ) * max_coords[2] + grid_coords[:, 2]

    idx_sort = np.argsort(hash_key)
    sorted_hash_key = hash_key[idx_sort]

    _, unique_indices, counts = np.unique(
        sorted_hash_key, return_index=True, return_counts=True
    )

    random_offsets = (np.random.rand(len(counts)) * counts).astype(int)
    selected_sorted_indices = unique_indices + random_offsets
    kept_indices_in_cropped = idx_sort[selected_sorted_indices]

    final_kept_indices = original_indices[kept_indices_in_cropped]
    final_mask = np.zeros(len(points), dtype=bool)
    final_mask[final_kept_indices] = True

    # THE FIX: Create downsampled points from the final mask to ensure
    # the order is consistent with applying the mask to the original array.
    downsampled_points = points[final_mask]

    return downsampled_points, final_mask


# =================================================================================
# Original Waymo Parsing Functions (Unchanged)
# =================================================================================
def create_lidar_and_projections(frame):
    (
        range_images,
        camera_projections,
        segmentation_labels,
        range_image_top_pose,
    ) = frame_utils.parse_range_image_and_camera_projection(frame)
    points_r1_list, cp_points_r1_list, _ = convert_range_image_to_point_cloud(
        frame,
        range_images,
        camera_projections,
        range_image_top_pose,
        ri_index=0,
        keep_polar_features=True,
    )
    points_r2_list, cp_points_r2_list, _ = convert_range_image_to_point_cloud(
        frame,
        range_images,
        camera_projections,
        range_image_top_pose,
        ri_index=1,
        keep_polar_features=True,
    )
    points_all_r1 = (
        np.concatenate(points_r1_list, axis=0) if points_r1_list else np.empty((0, 6))
    )
    cp_points_all_r1 = (
        np.concatenate(cp_points_r1_list, axis=0)
        if cp_points_r1_list
        else np.empty((0, 6))
    )
    points_all_r2 = (
        np.concatenate(points_r2_list, axis=0) if points_r2_list else np.empty((0, 6))
    )
    cp_points_all_r2 = (
        np.concatenate(cp_points_r2_list, axis=0)
        if cp_points_r2_list
        else np.empty((0, 6))
    )
    points_data_combined = np.concatenate([points_all_r1, points_all_r2], axis=0)
    cp_data_combined = np.concatenate([cp_points_all_r1, cp_points_all_r2], axis=0)
    return points_data_combined, cp_data_combined


def create_label(frame):
    (
        range_images,
        camera_projections,
        segmentation_labels,
        range_image_top_pose,
    ) = frame_utils.parse_range_image_and_camera_projection(frame)
    point_labels = convert_range_image_to_point_cloud_labels(
        frame, range_images, segmentation_labels
    )
    point_labels_ri2 = convert_range_image_to_point_cloud_labels(
        frame, range_images, segmentation_labels, ri_index=1
    )
    point_labels_all = (
        np.concatenate(point_labels, axis=0) if point_labels else np.empty((0, 2))
    )
    point_labels_all_ri2 = (
        np.concatenate(point_labels_ri2, axis=0)
        if point_labels_ri2
        else np.empty((0, 2))
    )
    if point_labels_all.shape[0] == 0 and point_labels_all_ri2.shape[0] == 0:
        return np.empty((0, 2))
    point_labels_all = np.concatenate([point_labels_all, point_labels_all_ri2], axis=0)
    return point_labels_all


def convert_range_image_to_cartesian(
    frame, range_images, range_image_top_pose, ri_index=0, keep_polar_features=False
):
    cartesian_range_images = {}
    frame_pose = tf.convert_to_tensor(
        value=np.reshape(np.array(frame.pose.transform), [4, 4])
    )
    range_image_top_pose_tensor = tf.reshape(
        tf.convert_to_tensor(value=range_image_top_pose.data),
        range_image_top_pose.shape.dims,
    )
    range_image_top_pose_tensor_rotation = transform_utils.get_rotation_matrix(
        range_image_top_pose_tensor[..., 0],
        range_image_top_pose_tensor[..., 1],
        range_image_top_pose_tensor[..., 2],
    )
    range_image_top_pose_tensor_translation = range_image_top_pose_tensor[..., 3:]
    range_image_top_pose_tensor = transform_utils.get_transform(
        range_image_top_pose_tensor_rotation, range_image_top_pose_tensor_translation
    )
    for c in frame.context.laser_calibrations:
        range_image = range_images[c.name][ri_index]
        if len(c.beam_inclinations) == 0:
            beam_inclinations = range_image_utils.compute_inclination(
                tf.constant([c.beam_inclination_min, c.beam_inclination_max]),
                height=range_image.shape.dims[0],
            )
        else:
            beam_inclinations = tf.constant(c.beam_inclinations)
        beam_inclinations = tf.reverse(beam_inclinations, axis=[-1])
        extrinsic = np.reshape(np.array(c.extrinsic.transform), [4, 4])
        range_image_tensor = tf.reshape(
            tf.convert_to_tensor(value=range_image.data), range_image.shape.dims
        )
        pixel_pose_local = None
        frame_pose_local = None
        if c.name == open_dataset.LaserName.TOP:
            pixel_pose_local = range_image_top_pose_tensor
            pixel_pose_local = tf.expand_dims(pixel_pose_local, axis=0)
            frame_pose_local = tf.expand_dims(frame_pose, axis=0)
        range_image_cartesian = range_image_utils.extract_point_cloud_from_range_image(
            tf.expand_dims(range_image_tensor[..., 0], axis=0),
            tf.expand_dims(extrinsic, axis=0),
            tf.expand_dims(tf.convert_to_tensor(value=beam_inclinations), axis=0),
            pixel_pose=pixel_pose_local,
            frame_pose=frame_pose_local,
        )
        range_image_cartesian = tf.squeeze(range_image_cartesian, axis=0)
        if keep_polar_features:
            range_image_cartesian = tf.concat(
                [range_image_tensor[..., 0:3], range_image_cartesian], axis=-1
            )
        cartesian_range_images[c.name] = range_image_cartesian
    return cartesian_range_images


def convert_range_image_to_point_cloud(
    frame,
    range_images,
    camera_projections,
    range_image_top_pose,
    ri_index=0,
    keep_polar_features=False,
):
    calibrations = sorted(frame.context.laser_calibrations, key=lambda c: c.name)
    points, cp_points = [], []
    cartesian_range_images = convert_range_image_to_cartesian(
        frame, range_images, range_image_top_pose, ri_index, keep_polar_features
    )
    for c in calibrations:
        range_image = range_images[c.name][ri_index]
        range_image_tensor = tf.reshape(
            tf.convert_to_tensor(value=range_image.data), range_image.shape.dims
        )
        range_image_mask = range_image_tensor[..., 0] > 0
        range_image_cartesian = cartesian_range_images[c.name]
        points_tensor = tf.gather_nd(
            range_image_cartesian, tf.compat.v1.where(range_image_mask)
        )
        cp = camera_projections[c.name][ri_index]
        cp_tensor = tf.reshape(tf.convert_to_tensor(value=cp.data), cp.shape.dims)
        cp_points_tensor = tf.gather_nd(cp_tensor, tf.compat.v1.where(range_image_mask))
        points.append(points_tensor.numpy())
        cp_points.append(cp_points_tensor.numpy())
    return points, cp_points, None


def convert_range_image_to_point_cloud_labels(
    frame, range_images, segmentation_labels, ri_index=0
):
    calibrations = sorted(frame.context.laser_calibrations, key=lambda c: c.name)
    point_labels = []
    for c in calibrations:
        range_image = range_images[c.name][ri_index]
        range_image_tensor = tf.reshape(
            tf.convert_to_tensor(range_image.data), range_image.shape.dims
        )
        range_image_mask = range_image_tensor[..., 0] > 0
        if c.name in segmentation_labels:
            sl = segmentation_labels[c.name][ri_index]
            sl_tensor = tf.reshape(tf.convert_to_tensor(sl.data), sl.shape.dims)
            sl_points_tensor = tf.gather_nd(sl_tensor, tf.where(range_image_mask))
        else:
            num_valid_point = tf.math.reduce_sum(tf.cast(range_image_mask, tf.int32))
            sl_points_tensor = tf.zeros([num_valid_point, 2], dtype=tf.int32)
        point_labels.append(sl_points_tensor.numpy())
    return point_labels


# =================================================================================
# New and Refactored Functions
# =================================================================================


def serialize_numpy(array):
    """Serializes a numpy array into bytes."""
    mem_buffer = io.BytesIO()
    np.save(mem_buffer, array)
    return mem_buffer.getvalue()


def process_segment(
    source_identifier,
    source_bucket_name,
    output_dir,
    test_frame_list,
    grid_size,
):
    """
    Processes a single segment. Returns a list of frame keys.

    Args:
        source_identifier: Either a GCS object name (when source_bucket_name is set)
            or a local file path to the .tfrecord file.
        source_bucket_name: GCS bucket name, or None to read from local disk.
    """
    processed_keys = []
    file_basename = os.path.basename(source_identifier)
    segment_name, _ = os.path.splitext(file_basename)
    split = os.path.basename(os.path.dirname(source_identifier))

    output_tar_dir = Path(output_dir) / split
    output_tar_path = output_tar_dir / f"{segment_name}.tar"
    success_marker_path = output_tar_dir / f".{segment_name}.success"

    # --- Case 1: Already processed. ---
    if success_marker_path.exists():
        print(
            f"[{os.getpid()}] SKIPPING {segment_name}: Already processed. Reading keys for index."
        )
        try:
            dataset = wds.WebDataset(str(output_tar_path), shardshuffle=False)
            for sample in dataset:
                processed_keys.append(f"{split}/{segment_name}/{sample['__key__']}")
            if not processed_keys:
                logger.warning(
                    f"[{os.getpid()}] Found success marker for {segment_name} but .tar is empty."
                )
            return processed_keys
        except Exception as e:
            logger.error(
                f"[{os.getpid()}] FAILED to read keys from {output_tar_path}: {e}. Re-processing."
            )
            success_marker_path.unlink(missing_ok=True)

    # --- Case 2: Not processed yet. ---
    output_tar_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Resolve the source .tfrecord to a local path
        if source_bucket_name is not None:
            temp_tfrecord = tempfile.NamedTemporaryFile(
                suffix=".tfrecord", delete=False
            )
            try:
                storage_client = gcs_storage.Client()
                source_bucket = storage_client.bucket(source_bucket_name)
                source_blob = source_bucket.blob(source_identifier)
                source_blob.download_to_filename(temp_tfrecord.name)
                local_tfrecord_path = temp_tfrecord.name
            except Exception:
                temp_tfrecord.close()
                os.unlink(temp_tfrecord.name)
                raise
        else:
            local_tfrecord_path = source_identifier

        try:
            with wds.TarWriter(str(output_tar_path)) as writer:
                dataset = tf.data.TFRecordDataset(
                    local_tfrecord_path, compression_type=""
                )
                for data in dataset:
                    frame = open_dataset.Frame()
                    frame.ParseFromString(bytes(data.numpy()))

                    # --- Frame Filtering ---
                    if split != "testing":
                        if (
                            not frame.lasers
                            or not frame.lasers[
                                0
                            ].ri_return1.segmentation_label_compressed
                        ):
                            continue
                    else:
                        timestamp = str(frame.timestamp_micros)
                        current_frame_id = f"{frame.context.name},{timestamp}"
                        if current_frame_id not in test_frame_list:
                            continue

                    sample_key = str(frame.timestamp_micros)
                    sample = {"__key__": sample_key}

                    # --- Image Processing ---
                    pil_images = {}
                    image_dimensions = {}
                    cam_names_in_frame = []

                    if frame.images:
                        for camera_image in frame.images:
                            cam_name_str = open_dataset.CameraName.Name.Name(
                                camera_image.name
                            )
                            cam_names_in_frame.append((camera_image.name, cam_name_str))

                            img_tensor = tf.image.decode_jpeg(camera_image.image)
                            pil_img = Image.fromarray(img_tensor.numpy())
                            pil_images[camera_image.name] = pil_img
                            image_dimensions[camera_image.name] = (
                                pil_img.height,
                                pil_img.width,
                            )

                            # Save original image as PNG
                            png_buffer = io.BytesIO()
                            pil_img.save(png_buffer, format="PNG")
                            sample[f"{cam_name_str}.png"] = png_buffer.getvalue()

                    # --- LiDAR Point Cloud Processing ---
                    points_data, cp_data_raw = create_lidar_and_projections(frame)
                    coord = (
                        points_data[:, 3:6]
                        if points_data.shape[0] > 0
                        else np.empty((0, 3))
                    )
                    # move coord down a little bit to move the center above the road
                    coord = coord - np.array([0, 0, 1.5])
                    pose = np.array(frame.pose.transform).reshape((4, 4))

                    pcd = PointCloud()
                    pcd.points = Vector3dVector(coord)
                    pcd.estimate_normals(
                        search_param=KDTreeSearchParamHybrid(radius=0.5, max_nn=30)
                    )
                    pcd.orient_normals_towards_camera_location()
                    normals = np.asarray(pcd.normals)

                    if grid_size is None:
                        # No downsampling - use all points
                        points_downsampled = coord
                        normals_downsampled = normals
                        strength = (
                            np.tanh(points_data[:, 1:2])
                            if points_data.shape[0] > 0
                            else np.empty((0, 1))
                        )
                        strength_downsampled = strength
                        cp_data_downsampled = cp_data_raw
                        # whether each point has a camera correspondence
                        has_cam_corr_mask = (cp_data_downsampled != 0).any(1)
                        downsampled_index = np.arange(len(coord))
                    else:
                        # Apply downsampling
                        points_downsampled, downsample_mask = grid_downsample_mask(
                            points=coord,
                            grid_size=grid_size,
                            min_bound=(-80, -80, -10),
                            max_bound=(80, 80, 10),
                        )
                        normals_downsampled = normals[downsample_mask]
                        strength = (
                            np.tanh(points_data[:, 1:2])
                            if points_data.shape[0] > 0
                            else np.empty((0, 1))
                        )
                        strength_downsampled = strength[downsample_mask]
                        cp_data_downsampled = cp_data_raw[downsample_mask]
                        # whether each point has a camera correspondence
                        has_cam_corr_mask = (cp_data_downsampled != 0).any(1)
                        downsampled_index = np.argwhere(downsample_mask).reshape((-1,))

                    num_points = points_downsampled.shape[0]
                    point_colors = np.zeros((num_points, 3), dtype=np.uint8)

                    # --- 1. Group points by the camera they project onto ---
                    points_by_cam = {}
                    has_cam_corr_index = np.argwhere(has_cam_corr_mask).reshape((-1,))
                    for i in has_cam_corr_index:
                        cam_enum = int(cp_data_downsampled[i, 0])
                        if cam_enum in pil_images:
                            if cam_enum not in points_by_cam:
                                points_by_cam[cam_enum] = []
                            # Store the original index and its (u, v) coordinates
                            points_by_cam[cam_enum].append(
                                (
                                    i,
                                    cp_data_downsampled[i, 1],
                                    cp_data_downsampled[i, 2],
                                )
                            )

                    # --- 2. Process each camera group in a batch ---
                    for cam_enum, cam_points in points_by_cam.items():
                        if not cam_points:
                            continue

                        # Unpack indices and coordinates for the current camera group
                        original_indices, u_coords, v_coords = zip(*cam_points)
                        original_indices = np.array(original_indices)
                        u_coords = np.array(u_coords)
                        v_coords = np.array(v_coords)

                        h_orig, w_orig = image_dimensions[cam_enum]

                        # --- 3. Vectorized Color Projection (NumPy) ---
                        # Convert PIL image to NumPy array for fast indexing
                        img_np = np.array(pil_images[cam_enum])

                        # Create a mask for valid coordinates
                        valid_mask = (
                            (u_coords >= 0)
                            & (u_coords < w_orig)
                            & (v_coords >= 0)
                            & (v_coords < h_orig)
                        )

                        # Get all colors at once using advanced indexing
                        if np.any(valid_mask):
                            point_colors[original_indices[valid_mask]] = img_np[
                                v_coords[valid_mask], u_coords[valid_mask]
                            ]

                    sample["pose.npy"] = serialize_numpy(pose.astype(np.float32))
                    sample["coord.npy"] = serialize_numpy(
                        points_downsampled.astype(np.float32)
                    )
                    sample["normal.npy"] = serialize_numpy(
                        normals_downsampled.astype(np.float32)
                    )
                    sample["strength.npy"] = serialize_numpy(
                        strength_downsampled.astype(np.float16)
                    )
                    has_color_mask = (point_colors != 0).any(1)
                    sample["color.npy"] = serialize_numpy(point_colors[has_color_mask])

                    sample["projections.npy"] = serialize_numpy(cp_data_downsampled)
                    # ----------------------------------------------------

                    has_color_index = np.argwhere(has_color_mask).reshape((-1,))
                    sample["has_color_index.npy"] = serialize_numpy(has_color_index)
                    pose = np.array(frame.pose.transform, np.float32).reshape(4, 4)
                    sample["pose.npy"] = serialize_numpy(pose)

                    if split != "testing":
                        labels_data = create_label(frame)
                        labels_data = labels_data[downsampled_index]
                        label_to_save = np.array([], dtype=np.int32)
                        if labels_data.shape[0] == num_points:
                            label_to_save = labels_data[:, 1].reshape([-1]) - 1
                        sample["segment.npy"] = serialize_numpy(label_to_save)

                    sample["downsampled_index.npy"] = serialize_numpy(downsampled_index)

                    writer.write(sample)
                    processed_keys.append(f"{split}/{segment_name}/{sample_key}")

            success_marker_path.touch()

        except Exception as e:
            logger.error(
                f"[{os.getpid()}] FATAL ERROR processing {source_identifier}: {e}",
                exc_info=True,
            )
            if output_tar_path.exists():
                output_tar_path.unlink(missing_ok=True)
            return []
        finally:
            # Clean up the temporary file if we downloaded from GCS
            if source_bucket_name is not None:
                try:
                    temp_tfrecord.close()
                    os.unlink(temp_tfrecord.name)
                except OSError:
                    pass

    except Exception as e:
        logger.error(
            f"[{os.getpid()}] FATAL ERROR processing {source_identifier}: {e}",
            exc_info=True,
        )
        if output_tar_path.exists():
            output_tar_path.unlink(missing_ok=True)
        return []

    return processed_keys


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess Waymo Open Dataset to WebDataset format."
    )
    # --- I/O Arguments ---
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--source_gcs_bucket",
        help="Source GCS bucket name. Use together with --source_gcs_prefix.",
    )
    source_group.add_argument(
        "--source_local_dir",
        help="Local directory containing split subdirectories with .tfrecord files.",
    )
    parser.add_argument(
        "--source_gcs_prefix",
        default="individual_files",
        help="Optional prefix in source GCS bucket.",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Local base output directory. Intermediate shards are written to <output_dir>/waymo_intermediate/.",
    )
    parser.add_argument(
        "--index_file",
        default="waymo_processed_index.txt",
        help="Name for the output index file.",
    )
    parser.add_argument(
        "--splits",
        required=True,
        nargs="+",
        choices=["training", "validation", "testing"],
        help="Splits to process.",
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
        "--partial",
        action="store_true",
        default=False,
        help="If set, process only the first segment per split. Useful for testing.",
    )

    # --- Point Cloud Arguments ---
    parser.add_argument(
        "--grid_size",
        default=0.05,
        type=lambda x: None if x.lower() == "none" else float(x),
        help="Downsample grid size. Use 'none' to skip downsampling.",
    )

    config = parser.parse_args()

    # --- Derive the actual output directory ---
    config.output_dir = str(Path(config.output_dir) / "waymo_intermediate")

    # --- IMPORTANT: Set start method for multiprocessing ---
    try:
        mp.set_start_method("spawn", force=True)
        logger.info("Multiprocessing start method set to 'spawn'.")
    except RuntimeError:
        pass  # It's okay if it's already set

    if config.verbose:
        logger.setLevel(logging.INFO)
        logger.info("Verbose logging enabled.")

    # --- List files to process ---
    source_file_list = []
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
            for split_name in config.splits:
                full_source_prefix = os.path.join(
                    config.source_gcs_prefix, split_name, ""
                )
                blobs = storage_client.list_blobs(
                    config.source_gcs_bucket, prefix=full_source_prefix
                )
                split_files = [
                    blob.name for blob in blobs if blob.name.endswith(".tfrecord")
                ]
                if not split_files:
                    logger.warning(
                        f"No .tfrecord files found in gs://{config.source_gcs_bucket}/{full_source_prefix}. Skipping."
                    )
                    continue
                source_file_list.extend(split_files)
        except Exception as e:
            logger.error(f"Failed to list files from GCS. Check auth. Error: {e}")
            exit(1)
    else:
        local_dir = Path(config.source_local_dir)
        logger.info(f"Listing source files from local directory: {local_dir}")
        for split_name in config.splits:
            split_dir = local_dir / split_name
            if not split_dir.is_dir():
                logger.warning(f"Split directory not found: {split_dir}. Skipping.")
                continue
            split_files = sorted(str(p) for p in split_dir.glob("*.tfrecord"))
            if not split_files:
                logger.warning(f"No .tfrecord files found in {split_dir}. Skipping.")
                continue
            source_file_list.extend(split_files)

    if not source_file_list:
        logger.error("Error: No .tfrecord files found. Exiting.")
        exit(1)

    if config.partial:
        source_file_list = source_file_list[:1]
        logger.warning(
            f"Partial mode: processing only 1 segment ({os.path.basename(str(source_file_list[0]))})."
        )

    logger.warning(f"Found {len(source_file_list)} TFRecord files to process.")

    # --- Load test frame list if needed ---
    test_frame_list = []
    if "testing" in config.splits:
        test_frame_file_path = Path(__file__).parent / "3d_semseg_test_set_frames.txt"
        if test_frame_file_path.exists():
            with open(test_frame_file_path, "r") as f:
                test_frame_list = [x.strip() for x in f.readlines()]
            logger.info(
                f"Loaded {len(test_frame_list)} entries for the testing frame list."
            )
        else:
            logger.warning(f"Test frame list not found: {test_frame_file_path}.")

    # --- Start Combined Processing and Indexing ---
    logger.warning(f"Starting data processing with {config.num_workers} workers...")

    time.sleep(2)  # Short pause before starting pool

    process_partial = partial(
        process_segment,
        source_bucket_name=source_bucket_name,
        output_dir=config.output_dir,
        test_frame_list=test_frame_list,
        grid_size=config.grid_size,
    )

    all_frame_keys = []
    total_segments = len(source_file_list)
    start_time = time.time()

    with ProcessPoolExecutor(
        max_workers=config.num_workers,
    ) as pool:
        # 1. Submit all jobs to the pool and create a list of "Future" objects
        futures = {
            pool.submit(process_partial, name): name for name in source_file_list
        }

        # 2. Iterate over the futures as they complete
        for i, future in enumerate(as_completed(futures)):
            completed_count = i + 1
            elapsed_time = time.time() - start_time
            avg_time_per_segment = elapsed_time / completed_count
            remaining_segments = total_segments - completed_count
            eta_seconds_total = remaining_segments * avg_time_per_segment

            eta_hours, rem_seconds = divmod(eta_seconds_total, 3600)
            eta_minutes, eta_seconds = divmod(rem_seconds, 60)

            segment_name = os.path.basename(futures[future]).split(".")[0]
            try:
                keys = future.result()
                if keys:
                    all_frame_keys.extend(keys)
                    print(
                        f"{completed_count}/{total_segments} | "
                        f"Avg: {avg_time_per_segment:.1f}s/seg | "
                        f"ETA: {int(eta_hours)}h {int(eta_minutes)}m {int(eta_seconds)}s "
                        f"({segment_name})"
                    )
                else:
                    print(
                        f"{completed_count}/{total_segments} | "
                        f"SKIPPED | "
                        f"ETA: {int(eta_hours)}h {int(eta_minutes)}m {int(eta_seconds)}s "
                        f"({segment_name})"
                    )
            except Exception as e:
                logger.error(
                    f"FAILED: Segment {completed_count}/{total_segments} ({segment_name}) failed with an exception: {e}"
                )

    logger.warning(
        "All segments processed. Aggregating and writing final index file..."
    )

    index_file_path = Path(config.output_dir) / config.index_file
    index_file_path.parent.mkdir(parents=True, exist_ok=True)

    all_frame_keys.sort()

    with open(index_file_path, "w") as f:
        for key in all_frame_keys:
            f.write(f"{key}\n")

    logger.warning(
        f"Finished all processing. Index with {len(all_frame_keys)} entries saved to {index_file_path}"
    )
