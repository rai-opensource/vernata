"""
Preprocessing Script for Waymo Open Dataset (Modified for Image Extraction and Point Cloud Colorization)

Original Author: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com)
Modifications for image extraction and colorization.
Please cite original work if the code is helpful to you.
"""

import warnings
from functools import partial
from tabnanny import verbose

warnings.filterwarnings("ignore", category=DeprecationWarning)

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1" # Keep or modify based on your TF setup

import argparse
import glob
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
import tensorflow.compat.v1 as tf
from waymo_open_dataset import dataset_pb2 as open_dataset
from waymo_open_dataset.utils import frame_utils, range_image_utils, transform_utils

# from PIL import Image as PILImage # Using TensorFlow for image ops to reduce dependencies

# Ensure TensorFlow is in eager execution mode if not using compat.v1 exclusively for graph
# tf.enable_eager_execution() # Not needed if using .numpy() on tensors from TFRecordDataset iteration


def create_lidar_and_projections(frame):
    """
    Parse LiDAR data and get camera projections for coloring.
    Returns:
        points_data_combined: [N, 6] numpy array (range, intensity, elongation, x, y, z)
        cp_data_combined: [N, 6] numpy array (cam_idx1, u1, v1, cam_idx2, u2, v2)
                          where cam_idx is open_dataset.CameraName enum, u,v are pixel coordinates.
    """
    (
        range_images,
        camera_projections,
        segmentation_labels,  # Not directly used in this function but parsed
        range_image_top_pose,
    ) = frame_utils.parse_range_image_and_camera_projection(frame)

    # Process first return
    points_r1_list, cp_points_r1_list, _ = convert_range_image_to_point_cloud(
        frame,
        range_images,
        camera_projections,
        range_image_top_pose,
        ri_index=0,
        keep_polar_features=True,
    )
    # Process second return
    points_r2_list, cp_points_r2_list, _ = convert_range_image_to_point_cloud(
        frame,
        range_images,
        camera_projections,
        range_image_top_pose,
        ri_index=1,
        keep_polar_features=True,
    )

    # Concatenate points from all lidars for first return
    points_all_r1 = (
        np.concatenate(points_r1_list, axis=0) if points_r1_list else np.empty((0, 6))
    )
    cp_points_all_r1 = (
        np.concatenate(cp_points_r1_list, axis=0)
        if cp_points_r1_list
        else np.empty((0, 6))
    )

    # Concatenate points from all lidars for second return
    points_all_r2 = (
        np.concatenate(points_r2_list, axis=0) if points_r2_list else np.empty((0, 6))
    )
    cp_points_all_r2 = (
        np.concatenate(cp_points_r2_list, axis=0)
        if cp_points_r2_list
        else np.empty((0, 6))
    )

    # Concatenate first and second returns
    # points_data_combined will be [N, 6] (range, intensity, elongation, x, y, z)
    points_data_combined = np.concatenate([points_all_r1, points_all_r2], axis=0)
    # cp_data_combined will be [N, 6] (cam_idx1, u1, v1, cam_idx2, u2, v2)
    cp_data_combined = np.concatenate([cp_points_all_r1, cp_points_all_r2], axis=0)

    return points_data_combined, cp_data_combined


def create_label(frame):  # Original function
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

    # point labels.
    point_labels_all = (
        np.concatenate(point_labels, axis=0) if point_labels else np.empty((0, 2))
    )
    point_labels_all_ri2 = (
        np.concatenate(point_labels_ri2, axis=0)
        if point_labels_ri2
        else np.empty((0, 2))
    )

    if point_labels_all.shape[0] == 0 and point_labels_all_ri2.shape[0] == 0:
        return np.empty((0, 2))  # Return empty if no labels

    point_labels_all = np.concatenate([point_labels_all, point_labels_all_ri2], axis=0)

    labels = point_labels_all
    return labels


def convert_range_image_to_cartesian(  # Original function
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


def convert_range_image_to_point_cloud(  # Original function
    frame,
    range_images,
    camera_projections,
    range_image_top_pose,
    ri_index=0,
    keep_polar_features=False,
):
    calibrations = sorted(frame.context.laser_calibrations, key=lambda c: c.name)
    points = []
    cp_points = []
    valid_masks = (
        []
    )  # Retained for consistency if needed elsewhere, though not directly used for coloring here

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
        # cp.data has structure (camera_idx, u, v, is_occluded, ... for second return)
        # We need to ensure the gather_nd on cp_tensor matches the points.
        # cp.shape.dims are [H, W, 6] where 6 is [idx, u, v, idx2, u2, v2] as per Waymo
        # If using `camera_projection_from_main_sensor: true` in config, then this is usually direct.
        # The cp.data from `parse_range_image_and_camera_projection` is already shaped for projection features.
        cp_points_tensor = tf.gather_nd(cp_tensor, tf.compat.v1.where(range_image_mask))

        points.append(points_tensor.numpy())
        cp_points.append(cp_points_tensor.numpy())
        valid_masks.append(range_image_mask.numpy())  # Original valid_masks

    return points, cp_points, valid_masks


def convert_range_image_to_point_cloud_labels(  # Original function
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


def print_if_verbose(*args, verbose: bool, **kwargs):
    if verbose:
        print(*args, **kwargs)
    else:
        pass


def handle_process(file_path, output_root, test_frame_list, verbose):
    file = os.path.basename(file_path)
    split = os.path.basename(os.path.dirname(file_path))
    print(f"Parsing {split}/{file}")
    save_path_root = Path(output_root) / split / file.split(".")[0]

    data_group = tf.data.TFRecordDataset(file_path, compression_type="")
    for data_idx, data in enumerate(data_group):
        frame = open_dataset.Frame()
        frame.ParseFromString(bytes(data.numpy()))
        context_name = frame.context.name
        timestamp = str(frame.timestamp_micros)

        current_frame_id = f"{context_name},{timestamp}"
        print_if_verbose(
            f"  Processing frame {data_idx}: {current_frame_id}", verbose=verbose
        )

        if split != "testing":
            if (
                not frame.lasers
                or not frame.lasers[0].ri_return1.segmentation_label_compressed
            ):
                print_if_verbose(
                    f"    Skipping frame {current_frame_id} due to missing segmentation labels.",
                    verbose=verbose,
                )
                continue
        else:
            if current_frame_id not in test_frame_list:
                print_if_verbose(
                    f"    Skipping frame {current_frame_id} as it's not in the test frame list.",
                    verbose=verbose,
                )
                continue

        save_path = save_path_root / timestamp
        os.makedirs(save_path, exist_ok=True)

        # --- 1. Extract and save camera images, store decoded images ---
        decoded_images = {}
        image_dimensions = {}
        if not frame.images:
            print(f"    Warning: No images found in frame {current_frame_id}.")
        for camera_image in frame.images:
            try:
                # Decode image
                img_tensor = tf.image.decode_jpeg(camera_image.image)
                decoded_images[camera_image.name] = (
                    img_tensor.numpy()
                )  # Store as numpy array
                image_dimensions[camera_image.name] = (
                    img_tensor.shape[0],
                    img_tensor.shape[1],
                )  # H, W

                # Save image
                cam_name_str = open_dataset.CameraName.Name.Name(camera_image.name)
                image_filename = save_path / f"image_{cam_name_str}.png"

                # Ensure tensor is uint8 for encode_png
                if img_tensor.dtype != tf.uint8:
                    img_tensor = tf.cast(img_tensor, tf.uint8)

                png_encoded_image = tf.image.encode_png(img_tensor)
                tf.io.write_file(str(image_filename), png_encoded_image)
                # print(f"      Saved image {image_filename}")

            except Exception as e:
                cam_name_str = (
                    open_dataset.CameraName.Name.Name(camera_image.name)
                    if camera_image.name
                    else "UNKNOWN_CAM"
                )
                print(
                    f"      Warning: Could not decode or save image {cam_name_str} for frame {current_frame_id}: {e}"
                )

        # --- 2. Get LiDAR points and their camera projections ---
        # points_data: [N, 6] (range, intensity, elongation, x, y, z)
        # cp_data: [N, 6] (cam_idx1, u1, v1, cam_idx2, u2, v2)
        points_data, cp_data = create_lidar_and_projections(frame)

        if points_data.shape[0] == 0:
            print(
                f"    Warning: No LiDAR points found for frame {current_frame_id}. Skipping point processing."
            )
            # Save empty files or skip? For now, save empty to maintain structure.
            # Or, could `continue` if downstream expects points.
            # For now, we will proceed and save empty arrays if that's the case.
            # This can happen if all range image masks are empty.

        # --- 3. Prepare standard LiDAR outputs (coord, strength) ---
        coord = (
            points_data[:, 3:6] if points_data.shape[0] > 0 else np.empty((0, 3))
        )  # XYZ coordinates
        # Original script uses points_all[:, 1] for strength which is intensity.
        strength_values = (
            points_data[:, 1] if points_data.shape[0] > 0 else np.empty((0,))
        )
        strength = np.tanh(strength_values.reshape([-1, 1]))

        # --- 4. Colorize point cloud ---
        num_points = points_data.shape[0]
        point_colors = np.zeros(
            (num_points, 3), dtype=np.uint8
        )  # Default to black (0,0,0)

        if (
            num_points > 0 and decoded_images
        ):  # Only colorize if points and images exist
            for i in range(num_points):
                # Use first return projection data from cp_data
                cam_name_enum = int(
                    cp_data[i, 0]
                )  # This is an enum value for open_dataset.CameraName
                u_pixel_coord = cp_data[i, 1]  # Projected u coordinate (float)
                v_pixel_coord = cp_data[i, 2]  # Projected v coordinate (float)

                if (
                    cam_name_enum != 0 and cam_name_enum in decoded_images
                ):  # 0 is UNKNOWN camera
                    img_for_point = decoded_images[cam_name_enum]
                    img_h, img_w = image_dimensions[cam_name_enum]

                    # Round to nearest pixel and convert to int for indexing
                    u_idx = int(round(u_pixel_coord))
                    v_idx = int(round(v_pixel_coord))

                    # Check if projected point is within image bounds
                    if 0 <= u_idx < img_w and 0 <= v_idx < img_h:
                        point_colors[i] = img_for_point[v_idx, u_idx]

        # --- 5. Save all data ---
        np.save(save_path / "coord.npy", coord)
        np.save(save_path / "strength.npy", strength)
        np.save(save_path / "color.npy", point_colors)  # Save colors

        pose = np.array(frame.pose.transform, np.float32).reshape(4, 4)
        np.save(save_path / "pose.npy", pose)

        # Original script's mask saving - this saved the raw sensor view valid masks.
        # If still needed, it would require calling the parts of convert_range_image_to_point_cloud
        # that return `valid_masks` and concatenating them appropriately.
        # For this modification, we are focusing on colored points from valid returns.
        # if split != "training":
        #     np.save(save_path / "mask.npy", ...) # Requires valid_masks list of arrays.

        if split != "testing":
            labels_data = create_label(frame)  # [N_label_points, 2]
            if labels_data.shape[0] == num_points:
                # ignore TYPE_UNDEFINED, ignore_index 0 -> -1
                label = labels_data[:, 1].reshape([-1]) - 1
                np.save(save_path / "segment.npy", label)
            elif labels_data.shape[0] > 0:  # Mismatch in point counts
                print(
                    f"    Warning: Mismatch between LiDAR points ({num_points}) and label points ({labels_data.shape[0]}) for frame {current_frame_id}. Labels not saved for this frame."
                )
            elif (
                num_points > 0 and labels_data.shape[0] == 0
            ):  # Points exist, but no labels from create_label
                print(
                    f"    Warning: No labels returned from create_label for frame {current_frame_id} though points exist. Saving empty labels."
                )
                np.save(save_path / "segment.npy", np.array([], dtype=np.int32))
            # else: both are 0, save empty labels (or handle as error)
            elif num_points == 0 and labels_data.shape[0] == 0:
                np.save(save_path / "segment.npy", np.array([], dtype=np.int32))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset_root",
        required=True,
        help="Path to the Waymo dataset (directory containing training/validation/testing folders with .tfrecord files)",
    )
    parser.add_argument(
        "--output_root",
        required=True,
        help="Output path where train/val/test folders will be located",
    )
    parser.add_argument(
        "--splits",
        required=True,
        nargs="+",
        choices=["training", "validation", "testing"],
        help="Splits need to process ([training, validation, testing]).",
    )
    parser.add_argument(
        "--num_workers",
        default=mp.cpu_count(),
        type=int,
        help="Num workers for multiprocessing.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Whether to print per-frame information",
    )
    config = parser.parse_args()

    file_list_all_splits = []
    for split_name in config.splits:
        split_path = os.path.join(os.path.abspath(config.dataset_root), split_name)
        if not os.path.isdir(split_path):
            print(f"Warning: Split directory {split_path} not found. Skipping.")
            continue
        current_split_files = glob.glob(os.path.join(split_path, "*.tfrecord"))
        if not current_split_files:
            print(
                f"Warning: No .tfrecord files found in {split_path}. Skipping this split."
            )
            continue
        file_list_all_splits.extend(current_split_files)
        # Create output directories for this split
        os.makedirs(os.path.join(config.output_root, split_name), exist_ok=True)

    # Original script had an assertion for 1150 files, this might be specific to a dataset version.
    # assert len(file_list_all_splits) > 0, "No .tfrecord files found across specified splits."
    if not file_list_all_splits:
        print("Error: No .tfrecord files found across specified splits. Exiting.")
        exit(1)
    print(f"Found {len(file_list_all_splits)} TFRecord files to process.")

    # Load test frame list (if testing split is included)
    test_frame_list = []
    if "testing" in config.splits:
        # Ensure the test frame list file exists or handle its absence
        test_frame_file_path = (
            Path(__file__).parent / "3d_semseg_test_set_frames.txt"
        )  # Assumes file is in same dir
        if test_frame_file_path.exists():
            with open(test_frame_file_path, "r") as f:
                test_frame_list = [x.rstrip() for x in f.readlines()]
            print(f"Loaded {len(test_frame_list)} entries for the testing frame list.")
        else:
            print(
                f"Warning: Test frame list file not found at {test_frame_file_path}. Testing split might not process correctly if it relies on this list."
            )
            # Depending on requirements, you might want to exit or proceed without it.
            # For this script, it will mean all testing frames are processed if the file is missing.

    # Preprocess data.
    print("Processing scenes...")
    # For debugging, run sequentially:
    # for f_path in file_list_all_splits:
    #    handle_process(f_path, config.output_root, test_frame_list)

    handle_process_partial = partial(handle_process, verbose=config.verbose)

    # Multiprocessing
    pool = ProcessPoolExecutor(max_workers=config.num_workers)
    _ = list(
        pool.map(
            handle_process_partial,
            file_list_all_splits,
            repeat(config.output_root),
            repeat(test_frame_list),
        )
    )
    print("Finished processing.")
