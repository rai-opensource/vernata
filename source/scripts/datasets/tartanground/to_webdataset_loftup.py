#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

"""
Tartan Ground to WebDataset Conversion Script with Feature Extraction

This script takes the processed Tartan Ground dataset (.tar archives), computes
dense 3D point features using LoftUp, and converts the results into the
WebDataset format. It supports parallel processing, bounding box filtering, and
configurable archive size.

--- USAGE ---
# Default behavior: Skip already processed missions
python to_webdataset.py \
    --input_dir /path/to/tartanground_processed \
    --output_dir /path/to/tartanground_loftup_webdataset \
    --featurizer_class dinov2s_reg \
    --split_yaml_path splits.yaml \
    --num_workers 4

# To force reprocessing and overwrite existing files
python to_webdataset.py \
    --input_dir /path/to/tartanground_processed \
    --output_dir /path/to/tartanground_loftup_webdataset \
    --featurizer_class dinov2s_reg \
    --split_yaml_path splits.yaml \
    --num_workers 4 \
    --overwrite

# Geometry-only variant (no image features)
python to_webdataset.py \
    --input_dir /path/to/tartanground_processed \
    --output_dir /path/to/tartanground_webdataset_geometry \
    --split_yaml_path splits.yaml \
    --num_workers 4 \
    --no_image_features
"""

import argparse
import concurrent.futures
import gc
import io
import json
import logging
import os
import tarfile
import time
import warnings
from collections import defaultdict
from multiprocessing import cpu_count
from pathlib import Path

# --- Set log levels BEFORE importing Torch ---
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*torch.meshgrid: in an upcoming release.*")

import multiprocessing as mp

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import webdataset as wds
import yaml

# --- LoftUp Imports (Replaced Jafar) ---
from loftup.featurizers import get_featurizer
from loftup.upsamplers import norm
from PIL import Image
from tqdm import tqdm

# #####################################################################################
# # SCRIPT CONFIGURATION
# #####################################################################################

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - PID:%(process)d - %(levelname)s - %(message)s",
)

# #####################################################################################
# # FEATURE EXTRACTION (LoftUp Version)
# #####################################################################################


class ResizeToMultiple(object):
    """
    Resizes an image so its height and width are the nearest multiple of a given number.
    This is required for patch-based models like DINOv2.
    (Maintained, as it's used by LoftUp)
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


# Global dictionary to hold models for each worker process
worker_models = {}


def init_worker(featurizer_class: str, log_level: int = logging.INFO):
    """
    Initializer for each worker process. Loads LoftUp models into the worker's memory.
    """
    worker_logger = logging.getLogger()
    worker_logger.setLevel(log_level)
    pid = os.getpid()
    logging.info(f"[{pid}] Initializing worker and loading models...")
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
                    load_size=224,  # LoftUp default load size
                    interpolation=T.InterpolationMode.BILINEAR,
                    antialias=True,
                ),
                T.ToTensor(),
                norm,  # LoftUp normalization
            ]
        )

        worker_models["featurizer"] = model
        worker_models["upsampler"] = upsampler
        worker_models["transform"] = transform
        worker_models["dim"] = dim
        worker_models["device"] = device
        logging.info(f"[{pid}] Models loaded successfully on device '{device}'.")
    except Exception as e:
        logging.error(
            f"[{pid}] FATAL ERROR during worker initialization: {e}", exc_info=True
        )


def project_features_to_points(
    points: np.ndarray,
    projections: np.ndarray,
    images: dict[str, Image.Image],  # TartanGround provides a dict
    worker_models: dict,
) -> np.ndarray:
    """
    Projects LoftUp features from a dictionary of images onto a single point cloud.
    """
    num_points = points.shape[0]
    num_images = len(images)
    feature_dim = worker_models["dim"]
    if num_points == 0 or not images:
        return np.empty((0, feature_dim))

    # TartanGround `projections` is (6, N, 3). We must match this order.
    assert (
        num_images == 6
    ), f"Expected 6 images, but found {num_images}"  # Expect 6 images
    assert (6, num_points) == projections.shape[
        :2
    ], f"Projection shape {projections.shape} mismatch with points {num_points}"

    featurizer = worker_models["featurizer"]
    upsampler = worker_models["upsampler"]
    transform = worker_models["transform"]
    device = worker_models["device"]

    # **Maintain logic from Jafar version**
    # Create an ordered list of images based on the known camera order
    # for the projections array.
    try:
        images_order = [
            images["lcam_front"],
            images["lcam_right"],
            images["lcam_back"],
            images["lcam_left"],
            images["lcam_top"],
            images["lcam_bottom"],
        ]
    except KeyError as e:
        logging.error(f"Missing image key {e} in data. Cannot project features.")
        return np.zeros((num_points, feature_dim), dtype=np.float32)

    # --- Batch Feature Extraction (LoftUp logic) ---
    image_tensors = []
    image_dimensions = []
    for img in images_order:
        image_dimensions.append((img.height, img.width))  # (H, W)
        image_tensors.append(transform(img))

    image_tensors_stacked = torch.stack(image_tensors).to(device)

    with torch.no_grad():
        lr_feats_batch = featurizer(image_tensors_stacked)
        hr_feats_batch = upsampler(lr_feats_batch, image_tensors_stacked)

    point_features = np.zeros((num_points, feature_dim), dtype=np.float32)

    # --- Project features from each camera (LoftUp logic) ---
    # We iterate in reverse order so that projections from earlier cameras (e.g., front)
    # overwrite those from later cameras in case of point overlap.
    for cam_idx in reversed(range(len(images_order))):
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


# #####################################################################################
# # UTILITY FUNCTIONS
# #####################################################################################


def _read_data_from_tar(tar_path: Path):
    """
    Generator to read a .tar archive created by the initial script and yield
    each timestep's data as a dictionary.
    (Maintained from original)
    """
    with tarfile.open(tar_path, "r") as tar_file:
        members = tar_file.getmembers()
        seg_label_map_data = None
        projections_data = None

        for member in members:
            parts = Path(member.name).parts
            if len(parts) == 2 and parts[1] == "seg_label_map.json":
                json_bytes = tar_file.extractfile(member).read()
                seg_label_map_data = json.loads(json_bytes)
            elif len(parts) == 2 and parts[1] == "projections.npy":
                npy_bytes = tar_file.extractfile(member).read()
                projections_data = np.load(io.BytesIO(npy_bytes))

        files_by_timestep = defaultdict(dict)
        for member in members:
            parts = Path(member.name).parts
            if len(parts) == 3 and parts[1].isdigit():
                timestep_num = int(parts[1])
                files_by_timestep[timestep_num][parts[2]] = member

        for timestep_num in sorted(files_by_timestep.keys()):
            timestep_files = files_by_timestep[timestep_num]
            required_files = [
                "pose.npy",
                "coord.npy",
                "color.npy",
                "normal.npy",
                "segment.npy",
            ]
            if not all(f in timestep_files for f in required_files):
                logging.warning(
                    f"Timestep {timestep_num} in {tar_path.name} is missing required files. Skipping."
                )
                continue

            data = {}
            for filename in required_files:
                key = filename.removesuffix(".npy")
                file_object = tar_file.extractfile(timestep_files[filename])
                data[key] = np.load(io.BytesIO(file_object.read()))

            data["images"] = {}
            for filename, member in timestep_files.items():
                if filename.endswith(".png"):
                    image_bytes = tar_file.extractfile(member).read()
                    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                    image_name = filename.removesuffix(".png")
                    data["images"][image_name] = image

            if seg_label_map_data:
                data["seg_label_map"] = seg_label_map_data
            if projections_data is not None:
                data["projections"] = projections_data

            yield timestep_num, data


# #####################################################################################
# # CORE PROCESSING & PACKAGING
# #####################################################################################


def _process_and_write_webdataset(
    tar_path: Path,
    output_dir: Path,
    min_bound: tuple,
    max_bound: tuple,
    max_samples: int,
    scene_to_split: dict[str, str],
    extract_features: bool,
    window_size: int,
    stride: int,
):
    """
    Processes a single input .tar file, computes features, and writes the
    output to WebDataset archives.
    (Maintained from original, calls new `project_features_to_points`)
    """
    try:
        scene, vehicle, trajectory = tar_path.stem.split("_")[:3]
    except ValueError:
        logging.error(f"Invalid tar filename format: {tar_path.name}. Skipping.")
        return None, []

    mission_id = f"{scene}_{vehicle}_{trajectory}"
    split = scene_to_split.get(scene)
    if not split:
        logging.warning(
            f"SKIPPING mission '{mission_id}': Not found in split YAML file."
        )
        return None, []

    split_output_dir = output_dir / split
    logging.info(f"[{mission_id}] Starting conversion to WebDataset...")

    if window_size > stride:
        logging.warning(
            f"[{mission_id}] 'window_size' ({window_size}) is larger than 'stride' ({stride}). "
            "This will result in processing every frame, which may be unintended."
        )

    writer = None
    samples_in_current_tar = 0
    current_tar_path = None
    min_bound_arr, max_bound_arr = np.array(min_bound), np.array(max_bound)
    processed_keys = []

    try:
        for timestep_num, data in _read_data_from_tar(tar_path):
            if (timestep_num % stride) >= window_size:
                continue

            if writer is None or samples_in_current_tar >= max_samples:
                if writer:
                    writer.close()
                tar_name = f"{mission_id}_{timestep_num:06d}.tar"
                current_tar_path = split_output_dir / tar_name
                writer = wds.TarWriter(str(current_tar_path))
                samples_in_current_tar = 0

            coords = data["coord"]
            if coords.shape[0] == 0:
                logging.warning(
                    f"[{mission_id}] Timestep {timestep_num} has no points. Skipping."
                )
                continue

            filter_mask = np.all(coords >= min_bound_arr, axis=1) & np.all(
                coords <= max_bound_arr, axis=1
            )

            if not np.any(filter_mask):
                logging.warning(
                    f"[{mission_id}] Timestep {timestep_num} has no points within bounds. Skipping."
                )
                continue

            point_features = None
            if extract_features:
                if "projections" not in data or "images" not in data:
                    logging.warning(
                        f"[{mission_id}] Timestep {timestep_num} missing 'projections' or 'images'. Skipping feature extraction."
                    )
                    extract_features = False  # Skip for this sample
                else:
                    point_features = project_features_to_points(
                        points=coords[filter_mask],
                        projections=data["projections"][:, filter_mask],
                        images=data["images"],
                        worker_models=worker_models,
                    )

            sample = {
                "__key__": f"{timestep_num:06d}",
                "pose.npy": data["pose"],
                "coord.npy": coords[filter_mask],
                "color.npy": data["color"][filter_mask],
                "normal.npy": data["normal"][filter_mask],
                "segment.npy": data["segment"][filter_mask],
            }
            if extract_features and point_features is not None:
                sample["point_features.npy"] = point_features
            if "seg_label_map" in data:
                sample["seg_label_map.json"] = json.dumps(data["seg_label_map"])

            writer.write(sample)
            samples_in_current_tar += 1
            processed_keys.append(f"{current_tar_path.name}/{sample['__key__']}")

            if extract_features and point_features is not None:
                del point_features
                gc.collect()
                torch.cuda.empty_cache()

    except Exception:
        logging.exception(f"Unhandled exception processing {tar_path.name}")
        if current_tar_path and current_tar_path.exists():
            os.remove(current_tar_path)
    finally:
        if writer:
            writer.close()

    return split, processed_keys


def process_worker(args_tuple: tuple):
    """Entry point for a parallel worker."""
    tar_path, config, scene_to_split = args_tuple
    return _process_and_write_webdataset(
        tar_path=tar_path,
        output_dir=Path(config["output_dir"]),
        min_bound=config["min_bound"],
        max_bound=config["max_bound"],
        max_samples=config["max_samples_per_tar"],
        scene_to_split=scene_to_split,
        extract_features=not config["no_image_features"],
        window_size=config["window_size"],
        stride=config["stride"],
    )


# #####################################################################################
# # SCRIPT ENTRYPOINT
# #####################################################################################


def main():
    parser = argparse.ArgumentParser(
        description="Convert Tartan Ground .tar archives to WebDataset format with LoftUp features."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Directory of processed .tar archives.",
    )
    parser.add_argument(
        "--output_dir", type=str, required=True, help="Directory for WebDataset output."
    )
    # Removed --project_root, not needed for LoftUp
    parser.add_argument(
        "--split_yaml_path",
        type=str,
        required=True,
        help="Path to YAML file defining splits.",
    )
    parser.add_argument(
        "--index_file",
        type=str,
        default="tartanground_processed_index.txt",
        help="Name for the output index file.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=min(4, cpu_count()),
        help="Number of parallel processes.",
    )
    parser.add_argument(
        "--min_bound",
        type=float,
        nargs=3,
        default=(-50, -50, -10),
        help="Min XYZ bounding box.",
    )
    parser.add_argument(
        "--max_bound",
        type=float,
        nargs=3,
        default=(50, 50, 10),
        help="Max XYZ bounding box.",
    )
    parser.add_argument(
        "--max_samples_per_tar",
        type=int,
        default=1000,
        help="Max samples per output .tar file.",
    )
    # --- Replaced Jafar arg with LoftUp arg ---
    parser.add_argument(
        "--featurizer_class",
        default="dinov2s_reg",
        choices=["dinov2s", "dinov2b", "dinov2s_reg", "dinov2b_reg"],
        help="Base featurizer model to use with LoftUp.",
    )
    parser.add_argument(
        "--no_image_features",
        action="store_true",
        help="If set, skip feature extraction.",
    )
    parser.add_argument(
        "--window_size",
        type=int,
        default=1,
        help="Number of consecutive frames to process in a window. Default is 1.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Step size between the start of each window. Default is 1.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="If set, overwrite existing output files instead of skipping them.",
    )
    args = parser.parse_args()

    logging.info(
        f"Using a window size of {args.window_size} and a stride of {args.stride}."
    )

    input_dir, output_dir = Path(args.input_dir), Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    try:
        with open(args.split_yaml_path, "r") as f:
            splits_data = yaml.safe_load(f)
        scene_to_split = splits_data["scene_to_split"]
        for split_name in splits_data["split_to_scenes"].keys():
            (output_dir / split_name).mkdir(exist_ok=True)
    except (FileNotFoundError, KeyError, TypeError) as e:
        logging.error(
            f"Error loading split YAML file '{args.split_yaml_path}': {e}. Exiting."
        )
        return

    all_input_tars = sorted(list(input_dir.glob("*.tar")))
    if not all_input_tars:
        logging.error(f"No .tar archives found in '{input_dir}'. Exiting.")
        return
    logging.info(f"Found {len(all_input_tars)} mission archives in total.")

    # Logic to filter out already processed archives unless --overwrite is specified
    if not args.overwrite:
        logging.info("Checking for already processed missions to skip...")
        input_tars_to_process = []
        skipped_count = 0
        for tar_path in tqdm(all_input_tars, desc="Pre-flight check"):
            try:
                scene, vehicle, trajectory = tar_path.stem.split("_")[:3]
                mission_id = f"{scene}_{vehicle}_{trajectory}"
                split = scene_to_split.get(scene)
                if not split:
                    continue  # Will be warned about later if it was supposed to be processed

                split_output_dir = output_dir / split
                # Check if any .tar file starting with this mission_id exists
                if next(split_output_dir.glob(f"{mission_id}_*.tar"), None):
                    skipped_count += 1
                else:
                    input_tars_to_process.append(tar_path)
            except ValueError:
                continue  # Let the main loop handle malformed filenames

        logging.info(
            f"Skipping {skipped_count} missions that already have output files."
        )
        input_tars = input_tars_to_process
    else:
        logging.warning(
            "--overwrite flag is set. All existing output files will be overwritten."
        )
        input_tars = all_input_tars

    if not input_tars:
        logging.info(
            "All missions have already been processed. Nothing to do. Exiting."
        )
        return

    logging.info(f"Found {len(input_tars)} missions to process.")

    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        logging.info("Multiprocessing start method already set to 'spawn'.")

    if not torch.cuda.is_available():
        logging.warning(
            "CUDA not available. Feature extraction will run on CPU and may be very slow."
        )

    # --- Replaced Jafar model download with LoftUp model pre-loading ---
    if not args.no_image_features:
        logging.info("Pre-loading models for caching...")
        temp_model, _, _ = get_featurizer(args.featurizer_class)
        torch_hub_name = f"loftup_{args.featurizer_class}"
        upsampler = torch.hub.load("andrehuang/loftup", torch_hub_name, pretrained=True)

        del temp_model, upsampler
        gc.collect()
        torch.cuda.empty_cache()
        logging.info("Done loading models for caching.")
        time.sleep(2)

    base_config = {
        k: v
        for k, v in vars(args).items()
        if k not in ["split_yaml_path", "input_dir", "index_file", "overwrite"]
    }
    tasks = [(tar_path, base_config, scene_to_split) for tar_path in input_tars]
    all_frame_keys_by_split = defaultdict(list)

    # --- Updated init_args for LoftUp ---
    init_args = ()
    if not args.no_image_features:
        init_args = (args.featurizer_class, logging.INFO)

    logging.info(f"Starting parallel conversion with {args.num_workers} workers.")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.num_workers,
        initializer=init_worker if not args.no_image_features else None,
        initargs=init_args,
    ) as executor:
        results = list(
            tqdm(
                executor.map(process_worker, tasks),
                total=len(tasks),
                desc="Converting archives",
            )
        )

    # Read existing index file if resuming a run
    index_file_path = output_dir / args.index_file
    if not args.overwrite and index_file_path.exists():
        logging.info(
            f"Reading existing index file '{index_file_path}' to merge results..."
        )
        with open(index_file_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    split, key = line.split("/", 1)
                    all_frame_keys_by_split[split].append(key)
                except ValueError:
                    logging.warning(f"Skipping malformed line in index file: {line}")

    for result in results:
        if result:
            split, keys = result
            if split and keys:
                all_frame_keys_by_split[split].extend(keys)

    logging.info("\nAll archives converted successfully!")

    logging.info(f"Writing final index file to '{index_file_path}'...")
    with open(index_file_path, "w") as f:
        # Deduplicate and sort keys before writing
        for split in sorted(all_frame_keys_by_split.keys()):
            # Use a set to ensure uniqueness, then sort for consistent order
            unique_keys = sorted(list(set(all_frame_keys_by_split[split])))
            for key in unique_keys:
                f.write(f"{split}/{key}\n")
            logging.info(f"  - Wrote {len(unique_keys)} entries for '{split}' split.")
    logging.info("Finished writing index file.")


if __name__ == "__main__":
    main()
