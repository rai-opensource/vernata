# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
import io
import json
import os
import tarfile
import time
from collections import defaultdict
from functools import wraps
from threading import Thread
from turtle import color
from typing import Literal

import numpy as np
import open3d as o3d
import yaml
from cv2 import add
from models.point_transformer.structure import Point
from plyfile import PlyData
from tqdm import tqdm

import wandb


def track_download_progress(func):
    """
    A decorator to track the progress of a wandb artifact download.

    Expects the wrapped function to have the following signature:
        func(artifact, save_dir, ...)
    where `artifact` is a wandb artifact with a 'manifest' attribute,
    and `save_dir` is the directory into which the artifact will be downloaded.
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        # Retrieve artifact and save_dir from args or kwargs.
        artifact = kwargs.get("artifact")
        save_dir = kwargs.get("save_dir")
        if artifact is None or save_dir is None:
            # Assume artifact is second arg and save_dir is third if not passed as kwargs
            if len(args) >= 3:
                artifact = args[1]
                save_dir = args[2]
            else:
                raise ValueError(
                    "The wrapped function must receive 'artifact' and 'save_dir' as arguments."
                )

        # Calculate the total size from the artifact's manifest entries.
        total_size = sum(entry.size for entry in artifact.manifest.entries.values())

        # Initialize the tqdm progress bar.
        progress_bar = tqdm(
            total=total_size, unit="B", unit_scale=True, desc="Downloading"
        )

        def update_progress():
            """Continuously update the progress bar until the download is complete."""
            while progress_bar.n < total_size:
                downloaded_size = 0
                # Iterate over each file in the manifest to sum downloaded sizes.
                for key in artifact.manifest.entries:
                    file_path = os.path.join(save_dir, key)
                    if os.path.exists(file_path):
                        downloaded_size += os.path.getsize(file_path)
                progress_bar.n = downloaded_size
                progress_bar.refresh()
                time.sleep(0.5)  # Poll every 0.5 seconds

        # Start the progress updater thread.
        progress_thread = Thread(target=update_progress, daemon=True)
        progress_thread.start()

        # Call the original download function (this should block until download completes).
        result = func(*args, **kwargs)

        # Ensure the progress bar shows complete.
        progress_thread.join(timeout=1)
        progress_bar.n = total_size
        progress_bar.refresh()
        progress_bar.close()

        return result

    return wrapper


# Example usage: a download function that downloads the artifact.
@track_download_progress
def download_artifact(artifact, save_dir):
    """
    Downloads the provided wandb artifact to the specified directory.

    Args:
        artifact: A wandb artifact object.
        save_dir (str): The directory to download the artifact to.

    Returns:
        The directory where the artifact is downloaded.
    """
    return artifact.download(root=save_dir)


def download_model(
    artifact_path: str, run_id: str, model_save_dir: str
) -> tuple[str, str]:
    """
    Downloads a model artifact given its wandb path and saves it to the specified directory.
    If available, it saves the artifact metadata 'config' to a YAML file.

    Args:
        artifact_path (str): Full wandb artifact path in the format "entity/project/artifact_name:alias".
        run_id (str): Run ID of the run, where model was created.
        model_save_dir (str): Directory to save the downloaded artifact files.

    Returns:
        tuple[str, str]: Full path to the downloaded model file and the config file (if any).
    """

    # Use wandb.Api to get the artifact
    api = wandb.Api()
    artifact = api.artifact(artifact_path, type="model")

    # Download the artifact. Here we call the helper function that might be decorated with progress tracking.
    entity, project = artifact_path.split("/")[:2]
    artifact_save_dir = os.path.join(model_save_dir, entity, project, run_id)

    if os.path.exists(artifact_save_dir):
        artifact_dir_ckpt_files = [
            os.path.join(artifact_save_dir, f)
            for f in os.listdir(artifact_save_dir)
            if f.endswith(".ckpt")
        ]
    else:
        artifact_dir_ckpt_files = []
    if artifact_dir_ckpt_files:
        # Try to find the actual model file inside the saved directory
        model_files = [
            os.path.join(artifact_save_dir, f)
            for f in os.listdir(artifact_save_dir)
            if f.endswith(".ckpt")
        ]
        model_path = model_files[0] if model_files else None
        config_path = os.path.join(artifact_save_dir, "config.yaml")
        print(f"Model already downloaded at {model_path}")
        return model_path, config_path
    artifact_dir = download_artifact(artifact=artifact, save_dir=artifact_save_dir)

    # Try to locate the model file, e.g., a file ending with .ckpt
    model_files = [
        os.path.join(artifact_dir, f)
        for f in os.listdir(artifact_dir)
        if f.endswith(".ckpt")
    ]
    model_path = model_files[0] if model_files else None

    # Attempt to save config if available from artifact metadata.
    # Note: When using wandb.Api, the run config may not be directly available.
    run = artifact.logged_by()
    config = run.config
    config_path = os.path.join(artifact_dir, "config.yaml") if config else None

    if config:
        with open(config_path, "w") as f:
            yaml.dump(config, f)
        print(f"Config saved to: {config_path}")
    else:
        print("No config found in artifact metadata.")
        config_path = None

    print(f"Artifact downloaded to: {artifact_dir}")
    if model_path:
        print(f"Model file located at: {model_path}")
    else:
        print("No model file found with '.ckpt' extension.")

    return model_path, config_path


def download_artifact_config(
    entity: str, project: str, run_id: str, model_save_dir: str
) -> str | None:
    """
    Downloads only the config from the run that logged a given artifact.
    It saves the artifact metadata 'config' to a YAML file.

    Args:
        artifact_path (str): Full wandb artifact path in the format "entity/project/artifact_name:alias".
        run_id (str): Run ID of the run, used for creating the save path.
        model_save_dir (str): Base directory to save the config file. The final path
                             will be "{model_save_dir}/{entity}/{project}/{run_id}/config.yaml".

    Returns:
        str | None: Full path to the downloaded config file, or None if no config was found.
    """

    artifact_save_dir = os.path.join(model_save_dir, entity, project, run_id)
    config_path = os.path.join(artifact_save_dir, "config.yaml")

    # Check if the config file already exists
    if os.path.exists(config_path):
        print(f"Config file already exists at: {config_path}")
        return config_path

    # Use wandb.Api to get the artifact and its associated run
    try:
        api = wandb.Api()
        run_path = f"{entity}/{project}/{run_id}"
        run = api.run(run_path)
        config = run.config
    except Exception as e:
        print(f"Error fetching artifact or run details from wandb: {e}")
        return None

    # If config exists, save it to the target file
    if config:
        # Ensure the target directory exists before writing
        os.makedirs(artifact_save_dir, exist_ok=True)

        with open(config_path, "w") as f:
            yaml.dump(config, f)
        print(f"Config saved to: {config_path}")
        return config_path
    else:
        print("No config found for the run associated with this artifact.")
        return None


def download_best_model(
    project: str, run_id: str, model_save_dir: str
) -> tuple[str, str]:
    """
    Downloads the best model (tagged 'best') and the config file from a specified wandb run.

    Args:
        project (str): The wandb project in format "entity/project_name".
        run_id (str): The ID of the wandb run.
        model_save_dir (str): Directory to save the files.

    Returns:
        tuple[str, str]: Full path to the downloaded model file and the config file.
    """
    api = wandb.Api()

    # Fetch the run
    run = api.run(f"{project}/{run_id}")

    # Create directory if not exists
    os.makedirs(model_save_dir, exist_ok=True)
    model_save_dir = os.path.join(model_save_dir, project, run_id)

    if os.path.exists(model_save_dir):
        model_dir_ckpt_files = [
            os.path.join(model_save_dir, f)
            for f in os.listdir(model_save_dir)
            if f.endswith(".ckpt")
        ]
    else:
        model_dir_ckpt_files = []

    if model_dir_ckpt_files:
        # Try to find the actual model file inside the saved directory
        model_files = [
            os.path.join(model_save_dir, f)
            for f in os.listdir(model_save_dir)
            if f.endswith(".ckpt")
        ]
        model_path = (
            model_files[0] if model_files else None
        )  # Return first file as model path
        config_path = os.path.join(model_save_dir, "config.yaml")
        print(f"Model already downloaded at {model_path}")
        return model_path, config_path

    # Download the best model
    best_model = None
    for artifact in run.logged_artifacts():
        if "best" in artifact.aliases:
            best_model = artifact
            break

    if best_model:
        print(f"Downloading best model: {best_model.name}")

        download_artifact(artifact=best_model, save_dir=model_save_dir)

        print(f"\nBest model downloaded to: {model_path}")
    else:
        print("No model with 'best' tag found.")
        return None, None

    # Save the config file
    config_path = os.path.join(model_save_dir, "config.yaml")
    with open(config_path, "w") as f:
        yaml.dump(run.config, f)

    print(f"Config saved to: {config_path}")

    return model_path, config_path


def _load_extracted_tar(name: str, file: tarfile.ExFileObject):
    extension = os.path.splitext(file.name)[-1].lower()
    content_stream = io.BytesIO(file.read())
    match extension:
        case ".npy":
            data = np.load(content_stream, allow_pickle=True)
            return data
        case _:
            raise ValueError(
                f"Unsupported file type '{extension}' for attribute '{name}'."
            )


def load_point_from_tar(
    tar_path: str, pcd_name: str, attributes: list[str], verbose: bool = False
) -> Point:
    """
    Loads a Point object from a tar file containing point cloud data.

    Args:
        tar_path (str): Path to the tar file.
        pcd_name (str): Name of the point cloud file inside the tar.

    Returns:
        Point: A Point object containing the loaded point cloud data.
    """

    with tarfile.open(tar_path, "r") as tar:
        attr_dict = {}
        member_names = set(tar.getnames())
        for attr in attributes:
            member_name = f"{pcd_name}.{attr}.npy"
            if member_name not in member_names:
                if verbose:
                    sample_names = set(name.split(".")[0] for name in member_names)
                    sorted_sample_names = list(sorted(sample_names))
                    print(f"Attribute '{attr}' not found in tar file: {tar_path}")
                    print(f"Available samples in tar: {sorted_sample_names}")
                continue
            member = tar.getmember(member_name)
            extracted_file = tar.extractfile(member)
            loaded_data = _load_extracted_tar(name=member_name, file=extracted_file)
            attr_dict[attr] = loaded_data

    tarname = os.path.basename(tar_path)
    uid = f"{tarname[:-4]}-{pcd_name}"

    attr_dict["uid"] = uid
    attr_dict["name"] = pcd_name
    point = Point(**attr_dict)
    return point


import os
import tarfile
from typing import IO, Any

import numpy as np


def load_point_from_tar_multiple(
    tar_path: str,
    pcd_names: list[str],
    attributes: list[str],
    index_attributes: list[str],
    verbose: bool = False,
    reflect_pose: bool = False,
    max_samples_to_load: int = -1,
) -> "Point":
    """
    Loads and combines multiple Point objects from a tar file.

    Args:
        tar_path (str): Path to the tar file.
        pcd_names (list[str]): List of point cloud file names inside the tar.
        attributes (list[str]): List of standard attributes to load (e.g., 'coord', 'color').
        index_attributes (list[str]): Maps an index attribute (e.g., 'segment_indices')
                                                  to the attributes it indexes (e.g., ['segment_values']).
        verbose (bool): If True, print detailed error messages.
        reflect_pose (bool): If True, apply a reflection to the pose.

    Returns:
        Point: A single Point object containing the combined and processed point cloud data.
    """
    all_attrs_to_load = attributes
    for index_attr in index_attributes:
        all_attrs_to_load.append(index_attr)

    sample_dicts = {}
    coord_length = 0
    with tarfile.open(tar_path, "r") as tar:
        member_names = set(tar.getnames())
        if len(pcd_names) == 0:
            sample_names = set()
            for name in member_names:
                sample_name = name.split(".")[0]
                sample_names.add(sample_name)
            pcd_names = sorted(list(sample_names))
            if verbose:
                print(f"Inferred point cloud names: {pcd_names}")

        if max_samples_to_load > 0:
            pcd_names = pcd_names[:max_samples_to_load]
            print(f"Limiting to {max_samples_to_load} samples: {pcd_names}")

        for pcd_name in pcd_names:
            attr_dict = {}
            # Consolidate attribute loading
            for attr_name in all_attrs_to_load:
                member_name = f"{pcd_name}.{attr_name}.npy"
                if member_name not in member_names:
                    if verbose:
                        print(
                            f"Attribute '{attr_name}' for pcd '{pcd_name}' not found in {tar_path}"
                        )
                    continue

                member = tar.getmember(member_name)
                extracted_file = tar.extractfile(member)
                loaded_data = attr_dict[attr_name] = _load_extracted_tar(
                    name=member_name, file=extracted_file
                )

                if attr_name in index_attributes:
                    index = loaded_data
                    adjusted_index = index + coord_length
                    attr_dict[attr_name] = adjusted_index
                else:
                    attr_dict[attr_name] = loaded_data

            if "coord" not in attr_dict or "pose" not in attr_dict:
                raise ValueError(
                    f"Core attributes 'coord' or 'pose' missing for {pcd_name} in {tar_path}"
                )

            current_coord_length = attr_dict["coord"].shape[0]
            coord_length += current_coord_length
            sample_dicts[pcd_name] = attr_dict

    # --- Data Combination and Transformation ---

    # This dictionary will hold the final combined data
    point_dict = {}

    # Use the pose of the first point cloud as the reference frame
    reference_pose = sample_dicts[pcd_names[0]]["pose"]
    if reflect_pose:
        reflection = np.diag([1, -1, -1, 1])
        reference_pose = reference_pose @ reflection

    point_dict = defaultdict(list)
    for pcd_name, pcd_attrs in sample_dicts.items():
        pose = pcd_attrs["pose"]
        if reflect_pose:
            reflection = np.diag([1, -1, -1, 1])
            pose = pose @ reflection

        # Transform coordinates to the reference frame
        coord = pcd_attrs["coord"]
        base_tform_ref = np.linalg.inv(reference_pose) @ pose
        coords_hom = np.hstack([coord, np.ones((coord.shape[0], 1))])
        transformed_coords = (base_tform_ref @ coords_hom.T).T[:, :3]

        point_dict["coord"].append(transformed_coords)

        # Handle all other attributes
        for attr_name in pcd_attrs:
            if attr_name in ["coord", "pose"]:
                continue
            point_dict[attr_name].append(pcd_attrs[attr_name])

    # --- Finalize and Concatenate ---

    # Concatenate all attribute lists into single numpy arrays
    for attr_name, data_list in point_dict.items():
        if data_list:
            point_dict[attr_name] = np.concatenate(data_list, axis=0)

    # --- CORRECTED: Create Final Object ---
    tarname = os.path.basename(tar_path)
    uid = f"{tarname[:-4]}-{pcd_names[0]}"

    # Use the combined point_dict, not the old attr_dict
    final_data = {
        "uid": uid,
        "name": pcd_names[0],
        "pose": reference_pose,
        **point_dict,
    }

    point = Point(**final_data)
    return point


def convert_mesh_to_point_cloud(mesh):
    # Check if the mesh was loaded successfully and has vertices
    if not mesh.has_vertices():
        print("Error: Failed to load mesh or mesh has no vertices.")
        return

    # Check if the mesh has vertex colors
    if not mesh.has_vertex_colors():
        print("Warning: The loaded mesh does not have vertex colors.")

    print("Creating point cloud from mesh vertices...")
    # Create a point cloud object
    pcd = o3d.geometry.PointCloud()

    # Transfer vertices from the mesh to the point cloud
    pcd.points = mesh.vertices

    # Transfer vertex colors from the mesh to the point cloud
    pcd.colors = mesh.vertex_colors

    return pcd


def load_point_from_mesh(
    mesh_path: str, dummy_keys: list[Literal["segment", "pose"]] = None
) -> Point:
    """
    Loads a Point object from a mesh file.

    Args:
        mesh_path (str): Path to the mesh file.
        dummy_keys (list[Literal["segment", "pose"]]): List of dummy keys to add to the Point object.

    Returns:
        Point: A Point object containing the loaded point cloud data.
    """
    dummy_keys = dummy_keys or []

    mesh = o3d.io.read_triangle_mesh(mesh_path)
    pcd = convert_mesh_to_point_cloud(mesh)

    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=30))

    coord = np.asarray(pcd.points)
    color = np.asarray(pcd.colors)
    color = (color * 255).astype(np.uint8)
    normal = np.asarray(pcd.normals)
    uid = os.path.basename(mesh_path)
    uid = uid[: uid.rfind(".")]
    name = uid

    add_keys = {}
    for dummy_key in dummy_keys:
        match dummy_key:
            case "segment":
                segment = np.ones((coord.shape[0],), dtype=np.int32)
                add_keys["segment"] = segment
            case "pose":
                pose = np.eye(4)
                add_keys["pose"] = pose
            case _:
                raise ValueError(f"Unsupported dummy key '{dummy_key}'.")

    point = Point(
        coord=coord,
        color=color,
        normal=normal,
        uid=uid,
        name=name,
        **add_keys,
    )

    return point


def _color_classes(
    classes: np.ndarray,
    class_to_class_map: dict[int, list[int]],
    class_to_color_map: dict[int, tuple[int, int, int]],
) -> np.ndarray:
    original_class_ids = set()
    for mapped_ids in class_to_class_map.values():
        original_class_ids.update(mapped_ids)
    max_class_id = max(original_class_ids)
    class_lut = np.zeros((max_class_id + 1,), dtype=np.int32)
    for class_id, mapped_ids in class_to_class_map.items():
        for mapped_id in mapped_ids:
            class_lut[mapped_id] = class_id

    mapped_classes = class_lut[classes]

    color_lut = np.zeros((max_class_id + 1, 3), dtype=np.float32)
    for class_id, color in class_to_color_map.items():
        color_lut[class_id] = np.array(color, dtype=np.float32)

    # Normalize to [0, 1] range
    color_lut = color_lut / 255.0
    colors = color_lut[mapped_classes]
    return colors


def color_classes(
    classes: np.ndarray,
    class_definitions: dict,
) -> dict[str, np.ndarray]:
    class_color_maps = {}
    class_to_class_maps = {}
    for def_name, class_maps in class_definitions.items():
        class_color_map = class_maps["color_map"]
        class_color_maps[def_name] = {
            int(k): v for k, v in class_color_map.items() if int(k) >= 0
        }
        id_map = class_maps["id_map"]
        class_to_class_maps[def_name] = {
            int(k): v for k, v in id_map.items() if int(k) >= 0
        }

    for def_name in class_color_maps.keys():
        class_to_class_map = class_to_class_maps[def_name]
        class_color_map = class_color_maps[def_name]
        def_colors = _color_classes(
            classes=classes,
            class_to_class_map=class_to_class_map,
            class_to_color_map=class_color_map,
        )
        class_color_maps[def_name] = def_colors

    return class_color_maps


def convert_gsplat_ply_to_point(
    ply_path: str,
    metric_scale_factor: float = 1.0,
    scale_threshold: float = 0.01,
    opacity_threshold: float = 0.05,
    dummy_keys: list[Literal["segment", "pose"]] = None,
) -> Point:
    """
    Loads a Gaussian Splatting PLY file, filters it, and converts it
    into a custom Point object.

    Args:
        ply_path (str): The path to the .ply file.
        metric_scale_factor (float): Factor to scale the point cloud to a metric size.
        scale_threshold (float): Threshold to filter out large Gaussians.
                                          Points with an average scale larger than this
                                          will be removed. Set to None to disable.
        opacity_threshold (float): Threshold to filter out transparent Gaussians.
                                             Points with an opacity lower than this
                                             will be removed. Set to None to disable.
        dummy_keys (list): List of dummy keys to add to the Point object.

    Returns:
        Point: The converted and filtered point cloud object.
    """
    dummy_keys = dummy_keys or []

    # --- 1. Load the PLY file ---
    try:
        print(f"Loading PLY file from: {ply_path}")
        plydata = PlyData.read(ply_path)
        vertices = plydata["vertex"]
        initial_point_count = len(vertices)
        print(f"-> Successfully loaded {initial_point_count:,} initial points.")
    except Exception as e:
        raise ValueError(f"Error: Could not read the PLY file. {e}")

    # --- 2. Extract core properties (positions, colors, scales, opacities) ---
    positions = np.stack([vertices["x"], vertices["y"], vertices["z"]], axis=1)

    # Extract and convert colors from 0th-order spherical harmonics
    colors_sh = np.stack(
        [vertices["f_dc_0"], vertices["f_dc_1"], vertices["f_dc_2"]], axis=1
    )
    colors = 1 / (1 + np.exp(-colors_sh))  # Apply sigmoid to map to [0, 1]

    # --- 3. Filter the points based on scale and opacity ---
    # Start with a mask that keeps all points
    combined_mask = np.ones(initial_point_count, dtype=bool)
    current_point_count = initial_point_count

    # --- 3a. Filter by Gaussian scale (removes large "floater" artifacts) ---
    if scale_threshold is not None:
        scales = np.stack(
            [vertices["scale_0"], vertices["scale_1"], vertices["scale_2"]], axis=1
        )
        avg_scale = np.mean(scales, axis=1)
        scale_mask = avg_scale < scale_threshold
        combined_mask &= scale_mask  # Combine with the main mask

        points_after_scale = np.sum(combined_mask)
        print(
            f"-> Filtering by scale < {scale_threshold}: Kept {points_after_scale:,} of {current_point_count:,} points."
        )
        current_point_count = points_after_scale

    # --- 3b. Filter by opacity (removes transparent "hazy" artifacts) ---
    if opacity_threshold is not None:
        opacity_logits = vertices["opacity"]
        opacities = 1 / (1 + np.exp(-opacity_logits))  # Apply sigmoid
        opacity_mask = opacities.flatten() > opacity_threshold
        combined_mask &= opacity_mask  # Combine with the main mask

        points_after_opacity = np.sum(combined_mask)
        print(
            f"-> Filtering by opacity > {opacity_threshold}: Kept {points_after_opacity:,} of {current_point_count:,} points."
        )
        current_point_count = points_after_opacity

    # Apply the final combined mask to all relevant data
    filtered_positions = positions[combined_mask]
    filtered_colors = colors[combined_mask]

    final_point_count = len(filtered_positions)
    print(f"-> Final point count after all filters: {final_point_count:,}")

    # --- 4. Scale to metric size and estimate normals ---
    # Apply metric scaling factor
    filtered_positions *= metric_scale_factor

    # Use Open3D to efficiently estimate normals
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(filtered_positions)
    pcd.colors = o3d.utility.Vector3dVector(filtered_colors)
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=30))

    # --- 5. Create and return the final Point object ---
    coord = filtered_positions
    color = (filtered_colors * 255).astype(np.uint8)
    normal = np.asarray(pcd.normals)
    uid = name = "scene"

    add_keys = {}
    for dummy_key in dummy_keys:
        if dummy_key == "segment":
            add_keys["segment"] = np.ones((coord.shape[0],), dtype=np.int32)
        elif dummy_key == "pose":
            add_keys["pose"] = np.eye(4)
        else:
            raise ValueError(f"Unsupported dummy key '{dummy_key}'.")

    point = Point(
        coord=coord,
        color=color,
        normal=normal,
        uid=uid,
        name=name,
        **add_keys,
    )

    print("-> Conversion complete.")
    return point
