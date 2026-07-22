# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
import os
import time
from functools import wraps
from threading import Thread
from typing import Any

import torch
import yaml
from tqdm import tqdm
from vernata_utils.core import auto_get_dict, auto_instantiate_class, get_logger

import wandb

logger = get_logger(__file__)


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

    # Download the artifact.
    entity, project = artifact_path.split("/")[:2]
    artifact_save_dir = os.path.join(model_save_dir, entity, project, run_id)

    if os.path.exists(artifact_save_dir) and os.listdir(artifact_save_dir):
        # Try to find the actual model file inside the saved directory
        model_files = [
            os.path.join(artifact_save_dir, f)
            for f in os.listdir(artifact_save_dir)
            if f.endswith(".ckpt")
        ]
        
        if model_files:
            model_path = model_files[0]
            config_path = os.path.join(artifact_save_dir, "config.yaml")
            print(f"Model already downloaded at {model_path}")
            return model_path, config_path
        else:
            # Directory exists but no .ckpt file found - list what's there for debugging
            existing_files = os.listdir(artifact_save_dir)
            print(f"Warning: Directory {artifact_save_dir} exists but no .ckpt file found.")
            print(f"Existing files: {existing_files}")
            print("Re-downloading artifact...")
            # Continue to download the artifact again
    artifact_dir = download_artifact(artifact=artifact, save_dir=artifact_save_dir)

    # Try to locate the model file, e.g., a file ending with .ckpt
    model_files = [
        os.path.join(artifact_dir, f)
        for f in os.listdir(artifact_dir)
        if f.endswith(".ckpt")
    ]
    
    if not model_files:
        # No .ckpt file found - raise an error with helpful info
        all_files = os.listdir(artifact_dir)
        raise FileNotFoundError(
            f"No .ckpt file found in artifact {artifact_path}.\n"
            f"Downloaded to: {artifact_dir}\n"
            f"Files present: {all_files}\n"
            f"Please check if the artifact contains a model checkpoint file."
        )
    
    model_path = model_files[0]

    # Attempt to save config if available from artifact metadata.
    # Note: When using wandb.Api, the run config may not be directly available.
    if artifact.metadata:
        config = artifact.metadata.get("config")
    else:
        run_path = f"{project}/{run_id}"
        run = api.run(run_path)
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
    print(f"Model file located at: {model_path}")

    return model_path, config_path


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

    if os.path.exists(model_save_dir) and os.listdir(model_save_dir):
        # Try to find the actual model file inside the saved directory
        model_files = [
            os.path.join(model_save_dir, f)
            for f in os.listdir(model_save_dir)
            if f.endswith(".ckpt")
        ]
        
        if model_files:
            model_path = model_files[0]
            config_path = os.path.join(model_save_dir, "config.yaml")
            print(f"Model already downloaded at {model_path}")
            return model_path, config_path
        else:
            # Directory exists but no .ckpt file found
            existing_files = os.listdir(model_save_dir)
            print(f"Warning: Directory {model_save_dir} exists but no .ckpt file found.")
            print(f"Existing files: {existing_files}")
            print("Re-downloading artifact...")

    # Download the best model
    best_model = None
    for artifact in run.logged_artifacts():
        if "best" in artifact.aliases:
            best_model = artifact
            break

    if best_model:
        print(f"Downloading best model: {best_model.name}")

        artifact_dir = download_artifact(artifact=best_model, save_dir=model_save_dir)
        
        # Try to locate the model file
        model_files = [
            os.path.join(artifact_dir, f)
            for f in os.listdir(artifact_dir)
            if f.endswith(".ckpt")
        ]
        
        if not model_files:
            all_files = os.listdir(artifact_dir)
            raise FileNotFoundError(
                f"No .ckpt file found in best model artifact.\n"
                f"Downloaded to: {artifact_dir}\n"
                f"Files present: {all_files}"
            )
        
        model_path = model_files[0]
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


def load_model_from_wandb(project: str, run_id: str, model_id: str, save_dir):
    global config
    old_config = config.get_config()

    model_path = f"{project}/{model_id}"
    logger.info(f"Load pretrained model from {model_path=}.")
    model_path, config_path = download_model(
        model_path, run_id=run_id, model_save_dir=save_dir
    )
    config = config.reset_from_yaml(config_path)
    config.set_read_only(True)

    model = auto_instantiate_class(config.architecture.combination)

    causal_lm_kwargs = auto_get_dict(config.causal_lm, return_as_dict=True)
    finetuning_method = causal_lm_kwargs.pop("finetuning_method")

    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint["state_dict"])

    with config.edit():
        logger.info("Only dataset and finetuning kwargs will be taken from new config.")
        causal_lm_name = config.causal_lm._registry_name_
        config.causal_lm.finetuning_method = old_config.causal_lm.finetuning_method
        config.causal_lm[causal_lm_name].finetuning_method = (
            old_config.causal_lm.finetuning_method
        )
        config.dataset = old_config.dataset

    model.unfreeze()
    return model
