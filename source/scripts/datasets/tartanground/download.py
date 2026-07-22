#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

"""
This script downloads data from the TartanAir dataset using the built-in
multi-threaded download function provided by the tartanairpy library.

This version is simpler than managing a manual ProcessPoolExecutor.

Usage:
python download.py \
    --output_folder /path/to/tartanground_original \
    --num_workers 8 \
    --num_trajectories 6 \
    --partial
"""

import argparse
import logging
import time

import tartanairpy.tartanair as ta

# --- Download Configuration ---
# Scenes are the union of train + val from splits.yaml.
ENV_NAMES = [
    "AbandonedCable",
    "AbandonedFactory",
    "AbandonedFactory2",
    "AbandonedSchool",
    "AmusementPark",
    "AncientTowns",
    "CarWelding",
    "CastleFortress",
    "CoalMine",
    "CyberPunkDowntown",
    "Downtown",
    "EndofTheWorld",
    "FactoryWeather",
    "Fantasy",
    "Gascola",
    "GothicIsland",
    "HQWesternSaloon",
    "HongKong",
    "Hospital",
    "House",
    "IndustrialHangar",
    "JapaneseAlley",
    "JapaneseCity",
    "ModularNeighborhood",
    "ModularNeighborhoodIntExt",
    "NordicHarbor",
    "Office",
    "OldBrickHouseDay",
    "OldBrickHouseNight",
    "OldIndustrialCity",
    "OldTownFall",
    "OldTownNight",
    "OldTownSummer",
    "OldTownWinter",
    "Prison",
    "Restaurant",
    "Rome",
    "SeasideTown",
    "SeasonalForestAutumn",
    "SeasonalForestSpring",
    "SeasonalForestSummerNight",
    "SeasonalForestWinter",
    "SeasonalForestWinterNight",
    "Sewerage",
    "SoulCity",
    "Supermarket",
    "UrbanConstruction",
    "WaterMillDay",
    "WaterMillNight",
]
MODALITIES = ["meta", "sem_pcd", "seg_labels", "image", "depth"]
CAMERAS = [
    "lcam_front",
    "lcam_back",
    "lcam_left",
    "lcam_right",
    "lcam_top",
    "lcam_bottom",
]

# --- Main Execution ---


def main():
    """Parses arguments and initiates the multi-threaded download."""
    parser = argparse.ArgumentParser(
        description="Download TartanAir data using the built-in multi-threaded downloader."
    )
    parser.add_argument(
        "--output_folder",
        type=str,
        required=True,
        help="The local directory where the data will be saved.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        required=True,
        help="Number of parallel worker threads for the download.",
    )
    parser.add_argument(
        "--num_trajectories",
        type=int,
        required=True,
        help="If set, limits the number of trajectories to download per environment.",
    )
    parser.add_argument(
        "--partial",
        action="store_true",
        default=False,
        help="If set, download only a partial subset of the data.",
    )
    args = parser.parse_args()

    # --- Logging Setup ---
    # This remains the same, as it's good practice.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler()],  # Outputs to the console
    )

    logging.info(
        f"Starting download for {len(ENV_NAMES)} environments with {args.num_workers} workers."
    )
    logging.info(f"Data will be saved to: {args.output_folder}")

    start_time = time.time()

    # --- Initialize and Download ---
    try:
        # Initialize the library with the root directory.
        ta.init(args.output_folder)

        logging.info("Initialization complete. Beginning download...")

        env_names = ENV_NAMES
        num_trajectories = args.num_trajectories
        if args.partial:
            env_names = ["CarWelding"]
            num_trajectories = 1

        trajectories = [f"P{i:04d}" for i in range(num_trajectories)]

        logging.info(f"Environments to download: {', '.join(env_names)}")
        logging.info(f"Trajectories to download: {', '.join(trajectories)}")

        # Call the download function (uses HuggingFace as the data source).
        # Multi-threading is controlled via the num_workers parameter.
        ta.download_ground(
            env=env_names,
            version=["omni", "anymal"],
            traj=trajectories,
            modality=MODALITIES,
            camera_name=CAMERAS,
            unzip=False,
            num_workers=args.num_workers,
            data_source="huggingface",
        )

        logging.info("Download process completed successfully.")

    except Exception:
        # Catch any potential exceptions from the library (e.g., network errors)
        logging.exception("An error occurred during the download process:")

    finally:
        # This will run whether the download succeeds or fails.
        elapsed_time = time.time() - start_time
        logging.info(f"Total execution time: {elapsed_time:.2f} seconds.")


if __name__ == "__main__":
    main()
