# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
import collections
import math
import os
import queue
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from queue import Queue
from typing import Any, Generator

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
import torch.distributed as dist
from models.point_transformer.structure import Point
from overrides import EnforceOverrides, override
from pytorch_lightning.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    RichModelSummary,
    RichProgressBar,
)
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from pytorch_lightning.callbacks.progress.rich_progress import RichProgressBarTheme
from pytorch_lightning.utilities.model_summary import get_human_readable_count
from pytorch_lightning.utilities.rank_zero import rank_zero_only
from rich import get_console
from rich.table import Table
from torch import distributed as dist
from torchviz import make_dot
from vernata_utils.core import Config, Registry, get_logger, log_model_gradient_status
from vernata_utils.core.logging_manager import deep_map_dict, log_table
from vernata_utils.data import batch_to_point
from vernata_utils.data.core import batch_to
from vernata_utils.data.point import split_point
from vernata_utils.vis.point_clouds import add_target
from vernata_utils.vis.wandb import create_legend_image, create_wandb_point_cloud

import wandb

from . import CATEGORY_NAME

registry = Registry()
logger = get_logger(__file__)


class CachingIterator(collections.abc.Iterable):
    """
    An iterable that consumes and caches an underlying iterator on the first
    pass, and then serves the cached data for all subsequent passes.

    This makes a one-time-use iterator (like a DataLoader or a generator)
    reusable, which is ideal for caching data that is expensive to generate.

    Example:
        # dataloader can only be iterated over once
        caching_dl = CachingIterator(dataloader)

        # First loop: consumes dataloader, populates the cache
        for batch in caching_dl:
            print("Processing first pass...")

        # Second loop: reads directly from the in-memory cache, does not use dataloader
        for batch in caching_dl:
            print("Processing second pass...")
    """

    def __init__(self, iterable):
        self._source_iterable = iterable
        self._cache = []
        self._is_cached = False

    def __iter__(self):
        """
        This is the core of the pattern. It's called at the start of every
        `for` loop.
        """
        # 1. If we haven't cached the data yet, consume the source and cache it.
        if not self._is_cached:
            # The list() constructor consumes the entire iterable and stores it.
            self._cache = list(self._source_iterable)
            self._is_cached = True

        # 2. Return a NEW, simple iterator over the now-populated cache.
        # This is what makes it "auto-reset" for each new loop.
        return iter(self._cache)

    def __len__(self):
        """Provides the length of the cached data."""
        if not self._is_cached:
            self.__iter__()  # Ensure data is cached before getting length
        return len(self._cache)


@dataclass
class Payload(ABC, EnforceOverrides):

    @abstractmethod
    def get_log_dict(self) -> dict[str, Any]:
        raise NotImplementedError()


@dataclass
class WandbLogPayload(Payload):
    log_name: str
    points: np.ndarray
    colors: np.ndarray
    kwargs: dict[str, Any] = field(default_factory=dict)

    @override
    def get_log_dict(self) -> dict[str, Any]:
        scene = create_wandb_point_cloud(
            points=self.points,
            colors=self.colors,
            color_max=1.0,
        )
        kwargs = self.kwargs
        log_dict = {self.log_name: scene, **kwargs}
        return log_dict


class PcdLogType(Enum):
    COLOR = 0
    NORMAL = 1
    GROUND_TRUTH = 2
    PREDICTION = 3


@dataclass
class UpdateCountPayload(Payload):
    count_key: str
    count_value: int
    kwargs: dict[str, Any] = field(default_factory=dict)

    @override
    def get_log_dict(self) -> dict[str, Any]:
        count_key = self.count_key
        count_value = self.count_value
        kwargs = self.kwargs
        log_dict = {count_key: count_value, **kwargs}
        return log_dict


class WandbLogWorker(threading.Thread):
    """
    A worker process that listens on a queue for data to log to Weights & Biases.
    """

    def __init__(self, log_queue: Queue):
        super().__init__(daemon=True)
        self.log_queue = log_queue

    def run(self):
        """The main loop of the worker process."""
        logger.info("WandbLogWorker started.")
        while True:
            # The get() call will block until an item is available
            payload: Payload = self.log_queue.get()

            # A special "sentinel" value to signal the process to exit
            if payload is None:
                self.log_queue.task_done()
                break

            # Unpack the data and perform the expensive I/O operation
            try:
                log_dict = payload.get_log_dict()
                wandb.log(log_dict)
            except Exception as e:
                # It's good practice to log errors that happen in the subprocess
                logger.error(f"Error in WandbLogWorker: {e}")
            finally:
                # This is crucial for the queue.join() call to work correctly
                self.log_queue.task_done()

        logger.info("WandbLogWorker has finished.")


class BasePcdLoggingCallback(pl.Callback, ABC):
    """
    Abstract base class for logging point clouds to Weights & Biases.

    This class provides a generic framework for logging. Subclasses must
    implement the `_log_scheduled_pcds` method to define the logging
    strategy and can provide various point cloud data generators.
    """

    @override(check_signature=False)
    def __init__(
        self,
        log_first: bool,
        log_interval: int,
        custom_additional_log_steps: list[int],
        log_format: str,
        log_original_color_first: bool = True,
    ):
        self.log_first = log_first
        assert log_interval > 0, "log_interval must be a positive integer."
        self.log_interval = log_interval
        self.custom_additional_log_steps = set(custom_additional_log_steps)
        assert all(
            [step >= 0 for step in self.custom_additional_log_steps]
        ), "All custom log steps must be non-negative integers."
        self.log_format = log_format

        self.first_logged = False
        self.original_logged = not log_original_color_first
        self.last_logged_step = -1

        self.num_logged = 0
        self.partial_dataloaders = None

        # Create the communication queue and the worker process
        self.log_queue = Queue()
        self.worker = WandbLogWorker(self.log_queue)

    @rank_zero_only
    def setup(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule, stage: str
    ) -> None:
        output = super().setup(trainer, pl_module, stage)
        if stage != "fit":
            return output

        if wandb.run is None:
            logger.warning("Wandb run not initialized. Worker cannot start.")
            return output

        # Start the worker process when fitting begins
        logger.info("Starting WandbLogWorker...")
        self.worker.start()

        partial_dataloaders = self._initialize_dataloaders(trainer=trainer)
        # Wrap in CachingIterator and then immediately "warm up" the cache
        # by iterating through each dataloader once during setup.
        logger.info(f"Pre-caching logging dataloaders ({self.wandb_name})...")

        def caching_dataloader(dataloader, keys: list[str]):
            caching_dl = CachingIterator(dataloader)
            # This triggers the __iter__ and __len__ methods, populating the cache.
            keys_str = "/".join(keys)
            description = f"{self.wandb_name}/{keys_str}"
            logger.info(f"Length of dataloader ({description}): {len(caching_dl)}")
            return caching_dl

        partial_dataloaders = deep_map_dict(
            partial_dataloaders, caching_dataloader, forward_keys=True
        )
        logger.info(f"Finished pre-caching ({self.wandb_name}).")

        self.partial_dataloaders = partial_dataloaders

        return output

    @override
    def teardown(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule, stage: str
    ) -> None:
        """Gracefully shut down the worker process."""
        if stage != "fit":
            return

        logger.info("Shutting down WandbLogWorker...")
        # 1. Block until all items in the queue have been processed.
        self.log_queue.join()
        # 2. Send the "None" sentinel to signal the worker to exit.
        self.log_queue.put(None)
        # 3. Wait for the worker process to terminate.
        self.worker.join()
        logger.info("WandbLogWorker has been shut down.")

    @property
    def wandb_name(self) -> str:
        name = self._registry_name
        return name

    def _update_num_logged(self, current_step: int) -> None:
        self.num_logged += 1
        wandb_name = self.wandb_name
        payload = UpdateCountPayload(
            count_key=f"num_{wandb_name}s_logged",
            count_value=self.num_logged,
            kwargs={"trainer/global_step": current_step},
        )
        self.log_queue.put(payload)

    def _should_log_this_step(self, current_step: int) -> bool:
        """
        Determines if logging should occur at the current training step.
        """
        # 1. First, check for conditions that PREVENT logging.
        # Don't log if we've already logged at this exact step.
        if current_step == self.last_logged_step:
            return False

        # 2. Next, check for the three conditions that TRIGGER logging.
        # Trigger if it's the very first designated logging step.
        is_first_log = self.log_first and not self.first_logged

        # Trigger if the current step is a multiple of the logging interval.
        # A check for log_interval > 0 prevents a potential ZeroDivisionError.
        is_interval_step = current_step % self.log_interval == 0

        # NEW: Trigger if the current step is in our custom list of steps.
        is_custom_step = current_step in self.custom_additional_log_steps

        # We log if ANY of the trigger conditions are true.
        if is_first_log or is_interval_step or is_custom_step:
            # If we are logging, update the state flags.
            self.first_logged = True
            self.last_logged_step = current_step
            return True

        # 3. If no trigger conditions were met, do not log.
        return False

    @rank_zero_only
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        # Prevent logging during the initial sanity check
        if trainer.sanity_checking:
            return

        current_step = trainer.global_step
        if not self._should_log_this_step(current_step):
            return

        logger.info(
            f"Logging point clouds at the end of training batch ({self.wandb_name})..."
        )
        logger.info(f"Current global step: {trainer.global_step}")

        # Set module to eval mode for consistent logging
        was_training = pl_module.training
        pl_module.eval()

        self._log_scheduled_pcds(trainer, pl_module)

        # Restore model's training state
        if was_training:
            pl_module.train()

    @abstractmethod
    def _log_scheduled_pcds(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        """
        Main logging logic to be implemented by child classes.

        This method should orchestrate which point clouds are logged and when,
        typically by calling `_log_point_clouds` with different generators.
        """
        raise NotImplementedError

    @abstractmethod
    def _initialize_dataloaders(self, trainer: pl.Trainer) -> dict:
        raise NotImplementedError()

    def _get_original_color_pcds(
        self, dataloader, pl_module
    ) -> Generator[tuple[str, torch.Tensor, torch.Tensor], Any, None]:
        """Generator for point clouds with their original colors."""
        for batch in dataloader:
            batch = batch_to(batch=batch, device=pl_module.device)
            uids = list(dict.fromkeys(batch["uid"]))
            output = batch_to_point(batch, additional_attributes={("color",): "color"})
            colored_pcds = split_point(output["point_for_prediction"])

            for uid, pcd in zip(uids, colored_pcds):
                yield uid, pcd.coord, pcd.color

    def _get_normal_color_pcds(
        self, dataloader, pl_module
    ) -> Generator[tuple[str, torch.Tensor, torch.Tensor], Any, None]:
        """Generator for point clouds with their normal colors."""
        for batch in dataloader:
            batch = batch_to(batch=batch, device=pl_module.device)
            uids = list(dict.fromkeys(batch["uid"]))
            output = batch_to_point(
                batch, additional_attributes={("normal",): "normal"}
            )
            point = output["point_for_prediction"]
            point.color = (point.normal + 1.0) / 2.0
            colored_pcds = split_point(point)

            for uid, pcd in zip(uids, colored_pcds):
                yield uid, pcd.coord, pcd.color

    def _log_point_clouds(
        self,
        trainer: pl.Trainer,
        pcd_generator: Generator[tuple[str, torch.Tensor, torch.Tensor], Any, None],
        log_type_name: str,
        dataset_name: str,
        split: str,
        pcd_log_type: PcdLogType,
        suffix: str | None = None,
    ) -> None:
        """
        Logs point clouds one-by-one to ensure minimal memory overhead.
        """
        # 👣 Fetch the current global step ONCE at the beginning.
        # All point clouds logged in this callback invocation will share this step.
        current_step = trainer.global_step
        # Ensure unique step for wandb logging (for example when we log
        # the color and the segmentation at the same step)
        log_step = current_step + pcd_log_type.value

        logged_count = 0
        split_name = split.split("_")[0]
        log_parent = self.log_format.format(split=split_name, dataset_name=dataset_name)

        for name, points, colors in pcd_generator:
            log_name = f"{log_parent}/{name}"
            if suffix is not None:
                log_name = f"{log_name}/{suffix}"

            # --- KEY CHANGE ---
            # Instead of creating the scene here, we package the raw data and
            # put it on the queue for the worker process.

            # IMPORTANT: Tensors must be moved to the CPU before being passed
            # to another process, as the CUDA context is not shared.
            payload = WandbLogPayload(
                log_name=log_name,
                points=points.cpu().detach().numpy(),
                colors=colors.cpu().detach().numpy(),
                kwargs={"trainer/global_step": log_step},
            )
            self.log_queue.put(payload)
            logged_count += 1

        desc_str = f"{self.wandb_name}/{dataset_name}/{split_name}"
        if suffix is not None:
            desc_str = f"{desc_str}/{suffix}"
        if logged_count > 0:
            logger.debug(
                f"Logged {logged_count} '{log_type_name}' ({desc_str}) at step {log_step}."
            )
        else:
            logger.warning(
                f"No '{log_type_name}' point clouds were generated ({desc_str})."
            )
        self._update_num_logged(log_step)


@registry.register(category=CATEGORY_NAME, name="pca")
class LogPcaCallback(BasePcdLoggingCallback):
    """
    Callback to log point clouds with original colors and model-based PCA to Wandb.
    """

    def __init__(
        self,
        dataset_names: list[str],
        num_samples: int,
        log_first: bool,
        log_interval: int,
        custom_additional_log_steps: list[int],
        log_format: str,
        log_original_color_first: bool = True,
    ):
        """Initializes the LogPcaCallback.

        Args:
            dataset_names (list[str]): Names of datasets to log from.
            num_samples (int): Number of samples to log.
            log_first (bool): Whether to log the first batch.
            log_interval (int): Interval at which to log batches.
            log_format (str): Format string for logging.
            log_original_color_first (bool, optional): Whether to log original colors first. Defaults to True.
        """
        super().__init__(
            log_first=log_first,
            log_interval=log_interval,
            custom_additional_log_steps=custom_additional_log_steps,
            log_format=log_format,
            log_original_color_first=log_original_color_first,
        )
        self.dataset_names = dataset_names
        self.num_samples = num_samples

    # --- Abstract Methods ---

    @rank_zero_only
    def _log_scheduled_pcds(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        """Orchestrates the logging of different point cloud types."""
        dataset_names = self.dataset_names
        log_initial_set = not self.original_logged

        for split in ("train_log", "val_log"):
            for dataset_name in dataset_names:
                dataloader = self.partial_dataloaders[dataset_name][split]
                # Write the description string
                # Log original color and feature PCA only on the first designated log step
                if log_initial_set:
                    # Original Colors
                    original_gen = self._get_original_color_pcds(dataloader, pl_module)
                    self._log_point_clouds(
                        trainer=trainer,
                        pcd_generator=original_gen,
                        log_type_name="Original Color",
                        dataset_name=dataset_name,
                        split=split,
                        pcd_log_type=PcdLogType.COLOR,
                    )

                    normal_gen = self._get_normal_color_pcds(dataloader, pl_module)
                    self._log_point_clouds(
                        trainer=trainer,
                        pcd_generator=normal_gen,
                        log_type_name="Normal Color",
                        dataset_name=dataset_name,
                        split=split,
                        pcd_log_type=PcdLogType.NORMAL,
                    )

                # Log model PCA on every designated log step
                model_pca_gen = self._get_model_pca_pcds(dataloader, pl_module)
                self._log_point_clouds(
                    trainer=trainer,
                    pcd_generator=model_pca_gen,
                    log_type_name="Model PCA",
                    dataset_name=dataset_name,
                    split=split,
                    pcd_log_type=PcdLogType.PREDICTION,
                )

        if log_initial_set:
            self.original_logged = True

        logger.debug("Finished logging point clouds for this step.")

    @override
    def _initialize_dataloaders(self, trainer: pl.Trainer) -> dict:
        """Initializes dataloaders for unique scene visualization."""
        dataset_names = self.dataset_names
        partial_dataloaders = {}
        for dataset_name in dataset_names:
            partial_dataloaders[dataset_name] = {}
            for split in ("train_log", "val_log"):
                dataloader = trainer.datamodule.unique_scenes_dataloader(
                    dataset_name=dataset_name,
                    num_scenes=self.num_samples,
                    split=split,
                    batch_size=1,
                )
                partial_dataloaders[dataset_name][split] = dataloader
        return partial_dataloaders

    # --- Point Cloud Data Generators ---

    def _get_model_pca_pcds(
        self, dataloader, pl_module
    ) -> Generator[tuple[str, torch.Tensor, torch.Tensor], Any, None]:
        """Generator for point clouds colored by model-derived PCA."""
        for batch in dataloader:
            batch = batch_to(batch=batch, device=pl_module.device)
            uids = list(dict.fromkeys(batch["uid"]))
            pca_output = pl_module.pca(
                batch, generate_pca_separately_per_pcd=True, principal_only=True
            )

            point = pca_output["point"]
            point.pca_color = pca_output["pca_colors"][pca_output["inverse"]]
            colored_pcds = split_point(point)

            for uid, pcd in zip(uids, colored_pcds):
                yield uid, pcd.coord, pcd.pca_color


Coordinate = tuple[float, float, float]  # 3D coordinate
SimPoint = dict[str, Coordinate]  # Description of point -> Coordinate
SampleSimPoints = dict[str, SimPoint]  # Sample unique id -> SimPoint
SplitSimPoints = dict[str, SampleSimPoints]  # Split name -> SampleSimPoints
DatasetSimPoints = dict[str, SplitSimPoints]  # Dataset name -> SampleSimPoints


@registry.register(category=CATEGORY_NAME, name="sim")
class LogSimCallback(BasePcdLoggingCallback):
    """
    Callback to log point clouds with original colors and model-derived similarity
    to Weights & Biases.
    """

    def __init__(
        self,
        sample_dict: DatasetSimPoints,
        log_first: bool,
        log_interval: int,
        custom_additional_log_steps: list[int],
        log_format: str,
        log_original_color_first: bool = True,
    ):
        """Initializes the LogSimCallback.

        Args:
            sample_dict (DatasetSimPoints): Mapping from dataset name -> split ->
                sample unique id -> sample point description -> coordinate.
        """
        super().__init__(
            log_first=log_first,
            log_interval=log_interval,
            custom_additional_log_steps=custom_additional_log_steps,
            log_format=log_format,
            log_original_color_first=log_original_color_first,
        )
        self.sample_dict = sample_dict

    # --- Abstract Methods ---

    @rank_zero_only
    def _log_scheduled_pcds(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        """Orchestrates the logging of different point cloud types."""
        sample_dict = self.sample_dict

        log_initial_set = not self.original_logged

        for dataset_name, dataset_dict in sample_dict.items():
            for split, split_dict in dataset_dict.items():
                dataloader = self.partial_dataloaders[dataset_name][split]

                # Log original color and feature SIM only on the first designated log step
                if log_initial_set:
                    # Original Colors
                    original_gen = self._get_original_color_pcds(
                        dataloader=dataloader,
                        pl_module=pl_module,
                        split_dict=split_dict,
                    )
                    self._log_point_clouds(
                        trainer=trainer,
                        pcd_generator=original_gen,
                        log_type_name="Original Color",
                        dataset_name=dataset_name,
                        split=split,
                        pcd_log_type=PcdLogType.COLOR,
                    )

                    normal_gen = self._get_normal_color_pcds(
                        dataloader=dataloader,
                        pl_module=pl_module,
                        split_dict=split_dict,
                    )
                    self._log_point_clouds(
                        trainer=trainer,
                        pcd_generator=normal_gen,
                        log_type_name="Normal Color",
                        dataset_name=dataset_name,
                        split=split,
                        pcd_log_type=PcdLogType.NORMAL,
                    )

                # Log model SIM on every designated log step
                model_sim_gen = self._get_model_sim_pcds(
                    dataloader=dataloader, pl_module=pl_module, split_dict=split_dict
                )
                self._log_point_clouds(
                    trainer=trainer,
                    pcd_generator=model_sim_gen,
                    log_type_name="Model SIM",
                    dataset_name=dataset_name,
                    split=split,
                    pcd_log_type=PcdLogType.PREDICTION,
                )

        if log_initial_set:
            self.original_logged = True

        logger.debug("Finished logging point clouds for this step.")

    @override(check_signature=False)
    def _initialize_dataloaders(self, trainer: pl.Trainer) -> dict:
        """Initializes dataloaders for unique scene visualization."""
        sample_dict = self.sample_dict

        partial_dataloaders = {}
        for dataset_name, dataset_dict in sample_dict.items():
            partial_dataloaders[dataset_name] = {}
            for split, split_dict in dataset_dict.items():
                uids = list(split_dict.keys())
                dataloader = trainer.datamodule.select_samples_dataloader(
                    uids=uids,
                    dataset_name=dataset_name,
                    split=split,
                    batch_size=1,
                )
                partial_dataloaders[dataset_name][split] = dataloader
        return partial_dataloaders

    # --- Point Cloud Data Generators ---

    @override(check_signature=False)
    def _get_original_color_pcds(
        self, dataloader, pl_module, split_dict: SplitSimPoints
    ) -> Generator[tuple[str, torch.Tensor, torch.Tensor], Any, None]:
        """Generator for point clouds with their original colors."""
        super_gen = super()._get_original_color_pcds(
            dataloader=dataloader, pl_module=pl_module
        )
        for uid, coord, color in super_gen:
            name_to_coord = split_dict[uid]
            for name in name_to_coord:
                yield (f"{uid}/{name}", coord, color)

    @override(check_signature=False)
    def _get_normal_color_pcds(
        self, dataloader, pl_module, split_dict: SplitSimPoints
    ) -> Generator[tuple[str, torch.Tensor, torch.Tensor], Any, None]:
        """Generator for point clouds with their normal colors."""
        super_gen = super()._get_normal_color_pcds(
            dataloader=dataloader, pl_module=pl_module
        )
        for uid, coord, color in super_gen:
            name_to_coord = split_dict[uid]
            for name in name_to_coord:
                yield (f"{uid}/{name}", coord, color)

    def _get_model_sim_pcds(
        self, dataloader, pl_module, split_dict: SplitSimPoints
    ) -> Generator[tuple[str, torch.Tensor, torch.Tensor], Any, None]:
        """Generator for point clouds colored by model-derived SIM."""
        device = pl_module.device
        for batch in dataloader:
            batch = batch_to(batch=batch, device=device)
            uids = list(dict.fromkeys(batch["uid"]))
            uid_to_names, uid_to_coordinates = {}, {}
            for uid in uids:
                uid_split = split_dict[uid]
                uid_to_names[uid] = list(uid_split.keys())
                uid_to_coordinates[uid] = np.array(list(uid_split.values()))

            sim_coordss_origin = list(uid_to_coordinates.values())

            # the sim_coords are given in origin_coord space, but we need them in
            # the current coord space, so we
            # 1. find the origin_coords that correspond to the coords
            # 2. find the indices of those that are closest to the sim_coords
            # 3. use these indices to index into the current coords
            origin_coord = batch["origin_coord"]
            coord = batch["coord"]
            inverse = batch["inverse"]

            # Reshape the sim_coords to be flat
            sim_coords_origin_lengths = [c.shape[0] for c in sim_coordss_origin]
            sim_coords_origin_flat = np.concatenate(sim_coordss_origin, axis=0)
            sim_coords_origin_flat = torch.tensor(sim_coords_origin_flat, device=device)

            # find the origin_coords that correspond to the coords
            coords_origin_with_corr_coord = origin_coord[inverse]

            # find the indices of those that are closest to the sim_coords
            sim_coords_origin_flat_exp = sim_coords_origin_flat.unsqueeze(1)
            coords_origin_with_corr_coord_exp = coords_origin_with_corr_coord.unsqueeze(
                0
            )
            dists = torch.norm(
                sim_coords_origin_flat_exp - coords_origin_with_corr_coord_exp, dim=2
            )
            closest_indices = torch.argmin(dists, dim=1)  # (M,)

            # use these indices to index into the current coords
            sim_coords_flat = coord[closest_indices]

            # Now we need to un-flatten the sim_coords to be per-sample
            sim_coordss = torch.split(sim_coords_flat, sim_coords_origin_lengths, dim=0)
            sim_coordss = [c.cpu().numpy() for c in sim_coordss]

            sim_pointss, selected_coordss = pl_module.sim(
                batch_or_point=batch,
                sim_coordss=sim_coordss,
                absolute_similarity=True,
            )

            # Output is a list of Point objects, that have a (M, N, 3) sim_colors attribute
            # and a (N, 3) coord attribute
            # we first pair a uid with each Point object, and then iterate over the sim_colors
            for uid, sim_points, selected_coords in zip(
                uids, sim_pointss, selected_coordss
            ):
                name_to_coord = split_dict[uid]
                coord = sim_points.coord
                sim_colors = sim_points.sim_colors
                for (name, _), sim_color, selected_coord in zip(
                    name_to_coord.items(), sim_colors, selected_coords
                ):
                    sim_coord, sim_color = add_target(
                        coord=coord,
                        color=sim_color,
                        target=selected_coord,
                        target_color=[1.0, 0.0, 1.0],
                        size=1,
                    )
                    yield (
                        f"{uid}/{name}",
                        torch.tensor(sim_coord, dtype=torch.float32),
                        torch.tensor(sim_color, dtype=torch.float32),
                    )


@dataclass
class ClassDefinition:
    """
    Represents the consolidated mappings for a specific class summary.

    This structure holds the re-indexed class and color maps, along with
    a mapping from the new summary IDs back to the original class IDs.
    """

    id_map: dict[str, list[int]] = field(
        default_factory=dict,
        metadata={
            "description": "Maps new summary class IDs (str) to lists of original class IDs (int)."
        },
    )
    class_map: dict[str, str] = field(
        default_factory=dict,
        metadata={
            "description": "Maps new summary class IDs (str) to their corresponding class names (str)."
        },
    )
    color_map: dict[str, list[int]] = field(
        default_factory=dict,
        metadata={
            "description": "Maps new summary class IDs (str) to their RGB color values (List[int])."
        },
    )


@registry.register(category=CATEGORY_NAME, name="segment")
class LogSegmentCallback(BasePcdLoggingCallback):
    """
    Callback to log point clouds with semantic segmentation for multiple class definitions.
    """

    def __init__(
        self,
        enable_linear: bool,
        dataset_names: list[str],
        has_gt_segment: dict[str, bool],
        class_summaries: dict[str, dict[str, ClassDefinition]],
        original_class_summary_only: bool,
        remap: dict[str, str] | None,
        num_samples: int,
        log_first: bool,
        log_interval: int,
        custom_additional_log_steps: list[int],
        log_format: str,
        legend_log_format: str,
        log_original_color_first: bool = True,
    ):
        super().__init__(
            log_first=log_first,
            log_interval=log_interval,
            custom_additional_log_steps=custom_additional_log_steps,
            log_format=log_format,
            log_original_color_first=log_original_color_first,
        )
        self.enable_linear = enable_linear
        self.dataset_names = dataset_names
        self.has_gt_segment = has_gt_segment
        self.num_samples = num_samples
        self.legend_log_format = legend_log_format
        self.remap = remap or {}
        self.original_class_summary_only = original_class_summary_only

        # 1. Apply remapping to the entire class_summaries structure
        self.class_summaries = {}
        for scene_name, summaries in class_summaries.items():
            scene_class_summaries = {}
            for summary_name, summary in summaries.items():
                if self.original_class_summary_only and summary_name != "original":
                    continue
                summary = ClassDefinition(**summary)
                scene_class_summaries[summary_name] = summary
            self.class_summaries[scene_name] = scene_class_summaries

        for to_name, from_name in self.remap.items():
            if from_name in self.class_summaries:
                self.class_summaries[to_name] = self.class_summaries[from_name]

        self.summary_lookup_tables = None

        # Status
        self.legends_logged = set()

    def setup(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule, stage: str
    ) -> None:
        output = super().setup(trainer, pl_module, stage)
        if stage != "fit":
            return output

        device = pl_module.device
        # --- 2. Pre-compute the label remapping lookup tables ---
        self.summary_lookup_tables: dict[str, dict[str, torch.Tensor]] = {}
        for ds_name, summaries in self.class_summaries.items():
            self.summary_lookup_tables[ds_name] = {}
            for summary_name, summary in summaries.items():
                id_map = {int(k): v for k, v in summary.id_map.items()}

                # Find the highest original ID that needs to be mapped
                all_old_ids = [val for sublist in id_map.values() for val in sublist]
                if not all_old_ids:
                    # If no mappings, create an empty tensor as a placeholder
                    self.summary_lookup_tables[ds_name][summary_name] = torch.tensor(
                        [], dtype=torch.long
                    )
                    continue

                max_original_id = max(all_old_ids)

                # Create a lookup table to map original GT labels to new summary labels
                # The table is indexed by the original ID. The value is the new summary ID.
                # We do +2, so -1 is free for undefined
                lookup_table = torch.full((max_original_id + 2,), -1, dtype=torch.long)
                for new_idx, old_indices in id_map.items():
                    if new_idx != -1 and old_indices:
                        lookup_table[torch.tensor(old_indices, dtype=torch.long)] = (
                            new_idx
                        )

                lookup_table = lookup_table.to(device)
                self.summary_lookup_tables[ds_name][summary_name] = lookup_table

        return output

    # --- Abstract Methods ---

    @rank_zero_only
    def _log_scheduled_pcds(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        log_initial_set = not self.original_logged

        for split in ("train_log", "val_log"):
            for dataset_name in self.dataset_names:
                dataloader = self.partial_dataloaders[dataset_name][split]

                # --- Loop over each class summary definition ---
                for summary_name, summary in self.class_summaries[dataset_name].items():
                    # Log original color once per dataset (independent of summaries)
                    if log_initial_set:
                        original_gen = self._get_original_color_pcds(
                            dataloader=dataloader,
                            pl_module=pl_module,
                            summary_name=summary_name,
                        )
                        self._log_point_clouds(
                            trainer=trainer,
                            pcd_generator=original_gen,
                            log_type_name="Original Color",
                            dataset_name=dataset_name,
                            split=split,
                            pcd_log_type=PcdLogType.COLOR,
                        )

                        normal_gen = self._get_normal_color_pcds(
                            dataloader=dataloader,
                            pl_module=pl_module,
                            summary_name=summary_name,
                        )
                        self._log_point_clouds(
                            trainer=trainer,
                            pcd_generator=normal_gen,
                            log_type_name="Normal Color",
                            dataset_name=dataset_name,
                            split=split,
                            pcd_log_type=PcdLogType.NORMAL,
                        )

                    # Log Ground Truth Segmentation for this summary
                    if self.has_gt_segment[dataset_name]:
                        gt_seg_gen = self._get_gt_seg_pcds(
                            dataloader=dataloader,
                            pl_module=pl_module,
                            summary=summary,
                            summary_name=summary_name,
                            dataset_name=dataset_name,
                        )
                        self._log_point_clouds(
                            trainer=trainer,
                            pcd_generator=gt_seg_gen,
                            log_type_name=f"GT Segment ({summary_name})",
                            dataset_name=dataset_name,
                            split=split,
                            pcd_log_type=PcdLogType.GROUND_TRUTH,
                        )

                    # Log Legend for this summary (once)
                    if (dataset_name, summary_name) not in self.legends_logged:
                        name_to_color = {
                            name: summary.color_map[id]
                            for id, name in summary.class_map.items()
                        }
                        legend_image = create_legend_image(
                            name_to_color_map=name_to_color,
                            title=f"{dataset_name} Legend ({summary_name})",
                        )
                        legend_log_name = self.legend_log_format.format(
                            dataset_name=f"{dataset_name}/{summary_name}"
                        )
                        wandb.log({legend_log_name: legend_image})
                        self.legends_logged.add((dataset_name, summary_name))

                # Log Model Segmentation for this summary
                model_seg_gen = self._get_model_segment_pcds(
                    dataloader=dataloader,
                    pl_module=pl_module,
                    dataset_name=dataset_name,
                )
                self._log_point_clouds(
                    trainer=trainer,
                    pcd_generator=model_seg_gen,
                    log_type_name=f"Model Segment",
                    dataset_name=dataset_name,
                    split=split,
                    pcd_log_type=PcdLogType.PREDICTION,
                )

        if log_initial_set:
            self.original_logged = True
        logger.debug("Finished logging point clouds for this step.")

    @override
    def _initialize_dataloaders(self, trainer: pl.Trainer) -> dict:
        """Initializes dataloaders for unique scene visualization."""
        dataset_names = self.dataset_names

        partial_dataloaders = {}
        for dataset_name in dataset_names:
            partial_dataloaders[dataset_name] = {}
            for split in ("train_log", "val_log"):
                dataloader = trainer.datamodule.unique_scenes_dataloader(
                    dataset_name=dataset_name,
                    num_scenes=self.num_samples,
                    split=split,
                    batch_size=1,
                )
                partial_dataloaders[dataset_name][split] = dataloader
        return partial_dataloaders

    # --- Point Cloud Data Generators ---

    @override(check_signature=False)
    def _get_original_color_pcds(
        self,
        dataloader,
        pl_module,
        summary_name: str,
    ) -> Generator[tuple[str, torch.Tensor, torch.Tensor], Any, None]:
        """Generator for point clouds with their original colors."""
        super_gen = super()._get_original_color_pcds(
            dataloader=dataloader, pl_module=pl_module
        )
        net_strs = []
        if self.enable_linear:
            net_strs.append("linear")

        for name, coord, color in super_gen:
            for net_str in net_strs:
                yield (f"{name}/{summary_name}/max/{net_str}", coord, color)

    @override(check_signature=False)
    def _get_normal_color_pcds(
        self, dataloader, pl_module, summary_name: str
    ) -> Generator[tuple[str, torch.Tensor, torch.Tensor], Any, None]:
        """Generator for point clouds with their normal colors."""
        super_gen = super()._get_normal_color_pcds(
            dataloader=dataloader, pl_module=pl_module
        )
        net_strs = []
        if self.enable_linear:
            net_strs.append("linear")

        for name, coord, color in super_gen:
            for net_str in net_strs:
                yield (f"{name}/{summary_name}/max/{net_str}", coord, color)

    def _log_seg(
        self,
        point: Point,
        segment_output: dict,
        uids: list[str],
        summary_name: str,
    ) -> Generator[tuple[str, torch.Tensor, torch.Tensor], Any, None]:
        if "linear_colors" in segment_output:
            log_color = segment_output["linear_colors"]
            point.segment_color = log_color
            colored_pcds = split_point(point)

            for uid, pcd in zip(uids, colored_pcds):
                yield f"{uid}/{summary_name}/max/linear", pcd.coord, pcd.segment_color

    @staticmethod
    def _color_classes(
        classes: torch.Tensor,
        lookup_table: torch.Tensor,
        max_original_id: int,
        color_map: dict,
        device: torch.device,
    ) -> torch.Tensor:
        # B. Remap predictions to the current summary's label space
        mapped_preds = lookup_table[classes.clamp(-1, max_original_id)]

        # C. Color the points using the summary's color map
        segment_colors = torch.zeros(classes.shape[0], 3, device=device)
        for label_idx, color in color_map.items():
            mask = mapped_preds == label_idx
            if mask.any():
                segment_colors[mask] = torch.tensor(
                    color, device=device, dtype=torch.float32
                )
        return segment_colors

    def _get_gt_seg_pcds(
        self,
        dataloader,
        pl_module,
        summary: ClassDefinition,
        summary_name: str,
        dataset_name: str,
    ) -> Generator[tuple[str, torch.Tensor, torch.Tensor], Any, None]:
        """
        Generator for GT segments. REMAPS the labels and colors them here in the callback.
        """
        device = pl_module.device
        color_map = {int(k): v for k, v in summary.color_map.items()}

        # Create a lookup table to map original GT labels to new summary labels
        lookup_table = self.summary_lookup_tables[dataset_name][summary_name]
        if lookup_table.numel() == 0:
            raise RuntimeError(
                f"No remapping lookup table defined for summary '{summary_name}' in dataset '{dataset_name}'."
            )
        max_original_id = lookup_table.shape[0] - 1

        for batch in dataloader:
            batch = batch_to(batch, device=device)
            point = batch_to_point(batch)["point_for_prediction"]
            uids = list(dict.fromkeys(batch["uid"]))

            # 1. Remap original labels to summary labels
            original_segment = batch["segment"]
            # 2. Color the points using the summary's color map
            segment_colors = self._color_classes(
                classes=original_segment,
                lookup_table=lookup_table,
                max_original_id=max_original_id,
                color_map=color_map,
                device=device,
            )

            simulated_output = {
                "linear_colors": segment_colors / 255.0,
            }
            yield from self._log_seg(point, simulated_output, uids, summary_name)

    def _get_model_segment_pcds(
        self,
        dataloader,
        pl_module,
        dataset_name: str,
    ) -> Generator[tuple[str, torch.Tensor, torch.Tensor], Any, None]:
        """
        Generator for model segments. Gets raw predictions from the model once,
        then remaps and colors them for each summary within the callback using pre-computed LUTs.
        """
        device = pl_module.device

        for batch in dataloader:
            batch = batch_to(batch, device=device)
            uids = list(dict.fromkeys(batch["uid"]))

            # Determine the correct dataset name for the model's segmentation head
            if dataset_name in self.remap:
                dataset_name_for_model = self.remap[dataset_name]
            else:
                dataset_name_for_model = dataset_name
            batch["metadata"]["dataset_name"] = dataset_name_for_model

            # 1. Get RAW PREDICTIONS from the model.
            #    We pass class_to_color_maps=None because we will do the coloring here.
            segment_output = pl_module.segment(
                batch_or_point=batch,
                dataset_name=dataset_name_for_model,
                class_to_color_map=None,  # Crucial: Perform coloring in the callback
                principal_only=True,
            )
            point = segment_output["point"]

            # 2. Loop through each summary to apply its specific remapping and coloring.
            for summary_name, summary in self.class_summaries[dataset_name].items():
                colors_for_summary = {}
                color_map = {int(k): v for k, v in summary.color_map.items()}

                # Fetch the correct, pre-computed remapping table for this summary
                lookup_table = self.summary_lookup_tables[dataset_name][summary_name]
                if lookup_table.numel() == 0:
                    raise RuntimeError(
                        f"No remapping lookup table defined for summary '{summary_name}' in dataset '{dataset_name}'."
                    )

                lookup_table = lookup_table.to(device)
                max_original_id = lookup_table.shape[0] - 1

                # --- Process LINEAR head predictions ---
                if self.enable_linear and "linear_preds" in segment_output:
                    # A. Get the model's raw predictions in the original label space
                    original_preds = segment_output["linear_preds"]
                    segment_colors = self._color_classes(
                        classes=original_preds,
                        lookup_table=lookup_table,
                        max_original_id=max_original_id,
                        color_map=color_map,
                        device=device,
                    )
                    colors_for_summary["linear_colors"] = segment_colors / 255.0

                # 3. Yield the correctly colored point cloud for this summary
                if colors_for_summary:
                    yield from self._log_seg(
                        point, colors_for_summary, uids, summary_name
                    )


@registry.register(category=CATEGORY_NAME, name="log_gradient_status")
class LogGradientStatusCallback(pl.Callback):
    def __init__(
        self,
        custom_additional_log_steps: list[int],
        log_first: bool = True,
        print_to_console: bool = False,
    ):
        """
        Callback to log the gradient status.
        """
        super().__init__()
        self.log_first = log_first
        self.custom_additional_log_steps = custom_additional_log_steps
        self.print_to_console = print_to_console

        self.first_logged = False
        self.last_logged_step = -1

    def _should_log_this_step(self, current_step: int) -> bool:
        """
        Determines if logging should occur at the current training step.
        """
        # 1. First, check for conditions that PREVENT logging.
        # Don't log if we've already logged at this exact step.
        if current_step == self.last_logged_step:
            return False

        # 2. Next, check for the three conditions that TRIGGER logging.
        # Trigger if it's the very first designated logging step.
        is_first_log = self.log_first and not self.first_logged

        # NEW: Trigger if the current step is in our custom list of steps.
        is_custom_step = current_step in self.custom_additional_log_steps

        # We log if ANY of the trigger conditions are true.
        if is_first_log or is_custom_step:
            # If we are logging, update the state flags.
            self.first_logged = True
            self.last_logged_step = current_step
            return True

        # 3. If no trigger conditions were met, do not log.
        return False

    @rank_zero_only
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        current_step = trainer.global_step
        should_log = self._should_log_this_step(current_step)
        if not should_log:
            return

        log_model_gradient_status(
            logger,
            model=pl_module,
            print_to_console=self.print_to_console,
            title_suffix=f" at {current_step}",
        )
        self.has_run = True


def remove_artifact(artifact: wandb.Artifact) -> None:
    """
    Removes all aliases from a given W&B artifact and then deletes it.

    Args:
        artifact (wandb.Artifact): The artifact to be removed.
    """
    # Ensure artifact is fully uploaded before modifying
    artifact.wait()
    # Remove all aliases
    artifact.aliases.clear()
    artifact.save()
    # Delete the artifact
    artifact.delete()


@registry.register(category=CATEGORY_NAME, name="wandb_checkpoint")
class WandbModelCheckpoint(ModelCheckpoint):
    def __init__(self, **kwargs):
        """
        A ModelCheckpoint callback that logs saved checkpoints to W&B asynchronously
        and ensures that artifacts are deleted from W&B when local files are removed.
        """
        super().__init__(**kwargs)

        # --- NEW: Thread-safe mechanisms ---
        self._lock = threading.Lock()
        self.upload_queue = queue.Queue()
        self.deletion_queue = queue.Queue()
        self.logged_artifacts = {}  # {filepath: artifact}

        self._stop_event = threading.Event()

        # --- NEW: Separate threads for upload and deletion ---
        self._upload_thread = threading.Thread(target=self._upload_worker, daemon=True)
        self._upload_thread.start()

        self._deletion_thread = threading.Thread(
            target=self._deletion_worker, daemon=True
        )
        self._deletion_thread.start()

    def _save_checkpoint(self, trainer, filepath: str):
        """
        Overrides `_save_checkpoint` to save locally and then queue the upload to W&B.
        This method is now fast and non-blocking.
        """
        super()._save_checkpoint(trainer, filepath)

        logger.info(f"[W&B Checkpoint] Queuing for upload: {filepath}")

        # --- MODIFIED: Put info into a queue instead of uploading directly ---
        # We pass the filepath and the monitored score to the background thread.
        metric_value = trainer.callback_metrics.get(self.monitor)
        score = metric_value.item() if metric_value is not None else None
        self.upload_queue.put((filepath, score))

    def _upload_worker(self):
        """
        Background thread that waits for checkpoints in the queue and uploads them.
        """
        while not self._stop_event.is_set():
            try:
                filepath, score = self.upload_queue.get(timeout=1)
            except queue.Empty:
                continue

            try:
                if not os.path.exists(filepath):
                    logger.warning(
                        f"[W&B Upload Worker] No checkpoint found at {filepath}. Skipping upload."
                    )
                    continue

                logger.info(f"[W&B Upload Worker] Starting upload for: {filepath}")

                model_name = os.path.relpath(filepath, self.dirpath)
                model_save_name = model_name[:-5]  # Remove .ckpt
                sanitized_model_save_name = model_save_name.replace("/", "_").replace(
                    "=", "-"
                )

                # Handle deletion of the previous 'last' model artifact
                if sanitized_model_save_name.startswith("last"):
                    try:
                        # Use the public API to find the previous artifact
                        api = wandb.Api()
                        old_artifact = api.artifact(
                            f"{wandb.run.entity}/{wandb.run.project}/{sanitized_model_save_name}:latest",
                            type="model",
                        )
                        logger.debug(
                            f"[W&B Upload Worker] Queued old 'last' artifact for deletion: {old_artifact.name}"
                        )
                        self.deletion_queue.put(old_artifact)
                    except wandb.errors.CommError:
                        logger.info(
                            f"[W&B Upload Worker] No previous 'last' artifact found to delete."
                        )
                    except Exception as e:
                        logger.error(
                            f"[W&B Upload Worker] Failed to queue previous 'last' artifact for deletion: {e}"
                        )

                artifact = wandb.Artifact(name=sanitized_model_save_name, type="model")
                artifact.add_file(filepath)

                # Add score as metadata for easier filtering in the W&B UI
                if score is not None:
                    artifact.metadata[self.monitor] = score

                logged_artifact = wandb.run.log_artifact(artifact, aliases=["latest"])

                # --- MODIFIED: Use lock for thread-safe dictionary access ---
                with self._lock:
                    self.logged_artifacts[filepath] = logged_artifact

                logger.info(
                    f"[W&B Upload Worker] Finished logging artifact: {logged_artifact.name}"
                )

                # --- NEW: Delete local checkpoint after successful upload ---
                try:
                    os.remove(filepath)
                    logger.info(
                        f"[W&B Upload Worker] Deleted local checkpoint: {filepath}"
                    )
                except Exception as del_e:
                    logger.warning(
                        f"[W&B Upload Worker] Failed to delete local checkpoint {filepath}: {del_e}"
                    )

            except Exception as e:
                logger.error(
                    f"[W&B Upload Worker] Error during artifact upload for {filepath}: {e}"
                )

    def _remove_checkpoint(self, trainer, filepath: str):
        """Overrides `_remove_checkpoint` to queue the corresponding W&B artifact for deletion."""
        super()._remove_checkpoint(trainer, filepath)

        # --- MODIFIED: Use lock for thread-safe dictionary access ---
        with self._lock:
            if filepath in self.logged_artifacts:
                artifact = self.logged_artifacts.pop(filepath)
                self.deletion_queue.put(artifact)
                logger.debug(
                    f"[W&B Checkpoint] Queued W&B artifact for deletion: {artifact.name}"
                )

    def _deletion_worker(self):
        """
        Background thread that continuously deletes artifacts from the queue.
        """
        while not self._stop_event.is_set():
            try:
                artifact = self.deletion_queue.get(timeout=1)
                logger.debug(
                    f"[W&B Deletion Worker] Deleting artifact: {artifact.name}"
                )
                remove_artifact(artifact=artifact)
                logger.info(
                    f"[W&B Deletion Worker] Successfully deleted artifact: {artifact.name}"
                )
            except queue.Empty:
                continue
            except Exception as e:
                logger.warning(f"[W&B Deletion Worker] Error deleting artifact: {e}")

    def on_train_end(self, trainer, pl_module):
        """Cleans up threads and ensures all pending operations are finished."""
        super().on_train_end(trainer, pl_module)

        logger.info(
            "[W&B Checkpoint] Training ended. Finalizing uploads and deletions..."
        )

        # Wait for queues to be empty before stopping threads
        self.upload_queue.join()
        self.deletion_queue.join()

        self._stop_event.set()
        self._upload_thread.join(timeout=30)
        self._deletion_thread.join(timeout=30)

        logger.info("[W&B Checkpoint] Finalization complete.")


@registry.register(category=CATEGORY_NAME, name="extended_early_stopping")
class ExtendedEarlyStoppingCallback(EarlyStopping):
    def __init__(self, start_epoch: int = 0, min_monitor_value: float = None, **kwargs):
        """
        Extends the EarlyStopping callback to delay activation until a given epoch
        (and optionally, until a given monitor value is reached).

        Args:
            start_epoch (int): The epoch after which early stopping may be activated.
            min_monitor_value (float, optional): The minimum value (or maximum, depending on mode)
                that the monitored quantity must reach before early stopping is enabled.
            **kwargs: All other parameters are passed to the base EarlyStopping callback.
        """
        super().__init__(**kwargs)
        self.start_epoch = start_epoch
        self.min_monitor_value = min_monitor_value

    def on_validation_end(self, trainer, pl_module):
        # Check if current epoch is less than the minimum required epoch.
        if trainer.current_epoch < self.start_epoch:
            # Early stopping is disabled until the specified start_epoch.
            return

        # If a minimum monitor value is specified, check if it is reached.
        if self.min_monitor_value is not None:
            monitor_value = trainer.callback_metrics.get(self.monitor)
            # If the monitored value is not available, we simply skip the early stopping check.
            if monitor_value is None:
                return

            # Depending on the mode, check if the monitored value meets the threshold.
            if self.mode == "min" and monitor_value > self.min_monitor_value:
                # For mode 'min', we wait until the metric drops below the threshold.
                return
            if self.mode == "max" and monitor_value < self.min_monitor_value:
                # For mode 'max', we wait until the metric exceeds the threshold.
                return

        # Otherwise, call the parent callback's logic to check for early stopping.
        super().on_validation_end(trainer, pl_module)


@registry.register(category=CATEGORY_NAME, name="delayed_summary")
class DelayedRichModelSummary(RichModelSummary):
    """
    A custom RichModelSummary callback that delays printing the model summary
    until the end of the first training epoch.

    This can be useful when the model structure is not fully defined or
    modified during the initial training steps.

    Args:
        max_depth (int): The maximum depth of layer nesting that the summary
                         will include. A value of 0 prints a summary of the
                         top-level modules only.
    """

    def __init__(self, max_depth: int = 1):
        super().__init__(max_depth)
        self._has_printed_summary = False

    @override
    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """
        This method is called at the beginning of the training.
        We override it to prevent the summary from being printed immediately.
        """
        pass

    @override
    def on_train_epoch_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        """
        At the start of the first training epoch, print and log the summary.
        """
        if self._max_depth == 0 or self._has_printed_summary:
            return

        if not trainer.is_global_zero:
            return

        # Get summary data from the base class helper
        model_summary = self._summary(trainer, pl_module)
        summary_data = model_summary._get_summary_data()

        # Call the static summarize method with all the required data
        self.summarize(
            trainer,
            summary_data,
            model_summary.total_parameters,
            model_summary.trainable_parameters,
            model_summary.model_size,
        )
        self._has_printed_summary = True

    @staticmethod
    def summarize(
        trainer: pl.Trainer,
        summary_data: list[tuple[str, list[str]]],
        total_parameters: int,
        trainable_parameters: int,
        model_size: float,
        **summarize_kwargs: Any,
    ) -> None:
        """
        Prints a summary of the model and logs it to wandb.

        Args:
            trainer: The PyTorch Lightning Trainer instance.
            summary_data: A list of tuples containing the layer-wise summary.
            total_parameters: Total number of parameters in the model.
            trainable_parameters: Number of trainable parameters.
            model_size: Estimated model size in megabytes.
        """
        console = get_console()

        # --- Rich Table for Console Output ---
        table = Table(header_style=summarize_kwargs.get("header_style", "bold magenta"))
        columns = [item[0] for item in summary_data]
        for col in columns:
            table.add_column(col, justify="left" if col == "Name" else "right")

        rows = list(zip(*(item[1] for item in summary_data)))
        for row in rows:
            table.add_row(*row)

        console.print(table)

        non_trainable_params = total_parameters - trainable_parameters

        grid = Table.grid(expand=True, padding=(0, 1))
        grid.add_column()
        grid.add_column()
        grid.add_row(
            f"[bold]Trainable params[/]:",
            f"{get_human_readable_count(trainable_parameters)}",
        )
        grid.add_row(
            f"[bold]Non-trainable params[/]:",
            f"{get_human_readable_count(non_trainable_params)}",
        )
        grid.add_row(
            f"[bold]Total params[/]:", f"{get_human_readable_count(total_parameters)}"
        )
        grid.add_row(
            f"[bold]Total estimated model params size (MB)[/]:", f"{model_size:.2f}"
        )
        console.print(grid)

        # 1. Log the main model summary table
        wandb_layer_table = wandb.Table(columns=columns, data=rows)

        # 2. Log the statistics table
        stats_data = [
            ["Trainable params", trainable_parameters],
            ["Non-trainable params", non_trainable_params],
            ["Total params", total_parameters],
            ["Model Size (MB)", round(model_size, 2)],
        ]
        wandb_stats_table = wandb.Table(columns=["Category", "Count"], data=stats_data)

        # 3. Commit them to the wandb run
        wandb.log(
            {
                "Model Summary": wandb_layer_table,
                "Parameter Statistics": wandb_stats_table,
            }
        )


@registry.register(category=CATEGORY_NAME, name="computation_graph")
class WandbComputationGraphCallback(pl.Callback):
    """
    Logs the PyTorch computation graph to W&B.

    This callback generates a visual graph of the model's computation
    path from the loss of the first training batch and logs it as an
    image to the Weights & Biases run.
    """

    def __init__(self, filename="computation_graph.png"):
        """
        Args:
            filename (str): The temporary filename for the saved graph image.
        """
        super().__init__()
        self.filename = filename
        self._graph_logged = False  # Ensures the graph is logged only once

    @rank_zero_only
    def on_before_backward(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        loss: torch.Tensor,
    ) -> None:
        """
        Called when the train batch ends.

        Logs the graph on the first batch of the training run.
        """
        # --- Check if we should log the graph ---
        # 1. Ensure this is the first batch of the entire training run.
        # 2. Ensure we haven't already logged a graph.
        # 3. Ensure a W&B logger is available.
        if self._graph_logged:
            return

        # --- Generate and Log the Graph ---
        try:
            # Generate the computation graph
            # We pass all named parameters of the model to color-code them in the graph
            graph = make_dot(loss, params=dict(pl_module.named_parameters()))

            txt_filename = f"{self.filename}_source.txt"
            with open(txt_filename, "w") as f:
                f.write(graph.source)

            # Save the graph to a file
            graph.render(
                os.path.splitext(self.filename)[0],
                format=os.path.splitext(self.filename)[1].replace(".", ""),
            )

            # Log the image to W&B
            print(f"Logging computation graph to W&B as '{self.filename}'...")
            wandb.log(
                {
                    "computation_graph": wandb.Image(
                        self.filename, caption="Model Computation Graph"
                    )
                }
            )
            wandb.save(txt_filename)

            # Mark as logged
            self._graph_logged = True

        except Exception as e:
            print(f"Failed to generate or log computation graph: {e}")
            # Mark as handled to avoid repeated errors
            self._graph_logged = True

        finally:
            # Clean up the generated file
            if os.path.exists(self.filename):
                os.remove(self.filename)
            if os.path.exists(txt_filename):
                os.remove(txt_filename)
            if os.path.exists(
                self.filename.replace(".png", "")
            ):  # torchviz also creates a file without extension
                os.remove(self.filename.replace(".png", ""))


@registry.register(category=CATEGORY_NAME, name="training_progress")
class TrainingProgressLogger(pl.Callback):
    """
    A PyTorch Lightning callback to log the training progress in terms of
    overall percentage and epoch percentage at the end of each training batch.
    """

    def __init__(self, in_percent: bool = True):
        super().__init__()
        if in_percent:
            self.multiplier = 100.0
        else:
            self.multiplier = 1.0

    @rank_zero_only
    def on_train_batch_end(
        self,
        trainer: "pl.Trainer",
        pl_module: "pl.LightningModule",
        outputs,
        batch,
        batch_idx: int,
    ) -> None:
        """
        Called at the end of the training batch.
        """
        # Ensure estimated_total_steps is available and not zero to avoid division by zero
        estimated_total_steps = pl_module.estimated_total_steps
        if estimated_total_steps is None or estimated_total_steps == 0:
            return

        multiplier = float(self.multiplier)
        # Calculate the overall percentage of training completed
        overall_percentage = (trainer.global_step + 1) / estimated_total_steps
        overall_percentage *= multiplier
        pl_module.log(
            "overall_percentage",
            overall_percentage,
            on_step=True,
            on_epoch=False,
            prog_bar=True,
            logger=True,
        )

        # Calculate the percentage of the current epoch completed
        val_check_interval_steps = (
            trainer.val_check_interval // trainer.accumulate_grad_batches
        )
        progress = (trainer.global_step % val_check_interval_steps) + 1
        epoch_percentage = progress / val_check_interval_steps
        epoch_percentage *= multiplier
        pl_module.log(
            "epoch_percentage",
            epoch_percentage,
            on_step=True,
            on_epoch=False,
            prog_bar=True,
            logger=True,
        )


@registry.register(category=CATEGORY_NAME, name="max_step_progressbar")
class RichProgressBarCallback(RichProgressBar):
    def __init__(self, refresh_rate=1, leave=False, console_kwargs=None):
        theme = RichProgressBarTheme(
            description="green_yellow",
            progress_bar="green1",
            progress_bar_finished="green1",
            progress_bar_pulse="#6206E0",
            batch_progress="green_yellow",
            time="grey82",
            processing_speed="grey82",
            metrics="grey82",
            metrics_text_delimiter="\n",
            metrics_format=".3e",
        )
        super().__init__(refresh_rate, leave, theme, console_kwargs)

    def on_train_batch_end(
        self,
        trainer: "pl.Trainer",
        pl_module: "pl.LightningModule",
        outputs: dict,
        batch: object,
        batch_idx: int,
    ) -> None:
        # Let the original RichProgressBar handle its base updates
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)

        if not self.progress or not self.train_progress_bar_id or not trainer.max_steps:
            return

        # 1. Manually update the main description to show step-based progress
        total_num_epochs = int(
            math.ceil(trainer.max_steps / trainer.val_check_interval)
        )
        current_epoch = (trainer.global_step // trainer.val_check_interval) + 1

        # 2. Calculate progress within the current validation interval
        # The user wants step % val_check_interval, but step starts at 1 for the user.
        # global_step is 0-indexed, so trainer.global_step + 1 is the current step number.
        current_step_in_cycle = (trainer.global_step % trainer.val_check_interval) + 1
        description = f"Epoch {current_epoch}/{total_num_epochs}"
        styled_description = (
            f"[{self.theme.description}]{description}"
            if self.theme.description
            else description
        )

        # 3. Update the task with both the new description and the new progress values
        self.progress.update(
            self.train_progress_bar_id,
            description=styled_description,
            completed=current_step_in_cycle,
            total=trainer.val_check_interval,
        )

    def get_metrics(self, trainer: "pl.Trainer", model: "pl.LightningModule") -> dict:
        items = super().get_metrics(trainer, model)
        items.pop("v_num", None)

        if trainer.val_check_interval and trainer.max_steps and trainer.global_step > 0:
            steps_until_next_val = trainer.val_check_interval - (
                (trainer.global_step - 1) % trainer.val_check_interval
            )
            items["next_val"] = f"in {steps_until_next_val} steps"

        return items


@registry.register(category=CATEGORY_NAME, name="detailed_timer")
class DetailedTimerCallback(pl.Callback):
    """
    A single-GPU callback to log detailed timings of a training step for each rank.
    - data_loading: Time between the end of the last batch and the start of the current one.
    - forward_pass: Time from batch start to just before backward pass.
    - backward_pass: Duration of the backward pass.
    - step_processing: Combined forward and backward pass time (computation only).
    - step_full: Total time from the start of the previous batch to the start of the current one.

    All timings are gathered in a single operation to minimize performance overhead.
    """

    def __init__(self):
        super().__init__()
        self.start_times: dict[str, float] = {}
        self.last_batch_start_time: float = 0.0
        self.last_batch_end_time: float = 0.0
        # This will hold the full step time calculated at the start of the current batch
        self.current_full_step_time: float = 0.0

    def setup(self, trainer, pl_module, stage):
        nccl_debug = os.getenv("TORCH_NCCL_DEBUG", None)
        logger.info(f"Using TORCH_NCCL_DEBUG={nccl_debug}")
        nccl_timeout = os.getenv("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "480")
        logger.info(f"Using TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC={nccl_timeout}")
        return super().setup(trainer, pl_module, stage)

    def on_train_epoch_start(
        self, trainer: "pl.Trainer", pl_module: "pl.LightningModule"
    ):
        """Reset timers at the start of the epoch for every rank."""
        # Initialize both to the same time to have a clean start for the first batch.
        self.last_batch_start_time = time.monotonic()
        self.last_batch_end_time = self.last_batch_start_time

    def on_train_batch_start(
        self,
        trainer: "pl.Trainer",
        pl_module: "pl.LightningModule",
        batch: Any,
        batch_idx: int,
    ):
        """Record start times and calculate the full step duration for the previous step."""
        current_time = time.monotonic()

        # ✅ Calculate the full step time for the *previous* step (from its start to our start)
        # For the very first batch, this will be near zero, which is correct.
        self.current_full_step_time = current_time - self.last_batch_start_time

        # Record start time for the current step's forward pass calculation
        self.start_times["batch_start"] = current_time

        # Update the 'last_batch_start_time' for the *next* iteration
        self.last_batch_start_time = current_time

    def on_before_backward(
        self, trainer: "pl.Trainer", pl_module: "pl.LightningModule", loss: torch.Tensor
    ):
        """Record the start time for the backward pass."""
        self.start_times["backward_start"] = time.monotonic()

    def on_train_batch_end(
        self,
        trainer: "pl.Trainer",
        pl_module: "pl.LightningModule",
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ):
        """Calculate all timings, gather them, and log from rank 0."""
        batch_end_time = time.monotonic()

        # 1. CALCULATE timings
        data_loading_time = self.start_times["batch_start"] - self.last_batch_end_time
        forward_pass_time = (
            self.start_times.get("backward_start", batch_end_time)
            - self.start_times["batch_start"]
        )
        backward_pass_time = batch_end_time - self.start_times.get(
            "backward_start", batch_end_time
        )

        # ✅ Renamed metric: computation time for the current step
        step_processing_time = batch_end_time - self.start_times["batch_start"]

        # Use the full step time that was calculated in on_train_batch_start
        full_step_time = self.current_full_step_time

        # --- 2. Log Metrics ---
        log_data = {
            "timing/data_loading": data_loading_time,
            "timing/forward_pass": forward_pass_time,
            "timing/backward_pass": backward_pass_time,
            "timing/step_processing": step_processing_time,
            "timing/step_full": full_step_time,
        }

        # Use the LightningModule's log_dict for proper logging.
        pl_module.log_dict(
            log_data,
            on_step=True,  # Log at every step.
            on_epoch=False,  # Do not accumulate and log at the end of the epoch.
            prog_bar=False,  # Do not add these to the progress bar.
            logger=True,  # Send to the logger (e.g., WandB, TensorBoard).
        )

        # Update the end time for the next batch's data loading calculation
        self.last_batch_end_time = batch_end_time


@registry.register(category=CATEGORY_NAME, name="milestones")
class MilestoneLogger(pl.Callback):
    """
    Logs major training milestones with counters using pl_module.log(),
    which routes to the configured logger (e.g., Wandb).
    """

    def __init__(self):
        super().__init__()
        # Initialize counters for each event
        self.train_start_count = 0
        self.train_end_count = 0
        self.val_start_count = 0
        self.val_end_count = 0
        self.epoch_start_count = 0
        self.exception_count = 0

    @rank_zero_only
    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """Called when the training begins."""
        logger.info("🚀 Training has officially started!")
        logger.info(f"Current Global Step: {trainer.global_step}")
        self.train_start_count += 1
        wandb.log(
            {"milestones/train_start": float(self.train_start_count)},
        )

    @rank_zero_only
    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """Called when a training epoch begins."""
        logger.info(f"--- Starting Training Epoch {trainer.current_epoch} ---")
        logger.info(f"Callback Epoch Start Count: {self.epoch_start_count + 1}")
        logger.info(f"Current Global Step: {trainer.global_step}")
        self.epoch_start_count += 1
        # This will log at the beginning of each epoch
        wandb.log(
            {"milestones/epoch_start": float(self.epoch_start_count)},
        )

    @rank_zero_only
    def on_validation_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """Called when the validation loop begins."""
        if trainer.sanity_checking:
            logger.info("⚙️ Starting sanity validation check...")
            logger.info(f"Current Global Step: {trainer.global_step}")
        else:
            logger.info("🧐 Moving from training to validation...")
            logger.info(f"Current Global Step: {trainer.global_step}")
            # Only increment and log for actual validation runs
            self.val_start_count += 1
            wandb.log(
                {"milestones/validation_start": float(self.val_start_count)},
            )

    @rank_zero_only
    def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """Called when the validation loop ends."""
        if trainer.sanity_checking:
            logger.info("✅ Sanity validation check finished.")
            logger.info(f"Current Global Step: {trainer.global_step}")
        else:
            logger.info("✅ Validation finished. Moving back to training.")
            logger.info(f"Current Global Step: {trainer.global_step}")
            # Only increment and log for actual validation runs
            self.val_end_count += 1
            wandb.log(
                {"milestones/validation_end": float(self.val_end_count)},
            )

    @rank_zero_only
    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """Called when the training ends."""
        logger.info("🏁 Training finished!")
        logger.info(f"Current Global Step: {trainer.global_step}")
        self.train_end_count += 1
        wandb.log(
            {"milestones/train_end": float(self.train_end_count)},
        )

    @rank_zero_only
    def on_exception(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule, exception: Exception
    ):
        """Called when an exception occurs during training."""
        logger.error(f"🔥 An exception occurred: {exception}", exc_info=True)
        self.exception_count += 1
        wandb.log(
            {"milestones/exceptions": float(self.exception_count)},
        )


@registry.register(category=CATEGORY_NAME, name="milestones_print")
class MilestonePrintLogger(pl.Callback):
    """
    Logs major training milestones with counters using pl_module.log(),
    which routes to the configured logger (e.g., Wandb).
    """

    def __init__(self):
        super().__init__()
        # Initialize counters for each event
        self.train_start_count = 0
        self.train_end_count = 0
        self.val_start_count = 0
        self.val_end_count = 0
        self.epoch_start_count = 0
        self.exception_count = 0

    def _get_prologue(self, trainer: pl.Trainer):
        rank = trainer.global_rank
        pid = os.getpid()
        now = datetime.now()
        timestamp = f"{now:%Y-%m-%d %H:%M:%S},{now.microsecond//1000:03d}"
        return f"{timestamp} DEBUG [Rank {rank} | PID {pid}]"

    def _print(self, message: str, trainer: pl.Trainer):
        prologue = self._get_prologue(trainer)
        message = f"{prologue} {message}"
        print(message, flush=True)

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """Called when the training begins."""
        self._print("🚀 Training has officially started!", trainer)
        self._print(f"Current Global Step: {trainer.global_step}", trainer)
        self.train_start_count += 1

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """Called when a training epoch begins."""
        self._print(f"--- Starting Training Epoch {trainer.current_epoch} ---", trainer)
        self._print(
            f"Callback Epoch Start Count: {self.epoch_start_count + 1}", trainer
        )
        self._print(f"Current Global Step: {trainer.global_step}", trainer)
        self.epoch_start_count += 1

    def on_validation_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """Called when the validation loop begins."""
        if trainer.sanity_checking:
            self._print("⚙️ Starting sanity validation check...", trainer)
            self._print(f"Current Global Step: {trainer.global_step}", trainer)
        else:
            self._print("🧐 Moving from training to validation...", trainer)
            self._print(f"Current Global Step: {trainer.global_step}", trainer)
            # Only increment and log for actual validation runs
            self.val_start_count += 1

    def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """Called when the validation loop ends."""
        if trainer.sanity_checking:
            self._print("✅ Sanity validation check finished.", trainer)
            self._print(f"Current Global Step: {trainer.global_step}", trainer)
        else:
            self._print("✅ Validation finished. Moving back to training.", trainer)
            self._print(f"Current Global Step: {trainer.global_step}", trainer)
            # Only increment and log for actual validation runs
            self.val_end_count += 1

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """Called when the training ends."""
        self._print("🏁 Training finished!", trainer)
        self._print(f"Current Global Step: {trainer.global_step}", trainer)
        self.train_end_count += 1

    def on_exception(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule, exception: Exception
    ):
        """Called when an exception occurs during training."""
        self._print(f"🔥 An exception occurred: {exception}", trainer)
        self.exception_count += 1


@registry.register(category=CATEGORY_NAME, name="wandb_batch_uid_checker")
class WandbBatchUIDChecker(pl.Callback):
    """
    Collects batch UIDs on each rank and logs them from rank 0 exactly once
    to a wandb.Table when a batch or step count is reached.
    """

    def __init__(self, num_batches_to_log: int = 10, num_steps_to_log: int = 5):
        super().__init__()
        self.num_batches_to_log = num_batches_to_log
        self.num_steps_to_log = num_steps_to_log
        self.collected_data: list[dict[str, Any]] = []
        self.has_logged = False

    def _log_data(self, trainer: "pl.Trainer"):
        """Gathers data from all ranks to rank 0 and logs it."""
        if not dist.is_initialized():
            # Non-DDP environment
            if not self.collected_data:
                return
            data_list = [self.collected_data]
        else:
            # DDP environment: gather Python objects from all ranks to rank 0
            # Create a placeholder list on rank 0 to receive the data
            gathered_data_list = (
                [None] * trainer.world_size if trainer.global_rank == 0 else None
            )
            dist.gather_object(
                self.collected_data,
                gathered_data_list if trainer.global_rank == 0 else None,
                dst=0,
            )
            data_list = gathered_data_list

        # Only rank 0 has the data and the logger
        if trainer.global_rank == 0:
            for rank, data in enumerate(data_list):
                if not data:
                    continue  # Skip ranks that had no data

                df = pd.DataFrame(data)
                data_for_table = df.to_dict("list")

                title = f"Rank {rank} Initial Batch UIDs"
                wandb_key = f"rank_{rank}_initial_batch_uids"

                log_table(
                    logger=logger,
                    data=data_for_table,
                    title=title,
                    wandb_key=wandb_key,
                    print_to_console=True,
                    only_rank_zero=False,  # The log_table function is now only called on rank 0 anyway
                )

        # This flag must be set on all ranks to stop data collection
        self.has_logged = True
        # Clear data on all ranks to free memory
        self.collected_data = []

    def on_train_batch_start(
        self,
        trainer: "pl.Trainer",
        pl_module: "pl.LightningModule",
        batch: Any,
        batch_idx: int,
    ):
        if self.has_logged:
            return

        # Each rank collects its own data
        if isinstance(batch, dict) and "uid" in batch:
            self.collected_data.append(
                {
                    "global_step": trainer.global_step,
                    "batch_idx": batch_idx,
                    "uids": str(batch["uid"]),
                }
            )

        # The global_step is synchronized, making it a reliable trigger
        should_log = (
            len(self.collected_data) >= self.num_batches_to_log
            or trainer.global_step >= self.num_steps_to_log - 1
        )

        if should_log:
            self._log_data(trainer)
            # Ensure all processes have finished logging before continuing
            if dist.is_initialized():
                dist.barrier()

    def on_train_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule"):
        if not self.has_logged:
            self._log_data(trainer)
