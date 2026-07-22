# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
"""
Inference-focused version of the Vernata model.

This model is designed for deployment and fine-tuning. It consists of the teacher
backbone and segmentation heads from the original Vernata model, while removing all
student-teacher, self-supervised learning components (e.g., SSL heads, loss functions, EMA updates).

This results in a lighter, simpler model that retains the powerful feature extraction
capabilities and user-facing methods (pca, sim, segment) of the original, while still
allowing for training of the segmentation heads.
"""

from collections import defaultdict
from functools import partial
from typing import Any, Literal

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from huggingface_hub import hf_hub_download
from models.point_transformer.structure import Point
from omegaconf import DictConfig, OmegaConf
from overrides import EnforceOverrides, override
from pointcept.models.builder import build_model
from pointcept.models.utils.misc import batch2offset
from pytorch_lightning.utilities.exceptions import MisconfigurationException
from pytorch_lightning.utilities.rank_zero import rank_zero_only
from safetensors.torch import load_file
from torch import Tensor
from torchmetrics import (
    Accuracy,
    ConfusionMatrix,
    F1Score,
    JaccardIndex,
    Precision,
    Recall,
)
from vernata_utils.core import Registry, auto_instantiate_class, get_logger, to_dict
from vernata_utils.core.logging_manager import flatten_dict, log_table
from vernata_utils.data.point import batch_to_point, select_subpoints, split_point
from vernata_utils.metrics.core import DistanceAccuracy, DistanceJaccardIndex
from vernata_utils.metrics.losses import MultiLoss
from vernata_utils.training.wandb_charts import FormattedConfusionMatrix
from vernata_utils.vis.point_clouds import generate_pca_colors

registry = Registry()
logger = get_logger(__file__)

CATEGORY_NAME = "model"


@registry.register(category=CATEGORY_NAME, name="vernata_inference")
class VernataInference(pl.LightningModule, EnforceOverrides):
    def __init__(
        self,
        backbone: dict[str, Any],
        segmentation_heads: dict[str, Any],
        optimizer: dict[str, Any],
        scheduler: dict[str, Any],
        misc: dict[str, Any],
        inference: dict[str, Any],
    ) -> None:
        """Constructs a VernataInference model.

        Args:
            backbone (dict[str, Any]): Parameters for backbone (formerly teacher backbone) construction.
            segmentation_heads (dict[str, Any]): Configuration for segmentation heads.
            optimizer (dict[str, Any]): Optimizer parameters for fine-tuning.
            scheduler (dict[str, Any]): Scheduler parameters for fine-tuning.
            misc (dict[str, Any]): Miscellaneous configuration, including `upcast_level`.
        """
        super().__init__()
        self.save_hyperparameters()

        # Ensure backbone is traceable for inference speed and analysis
        backbone["traceable"] = True

        self.backbone_cfg = OmegaConf.create(backbone)
        self.segmentation_heads_cfg = OmegaConf.create(segmentation_heads)
        self.optimizer_cfg = OmegaConf.create(optimizer)
        self.scheduler_cfg = OmegaConf.create(scheduler)
        self.misc_cfg = OmegaConf.create(misc)
        self.inference_cfg = OmegaConf.create(inference)

        # --- Build Model Components ---
        self.backbone = build_model(backbone)
        self.segmentation_heads = self._build_segmentation_heads()

        # Segmentation
        self.seg_upcast_channels = [self.num_channels_from_upcast_level("max")]

        # --- Metrics Initialization ---
        self.metrics = nn.ModuleDict(
            {"train_": nn.ModuleDict(), "val_": nn.ModuleDict()}
        )
        self.seg_losses = MultiLoss(self.segmentation_heads_cfg.loss)

    def num_channels_from_upcast_level(self, upcast_level: int | str):
        channels = self.backbone_cfg.enc_channels
        if upcast_level == "max":
            return sum(channels)
        else:
            channels = channels[-(upcast_level + 1) :]
            return sum(channels)

    def _build_segmentation_heads(self) -> nn.ModuleDict:
        """Builds segmentation heads based on configuration."""
        heads = nn.ModuleDict()
        seg_cfg = self.segmentation_heads_cfg
        if not seg_cfg.enable_linear:
            return heads  # Return empty if no heads are enabled

        segmentation_heads = nn.ModuleDict()
        for name, num_classes in seg_cfg.num_classes.items():
            if num_classes < 0:
                continue  # Skip datasets disabled with -1

            dataset_heads = nn.ModuleDict()
            in_channels = self.num_channels_from_upcast_level("max")
            upcast_level_heads = nn.ModuleDict()

            if seg_cfg.enable_linear:
                upcast_level_heads["linear"] = nn.Linear(in_channels, num_classes)

            dataset_heads["max"] = upcast_level_heads
            segmentation_heads[name] = dataset_heads
        return segmentation_heads

    @staticmethod
    def _strip_legacy_noview_keys(state_dict: dict) -> dict:
        """Removes deprecated learnable-noview parameters from a checkpoint state dict.

        Older checkpoints may contain ``_learnable_color``, ``_learnable_feature``, and
        ``value_to_replace`` keys that no longer exist in the model.  This helper strips
        them out and emits a warning so the caller is aware.

        Args:
            state_dict (dict): Raw state dict, potentially from an old checkpoint.

        Returns:
            dict: The state dict with legacy keys removed.
        """
        legacy_keys = {"_learnable_color", "_learnable_feature", "value_to_replace"}
        found = legacy_keys.intersection(state_dict.keys())
        if found:
            logger.warning(
                f"Checkpoint contains deprecated learnable-noview keys {found}. "
                "These will be ignored. The learnable-noview feature has been removed."
            )
            state_dict = {k: v for k, v in state_dict.items() if k not in legacy_keys}
        return state_dict

    @classmethod
    def from_vernata_checkpoint(
        cls,
        state_dict: dict,
        config: DictConfig,
        inference: DictConfig,
        load_pretrained_head: bool = True,
    ) -> "VernataInference":
        """
        Factory method to create a VernataInference model and load weights from a
        trained Vernata (student-teacher) checkpoint.
        """
        # 1. Instantiate the inference model with the correct architecture
        model = cls(
            backbone=to_dict(config.model.backbone),
            segmentation_heads=to_dict(config.model.segmentation_heads),
            optimizer=to_dict(config.model.optimizer),
            scheduler=to_dict(config.model.scheduler),
            misc=to_dict(config.model.misc),
            inference=to_dict(inference),
        )

        # 2. Load the state dict from the checkpoint
        full_sd = state_dict

        # 3. Create a new state dict by filtering and renaming keys
        inference_sd = {}
        for key, value in full_sd.items():
            if key.startswith("teacher.backbone."):
                new_key = key.replace("teacher.backbone.", "backbone.")
                inference_sd[new_key] = value
            elif key.startswith("segmentation_heads.") and load_pretrained_head:
                inference_sd[key] = value

        inference_sd = VernataInference._strip_legacy_noview_keys(inference_sd)

        # 4. Load the filtered state dict
        missing_keys, unexpected_keys = model.load_state_dict(
            inference_sd, strict=False
        )
        if missing_keys:
            logger.warning(f"Missing keys when loading state dict: {missing_keys}")
        if unexpected_keys:
            logger.warning(f"Unexpected keys in state dict: {unexpected_keys}")

        logger.info("Successfully loaded weights into VernataInference model.")

        # 5. Freeze the model parameters
        freeze_embeddings = inference.get("freeze_embeddings", True)

        for name, param in model.named_parameters():
            if name.startswith("segmentation_heads."):
                param.requires_grad = True
            elif (not freeze_embeddings) and name.startswith("backbone.embedding."):
                param.requires_grad = True
                logger.info(f"Keeping embedding parameters trainable: {name}")
            else:
                param.requires_grad = False
        logger.info(
            "Model parameters frozen except for segmentation heads and embeddings (if configured)."
        )

        return model

    @classmethod
    def from_config(cls, config: DictConfig) -> "VernataInference":
        """
        Factory method to create a VernataInference model from a configuration object.

        This method instantiates a VernataInference model with the architecture specified
        in the config and freezes all parameters except for the segmentation heads, preparing
        the model for fine-tuning.

        Args:
            config (DictConfig): Configuration object containing model architecture parameters.
                Expected to have the following structure:
                - config.model.vernata.backbone: Backbone configuration
                - config.model.vernata.segmentation_heads: Segmentation heads configuration
                - config.model.vernata.optimizer: Optimizer configuration
                - config.model.vernata.scheduler: Scheduler configuration
                - config.model.vernata.misc: Miscellaneous configuration
                - config.model.inference.inference: Inference-specific configuration

        Returns:
            VernataInference: An instantiated model with frozen backbone parameters and
                trainable segmentation heads.

        Note:
            All model parameters are frozen except those in the segmentation heads
            (parameters with names starting with "segmentation_heads."), making this
            method suitable for transfer learning scenarios where only the heads need
            to be trained.
        """
        # 1. Instantiate the inference model with the correct architecture
        logger.info("Instantiating VernataInference model from config.")
        model = cls(
            backbone=to_dict(config.model.vernata.backbone),
            segmentation_heads=to_dict(config.model.vernata.segmentation_heads),
            optimizer=to_dict(config.model.vernata.optimizer),
            scheduler=to_dict(config.model.vernata.scheduler),
            misc=to_dict(config.model.vernata.misc),
            inference=to_dict(config.model.inference.inference),
        )

        # 3. Freeze the model parameters (same as from_vernata_checkpoint)
        # This prepares the model for fine-tuning the heads
        for name, param in model.named_parameters():
            if name.startswith("segmentation_heads."):
                param.requires_grad = True
            else:
                param.requires_grad = False
        logger.info("Model parameters frozen except for segmentation heads.")

        return model

    @classmethod
    def from_vernata_inference_checkpoint(
        cls,
        state_dict: dict,
        config: DictConfig,
        inference: DictConfig,
        load_pretrained_head: bool = True,
    ) -> "VernataInference":
        """
        Factory method to create a VernataInference model and load weights from a
        trained Vernata (student-teacher) checkpoint.
        """
        # 1. Instantiate the inference model with the correct architecture
        model = cls(
            backbone=to_dict(config.model.backbone),
            segmentation_heads=to_dict(config.model.segmentation_heads),
            optimizer=to_dict(config.model.optimizer),
            scheduler=to_dict(config.model.scheduler),
            misc=to_dict(config.model.misc),
            inference=to_dict(inference),
        )

        # 2. Load the state dict from the checkpoint
        full_sd = state_dict

        # 3. Create a new state dict by filtering and renaming keys
        inference_sd = {}
        for key, value in full_sd.items():
            if key.startswith("backbone."):
                inference_sd[key] = value
            elif key.startswith("segmentation_heads.") and load_pretrained_head:
                inference_sd[key] = value

        inference_sd = VernataInference._strip_legacy_noview_keys(inference_sd)

        # 4. Load the filtered state dict
        missing_keys, unexpected_keys = model.load_state_dict(
            inference_sd, strict=False
        )
        if missing_keys:
            logger.warning(f"Missing keys when loading state dict: {missing_keys}")
        if unexpected_keys:
            logger.warning(f"Unexpected keys in state dict: {unexpected_keys}")

        logger.info("Successfully loaded weights into VernataInference model.")

        # 5. Freeze the model parameters
        for name, param in model.named_parameters():
            if name.startswith("segmentation_heads."):
                param.requires_grad = True
            else:
                param.requires_grad = False
        logger.info("Model parameters frozen except for segmentation heads.")
        return model

    @classmethod
    def from_sonata_checkpoint(
        cls,
        config: DictConfig,
    ) -> "VernataInference":
        """
        Factory method to create a VernataInference model and load weights from a
        pretrained Sonata (Hugging Face) checkpoint into the backbone.

        This method assumes the config (config.model.backbone.pretrained)
        contains the necessary information (load_name, cut_layers, etc.)
        to call the `load_sonata_weights` static method.
        """
        # 1. Instantiate the inference model with the correct architecture
        logger.info("Instantiating VernataInference model from config.")
        model = cls(
            backbone=to_dict(config.model.vernata.backbone),
            segmentation_heads=to_dict(config.model.vernata.segmentation_heads),
            optimizer=to_dict(config.model.vernata.optimizer),
            scheduler=to_dict(config.model.vernata.scheduler),
            misc=to_dict(config.model.vernata.misc),
            inference=to_dict(config.model.inference.inference),
        )

        # 2. Check for and load pretrained Sonata weights
        # Get the Sonata-specific loading config
        sonata_cfg = config.model.vernata.load_sonata.teacher
        load_name = sonata_cfg.load_name

        # Use to_dict to convert OmegaConf objects to plain Python types
        cut_layers = to_dict(sonata_cfg.get("cut_layers", {}))
        exclude_layers = to_dict(sonata_cfg.get("exclude_layers", []))

        # Call the static helper method to load weights *directly* into the model's backbone
        cls.load_sonata_weights(
            target_module=model.backbone,
            load_name=load_name,
            cut_layers=cut_layers,
            exclude_layers=exclude_layers,
        )
        logger.info(
            f"Successfully loaded Sonata weights from {load_name} into backbone."
        )

        # 3. Freeze the model parameters (same as from_vernata_checkpoint)
        # This prepares the model for fine-tuning the heads
        for name, param in model.named_parameters():
            if name.startswith("segmentation_heads."):
                param.requires_grad = True
            else:
                param.requires_grad = False
        logger.info("Model parameters frozen except for segmentation heads.")

        return model

    @staticmethod
    def load_sonata_weights(
        target_module: nn.Module,
        load_name: str,
        cut_layers: dict[str, list[int]],
        exclude_layers: list[str],
    ) -> nn.Module:
        """
        Loads and adapts pretrained Sonata weights from Hugging Face Hub.
        (Copied and adapted from original Vernata class)
        """
        if load_name == "facebook/sonata":
            filename = "model.safetensors"
            logger.info(
                f"Initializing with SONATA weights from {load_name} ({filename})."
            )
            cached_file_path = hf_hub_download(repo_id=load_name, filename=filename)
            pretrained_state_dict = load_file(cached_file_path, device="cpu")
        elif load_name == "Pointcept/Concerto":
            filename = "concerto_base.pth"
            logger.info(
                f"Initializing with Concerto weights from {load_name} ({filename})."
            )
            cached_file_path = hf_hub_download(repo_id=load_name, filename=filename)
            ckpt_dict = torch.load(
                cached_file_path, map_location="cpu", weights_only=True
            )
            pretrained_state_dict = ckpt_dict["state_dict"]

        model_state_dict = target_module.state_dict()

        # Exclude layers first
        for key in exclude_layers:
            if key in pretrained_state_dict:
                del pretrained_state_dict[key]

        # Adapt layer sizes
        for key, dims_to_slice in cut_layers.items():
            if key not in pretrained_state_dict or key not in model_state_dict:
                continue
            original_weight = pretrained_state_dict[key]
            target_weight = model_state_dict[key]
            if original_weight.shape == target_weight.shape:
                continue

            slicer = [slice(None)] * original_weight.dim()
            for dim in dims_to_slice:
                min_size = min(original_weight.shape[dim], target_weight.shape[dim])
                slicer[dim] = slice(None, min_size)

            new_weight = target_weight.clone()
            new_weight[tuple(slicer)] = original_weight[tuple(slicer)]
            pretrained_state_dict[key] = new_weight
            logger.info(
                f"Adapted '{key}': from {original_weight.shape} to {target_weight.shape}."
            )

        target_module.load_state_dict(pretrained_state_dict, strict=False)
        logger.info(f"Finished loading Sonata weights from {load_name}.")
        return target_module

    def _get_total_steps_from_trainer(self) -> int:
        if self.trainer is None:
            msg = "Trainer object is None. Cannot determine total_steps."
            logger.critical(msg)
            raise MisconfigurationException(msg)

        total_steps = self.trainer.estimated_stepping_batches
        if not (
            isinstance(total_steps, (int, float))
            and total_steps > 0
            and total_steps != float("inf")
        ):
            msg = (
                f"self.trainer.estimated_stepping_batches ('{total_steps}') is not valid. "
                "Cannot determine total_steps for schedulers."
            )
            logger.critical(msg)
            raise MisconfigurationException(msg)
        total_steps = int(total_steps)
        logger.info(f"Using {total_steps=} for schedulers.")
        return total_steps

    @override
    def configure_optimizers(self) -> dict[str, Any]:
        """Configures optimizer and scheduler for fine-tuning with support for lr_cfg."""
        logger.info("Configuring optimizers for fine-tuning.")

        # 1. Prepare learning rate configuration
        # ==========================================================================
        default_lr = self.optimizer_cfg.lr
        base_lr_config = getattr(self.optimizer_cfg, "lr_cfg", {})

        lr_config = {}
        for prefix, lr_val in base_lr_config.items():
            lr_config[prefix] = lr_val

        lr_config["default"] = default_lr

        # 2. Assign parameters to learning rate groups
        # ==========================================================================
        all_named_params = dict(self.named_parameters())
        grad_param_names = [
            name for name, p in all_named_params.items() if p.requires_grad
        ]

        sorted_prefixes = sorted(
            [p for p in lr_config if p != "default"], key=len, reverse=True
        )

        param_to_prefix_map = {}
        prefix_assigned_count = defaultdict(int)
        for name in grad_param_names:
            matched_prefix = "default"
            for prefix in sorted_prefixes:
                if name.startswith(prefix):
                    matched_prefix = prefix
                    prefix_assigned_count[prefix] += 1
                    break
            param_to_prefix_map[name] = matched_prefix

        # Raise error if any prefix has no parameters assigned
        for prefix in sorted_prefixes:
            if prefix_assigned_count[prefix] == 0:
                logger.warning("#" * 80)
                logger.warning(
                    f"No parameters were assigned to the prefix '{prefix}'. Please check your lr_cfg and model parameter names."
                )
                logger.warning("#" * 80)

        # 3. Group parameters and their names by assigned prefix
        # ==========================================================================
        prefix_to_names = defaultdict(list)
        prefix_to_params = defaultdict(list)
        for name, prefix in param_to_prefix_map.items():
            prefix_to_names[prefix].append(name)
            prefix_to_params[prefix].append(all_named_params[name])

        # 4. Log parameter group assignments using the custom log_table utility
        # ==========================================================================
        # Prepare data for log_table.
        data_for_table = {
            "Group Name": [],
            "Learning Rate": [],
            "Num Parameters": [],
            "Parameter Name": [],
        }

        # Sort prefixes for consistent ordering.
        sorted_log_prefixes = sorted(
            prefix_to_names.keys(), key=lambda p: (p == "default", p)
        )

        for prefix in sorted_log_prefixes:
            param_names_in_group = sorted(prefix_to_names[prefix])
            group_lr = lr_config[prefix]
            group_name = f"lr-{prefix}"
            num_params = len(param_names_in_group)

            for name in param_names_in_group:
                data_for_table["Group Name"].append(group_name)
                data_for_table["Learning Rate"].append(group_lr)
                data_for_table["Num Parameters"].append(num_params)
                data_for_table["Parameter Name"].append(name)

        log_table(
            logger=logger,
            data=data_for_table,
            title="Optimizer Parameter Groups",
            formats={"Learning Rate": ".1e"},
            only_rank_zero=True,
        )

        # 5. Create parameter groups for the optimizer
        # ==========================================================================
        param_groups = []
        for prefix, params in prefix_to_params.items():
            param_groups.append(
                {
                    "name": f"lr-{prefix}",
                    "params": params,
                    "lr": lr_config[prefix],
                }
            )

        # 6. Instantiate optimizer and schedulers
        # ==========================================================================
        optimizer = auto_instantiate_class(
            self.optimizer_cfg,
            params=param_groups,
        )

        total_steps = self._get_total_steps_from_trainer()
        self.estimated_total_steps = total_steps
        logger.info(f"Estimated total training steps: {total_steps}")
        devices = int(self.trainer.num_devices)
        batch_size = int(self.trainer.datamodule.default_batch_size)
        accumulate_grad_batches = int(self.trainer.accumulate_grad_batches)
        effective_batch_size = devices * batch_size * accumulate_grad_batches
        logger.info(
            f"Effective batch size ({devices=} x {batch_size=} x {accumulate_grad_batches=}): {effective_batch_size}"
        )
        effective_samples = effective_batch_size * total_steps
        logger.info(
            f"Effective number of samples seen during training: {effective_samples}"
        )
        compiled_length_data = {
            "devices": [f"{devices:_}"],
            "batch_size": [f"{batch_size:_}"],
            "accumulate_grad_batches": [f"{accumulate_grad_batches:_}"],
            "effective_batch_size": [f"{int(effective_batch_size):_}"],
            "total_steps": [f"{int(total_steps):_}"],
            "effective_samples": [f"{int(effective_samples):_}"],
        }
        log_table(
            logger=logger,
            data=compiled_length_data,
            title="Training Configuration Summary",
            only_rank_zero=True,
        )

        # Extract max_lrs from optimizer param groups
        max_lrs = []
        for param_group in optimizer.param_groups:
            max_lr = param_group["lr"]
            max_lrs.append(max_lr)

        lr_scheduler_config = {
            "scheduler": auto_instantiate_class(
                self.scheduler_cfg,
                optimizer=optimizer,
                max_lr=max_lrs,
                total_steps=total_steps,
            ),
            "name": "learning_rate",
            "interval": "step",
            "frequency": 1,
        }
        return {"optimizer": optimizer, "lr_scheduler": lr_scheduler_config}

    @override
    def setup(self, stage: str) -> None:
        """Initializes metrics for segmentation."""
        if stage not in {"fit", "validate"}:
            return

        logger.info("Initializing segmentation metrics...")
        for split in ["train", "val"]:
            if self.segmentation_heads:
                self.metrics[f"{split}_"][
                    "segmentation"
                ] = self._setup_segmentation_metrics()

    def _setup_segmentation_metrics(self):
        seg_cfg = self.segmentation_heads_cfg
        metrics_cfg = seg_cfg.metrics

        metrics_dict = nn.ModuleDict()
        for dataset_name, dataset_cfg in metrics_cfg.items():
            class_definitions = dataset_cfg["class_definitions"]
            if len(class_definitions) == 0:
                continue  # Skip datasets with no valid classes
            ignore_index = dataset_cfg.get("ignore_index", -1)

            dataset_metrics = nn.ModuleDict()
            upcast_metrics = nn.ModuleDict()

            if seg_cfg.enable_linear:
                upcast_metrics["linear"] = self.seg_losses.loss_log_init_dict()

            for class_def_name, class_def_dict in class_definitions.items():
                class_map = class_def_dict["class_map"]
                num_classes = len(class_map)
                if str(ignore_index) in class_map:
                    num_classes -= 1  # Exclude ignore_index from class count

                dataset_distance_metrics_cfg = {
                    "class_name_map": class_map,
                    "max_distance": dataset_cfg["max_distance"],
                    "interval": dataset_cfg["interval"],
                    "ignore_index": ignore_index,
                }
                dataset_metrics_cfg = {
                    "task": "multiclass",
                    "num_classes": num_classes,
                    "ignore_index": ignore_index,
                }

                _Accuracy = partial(Accuracy, **dataset_metrics_cfg)
                _JaccardIndex = partial(JaccardIndex, **dataset_metrics_cfg)
                _ConfusionMatrix = partial(ConfusionMatrix, **dataset_metrics_cfg)
                # more
                _Precision = partial(Precision, **dataset_metrics_cfg)
                _Recall = partial(Recall, **dataset_metrics_cfg)
                _F1Score = partial(F1Score, **dataset_metrics_cfg)
                # distance metrics
                _DistanceAccuracy = partial(
                    DistanceAccuracy, **dataset_distance_metrics_cfg
                )
                _DistanceJaccardIndex = partial(
                    DistanceJaccardIndex, **dataset_distance_metrics_cfg
                )
                class_def_metrics = nn.ModuleDict()
                if seg_cfg.enable_linear:
                    class_def_metrics["linear"] = nn.ModuleDict(
                        {
                            "accuracy": _Accuracy(average="micro"),
                            "maccuracy": _Accuracy(average="macro"),
                            "mIoU": _JaccardIndex(),
                            "precision_macro": _Precision(average="macro"),
                            "recall_macro": _Recall(average="macro"),
                            "f1_macro": _F1Score(average="macro"),
                            "confusion_matrix": _ConfusionMatrix(),
                            "distance_accuracy": _DistanceAccuracy(),
                            "distance_mIoU": _DistanceJaccardIndex(),
                        }
                    )

                upcast_metrics[class_def_name] = class_def_metrics
            dataset_metrics["max"] = upcast_metrics
            metrics_dict[dataset_name] = dataset_metrics
        return metrics_dict

    # ==========================================================================
    # Core Logic & Helper Methods (Copied from original Vernata)
    # ==========================================================================

    def up_cast(self, point: Point, upcast_level: int | str = "max") -> Point:
        """Up-casts features by concatenating with parent features from coarser levels."""
        # Determine the effective upcast level for the loop
        if upcast_level == "max":
            effective_upcast_level = "max"
        elif not isinstance(upcast_level, int):
            raise ValueError(
                f"Invalid upcast_level type: {type(upcast_level)}. Must be int, 'max', or None."
            )
        else:
            effective_upcast_level = upcast_level

        current_point = point
        levels_ascended = 0

        while True:
            # --- Loop Termination Conditions ---

            # 1. Stop if a specific integer level is reached
            if (
                isinstance(effective_upcast_level, int)
                and levels_ascended >= effective_upcast_level
            ):
                break

            # 2. Stop if hierarchy information is missing (top of the hierarchy)
            if (
                "pooling_parent" not in current_point.keys()
                or current_point.get("pooling_parent") is None
                or "pooling_inverse" not in current_point.keys()
                or current_point.get("pooling_inverse") is None
            ):
                if levels_ascended <= 0:
                    # This warning triggers if the initial point is missing data
                    logger.warning(
                        "Up-casting cannot start: 'pooling_parent' or 'pooling_inverse' is missing or None on the initial point."
                    )
                break

            parent = current_point.pop("pooling_parent")
            inverse = current_point.pop("pooling_inverse")

            # 3. Stop if features are missing, which prevents concatenation
            if parent.get("feat") is None or current_point.get("feat") is None:
                logger.warning(
                    "Up-casting stopped: parent.feat or current_point.feat is None."
                )
                current_point["pooling_parent"] = parent
                current_point["pooling_inverse"] = inverse
                break

            # --- Core Up-casting Logic ---
            parent["feat"] = torch.cat(
                [parent["feat"], current_point["feat"][inverse]], dim=-1
            )
            current_point = parent
            levels_ascended += 1

        return current_point

    def _compute_inverse(self, point: Point) -> torch.Tensor:
        """Computes the full inverse mapping from the deepest layer to the original input."""
        current_point = point
        inverses = []
        while (
            "pooling_parent" in current_point
            and current_point.pooling_parent is not None
        ):
            parent = current_point.pop("pooling_parent")
            inverse = current_point.pop("pooling_inverse")
            inverses.append(inverse)
            current_point = parent

        if not inverses:
            # If no pooling occurred, inverse is just an identity mapping
            return torch.arange(point.coord.shape[0], device=point.coord.device)

        final_inverse = inverses[0]
        for inverse in inverses[1:]:
            final_inverse = final_inverse[inverse]
        return final_inverse

    def _get_principal_view_targets(
        self, point: Point, num_principal_views: int | None = None
    ) -> Point:
        """
        Extracts the principal views (the first view out of potentially multiple different
        augmentations) from the teacher's processed global views.
        The .feat attribute of teacher_targets_point should contain similarity scores.
        Assumes teacher_targets_point has a .batch attribute populated by the teacher's backbone.
        """
        # the princiapl view isn't inherently different than the other ones, it's
        # just about defining a consistent target for the loss
        if not hasattr(point, "batch") or point.batch is None:
            # This case should ideally not happen if backbones correctly populate 'batch'
            raise ValueError(
                "teacher_targets_point is missing the 'batch' attribute for principal view extraction."
            )

        num_total_views = len(point.offset)
        if num_principal_views is None:
            num_global_views = self.num_global_view
        else:
            # if there is 2 principal views at 8 total views, we have 8/2=4 global views
            if num_total_views % num_principal_views != 0:
                raise ValueError(
                    f"{num_principal_views=} must be divisor of {num_total_views=}."
                )
            num_global_views = int(num_total_views // num_principal_views)

        selector_array = [n % num_global_views == 0 for n in range(num_total_views)]
        principal_point = select_subpoints(point=point, selector_array=selector_array)

        return principal_point

    # ==========================================================================
    # Core Segmentation Logic (Copied from original Vernata)
    # ==========================================================================

    @staticmethod
    def _map_classes(
        logits: torch.Tensor,
        segment: torch.Tensor,
        class_mapping: dict[int, list[int]],
        ignore_index: int = -1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Maps original class probabilities and ground truth labels to new class definitions.

        Args:
            logits (torch.Tensor): Raw logits from the model, shape (N, C_original, ...).
            segment (torch.Tensor): Ground truth labels, shape (N, ...).
            class_mapping (dict[int, list[int]]): Mapping from new class to old classes.
            ignore_index (int): Label to be ignored during metric calculation.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Mapped probabilities and mapped ground truth.
        """
        # Ensure class_mapping keys are integers for direct indexing
        class_mapping = {int(k): v for k, v in class_mapping.items()}
        device = logits.device

        # --- 1. Map Probabilities (Correct Approach) ---
        probs = F.softmax(logits, dim=1)  # Apply softmax first!

        num_original_classes = probs.shape[1]
        num_new_classes = max(class_mapping.keys()) + 1

        # transformation_matrix has shape (C_original, C_new)
        transformation_matrix = torch.zeros(
            (num_original_classes, num_new_classes), dtype=probs.dtype, device=device
        )

        for new_idx, old_indices in class_mapping.items():
            if new_idx != ignore_index:
                transformation_matrix[old_indices, new_idx] = 1

        # To handle spatial dimensions (H, W), we flatten, map, and reshape
        # Original shape: (N, C, H, W), permute to (N, H, W, C) to flatten spatial dims
        original_shape = probs.shape
        if probs.dim() > 2:
            probs = probs.permute(0, *range(2, probs.dim()), 1).reshape(
                -1, num_original_classes
            )

        # (N*H*W, C_original) @ (C_original, C_new) -> (N*H*W, C_new)
        mapped_probs = probs @ transformation_matrix

        # Reshape back to include spatial dimensions
        if len(original_shape) > 2:
            new_shape = (original_shape[0], *original_shape[2:], num_new_classes)
            mapped_probs = mapped_probs.reshape(new_shape).permute(
                0, new_shape[-1], *range(1, len(new_shape) - 1)
            )

        # --- 2. Robustly Map Ground Truth Segments ---
        ignore_mask = segment == ignore_index

        lookup_table = torch.full(
            (num_original_classes,),
            fill_value=ignore_index,
            dtype=torch.long,
            device=device,
        )

        for new_idx, old_indices in class_mapping.items():
            if new_idx != ignore_index:
                lookup_table[torch.tensor(old_indices, device=device)] = new_idx

        # Temporarily change ignored values to avoid index errors
        segment_safe = segment.clone()
        segment_safe[ignore_mask] = 0
        mapped_segment = lookup_table[segment_safe]

        # Restore ignored values using the mask
        mapped_segment[ignore_mask] = ignore_index

        # The argmax of mapped_probs would be your final prediction
        # e.g., predictions = torch.argmax(mapped_probs, dim=1)

        return mapped_probs, mapped_segment

    def _compute_segmentation_metrics(
        self,
        features_for_matching: torch.Tensor,
        segment_for_matching: torch.Tensor,
        origin_coord: torch.Tensor,
        offset: torch.Tensor,
        split: str,
        batch_size: int,
        dataset_name: str,
        upcast_level: int | str,
        head_type: Literal["linear"],
        inverse: torch.Tensor | None = None,
    ) -> torch.Tensor:
        heads = self.segmentation_heads[dataset_name][str(upcast_level)]
        seg_metrics = self.metrics[f"{split}_"]["segmentation"][dataset_name][
            str(upcast_level)
        ]
        # Training values should be logged on step, validation on epoch
        # Run sync_dist only for epoch-level logging to reduce overhead
        on_step_flag = split == "train"
        sync_dist_flag = not on_step_flag

        # --- 1. Get Model Outputs ---
        # Classify at voxel resolution, then expand to full resolution via inverse.
        # This is mathematically equivalent to expanding features first (linear is
        # a row-wise op), but runs the head on fewer points.
        logits = heads[head_type](features_for_matching)
        if inverse is not None:
            logits = logits[inverse]
        labels = segment_for_matching
        # --- 2. Calculate Loss using MultiLoss ---
        log_dict_prefix = f"{split}/seg/{dataset_name}/{upcast_level}/{head_type}"
        loss, log_dict = self.seg_losses(
            pred=logits, target=labels, dict_prefix=log_dict_prefix
        )

        # Update and log metrics for head
        seg_metrics[head_type]["loss"](loss.detach())

        # Update per class-definitions metrics
        metrics_cfg = self.segmentation_heads_cfg.metrics[dataset_name]
        ignore_index = metrics_cfg.ignore_index
        class_definitions = metrics_cfg.class_definitions
        if "original" not in class_definitions:
            raise KeyError(
                "'original' class definition must be present in class_definitions."
            )
        for class_def_name, class_def_dict in class_definitions.items():
            if class_def_name == "original":
                mapped_probs, mapped_labels = logits.detach(), segment_for_matching
            else:
                # Mapping to probs should not change the outcome of Accuracy or mIoU
                mapped_probs, mapped_labels = self._map_classes(
                    logits.detach(),
                    segment_for_matching,
                    class_def_dict["id_map"],
                    ignore_index=ignore_index,
                )
            class_def_seg_metrics = seg_metrics[class_def_name][head_type]
            class_def_seg_metrics["accuracy"](mapped_probs, mapped_labels)
            class_def_seg_metrics["maccuracy"](mapped_probs, mapped_labels)
            class_def_seg_metrics["precision_macro"](mapped_probs, mapped_labels)
            class_def_seg_metrics["recall_macro"](mapped_probs, mapped_labels)
            class_def_seg_metrics["f1_macro"](mapped_probs, mapped_labels)
            class_def_seg_metrics["mIoU"](mapped_probs, mapped_labels)
            log_dict.update(
                {
                    f"{split}/seg/{dataset_name}/{upcast_level}/{class_def_name}/{head_type}/accuracy": class_def_seg_metrics[
                        "accuracy"
                    ],
                    f"{split}/seg/{dataset_name}/{upcast_level}/{class_def_name}/{head_type}/maccuracy": class_def_seg_metrics[
                        "maccuracy"
                    ],
                    f"{split}/seg/{dataset_name}/{upcast_level}/{class_def_name}/{head_type}/mIoU": class_def_seg_metrics[
                        "mIoU"
                    ],
                }
            )
            # Update confusion matrix
            class_def_seg_metrics["confusion_matrix"].update(
                mapped_probs, mapped_labels
            )

            # Update the distance metrics
            distances = torch.linalg.vector_norm(origin_coord, ord=2, dim=-1)
            seg_metrics[class_def_name][head_type]["distance_accuracy"].update(
                mapped_probs, mapped_labels, distances
            )
            seg_metrics[class_def_name][head_type]["distance_mIoU"].update(
                mapped_probs, mapped_labels, distances
            )
            pass

        self.log_dict(
            log_dict,
            on_step=on_step_flag,
            on_epoch=True,
            sync_dist=sync_dist_flag,
            batch_size=batch_size,
        )

        return loss

    def forward_segmentation_heads(
        self,
        teacher_point: Point,
        segment: torch.Tensor,
        origin_coord: torch.Tensor,
        offset: torch.Tensor,
        dataset_name: str,
        split: str,
        batch_size: int,
        inverse: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        # Check if there are any valid labels in the batch to compute loss on
        if not (segment != -1).any():
            return  # Skip if no valid labels

        seg_cfg = self.segmentation_heads_cfg
        # If the linear head is disabled, skip computation
        if not seg_cfg.enable_linear:
            return None

        # Upcast teacher features to max level (at voxel resolution).
        # Always deepcopy: up_cast() is destructive (pops pooling_parent/pooling_inverse),
        # and we need to keep the original point intact across the training/validation steps.
        # Skipping deepcopy leaves backbone intermediate tensors alive in VRAM during
        # validation (no backward pass to free them), causing OOM crashes.
        freeze_embeddings = self.inference_cfg.get("freeze_embeddings", True)
        if freeze_embeddings:
            with torch.no_grad():
                upcast_teacher_point = self.up_cast(
                    teacher_point.detach(), upcast_level="max"
                )
                upcast_feat = upcast_teacher_point.feat
        else:
            upcast_teacher_point = self.up_cast(teacher_point, upcast_level="max")
            upcast_feat = upcast_teacher_point.feat

        seg_loss = torch.tensor(0.0, device=self.device)
        # --- Linear Head ---
        if seg_cfg.enable_linear:
            linear_seg_loss = self._compute_segmentation_metrics(
                features_for_matching=upcast_feat,
                segment_for_matching=segment,
                origin_coord=origin_coord,
                offset=offset,
                split=split,
                batch_size=batch_size,
                dataset_name=dataset_name,
                upcast_level="max",
                head_type="linear",
                inverse=inverse,
            )
            seg_loss += linear_seg_loss

        return seg_loss

    # ==========================================================================
    # Pytorch Lightning Steps
    # ==========================================================================

    def _common_step(self, batch: dict[str, Any], split: str) -> Tensor | None:
        """Common logic for training and validation, focused on segmentation."""
        dataset_name = batch["metadata"].get("dataset_name", ["unknown"])[0]
        if dataset_name not in self.segmentation_heads:
            if self.training:
                # Log a warning once to avoid spam
                if not hasattr(self, f"_warned_{dataset_name}"):
                    logger.warning(
                        f"No segmentation head for dataset '{dataset_name}'. Skipping batch."
                    )
                    setattr(self, f"_warned_{dataset_name}", True)
            return None  # Skip if no head is available for this dataset

        # CRITICAL: For validation, use origin_segment + inverse for full-resolution metrics
        # For training, use voxelized segment directly (no inverse mapping)
        if split == "val":
            assert "inverse" in batch, "Inverse mapping required for validation."
            # Validation: need both origin_segment and inverse
            additional_attributes = {
                ("segment",): "segment",
                ("origin_segment",): "origin_segment",
            }
            to_point_output = batch_to_point(
                batch, additional_attributes=additional_attributes
            )
            point = to_point_output["point_for_prediction"]
            inverse = batch["inverse"]
            segment_for_metrics = point.origin_segment
            origin_coord_for_metrics = point.origin_coord
            batch_for_metrics = point.batch[inverse]
            offset_for_metrics = batch2offset(batch_for_metrics)
        else:
            # Training: only need voxelized segment, no inverse or origin_segment
            additional_attributes = {
                ("canon_coord",): "canon_coord",
                ("segment",): "segment",
            }
            to_point_output = batch_to_point(
                batch, additional_attributes=additional_attributes
            )
            point = to_point_output["point_for_prediction"]
            inverse = None
            segment_for_metrics = point.segment
            origin_coord_for_metrics = point.canon_coord
            offset_for_metrics = point.offset

        # --- Feature Extraction (Frozen Backbone) ---
        if self.inference_cfg.get("freeze_embeddings", True):
            with torch.no_grad():
                processed_point = self.backbone(point)
                processed_point = processed_point.detach()
        else:
            processed_point = self.backbone(point)

        # --- Segmentation Head Training ---
        seg_cfg = self.segmentation_heads_cfg
        batch_size = offset_for_metrics.shape[0]
        loss = None
        if (seg_cfg.enable_linear) and dataset_name in self.segmentation_heads:
            loss = self.forward_segmentation_heads(
                teacher_point=processed_point,
                segment=segment_for_metrics,
                origin_coord=origin_coord_for_metrics,
                offset=offset_for_metrics,
                dataset_name=dataset_name,
                split=split,
                batch_size=batch_size,
                inverse=inverse,
            )

        if loss is None:
            return None

        on_step_flag = split == "train"
        self.log(
            f"{split}/loss",
            loss,
            on_step=on_step_flag,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )
        return loss

    @override(check_signature=False)
    def training_step(self, batch: dict[str, Any], batch_idx: int) -> Tensor | None:
        return self._common_step(batch, "train")

    @override(check_signature=False)
    def validation_step(self, batch: dict, batch_idx: int) -> None:
        self._common_step(batch, "val")

    @override(check_signature=False)
    def forward(self, point: Point, upcast_level: int | str = "max") -> Point:
        """Defines the forward pass for inference."""
        with torch.no_grad():
            processed_point = self.backbone(point)
            processed_point = self.up_cast(processed_point, upcast_level=upcast_level)
        return processed_point

    @override(check_signature=False)
    def predict_step(self, batch: Any, batch_idx: int, dataloader_idx: int = 0) -> dict:
        """Inference/Feature Extraction mode."""
        point = batch_to_point(batch)["point_for_prediction"]
        processed_point = self(point)
        return {"point": processed_point, "feat": processed_point.feat}

    # ==========================================================================
    # User-Facing API for Inference & Visualization
    # ==========================================================================

    def _log_segmentation_epoch_metrics(
        self,
        split: str,
        dataset_name: str,
        upcast_level: int,
        head_type: Literal["linear"],
    ):
        # Skip if the head is disabled in config
        if head_type == "linear" and not self.segmentation_heads_cfg.enable_linear:
            return
        if head_type == "mlp":
            return

        dataset_cfg = self.segmentation_heads_cfg.metrics[dataset_name]
        dataset_metrics = self.metrics[split]["segmentation"][dataset_name][
            str(upcast_level)
        ]
        class_definitions = dataset_cfg.class_definitions
        for class_def_name, class_def in class_definitions.items():
            class_map = class_def["class_map"]
            class_map = {k: v for k, v in class_map.items() if int(k) >= 0}
            class_names = list(class_map.values())

            confusion_matrix = dataset_metrics[class_def_name][head_type][
                "confusion_matrix"
            ].compute()
            dist_acc_results = dataset_metrics[class_def_name][head_type][
                "distance_accuracy"
            ].compute()
            miou_results = dataset_metrics[class_def_name][head_type][
                "distance_mIoU"
            ].compute()

            split_name = split.replace("_", "")
            flat_dist_acc = flatten_dict(
                dist_acc_results,
                parent_key=f"{split_name}_dist/seg/{dataset_name}/{upcast_level}/{class_def_name}/{head_type}/distance_accuracy",
            )
            flat_miou = flatten_dict(
                miou_results,
                parent_key=f"{split_name}_dist/seg/{dataset_name}/{upcast_level}/{class_def_name}/{head_type}/distance_mIoU",
            )

            current_step = self.trainer.global_step
            wandb_conf_matrix = FormattedConfusionMatrix(
                matrix=confusion_matrix.cpu().numpy(),
                class_names=class_names,
            )
            split_name = split.replace("_", "")
            log_string = f"confusion_matrix/{split_name}/{dataset_name}/{upcast_level}/{class_def_name}/{head_type}/step_{current_step}"
            if rank_zero_only.rank == 0 and wandb and wandb.run is not None:
                wandb.log({log_string: wandb_conf_matrix})
            self.log_dict(flat_dist_acc, sync_dist=True)
            self.log_dict(flat_miou, sync_dist=True)

            dataset_metrics[class_def_name][head_type]["confusion_matrix"].reset()
            dataset_metrics[class_def_name][head_type]["distance_accuracy"].reset()
            dataset_metrics[class_def_name][head_type]["distance_mIoU"].reset()

    @override
    def on_validation_epoch_end(self):
        # During sanity checking, skip custom epoch-end logic
        if self.trainer.sanity_checking:
            return super().on_validation_epoch_end()

        # Log segmentation metrics for all dataset-head combinations
        for split in self.metrics.keys():
            split_metrics = self.metrics[split]
            for dataset_name in split_metrics["segmentation"].keys():
                self._log_segmentation_epoch_metrics(
                    split=split,
                    dataset_name=dataset_name,
                    upcast_level="max",
                    head_type="linear",
                )

        return super().on_validation_epoch_end()

    @torch.inference_mode()
    def compute_features(
        self,
        batch_or_point: dict | Point,
        upcast_level: int | str,
        principal_only: bool = True,
    ) -> torch.Tensor:
        # --- 1. Input Handling & Validation ---
        if isinstance(batch_or_point, dict):
            output = batch_to_point(batch_or_point)
            point = output["point_for_prediction"]
            num_principal_points = output["num_principal_points"]
        else:
            point = batch_or_point
            num_principal_points = 1

        if principal_only:
            point = self._get_principal_view_targets(
                point=point, num_principal_views=num_principal_points
            )

        # --- 2. Feature Extraction ---
        processed_point: Point = self(
            point.deepcopy(),
            upcast_level=upcast_level,
        )
        inverse = self._compute_inverse(processed_point.deepcopy())
        features = processed_point.feat
        features_full = features[inverse]
        return features_full

    @torch.inference_mode()
    def pca(
        self,
        batch_or_point: dict | Point,
        upcast_level: int | str,
        generate_pca_separately_per_pcd: bool = True,
        principal_only: bool = True,
        *args,
        **kwargs,
    ) -> dict:
        """Computes and optionally renders PCA-based feature visualizations for point clouds.

        Args:
            batch_or_point (dict | Point): The input data, either a raw batch dictionary
                or a `pointcept.models.utils.structure.Point` object.
            inference_model (Literal["student", "teacher"], optional): Which model's
                backbone to use for feature extraction. Defaults to "teacher".
            generate_pca_separately_per_pcd (bool, optional): If True, computes PCA
                projections independently for each point cloud in the batch to maximize
                color contrast per scene. Defaults to True.
            principal_only (bool, optional): If True, performs prediction only on the
                principal view of each point cloud in the batch. Defaults to True.
            render (bool, optional): If True, visualizes the PCA features using Open3D.
                Defaults to False.

        Returns:
            dict: A dictionary containing the results, including:
                - "point" (Point): The original input Point object (or the principal view).
                - "inverse" (Tensor): A tensor mapping indices from the processed point
                cloud back to the original point cloud.
                - "processed_point" (Point): The Point object after feature extraction.
                - "pca_projection" (Tensor): The reduced dimensionality features.
                - "pca_colors" (Tensor): RGB colors derived from PCA features.
        """
        # --- 1. Input Handling & Validation ---
        if isinstance(batch_or_point, dict):
            output = batch_to_point(batch_or_point)
            point = output["point_for_prediction"]
            num_principal_points = output["num_principal_points"]
        else:
            point = batch_or_point
            num_principal_points = 1

        if principal_only:
            point = self._get_principal_view_targets(
                point=point, num_principal_views=num_principal_points
            )

        # --- 2. Feature Extraction ---
        processed_point: Point = self(
            point.deepcopy(),
            upcast_level=upcast_level,
        )
        inverse = self._compute_inverse(processed_point.deepcopy())

        # --- 3. PCA Generation ---
        if generate_pca_separately_per_pcd:
            processed_points = split_point(processed_point)
            pca_projections = []
            pca_colors_list = []

            for processed_point_ in processed_points:
                pca_projection, pca_colors = generate_pca_colors(
                    feat=processed_point_.feat
                )
                pca_projections.append(pca_projection)
                pca_colors_list.append(pca_colors)

            pca_projection = torch.cat(pca_projections, dim=0)
            pca_colors = torch.cat(pca_colors_list, dim=0)
        else:
            pca_projection, pca_colors = generate_pca_colors(feat=processed_point.feat)

        # --- 5. Return Results ---
        return dict(
            point=point,
            inverse=inverse,
            processed_point=processed_point,
            pca_projection=pca_projection,
            pca_colors=pca_colors,
        )

    @torch.inference_mode()
    def segment(
        self,
        batch_or_point: dict | Point,
        dataset_name: str,
        class_to_color_map: dict[int, tuple[int, int, int]] | None = None,
        principal_only: bool = True,
    ) -> dict:
        """Predicts semantic segmentation for a given input batch or point cloud.

        Args:
            batch_or_point (dict | Point): The input data, either a raw batch dictionary
                or a `pointcept.models.utils.structure.Point` object.
            dataset_name (str): The name of the dataset to select the appropriate
                segmentation head.
            class_to_color_map (dict | None, optional): A dictionary mapping class IDs
                to RGB color tuples (e.g., {0: (255, 0, 0), 1: (0, 255, 0)}).
                If provided, the function will return colorized point clouds. Defaults to None.
            inference_model (Literal["student", "teacher"], optional): Which model's
                backbone to use for feature extraction. Defaults to "teacher".
            principal_only (bool, optional): If True, performs prediction only on the
                principal view of each point cloud in the batch. Defaults to True.

        Raises:
            KeyError: If no segmentation head is configured for the given `dataset_name`.
            ValueError: If no 'linear' head is available for the
                specified dataset.

        Returns:
            dict: A dictionary containing the results, including:
                - "point" (Point): The original input Point object (or the principal view).
                - "inverse" (Tensor): A tensor mapping indices from the processed (downsampled)
                  point cloud back to the original point cloud.
                - "processed_point" (Point): The Point object after feature extraction.
                - "linear_logits" (Tensor, optional): Raw output logits from the linear head.
                - "linear_preds" (Tensor, optional): Predicted class labels from the linear head.
                - "linear_colors" (Tensor, optional): Point cloud colors (0-1 range) based on
                  linear head predictions.
        """
        # --- 1. Input Handling & Validation ---
        if dataset_name not in self.segmentation_heads:
            raise KeyError(
                f"No segmentation head found for dataset '{dataset_name}'. "
                f"Available heads: {list(self.segmentation_heads.keys())}"
            )

        heads = self.segmentation_heads[dataset_name]["max"]
        if "linear" not in heads:
            raise ValueError(
                f"No 'linear' segmentation head is configured for dataset '{dataset_name}'."
            )

        if isinstance(batch_or_point, dict):
            output = batch_to_point(batch_or_point)
            point = output["point_for_prediction"]
            num_principal_points = output["num_principal_points"]
        else:
            point = batch_or_point
            num_principal_points = (
                len(point.offset)
                if hasattr(point, "offset") and point.offset is not None
                else 1
            )

        if principal_only:
            point = self._get_principal_view_targets(
                point=point, num_principal_views=num_principal_points
            )

        # --- 2. Feature Extraction ---
        # forward() runs backbone + up_cast("max"), returning features at input-voxel
        # resolution.  _compute_inverse recovers the pooling inverse that maps from
        # the deepest encoder level back to the input-voxel grid; after a full
        # up_cast("max") this is an identity (all pooling levels are consumed).
        processed_point: Point = self(point.deepcopy(), upcast_level="max")
        pooling_inverse = self._compute_inverse(processed_point.deepcopy())
        features = processed_point.feat

        # --- 3. Prediction ---
        # Classify at input-voxel resolution (after up_cast the features are already
        # there, so pooling_inverse is identity).  The caller may still need
        # pooling_inverse to understand the mapping.
        results = {
            "point": point,
            "pooling_inverse": pooling_inverse,
            "processed_point": processed_point,
        }

        if "linear" in heads:
            linear_logits = heads["linear"](features)
            results["linear_logits"] = linear_logits
            results["linear_preds"] = torch.argmax(linear_logits, dim=-1)

        # --- 4. Color Mapping ---
        if class_to_color_map:
            # Create a lookup table (LUT) from the color map for efficient mapping
            max_class_id = max(class_to_color_map.keys())
            color_lut = torch.zeros((max_class_id + 1, 3), dtype=torch.float32)
            for class_id, color in class_to_color_map.items():
                color_lut[class_id] = torch.tensor(color, dtype=torch.float32)

            # Normalize to [0, 1] range and move to the correct device
            color_lut = (color_lut / 255.0).to(features.device)

            if "linear_preds" in results:
                # Clamp predictions to prevent out-of-bounds indexing
                preds = torch.clamp(results["linear_preds"], 0, max_class_id)
                results["linear_colors"] = color_lut[preds]

        return results
