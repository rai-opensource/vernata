# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
"""
Adapted from https://github.com/Pointcept/Pointcept/blob/main/pointcept/models/sonata/sonata_v1m2_uni_teacher_head.py
"""

import copy
import datetime
import os
import re
import warnings
from collections import defaultdict
from functools import partial
from typing import Any, Literal

import numpy as np
import open3d as o3d
import pointops
import pytorch_lightning as pl
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch_scatter
import wandb
from huggingface_hub import hf_hub_download
from models.blocks import OnlineCluster, ReturnFirstElement, SinkhornKnopp
from models.point_transformer.structure import Point
from omegaconf import DictConfig, OmegaConf
from orchestrator import StageConfig
from overrides import EnforceOverrides, override
from pointcept.models.builder import build_model
from pointcept.models.utils import (
    batch2offset,
    bincount2offset,
    offset2batch,
    offset2bincount,
)
from pointcept.utils.scheduler import CosineScheduler
from pytorch_lightning.utilities.exceptions import MisconfigurationException
from pytorch_lightning.utilities.rank_zero import rank_zero_only
from safetensors.torch import load_file
from torch import Tensor, nn
from torchmetrics import (
    Accuracy,
    ConfusionMatrix,
    F1Score,
    JaccardIndex,
    MeanMetric,
    Precision,
    Recall,
)
from torchmetrics.clustering import NormalizedMutualInfoScore
from vernata_utils.core import Registry, auto_instantiate_class, get_logger
from vernata_utils.core.logging_manager import flatten_dict, log_table
from vernata_utils.data import batch_to_point, get_grid_size_from_batch
from vernata_utils.data.point import select_subpoints, split_point
from vernata_utils.metrics.core import DistanceAccuracy, DistanceJaccardIndex, Entropy
from vernata_utils.metrics.core import SlidingWindowNMI as SWNMI
from vernata_utils.metrics.losses import MultiLoss
from vernata_utils.training.wandb_charts import FormattedConfusionMatrix
from vernata_utils.vis import generate_pca_colors, render_pcd_pyviz
from vernata_utils.vis.point_clouds import generate_sim_colors

registry = Registry()
logger = get_logger(__file__)

CATEGORY_NAME = "model"


@registry.register(category=CATEGORY_NAME, name="vernata")
class Vernata(pl.LightningModule, EnforceOverrides):
    def __init__(
        self,
        backbone: dict[str, Any],
        head: dict[str, Any],
        teacher: dict[str, Any],
        temp: dict[str, Any],
        loss: dict[str, Any],
        optimizer: dict[str, Any],
        scheduler: dict[str, Any],
        ema: dict[str, Any],
        match: dict[str, Any],
        segmentation_heads: dict[str, Any],
        misc: dict[str, Any],
        feature_distillation: dict[str, Any],
        inference_mode: bool = False,
    ) -> None:
        """Constructs a Vernata model.

        Args:
            backbone (dict[str, Any]): Parameters for backbone (PTv3) construction.
                type (str): The type of model.
                in_channels (int): Number of input channels.
                order (tuple[str, ...]): Set of serialization orders.
                stride (tuple[str, ...]) Stride for grid pooling at each stage of the encoder, except the first stage:
                enc_depths (tuple[str, ...]): Number of transformer blocks for each stage of encoder.
                enc_channels (tuple[str, ...]): Number of feature chanels for each stage of encoder.
                enc_num_head (tuple[str, ...]): Number of attention heads for each stage of encoder.
                enc_patch_size (tuple[str, ...]): Patch size used in the serialized attention mechanism (attention window size).
                mlp_ratio (int): Ratio of hidden channels to input channels in the FFN MLP.
                qkv_bias (bool): Whether to bias the qkv linear projections. Defaults to True.
                qk_scale (int | None): Scaling factor in attention. Defaults to None, i.e. (channels // num_heads) ** -0.5.
                attn_drop (float): Dropout rate applied to attention scores. Defaults to 0.0.
                proj_drop (float): Dropout rate applied to projection. Defaults to 0.0.
                drop_path (float): Stochastic depth rate for DropPath regularization, linearly increased in encoder. Defaults to 0.3.
                shuffle_orders (bool): Whether to shuffle serialization orders. Defaults to True.
                pre_norm (bool):  Whether to apply layer norm before or after the attention and MLP blocks respectively. Defaults to True.
                enable_rpe (bool): Whether to enable relative positional embeddings. Defaults to False.
                enable_flash (bool): Whether to enable FlashAttention. Defaults to True.
                upcast_attention (bool): Whether to upcast attention computations to a higher precision (float32). Defaults to False.
                upcast_softmax (bool): Whether to upcast softmax computations to a higher precision (float32). Defaults to False.
                traceable (bool): Whether to store infromation for tracing pooling and unpooling operations (parent and cluster information). Defaults to False.
                enc_mode (bool): Whether to build only the encoder. Defaults to False.
                mask_token (bool): Whether to use a learnable mask token in the embedding later. Defaults to True.

            head (dict[str, dict[str, Any]]): Parameters for head construction.
                student (dict[str, Any]): Student head parameters
                    in_channels (int): Number of input channels.
                    hidden_channels (int): Number of hidden channels.
                    embed_channels (int): Number of embedding channels, right before the protoype layer.
                    num_protoypes (int): Number of prototypes.
                teacher (dict[str, Any]): Teacher head parameters that are different from student head.

            teacher (dict[str, Any]): Modifications to the teacher separate from the student.
                attn_drop (float): Dropout rate applied to attention scores. Defaults to 0.0.
                proj_drop (float): Dropout rate applied to projection. Defaults to 0.0.
                drop_path (float): Stochastic depth rate for DropPath regularization, linearly increased in encoder. Defaults to 0.3.

            temp (dict[str, Any]): Temperature scaling.
                teacher_start (float): Initial temperature used for the teacher's output before applying SK.
                teacher_base (float): Temperature for teacher after warmup period.
                teacher_warmup_ratio (float): Fraction of total training steps during which the teacher temperature is scheduled.
                student (float). Temperature applied to student's logits before SK.

            loss (dict[str, Any]): Loss configuration.
                mask_weight (float): Weight of loss computed between the student's predictions on masked global views and the teacher's targets from corresponding unmasked global views.
                roll_mask_weight (float): Weight of loss from comparing student predictions on masked global views against teacher targets from "rolled" (permuted or alternatively augmented) global views.
                unmask_weight (float): Weight of loss computed between the student's predictions on (unmasked) local views and the teacher's targets from corresponding principal global views.
                global_sparsity_weight (float): Weight of loss computed between the student's predictions on (sparse) global views and the teacher's targets from corresponding principal global views.

            optimizer (dict[str, Any]): Optimizer parameters for auto-instantiation.

            scheduler (dict[str, Any]): Scheduler parameters for auto-instantiation.

            ema (dict[str, Any]): Parameters for the Exponential Moving Average (EMA) update of the teacher model.
                momentum_base (float): Initial momentum value for the EMA update of the teacher model's weights from the student model's weights.
                momentum_final (float): Fnal momentum value for EMA, typically close to 1.0, reached towards the end of training via a cosine schedule.

            match (dict[str, Any]):
                max_k (int): Maximum number of neighbors (k) for K-Nearest Neighbors search when matching points (maybe 1).
                max_r (float): Maximum radius (distance threshold). When matching points between views using KNN, pairs with a distance greater than match_max_r are discarded as invalid matches.

            segmentation_heads (dict[str, Any] | None): Configuration for segmentation heads.
                enable_linear (bool): If true, create a linear segmentation head.
                in_channels (int): The dimension of the input features from the teacher.
                num_classes (dict[str, int]): Per-dataset class count. A value of -1 disables the head for that dataset.
                metrics (dict[str, dict[str, Any]]): Per-dataset metric configuration.
                    class_name_map (dict[int, str]): Mapping from class indices to class names.
                    max_distance (float): Maximum distance for point association in meters.
                    interval (float): Interval for distance bins in meters.
                    ignore_index (int): Index to ignore during metric computation.
            misc (dict[str, Any]):
                nmi_window_size (int): Window size for the sliding window NMI metric.
                num_global_view: (int) Number of global views.
                num_local_view: (int) Number of local views.
                upcast_level: (int) How many levels of feature up-casting to perform. The upcast method concatenates features from a finer level with features from its parent level in a hierarchical backbone, allowing features to incorporate information from coarser levels.
                unified_teacher_head (bool): Whether to use a unified head for the teacher (one for all tasks) or separate heads.
                sk_queue_size (int): Size of the queue for storing features and prototypes for the Sinkhorn-Knopp algorithm.

            feature_distillation (dict[str, Any]):
                mode (Literal["none", "l1", "l2", "cos"] | None): Mode of feature distillation to use. Options are 'none' (no distillation), 'l1' (L1 distance based distillation), 'l2' (L2 distance based distillation), 'cos' (cosine similarity based distillation). Defaults to None, which is equivalent to 'none'.

            stage_kwargs (StageKwargs):
                enable_ema_updates (bool): whether to enable EMA updates for the teacher model.
        """
        super().__init__()
        self.save_hyperparameters()

        if inference_mode:
            backbone["traceable"] = True

        self.backbone_cfg = backbone  # Keep for reference or direct use if needed
        self.head_cfg = OmegaConf.create(head)
        self.teacher_cfg = teacher  # Modifications for teacher backbone
        self.temp_cfg = OmegaConf.create(temp)
        self.loss_cfg = OmegaConf.create(loss)
        self.optimizer_cfg = OmegaConf.create(optimizer)
        self.scheduler_cfg = OmegaConf.create(scheduler)  # Main LR scheduler
        self.ema_cfg = OmegaConf.create(ema)
        self.match_cfg = OmegaConf.create(match)
        self.segmentation_heads_cfg = OmegaConf.create(segmentation_heads)

        self.misc_cfg = OmegaConf.create(misc)

        # Specific ones
        # Misc
        self.num_global_view = self.misc_cfg.num_global_view
        self.num_local_view = self.misc_cfg.num_local_view
        self.default_upcast_level = self.misc_cfg.default_upcast_level
        self.unified_teacher_head = self.misc_cfg.unified_teacher_head
        self.sk_queue_size = self.misc_cfg.sk_queue_size
        self.inference_mode = inference_mode
        # Head in channels
        self.head_in_channels = self.num_channels_from_upcast_level(
            self.default_upcast_level
        )

        self.feature_distillation_cfg = OmegaConf.create(feature_distillation)
        fd_mode, feature_length = (
            self.feature_distillation_cfg.mode,
            self.feature_distillation_cfg.feature_dims,
        )
        if fd_mode is None:
            logger.info("Feature distillation disabled.")
            if feature_length > 0:
                logger.info("Only using features for input, not distillation.")
            else:
                logger.info("No features provided or used.")
        else:
            logger.info("Feature distillation enabled.")
            if feature_length <= 0:
                msg = (
                    f"Feature distillation is enabled ({fd_mode}), but the feature length is <= 0. "
                    "Please make sure that the dataset provides valid features."
                )
                logger.critical(msg)
                raise ValueError(msg)
            else:
                logger.info(
                    f"Feature distillation mode: {fd_mode}, feature length: {feature_length}"
                )

        # Segmentation always uses max upcast level
        self.seg_upcast_channels = [self.num_channels_from_upcast_level("max")]

        # --- Parameter Initialization from Configs (for schedulers) ---
        # Temperatures
        self.teacher_temp = self.temp_cfg.teacher_start
        self.student_temp = self.temp_cfg.student  # This is constant
        # EMA Momentum
        self.momentum = self.ema_cfg.momentum_base

        # --- Schedulers (will be initialized in setup) ---
        self.teacher_temp_scheduler: CosineScheduler | None = None
        self.momentum_scheduler: CosineScheduler | None = None

        # --- Assertions from original Sonata ---
        assert (
            self.loss_cfg.unmask_weight
            + self.loss_cfg.mask_weight
            + self.loss_cfg.roll_mask_weight
            + self.loss_cfg.global_sparsity_weight
            + self.loss_cfg.roll_global_sparsity_weight
            > 0
        ), "At least one loss weight (unmask, mask, roll_mask) must be greater than 0."

        if self.loss_cfg.roll_mask_weight > 0:
            assert (
                self.num_global_view > 1
            ), "Roll mask loss requires more than one global view."
            assert self.num_global_view in {
                1,
                2,
            }, "Current roll_point implementation only supports num_global_view in {1, 2}."
        # Set the losses
        self.has_unmask_loss = self.loss_cfg.unmask_weight > 0
        self.has_mask_loss = self.loss_cfg.mask_weight > 0
        self.has_roll_mask_loss = self.loss_cfg.roll_mask_weight > 0
        self.has_global_sparsity_loss = self.loss_cfg.global_sparsity_weight > 0
        self.has_roll_global_sparsity_loss = (
            self.loss_cfg.roll_global_sparsity_weight > 0
        )

        # --- Build Student and Teacher Models ---
        # EMA update is true by default, if we wanna disable it, we have to set it at a later date
        self.enable_ema = True
        student, teacher = self._build_student_teacher()
        self.student = student
        self.teacher = teacher
        # Freeze the teacher
        for p in self.teacher.parameters():
            p.requires_grad = False

        # --- Build Segmentation Heads ---
        self.segmentation_heads = nn.ModuleDict()
        seg_cfg = self.segmentation_heads_cfg
        if seg_cfg.enable_linear:
            for name, num_classes in seg_cfg.num_classes.items():
                if num_classes < 0:
                    continue  # Skip datasets with -1 classes

                dataset_heads = nn.ModuleDict()
                in_channels = self.num_channels_from_upcast_level("max")
                upcast_level_heads = nn.ModuleDict()

                if seg_cfg.enable_linear:
                    upcast_level_heads["linear"] = nn.Linear(in_channels, num_classes)

                dataset_heads["max"] = upcast_level_heads
                self.segmentation_heads[name] = dataset_heads
            logger.info(
                f"Built segmentation heads for dataset '{name}' with {num_classes} classes."
            )

        # Set up the Sinkhorn-Knopp with Queue
        self.sinkhorn_knopp = nn.ModuleDict()
        # All Sinkhorn-Knopp instances will use the same queue size and num prototypes
        _SinkhornKnopp = partial(
            SinkhornKnopp,
            queue_size=self.sk_queue_size,
            num_prototypes=self.teacher_head_cfg.num_prototypes,
        )
        if self.unified_teacher_head:
            if self.has_mask_loss or self.has_roll_mask_loss:
                self.sinkhorn_knopp["mask"] = _SinkhornKnopp()
                self.sinkhorn_knopp["roll_mask"] = _SinkhornKnopp()
            if self.has_unmask_loss:
                self.sinkhorn_knopp["unmask"] = _SinkhornKnopp()
            if self.has_global_sparsity_loss:
                self.sinkhorn_knopp["global_sparsity"] = _SinkhornKnopp()
                self.sinkhorn_knopp["roll_global_sparsity"] = _SinkhornKnopp()
        else:
            if self.has_mask_loss or self.has_roll_mask_loss:
                self.sinkhorn_knopp["mask"] = _SinkhornKnopp()
                self.sinkhorn_knopp["roll_mask"] = _SinkhornKnopp()
            if self.has_unmask_loss:
                self.sinkhorn_knopp["unmask"] = _SinkhornKnopp()
            if self.has_global_sparsity_loss or self.has_roll_global_sparsity_loss:
                self.sinkhorn_knopp["global_sparsity"] = _SinkhornKnopp()
                self.sinkhorn_knopp["roll_global_sparsity"] = _SinkhornKnopp()

        # --- For feature distillation ---
        feature_dims = self.feature_distillation_cfg.feature_dims
        fd_mode = self.feature_distillation_cfg.mode
        if fd_mode is None:
            fd_mode = "none"
            self.fd_mode = fd_mode
            self.do_feature_distillation = False
            logger.info("Feature distillation disabled.")
        elif fd_mode.lower() in {"l1", "l2", "cos"}:
            fd_mode = fd_mode.lower()
            self.fd_mode = fd_mode
            self.do_feature_distillation = True
            logger.info(f"Feature distillation mode set to '{fd_mode}'.")

            # Sanity check, must have features to do feature distillation
            if feature_dims <= 0:
                msg = (
                    "Feature distillation is enabled, but the feature slice length is <= 0. "
                    "Please provide a valid feature slice (feature_distillation.feature_slice)."
                )
                logger.critical(msg)
                raise ValueError(msg)
        else:
            msg = (
                f"Invalid feature distillation mode: '{fd_mode}'. "
                "Supported modes are 'none', 'l1', 'l2', 'cos'"
            )
            logger.critical(msg)
            raise ValueError(msg)

        # These are the projections for the student heads for feature distillation
        # we need one projection from the student features (from 3D) and one from the teacher features
        # (here the pre-computed 2D features)
        # The only difference is the in_channels, plus, we can't put them under student. or teacher.,
        # because they are not part of the EMA update cycle (since it's a different "teacher")
        # If we do projection, we just do a two-layer projection to a shared space
        if self.fd_mode in {"l1", "l2", "cos"}:
            head_cfg = self.teacher_head_cfg
            # 2D head channels (pre-comp feat -> shared) and 3D head channels (student feat -> shared)
            feature_dims = self.feature_distillation_cfg.feature_dims
            head_in_channels_3D = self.head_in_channels
            # Teacher from 2D (we project directly to feature, so make it identity in this case)
            # Student from 3D
            _Projection_2D = nn.Identity
            _Projection_3D = partial(
                nn.Sequential,
                nn.Linear(head_in_channels_3D, head_cfg.hidden_channels),
                nn.GELU(),
                nn.Linear(head_cfg.hidden_channels, feature_dims),
            )
            self.feature_2D_to_shared = nn.ModuleDict()
            self.feature_2D_normalization = nn.ModuleDict()
            self.feature_3D_to_shared = nn.ModuleDict()
            if self.unified_teacher_head:
                projection_2D = _Projection_2D()
                norm_2D = ReturnFirstElement()
                projection_3D = _Projection_3D()
                if self.has_mask_loss or self.has_roll_mask_loss:
                    self.feature_2D_to_shared["mask_head"] = projection_2D
                    self.feature_2D_to_shared["roll_mask_head"] = projection_2D
                    self.feature_2D_normalization["mask"] = norm_2D
                    self.feature_2D_normalization["roll_mask"] = norm_2D
                    self.feature_3D_to_shared["mask"] = projection_3D
                    self.feature_3D_to_shared["roll_mask"] = projection_3D
                if self.has_unmask_loss:
                    self.feature_2D_to_shared["unmask_head"] = projection_2D
                    self.feature_2D_normalization["unmask"] = norm_2D
                    self.feature_3D_to_shared["unmask"] = projection_3D
                if self.has_global_sparsity_loss or self.has_roll_global_sparsity_loss:
                    self.feature_2D_to_shared["global_sparsity_head"] = projection_2D
                    self.feature_2D_to_shared["roll_global_sparsity_head"] = (
                        projection_2D
                    )
                    self.feature_2D_normalization["global_sparsity"] = norm_2D
                    self.feature_2D_normalization["roll_global_sparsity"] = norm_2D
                    self.feature_3D_to_shared["global_sparsity"] = projection_3D
                    self.feature_3D_to_shared["roll_global_sparsity"] = projection_3D
            else:
                if self.has_mask_loss or self.has_roll_mask_loss:
                    projection_2D = _Projection_2D()
                    norm_2D = ReturnFirstElement()
                    projection_3D = _Projection_3D()
                    self.feature_2D_to_shared["mask_head"] = projection_2D
                    self.feature_2D_to_shared["roll_mask_head"] = projection_2D
                    self.feature_2D_normalization["mask"] = norm_2D
                    self.feature_2D_normalization["roll_mask"] = norm_2D
                    self.feature_3D_to_shared["mask"] = projection_3D
                    self.feature_3D_to_shared["roll_mask"] = projection_3D
                if self.has_unmask_loss:
                    self.feature_2D_to_shared["unmask_head"] = _Projection_2D()
                    self.feature_2D_normalization["unmask"] = ReturnFirstElement()
                    self.feature_3D_to_shared["unmask"] = _Projection_3D()
                if self.has_global_sparsity_loss or self.has_roll_global_sparsity_loss:
                    sp_projection_2D = _Projection_2D()
                    sp_norm_2D = ReturnFirstElement()
                    sp_projection_3D = _Projection_3D()
                    self.feature_2D_to_shared["global_sparsity_head"] = sp_projection_2D
                    self.feature_2D_to_shared["roll_global_sparsity_head"] = (
                        sp_projection_2D
                    )
                    self.feature_2D_normalization["global_sparsity"] = sp_norm_2D
                    self.feature_2D_normalization["roll_global_sparsity"] = sp_norm_2D
                    self.feature_3D_to_shared["global_sparsity"] = sp_projection_3D
                    self.feature_3D_to_shared["roll_global_sparsity"] = sp_projection_3D

        # --- Metrics Initialization ---
        # A single ModuleDict will hold all metrics, structured as:
        # self.metrics['train'/'val']['mask'/'roll_mask'/'unmask']['uni'/'cross']['total'/dataset_name]['loss'/'nmi']
        # need to use train_ here, because train is already an attribute
        self.metrics = nn.ModuleDict(
            {"train_": nn.ModuleDict(), "val_": nn.ModuleDict()}
        )
        self.seg_losses = MultiLoss(self.segmentation_heads_cfg.loss)

        # A single metric for the overall loss for the progress bar
        self.train_total_loss_metric = MeanMetric()

        # number samples
        self.register_buffer(
            "_local_samples_processed", torch.tensor(0, dtype=torch.float32)
        )
        self.register_buffer(
            "_local_batches_processed", torch.tensor(0, dtype=torch.float32)
        )
        self.register_buffer(
            "_local_val_samples_processed", torch.tensor(0, dtype=torch.float32)
        )

        # Hierarchical module names (optional, for easier debugging/logging if needed)
        self.hierarchical_module_names_added = False
        self._set_hierarchical_module_names()

    def _build_model(
        self,
        backbone_cfg: DictConfig,
        head_cfg: DictConfig,
    ) -> nn.Module:
        model_dict = dict()
        model_dict["backbone"] = build_model(backbone_cfg)
        # Head factory
        OnlineClusterHead = partial(
            OnlineCluster,
            in_channels=self.head_in_channels,
            hidden_channels=head_cfg.hidden_channels,
            embed_channels=head_cfg.embed_channels,
            num_prototypes=head_cfg.num_prototypes,
        )

        # Teacher shares structure, updated by EMA
        if self.has_mask_loss or self.has_roll_mask_loss:
            model_dict["mask_head"] = OnlineClusterHead()
        if self.has_unmask_loss:
            model_dict["unmask_head"] = OnlineClusterHead()
        if self.has_global_sparsity_loss or self.has_roll_global_sparsity_loss:
            model_dict["global_sparsity_head"] = OnlineClusterHead()

        model = nn.ModuleDict(model_dict)

        return model

    def _build_student_teacher(self) -> tuple[nn.Module, nn.Module]:

        # Create a mutable copy of backbone config for modification
        student_backbone_cfg = OmegaConf.to_container(
            OmegaConf.create(self.backbone_cfg), resolve=True
        )
        teacher_backbone_cfg = OmegaConf.to_container(
            OmegaConf.create(self.backbone_cfg), resolve=True
        )

        student_head_cfg = OmegaConf.to_container(
            OmegaConf.create(self.head_cfg.student), resolve=True
        )
        teacher_head_cfg = copy.deepcopy(student_head_cfg)
        teacher_head_update_cfg = OmegaConf.to_container(
            OmegaConf.create(self.head_cfg.teacher), resolve=True
        )

        if self.teacher_cfg:
            # teacher_cfg contains modifications for teacher's backbone
            # similar for the teacher_head_update_cfg
            teacher_backbone_cfg.update(self.teacher_cfg)
            teacher_head_cfg.update(teacher_head_update_cfg)

        # Here is the easiest place to do the check whether we already have a
        # student or teacher model to load, and if yes, do so
        student_head_cfg = OmegaConf.create(student_head_cfg)
        student = self._build_model(
            backbone_cfg=student_backbone_cfg,
            head_cfg=student_head_cfg,
        )

        teacher_head_cfg = OmegaConf.create(teacher_head_cfg)
        teacher = self._build_model(
            backbone_cfg=teacher_backbone_cfg,
            head_cfg=teacher_head_cfg,
        )
        self.teacher_head_cfg = teacher_head_cfg

        # Initialize teacher weights from student and set teacher to no_grad
        for k in student:
            teacher[k].load_state_dict(student[k].state_dict())

        return student, teacher

    def num_channels_from_upcast_level(self, upcast_level: int | str):
        channels = self.backbone_cfg.enc_channels
        if upcast_level == "max":
            return sum(channels)
        else:
            channels = channels[-(upcast_level + 1) :]
            return sum(channels)

    @staticmethod
    def _get_world_size() -> int:
        """Safely gets the DDP world size.

        Returns:
            int: The world size if DDP is initialized, otherwise 1.
        """
        if dist.is_available() and dist.is_initialized():
            return dist.get_world_size()
        return 1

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

    @override
    def setup(self, stage: str) -> None:
        if stage != "fit":
            return

        # --- Dynamically Create Per-Dataset Metrics ---
        # This is the ideal place to create metrics, as the datamodule is available.
        logger.info("Initializing per-dataset metrics...")
        for split in ["train", "val"]:
            try:
                # Get dataset names from the datamodule for the current split
                dataset_names = list(
                    getattr(self.trainer.datamodule, f"{split}_datasets", {}).keys()
                )
                if not dataset_names and split == "train":
                    # Fallback for the training case
                    dataset_names = self.trainer.datamodule.dataset_names
            except Exception as e:
                logger.warning(
                    f"Could not retrieve dataset names for split '{split}'. Per-dataset logging will be disabled. Reason: {e}"
                )
                continue

            # We want metrics for each dataset and for the total average
            all_metric_keys = dataset_names + ["total"]

            # Define which loss types to create metrics for
            loss_types = []
            if self.has_mask_loss:
                loss_types.append("mask")
            if self.has_roll_mask_loss:
                loss_types.append("roll_mask")
            if self.has_unmask_loss:
                loss_types.append("unmask")
            if self.has_global_sparsity_loss:
                loss_types.append("global_sparsity")
            if self.has_roll_global_sparsity_loss:
                loss_types.append("roll_global_sparsity")

            nmi_window_size = self.misc_cfg.nmi_window_size
            for loss_name in loss_types:
                self.metrics[f"{split}_"][loss_name] = nn.ModuleDict()
                for modality_name in ["uni", "cross"]:
                    self.metrics[f"{split}_"][loss_name][modality_name] = nn.ModuleDict(
                        {
                            key: nn.ModuleDict(
                                {
                                    "loss": MeanMetric(),
                                    "nmi": (
                                        SWNMI(window_size=nmi_window_size)
                                        if split == "train"
                                        else NormalizedMutualInfoScore()
                                    ),
                                    "student_entropy": Entropy(),
                                    "teacher_entropy": Entropy(),
                                }
                            )
                            for key in all_metric_keys
                        }
                    )

            # --- Segmentation Metrics ---
            seg_cfg = self.segmentation_heads_cfg
            if seg_cfg.enable_linear:
                metrics_dict = self._setup_segmentation_metrics()
                self.metrics[f"{split}_"]["segmentation"] = metrics_dict

    def _initialize_curriculum_schedulers(self, total_steps: int) -> None:
        """Initializes all curriculum-related parameter schedulers."""
        current_step = self.global_step  # For resuming training

        logger.info(
            f"Initializing parameter schedulers with total_steps: {total_steps}, current_step: {current_step}"
        )

        # Teacher temperature scheduler
        self.teacher_temp_scheduler = CosineScheduler(
            start_value=self.temp_cfg.teacher_start,
            base_value=self.temp_cfg.teacher_base,
            final_value=self.temp_cfg.teacher_base,
            warmup_iters=int(total_steps * self.temp_cfg.teacher_warmup_ratio),
            total_iters=total_steps,
        )
        self.teacher_temp_scheduler.iter = current_step

        # Momentum scheduler
        self.momentum_scheduler = CosineScheduler(
            base_value=self.ema_cfg.momentum_base,
            final_value=self.ema_cfg.momentum_final,
            total_iters=total_steps,
        )
        self.momentum_scheduler.iter = current_step

        # Initialize dataset schedulers
        self.trainer.datamodule.setup_schedulers(
            total_steps=total_steps, current_step=current_step
        )

        logger.info(
            f"Parameter schedulers initialized. Current global_step: {current_step}"
        )

    @override
    def configure_optimizers(self) -> dict[str, Any]:
        """Configures the optimizer and learning rate scheduler.

        ... (docstring remains the same) ...

        """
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
        prefix_cleaner_pattern = r"^student\.(?:base_model\.model\.)?"

        for prefix in sorted_log_prefixes:
            param_names_in_group = sorted(prefix_to_names[prefix])
            group_lr = lr_config[prefix]
            display_name = re.sub(prefix_cleaner_pattern, "", prefix)
            group_name = f"lr-{display_name}"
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
            group_name = re.sub(prefix_cleaner_pattern, "", prefix)
            param_groups.append(
                {
                    "name": f"lr-{group_name}",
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

        self._initialize_curriculum_schedulers(total_steps)

        lr_scheduler_config = {
            "scheduler": auto_instantiate_class(
                self.scheduler_cfg,
                optimizer=optimizer,
                num_training_steps=total_steps,
            ),
            "name": "learning_rate",
            "interval": "step",
            "frequency": 1,
        }
        return {"optimizer": optimizer, "lr_scheduler": lr_scheduler_config}

    @classmethod
    def build_stage(
        cls,
        model_config: DictConfig,
        sonata_config: DictConfig,
        stage_config: StageConfig,
    ) -> "Vernata":
        """_summary_

        Args:
            model_config (DictConfig): See __init__.
            sonata_config (DictConfig): Configuration for loading pretrained Sonata weights.
                load_pretrained_weights (bool): Whether to load pretrained weights from the Hugging Face Hub.
                    student (bool): Whether to load pretrained weights for the student model.
                    teacher (bool): Whether to load pretrained weights for the teacher model.
                load_name (str): Name of the pretrained model to load from the Hugging Face Hub.
                cut_layers (dict[str, list[int]]): Dictionary specifying which layers to cut to match the model's architecture. The list specifies the dimensions.
                exclude_layers (list[str]): List of layers to exclude from the pretrained weights loading.
            stage_config (StageConfig): _description_
                enable_ema_update (bool): Whether to enable EMA updates for the teacher model.
                student_config (dict | None): State dict for student (takes precendence over sonata config).
                teacher_config (dict | None): State dict for teacher (takes precendence over sonata config).
                other_state_dict (dict | None): Additional state_dict to load into the model. Useful for loading non-teacher/student weights.
        """
        # --- First, we build the model itself ---
        model = cls(**model_config)

        # --- Then, we handle pretrained weights if required ---
        model.student = Vernata.load_model_from_pretrained(
            name="student",
            target_module=model.student,
            target_config=stage_config.student,
            sonata_config=sonata_config.student,
        )
        model.teacher = Vernata.load_model_from_pretrained(
            name="teacher",
            target_module=model.teacher,
            target_config=stage_config.teacher,
            sonata_config=sonata_config.teacher,
        )
        other_state_dict = stage_config.other_state_dict
        if other_state_dict:
            # Load additional state_dict if provided
            logger.info(
                f"Loading additional state_dict into the model: {other_state_dict.keys()}."
            )
            other_state_dict = Vernata._strip_legacy_noview_keys(other_state_dict)
            incompatible_keys = model.load_state_dict(other_state_dict, strict=False)
            unexpected_keys = incompatible_keys.unexpected_keys
            if unexpected_keys:
                raise KeyError(
                    f"Some keys were not found in the model when loading state_dict: {unexpected_keys}"
                )

        return model

    @staticmethod
    def _strip_legacy_noview_keys(state_dict: dict) -> dict:
        """Removes deprecated learnable-noview parameters from a checkpoint state dict.

        Older checkpoints may contain ``_learnable_color``, ``_learnable_feature``, and
        ``value_to_replace`` keys that no longer exist in the model.  This helper strips
        them out and emits a warning so the caller is aware that the checkpoint was
        produced with the (now removed) learnable-noview feature enabled.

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

    @staticmethod
    def load_model_from_pretrained(
        name: Literal["student", "teacher"],
        target_module: nn.Module,
        target_config: dict | None,
        sonata_config: DictConfig,
    ) -> nn.Module:
        if isinstance(target_config, dict):
            # This is the case when we are loading a pretrained model from a state_dict
            logger.info(f"Loading {name} pretrained weights from state_dict.")
            target_config = Vernata._strip_legacy_noview_keys(target_config)
            target_module.load_state_dict(target_config, strict=True)
        elif sonata_config.load_pretrained_weights:
            # This is the case when we are loading a pretrained model from a Hugging Face Hub
            target_module.backbone = Vernata.load_sonata_weights(
                target_module=target_module.backbone, **sonata_config
            )
        else:
            logger.info(
                f"No pretrained weights provided for {name}. Using default initialization."
            )
        return target_module

    @staticmethod
    def load_sonata_weights(
        target_module: nn.Module,
        load_pretrained_weights: bool,
        load_name: str,
        cut_layers: dict[str, list[int]],
        exclude_layers: list[str],
    ) -> nn.Module:
        """
        Adapts a state_dict to handle size mismatches in specified layers before loading.

        This function identifies layers known to have potential mismatches (e.g., input
        or output layers) and dynamically slices their weights to match the model's
        architecture.

        Args:
            target_module (nn.Module): The model instance to load the weights into.
            load_sonata_config (dict[str, Any]): Configuration for loading Sonata weights.

        Returns:
            The loading report from `model.load_state_dict`.
        """
        if not load_pretrained_weights:
            logger.info("Skipping loading pretrained Sonata weights.")
            return target_module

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

        # Get the state_dict of the model we want to load into
        model_state_dict = target_module.state_dict()

        # Define the keys that might need adaptation. We specify the dimension to slice.
        # For a Linear layer (out_features, in_features), dim 1 is the input features.
        common_keys = set(cut_layers.keys()).intersection(set(exclude_layers))
        if len(common_keys) > 0:
            raise ValueError(
                "Some layers in 'cut_layers' are also in 'exclude_layers'. "
                "Please ensure these lists are mutually exclusive."
            )
        logger.info(f"{cut_layers=}, {exclude_layers=}")

        # --- 1. Handle excluded layers ---
        # Remove any layers from the pretrained dict that are meant to be excluded.
        for key in exclude_layers:
            if key not in pretrained_state_dict:
                logger.warning(
                    f"Skipping exclude for '{key}': not found in both pretrained_state_dict."
                )
                continue
            pretrained_state_dict[key] = model_state_dict[key]
            logger.info(f"Excluded layer '{key}' from weight loading.")

        # --- 2. Handle layers that need cutting/adapting ---
        # `cut_layers` is a dict mapping a layer key to a list of dimensions to slice.
        for key, dims_to_slice in cut_layers.items():
            if key not in pretrained_state_dict or key not in model_state_dict:
                logger.warning(
                    f"Skipping adaptation for '{key}': not found in both state_dicts."
                )
                continue

            original_weight = pretrained_state_dict[key]
            target_weight = model_state_dict[key]

            if original_weight.shape == target_weight.shape:
                logger.warning(f"Skipping adaptation for '{key}': shapes match.")
                continue  # No adaptation needed if shapes already match

            # Build a slicer tuple to handle multi-dimensional slicing
            slicer = [slice(None)] * original_weight.dim()
            for dim in dims_to_slice:
                if dim >= original_weight.dim():
                    raise ValueError(
                        f"Dimension {dim} is out of bounds for tensor '{key}' "
                        f"with shape {original_weight.shape}."
                    )
                # Determine the size of the overlapping region for the current dimension
                min_size = min(original_weight.shape[dim], target_weight.shape[dim])
                slicer[dim] = slice(None, min_size)

            slicer = tuple(slicer)

            # Create a new weight tensor with the target model's shape
            new_weight = target_weight.clone()
            # Copy the overlapping weights from the pre-trained tensor
            new_weight[slicer] = original_weight[slicer]

            # Replace the mismatched weight in the state_dict
            pretrained_state_dict[key] = new_weight
            logger.info(
                f"Adapted '{key}': from {original_weight.shape} to {target_weight.shape}."
            )

        # Load the modified state_dict into the model
        target_module.load_state_dict(pretrained_state_dict, strict=True)
        logger.info(f"Finished loading Sonata weights from {load_name}.")
        return target_module

    def _set_hierarchical_module_names(self):
        # For easier debugging or detailed logging if needed
        if self.hierarchical_module_names_added:
            return
        for name, module in self.named_modules():
            if (
                not hasattr(module, "hierarchical_name")
                or module.hierarchical_name is None
            ):
                module.hierarchical_name = name
        self.hierarchical_module_names_added = True

    @override
    def on_before_optimizer_step(self, optimizer) -> None:
        """Update scheduled parameters at the start of each training batch."""

        if hasattr(self, "teacher_temp_scheduler"):
            self.teacher_temp = self.teacher_temp_scheduler.step()
        if hasattr(self, "momentum_scheduler"):
            self.momentum = self.momentum_scheduler.step()

        scheduler_value_dict = self.trainer.datamodule.step_schedulers()
        scheduler_log_dict = flatten_dict(
            d=scheduler_value_dict,
            parent_key="params",
            sep="/",
        )

        self.log_dict(
            {
                "params/teacher_temp": self.teacher_temp,
                "params/momentum": self.momentum,
                **scheduler_log_dict,
            },
            on_step=True,
            on_epoch=False,
            prog_bar=False,
            logger=True,
            sync_dist=False,
        )

    def get_global_mask_params(
        self, dataset_name: str, status: Literal["current", "final"]
    ) -> float:
        """Get the current global mask params for a specific dataset.

        Args:
            dataset_name (str): The name of the dataset.
            status (Literal["current", "final"]): Whether to get the current or final mask params.

        Returns:
            float: The current mask params for the specified dataset.
        """
        if status == "current":
            scheduler_values = self.trainer.datamodule.get_scheduler_values()
        elif status == "final":
            scheduler_values = self.trainer.datamodule.get_final_scheduler_values()
        else:
            raise ValueError(
                f"Invalid status '{status}'. Expected 'current' or 'final'."
            )

        if dataset_name in scheduler_values:
            ds_sched_values = scheduler_values[dataset_name]
            global_mask_size = ds_sched_values["global"]["mask"]["size"]
            global_mask_ratio = ds_sched_values["global"]["mask"]["ratio"]
            global_mask_jitter = ds_sched_values["global"]["mask"]["jitter"]
        else:
            raise KeyError(f"Dataset '{dataset_name}' not found in scheduler values.")

        return {
            "global_mask_size": global_mask_size,
            "global_mask_ratio": global_mask_ratio,
            "global_mask_jitter": global_mask_jitter,
        }

    @override
    def on_before_zero_grad(self, optimizer) -> None:
        """EMA update for the teacher model."""
        if not self.enable_ema:
            return

        with torch.no_grad():
            m = self.momentum
            # This can be slow if not using foreach ops. Ensure torch version is compatible.
            # PyTorch 1.9+ should have _foreach_ops. For older, a loop is needed.
            student_param_list = list(self.student.parameters())
            teacher_param_list = list(self.teacher.parameters())
            torch._foreach_mul_(teacher_param_list, m)
            torch._foreach_add_(teacher_param_list, student_param_list, alpha=1 - m)

    # --- Helper methods ported from Sonata ---
    def generate_mask(
        self, coord: Tensor, offset: Tensor, mask_size: float, mask_ratio: float
    ) -> tuple[Tensor, Tensor]:
        """Randomly generates a binary mask that selects a portion of the input points
        to be masked out for the student model.

        Args:
            coord (Tensor): Point coordinates, shape=(batch, num_points, 3)
            offset (Tensor): Indicates the start and end of each point cloud within
            a batch.

        Returns:
            tuple[Tensor, Tensor]:
                point_mask: Binary mask indicating masked points, shape=(batch, num_points).
                point_cluster: Integer tensor indicating the patch ID for each point (not
                    directly used in the loss but generated as part of the process).
        """
        # transforms the offset into a batch index
        batch = offset2batch(offset)

        # Grid patching, i.e. divide point clouds into patches
        # find the minimum coordinate for each point cloud in the batch
        min_coord = torch_scatter.segment_coo(coord, batch, reduce="min")
        # assigns each point to a voxel / "patch" in a 3D grid
        grid_coord = ((coord - min_coord[batch]) / mask_size).int()
        # prepends the patch index to each point
        grid_coord = torch.cat([batch.unsqueeze(-1), grid_coord], dim=-1)

        # Patch selection
        # identify unique patches and assign it an integer ID to indicate it
        unique_patches, point_cluster, _ = torch.unique(
            grid_coord, dim=0, sorted=True, return_inverse=True, return_counts=True
        )
        num_patches = unique_patches.shape[0]
        # calculates how many patches to be masked based on the ratio
        num_mask_patches = int(num_patches * mask_ratio)
        # randomly select patches and generate the mask based on whether the respective
        # patch is to be masked
        patch_indices = torch.randperm(num_patches, device=coord.device)
        mask_patch_indices = patch_indices[:num_mask_patches]
        point_mask = torch.isin(point_cluster, mask_patch_indices)
        return point_mask, point_cluster

    @torch.no_grad()
    def match_neighbour(
        self,
        view1_coord: Tensor,  # Query points
        view1_offset: Tensor,
        view2_coord: Tensor,  # Source points
        view2_offset: Tensor,
    ) -> Tensor:
        """Find correspondences between points in two different views of point clouds
        (e.g., student's augmented view vs. teacher's original view, or student's local
        crop vs. teacher's global view). It aims to identify which point in view1
        corresponds to which point in view2.

        Args:
            view1_coord (Tensor): Point coordinates of view 1.
            view1_offset (Tensor): Point cloud offsets of view 1.
            view2_coord (Tensor): Point coordinates of view 2.
            view2_offset (Tensor): Point cloud offsets of view 2.

        Returns:
            Tensor: Tensor of shape (num_valid_matches, 2) containing pairs of indices
            for corresponding points between view1 and view2.
        """
        if view1_offset.shape != view2_offset.shape:
            raise ValueError(
                "view1_offset and view2_offset must have the same shape, "
                f"got {view1_offset.shape} and {view2_offset.shape}."
            )

        if view1_coord.shape[0] == 0 or view2_coord.shape[0] == 0:
            return torch.empty((0, 2), dtype=torch.long, device=view1_coord.device)

        # Find the single nearest neighbor of each point in view1 from view2
        # index2 are indices into view2_coord, distance is distance of query points to their NN in view2
        index2, distance = pointops.knn_query(
            1,  # self.match_cfg.max_k,  # k=1 typically, i.e. choose closest match
            view2_coord.float(),  # Source points (database)
            view2_offset.int(),
            view1_coord.float(),  # Query points
            view1_offset.int(),
        )

        # Indices for view1_coord
        index1 = torch.arange(
            view1_coord.shape[0], device=index2.device, dtype=torch.long
        ).unsqueeze(-1)

        # Create pairs [index_in_view1, index_in_view2]
        # Filter pairs where distance is too large
        valid_match_mask = distance.squeeze(-1) < self.match_cfg.max_r
        index = torch.cat([index1, index2], dim=-1)[valid_match_mask]
        return index

    @staticmethod
    def _attributes_to_roll(point: Point) -> set[str]:
        # We roll all attributes that are per-point and have the same number of points
        # as point.coor. This includes .feat, .mask_head_feat, .unmask_head_feat, etc.
        total_num_points = point.coord.shape[0]
        attributes = set()
        for key, value in point.items():
            if (
                isinstance(value, torch.Tensor)
                and value.ndim >= 1
                and value.shape[0] == total_num_points
                and key != "batch"
            ):
                attributes.add(key)
        return attributes

    @torch.no_grad()
    def roll_point(self, point: Point) -> Point:
        """
        Rolls global views. E.g., for 2 global views per item [pcA1, pcA2, pcB1, pcB2],
        it becomes [pcA2, pcA1, pcB2, pcB1].
        Only supports num_global_view == 2 as per original assertion.
        """
        # We don't really need more than two, since the goal is just to learn consistency
        n_global = self.num_global_view
        if n_global != 2:  # Enforce this, as logic is specific to n_global=2
            raise ValueError(
                "roll_point current implementation strictly requires num_global_view == 2."
            )

        # Essentially what we do is the following, first we get a set of pcds like
        # [pcA1 ~ pcA2 ~ pcB1 ~ pcB2], where A/B are different point clouds and 1/2 are
        # different augmentations of the same point cloud, and ~ is concatenation.
        # (1) we unbatch it into a list of point clouds [pcA1, pcA2, pcB1, pcB2]
        # (2) we get all views of a given point cloud, so split into [pcA1, pcA2], [pcB1, pcB2]
        # (3) reverse each and (4) concatenate back, so in total it goes
        # [pcA1 ~ pcA2 ~ pcB1 ~ pcB2]
        #   -(1)-> [pcA1, pcA2, pcB1, pcB2]
        #   -(2)-> [[pcA1, pcA2], [pcB1, pcB2]]
        #   -(3)-> [[pcA2, pcA1], [pcB2, pcB1]]
        #   -(4)-> [pcA2 ~ pcA1 ~ pcB2 ~ pcB1]

        # Calculate number of original items in the batch
        # i.e. the number of point clouds before augmentation
        num_orig_pcds = len(point.offset) // n_global
        attributes_to_roll = self._attributes_to_roll(point)

        # --- Calculate rolled indices ONCE for per-point tensors ---
        # Split tensor by original batch items (each item having n_global views)
        # offset2bincount gives number of points per view in the concatenated batch,
        # so goes from cumulative offset ([50, 100, 150, 200]) to per-pcd ([50, 50, 50, 50])
        # this is the unbatching in (1)
        total_num_points = point.coord.shape[0]
        indices = torch.arange(total_num_points, device=point.coord.device)
        indices_split_by_view = indices.split(offset2bincount(point.offset).tolist())

        rolled_indices = []
        for pcd_idx in range(num_orig_pcds):
            # Get the sequence of n_global views for this original item
            # step (2)
            item_indices = indices_split_by_view[
                n_global * pcd_idx : n_global * (pcd_idx + 1)
            ]
            # Reverse this sequence of views
            # step (3)
            rolled_indices.extend(item_indices[::-1])

        # step (4)
        rolled_indices = torch.cat(rolled_indices, dim=0)

        # for the batch and offset parts of the comments well work with an example, so
        # num points: pcA1 - 3, pcA2 - 2, pcB1 - 4, pcB2 - 1
        # original offset is thus [3, 5, 9, 10]
        data_dict = {}
        for key, value in point.items():
            if key in attributes_to_roll:
                rolled_value = value[rolled_indices]
                data_dict[key] = rolled_value

            elif key == "batch":
                # Batch indices need to be re-assigned sequentially
                # This logic assumes the rolled views are still grouped by original item, then by rolled view order
                # So, batch indices just need to be re-created for the new concatenated tensor
                # The `offset2bincount` for the *original* point.offset is used to get lengths.
                # given the example, our original batch was [0, 0, 0, 1, 1, 2, 2, 2, 2, 3]
                original_view_lengths = offset2bincount(point.offset).tolist()
                # original_view_lengths = [3, 2, 4, 1]
                rolled_view_lengths = []
                for pcd_idx in range(num_orig_pcds):
                    item_view_lengths = original_view_lengths[
                        n_global * pcd_idx : n_global * (pcd_idx + 1)
                    ]
                    rolled_view_lengths.extend(item_view_lengths[::-1])
                # rolled_view_lengths = [2, 3, 1, 4]

                new_batch_indices = []
                for i, length in enumerate(rolled_view_lengths):
                    new_batch_indices.append(
                        torch.full(
                            (length,), i, device=point.feat.device, dtype=torch.long
                        )
                    )
                # new_batch_indices = [0, 0, 1, 1, 1, 2, 3, 3, 3, 3]
                data_dict[key] = torch.cat(new_batch_indices, dim=0)

            elif key == "offset":
                # Offset needs to be recomputed for the new rolled order
                # given the example, our original offset was [3, 5, 9, 10]
                original_view_lengths = offset2bincount(point.offset).tolist()
                # original_view_lengths = [3, 2, 4, 1]
                rolled_view_lengths_list = []
                for pcd_idx in range(num_orig_pcds):
                    item_view_lengths = original_view_lengths[
                        n_global * pcd_idx : n_global * (pcd_idx + 1)
                    ]
                    rolled_view_lengths_list.extend(item_view_lengths[::-1])
                # rolled_view_lengths_list = [2, 3, 1, 4]
                rolled_offset = bincount2offset(
                    torch.tensor(rolled_view_lengths_list, device=point.feat.device)
                )
                # rolled_offset = [2, 5, 6, 10]
                data_dict[key] = rolled_offset
            else:  # Other keys are copied
                data_dict[key] = point[key]
        return Point(data_dict)

    def up_cast(self, point: Point, upcast_level: int | str | None = None) -> Point:
        """Up-casts features by concatenating with parent features from coarser levels."""
        # Determine the effective upcast level for the loop
        if upcast_level is None:
            effective_upcast_level = self.default_upcast_level
        elif upcast_level == "max":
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
        """
        Computes the composed inverse mapping from the root of the hierarchy
        down to the *original* child level of the given point.
        """
        current_point = point
        inverses = []

        # We need to know the original number of points on this level
        # to create an identity map if this is the root.
        # We get this *before* we start popping keys.
        original_point_count = -1
        if current_point.get("feat") is not None:
            original_point_count = current_point["feat"].shape[0]
            device = current_point["feat"].device
        elif current_point.get("coord") is not None:
            original_point_count = current_point["coord"].shape[0]
            device = current_point["coord"].device
        else:
            device = torch.device("cpu")  # Fallback

        # Loop until we hit the root (which has no parent)
        # This loop MUST use dictionary-safe accessors
        while True:
            if (
                "pooling_parent" not in current_point.keys()
                or current_point.get("pooling_parent") is None
                or "pooling_inverse" not in current_point.keys()
                or current_point.get("pooling_inverse") is None
            ):
                # We've hit the root node, stop climbing.
                break

            parent = current_point.pop("pooling_parent")
            inverse = current_point.pop("pooling_inverse")
            inverses.append(inverse)
            current_point = parent

        # --- Handle Loop Results ---

        # Case 1: The loop never ran.
        # This means the initial 'point' was the root node (from up_cast("max")).
        # The inverse map for the root is an identity map.
        if not inverses:
            if original_point_count != -1:
                return torch.arange(
                    original_point_count, device=device, dtype=torch.long
                )
            else:
                logger.warning(
                    "Cannot compute identity inverse for root node: 'feat' or 'coord' missing."
                )
                return torch.tensor([], dtype=torch.long, device=device)

        # Case 2: The loop ran. Compose the inverses.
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

    def _calculate_similarity_loss(
        self,
        student_pred_sim: Tensor,  # (All_student_points, K)
        student_origin_coord: Tensor,
        student_offset: Tensor,
        teacher_pred_sim: Tensor,  # (All_teacher_points, K)
        teacher_origin_coord: Tensor,
        teacher_offset: Tensor,
        sinkhorn_knopp: SinkhornKnopp,
        loss_type: Literal["cross_entropy", "cosine_similarity"],
        student_local_views: int | None = None,
    ) -> tuple[
        Tensor, Tensor | None, Tensor | None
    ]:  # Returns: loss, student_sim_matched, sk_targets_matched
        """
        Calculates the core cross-entropy loss and returns elements for NMI calculation.
        Args:
            student_pred_sim (Tensor):  The predicted prototypes from the student, shape=(N, #prototypes).
            student_processed_point (Point): The processed student point cloud.
            teacher_pred_sim (Tensor): The predicted prototypes from the teacher, shape=(M, #prototypes).
            teacher_processed_point (Point): The processed teacher point cloud.
            student_local_views (int |None): The number of local views (if in unmask loss). Defaults to None.

        Returns:
            Tensor: The final batch-averaged loss.
            Tensor | None: Student's similarity scores for matched points (num_matched, K), or None if no matches.
            Tensor | None: Teacher's Sinkhorn-Knopp assignments for matched points (num_matched, K), or None if no matches.
        """
        # this is exclusively for the match_neighbour() function
        # for that we pretend as if each local view of one point cloud is one point cloud
        # ie by only using the respective last offset per point cloud, we aggregate
        # the local views over that specific point cloud
        # this is just so the function functions as intended
        if student_local_views is None:
            student_offset = student_offset
        else:
            student_offset = student_offset[
                student_local_views - 1 :: student_local_views
            ]

        # match each point from the student view to it corresponding point in the global view
        match_idx = self.match_neighbour(
            view1_coord=student_origin_coord,
            view1_offset=student_offset,
            view2_coord=teacher_origin_coord,
            view2_offset=teacher_offset,
        )

        # Get the local number of matches
        num_matches = match_idx.shape[0]
        world_size = self._get_world_size()

        # If in distributed training, update num_matches to the global total
        if self.training and world_size > 1:
            if dist.is_available() and dist.is_initialized():
                num_matches_tensor = torch.tensor(num_matches, device=self.device)
                dist.all_reduce(num_matches_tensor, op=dist.ReduceOp.SUM)
                num_matches = num_matches_tensor.item()

        # Perform a single check. This works for both single-GPU and distributed cases.
        if num_matches == 0:
            # Return 0 loss and None for similarities/targets if no matches are found
            # either locally (single GPU) or globally (multi-GPU).
            student_feat_length = student_pred_sim.shape[1]
            teacher_feat_length = teacher_pred_sim.shape[1]
            dummy_loss = student_pred_sim.sum() * 0.0 + teacher_pred_sim.sum() * 0.0
            return (
                dummy_loss,
                torch.zeros(
                    (1, student_feat_length),
                    device=student_pred_sim.device,
                    dtype=student_pred_sim.dtype,
                ),
                torch.zeros(
                    (1, teacher_feat_length),
                    device=teacher_pred_sim.device,
                    dtype=teacher_pred_sim.dtype,
                ),
            )

        # Get student predictions for matched points
        # (num_matched, K)
        student_sim_for_matched_points = student_pred_sim[match_idx[:, 0]]

        # Get teacher features for matched points and apply Sinkhorn-Knopp
        # (num_matched, K)
        teacher_feat_for_matched_points = teacher_pred_sim[match_idx[:, 1]]
        # (num_matched, K)
        with torch.no_grad():
            # teacher feat are already no grad
            sk_targets_for_matched_points = sinkhorn_knopp(
                teacher_feat_for_matched_points,
                self.teacher_temp,
            )

        # This case happens if there are no matches on the local GPU, but there are matches
        # on other GPUs in distributed training.
        if match_idx.shape[0] == 0:
            # Create a dummy dependency
            dummy_loss = student_pred_sim.sum() * 0.0 + teacher_pred_sim.sum() * 0.0
            # You might need to return dummy empty tensors for the NMI calculation too
            student_feat_length = student_pred_sim.shape[1]
            teacher_feat_length = teacher_pred_sim.shape[1]
            return (
                dummy_loss,
                torch.zeros(
                    (1, student_feat_length),
                    device=student_pred_sim.device,
                    dtype=student_pred_sim.dtype,
                ),
                torch.zeros(
                    (1, teacher_feat_length),
                    device=teacher_pred_sim.device,
                    dtype=teacher_pred_sim.dtype,
                ),
            )

        # --- Compute Loss ---
        if loss_type == "cross_entropy":
            student_log_probs = F.log_softmax(
                student_sim_for_matched_points / self.student_temp, dim=-1
            )
            loss_per_point = -torch.sum(
                sk_targets_for_matched_points * student_log_probs, dim=-1
            )
        elif loss_type == "l1":
            # L1 Loss (Mean Absolute Error)
            # This calculates the sum of absolute differences between the two feature vectors.
            loss_per_point = torch.sum(
                torch.abs(
                    student_sim_for_matched_points - sk_targets_for_matched_points
                ),
                dim=-1,
            )
        elif loss_type == "l2":
            # L2 Loss (Mean Squared Error)
            # This calculates the sum of squared differences between the two feature vectors.
            loss_per_point = torch.sum(
                (student_sim_for_matched_points - sk_targets_for_matched_points) ** 2,
                dim=-1,
            )
        elif loss_type == "cosine_similarity":
            # L2 distance between L2-normalized vectors.
            # This is mathematically equivalent to minimizing (1 - cosine_similarity).
            # 1. L2-normalize the student features
            student_features_norm = F.normalize(
                student_sim_for_matched_points, p=2, dim=-1
            )
            # 2. L2-normalize the teacher features
            teacher_features_norm = F.normalize(
                sk_targets_for_matched_points, p=2, dim=-1
            )
            # 3. Calculate the L2 distance (Euclidean distance) per point
            loss_per_point = torch.linalg.vector_norm(
                student_features_norm - teacher_features_norm, ord=2, dim=-1
            )

        student_batch = offset2batch(student_offset)
        batch_indices_for_loss_aggregation = student_batch[match_idx[:, 0]]
        loss_per_batch_item = torch_scatter.segment_coo(
            loss_per_point,
            index=batch_indices_for_loss_aggregation,
            reduce="mean",
        )
        final_batch_averaged_loss = loss_per_batch_item.mean()

        return (
            final_batch_averaged_loss,
            student_sim_for_matched_points,
            sk_targets_for_matched_points,
        )

    def forward_teacher_head(
        self, teacher_global_point_processed: Point, head_model: nn.Module
    ) -> Point:
        """Forward pass through the teacher's heads to generate targets.
        Depending on whether we use a unified teacher head and which losses are active,
        the appropriate head(s) are used.

        Args:
            teacher_global_point_processed (Point): The processed global point cloud from the teacher.

        Raises:
            MisconfigurationException: If no active teacher head is found based on loss weights.

        Returns:
            Point: The processed global point cloud from the teacher with head features added.
                - Mask head features in .mask_head_feat
                - Roll head features in .roll_mask_head_feat
                - Unmask head features in .unmask_head_feat
                - Global sparsity head features in .global_sparsity_head_feat
                - Roll global sparsity head features in .roll_global_sparsity_head_feat
                For the unified strategy, we utilize the heads based on priority:
                mask_head > unmask_head > global_sparsity_head (the rest are essentially decoys).
        """

        teacher_features = teacher_global_point_processed.feat

        if self.unified_teacher_head:
            # --- Unified head: single head for all losses ---
            # Priority based on mask_head > unmask_head > global_sparsity_head
            if self.has_mask_loss or self.has_roll_mask_loss:
                # Implies mask_weight or roll_mask_weight > 0
                teacher_prototype_sim = head_model.mask_head(teacher_features)
            elif self.has_unmask_loss:
                # Implies only unmask_weight > 0
                teacher_prototype_sim = head_model.unmask_head(teacher_features)
            elif self.has_global_sparsity_loss or self.has_roll_global_sparsity_loss:
                # Implies only global_sparsity_weight > 0
                teacher_prototype_sim = head_model.global_sparsity_head(
                    teacher_features
                )
            else:
                # This should not be reached due to assertions in __init__
                raise MisconfigurationException(
                    "No active teacher head found based on loss weights."
                )

            teacher_global_point_processed.mask_head_feat = teacher_prototype_sim
            teacher_global_point_processed.roll_mask_head_feat = teacher_prototype_sim
            teacher_global_point_processed.unmask_head_feat = teacher_prototype_sim
            teacher_global_point_processed.global_sparsity_head_feat = (
                teacher_prototype_sim
            )
            teacher_global_point_processed.roll_global_sparsity_head_feat = (
                teacher_prototype_sim
            )
        else:
            # --- Separate heads: individual heads for each loss ---
            if self.has_mask_loss or self.has_roll_mask_loss:
                teacher_prototype_sim = head_model.mask_head(teacher_features)
                teacher_global_point_processed.mask_head_feat = teacher_prototype_sim
                teacher_global_point_processed.roll_mask_head_feat = (
                    teacher_prototype_sim
                )
            if self.has_unmask_loss:
                teacher_prototype_sim = head_model.unmask_head(teacher_features)
                teacher_global_point_processed.unmask_head_feat = teacher_prototype_sim
            if self.has_global_sparsity_loss or self.has_roll_global_sparsity_loss:
                teacher_prototype_sim = head_model.global_sparsity_head(
                    teacher_features
                )
                teacher_global_point_processed.global_sparsity_head_feat = (
                    teacher_prototype_sim
                )
                teacher_global_point_processed.roll_global_sparsity_head_feat = (
                    teacher_prototype_sim
                )

        return teacher_global_point_processed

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

        # --- 1. Map Probabilities  ---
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
    ) -> torch.Tensor:
        heads = self.segmentation_heads[dataset_name][str(upcast_level)]
        seg_metrics = self.metrics[f"{split}_"]["segmentation"][dataset_name][
            str(upcast_level)
        ]
        # Training values should be logged on step, validation on epoch
        # Run sync_dist only for epoch-level logging to reduce overhead
        on_step_flag = split == "train"
        sync_dist_flag = not on_step_flag

        # --- 1a. Get Model Outputs ---
        logits = heads[head_type](features_for_matching)

        # --- 1b. Check for Valid Labels ---
        # If this rank has no valid labels, return a dummy zero loss.
        if not (segment_for_matching != -1).any():
            # Return 0.0 * logits.sum() so gradients can flow (as zeros)
            # without breaking the graph connection.
            return logits.sum() * 0.0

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
            class_def_seg_metrics["mIoU"](mapped_probs, mapped_labels)
            class_def_seg_metrics["precision_macro"](mapped_probs, mapped_labels)
            class_def_seg_metrics["recall_macro"](mapped_probs, mapped_labels)
            class_def_seg_metrics["f1_macro"](mapped_probs, mapped_labels)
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
                    f"{split}/seg/{dataset_name}/{upcast_level}/{class_def_name}/{head_type}/precision_macro": class_def_seg_metrics[
                        "precision_macro"
                    ],
                    f"{split}/seg/{dataset_name}/{upcast_level}/{class_def_name}/{head_type}/recall_macro": class_def_seg_metrics[
                        "recall_macro"
                    ],
                    f"{split}/seg/{dataset_name}/{upcast_level}/{class_def_name}/{head_type}/f1_macro": class_def_seg_metrics[
                        "f1_macro"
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
    ) -> torch.Tensor | None:
        seg_cfg = self.segmentation_heads_cfg
        # If the linear head is disabled, skip computation
        if not seg_cfg.enable_linear:
            return None

        # Upcast teacher features to max level
        with torch.no_grad():
            upcast_teacher_point = self.up_cast(
                teacher_point.detach().deepcopy(), upcast_level="max"
            )
            teacher_inverse = self._compute_inverse(upcast_teacher_point)
            teacher_feat = upcast_teacher_point.feat[teacher_inverse]

        seg_loss = torch.tensor(0.0, device=self.device)
        segment_for_matching = segment
        features_for_matching = teacher_feat.detach()
        # --- Linear Head ---
        if seg_cfg.enable_linear:
            linear_seg_loss = self._compute_segmentation_metrics(
                features_for_matching=features_for_matching,
                segment_for_matching=segment_for_matching,
                origin_coord=origin_coord,
                offset=offset,
                split=split,
                batch_size=batch_size,
                dataset_name=dataset_name,
                upcast_level="max",
                head_type="linear",
            )
            seg_loss += linear_seg_loss

        return seg_loss

    def _update_and_log_step_metrics(
        self,
        split: str,
        loss_name: str,
        modality_name: str,
        dataset_name: str,
        loss_val: Tensor,
        student_sim: Tensor | None,
        teacher_targets: Tensor | None,
        batch_size: int,
    ):
        """
        A centralized helper to update and log metrics from the nested metric dictionary.
        Logs per-step for training and per-epoch for validation.
        """

        # Determine logging cadence based on the split
        on_step_flag = True if split == "train" else False
        sync_dist_flag = not on_step_flag
        metric_group = self.metrics[f"{split}_"][loss_name][modality_name]

        # Update and log loss metrics
        metric_group[dataset_name]["loss"](loss_val.detach())
        metric_group["total"]["loss"](loss_val.detach())
        self.log_dict(
            {
                f"{split}/{loss_name}/{modality_name}/{dataset_name}/loss": metric_group[
                    dataset_name
                ][
                    "loss"
                ],
                f"{split}/{loss_name}/{modality_name}/total/loss": metric_group[
                    "total"
                ]["loss"],
            },
            on_step=on_step_flag,
            on_epoch=True,
            sync_dist=sync_dist_flag,
            batch_size=batch_size,
        )

        # --- Update NMI Metrics (per-dataset and total) ---
        if (
            student_sim is not None
            and teacher_targets is not None
            and student_sim.shape[0] > 0
        ):
            student_assign = torch.argmax(student_sim, dim=-1).detach()
            teacher_assign = torch.argmax(teacher_targets, dim=-1).detach()

            # Update nmi metrics
            metric_group[dataset_name]["nmi"](student_assign, teacher_assign)
            dataset_nmi = metric_group[dataset_name]["nmi"]
            metric_group["total"]["nmi"](student_assign, teacher_assign)
            total_nmi = metric_group["total"]["nmi"]

            # --- Entropy Calculation ---
            # Student entropy is calculated from softmax of its logits
            # Teacher entropy is calculated from its targets (which are already probabilities)
            student_probs = F.softmax(student_sim / self.student_temp, dim=-1).detach()
            teacher_probs = teacher_targets.detach()

            student_entropy_step = metric_group[dataset_name]["student_entropy"](
                student_probs
            )
            metric_group["total"]["student_entropy"](student_probs)
            teacher_entropy_step = metric_group[dataset_name]["teacher_entropy"](
                teacher_probs
            )
            metric_group["total"]["teacher_entropy"](teacher_probs)

            if split == "train":
                if dataset_nmi.score_ready:
                    dataset_nmi_score = dataset_nmi.get_score()
                    self.log(
                        f"{split}/{loss_name}/{modality_name}/{dataset_name}/nmi",
                        dataset_nmi_score,
                        on_step=True,
                        on_epoch=True,
                        sync_dist=sync_dist_flag,
                        batch_size=batch_size,
                    )

                if total_nmi.score_ready:
                    total_nmi_score = total_nmi.get_score()
                    self.log(
                        f"{split}/{loss_name}/{modality_name}/total/nmi",
                        total_nmi_score,
                        on_step=True,
                        on_epoch=True,
                        sync_dist=sync_dist_flag,
                        batch_size=batch_size,
                    )

                self.log_dict(
                    {
                        f"{split}/{loss_name}/{modality_name}/{dataset_name}/student_entropy": student_entropy_step,
                        f"{split}/{loss_name}/{modality_name}/{dataset_name}/teacher_entropy": teacher_entropy_step,
                    },
                    on_step=True,
                    on_epoch=True,
                    sync_dist=sync_dist_flag,
                    batch_size=batch_size,
                )
            else:
                self.log_dict(
                    {
                        f"{split}/{loss_name}/{modality_name}/{dataset_name}/nmi": dataset_nmi,
                        f"{split}/{loss_name}/{modality_name}/total/nmi": total_nmi,
                        f"{split}/{loss_name}/{modality_name}/{dataset_name}/student_entropy": metric_group[
                            dataset_name
                        ][
                            "student_entropy"
                        ],
                        f"{split}/{loss_name}/{modality_name}/total/student_entropy": metric_group[
                            "total"
                        ][
                            "student_entropy"
                        ],
                        f"{split}/{loss_name}/{modality_name}/{dataset_name}/teacher_entropy": metric_group[
                            dataset_name
                        ][
                            "teacher_entropy"
                        ],
                        f"{split}/{loss_name}/{modality_name}/total/teacher_entropy": metric_group[
                            "total"
                        ][
                            "teacher_entropy"
                        ],
                    },
                    on_step=False,
                    on_epoch=True,
                    sync_dist=sync_dist_flag,
                    batch_size=batch_size,
                )

    def _compute_branch(
        self,
        student_point: Point,
        teacher_point: Point,
        teacher_fd_point: Point | None,
        branch_name: str,
        split: str,
        dataset_name: str,
        batch_size: int,
        fd_loss_type: Literal["l1", "l2", "cosine_similarity"] | None,
        student_local_views: int | None = None,
    ) -> torch.Tensor:
        total_loss_val = torch.tensor(0.0, device=self.device)
        do_feature_distillation = self.do_feature_distillation and (
            teacher_fd_point is not None
        )

        teacher_pred_sim = teacher_point[f"{branch_name}_head_feat"]
        student_pred_sim = student_point[f"{branch_name}_head_feat"]
        uni_loss, uni_sim, uni_targets = self._calculate_similarity_loss(
            student_pred_sim=student_pred_sim,
            student_origin_coord=student_point.origin_coord,
            student_offset=student_point.offset,
            teacher_pred_sim=teacher_pred_sim,
            teacher_origin_coord=teacher_point.origin_coord,
            teacher_offset=teacher_point.offset,
            sinkhorn_knopp=self.sinkhorn_knopp[branch_name],
            loss_type="cross_entropy",
            student_local_views=student_local_views,
        )
        total_loss_val += uni_loss
        self._update_and_log_step_metrics(
            split=split,
            loss_name=branch_name,
            modality_name="uni",
            dataset_name=dataset_name,
            loss_val=uni_loss,
            student_sim=uni_sim,
            teacher_targets=uni_targets,
            batch_size=batch_size,
        )

        if do_feature_distillation:
            teacher_fd_sim = teacher_fd_point[f"{branch_name}_head_feat"]
            student_fd_sim = student_point[f"{branch_name}_fd_head_feat"]
            fd_loss, fd_sim, fd_targets = self._calculate_similarity_loss(
                student_pred_sim=student_fd_sim,
                student_origin_coord=student_point.origin_coord,
                student_offset=student_point.offset,
                teacher_pred_sim=teacher_fd_sim,
                teacher_origin_coord=teacher_fd_point.origin_coord,
                teacher_offset=teacher_fd_point.offset,
                sinkhorn_knopp=self.feature_2D_normalization[branch_name],
                loss_type=fd_loss_type,
                student_local_views=student_local_views,
            )
            total_loss_val += fd_loss

        return total_loss_val

    def _common_step(self, batch: dict[str, Any], batch_idx: int, split: str) -> Tensor:
        """
        A common step for both training and validation, containing the core logic.
        - For 'train', it uses the scheduled curriculum parameters.
        - For 'val', it uses the fixed 'base' curriculum parameters.
        """
        # Get dataset name from metadata
        batch_size = int(len(batch["global_offset"]) / self.num_global_view)
        if split == "train":
            self._local_samples_processed += batch_size
            self._local_batches_processed += 1
        elif split == "val":
            self._local_val_samples_processed += batch_size

        dataset_name = batch["metadata"].get("dataset_name", ["unknown"])[0]
        total_loss_val = torch.tensor(0.0, device=self.device)

        # --- Conditionally Set Curriculum Parameters ---
        if split == "train":
            mask_params = self.get_global_mask_params(dataset_name, status="current")
        else:  # 'val' or 'test'
            mask_params = self.get_global_mask_params(dataset_name, status="final")
        global_mask_size = mask_params["global_mask_size"]
        global_mask_ratio = mask_params["global_mask_ratio"]
        global_mask_jitter = mask_params["global_mask_jitter"]

        # --- Data Prep and Teacher Forward Pass ---
        # grid size is for voxelization, which is then used for
        # the space filling curves
        grid_size = get_grid_size_from_batch(batch)
        # the global unmasked point cloud (for the teacher)
        global_point = Point(
            feat=batch["global_feat"],
            coord=batch["global_coord"],
            origin_coord=batch["global_origin_coord"],
            offset=batch["global_offset"],
            grid_size=grid_size,
        )
        # the feature distillation point cloud (the pseudo teacher)
        if self.do_feature_distillation:
            global_point_features = batch["global_point_features"]
            fd_ignore_value = self.feature_distillation_cfg.ignore_value
            has_feature_mask = ~((global_point_features == fd_ignore_value).all(dim=-1))
            global_fd_feat = global_point_features[has_feature_mask]
            global_fd_feat = global_fd_feat.to(dtype=global_point_features.dtype)
            global_fd_coord = batch["global_coord"][has_feature_mask]
            global_fd_origin_coord = batch["global_origin_coord"][has_feature_mask]
            global_offset = batch["global_offset"]
            global_fd_batch = offset2batch(global_offset)[has_feature_mask]

            # Calculate Offset with 'minlength'
            # This forces the bincount to produce a count for every batch index up to
            # original_batch_size, even if some batches (including the last one) have 0 points.
            original_batch_size = global_offset.shape[0]
            # This is the same as batch2offset, just with a minlength
            counts = torch.bincount(global_fd_batch, minlength=original_batch_size)
            global_fd_offset = torch.cumsum(counts, dim=0).long()
            # Create the point for feature distillation
            global_fd_point = Point(
                feat=global_fd_feat,
                coord=global_fd_coord,
                origin_coord=global_fd_origin_coord,
                offset=global_fd_offset,
                grid_size=grid_size,
            )
        # compute the mask for the point cloud given the parameters (1D tensor)
        global_mask, _ = self.generate_mask(
            coord=global_point.coord,
            offset=global_point.offset,
            mask_size=global_mask_size,
            mask_ratio=global_mask_ratio,
        )
        # add jitter to the coordinates which features will be masked
        mask_global_coord = global_point.coord.clone().detach()
        if global_mask_jitter > 0:
            masked_points_indices = global_mask.nonzero(as_tuple=True)[0]
            if masked_points_indices.numel() > 0:
                jitter_values = torch.randn_like(
                    mask_global_coord[masked_points_indices]
                ).mul(global_mask_jitter)
                mask_global_coord[masked_points_indices] += torch.clip(
                    jitter_values,
                    min=-global_mask_jitter * 2,
                    max=global_mask_jitter * 2,
                )

        # --- Teacher Forward Pass ---
        with torch.no_grad():
            # forward and up-cast
            original_teacher_global_point_processed = self.teacher.backbone(
                global_point
            )
            teacher_global_point_processed = self.up_cast(
                original_teacher_global_point_processed.deepcopy()
            )

            teacher_global_point_processed = self.forward_teacher_head(
                teacher_global_point_processed=teacher_global_point_processed,
                head_model=self.teacher,
            )

        # roll the point if we need it at some point
        if self.has_roll_mask_loss or self.has_roll_global_sparsity_loss:
            teacher_global_point_rolled = self.roll_point(
                teacher_global_point_processed
            )

        if self.do_feature_distillation:
            global_fd_point_processed = self.forward_teacher_head(
                teacher_global_point_processed=global_fd_point,
                head_model=self.feature_2D_to_shared,
            )
            if self.has_roll_mask_loss or self.has_roll_global_sparsity_loss:
                global_fd_point_rolled = self.roll_point(global_fd_point_processed)

            fd_mode = self.feature_distillation_cfg.mode
            if fd_mode == "l1":
                fd_loss_type = "l1"
            elif fd_mode == "l2":
                fd_loss_type = "l2"
            elif fd_mode == "cos":
                fd_loss_type = "cosine_similarity"
        else:
            global_fd_point_processed = None
            if self.has_roll_mask_loss or self.has_roll_global_sparsity_loss:
                global_fd_point_rolled = None
            fd_loss_type = None

        # --- Student Forward and Loss Calculations ---
        # A. Mask Loss & Roll Mask Loss
        # These losses use the same student backbone pass and head prediction
        if self.has_mask_loss or self.has_roll_mask_loss:
            # set up the masked global point cloud
            mask_global_point = Point(
                feat=global_point.feat,
                coord=mask_global_coord,
                origin_coord=global_point.origin_coord,
                mask=global_mask,
                offset=global_point.offset,
                grid_size=grid_size,
            )
            # Forward the masked global point cloud through the student
            student_mask_global_point_processed = self.student.backbone(
                mask_global_point
            )
            student_mask_global_point_processed = self.up_cast(
                student_mask_global_point_processed
            )
            # save the features in mask_head_feat
            student_mask_global_point_processed.mask_head_feat = self.student.mask_head(
                student_mask_global_point_processed.feat
            )
            # save the fd features in mask_fd_head_feat
            if self.do_feature_distillation:
                student_fd_sim = self.feature_3D_to_shared["mask"](
                    student_mask_global_point_processed.feat
                )
                student_mask_global_point_processed.mask_fd_head_feat = student_fd_sim

            # compute the loss for the mask augmentation branch
            if self.has_mask_loss:
                mask_loss = self._compute_branch(
                    student_point=student_mask_global_point_processed,
                    teacher_point=teacher_global_point_processed,
                    teacher_fd_point=global_fd_point_processed,
                    branch_name="mask",
                    split=split,
                    dataset_name=dataset_name,
                    batch_size=batch_size,
                    fd_loss_type=fd_loss_type,
                )
                total_loss_val += self.loss_cfg.mask_weight * mask_loss

            # compute the loss for the roll mask augmentation branch
            # the only change here is that the target is the rolled teacher point
            if self.has_roll_mask_loss:
                # set the roll_mask_head_feat to be the mask_head_feat (the teachers are rolled, not the students)
                student_mask_global_point_processed.roll_mask_head_feat = (
                    student_mask_global_point_processed.mask_head_feat
                )
                if self.do_feature_distillation:
                    student_mask_global_point_processed.roll_mask_fd_head_feat = (
                        student_mask_global_point_processed.mask_fd_head_feat
                    )
                roll_mask_loss = self._compute_branch(
                    teacher_point=teacher_global_point_rolled,
                    student_point=student_mask_global_point_processed,
                    teacher_fd_point=global_fd_point_rolled,
                    branch_name="roll_mask",
                    split=split,
                    dataset_name=dataset_name,
                    batch_size=batch_size,
                    fd_loss_type=fd_loss_type,
                )
                total_loss_val += self.loss_cfg.roll_mask_weight * roll_mask_loss

        # B. Unmask Loss
        if self.has_unmask_loss:
            # create the local point for the student
            local_point = Point(
                feat=batch["local_feat"],
                coord=batch["local_coord"],
                origin_coord=batch["local_origin_coord"],
                offset=batch["local_offset"],
                grid_size=grid_size,
            )
            # forward pass the local point through the student
            student_local_point_processed = self.student.backbone(local_point)
            student_local_point_processed = self.up_cast(student_local_point_processed)
            # store the features in unmask_head_feat
            student_unmask_pred_sim = self.student.unmask_head(
                student_local_point_processed.feat
            )
            student_local_point_processed.unmask_head_feat = student_unmask_pred_sim
            # save the fd features in unmask_fd_head_feat
            if self.do_feature_distillation:
                student_fd_sim = self.feature_3D_to_shared["unmask"](
                    student_local_point_processed.feat
                )
                student_local_point_processed.unmask_fd_head_feat = student_fd_sim
            # the local loss is only compared to the first global view (called the principal view)
            principal_teacher_targets = self._get_principal_view_targets(
                teacher_global_point_processed
            )
            # we also get the principal view for the feature distillation if needed
            if self.do_feature_distillation:
                principal_teacher_fd_targets = self._get_principal_view_targets(
                    global_fd_point_processed
                )
            else:
                principal_teacher_fd_targets = None

            # compute the unmask loss
            # the target is the principal view of the teacher
            unmask_loss = self._compute_branch(
                student_point=student_local_point_processed,
                teacher_point=principal_teacher_targets,
                teacher_fd_point=principal_teacher_fd_targets,
                branch_name="unmask",
                split=split,
                dataset_name=dataset_name,
                batch_size=batch_size,
                fd_loss_type=fd_loss_type,
                student_local_views=self.num_local_view,
            )
            total_loss_val += self.loss_cfg.unmask_weight * unmask_loss

        # C. Global Sparsity Loss
        if self.has_global_sparsity_loss or self.has_roll_global_sparsity_loss:
            # create a sparse global point for the student
            sparsity_mask = batch["global_sparsity_mask"]
            sparse_global_feat = batch["global_feat"][sparsity_mask]
            sparse_global_coord = batch["global_coord"][sparsity_mask]
            sparse_global_origin_coord = batch["global_origin_coord"][sparsity_mask]
            sparse_global_batch = offset2batch(batch["global_offset"])[sparsity_mask]
            sparse_global_offset = batch2offset(sparse_global_batch)
            sparse_global_point = Point(
                feat=sparse_global_feat,
                coord=sparse_global_coord,
                origin_coord=sparse_global_origin_coord,
                offset=sparse_global_offset,
                grid_size=grid_size,
            )
            # pass the sparse global point through the student
            student_sparse_global_point_processed = self.student.backbone(
                sparse_global_point
            )
            student_sparse_global_point_processed = self.up_cast(
                student_sparse_global_point_processed
            )
            # store the features in global_sparsity_head_feat
            student_sparse_global_pred_sim = self.student.global_sparsity_head(
                student_sparse_global_point_processed.feat
            )
            student_sparse_global_point_processed.global_sparsity_head_feat = (
                student_sparse_global_pred_sim
            )
            # save the fd features in global_sparsity_fd_head_feat
            if self.do_feature_distillation:
                student_fd_sim = self.feature_3D_to_shared["global_sparsity"](
                    student_sparse_global_point_processed.feat
                )
                student_sparse_global_point_processed.global_sparsity_fd_head_feat = (
                    student_fd_sim
                )

            if self.has_global_sparsity_loss:
                global_sparsity_loss = self._compute_branch(
                    student_point=student_sparse_global_point_processed,
                    teacher_point=teacher_global_point_processed,
                    teacher_fd_point=global_fd_point_processed,
                    branch_name="global_sparsity",
                    split=split,
                    dataset_name=dataset_name,
                    batch_size=batch_size,
                    fd_loss_type=fd_loss_type,
                )
                total_loss_val += (
                    self.loss_cfg.global_sparsity_weight * global_sparsity_loss
                )

            if self.has_roll_global_sparsity_loss:
                # set the roll_global_sparsity_head_feat to be the global_sparsity_head_feat
                # (the teachers are rolled, not the students)
                student_sparse_global_point_processed.roll_global_sparsity_head_feat = (
                    student_sparse_global_point_processed.global_sparsity_head_feat
                )
                if self.do_feature_distillation:
                    student_sparse_global_point_processed.roll_global_sparsity_fd_head_feat = (
                        student_sparse_global_point_processed.global_sparsity_fd_head_feat
                    )
                # the same as the global sparsity loss but with the rolled teacher point
                roll_global_sparsity_loss = self._compute_branch(
                    student_point=student_sparse_global_point_processed,
                    teacher_point=teacher_global_point_rolled,
                    teacher_fd_point=global_fd_point_rolled,
                    branch_name="roll_global_sparsity",
                    split=split,
                    dataset_name=dataset_name,
                    batch_size=batch_size,
                    fd_loss_type=fd_loss_type,
                )
                total_loss_val += (
                    self.loss_cfg.roll_global_sparsity_weight
                    * roll_global_sparsity_loss
                )

        # --- Segmentation Head Training ---
        seg_cfg = self.segmentation_heads_cfg

        # Proceed if heads are configured and a head exists for the current dataset
        if (seg_cfg.enable_linear) and dataset_name in self.segmentation_heads:
            if split == "train":
                # In training use the global point features from the teacher
                seg_loss = self.forward_segmentation_heads(
                    teacher_point=original_teacher_global_point_processed,
                    segment=batch["global_segment"],
                    origin_coord=batch["global_origin_coord"],
                    offset=batch["global_offset"],
                    dataset_name=dataset_name,
                    split=split,
                    batch_size=batch_size,
                )
            elif split == "val":
                # In validation use the full point cloud (dont need to care about VRAM, since no gradients)
                full_feat = batch["full_feat"]
                full_coord = batch["full_coord"]
                full_origin_coord = batch["full_origin_coord"]
                full_offset = batch["full_offset"]
                full_point = Point(
                    feat=full_feat,
                    coord=full_coord,
                    origin_coord=full_origin_coord,
                    offset=full_offset,
                    grid_size=grid_size,
                )
                with torch.no_grad():
                    full_point_processed = self.teacher.backbone(full_point)

                    seg_loss = self.forward_segmentation_heads(
                        teacher_point=full_point_processed,
                        segment=batch["full_segment"],
                        origin_coord=batch["full_origin_coord"],
                        offset=batch["full_offset"],
                        dataset_name=dataset_name,
                        split=split,
                        batch_size=batch_size,
                    )
        else:
            seg_loss = None

        # --- Final Logging ---
        sync_dist_flag = split != "train"

        # Losses and metrics
        if split == "train":
            self.train_total_loss_metric(total_loss_val.detach())
            self.log(
                "train/loss",
                self.train_total_loss_metric,
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                batch_size=batch_size,
                sync_dist=sync_dist_flag,
            )
            num_global_points = batch["global_coord"].shape[0]
            num_local_points = batch["local_coord"].shape[0]
            self.log_dict(
                {
                    "num_global_points": num_global_points,
                    "num_local_points": num_local_points,
                },
                batch_size=batch_size,
            )

            # Log the seen samples
            self.log_dict(
                {
                    "local_samples_processed": self._local_samples_processed,
                    "local_batches_processed": self._local_batches_processed,
                },
                on_step=True,
                on_epoch=True,
                prog_bar=False,
                sync_dist=False,
                batch_size=batch_size,
            )

            # Include segmentation loss in total loss if applicable
            # But do not log it as part of the total loss (since its only
            # for validation purposes)
            if seg_loss is not None:
                total_loss_val += seg_loss
            return total_loss_val
        else:  # 'val' split
            # Log the total weighted loss for the validation epoch.
            # `prog_bar=True` ensures it appears at the end of the epoch.
            self.log(
                "val/loss",
                total_loss_val,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                sync_dist=sync_dist_flag,
                batch_size=batch_size,
            )
            self.log_dict(
                {
                    "local_val_samples_processed": self._local_val_samples_processed,
                },
                on_step=True,
                on_epoch=True,
                prog_bar=False,
                sync_dist=False,
                batch_size=batch_size,
            )

            # Log the primary NMI score for the progress bar (optional, but good practice).
            # We use the 'unmask' NMI as the representative score.
            if self.has_unmask_loss and "unmask" in self.metrics["val_"]:
                self.log(
                    "val/nmi",
                    self.metrics["val_"]["unmask"]["uni"]["total"]["nmi"],
                    on_step=False,
                    on_epoch=True,
                    prog_bar=True,
                    sync_dist=sync_dist_flag,
                    batch_size=batch_size,
                )
            return None

    def _debug_print(self, batch: dict[str, Any], batch_idx: int, split: str) -> None:
        uid = batch["uid"]
        global_step = self.global_step
        now = datetime.datetime.now()
        timestamp = f"{now:%Y-%m-%d %H:%M:%S},{now.microsecond//1000:03d}"
        pid = os.getpid()
        split_name = "Training" if split == "train" else "Validation"

        if dist.is_initialized():
            print(
                f"{timestamp} DEBUG ({split_name}) - ",
                f"UID: {uid}, Rank: {self.global_rank}, PID: {pid}, ",
                f"Batch Index: {batch_idx}, ",
                f"Step: {global_step}",
            )
        else:
            print(
                f"{timestamp} DEBUG ({split_name}) - ",
                f"UID: {uid}, Batch Index: {batch_idx}, ",
                f"Step: {global_step}",
            )

    @override(check_signature=False)
    def training_step(self, batch: dict[str, Any], batch_idx: int) -> Tensor:
        return self._common_step(batch=batch, batch_idx=batch_idx, split="train")

    @override(check_signature=False)
    def validation_step(self, batch: Any, batch_idx: int):
        self._common_step(batch=batch, batch_idx=batch_idx, split="val")

    @override(check_signature=False)
    def forward(
        self,
        point: Point,
        upcast_level: int | str,
        inference_model: Literal["student", "teacher"] = "teacher",
    ) -> Point:
        """
        Defines the forward pass for inference.
        Processes a Point object through the teacher backbone and up-casts features.
        """
        with torch.no_grad():
            if inference_model == "teacher":
                processed_point = self.teacher.backbone(point)
            elif inference_model == "student":
                processed_point = self.student.backbone(point)
            else:
                raise ValueError(
                    f"Invalid inference_model: {inference_model}. Use 'teacher' or 'student'."
                )
            processed_point = self.up_cast(processed_point, upcast_level=upcast_level)
        return processed_point

    @override(check_signature=False)
    def predict_step(self, batch: Any, batch_idx: int, dataloader_idx: int = 0) -> dict:
        """
        Inference/Feature Extraction mode. Corresponds to `if return_point:` in original Sonata.
        Processes data through the teacher backbone and up-casts features.
        Input batch should contain what's needed for `global_point`.
        """
        output = batch_to_point(batch)
        point_for_prediction = output["point_for_prediction"]
        num_principal_points = output["num_principal_points"]

        # Process through teacher backbone (usually better for feature extraction)
        # No gradient needed for prediction
        processed_point = self(
            point_for_prediction, upcast_level=self.default_upcast_level
        )

        # Return desired output, e.g., features or the full Point object
        # The original Sonata implicitly returns the full point object after up_cast.
        return {"point": processed_point, "feat": processed_point.feat}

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

            dataset_metrics[class_def_name][head_type]["distance_accuracy"].reset()
            dataset_metrics[class_def_name][head_type]["distance_mIoU"].reset()
            dataset_metrics[class_def_name][head_type]["confusion_matrix"].reset()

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

    @override
    def on_train_epoch_end(self):
        """
        Resets all distance-based metrics at the end of the training epoch.
        This is necessary because their compute/reset is not managed by
        PyTorch Lightning's automatic `on_epoch=True` logging, as they
        are only manually computed during on_validation_epoch_end.
        """
        # During sanity checking, skip this logic to avoid errors
        if self.trainer.sanity_checking:
            return super().on_train_epoch_end()

        try:
            # Check if segmentation metrics exist for the 'train_' split
            if "segmentation" not in self.metrics["train_"]:
                return super().on_train_epoch_end()

            seg_metrics = self.metrics["train_"]["segmentation"]

            # Iterate through the nested structure to find the distance metrics
            # This logic mirrors _setup_segmentation_metrics
            for dataset_name in seg_metrics.keys():
                # Ensure this dataset is one configured for segmentation metrics
                if dataset_name not in self.segmentation_heads_cfg.metrics:
                    continue

                dataset_cfg = self.segmentation_heads_cfg.metrics[dataset_name]
                class_definitions = dataset_cfg.class_definitions

                upcast_level_str = "max"
                if upcast_level_str not in seg_metrics[dataset_name]:
                    continue

                upcast_metrics = seg_metrics[dataset_name][upcast_level_str]

                for class_def_name in class_definitions.keys():
                    if class_def_name not in upcast_metrics:
                        continue

                    class_def_metrics = upcast_metrics[class_def_name]

                    for head_type in ["linear"]:
                        if head_type not in class_def_metrics:
                            continue

                        head_metrics = class_def_metrics[head_type]

                        # Reset the distance metrics found
                        if "distance_accuracy" in head_metrics:
                            head_metrics["distance_accuracy"].reset()
                        if "distance_mIoU" in head_metrics:
                            head_metrics["distance_mIoU"].reset()

        except Exception as e:
            # Log a warning if iterating fails, but don't crash training
            logger.warning(
                f"Failed to reset training distance metrics: {e}", exc_info=True
            )

        # Call the super method
        super().on_train_epoch_end()

    @torch.inference_mode()
    def pca(
        self,
        batch_or_point: dict | Point,
        inference_model: Literal["student", "teacher"] = "teacher",
        generate_pca_separately_per_pcd: bool = True,
        principal_only: bool = True,
        render: bool = False,
        *args,
        **kwargs,
    ):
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

        processed_point: Point = self(
            point.deepcopy(),
            upcast_level=self.default_upcast_level,
            inference_model=inference_model,
        )
        inverse = self._compute_inverse(processed_point.deepcopy())

        if generate_pca_separately_per_pcd:
            processed_points = split_point(processed_point)
            pca_projections = []
            pca_colorss = []
            for processed_point_ in processed_points:
                pca_projection, pca_colors = generate_pca_colors(
                    feat=processed_point_.feat
                )
                pca_projections.append(pca_projection)
                pca_colorss.append(pca_colors)
            pca_projection = torch.cat(pca_projections, dim=0)
            pca_colors = torch.cat(pca_colorss, dim=0)
        else:
            pca_projection, pca_colors = generate_pca_colors(feat=processed_point.feat)

        if render:
            original_pca_color = pca_colors[inverse]
            offset = [0] + point.offset.tolist()
            pcds = {}
            for idx, (start, end) in enumerate(zip(offset[:-1], offset[1:])):
                points = point["coord"][start:end]
                colors = original_pca_color[start:end]

                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(points.cpu().detach().numpy())
                pcd.colors = o3d.utility.Vector3dVector(colors.cpu().detach().numpy())

                pcds[f"Scene {idx + 1}"] = pcd
            grid_size = point.grid_size
            render_pcd_pyviz(pcds, default_point_size=int(1750 * grid_size))

        return dict(
            point=point,
            inverse=inverse,
            processed_point=processed_point,
            pca_projection=pca_projection,
            pca_colors=pca_colors,
        )

    @torch.inference_mode()
    def sim(
        self,
        batch_or_point: dict | Point,
        sim_coordss: list[np.ndarray] = None,
        absolute_similarity: bool = False,
        *args,
        **kwargs,
    ) -> list[Point]:
        """Calculate and display similarity scores between points and given similarity points.

        Args:
            batch_or_point (dict | Point): The input batch or point cloud data.
            sim_coordss (list[np.ndarray], optional): List of similarity points for each scene. Defaults to None.
            absolute_similarity (bool, optional): If True, uses absolute similarity for color generation. Defaults to False.

        Returns:
            list[Point]: A list of points, one per scene, with similarity colors added.
                in the .sim_colors attribute, which has shape (num_points, 3 * num_sum_points_for_scene).
        """

        if isinstance(batch_or_point, dict):
            output = batch_to_point(batch_or_point)
            point = output["point_for_prediction"]
        else:
            point = batch_or_point

        batch_size = len(point.offset)
        if sim_coordss is None:
            sim_coordss = [
                np.zeros((1, 3), dtype=np.float32) for _ in range(batch_size)
            ]
        assert batch_size == len(sim_coordss)

        processed_point: Point = self(
            point.deepcopy(), upcast_level=self.default_upcast_level
        )
        inverse = self._compute_inverse(processed_point.deepcopy())

        offset = [0] + point.offset.tolist()
        inversed_feat = processed_point["feat"][inverse]
        points = []
        selected_coordss = []
        for idx, (start, end, sim_coords) in enumerate(
            zip(offset[:-1], offset[1:], sim_coordss)
        ):
            coord = point["coord"][start:end]
            feat = inversed_feat[start:end]

            sim_colors = []
            selected_coords = []
            for sim_coord in sim_coords:
                _, sim_color, selected_coord = generate_sim_colors(
                    coord=coord,
                    feat=feat,
                    sim_point_coord=sim_coord,
                    absolute_similarity=absolute_similarity,
                )
                sim_colors.append(sim_color)
                selected_coords.append(selected_coord)

            coord = coord.cpu().detach().numpy()
            feat = feat.cpu().detach().numpy()
            sim_colors = np.stack(sim_colors, axis=0)
            selected_coords = np.stack(selected_coords, axis=0)

            point = Point(
                coord=coord,
                feat=feat,
                sim_colors=sim_colors,
                selected_coords=selected_coords,
            )
            points.append(point)
            selected_coordss.append(selected_coords)

        return points, selected_coordss

    @torch.inference_mode()
    def segment(
        self,
        batch_or_point: dict | Point,
        dataset_name: str,
        class_to_color_map: dict[int, tuple[int, int, int]] | None = None,
        inference_model: Literal["student", "teacher"] = "teacher",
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
        processed_point: Point = self(
            point.deepcopy(), upcast_level="max", inference_model=inference_model
        )
        inverse = self._compute_inverse(processed_point.deepcopy())
        features = processed_point.feat

        # --- 3. Prediction ---
        results = {
            "point": point,
            "inverse": inverse,
            "processed_point": processed_point,
        }

        if "linear" in heads:
            linear_logits = heads["linear"](features)
            results["linear_logits"] = linear_logits[inverse]
            results["linear_preds"] = torch.argmax(results["linear_logits"], dim=-1)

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
