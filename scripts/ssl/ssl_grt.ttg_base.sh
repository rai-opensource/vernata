#!/usr/bin/env bash
# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
# Fine-tuning script for VERNATA on GrandTour and TartanGround (LoftUp variants).
#
# The training system uses a Hydra-based config hierarchy: base defaults are defined in
# resources/configs/stage_configs/finetuning.yaml, and this script overrides specific
# values on the command line. Arguments without a leading '+' override existing yaml keys;
# arguments with '+' introduce keys not present in the yaml (i.e. new extensions to the
# config). The stage argument selects which training stage to run via the orchestrator.
#
# !! MUST change before running:
#   paths.resources                    -- root directory containing your datasets; all
#                                         dataset.*.data_root paths are relative to this
#   dataset.*.data_root                -- paths to the grandtour_loftup and tartanground_loftup
#                                         webdataset shards (tar files) on your filesystem
#   trainer.devices                    -- number of GPUs on your machine
#   trainer.strategy                   -- 'ddp' for multi-GPU, 'auto' for single GPU
#
# Optional to tune:
#   name                               -- run name, used for logging and checkpointing
#   dataset.*._registry_name_          -- list of datasets to train on
#   dataset.*.shuffle_buffer_size      -- number of samples to buffer for shuffling per dataset;
#                                         larger values improve randomness but use more memory
#   trainer.max_steps                  -- total number of gradient update steps
#   trainer.accumulate_grad_batches    -- number of forward passes before each optimizer step;
#   dataloader.batch_size              -- per-GPU batch size; effective batch size equals
#                                         devices * batch_size * accumulate_grad_batches
#   optimizer.lr                       -- base learning rate; per-layer rates are defined
#                                         in finetuning.yaml under optimizer.lr_cfg
#   model.vernata.misc.sk_queue_size   -- size of the spherical k-NN memory bank
#   model.vernata.feature_distillation.mode
#                                      -- feature distillation loss type ('cos' = cosine)
#   curriculum.global.sparsity.{max,min}.{start,base,final,warmup_ratio}
#                                      -- sparsity schedule for global point cloud dropout:
#                                         start/final are values at beginning/end of training,
#                                         base is the plateau value, warmup_ratio is the
#                                         fraction of max_steps spent warming up to base
#   loss.*_weight                      -- relative weights for each loss term: mask,
#                                         roll_mask, unmask (unmasked reconstruction),
#                                         global_sparsity and roll_global_sparsity
#   logging.wandb.mode                 -- 'online' to log to W&B, 'disabled' to skip
#   logging.wandb.tags                 -- tags to label this run in the W&B dashboard

# OMP/MKL thread counts are set to 1 to avoid CPU oversubscription in distributed training.
# TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC gives NCCL extra time before declaring a worker dead,
# useful for large models or datasets with variable-length preprocessing.
cd "$(dirname "$0")/../.." || exit 1
OMP_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=600 \
python source/main.py \
  orchestrate.stages.0='"${stage_configs.finetuning}"' \
  name=vernata-finetuning-example \
  \
  stage_configs.finetuning.kwargs.paths.resources=""/path/data"" \
  stage_configs.finetuning.kwargs.dataset._registry_name_="['grandtour', 'tartanground']" \
  stage_configs.finetuning.kwargs.dataset.grandtour.data_root='${paths.resources}/grandtour/grandtour_webdataset' \
  stage_configs.finetuning.kwargs.dataset.grandtour.shuffle_buffer_size=800 \
  stage_configs.finetuning.kwargs.dataset.tartanground.data_root='${paths.resources}/tartanground/tartanground_webdataset_large' \
  stage_configs.finetuning.kwargs.dataset.tartanground.shuffle_buffer_size=800 \
  \
  stage_configs.finetuning.kwargs.trainer.max_steps=20000 \
  stage_configs.finetuning.kwargs.trainer.strategy=ddp \
  stage_configs.finetuning.kwargs.trainer.devices=4 \
  stage_configs.finetuning.kwargs.trainer.accumulate_grad_batches=6 \
  stage_configs.finetuning.kwargs.dataloader.batch_size=1 \
  stage_configs.finetuning.kwargs.dataloader.num_workers=2 \
  \
  stage_configs.finetuning.kwargs.model.vernata.misc.sk_queue_size=0 \
  stage_configs.finetuning.kwargs.model.vernata.feature_distillation.mode=null \
  stage_configs.finetuning.kwargs.curriculum.global.sparsity.max.start=1.0 \
  stage_configs.finetuning.kwargs.curriculum.global.sparsity.max.base=1.0 \
  stage_configs.finetuning.kwargs.curriculum.global.sparsity.max.final=1.0 \
  stage_configs.finetuning.kwargs.curriculum.global.sparsity.max.warmup_ratio=1.0 \
  stage_configs.finetuning.kwargs.curriculum.global.sparsity.min.start=1.0 \
  stage_configs.finetuning.kwargs.curriculum.global.sparsity.min.base=1.0 \
  stage_configs.finetuning.kwargs.curriculum.global.sparsity.min.final=1.0 \
  stage_configs.finetuning.kwargs.curriculum.global.sparsity.min.warmup_ratio=1.0 \
  stage_configs.finetuning.kwargs.loss="{mask_weight:0.25,roll_mask_weight:0.25,unmask_weight:0.5,global_sparsity_weight:0.0,roll_global_sparsity_weight:0.0}" \
  \
  stage_configs.finetuning.kwargs.callbacks.wandb_checkpoint.monitor="val/mask/uni/tartanground_loftup/loss" \
  stage_configs.finetuning.kwargs.callbacks.wandb_checkpoint.mode=min \
  \
  stage_configs.finetuning.kwargs.logging.wandb.mode=online \
  stage_configs.finetuning.kwargs.logging.wandb.tags="['grandtour', 'tartanground', 'finetuning']"