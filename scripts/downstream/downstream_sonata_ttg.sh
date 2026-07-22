#!/usr/bin/env bash
# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
# Downstream segmentation script for SONATA on TartanGround.
#
# The training system uses a Hydra-based config hierarchy: base defaults are defined in
# resources/configs/stage_configs/sonata.yaml, and this script overrides specific
# values on the command line. Arguments without a leading '+' override existing yaml keys.
# The stage argument selects which training stage to run via the orchestrator.
#
# !! MUST change before running:
#   paths.resources                    -- root directory containing your datasets; all
#                                         dataset.*.data_root paths are relative to this
#   trainer.devices                    -- number of GPUs on your machine
#   trainer.strategy                   -- 'ddp' for multi-GPU, 'auto' for single GPU
#
# Optional to tune:
#   name                               -- run name, used for logging and checkpointing
#   dataset._registry_name_            -- list of datasets to train on
#   dataset.*.data_root                -- paths to dataset webdataset shards on your filesystem
#   dataset.*.shuffle_buffer_size      -- number of samples to buffer for shuffling per dataset;
#                                         larger values improve randomness but use more memory
#   trainer.max_steps                  -- total number of gradient update steps
#   trainer.accumulate_grad_batches    -- number of forward passes before each optimizer step
#   dataloader.batch_size              -- per-GPU batch size; effective batch size equals
#                                         devices * batch_size * accumulate_grad_batches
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
  orchestrate.stages.0='"${stage_configs.sonata}"' \
  name=sonata-ttg-example \
  \
  stage_configs.sonata.kwargs.paths.resources="/path/to/data" \
  stage_configs.sonata.kwargs.dataset._registry_name_="['tartanground']" \
  \
  stage_configs.sonata.kwargs.trainer.devices=1 \
  stage_configs.sonata.kwargs.trainer.strategy=auto \
  \
  stage_configs.sonata.kwargs.logging.wandb.mode=online \
  stage_configs.sonata.kwargs.logging.wandb.tags="['tartanground', 'sonata']"
