#!/usr/bin/env bash
# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
# Downstream segmentation script for VERNATA on TartanGround (downstream).
#
# The training system uses a Hydra-based config hierarchy: base defaults are defined in
# resources/configs/stage_configs/downstream.yaml, and this script overrides specific
# values on the command line. Arguments without a leading '+' override existing yaml keys.
# The stage argument selects which training stage to run via the orchestrator.
#
# !! MUST change before running:
#   paths.resources                    -- root directory containing your datasets; all
#                                         dataset.*.data_root paths are relative to this
#   dataset.*.data_root                -- paths to the dataset webdataset shards (tar files)
#                                         on your filesystem
#   model.inference.run_id             -- W&B run ID of the pretrained VERNATA checkpoint
#                                         to load for downstream fine-tuning
#   model.inference.wandb.artifact_path
#                                      -- full artifact path of the checkpoint to load,
#                                         e.g. entity/project/artifact-name:version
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

export LOCAL_MODEL_PATH=$1
echo "Using local model path: ${LOCAL_MODEL_PATH}"

cd "$(dirname "$0")/../.." || exit 1
OMP_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=600 \
python source/main.py \
  orchestrate.stages.0='"${stage_configs.downstream}"' \
  name=vernata-downstream-example \
  \
  stage_configs.downstream.kwargs.model.inference.load_from=local \
  stage_configs.downstream.kwargs.model.inference.wandb.run_id=null \
  stage_configs.downstream.kwargs.model.inference.wandb.artifact_path=null \
  stage_configs.downstream.kwargs.model.inference.local.model_path="${LOCAL_MODEL_PATH}/checkpoint.ckpt" \
  stage_configs.downstream.kwargs.model.inference.local.config_path="${LOCAL_MODEL_PATH}/unresolved-config.yaml" \
  stage_configs.downstream.kwargs.model.inference.load_pretrained_head=False \
  stage_configs.downstream.kwargs.model.vernata.__model_type='${model_configs.vernata.base}' \
  \
  stage_configs.downstream.kwargs.paths.resources="/path/data" \
  stage_configs.downstream.kwargs.dataset._registry_name_="['tartanground']" \
  stage_configs.downstream.kwargs.dataset.waymo.data_root='${paths.resources}/waymo/waymo_webdataset_hr' \
  stage_configs.downstream.kwargs.dataset.waymo.shuffle_buffer_size=800 \
  stage_configs.downstream.kwargs.dataset.tartanground.data_root='${paths.resources}/tartanground/tartanground_webdataset_small' \
  stage_configs.downstream.kwargs.dataset.tartanground.shuffle_buffer_size=800 \
  \
  stage_configs.downstream.kwargs.trainer.max_steps=10000 \
  stage_configs.downstream.kwargs.trainer.devices=2 \
  stage_configs.downstream.kwargs.trainer.strategy=ddp \
  stage_configs.downstream.kwargs.trainer.accumulate_grad_batches=1 \
  stage_configs.downstream.kwargs.dataloader.batch_size=12 \
  \
  stage_configs.downstream.kwargs.callbacks.wandb_checkpoint.monitor="val/seg/tartanground/max/original/linear/mIoU" \
  stage_configs.downstream.kwargs.callbacks.wandb_checkpoint.mode=max \
  \
  stage_configs.downstream.kwargs.logging.wandb.mode=online \
  stage_configs.downstream.kwargs.logging.wandb.tags="['tartanground', 'downstream']"
