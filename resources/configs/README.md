# Configuration Pipeline — Vernata

This document provides a comprehensive guide to the configuration system used by Vernata. The system is built on [Hydra](https://hydra.cc/) and [OmegaConf](https://omegaconf.readthedocs.io/), extended with a set of custom resolvers and a `Config` wrapper class defined in `source/vernata_utils/core/config_manager.py`.

---

## Table of Contents

1. [Overview](#1-overview)
2. [Directory Structure](#2-directory-structure)
3. [Entry Point & Hydra Initialization](#3-entry-point--hydra-initialization)
4. [Root Config (`config.yaml`)](#4-root-config-configyaml)
   - [Top-level Fields](#top-level-fields)
   - [Paths](#paths)
   - [Orchestration Stages](#orchestration-stages)
   - [Model](#model)
   - [Curriculum](#curriculum)
   - [Dataset](#dataset)
   - [Trainer](#trainer)
   - [Dataloader](#dataloader)
   - [Loss](#loss)
   - [Optimizer](#optimizer)
   - [Scheduler](#scheduler)
   - [Callbacks](#callbacks)
   - [Profiler](#profiler)
   - [Logging (W&B)](#logging-wb)
5. [Dataset Configs (`dataset_configs/`)](#5-dataset-configs-dataset_configs)
   - [Waymo](#waymo)
   - [Grand Tour](#grand-tour)
   - [TartanGround](#tartanground)
   - [LoftUp Variants (`*_loftup`)](#loftup-variants-_loftup)
   - [The `prime_dataset` Concept](#the-prime_dataset-concept)
   - [Data Transform Pipeline](#data-transform-pipeline)
6. [Model Config (`model_configs/vernata.yaml`)](#6-model-config-model_configsvernatayaml)
7. [Stage Configs (`stage_configs/`)](#7-stage-configs-stage_configs)
   - [`finetuning.yaml`](#finetuningyaml)
   - [`downstream.yaml`](#downstreamyaml)
   - [`sonata.yaml`](#sonatayaml)
   - [`validation.yaml`](#validationyaml)
8. [Custom OmegaConf Resolvers](#8-custom-omegaconf-resolvers)
9. [The `Config` Class](#9-the-config-class)
10. [Registry & Auto-Instantiation Pattern](#10-registry--auto-instantiation-pattern)
11. [Hidden Keys Convention (`__`)](#11-hidden-keys-convention-)
12. [Overriding Config at the Command Line](#12-overriding-config-at-the-command-line)
13. [Common Recipes](#13-common-recipes)

---

## 1. Overview

The configuration pipeline follows a **layered composition** approach:

```
config.yaml  (root, merged at runtime)
├── dataset_configs/   ← per-dataset transforms, class maps, feature shapes
├── model_configs/     ← backbone & head architecture definitions
└── stage_configs/     ← training stage overrides (finetuning, downstream, validation)
```

At runtime, Hydra merges all of these files into a single `DictConfig` object. The `Config` wrapper class then wraps this object, registers all custom OmegaConf resolvers, and provides a controlled interface for reading and editing the configuration.

The `Orchestrator` iterates over `orchestrate.stages` (a list referencing entries from `stage_configs/`), building and running each stage.

---

## 2. Directory Structure

```
resources/configs/
├── config.yaml                        # Root configuration (assembled by Hydra)
├── README.md                          # This file
├── dataset_configs/
│   ├── waymo.yaml                     # Waymo Open Dataset
│   ├── waymo_loftup.yaml              # Waymo + LoftUp 2D features
│   ├── grandtour.yaml                 # Grand Tour outdoor robot dataset
│   ├── grandtour_loftup.yaml          # Grand Tour + LoftUp 2D features
│   ├── tartanground.yaml              # TartanGround sim dataset
│   ├── tartanground_loftup.yaml       # TartanGround + LoftUp 2D features
│   └── tartanground_class_maps/       # Class mapping YAMLs for TartanGround
├── model_configs/
│   └── vernata.yaml                   # Vernata / PointTransformerV3 backbone variants
└── stage_configs/
    ├── finetuning.yaml                # Self-supervised pre-training (Vernata)
    ├── downstream.yaml              # Linear-probe downstream segmentation
    ├── sonata.yaml                  # Downstream from SONATA weights
    └── validation.yaml                # Standalone validation run
```

---

## 3. Entry Point & Hydra Initialization

**`source/main.py`** is the entry point. It calls `initialize_hydra_config()` (defined in `source/vernata_utils/core/`) which:

1. Initialises Hydra with `config_path = "resources/configs"` and `config_name = "config"`.
2. Composes the full config by merging the `defaults` list from `config.yaml`.
3. Wraps the resulting `DictConfig` in the `Config` class, which triggers `register_resolvers()`.

The `Config` object is then passed to the `Orchestrator` which reads `orchestrate.stages` and dispatches each stage to the appropriate `Stage` subclass via the `Registry`.

```python
# source/main.py (simplified)
config = initialize_hydra_config()
orchestrator = Orchestrator(config=config)
orchestrator.run()
```

---

## 4. Root Config (`config.yaml`)

### Top-level Fields

| Field | Type | Description |
|---|---|---|
| `name` | `str` | W&B run group / experiment name. |
| `notes` | `str` | Free-text notes attached to the W&B run. |
| `seed` | `int` | Global random seed (default `2025`). |
| `now` | `str` | Auto-populated timestamp via `${current_time:}` resolver. |

---

### Paths

All filesystem paths are centralised under `paths`:

| Key | Default value | Purpose |
|---|---|---|
| `resources` | `/path/to/resources` | Root of large-scale storage (datasets, checkpoints). |
| `source` | `${project_root_dir}/source` | Source code root. |
| `outputs` | `…/outputs/${name}/${now}` | Per-run output directory (checkpoints, logs). |
| `wandb_save_dir` | `/path/to/wandb_models` | Local W&B artefact cache. |
| `tmp` | `${paths.local_resources}/tmp` | Temporary files, visualisations. |
| `vis` | `${paths.tmp}/vis` | PCA / point cloud visualisation dumps. |
| `profiles` | `${paths.local_resources}/profiles` | Profiler output files. |

> **Tip:** Override `paths.resources` on the command line when moving to a different machine:
> ```bash
> python source/main.py paths.resources=/mnt/data
> ```

---

### Orchestration Stages

```yaml
orchestrate:
  stages:
    - ${stage_configs.finetuning}
```

`stages` is a **list of stage config nodes** resolved from `stage_configs/`. Each entry is a full stage specification (see [Stage Configs](#7-stage-configs-stage_configs)). The `Orchestrator` runs them in order.
Currently, we only support one stage at a time, using multiple stages is disabled at the moment and requires
more testing.

---

### Model

The `model` section contains:

- **`_registry_name_`**: selects which model class to build (e.g. `vernata`).
- **`_registry_category_`**: always `"model"`.
- Derived fields such as `in_channels`, `num_classes`, `metrics`, `color_slice`, `feature_slice`, and `feature_dims` are resolved **dynamically** from the active dataset config using `${dict_lookup: ${dataset.prime_dataset}, ${model.__…_map}}`.

#### Vernata sub-section (`model.vernata`)

The most important nested fields:

| Field | Description |
|---|---|
| `backbone` | Points to `${model_configs.vernata.debug}` (swapped to `base` in production). |
| `head.student` / `head.teacher` | Head configs (online cluster heads). |
| `ema` | EMA momentum schedule for the teacher (`momentum_base` → `momentum_final`). |
| `match` | Nearest-neighbour matching radius (`max_k`, `max_r`). |
| `segmentation_heads` | Linear/MLP segmentation head config including loss (`cross_entropy` + `lovasz`). |
| `feature_distillation` | 2D→3D feature distillation mode (`None`, `l1`, `l2`, `cos`). |
| `load_sonata` | Controls loading of pretrained SONATA weights for student/teacher. |
| `temp` | Temperature schedule for the teacher/student online clustering. |

#### Inference sub-section (`model.inference`)

| Field | Description |
|---|---|
| `load_from` | Source of pretrained weights: `wandb`, `local`, or `sonata`. |
| `run_id` | W&B run ID to fetch the checkpoint from. |
| `wandb.artifact_path` | Explicit W&B artefact path (overrides `run_id`). |
| `local.model_path` | Path to a local `.ckpt` file. |
| `load_pretrained_head` | Whether to restore the segmentation head weights. |

---

### Curriculum

Controls the **multi-view data augmentation curriculum** that ramps up difficulty over training:

```
curriculum:
  num_global_view: 2         # Number of large "global" crops per scene
  num_local_view: 4          # Number of small "local" crops per scene
  warmup_ratio: 0.1          # Fraction of training steps used for warm-up
  sparsity: …                # Point sub-sampling strategy
  global: …                  # Scale, mask, and sparsity schedules for global views
  local: …                   # Scale and sparsity schedules for local views
```

Each schedule has a `start`, `base`, `final`, and `warmup_ratio` value that are linearly interpolated by the view generator during training. The validation schedule overrides are specified separately.

**Sparsity types:**
- `full` — no sub-sampling.
- `uniform` — random uniform sub-sampling.
- `voxel` — voxel-based sub-sampling (uses a `scaling_factor` to account for the fractal dimension of outdoor point clouds).

---

### Dataset

```yaml
dataset:
  _registry_name_: [grandtour_loftup, tartanground_loftup]   # Active dataset(s)
  _registry_category_: "dataset"
  prime_dataset: "${first_in_list: …}"                   # Resolved from priority list
```

`_registry_name_` can be a **single string** or a **list** to enable multi-dataset training. The `prime_dataset` is the highest-priority dataset in the list (used to select metrics, monitor keys, etc.). The priority ordering is hardcoded in `__prime_datasets_in_order`.

Each dataset entry (`dataset.waymo`, `dataset.grandtour`, …) specifies:
- `data_root` — absolute path to the WebDataset shards.
- `pre_combine_transform` — overridden from the dataset config file.
- `transforms` — a dict of split-specific transform pipelines (`train`, `train_log`, `val`, `val_log`, `test`).
- `shuffle_buffer_size` — streaming shuffle buffer.
- `combine` — multi-scan aggregation parameters (`num_samples`, `stride`, `dilation`).

---

### Trainer

These kwargs are forwarded verbatim to the **PyTorch Lightning `Trainer`**:

| Field | Default | Description |
|---|---|---|
| `accelerator` | `"gpu"` | Hardware backend. |
| `devices` | `1` | Number of GPUs. |
| `strategy` | `"auto"` | Distribution strategy (`ddp`, `auto`, etc.). |
| `accumulate_grad_batches` | `1` | Gradient accumulation steps. |
| `max_steps` | `10000` | Hard training step limit. |
| `val_check_interval` | resolved | Derived from `__val_check_interval_in_steps` × `accumulate_grad_batches`. |
| `log_every_n_steps` | `1` | Lightning logging cadence. |

> **Note:** `val_check_interval` is specified in *steps* via `__val_check_interval_in_steps` and converted to *batches* using the `val_check_interval_steps_to_batches` resolver. This ensures the interval is consistent regardless of `accumulate_grad_batches`.

---

### Dataloader

| Field | Default | Description |
|---|---|---|
| `batch_size` | `1` | Batch size per GPU. |
| `num_workers` | `__num_workers_mult × batch_size` | Computed via `${multiply:…}`. Set `__num_workers_mult` to a positive integer for parallel data loading. |
| `seed` | `${seed}` | DataLoader worker seed. |
| `validation_subsample` | `0.1` | Fraction of validation set used per check (useful to speed up validation during SSL pretraining for example, where validation is not critical). |

---

### Loss

Self-supervised loss weights (used by Vernata pre-training):

| Key | Default | Description |
|---|---|---|
| `mask_weight` | `0.167` | Loss on masked patches in global views. |
| `roll_mask_weight` | `0.167` | Loss on masked global view vs. alternate global view. |
| `unmask_weight` | `0.333` | Loss on local (unmasked) views. |
| `global_sparsity_weight` | `0.167` | Consistency loss on sparse global views. |
| `roll_global_sparsity_weight` | `0.167` | Consistency loss on rolled sparse global views. |

---

### Optimizer

```yaml
optimizer:
  _registry_name_: "adamw"
  _registry_category_: "optimizer"
  lr: null           # Set by the active stage config
  lr_cfg: {}         # Per-module learning rate overrides (regex → lr)
  adamw:
    betas: [0.9, 0.999]
    eps: 1e-8
    weight_decay: 0.05
```

`lr_cfg` is a dict mapping **regex patterns** (matching parameter names) to specific learning rates, enabling layer-wise learning rate decay (LLRD). Entries in `lr_cfg` defined in a stage config are **merged on top** of this base.

---

### Scheduler

```yaml
scheduler:
  _registry_name_: "cosine_with_warmup"
  cosine_with_warmup:
    num_warmup_steps: 1000
    num_cycles: 0.5
  one_cycle_lr:
    pct_start: 0.04
    ...
```

Supported schedulers: `constant`, `linear`, `cosine_with_warmup`, `one_cycle_lr`. Stage configs frequently override `_registry_name_` and the corresponding sub-config.

---

### Callbacks

The `callbacks._registry_name_` list controls which callbacks are active. Standard Lightning callbacks (`lr_monitor`, `checkpoint`) are listed alongside custom ones.

#### Key Callbacks

| Name | Description |
|---|---|
| `checkpoint` | Saves model checkpoints. `monitor` and `mode` are resolved from `__monitor_map`/`__mode_map` based on `prime_dataset`. |
| `wandb_checkpoint` | Uploads checkpoints to W&B. |
| `segment` | Logs point clouds with predicted segmentation colours at regular intervals. |
| `pca` | Logs PCA visualisations of learned features. |
| `computation_graph` | Saves the model computation graph once. |
| `delayed_summary` | Logs a summary of the config at the start of training. |
| `log_gradient_status` | Logs which parameters have non-zero gradients. |
| `detailed_timer` | Per-step timing: data loading, forward, backward. |
| `training_progress` | Progress bar showing training completion as a percentage. |
| `milestones` / `milestones_print` | Logs training milestones. |

Shared logging settings (`log_first`, `log_interval`, `custom_additional_log_steps`) are referenced by most logging callbacks.

---

### Profiler

```yaml
profiler:
  _registry_name_: null   # Set to "pytorch", "simple", "advanced", etc. to enable
```

| Option | Description |
|---|---|
| `null` / `passthrough` | No profiling. |
| `simple` | Summary of execution time per function. |
| `advanced` | Detailed line-level profiling. |
| `pytorch` | PyTorch profiler with VRAM, stack traces, and Chrome trace export. |

---

### Logging (W&B)

```yaml
logging:
  wandb:
    mode: "online"          # "online", "offline", "disabled"
    project: "vernata"
    entity: "<your-wandb-entity>"
    name: ${name}
    group: null
    tags: ["trial", "local"]
    dir: "${paths.wandb_save_dir}"
```

> **Setup:** Replace `<your-wandb-entity>` with your own W&B entity (username or team)
> and run `wandb login` before launching with `mode: "online"`. The same
> `<your-wandb-entity>` placeholder appears in the `wandb.artifact_path` defaults of
> `stage_configs/validation.yaml` and `stage_configs/downstream.yaml`; update those to
> point at your own artefacts, or override the checkpoint via `model.inference.local.model_path`
> (the released-checkpoint scripts already do this through the `$1` positional argument).
> Set `mode: "disabled"` to run without any W&B account.

---

## 5. Dataset Configs (`dataset_configs/`)

Each dataset YAML is keyed by the dataset name (e.g. `waymo:`, `grandtour:`, etc.) and contains:

### Common Fields

| Field | Description |
|---|---|
| `in_channels` | Resolved via `${in_channels: feat_keys, known_lengths}`. Sum of lengths of all feature keys. |
| `has_segment` | Whether the dataset provides ground-truth semantic labels. |
| `known_lengths` | Dict mapping feature key → dimension (e.g. `coord: 3`, `color: 3`, `normal: 3`). |
| `combine` | `{num_samples, stride, dilation}` — how many consecutive scans to fuse into one training sample. |
| `num_classes` | Number of semantic classes (or `-1` for datasets without labels). |
| `ignore_index` | Label index to ignore in loss/metrics (typically `-1`). |
| `class_name_map` | Dict from string class ID → human-readable class name. |
| `class_color_map` | Dict from string class ID → RGB colour for visualisation. |
| `class_definitions` | Resolved summary including `id_map`, `class_map`, `color_map` (used by segmentation callbacks). |
| `constants.point_cloud_range` | `[x_min, y_min, z_min, x_max, y_max, z_max]` spatial crop range. |
| `constants.grid_size` | Voxelisation grid size in metres (default `0.1`). |
| `constants.feat_keys` | Ordered list of feature keys fed to the network (e.g. `[coord, color, normal]`). |
| `misc.shuffle_buffer_size` | WebDataset shuffle buffer (reduce for LoftUp variants with large tensors). |
| `metrics` | Dict passed to metric objects: `class_definitions`, `max_distance`, `interval`, `ignore_index`. |
| `pre_combine_transform` | Transform list applied *before* multi-scan fusion (e.g. normal orientation). |

### Waymo

- **Source**: Waymo Open Dataset (WebDataset shards, sensor: 5 LiDAR beams).
- **Labels**: 22 semantic classes (vehicles, pedestrians, infrastructure, etc.).
- **Features**: `coord` + `color` (3, sparse → densified) + `normal` (+ `strength`).
- **Combine**: 1 scan per sample (each scan is already a full scene).
- **Special pre-transform**: `SparseFeaturesToDense` (densifies sparse colour via `has_color_index`), `GridSampleGroundInRadius` (ground plane densification), `OrientNormals`.

### Grand Tour

- **Source**: Legged-robot outdoor exploration dataset (Hesai + Livox LiDAR, 3 HDR cameras).
- **Labels**: None (`has_segment: false`, `num_classes: -1`).
- **Features**: `coord` + `color` (sparse → densified) + `normal` (+ `strength`).
- **Combine**: 3 scans per sample, stride 3.
- **Special pre-transform**: `SparseFeaturesToDense`, `OrientNormals` (camera at `[0, 0, 2.0]`).

### TartanGround

- **Source**: Simulated outdoor ground robot dataset (Unreal Engine scenes with semantic labels).
- **Labels**: Dynamic — resolved via `tartanground_class_maps/final.yaml` and the `tartanground_class_map` / `tartanground_color_map` resolvers.
- **Features**: `coord` + `color` + `normal`.
- **Combine**: 3 scans per sample, stride 3.
- **Special pre-transform**: `MapSegments` (remaps global → local class IDs, handles scene-specific maps), `OrientNormals`.

> TartanGround class maps live in `tartanground_class_maps/` and are referenced via the Hydra `defaults` list inside `tartanground.yaml`. This allows swapping class taxonomies without touching the main config.

### LoftUp Variants (`loftup`)

Datasets with `loftup` augment the base dataset with pre-computed 2D image features:

- **Additional feature**: `point_features` (dimension `384`, DINOv2 ViT-S/14 features lifted to 3D by [LoftUp](https://github.com/andrehuang/loftup)).
- `feature_slice` is set to the correct index range of `point_features` in the feature vector.
- `known_lengths` gains `point_features: 384`.
- `constants.feat_keys` includes `"point_features"`.
- `misc.shuffle_buffer_size` is much smaller (`3`) because individual samples are significantly larger.
- Pre-transform additionally densifies `point_features` alongside `color`.

The LoftUp features are used by the `feature_distillation` component of Vernata.

### The `prime_dataset` Concept

When training on multiple datasets simultaneously, many config values (metrics to track, checkpoint monitor, callbacks) need to reference a single *primary* dataset. The `prime_dataset` field resolves to the first dataset in `_registry_name_` that also appears in the fixed priority list `__prime_datasets_in_order`:

```
waymo > waymo_loftup > … > tartanground > tartanground_loftup > … > grandtour > grandtour_loftup
```

This ensures that, e.g., Waymo always takes priority for monitoring over Grand Tour, regardless of their order in `_registry_name_`.

### Data Transform Pipeline

Transforms are applied in the following order for each split:

1. **`pre_combine_transform`** (dataset config) — applied per-scan before multi-scan fusion (e.g. normal orientation, colour densification, segment remapping).
2. **`transform`** (per-split, in `dataset.{name}.transforms.{split}`) — the main per-sample transform pipeline. Typical stages:
   - `PointCut` — spatial bounding box crop, filters attributes.
   - `CenterShiftAboveGround` / `FullCenterShift` — recentres the scene.
   - `CustomGridSample` — voxelises to `grid_size`, preferring coloured points.
   - `Copy` — backs up coordinates as `origin_coord`.
   - `AdjustableMultiViewGenerator` — generates the global and local views, applies geometric and colour augmentations separately per view:
     - `global_shared_transform` — applied once to both global views (colour jitter, chromatic translation, normalisation, masked colour replacement).
     - `full_transform` — for the unmasked "full" reference view.
     - `global_transform` — geometric augmentations for global views (scale, rotate, flip, jitter, elastic).
     - `local_transform` — geometric + colour augmentations for local views.
   - `ToTensor` — converts arrays to PyTorch tensors.
   - `Update` — injects scalar metadata (e.g. `grid_size`) into the sample dict.
   - `Collect` — selects and renames the final keys passed to the model (e.g. `full_coord`, `global_color`, `local_normal`, …).

---

## 6. Model Config (`model_configs/vernata.yaml`)

Defines backbone architecture variants for the `PT-vernata` Point Transformer:

| Variant | Encoder depths | Encoder channels |
|---|---|---|
| `base` | `[3, 3, 3, 12, 3]` | `[48, 96, 192, 384, 512]` |
| `debug` | `[1, 1, 1, 1]` | `[16, 32, 32, 32]` |

The `debug` variant is just for local debugging.

`config.yaml` selects the active variant via:
```yaml
model:
  vernata:
    __model_type: "${model_configs.vernata.debug}"  # swap 'debug' → 'base' for training
    backbone: "${model.vernata.__model_type.backbone}"
```

Common backbone hyperparameters:

| Parameter | Description |
|---|---|
| `order` | Serialisation orders for point attention: `["z", "z-trans", "hilbert", "hilbert-trans"]`. |
| `stride` | Downsampling factors per encoder stage. |
| `enc_patch_size` | Max points per attention window (1024). |
| `mlp_ratio` | MLP hidden dimension multiplier (4). |
| `enable_flash` | Flash Attention (enabled; incompatible with `enable_rpe`). |
| `enable_rpe` | Relative positional encoding (disabled by default). |
| `drop_path` | Stochastic depth max rate (0.3). |
| `shuffle_orders` | Randomise serialisation starting point during training. |
| `traceable` | Save skip connections for decoder/upsampling. |
| `enc_mode` | Encoder-only mode (no decoder). |
| `mask_token` | Learnable mask token for masked modelling. |

Each variant also defines a `head` section with `hidden_channels`, `embed_channels`, and `num_prototypes` for the online clustering head.

---

## 7. Stage Configs (`stage_configs/`)

Stage configs are the main mechanism for **switching training objectives**. Each file defines a stage dict that is injected into `orchestrate.stages`. A stage has three mandatory keys:

```yaml
my_stage:
  type: finetuning              # Stage class registered in the Registry
  name: my_stage                # Human-readable name (prepended with run group)
  kwargs:                       # Overrides merged on top of the root config
    model: …
    optimizer: …
    trainer: …
    …
```

`kwargs` performs a **deep merge** on top of `config.yaml`, meaning only the specified fields are overridden — everything else falls back to the root config.

### Config layering in downstream / validation stages

For `finetuning` stages the process is straightforward: the stage `kwargs` are merged on top of
the root `config.yaml` and that's it.

For `downstream_segmentation` and `validation` stages that load a pretrained checkpoint, the
config is assembled in **three layers**:

1. **Checkpoint config** — the unresolved config that was saved during the pretraining run is
   downloaded from W&B (or loaded from a local YAML via `inference.local.config_path`). This
   ensures the model architecture, backbone variant, and other structural settings match the
   checkpoint weights exactly.
2. **Replace root config** — the downloaded checkpoint config **replaces** the current root
   config entirely. This means any root-level settings (paths, dataset, trainer, etc.) are
   now those of the pretraining run.
3. **Apply stage overrides** — the current stage's `kwargs` are deep-merged on top, overriding
   only what the downstream stage needs to change (optimizer, scheduler, callbacks, dataset
   transforms, `load_from`, etc.).

This layering means you don't need to manually match model architecture settings between your
pretraining and downstream configs — they are inherited automatically from the checkpoint.
The stage config only needs to specify what differs for downstream training.

> When `load_from` is `sonata` or `null`, the checkpoint config step is skipped and the stage
> `kwargs` are merged directly on top of the root config, since there is no prior run to
> inherit from.

---

| Stage config | Purpose |
|---|---|
| `finetuning.yaml` | Self-supervised pre-training of the Vernata model. |
| `downstream.yaml` | Frozen-backbone downstream segmentation using a Vernata or Vernata-Inference checkpoint loaded from W&B or a local path. |
| `sonata.yaml` | Downstream segmentation starting from the public Facebook SONATA pretrained weights (HuggingFace Hub). |
| `validation.yaml` | Standalone evaluation run — no training, just a single validation pass. |

---

## 8. Custom OmegaConf Resolvers

All resolvers are registered in `source/vernata_utils/core/config_manager.py` via `register_resolvers()`. They are available inside any YAML using `${resolver_name: args}` syntax.

| Resolver | Description |
|---|---|
| `multiply` | Returns `a * b`. Sometimes used for `num_workers`. |
| `eval` | Evaluates an arbitrary Python expression. Use sparingly. |
| `in_channels` | Sums feature key lengths to get total input channel count. |
| `key_slice` | Returns `[start, end]` index of a key within the concatenated feature vector. |
| `dict_lookup` | Returns `mapping[key]`. Used for dynamic per-dataset dispatch. |
| `first_in_list` | Returns the first element of a priority list that appears in a candidate list. Used for `prime_dataset`. |
| `proxy` | Deep-copies a dict and updates it with kwargs. |
| `recursive_update` | Recursively merges an updates dict into a source dict. |

See `source/vernata_utils/core/config_manager.py` for the full list of resolvers.

> **Hidden key convention:** Any config key starting with `__` (double underscore) is treated as a private/internal key and is automatically removed from the config after resolution (see `remove_hidden_keys`). Use it for intermediate computations you don't want exposed to the final resolved config.

---

## 9. The `Config` Class

`source/vernata_utils/core/config_manager.py::Config` wraps an OmegaConf `DictConfig` and provides:

- **`Config(cfg)` / `Config.from_yaml(path)`** — constructors.
- **`config.resolve()`** — resolves all interpolations in-place and strips hidden keys.
- **`config.save(path)`** — serialises the config to a YAML file.
- **`config.get_config()`** — returns the raw `DictConfig`.
- **`config.to_dict()`** — converts to a plain Python dict.
- **`config.update(dict)`** — merges a dict of overrides.
- **`with config.edit(): …`** — context manager that temporarily disables struct-mode to allow adding new keys.
- **Attribute-style access**: `config.trainer.max_steps` delegates to the underlying `DictConfig`.

```python
# Example: temporarily add a key
with config.edit():
    config["new_key"] = {"value": 42}
```

---

## 10. Registry & Auto-Instantiation Pattern

Every major component (models, datasets, callbacks, losses, optimisers, schedulers, profilers) is registered via a **Registry** using the `_registry_name_` / `_registry_category_` convention:

```yaml
model:
  _registry_name_: "vernata"
  _registry_category_: "model"
  vernata:
    backbone: …
    head: …
```

`auto_instantiate_class(config_node)` looks up `_registry_name_` in the registry, then extracts the `config_node[_registry_name_]` sub-dict as keyword arguments and instantiates the class. This means:

- Changing `_registry_name_` switches the implementation without touching any other code.
- Each registered name maps to a YAML sub-section with the same name containing its keyword arguments.

---

## 11. Hidden Keys Convention (`__`)

Keys starting with `__` in any config section are **internal/derived** values:

```yaml
dataset:
  prime_dataset: "${first_in_list: ${dataset.__prime_datasets_in_order}, ${dataset._registry_name_}}"
  __prime_datasets_in_order: [waymo, waymo_loftup, …]  # internal, removed after resolution
```

These are used for:
- Lookup tables and dispatch maps (e.g. `__monitor_map`, `__num_classes_map`).
- Intermediate computed values (e.g. `__val_check_interval_in_steps`).
- Model type selectors (e.g. `__model_type`).

They are stripped by `Config.resolve()` before the config is serialised or passed to stage kwargs, keeping the final resolved config clean.

---

## 12. Overriding Config at the Command Line

Hydra supports overriding any config key via command-line arguments:

```bash
# Change the active dataset
python source/main.py "dataset._registry_name_=[waymo, tartanground]"

# Change the model to production-scale
python source/main.py "model.vernata.__model_type=\${model_configs.vernata.base}"

# Enable multi-GPU training
python source/main.py trainer.devices=4 trainer.strategy=ddp

# Increase training duration
python source/main.py trainer.max_steps=100000

# Change paths for a new machine
python source/main.py paths.resources=/mnt/nvme/data

# Disable W&B (offline mode)
python source/main.py logging.wandb.mode=offline

# Change active stage to downstream
python source/main.py "orchestrate.stages=[\${stage_configs.downstream}]"
```

Use `+` to add new keys that don't exist in the base config, and `~` to delete keys.

---

## 13. Common Recipes

### Switch to production backbone

```yaml
# In config.yaml, change:
model:
  vernata:
    __model_type: "${model_configs.vernata.base}"  # was: debug
```

### Add a new dataset

1. Create `resources/configs/dataset_configs/my_dataset.yaml` following the structure of `grandtour.yaml`.
2. Add `my_dataset` to the `defaults` list in `config.yaml`:
   ```yaml
   defaults:
     - dataset_configs: [waymo, …, my_dataset]
   ```
3. Add `my_dataset` entries to the `__in_channels_map`, `__num_classes_map`, `__metrics_map`, etc. dispatch maps in `model`.
4. Add `dataset.my_dataset` sub-section with `data_root`, `transforms`, etc.
5. Set `dataset._registry_name_: my_dataset`.

### Enable LoftUp feature distillation

```yaml
dataset:
  _registry_name_: grandtour_loftup

model:
  vernata:
    feature_distillation:
      mode: "cos"    # or "l1", "l2"
```

The `feature_slice` and `feature_dims` will be resolved automatically from the `grandtour_loftup` dataset config.

### Run validation only

```yaml
orchestrate:
  stages:
    - ${stage_configs.validation}
```

Set `stage_configs.validation.kwargs.model.inference.run_id` to your W&B run ID.
