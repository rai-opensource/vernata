# TartanGround Evaluation Protocol

This document describes the standardized evaluation protocol for the [TartanGround](https://tartanair.org/tartanground/) dataset used in Vernata, including the custom class mapping, dataset splits, and how they are used during training and evaluation.

## Overview

TartanGround is a large-scale synthetic outdoor LiDAR dataset generated from Unreal Engine environments. It provides dense per-point semantic labels using Unreal's internal actor/mesh names. Because these raw labels are extremely fine-grained (hundreds of unique class names), we define a **custom class mapping** that consolidates them into a compact, semantically meaningful taxonomy suitable for traversability-oriented segmentation.

## Custom Class Mapping

### Motivation

The raw TartanGround annotations assign a unique class name to every mesh actor in every scene (e.g., `woodenfloor`, `concretecurb`, `scaffoldingboards`, `flowerpot`, etc.). There are **hundreds** of these fine-grained labels across all environments. Directly training on them is impractical and not meaningful for downstream robotics tasks. Our custom mapping groups these labels into a small set of **semantically coherent classes** focused on outdoor navigation and traversability.

### Class Taxonomy

The mapping is defined in:

```
resources/configs/dataset_configs/tartanground_class_maps/final.yaml
```

It consolidates all raw labels into **8 classes** (7 semantic + 1 undefined):

| ID  | Class Name             | Description                                                                                          | Color              |
| --- | ---------------------- | ---------------------------------------------------------------------------------------------------- | ------------------ |
| 0   | `Surface_Manmade_Easy` | Smooth, man-made ground surfaces: asphalt roads, sidewalks, concrete floors, tiled walkways, etc.   | Muted Purple       |
| 1   | `Surface_Natural_Easy` | Natural traversable ground: dirt, grass, earth, landscape, leaves, etc.                             | Tan/Brown          |
| 2   | `Surface_Challenging`  | Difficult or uneven traversable surfaces: stairs, gravel, railway tracks, ramps, grates, etc.       | Teal               |
| 3   | `Door`                 | Doors and gates spaces.                                               | Golden Orange      |
| 4   | `Obstacle_Static`      | Static obstacles: buildings, walls, fences, furniture, debris, clutter, and all non-traversable structures. | Medium Gray        |
| 5   | `Obstacle_Vehicle`     | Vehicles: cars, trucks, bicycles, trains, forklifts, etc.                                           | Bright Blue        |
| 6   | `Vegetation`           | Plants, trees, bushes, hedges, grass (as obstacle), and other organic growth.                        | Dark Green         |
| -1  | `Undefined`            | Ignored during training and evaluation: water, sky, fog, smoke, and other non-physical elements.    | Black              |

### How the Mapping Works

The mapping file (`final.yaml`) contains three key sections:

#### 1. `class_map`

The main mapping from each consolidated class name to a list of raw TartanGround label names. For example:

```yaml
class_map:
  Surface_Manmade_Easy:
    - wooddeck
    - metalfloor
    - carpet
    - road
    - sidewalk
    - pavement
    # ... (many more)
  Surface_Natural_Easy:
    - dirt
    - earth
    - ground
    - groundgrass
    # ...
```

At runtime, the `MapSegments` transform (in `source/vernata_utils/data/transform.py`) inverts this mapping to create a lookup from each raw label to its parent class, then converts the per-point raw label IDs to the consolidated class IDs.

#### 2. `scene_specific_class_maps`

Some raw labels are ambiguous, i.e. they mean different things in different environments. For example, `ground` is typically a natural surface, but in `Hospital` it refers to a man-made floor. Scene-specific overrides handle these cases:

```yaml
scene_specific_class_maps:
  Hospital:
    Surface_Manmade_Easy:
      - ground
      - sky           # mislabeled in this scene
  ConstructionSite:
    Obstacle_Static:
      - wire
      - wires
      - cable
  SoulCity:
    Surface_Manmade_Easy:
      - bridge
  # ... (more scenes)
```

These overrides are applied **on top of** the base `class_map` during preprocessing, so a label like `ground` defaults to `Surface_Natural_Easy` globally but is remapped to `Surface_Manmade_Easy` specifically in the `Hospital` scene.

#### 3. `class_color_map`

Defines the RGB color for each class, used for visualization:

```yaml
class_color_map:
  Undefined:             [0, 0, 0]
  Surface_Manmade_Easy:  [128, 64, 128]
  Surface_Natural_Easy:  [152, 118, 84]
  Surface_Challenging:   [0, 128, 128]
  Door:                  [252, 148, 3]
  Obstacle_Static:       [128, 128, 128]
  Obstacle_Vehicle:      [0, 0, 230]
  Vegetation:            [0, 128, 0]
```

### Accessing the Class Map in Code

The class map is loaded automatically via the Hydra/OmegaConf config pipeline. Custom OmegaConf resolvers in `source/vernata_utils/core/config_manager.py` handle the conversion:

- **`tartanground_class_map`** — Parses `final.yaml` and produces a `{class_id: class_name}` dictionary (e.g., `{"0": "Surface_Manmade_Easy", "1": "Surface_Natural_Easy", ..., "-1": "Undefined"}`).
- **`tartanground_num_classes`** — Returns the number of classes (excluding the `Undefined` / ignore index).
- **`tartanground_color_map`** — Produces a `{class_id: [R, G, B]}` color map for visualization.

At the dataset config level, the mapping is referenced as:

```yaml
__class_map: "${dataset_configs.tartanground_class_maps.final}"
class_name_map: "${tartanground_class_map: ${dataset_configs.tartanground.__class_map}}"
```

Certain labels (`cameraactor`, `staticmeshactor`) are explicitly skipped during mapping as they are Unreal Engine internal actors and do not represent physical geometry.

## Dataset Splits

### Split Definition Files

The scene-to-split assignment is defined by two YAML files in `source/scripts/datasets/tartanground/`. Each file maps every scene to either `train` or `val`, and they share the **same 6 validation scenes** but differ in the number of training scenes:

| File | Train scenes | Val scenes | Purpose |
| --- | --- | --- | --- |
| [`splits.yaml`](source/scripts/datasets/tartanground/splits.yaml) | 43 | 6 | **SSL pre-training** — uses all available scenes to maximise data diversity for self-supervised learning. |
| [`splits_small.yaml`](source/scripts/datasets/tartanground/splits_small.yaml) | 9 | 6 | **Downstream fine-tuning** — uses only the scenes with the highest-quality semantic labels for linear probing and supervised fine-tuning. |

The **full split** (`splits.yaml`) includes most TartanGround environments:

```
Train (43): AbandonedFactory, AbandonedFactory2, AbandonedSchool, AncientTowns,
            CastleFortress, CoalMine, CyberPunkDowntown, EndofTheWorld, Fantasy,
            GothicIsland, HQWesternSaloon, HongKong, Hospital, House, IndustrialHangar,
            JapaneseAlley, JapaneseCity, ModularNeighborhood, ModularNeighborhoodIntExt,
            NordicHarbor, Office, OldBrickHouseDay, OldBrickHouseNight,
            OldIndustrialCity, OldTownFall, OldTownNight, OldTownSummer, OldTownWinter,
            Prison, Restaurant, Rome, SeasideTown, SeasonalForestAutumn,
            SeasonalForestSpring, SeasonalForestSummerNight, SeasonalForestWinter,
            SeasonalForestWinterNight, Sewerage, SoulCity, Supermarket,
            UrbanConstruction, WaterMillDay, WaterMillNight

Val (6):   AbandonedCable, AmusementPark, CarWelding, Downtown, FactoryWeather, Gascola
```

The **small split** (`splits_small.yaml`) is a curated subset:

```
Train (9): AbandonedFactory2, AbandonedSchool, GothicIsland, HongKong, Hospital,
           House, ModularNeighborhood, Office, Prison

Val (6):   AbandonedCable, AmusementPark, CarWelding, Downtown, FactoryWeather, Gascola
```

The small split keeps only the scenes whose raw Unreal Engine labels map most cleanly and unambiguously to our class taxonomy, avoiding scenes with noisy or inconsistent annotations. This makes it more suitable for supervised tasks where label quality directly impacts training signal.

> **Important:** Both split files are used at **dataset creation time** (passed via `--split_yaml_path` to the preprocessing scripts). The resulting WebDataset index file (`tartanground_processed_index.txt`) in the dataset root bakes in the split assignment. At training time, the dataset class reads this index and filters entries by their `train/` or `val/` prefix — it does not reference the YAML split files directly.