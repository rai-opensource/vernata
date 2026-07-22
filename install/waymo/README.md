# Installation — `waymo`

This is a **separate, minimal environment** used exclusively for Waymo Open Dataset
TFRecord parsing (`source/scripts/datasets/waymo/to_intermediate.py`).

It cannot be merged with `vernata` because:
- The Waymo SDK requires **TensorFlow 2.11** + **Python 3.10**
- TF 2.11 requires **numpy < 1.24**
- The rest of the stack needs Python 3.12 + numpy 2.x

Once TFRecords are converted to NumPy archives (Stage 1), all subsequent processing
(`to_webdataset_loftup.py`, etc.) runs in `vernata`.

## Quick start

```bash
# 1. Create conda env (Python 3.10)
conda env create -f install/waymo/environment.yml
conda activate waymo

# 2. Install dependencies (TF, open3d, numerics, etc.)
pip install -r install/waymo/requirements.txt

# 3. Install Waymo SDK (--no-deps to avoid pillow/google-auth conflicts)
pip install waymo-open-dataset-tf-2-11-0==1.6.1 --no-deps
```

> **Why `--no-deps`?** The Waymo SDK metadata pins `pillow==9.2.0`, but
> `open3d>=0.19.0` requires `pillow>=9.3.0`. At runtime the SDK works fine
> with newer pillow. Using `--no-deps` skips the SDK's overly strict pins;
> the actual runtime dependencies are provided in `requirements.txt`.

## Verify

```bash
python -c "
import tensorflow as tf; print(f'tensorflow {tf.__version__}')
from waymo_open_dataset import dataset_pb2; print('waymo SDK OK')
import open3d; print(f'open3d {open3d.__version__}')
import numpy as np; print(f'numpy {np.__version__}')
print('All OK ✓')
"
```

## File layout

```
install/waymo/
├── environment.yml    # Conda: Python 3.10 only
├── requirements.txt   # pip: TF 2.11, Waymo SDK, open3d, utilities
└── README.md          # This file
```

## Critical version constraints

| Package | Pinned to | Why |
|---|---|---|
| `python` | `3.10` | TF 2.11 + Waymo SDK don't support 3.11+ |
| `tensorflow` | `2.11.0` | Must match the `waymo-open-dataset-tf-*` package name |
| `waymo-open-dataset-tf-2-11-0` | `1.6.1` | Tightly coupled to TF version |
| `numpy` | `1.21.5` | TF 2.11 requires numpy < 1.24 |

## Usage

This environment is used for exactly one script:

```
[Local: .tfrecord files]
      │  to_intermediate.py  (conda: waymo)    ← this env
      ▼
[Local: per-segment NumPy archives]
      │  to_webdataset_loftup.py  (conda: vernata)
      ▼
[Local: WebDataset shards]
```
