# Installation — `vernata`

## Quick start

```bash
# 1. Create conda env (Python 3.12 + system libs)
conda env create -f install/vernata/environment.yml
conda activate vernata

# 2. Install PyTorch (CUDA 12.4)
pip install -r install/vernata/requirements-torch.txt

# 3. Install core packages
pip install -r install/vernata/requirements.txt

# 4. (Optional) Install dataset processing packages
pip install -r install/vernata/requirements-dataset.txt

# 5. (Optional) Initialise git submodules (required for TartanGround pipeline)
git submodule update --init --recursive
```

> **Note**: If `flash-attn` fails to build, retry with:
> ```bash
> pip install flash-attn==2.7.4.post1 --no-build-isolation
> ```

## When do I need `requirements-dataset.txt`?

| If you are… | Core | Dataset |
|---|---|---|
| Training / running inference | ✅ | — |
| Running LoftUp feature extraction | ✅ | — |
| Downloading TartanAir raw data | ✅ | — |
| Processing Grand Tour data (`align.py`) | ✅ | ✅ |
| Preparing TartanGround (`prepare_dataset.py`) | ✅ | ✅ |
| Running Waymo `to_intermediate.py` | — | — (separate `waymo` env) |

## Verify

```bash
python -c "
import torch; print(f'torch {torch.__version__}, CUDA {torch.cuda.is_available()}')
import open3d; print(f'open3d {open3d.__version__}')
import spconv; print(f'spconv {spconv.__version__}')
import flash_attn; print(f'flash_attn {flash_attn.__version__}')
import torch_geometric; print(f'torch_geometric {torch_geometric.__version__}')
import lightning; print(f'lightning {lightning.__version__}')
print('Core OK ✓')
"
```

If you also installed `requirements-dataset.txt`:

```bash
python -c "
import faiss; print(f'faiss GPUs: {faiss.get_num_gpus()}')
import zarr; print(f'zarr {zarr.__version__}')
import pypcd4; print('pypcd4 OK')
print('Dataset OK ✓')
"
```

## File layout

```
install/vernata/
├── environment.yml            # Conda: Python 3.12 + system libs (~20 packages)
├── requirements-torch.txt     # pip: PyTorch + CUDA 12.4 (3 packages + index URL)
├── requirements.txt           # pip: core ML, vision, training packages
├── requirements-dataset.txt   # pip: optional dataset processing (faiss, zarr, etc.)
└── README.md                  # This file
```

### Why four files?

| File | Purpose |
|---|---|
| `environment.yml` | Conda manages Python, NCCL, sparsehash, Google auth — things that are hard or fragile via pip |
| `requirements-torch.txt` | PyTorch CUDA wheels need a **different index URL**. Keeping them separate avoids `--index-url` confusion |
| `requirements.txt` | Core ML stack from PyPI. Grouped by category with comments |
| `requirements-dataset.txt` | **Optional** — `faiss-gpu-cu12`, `zarr`, `flask`, etc. Only needed for Grand Tour / TartanGround dataset preparation |

### Critical version pins

These packages will **silently break the environment** if left unpinned:

| Package | Pinned to | Why |
|---|---|---|
| `torch` | `2.5.1+cu124` | All CUDA extensions compile against this |
| `xformers` | `0.0.29.post1` | Unpinned, pulls in `torch>=2.10` and overwrites your torch install |
| `torchao` | `0.11.0` | Same — latest requires torch 2.10+ |
| `numpy` | `2.1.2` | `faiss-gpu-cu12` tries to upgrade to numpy 2.4+; some packages break |
| `torch-scatter` | `2.1.2+pt25cu124` | Must match torch + CUDA version exactly |
| `torch-cluster` | `1.6.3` | Must match torch + CUDA version exactly |
| `spconv-cu124` | `2.3.8` | Must match CUDA version |

## Waymo environment

The Waymo TFRecord parser (`source/scripts/datasets/waymo/to_intermediate.py`) requires
Python 3.10 + TensorFlow 2.11 and **cannot** be merged into this environment. See
[`install/waymo/README.md`](../waymo/README.md) for the separate `waymo` env setup.
