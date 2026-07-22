# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
# -----------------------------------------------------------------------------------------
# Modified from pointcept.pointcept.models.utils.serialization.default
# -----------------------------------------------------------------------------------------

import torch
from pointcept.models.utils.serialization.hilbert import decode as hilbert_decode_
from pointcept.models.utils.serialization.hilbert import encode as hilbert_encode_
from pointcept.models.utils.serialization.z_order import key2xyz as z_order_decode_
from pointcept.models.utils.serialization.z_order import xyz2key as z_order_encode_

# --- Main Serialization API (from pointcept.models.utils.serialization.default) ---


@torch.inference_mode()
def encode(
    grid_coord: torch.Tensor,
    batch: torch.Tensor | None = None,
    depth: int = 16,
    order: str = "z",
    num_dims: int = 3,
):
    """
    Encodes 3D grid coordinates into a 1D serialization code.

    Supports Z-order and Hilbert curves.

    Args:
        grid_coord (torch.Tensor): Tensor of grid coordinates with shape (N, 3).
        batch (torch.Tensor | None, optional): Tensor of batch indices with shape (N,).
            If provided, the batch index is prepended to the final code. Defaults to None.
        depth (int, optional): The bit depth per spatial dimension for the encoding.
            Defaults to 16.
        order (str, optional): The serialization order. Can be "z", "z-trans",
            "hilbert", "hilbert-trans". Defaults to "z".
        num_dims (int, optional): The number of dimensions. Defaults to 3.

    Returns:
        torch.Tensor: A 1D tensor of serialization codes with shape (N,).
    """
    # Generate the base space-filling curve code.
    assert order in {"z", "z-trans", "hilbert", "hilbert-trans"}
    if order == "z":
        code = z_order_encode(grid_coord, depth=depth)
    elif order == "z-trans":
        code = z_order_encode(grid_coord[:, [1, 0, 2]], depth=depth)
    elif order == "hilbert":
        code = hilbert_encode(grid_coord, depth=depth, num_dims=num_dims)
    elif order == "hilbert-trans":
        code = hilbert_encode(grid_coord[:, [1, 0, 2]], depth=depth, num_dims=num_dims)
    else:
        raise NotImplementedError

    # Prepend the batch index to the code if provided.
    if batch is not None:
        batch = batch.long()
        code = batch << (depth * num_dims) | code
    return code


@torch.inference_mode()
def decode(
    code: torch.Tensor,
    depth: int = 16,
    order: str = "z",
    num_dims: int = 3,
):
    """
    Decodes a 1D serialization code back into 3D grid coordinates and batch indices.

    Args:
        code (torch.Tensor): A 1D tensor of serialization codes with shape (N,).
        depth (int, optional): The bit depth per spatial dimension for the encoding.
            Defaults to 16.
        order (str, optional): The serialization order used for encoding. Must match
            the encoding order to correctly decode. Defaults to "z".
        num_dims (int, optional): The number of dimensions. Defaults to 3.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: A tuple containing the grid coordinates
        (shape (N, 3)) and batch indices (shape (N,)).
    """
    # Extract batch index and spatial code using bitwise operations.
    total_spatial_bits = depth * num_dims
    batch = code >> total_spatial_bits
    code = code & ((1 << total_spatial_bits) - 1)

    # Decode the base space-filling curve code.
    assert order in {"z", "hilbert"}
    if order == "z":
        grid_coord = z_order_decode(code, depth=depth)
    elif order == "hilbert":
        grid_coord = hilbert_decode(code, depth=depth, num_dims=num_dims)
    else:
        raise NotImplementedError

    return grid_coord, batch


# --- Helper Wrappers ---
def z_order_encode(grid_coord: torch.Tensor, depth: int = 16):
    """Convenience wrapper for Z-order encoding."""
    x, y, z = grid_coord[:, 0].long(), grid_coord[:, 1].long(), grid_coord[:, 2].long()
    return z_order_encode_(x, y, z, b=None, depth=depth)


def z_order_decode(code: torch.Tensor, depth: int):
    """Convenience wrapper for Z-order decoding."""
    x, y, z = z_order_decode_(code, depth=depth)
    return torch.stack([x, y, z], dim=-1)


def hilbert_encode(grid_coord: torch.Tensor, depth: int = 16, num_dims: int = 3):
    """Convenience wrapper for Hilbert curve encoding."""
    return hilbert_encode_(grid_coord, num_dims=num_dims, num_bits=depth)


def hilbert_decode(code: torch.Tensor, depth: int = 16, num_dims: int = 3):
    """Convenience wrapper for Hilbert curve decoding."""
    return hilbert_decode_(code, num_dims=num_dims, num_bits=depth)
