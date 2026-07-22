# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
from typing import Any

import numpy as np
import torch
from models.point_transformer.structure import Point
from pointcept.models.utils import batch2offset, offset2batch, offset2bincount
from vernata_utils.data.core import chained_get


def point_to_device(point: Point, device: torch.DeviceObjType) -> Point:
    for key, value in point.items():
        if isinstance(value, torch.Tensor):
            value = value.to(device=device)
            point[key] = value
    return point


def _check_has_batch_or_offset(point: Point) -> Point:
    """
    Ensures a Point object has both 'batch' and 'offset' attributes,
    deriving one from the other if one is missing.
    """
    has_offset = hasattr(point, "offset") and point.offset is not None
    has_batch = hasattr(point, "batch") and point.batch is not None

    match (has_batch, has_offset):
        case (False, False):
            raise ValueError("Point is missing both 'batch' and 'offset' attributes.")
        case (False, True):
            point.batch = offset2batch(point.offset)
        case (True, False):
            point.offset = batch2offset(point.batch)
        case (True, True):
            pass

    return point


def _get_attribute_types(point: Point) -> tuple[list[str], list[str], list[str]]:
    """
    Categorizes attributes in a Point object into per-point attributes and others.

    Per-point attributes are tensors whose first dimension matches the number of points.
    """
    # coord must exist to determine the number of points.
    if not hasattr(point, "coord") or not isinstance(point.coord, torch.Tensor):
        # If no coordinates, no attributes can be reliably identified as per-point.
        return [], list(point.keys())

    num_points = point.coord.shape[0]
    num_clouds = point.offset.shape[0]

    per_point_attributes = []
    per_cloud_attributes = []
    other_attributes = []
    for key, value in point.items():
        # A per-point attribute must be a tensor with a shape,
        # and its first dimension must match the number of points.
        if (
            isinstance(value, torch.Tensor)
            and value.ndim > 0
            and num_points in value.shape
        ):
            per_point_attributes.append(key)
        elif (
            isinstance(value, torch.Tensor)
            and value.ndim > 0
            and value.shape[0] == num_clouds
        ):
            per_cloud_attributes.append(key)
        else:
            other_attributes.append(key)

    return per_point_attributes, per_cloud_attributes, other_attributes


def _list_point_assign(points: list[Point], key: str, values: list[Any]) -> list[Point]:
    """Assigns a list of values to a key across a list of Point objects."""
    assert len(points) == len(values)

    for point, value in zip(points, values):
        if key in point:
            raise KeyError(f"Key {key} already exists in {point=}!")
        point[key] = value

    return points


def _deep_copy_value(value: Any) -> Any:
    """
    Creates a deep copy of a value, using the appropriate method for its type.
    - torch.Tensor: uses .clone()
    - objects with a callable .copy() method (e.g., dict, list): uses .copy()
    - other types: returns the value as is (assuming immutability).
    """
    if isinstance(value, torch.Tensor):
        return value.clone()
    elif hasattr(value, "copy") and callable(value.copy):
        return value.copy()
    else:
        # For immutable types like int, float, str, returning the value is sufficient.
        return value


def split_point(point: Point) -> list[Point]:
    """Splits a single Point object into a list of Point objects based on batch information."""
    # Make sure both batch and offset are present
    point = _check_has_batch_or_offset(point)
    bin_counts = offset2bincount(point.offset).tolist()
    num_points = point.coord.shape[0]
    num_splits = len(bin_counts)

    # Get the attributes that are per point
    attr_types = _get_attribute_types(point)
    per_point_attributes, per_cloud_attributes, other_attributes = attr_types

    points = [{} for _ in range(num_splits)]
    for key, value in point.items():
        if key == "offset":
            # We can calculate the sizes from bin_counts and recreate offsets for each split.
            split_offsets = []
            for count in bin_counts:
                if count == 0:
                    # Manually create the [0] offset for empty clouds
                    split_offsets.append(
                        torch.tensor([0], device=point.offset.device, dtype=torch.long)
                    )
                else:
                    # Standard logic for non-empty clouds
                    split_offsets.append(
                        batch2offset(
                            torch.zeros(
                                count, device=point.offset.device, dtype=torch.long
                            )
                        )
                    )
            points = _list_point_assign(points, key=key, values=split_offsets)
        elif key == "batch":
            batches = [
                torch.zeros(bin_count, dtype=torch.long) for bin_count in bin_counts
            ]
            points = _list_point_assign(points, key=key, values=batches)
        elif key in per_point_attributes:
            split_dim = list(value.shape).index(num_points)
            split_values = list(torch.split(value, bin_counts, dim=split_dim))
            points = _list_point_assign(points, key=key, values=split_values)
        elif key in per_cloud_attributes:
            # Make sure we keep the number of dimensions when we distribute
            # the per cloud attributes
            value = value.unsqueeze(1)
            points = _list_point_assign(points, key=key, values=value)
        elif key in other_attributes:
            # For other attributes, each split gets a copy of the original value.
            if hasattr(value, "copy"):
                split_values = [_deep_copy_value(value) for _ in range(num_splits)]
            else:
                split_values = [value for _ in range(num_splits)]
            points = _list_point_assign(points, key=key, values=split_values)
        else:
            # This case should not be reached if attributes are categorized correctly
            raise KeyError(f"Unknown key {key}")

    points = [Point(dict_) for dict_ in points]
    return points


def combine_points(
    *points: Point,
    ignore_keys=(
        "serialized_depth",
        "serialized_code",
        "serialized_order",
        "serialized_inverse",
        "sparse_shape",
        "sparse_conv_feat",
        "pad",
        "unpad",
        "cu_seqlens_key",
        "pooling_inverse",
        "pooling_parent",
    ),
) -> Point:
    """
    Combines multiple Point objects into a single Point object.

    This function is the logical inverse of `split_point`. It concatenates
    per-point and per-cloud attributes and intelligently merges 'batch' and 'offset'
    information from the input Point objects. For other attributes, it
    verifies that they are consistent across all points and keeps a single copy.

    Args:
        *points: A variable number of Point objects to be combined.

    Returns:
        A single Point object containing the combined data.

    Raises:
        ValueError: If non-per-point attributes are inconsistent across the
                    Point objects being combined.
    """
    if not points:
        return Point()

    if len(points) == 1:
        # Return a copy to avoid modifying the original object.
        return points[0].copy()

    # Use the first point to broadly classify attributes.
    # This assumes all Point objects have a generally consistent structure.
    first_point = points[0]
    # NEW: Get all three attribute types.
    per_point_attributes, per_cloud_attributes, other_attributes = _get_attribute_types(
        first_point
    )

    # Collect all unique keys from all input points.
    all_keys = set(first_point.keys())
    for p in points[1:]:
        all_keys.update(p.keys())

    # Remove special keys from attribute lists to handle them separately.
    # This prevents them from being processed by the generic attribute loops.
    special_keys = {"offset", "batch"}
    per_point_attributes = [k for k in per_point_attributes if k not in special_keys]
    per_cloud_attributes = [k for k in per_cloud_attributes if k not in special_keys]
    other_attributes = [k for k in other_attributes if k not in special_keys]

    combined_point = {}

    # 1. Recalculate and combine 'offset' tensors.
    new_offsets = []
    current_point_offset = 0
    num_total_clouds = 0
    for p in points:
        p = _check_has_batch_or_offset(p)
        new_offsets.append(p.offset + current_point_offset)
        # The last value in an offset tensor is the total number of points in that cloud.
        current_point_offset += p.offset[-1]
        num_total_clouds += p.offset.shape[0]
    if new_offsets:
        # Prepend the initial 0 offset.
        combined_point["offset"] = torch.cat(new_offsets, dim=0)

    # 2. Recalculate and combine 'batch' tensors.
    combined_point["batch"] = offset2batch(combined_point["offset"])

    # 3. Process all per-point and per-cloud attributes by concatenation.
    # The logic is identical for both: stack them along the first dimension.
    for key in per_point_attributes + per_cloud_attributes:
        if key in ignore_keys:
            continue
        if key in all_keys:
            tensors_to_concat = [
                p[key] for p in points if key in p and isinstance(p[key], torch.Tensor)
            ]
            if tensors_to_concat:
                combined_point[key] = torch.cat(tensors_to_concat, dim=0)

    # 4. Process other attributes by ensuring they are consistent and taking one copy.
    for key in other_attributes:
        if key in ignore_keys:
            continue
        if key in all_keys:
            values = [p[key] for p in points if key in p]
            if not values:
                continue

            first_val = values[0]
            # Check for consistency across all points.
            for other_val in values[1:]:
                are_equal = (
                    torch.equal(first_val, other_val)
                    if isinstance(first_val, torch.Tensor)
                    and isinstance(other_val, torch.Tensor)
                    else first_val == other_val
                )
                if not are_equal:
                    raise ValueError(
                        f"Inconsistent values for non-per-point attribute '{key}' found while combining points."
                    )

            # Store a deep copy of the consistent value.
            combined_point[key] = _deep_copy_value(first_val)

    combined_point = Point(**combined_point)
    return combined_point


def select_subpoints(
    point: Point, selector_array: list[bool], return_split_point: bool = False
) -> Point | list[Point]:
    device = point.coord.device

    # If select all and dont want to split
    if all(selector_array) and not return_split_point:
        return point
    # If select none, return just an empty Point
    if all([not select for select in selector_array]):
        return Point()

    point = _check_has_batch_or_offset(point)
    offset = point.offset
    assert offset.shape[0] == len(selector_array)

    points = split_point(point)
    selected_points = [point for point, select in zip(points, selector_array) if select]

    if return_split_point:
        selected_points = [point_to_device(p, device=device) for p in selected_points]
        return selected_points
    else:
        selected_point = combine_points(*selected_points)
        selected_point = point_to_device(selected_point, device=device)
        return selected_point


def get_grid_size_from_batch(batch: dict[str, Any]) -> Any:
    """Extracts grid size from batch."""
    grid_size = batch.get("grid_size")
    if (
        grid_size is not None
        and isinstance(grid_size, (list, tuple, torch.Tensor))
        and len(grid_size) > 0
    ):
        grid_size = grid_size[0]
        return grid_size
    return None


def batch_to_point(
    batch: Any,
    additional_attributes: dict[tuple[str, ...], str] = None,
) -> Point:
    if additional_attributes is None:
        additional_attributes = {}

    feat = chained_get(batch, "global_feat", "feat")
    coord = chained_get(batch, "global_coord", "coord")
    origin_coord = chained_get(batch, "global_origin_coord", "origin_coord", "coord")
    offset = chained_get(batch, "global_offset", "offset")

    add_attr_dict = {}
    for from_keys, to_key in additional_attributes.items():
        add_attr_dict[to_key] = chained_get(batch, *from_keys)

    grid_size = get_grid_size_from_batch(batch)

    # Assuming batch contains keys for a single view (e.g., 'feat', 'coord', 'offset')
    # This is typical for inference where augmentations might not be used.
    # Adapt keys as per your inference dataloader.
    # Using "global_*" keys as a placeholder for generic input.
    point_for_prediction = Point(
        # Allow "feat" or "global_feat"
        grid_size=grid_size,
        feat=feat,
        coord=coord,
        origin_coord=origin_coord,
        offset=offset,
        **add_attr_dict,
    )
    if "inverse" in batch:
        point_for_prediction.inverse = batch.get("inverse")

    uids = batch["uid"]
    num_principal_points = len(set(uids))

    return dict(
        point_for_prediction=point_for_prediction,
        num_principal_points=num_principal_points,
    )


def offset2bincount_np(offset: np.ndarray) -> np.ndarray:
    """
    Calculates the number of elements in each batch from a cumulative offset array.

    Args:
        offset (np.ndarray): A 1D array of cumulative counts (e.g., [10, 25, 30]).

    Returns:
        np.ndarray: A 1D array with the count for each batch (e.g., [10, 15, 5]).
    """
    # np.diff with prepend=0 is the direct equivalent of the PyTorch version.
    return np.diff(offset, prepend=0)


def offset2batch_np(offset: np.ndarray) -> np.ndarray:
    """
    Converts a cumulative offset array into a batch index array using NumPy.

    Args:
        offset (np.ndarray): A 1D array of cumulative counts (e.g., [10, 25, 30]).

    Returns:
        np.ndarray: A 1D array where each element is the batch index for a point.
    """
    # 1. Get the size of each batch.
    bincount = offset2bincount_np(offset)

    # 2. Create the base indices for each batch (e.g., [0, 1, 2, ...]).
    num_batches = len(bincount)
    batch_indices = np.arange(num_batches)

    # 3. Repeat each batch index 'bincount' times.
    return np.repeat(batch_indices, bincount)
