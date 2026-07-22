# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
"""
This file is meant to hold functions to simplify working with data and tensors.
"""

import re
from typing import Any, Iterator

import numpy as np
import torch
from torch import Tensor
from transformers import BatchEncoding


def batch_tensors_with_mask(
    tensors: list[Tensor],
    pad_value: float | Tensor = 0.0,
    output_name: str = "embeds",
    return_dict: bool = False,
) -> BatchEncoding:
    """
    Batch a list of tensors with variable row counts into a single tensor of shape (batch, n_max, d),
    and also generate a mask tensor of shape (batch, n_max).

    Args:
        - tensors (list[Tensor]): List of tensors of shape (n_i, d).
        - pad_value (float | Tensor, optional): Value used for padding shorter tensors.
        - output_name (str, optional): The name of the batched vector in the output.
        - return_dict (bool, optional): Whether to return as dict or BatchEncoding. Defaults to False.

    Returns:

    A dict-like structure (depending on `return_dict`), with two entries
        - embeds (Tensor): A batched tensor of shape (batch, n_max, d).
        - attention_mask (Tensor): A mask tensor of shape (batch, n_max) with 1s for valid indices and 0s for padding.
    """
    device = tensors[0].device

    # Find maximum number of rows (n_max) across all tensors
    n_max = max(tensor.shape[0] for tensor in tensors)

    # Get the feature dimension (d)
    d = tensors[0].shape[1]

    # Initialize a padded tensor with the desired shape and pad value
    if isinstance(pad_value, float):
        batched_tensor = torch.full((len(tensors), n_max, d), pad_value)
    elif isinstance(pad_value, torch.Tensor):
        assert pad_value.ndim == 1
        batched_tensor = torch.zeros((len(tensors), n_max, d))
        batched_tensor[..., :] = pad_value
    else:
        raise TypeError(f"pad_value must be float or tensor, is {type(pad_value)}!")

    # Initialize the mask tensor with zeros
    mask = torch.zeros(len(tensors), n_max, dtype=torch.float32)

    batched_tensor = batched_tensor.to(device=device)
    mask = mask.to(device=device)

    # Copy each tensor into the batched tensor and update the mask
    for i, tensor in enumerate(tensors):
        n_i = tensor.shape[0]
        batched_tensor[i, :n_i, :] = tensor
        mask[i, :n_i] = 1  # Set valid indices to 1 in the mask

    data = {output_name: batched_tensor, "attention_mask": mask}
    if return_dict:
        return data
    else:
        return BatchEncoding(data=data)


_sentinel = object()


def chained_get(dict_: dict, *keys: tuple[str, ...], default: Any = _sentinel) -> Any:
    """Gets the value for the first listed key that actually exists in the batch.

    Args:
        dict_ (dict): The dict to be searched through.
        *keys: tuple[str, ...]: Keys to might exists in dict_ in descending
            order of priority. If the lat
        default (Any): Default value to return if no key is found.

    Raises:
        KeyError: If none of the keys exist.

    Returns:
        Any: The value of the first found key.
    """
    found = False
    for key in keys:
        if key in dict_:
            found = True
            break

    if default is not _sentinel:
        return default

    if not found:
        raise KeyError(f"Could not find {keys=} in {dict_.keys()=}.")

    return dict_[key]


def normalize_tensor_with_zero(
    tensor_to_normalize: Tensor, p: int, dim: int, *args, **kwargs
):
    norm = tensor_to_normalize.norm(*args, p=p, dim=dim, keepdim=True, **kwargs)
    nonzero_mask = norm > 0

    # Normalize only non-zero norms, set others to zero
    tensor_normalized = torch.where(
        nonzero_mask, tensor_to_normalize / norm, torch.zeros_like(tensor_to_normalize)
    )
    return tensor_normalized


def batched(iterable, batch_size):
    """Yield successive batches of given size."""
    for i in range(0, len(iterable), batch_size):
        yield iterable[i : i + batch_size]


def _to(value, device, dtype):
    if isinstance(value, torch.Tensor):
        if torch.is_floating_point(value):
            return value.to(device=device, dtype=dtype)
        else:
            return value.to(device=device)
    else:
        return value


def batch_to(batch, device, dtype=None):
    """
    Recursively moves all torch.Tensors in the batch (which can be a dict or list) to the given device.
    """
    if isinstance(batch, torch.Tensor):
        output = batch.to(device=device, dtype=dtype)
    elif isinstance(batch, dict):
        output = {k: batch_to(v, device, dtype) for k, v in batch.items()}
    elif isinstance(batch, BatchEncoding):
        dict_ = {k: batch_to(v, device, dtype) for k, v in batch.items()}
        output = BatchEncoding(dict_)
        output = output.to(device)
    elif isinstance(batch, list):
        output = [batch_to(item, device, dtype) for item in batch]
    elif isinstance(batch, tuple):
        output = tuple(batch_to(item, device, dtype) for item in batch)
    elif isinstance(batch, (int, float, str)):
        output = batch
    else:
        raise ValueError(f"Unknown batch type={type(batch)}.")

    return output


def replace_object_id_in_string(string: str, permutation_map: dict) -> str:
    def replacer(match):
        obj_id = int(match.group(1))  # Extract the numeric part (xxx) from <OBJxxx>
        subbed_string = f"<OBJ{permutation_map.get(obj_id, obj_id):03}>"
        return subbed_string

    # Use regex to find and replace all <OBJxxx> patterns
    subbed_string = re.sub(r"<OBJ(\d{3})>", replacer, string)
    return subbed_string


def group_values_by_key(
    data_iterator: Iterator[dict[str, Any]],
    keys: list[str],
) -> dict[str, list[Any]]:
    """
    Creates a new dict by grouping values from an iterator of dicts by key.

    Args:
        data_iterator (Iterator[dict[str, Any]]): An iterator that yields dictionaries.
        keys (list[str]): A list of keys for which to collect values.

    Returns:
        dict[str, list[Any]]: A new dictionary where each key maps to a list of its corresponding
        values from the dictionaries in the iterator.
    """
    # 1. Initialize the result dictionary with each key pointing to an empty list.
    #    A dictionary comprehension is a concise way to do this.
    result_dict = {key: [] for key in keys}

    # 2. Iterate through each dictionary provided by the iterator.
    for item_dict in data_iterator:
        # 3. For each dictionary, loop through the keys we are interested in.
        for key in keys:
            # 4. Append the value to the correct list in our result_dict.
            #    We use .get(key) which returns None if the key is missing.
            #    This prevents a KeyError.
            result_dict[key].append(item_dict.get(key))

    return result_dict


def combine_sample_dicts(
    grouped_samples: dict[str, list[Any]],
    concat_keys: list[str],
    index_keys: dict[str, str],
    name_keys: dict[str, int],
    overwrite_kv_pairs: dict[str, Any],
) -> dict[str, Any]:
    """
    Combines samples from a grouped dictionary into a single sample.

    Args:
        grouped_samples (dict[str, list[Any]]): All samples, grouped. This includes the reference_sample.
        concat_keys (list[str]): Keys for which the values should be concatenated.
        index_keys (dict[str, str]): Index keys (integer indices) and the key they index to.
            For example ("has_color_index": "coord"), because each index refers to a coordinate.
        name_keys (dict[str, int]): Keys for which the name should be taken from one sample (specified by the int).
            For example ("scene": 0) means that the scene name is taken from the first sample.
        overwrite_kv_pairs (dict[str, Any]): Additional key-value pairs to overwrite in the combined sample.

    Returns:
        dict[str, Any]: A new dictionary containing the combined sample.
    """
    combined_sample = overwrite_kv_pairs.copy()
    all_existing_keys = set(grouped_samples.keys()).union(grouped_samples.keys())
    all_specified_keys = set(
        concat_keys
        + list(index_keys.keys())
        + list(index_keys.values())
        + list(name_keys.keys())
    )
    if not all_existing_keys.issubset(all_specified_keys):
        raise KeyError(
            f"Not all keys are listed in the combined sample. "
            f"Expected: {sorted(all_specified_keys)}, "
            f"Found: {sorted(all_existing_keys)}. "
            f"Difference: {sorted(all_existing_keys - all_specified_keys)}."
        )

    # In the following, we skip if either (a) the key is in overwrite_kv_pairs
    # (in which is it already set) or (b) the key is not in all_existing_keys.
    # Concatenate values for specified keys
    for key in concat_keys:
        if (key in overwrite_kv_pairs) or (key not in all_existing_keys):
            continue
        concat_value = np.concatenate(grouped_samples[key], axis=0)
        combined_sample[key] = concat_value

    # Index values for specified keys
    for key, indexed_key in index_keys.items():
        if (key in overwrite_kv_pairs) or (key not in all_existing_keys):
            continue

        # First, get the lengths of the indexed values
        indexed_values = grouped_samples[indexed_key]
        index_lengths = [len(v) for v in indexed_values]
        indices = grouped_samples[key]

        # The add the previous lengths to each index
        total = 0
        adjusted_indices = []
        for index, index_length in zip(indices, index_lengths):
            adjusted_index = index + total
            total = total + index_length
            adjusted_indices.append(adjusted_index)
        adjusted_indices = np.concatenate(adjusted_indices, axis=0)
        combined_sample[key] = adjusted_indices

    # Derive names for specified keys
    for key, reference_index in name_keys.items():
        if (key in overwrite_kv_pairs) or (key not in all_existing_keys):
            continue
        # Get the name from the specified reference index
        reference_name = grouped_samples[key][reference_index]
        combined_sample[key] = reference_name

    return combined_sample


def get_element_and_rest(data_list: list, index: int) -> tuple[Any, list]:
    """
    Takes an element from a list at a specific index and returns the element
    and a new list with the remaining elements. Does not modify the original list.

    Args:
        data_list (list): The source list.
        index (int): The index of the element to extract.

    Returns:
        A tuple containing (element, rest_of_the_list).

    Raises:
        IndexError: if the index is out of bounds.
    """
    if not (0 <= index < len(data_list)):
        raise IndexError("List index out of range")

    # Get the element at the specified index
    element = data_list[index]

    # Combine the parts of the list before and after the index
    rest_of_list = data_list[:index] + data_list[index + 1 :]

    return element, rest_of_list
