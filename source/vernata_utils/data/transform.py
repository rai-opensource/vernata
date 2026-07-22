# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
import copy
import traceback
import warnings
from functools import partial
from threading import local

import numpy as np
import torch
from attr import dataclass
from omegaconf import OmegaConf
from pointcept.datasets.transform import TRANSFORMS, Compose, GridSample, index_operator
from pointcept.utils.scheduler import CosineScheduler
from vernata_utils.core.logging_manager import deep_map_dict


@TRANSFORMS.register_module()
class PointCut(object):
    def __init__(
        self,
        attributes_to_cut: tuple[str, ...],
        indices_to_cut: tuple[str, ...],
        point_cloud_range: tuple[float, float, float, float, float, float] = (
            -80,
            -80,
            -3,
            80,
            80,
            1,
        ),
        strict: bool = False,
    ):
        """Cuts all points outside of the specified range.

        Args:
            point_cloud_range (tuple, optional): Bounding box coordinates of valid range
            Format: (x_min, y_min, z_min, x_max, y_max, z_max). Defaults to (-80, -80, -3, 80, 80, 1).

        """
        self.attributes_to_cut = attributes_to_cut
        self.indices_to_cut = indices_to_cut
        self.point_cloud_range = np.array(point_cloud_range)
        self.strict = strict

    def __call__(self, data_dict):
        if "coord" not in data_dict.keys():
            raise ValueError(
                "PointCut transform requires 'coord' key in data_dict, but it was not found."
            )

        old_coord = data_dict["coord"]
        greater_than_min = np.all(self.point_cloud_range[:3] < old_coord, axis=-1)
        smaller_than_max = np.all(old_coord < self.point_cloud_range[3:], axis=-1)
        coord_mask = greater_than_min & smaller_than_max

        attributes_to_cut = self.attributes_to_cut + ["coord"]
        for attr in attributes_to_cut:
            if attr not in data_dict:
                if self.strict:
                    raise ValueError(
                        f"Attribute '{attr}' not found in data_dict, but it is required for PointCut."
                    )
                else:
                    continue
            attr_value = data_dict[attr]
            cut_attr_value = attr_value[coord_mask]
            data_dict[attr] = cut_attr_value

        for index_key in self.indices_to_cut:
            index = data_dict[index_key]
            index_mask = np.zeros_like(coord_mask, dtype=bool)
            index_mask[index] = True
            # Downsample the index mask
            downsampled_index_mask = index_mask[coord_mask]
            new_index = np.argwhere(downsampled_index_mask).flatten()
            data_dict[index_key] = new_index
        return data_dict


@TRANSFORMS.register_module()
class PointCutRange(object):
    def __init__(
        self,
        attributes_to_cut: tuple[str, ...],
        indices_to_cut: tuple[str, ...],
        point_cloud_range: float,
        strict: bool = False,
    ):
        """Cuts all points outside of the specified range.

        Args:
            point_cloud_range (float): The range to cut points.

        """
        self.attributes_to_cut = attributes_to_cut
        self.indices_to_cut = indices_to_cut
        self.point_cloud_range = np.abs(point_cloud_range)
        assert self.point_cloud_range > 0, "point_cloud_range must be positive."
        self.strict = strict

    def __call__(self, data_dict):
        if "coord" not in data_dict.keys():
            raise ValueError(
                "PointCut transform requires 'coord' key in data_dict, but it was not found."
            )

        old_coord = data_dict["coord"]
        distances = np.linalg.norm(old_coord[:, :2], ord=2, axis=-1)
        coord_mask = distances < self.point_cloud_range

        attributes_to_cut = self.attributes_to_cut + ["coord"]
        for attr in attributes_to_cut:
            if attr not in data_dict:
                if self.strict:
                    raise ValueError(
                        f"Attribute '{attr}' not found in data_dict, but it is required for PointCut."
                    )
                else:
                    continue
            attr_value = data_dict[attr]
            cut_attr_value = attr_value[coord_mask]
            data_dict[attr] = cut_attr_value

        for index_key in self.indices_to_cut:
            index = data_dict[index_key]
            index_mask = np.zeros_like(coord_mask, dtype=bool)
            index_mask[index] = True
            # Downsample the index mask
            downsampled_index_mask = index_mask[coord_mask]
            new_index = np.argwhere(downsampled_index_mask).flatten()
            data_dict[index_key] = new_index
        return data_dict


@TRANSFORMS.register_module()
class ReplaceByMask(object):
    def __init__(
        self,
        keys_dict: dict[str, str],
        origin_value: float = 0.0,
        target_value: float = 0.0,
        consume_origin_key: bool = False,
    ):
        """
        Replaces values in a target array based on a mask from an origin array.

        This transform is designed to preserve special or sentinel values
        (e.g., a "no color" pixel or an "ignore" label) that might be
        corrupted by other data augmentation steps.

        It operates by creating a mask from an unmodified "origin" array to
        identify the locations of a specific `origin_value`. It then uses this
        mask to set the values at the same locations in the (potentially
        modified) "target" array to a given `target_value`.

        Example:
            To prevent augmentations from altering black pixels representing
            "no color", we first copy the array.

            1. `data_dict['origin_color'] = data_dict['color'].copy()`
            2. Augmentations are applied to `data_dict['color']`.
            3. This transform restores the original black pixels:

            >>> transform = ReplaceByMask(
            ...     keys_dict={'color': 'origin_color'},
            ...     origin_value=(0.0, 0.0, 0.0),
            ...     target_value=(0.0, 0.0, 0.0),
            ...     consume_origin_key=True
            ... )
            >>> transformed_data = transform(data_dict)
            # In transformed_data['color'], all pixels that were black in
            # 'origin_color' are now restored to black.
            # 'origin_color' is removed from the data_dict.

        Args:
            origin_key (str): The dictionary key for the original, unmodified array.
            target_key (str): The dictionary key for the transformed array that will be modified.
            origin_value (tuple): The value to find in the `origin_key` array
                to create the replacement mask.
            target_value (tuple): The value to place in the `target_key` array
                where the mask is true.
            consume_origin_key (bool): If `True`, deletes the `origin_key` from
                the data dictionary after the operation. Defaults to `False`.
        """
        self.keys_dict = keys_dict
        self.origin_value = origin_value
        self.target_value = target_value
        self.consume_origin_key = consume_origin_key

    def _replace(self, data_dict: dict, origin_key: str, target_key: str):
        """Helper method to replace values in the target array based on the origin mask."""
        if origin_key in data_dict and target_key in data_dict:
            origin_values = data_dict[origin_key]
            target_values = data_dict[target_key]

            mask = np.all(origin_values == self.origin_value, axis=-1)
            target_values[mask] = self.target_value
            data_dict[target_key] = target_values

            if self.consume_origin_key:
                del data_dict[origin_key]
        else:
            warnings.warn(
                f"Found {target_key} in data_dict, but not {origin_key}, "
                "thus cannot replace-by-mask. Please check the configuration"
            )
        return data_dict

    def __call__(self, data_dict: dict) -> dict:
        """Applies the transformation to the data dictionary.

        Args:
            data_dict (dict): A dictionary containing the data, including arrays
                at `origin_key` and `target_key`.

        Returns:
            dict: The modified data dictionary.
        """
        for target_key, origin_key in self.keys_dict.items():
            data_dict = self._replace(data_dict, origin_key, target_key)

        return data_dict


@TRANSFORMS.register_module()
class SparseFeaturesToDense(object):
    def __init__(
        self,
        sparse_feature_keys: list[str],
        dense_points_key: str,
        index_key: str,
        fill_value: float = 0.0,
        dense_feature_keys: list[str] | None = None,
    ):
        """This transform creates a dense feature representation from a sparse one.
        Given a full point cloud of size Np, a feature tensor for a subset of Nf
        points (where Nf <= Np), and the indices that map these features to the
        full cloud, this operation produces a new dense feature tensor of shape
        (Np, C).

        Args:
            sparse_feature_key (list[str]): The dictionary keys for the sparse feature
                tensor of shape (Nf, C), where Nf is the number of points that
                have features and C is the number of feature channels.
            dense_points_key (str): The dictionary key for the full point cloud
                tensor, e.g., of shape (Np, 3). This is used to determine the
                total number of points (Np) for the output tensor's shape.
            index_key (str): The dictionary key for the 1D tensor of indices
                that map each sparse feature vector to a row in the full point
                cloud. The shape of this tensor must be (Nf,).
            fill_value (float, optional): The scalar value used to initialize
                the new dense tensor before the sparse features are inserted.
                Defaults to 0.0.
            dense_feature_keys (list[str], optional). The key under which to save the
                dense features. Defaults to the sparse_feature_key.
        """
        self.sparse_feature_keys = sparse_feature_keys
        self.dense_points_key = dense_points_key
        self.index_key = index_key
        self.fill_value = fill_value
        if dense_feature_keys is None:
            self.dense_feature_keys = sparse_feature_keys
        else:
            self.dense_feature_keys = dense_feature_keys

        assert len(self.sparse_feature_keys) == len(self.dense_feature_keys)

    def __call__(self, data_dict: dict) -> dict:
        for sparse_feature_key, dense_feature_key in zip(
            self.sparse_feature_keys, self.dense_feature_keys
        ):
            # Expand for each sparse feature
            sparse_features = data_dict[sparse_feature_key]
            dense_points = data_dict[self.dense_points_key]
            index = data_dict[self.index_key]

            # Create a dense feature vector and replace as per index
            num_dense = dense_points.shape[0]
            fill_value = np.array(self.fill_value).astype(sparse_features.dtype)
            if sparse_features.ndim > 1:
                feature_dim = sparse_features.shape[1]
                dense_features = np.full(
                    shape=(num_dense, feature_dim), fill_value=fill_value
                )
            else:
                dense_features = np.full(shape=(num_dense,), fill_value=fill_value)
            dense_features[index] = sparse_features

            # Replace in data_dict and return
            data_dict[dense_feature_key] = dense_features
        return data_dict


@TRANSFORMS.register_module()
class IndexedPatchFeaturesToDense(object):
    def __init__(
        self,
        patch_features_key: str = "patch_features",
        point_indices_key: str = "point_feature_indices",
        sparse_to_dense_index_key: str | None = None,
        dense_points_key: str = "coord",
        output_key: str = "point_features",
        fill_value: float = 0.0,
        invalid_index: int = -1,
    ):
        """Converts indexed patch features back to dense per-point features.

        This transform reverses the indexed patch feature storage format back to
        a dense array where each point has its own feature vector. Points with
        no valid projection (index == invalid_index) or no color get filled with fill_value.

        Storage format (from to_webdataset_dino.py):
            - patch_features: (total_patches, feature_dim) - shared patch features from all cameras
            - point_feature_indices: (N_sparse_points,) - index into patch_features for SPARSE points, or -1 if invalid
            - has_color_index: (N_sparse_points,) - indices mapping dense -> sparse point cloud (OPTIONAL)

        Output format:
            - point_features: (N_dense_points, feature_dim) - dense feature array

        Args:
            patch_features_key (str): Key for the concatenated patch features array.
                Shape: (total_patches, feature_dim)
            point_indices_key (str): Key for the per-point indices into patch_features.
                Shape: (N_sparse_points,), where values are in [0, total_patches) or invalid_index
            sparse_to_dense_index_key (str | None): Key for indices mapping dense to sparse point cloud.
                Shape: (N_sparse_points,), values are in [0, N_dense_points).
                If None or key not in data_dict, assumes identity mapping (all points have features).
            dense_points_key (str): Key for the DENSE point cloud to determine number of points.
                Shape: (N_dense_points, 3)
            output_key (str): Key under which to save the dense point features.
                Shape: (N_dense_points, feature_dim)
            fill_value (float): Value to use for points with no valid projection or no color.
                Defaults to 0.0.
            invalid_index (int): Index value indicating no valid projection.
                Defaults to -1.
        """
        self.patch_features_key = patch_features_key
        self.point_indices_key = point_indices_key
        self.sparse_to_dense_index_key = sparse_to_dense_index_key
        self.dense_points_key = dense_points_key
        self.output_key = output_key
        self.fill_value = fill_value
        self.invalid_index = invalid_index

    def __call__(self, data_dict: dict) -> dict:
        # Load the indexed data
        patch_features = data_dict[
            self.patch_features_key
        ]  # (total_patches, feature_dim)
        point_indices = data_dict[self.point_indices_key]  # (N_sparse_points,)
        points = data_dict[self.dense_points_key]  # (N_dense_points, 3)

        num_dense_points = points.shape[0]
        num_sparse_points = point_indices.shape[0]
        feature_dim = patch_features.shape[1]

        # Check if we have a sparse-to-dense mapping
        has_sparse_to_dense_mapping = (
            self.sparse_to_dense_index_key is not None
            and self.sparse_to_dense_index_key in data_dict
        )

        if has_sparse_to_dense_mapping:
            # CASE 1: Waymo-style with sparse/dense distinction
            has_color_index = data_dict[
                self.sparse_to_dense_index_key
            ]  # (N_sparse_points,)

            # Verify dimensions match
            assert num_sparse_points == has_color_index.shape[0], (
                f"point_indices length ({num_sparse_points}) must match "
                f"has_color_index length ({has_color_index.shape[0]})"
            )

            # Initialize dense feature array with fill_value for ALL dense points
            dense_features = np.full(
                shape=(num_dense_points, feature_dim),
                fill_value=self.fill_value,
                dtype=patch_features.dtype,
            )

            # Find sparse points with valid projections
            valid_mask = point_indices != self.invalid_index

            # Get the patch indices for valid sparse points
            valid_patch_indices = point_indices[valid_mask]

            # Get the dense point indices for valid sparse points
            # Use the valid_mask to filter has_color_index directly
            valid_dense_indices = has_color_index[valid_mask]

            # Assign features: dense_features[dense_idx] = patch_features[patch_idx]
            dense_features[valid_dense_indices] = patch_features[valid_patch_indices]
        else:
            # CASE 2: TartanGround-style with identity mapping (all points have potential features)
            # point_indices already maps directly to the dense point cloud
            assert num_sparse_points == num_dense_points, (
                f"When no sparse_to_dense mapping is provided, point_indices length ({num_sparse_points}) "
                f"must match dense points length ({num_dense_points})"
            )

            # Initialize dense feature array with fill_value
            dense_features = np.full(
                shape=(num_dense_points, feature_dim),
                fill_value=self.fill_value,
                dtype=patch_features.dtype,
            )

            # Find points with valid projections
            valid_mask = point_indices != self.invalid_index

            # Get the patch indices for valid points
            valid_patch_indices = point_indices[valid_mask]

            # Assign features directly: dense_features[point_idx] = patch_features[patch_idx]
            dense_features[valid_mask] = patch_features[valid_patch_indices]

        # Store the result
        data_dict[self.output_key] = dense_features

        return data_dict


@TRANSFORMS.register_module()
class GridSampleWithExtraKeys(GridSample):
    def __init__(self, extra_keys: list[str], *args, **kwargs):
        """Does what GridSample does, but also has extra keys it samples,
        and prefers to sample points with colors
        """
        super().__init__(*args, **kwargs)
        self.standard_keys = [
            "coord",
            "color",
            "normal",
            "superpoint",
            "strength",
            "segment",
            "instance",
        ]
        self.extra_keys = extra_keys

    def __call__(self, data_dict: dict) -> dict:
        index_valid_keys = data_dict.get("index_valid_keys", None)
        if index_valid_keys is None:
            index_valid_keys = self.standard_keys
        index_valid_keys = index_valid_keys + self.extra_keys
        index_valid_keys = list(set(index_valid_keys))
        data_dict["index_valid_keys"] = index_valid_keys

        output = super().__call__(data_dict=data_dict)
        return output


@TRANSFORMS.register_module()
class GridSampleWithNonnullPreference(object):
    """
    Grid Sample a point cloud, with a preference for non-null/specified points.

    In 'train' mode, for each occupied voxel, this class samples one point.
    If a voxel contains points whose indices are specified by `preference_key`,
    it will randomly sample one of those preferred points. If the voxel contains
    no preferred points, it will randomly sample one from all points in the voxel.

    Args:
        grid_size (float): The size of the grid cell.
        preference_key (str): The key in the data_dict that contains the indices
            of the preferred points for sampling.
        hash_type (str): Type of hash function ('fnv' or 'ravel').
        mode (str): 'train' or 'test' mode.
        return_inverse (bool): Whether to return the inverse map.
        return_grid_coord (bool): Whether to return the grid coordinates.
        return_min_coord (bool): Whether to return the minimum coordinate.
        return_displacement (bool): Whether to return the displacement vector.
        project_displacement (bool): Whether to project the displacement.
    """

    def __init__(
        self,
        grid_size: float,
        preference_key: str | None,
        split: str = "train",
        hash_type: str = "fnv",
        mode: str = "val",
        return_inverse: bool = False,
        return_grid_coord: bool = False,
        return_min_coord: bool = False,
        return_displacement: bool = False,
        project_displacement: bool = False,
    ):
        self.grid_size = grid_size
        self.preference_key = preference_key
        assert split in ["train", "val"]
        if split == "train":
            self.deterministic = False
        else:
            self.deterministic = True
        self.hash = self.fnv_hash_vec if hash_type == "fnv" else self.ravel_hash_vec
        assert mode in ["train", "test"]
        self.mode = mode
        self.return_inverse = return_inverse
        self.return_grid_coord = return_grid_coord
        self.return_min_coord = return_min_coord
        self.return_displacement = return_displacement
        self.project_displacement = project_displacement

    # Hashing functions made static methods for encapsulation
    @staticmethod
    def fnv_hash_vec(arr):
        """
        FNV64-1A
        """
        assert arr.ndim == 2
        # Floor first for negative coordinates
        arr = arr.copy()
        arr = arr.astype(np.uint64, copy=False)
        hashed_arr = np.uint64(14695981039346656037) * np.ones(
            arr.shape[0], dtype=np.uint64
        )
        for j in range(arr.shape[1]):
            hashed_arr *= np.uint64(1099511628211)
            hashed_arr = np.bitwise_xor(hashed_arr, arr[:, j])
        return hashed_arr

    @staticmethod
    def ravel_hash_vec(arr):
        """
        Ravel the coordinates after subtracting the min coordinates.
        """
        assert arr.ndim == 2
        arr = arr.copy()
        arr -= arr.min(0)
        arr = arr.astype(np.uint64, copy=False)
        arr_max = arr.max(0).astype(np.uint64) + 1

        keys = np.zeros(arr.shape[0], dtype=np.uint64)
        # Fortran style indexing
        for j in range(arr.shape[1] - 1):
            keys += arr[:, j]
            keys *= arr_max[j + 1]
        keys += arr[:, -1]
        return keys

    def __call__(self, data_dict):
        assert "coord" in data_dict.keys()

        # Standard grid cell calculation
        scaled_coord = data_dict["coord"] / np.array(self.grid_size)
        grid_coord = np.floor(scaled_coord).astype(int)
        min_coord = grid_coord.min(0)
        grid_coord -= min_coord

        # The key identifies which voxel each point belongs to
        key = self.hash(grid_coord)

        if self.mode == "train":
            # --- MODIFIED SAMPLING LOGIC ---
            num_points = data_dict["coord"].shape[0]
            if self.preference_key is None:
                preferred_indices = np.arange(num_points)
            else:
                assert (
                    self.preference_key in data_dict
                ), f"Preference key '{self.preference_key}' not found in data_dict."
                preferred_indices = data_dict[self.preference_key]

            # 1. Create a boolean mask for preferred points
            is_preferred = np.zeros(num_points, dtype=bool)
            is_preferred[preferred_indices] = True

            # 2. Perform a multi-level sort. Sort by voxel (key), then by preference.
            # We sort by a descending preference so that True (1) comes before False (0).
            sort_priority = -is_preferred.astype(np.int8)
            idx_sort = np.lexsort((sort_priority, key))

            # 3. Find unique voxels and their point counts
            key_sort = key[idx_sort]
            _, inverse, count = np.unique(
                key_sort, return_inverse=True, return_counts=True
            )

            # 4. Determine sampling range for each voxel
            group_starts = np.insert(np.cumsum(count), 0, 0)[:-1]
            is_preferred_sorted = is_preferred[idx_sort]

            # Count preferred points in each voxel
            preferred_counts_per_voxel = np.add.reduceat(
                is_preferred_sorted.astype(int), group_starts
            )

            # If a voxel has preferred points, sample from them. Otherwise, sample from all points.
            voxel_has_preferred = preferred_counts_per_voxel > 0
            sampling_range = np.where(
                voxel_has_preferred, preferred_counts_per_voxel, count
            )

            # 5. Select one point from each voxel based on the calculated range
            if self.deterministic:
                idx_select = group_starts
            else:
                random_offsets = (np.random.rand(count.size) * sampling_range).astype(
                    np.int32
                )
                idx_select = group_starts + random_offsets
            idx_unique = idx_sort[idx_select]

            # --- END OF MODIFIED LOGIC ---

            # The rest of the logic remains the same as the original class
            if "sampled_index" in data_dict:
                idx_unique = np.unique(
                    np.append(idx_unique, data_dict["sampled_index"])
                )
                mask = np.zeros_like(data_dict["segment"]).astype(bool)
                mask[data_dict["sampled_index"]] = True
                data_dict["sampled_index"] = np.where(mask[idx_unique])[0]

            data_dict = index_operator(data_dict, idx_unique)

            if self.return_inverse:
                # Re-create the full inverse map for the original point cloud
                full_inverse_map = np.zeros(num_points, dtype=np.int32)
                full_inverse_map[idx_sort] = inverse
                data_dict["voxel_idx"] = full_inverse_map[idx_unique]
                data_dict["inverse"] = idx_unique

            if self.return_grid_coord:
                data_dict["grid_coord"] = grid_coord[idx_unique]

            if self.return_min_coord:
                data_dict["min_coord"] = (min_coord * np.array(self.grid_size)).reshape(
                    [1, 3]
                )

            if self.return_displacement:
                # Calculate displacement for all points and then select
                scaled_coord -= min_coord
                displacement = scaled_coord - grid_coord - 0.5
                if self.project_displacement and "normal" in data_dict:
                    displacement = np.sum(
                        displacement * data_dict["normal"][idx_unique],
                        axis=-1,
                        keepdims=True,
                    )
                data_dict["displacement"] = displacement[idx_unique]

            return data_dict

        elif self.mode == "test":  # Test mode logic is unchanged
            idx_sort = np.argsort(key)
            key_sort = key[idx_sort]
            _, inverse, count = np.unique(
                key_sort, return_inverse=True, return_counts=True
            )

            data_part_list = []
            for i in range(count.max()):
                idx_select = np.cumsum(np.insert(count, 0, 0)[0:-1]) + i % count
                idx_part = idx_sort[idx_select]
                data_part = index_operator(data_dict, idx_part, duplicate=True)

                if self.return_inverse:
                    data_part["inverse"] = inverse[idx_select]

                if self.return_grid_coord:
                    data_part["grid_coord"] = grid_coord[idx_part]

                if self.return_min_coord:
                    data_part["min_coord"] = (
                        min_coord * np.array(self.grid_size)
                    ).reshape([1, 3])

                if self.return_displacement:
                    scaled_coord -= min_coord
                    displacement = scaled_coord - grid_coord - 0.5
                    if self.project_displacement and "normal" in data_dict:
                        displacement = np.sum(
                            displacement * data_dict["normal"], axis=-1, keepdims=True
                        )
                    data_part["displacement"] = displacement[idx_part]

                data_part_list.append(data_part)
            return data_part_list
        else:
            raise NotImplementedError


@TRANSFORMS.register_module()
class CustomGridSample(GridSampleWithNonnullPreference):
    def __init__(self, extra_keys: list[str], *args, **kwargs):
        """Does what GridSample does, but also
        (1) has extra keys it samples, and
        (2) prefers to sample points with colors
        """
        super().__init__(*args, **kwargs)
        self.standard_keys = [
            "coord",
            "origin_coord",
            "color",
            "normal",
            "superpoint",
            "strength",
            "segment",
            "instance",
        ]
        self.extra_keys = extra_keys

    def __call__(self, data_dict: dict) -> dict:
        index_valid_keys = data_dict.get("index_valid_keys", None)
        if index_valid_keys is None:
            index_valid_keys = self.standard_keys
        index_valid_keys = index_valid_keys + self.extra_keys
        index_valid_keys = list(set(index_valid_keys))
        data_dict["index_valid_keys"] = index_valid_keys

        output = super().__call__(data_dict=data_dict)
        return output


@TRANSFORMS.register_module()
class GridSampleGroundInRadius(object):
    def __init__(
        self,
        radius_2d: float,
        center: tuple[float, float],
        ground_tolerance: float,
        grid_size: float | list[float],
        extra_sample_keys: list[str],
        index_keys: dict[str, str],
    ):
        """Does essentially what GridSample does, but also
        (1) only for points within a certain radius in 2D.
        (2) also deals with keys that index into the coord array
        """
        super().__init__()
        self.radius_2d = radius_2d
        self.center = np.array(center)
        self.ground_tolerance = ground_tolerance
        self.grid_size = np.array(grid_size)
        self.standard_keys = [
            "coord",
            "color",
            "normal",
            "superpoint",
            "strength",
            "segment",
            "instance",
        ]
        self.extra_keys = extra_sample_keys
        self.index_keys = index_keys

    def __call__(self, data_dict: dict) -> dict:
        """
        Applies grid sampling only to points within a 2D radius.
        """
        assert "coord" in data_dict.keys()

        # add extra keys to index_valid_keys
        index_valid_keys = data_dict.get("index_valid_keys", self.standard_keys)
        index_valid_keys = index_valid_keys + self.extra_keys
        data_dict["index_valid_keys"] = index_valid_keys

        coord = data_dict["coord"]

        # 1. Partition points based on the 2D radius
        coord_2d = coord[:, :2].copy()
        coord_2d = coord_2d - self.center
        dist_sq_2d = (coord_2d**2).sum(axis=1)
        mask_in_radius = dist_sq_2d < self.radius_2d**2

        # a. Create a histogram of the z-coordinates.
        # The number of bins determines your vertical resolution. 100-200 is often a good start.
        coord_in_radius = coord[mask_in_radius]
        z_coords = coord_in_radius[:, 2]
        # Use np.histogram to get the counts and bin edges
        counts, bin_edges = np.histogram(z_coords, bins=200)

        # b. Find the count of the absolute biggest cluster (likely the ground)
        peak_idx = np.argmax(counts)
        ground_z_mode = (bin_edges[peak_idx] + bin_edges[peak_idx + 1]) / 2
        ground_mask = np.abs(coord[:, 2] - ground_z_mode) < self.ground_tolerance

        mask_in = mask_in_radius & ground_mask

        idx_in = np.where(mask_in)[0]
        idx_out = np.where(~mask_in)[0]

        if idx_in.size == 0:
            return data_dict

        # Create a new temporary dictionary for points within the radius
        # by using duplicate=True. This preserves the original data_dict.
        in_data = index_operator(data_dict, idx_in, duplicate=True)

        # 2. Perform grid sampling on the 'in-radius' subset
        coord_in = in_data["coord"]
        scaled_coord = coord_in / self.grid_size
        grid_coord = np.floor(scaled_coord).astype(int)

        min_coord = grid_coord.min(0)
        grid_coord -= min_coord

        key = self.fnv_hash_vec(grid_coord)
        idx_sort = np.argsort(key)
        key_sort = key[idx_sort]

        _, count = np.unique(key_sort, return_counts=True)
        idx_start = np.cumsum(np.insert(count, 0, 0)[:-1])
        idx_rand_offset = np.random.randint(0, count.max(), count.size) % count

        idx_select_relative = idx_start + idx_rand_offset
        idx_unique_relative = idx_sort[idx_select_relative]

        # 3. Map the sampled indices back to the original full point cloud indices
        # These are the indices we sample from the in_radius points.
        idx_sampled_final = idx_in[idx_unique_relative]

        # 4. Combine sampled points with points outside the radius
        # These are not the original indices from outside of the radius,
        # plus the samples ones from inside, giving us the final indices.
        final_indices = np.concatenate((idx_sampled_final, idx_out))
        final_indices.sort()

        # 5. Create the final data_dict using the combined indices.
        # Using duplicate=True is safer to avoid side effects on the input dict.
        final_data = index_operator(data_dict, final_indices, duplicate=True)

        # Finally, we need to deal with the index keys.
        for index_key, indexed_key in self.index_keys.items():
            if index_key not in data_dict:
                raise KeyError(
                    f"Index key '{index_key}' not found in data_dict. "
                    "Please ensure it is present before applying GridSampleInRadius."
                )
            # We need to map the original indices to the new sampled indices.
            original_index = data_dict[index_key]
            original_indexed_values = data_dict[indexed_key]
            original_mask = np.zeros((original_indexed_values.shape[0],), dtype=bool)
            original_mask[original_index] = True
            new_mask = original_mask[final_indices]
            new_indices = np.argwhere(new_mask).flatten()
            final_data[index_key] = new_indices

        del final_data["index_valid_keys"]

        return final_data

    @staticmethod
    def fnv_hash_vec(arr):
        """
        FNV64-1A
        """
        assert arr.ndim == 2
        # Floor first for negative coordinates
        arr = arr.copy()
        arr = arr.astype(np.uint64, copy=False)
        hashed_arr = np.uint64(14695981039346656037) * np.ones(
            arr.shape[0], dtype=np.uint64
        )
        for j in range(arr.shape[1]):
            hashed_arr *= np.uint64(1099511628211)
            hashed_arr = np.bitwise_xor(hashed_arr, arr[:, j])
        return hashed_arr


@TRANSFORMS.register_module()
class FeatureTranslation(object):
    def __init__(self, feature_key: str, p: float = 0.95, max_translation: float = 0.2):
        """Translates the features in the feature_key by a random vector in the range of
        (-max_translation, max_translation).

        Args:
            feature_key (str): The key in the data_dict that contains the features to be translated.
            p (float, optional): Probability of applying the translation. Defaults to 0.95.
            max_translation (float, optional): Maximum translation value for each feature.
        """
        self.feature_key = feature_key
        self.p = p
        self.max_translation = max_translation

    def __call__(self, data_dict):
        if self.feature_key in data_dict.keys() and np.random.rand() < self.p:
            # Create noise vector between 0 and 1 (same for all features)
            translation = np.random.rand(1, data_dict[self.feature_key].shape[1])
            # Scale to (-0.5, 0.5) and multiply by max_translation
            # This ensures that the translation is within the specified range
            translation = (translation - 0.5) * 2
            translation = translation * self.max_translation
            data_dict[self.feature_key] += translation
        return data_dict


@TRANSFORMS.register_module()
class FeatureJitter(object):
    def __init__(
        self,
        feature_key: str,
        sigma: float = 0.05,
        max_jitter: float = 0.15,
        p: float = 0.95,
    ):
        """Applies Gaussian jitter to the features in the feature_key.

        Args:
            feature_key (str): The key in the data_dict that contains the features to be jittered.
            sigma (float, optional): Standard deviation of the Gaussian noise to be added. Defaults to 0.05.
            max_jitter (float, optional): Maximum absolute value of the jitter to be applied. Defaults to 0.15.
            p (float, optional): Probability of applying the jitter. Defaults to 0.95.
        """
        assert max_jitter > 0
        self.feature_key = feature_key
        self.sigma = sigma
        self.max_jitter = max_jitter
        self.p = p

    def __call__(self, data_dict):
        if self.feature_key in data_dict.keys() and np.random.rand() < self.p:
            jitter = np.random.randn(*data_dict[self.feature_key].shape)
            jitter = self.sigma * jitter
            jitter = np.clip(jitter, -self.max_jitter, self.max_jitter)
            data_dict[self.feature_key] += jitter
        return data_dict


@TRANSFORMS.register_module()
class FeatureFade(object):
    def __init__(self, feature_key: str, p: float = 0.2, fade_ratio: float = 0.3):
        """Applies a fading effect to the features in the feature_key.

        Args:
            feature_key (str): The key in the data_dict that contains the features to be faded.
            p (float, optional): Probability of applying the fade effect. Defaults to 0.2.
            fade_ratio (float, optional): Ratio by which to fade the features. Defaults to 0.3.
        """
        self.feature_key = feature_key
        self.p = p
        self.fade_ratio = fade_ratio

    def __call__(self, data_dict):
        if self.feature_key in data_dict.keys() and np.random.rand() < self.p:
            data_dict[self.feature_key] *= self.fade_ratio
        return data_dict


@TRANSFORMS.register_module()
class NormalizeFeatures(object):
    def __init__(self, feature_key: str):
        """Normalizes the features in the feature_key to standard normal distribution.

        Args:
            feature_key (str): The key in the data_dict that contains the features to be normalized.
        """
        self.feature_key = feature_key

    def __call__(self, data_dict):
        if self.feature_key not in data_dict:
            warnings.warn(
                f"Feature key '{self.feature_key}' not found in data_dict. Skipping normalization."
            )
            return data_dict

        features = data_dict[self.feature_key]
        nonzero_mask = (features != 0).any(axis=-1)
        nonzero_features = features[nonzero_mask]

        mean = np.mean(nonzero_features, axis=0)
        std = np.std(nonzero_features, axis=0) + 1e-10
        normalized_features = (nonzero_features - mean) / std
        features[nonzero_mask] = normalized_features
        data_dict[self.feature_key] = features
        return data_dict


@TRANSFORMS.register_module()
class ComposeExisting(object):
    def __init__(self, transforms: list):
        self.transforms = transforms

    def __call__(self, data_dict):
        for t in self.transforms:
            data_dict = t(data_dict)
        return data_dict


@TRANSFORMS.register_module()
class RenameKeys(object):
    def __init__(self, keys_dict: dict[str, str], strict: bool = False):
        """Renames keys in the data_dict according to the provided mapping.

        Args:
            keys_dict (dict[str, str]): A dictionary mapping old keys to new keys.
            strict (bool, optional): If True, raises an error for missing keys. Defaults to False.
        """
        self.keys_dict = keys_dict
        self.strict = strict

    def __call__(self, data_dict):
        for old_key, new_key in self.keys_dict.items():
            if new_key in data_dict:
                continue
            if old_key in data_dict:
                data_dict[new_key] = data_dict.pop(old_key)
            elif self.strict:
                raise KeyError(f"Key '{old_key}' not found in data_dict.")
        return data_dict


@TRANSFORMS.register_module()
class ZCenterShift(object):
    def __init__(self, z: int = 0):
        self.z = z

    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            xy_coord = data_dict["coord"][:, :2]
            x_min, y_min = xy_coord.min(axis=0)
            x_max, y_max = xy_coord.max(axis=0)
            shift = [(x_min + x_max) / 2, (y_min + y_max) / 2, self.z]
            data_dict["coord"] -= shift
        return data_dict


def orient_normals_towards_viewpoint(
    coord: np.ndarray,
    normal: np.ndarray,
    viewpoint: np.ndarray | None = None,
    inplace: bool = True,
):
    if viewpoint is None:
        viewpoint = np.array([0.0, 0.0, 0.0])
    # Vectors from points to the viewpoint
    view_vectors = viewpoint - coord
    # Calculate dot product between normals and view vectors
    dot_products = np.einsum("ij,ij->i", normal, view_vectors)
    indices_to_flip = np.where(dot_products < 0)
    # Flip normals that point away from the viewpoint
    if not inplace:
        normal = normal.copy()
    normal[indices_to_flip] *= -1
    return normal


@TRANSFORMS.register_module()
class OrientNormals(object):
    def __init__(self, camera_location: list[float] | None = None):
        if camera_location is None:
            self.camera_location = [0.0, 0.0, 0.0]
        else:
            camera_location = np.array(camera_location)
        self.camera_location = camera_location

    def __call__(self, data_dict):
        if "coord" not in data_dict or "normal" not in data_dict:
            return data_dict

        coord = data_dict["coord"]
        normal = data_dict["normal"]
        oriented_normals = orient_normals_towards_viewpoint(
            coord, normal, self.camera_location
        )
        data_dict["normal"] = oriented_normals

        return data_dict


@TRANSFORMS.register_module()
class ShiftAndOrientNormals(object):
    def __init__(self, x: int = 0, y: int = 0, z: int = 0):
        self.x = x
        self.y = y
        self.z = z

    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            shift = np.array([self.x, self.y, self.z])
            data_dict["coord"] -= shift

        if "coord" not in data_dict or "normal" not in data_dict:
            return data_dict

        # Orient normals to center
        coord = data_dict["coord"]
        normal = data_dict["normal"]
        oriented_normals = orient_normals_towards_viewpoint(coord, normal)
        data_dict["normal"] = oriented_normals

        return data_dict


@TRANSFORMS.register_module()
class FullCenterShift(object):
    def __init__(self):
        pass

    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            x_min, y_min, z_min = data_dict["coord"].min(axis=0)
            x_max, y_max, z_max = data_dict["coord"].max(axis=0)
            shift = [(x_min + x_max) / 2, (y_min + y_max) / 2, (z_min + z_max) / 2]
            data_dict["coord"] -= shift
        return data_dict


@TRANSFORMS.register_module()
class CenterShiftAndOrientNormals(object):
    def __init__(self, apply_z=True):
        self.apply_z = apply_z

    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            x_min, y_min, z_min = data_dict["coord"].min(axis=0)
            x_max, y_max, _ = data_dict["coord"].max(axis=0)
            if self.apply_z:
                shift = [(x_min + x_max) / 2, (y_min + y_max) / 2, z_min]
            else:
                shift = [(x_min + x_max) / 2, (y_min + y_max) / 2, 0]
            data_dict["coord"] -= shift

        if "coord" not in data_dict or "normal" not in data_dict:
            return data_dict

        # Orient normals to center
        coord = data_dict["coord"]
        normal = data_dict["normal"]
        oriented_normals = orient_normals_towards_viewpoint(coord, normal)
        data_dict["normal"] = oriented_normals

        return data_dict


@TRANSFORMS.register_module()
class CenterShiftAboveGround(object):
    def __init__(self, z_above_ground: int = 1.0):
        self.z_above_ground = z_above_ground

    def __call__(self, data_dict):
        if "coord" not in data_dict:
            raise KeyError(
                "CenterShiftAboveGround: 'coord' key must be present in data_dict."
            )

        coord = data_dict["coord"]
        if coord.size == 0:
            raise SkipSampleError(
                "CenterShiftAboveGroundAndOrientNormals: empty point cloud"
            )
        x_min, y_min, _ = coord.min(axis=0)
        x_max, y_max, _ = coord.max(axis=0)

        # Find the ground z
        # a. Create a histogram of the z-coordinates.
        # The number of bins determines your vertical resolution. 100-200 is often a good start.
        z_coord = coord[:, 2]
        # Use np.histogram to get the counts and bin edges
        counts, bin_edges = np.histogram(z_coord, bins=200)

        # b. Find the count of the absolute biggest cluster (likely the ground)
        peak_idx = np.argmax(counts)
        ground_z_mode = (bin_edges[peak_idx] + bin_edges[peak_idx + 1]) / 2
        z_shift = ground_z_mode + self.z_above_ground

        shift = [(x_min + x_max) / 2, (y_min + y_max) / 2, z_shift]
        data_dict["coord"] -= shift
        return data_dict


@TRANSFORMS.register_module()
class CenterShiftAboveGroundAndOrientNormals(object):
    def __init__(self, z_above_ground: int):
        self.shift_and_orient = ShiftAndOrientNormals()
        self.z_above_ground = z_above_ground

    def __call__(self, data_dict):
        if "coord" not in data_dict or "normal" not in data_dict:
            raise KeyError(
                "Both 'coord' and 'normal' must be present in data_dict for CenterShiftAboveGroundAndOrientNormals."
            )

        coord = data_dict["coord"]
        if coord.size == 0:
            raise SkipSampleError(
                "CenterShiftAboveGroundAndOrientNormals: empty point cloud"
            )
        x_min, y_min, _ = coord.min(axis=0)
        x_max, y_max, _ = coord.max(axis=0)

        # Find the ground z
        # a. Create a histogram of the z-coordinates.
        # The number of bins determines your vertical resolution. 100-200 is often a good start.
        z_coord = coord[:, 2]
        # Use np.histogram to get the counts and bin edges
        counts, bin_edges = np.histogram(z_coord, bins=200)

        # b. Find the count of the absolute biggest cluster (likely the ground)
        peak_idx = np.argmax(counts)
        ground_z_mode = (bin_edges[peak_idx] + bin_edges[peak_idx + 1]) / 2
        z_shift = ground_z_mode + self.z_above_ground

        shift = [(x_min + x_max) / 2, (y_min + y_max) / 2, z_shift]
        data_dict["coord"] -= shift

        # Orient normals to center
        coord = data_dict["coord"]
        normal = data_dict["normal"]
        oriented_normals = orient_normals_towards_viewpoint(coord, normal)
        data_dict["normal"] = oriented_normals

        return data_dict


@TRANSFORMS.register_module()
class ShiftAboveGroundAndOrientNormals(object):
    def __init__(self, z_above_ground: int):
        self.shift_and_orient = ShiftAndOrientNormals()
        self.z_above_ground = z_above_ground

    def __call__(self, data_dict):
        if "coord" not in data_dict or "normal" not in data_dict:
            raise KeyError(
                "Both 'coord' and 'normal' must be present in data_dict for CenterShiftAboveGroundAndOrientNormals."
            )

        coord = data_dict["coord"]

        # Find the ground z
        # a. Create a histogram of the z-coordinates.
        # The number of bins determines your vertical resolution. 100-200 is often a good start.
        z_coord = coord[:, 2]
        # Use np.histogram to get the counts and bin edges
        counts, bin_edges = np.histogram(z_coord, bins=200)

        # b. Find the count of the absolute biggest cluster (likely the ground)
        peak_idx = np.argmax(counts)
        ground_z_mode = (bin_edges[peak_idx] + bin_edges[peak_idx + 1]) / 2
        z_shift = ground_z_mode + self.z_above_ground

        shift = [0, 0, z_shift]
        data_dict["coord"] -= shift

        # Orient normals to center
        coord = data_dict["coord"]
        normal = data_dict["normal"]
        oriented_normals = orient_normals_towards_viewpoint(coord, normal)
        data_dict["normal"] = oriented_normals

        return data_dict


@dataclass
class CosineSchedulerBox:
    start_value: float
    base_value: float
    final_value: float
    warmup_ratio: float

    def to_scheduler(self, total_steps: int, current_step: int):
        warmup_iters = int(total_steps * self.warmup_ratio)
        scheduler = CosineScheduler(
            start_value=self.start_value,
            base_value=self.base_value,
            final_value=self.final_value,
            warmup_iters=warmup_iters,
            total_iters=total_steps,
        )
        scheduler.iter = current_step
        return scheduler


@TRANSFORMS.register_module()
class AdjustableMultiViewGenerator(object):
    def __init__(
        self,
        global_shared_transform: list,
        full_transform: list,
        global_transform: list,
        local_transform: list,
        keep_original_view_keys: bool,
        split: str,
        curriculum: dict[str, dict[str, int]],
        grid_size: float,
        max_size: int = 65536,
        center_height_scale: tuple[float, float] = (0, 1),
        shared_global_view: bool = False,
        view_keys: tuple[str, ...] = ("coord", "origin_coord", "color", "normal"),
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.global_shared_transform = Compose(global_shared_transform)
        self.full_transform = Compose(full_transform)
        self.global_transform = Compose(global_transform)
        self.local_transform = Compose(local_transform)
        self.keep_original_view_keys = keep_original_view_keys
        self.split = split
        self.curriculum = OmegaConf.create(curriculum)
        self.global_view_num = self.curriculum.num_global_view
        self.local_view_num = self.curriculum.num_local_view
        self.max_size = max_size
        self.center_height_scale = center_height_scale
        self.shared_global_view = shared_global_view
        self.view_keys = view_keys
        assert "coord" in view_keys

        # Setup sparsity
        self.sparsity_cfg = self.curriculum["sparsity"]
        self.grid_size = grid_size

        # Setup schedulers
        if self.split == "train":
            min_global_view_scale_scheduler_dict = CosineSchedulerBox(
                start_value=self.curriculum["global"].view_scale.min.start,
                base_value=self.curriculum["global"].view_scale.min.base,
                final_value=self.curriculum["global"].view_scale.min.final,
                warmup_ratio=self.curriculum["global"].view_scale.min.warmup_ratio,
            )
            max_global_view_scale_scheduler_dict = CosineSchedulerBox(
                start_value=self.curriculum["global"].view_scale.max.start,
                base_value=self.curriculum["global"].view_scale.max.base,
                final_value=self.curriculum["global"].view_scale.max.final,
                warmup_ratio=self.curriculum["global"].view_scale.max.warmup_ratio,
            )
            global_mask_size_scheduler_dict = CosineSchedulerBox(
                start_value=self.curriculum["global"].mask.size.start,
                base_value=self.curriculum["global"].mask.size.base,
                final_value=self.curriculum["global"].mask.size.final,
                warmup_ratio=self.curriculum["global"].mask.size.warmup_ratio,
            )
            global_mask_ratio_scheduler_dict = CosineSchedulerBox(
                start_value=self.curriculum["global"].mask.ratio.start,
                base_value=self.curriculum["global"].mask.ratio.base,
                final_value=self.curriculum["global"].mask.ratio.final,
                warmup_ratio=self.curriculum["global"].mask.ratio.warmup_ratio,
            )
            global_mask_jitter_scheduler_dict = CosineSchedulerBox(
                start_value=self.curriculum["global"].mask.jitter.start,
                base_value=self.curriculum["global"].mask.jitter.base,
                final_value=self.curriculum["global"].mask.jitter.final,
                warmup_ratio=self.curriculum["global"].mask.jitter.warmup_ratio,
            )
            min_global_sparsity_scheduler_dict = CosineSchedulerBox(
                start_value=self.curriculum["global"].sparsity.min.start,
                base_value=self.curriculum["global"].sparsity.min.base,
                final_value=self.curriculum["global"].sparsity.min.final,
                warmup_ratio=self.curriculum["global"].sparsity.min.warmup_ratio,
            )
            max_global_sparsity_scheduler_dict = CosineSchedulerBox(
                start_value=self.curriculum["global"].sparsity.max.start,
                base_value=self.curriculum["global"].sparsity.max.base,
                final_value=self.curriculum["global"].sparsity.max.final,
                warmup_ratio=self.curriculum["global"].sparsity.max.warmup_ratio,
            )
            min_local_view_scale_scheduler_dict = CosineSchedulerBox(
                start_value=self.curriculum.local.view_scale.min.start,
                base_value=self.curriculum.local.view_scale.min.base,
                final_value=self.curriculum.local.view_scale.min.final,
                warmup_ratio=self.curriculum.local.view_scale.min.warmup_ratio,
            )
            max_local_view_scale_scheduler_dict = CosineSchedulerBox(
                start_value=self.curriculum.local.view_scale.max.start,
                base_value=self.curriculum.local.view_scale.max.base,
                final_value=self.curriculum.local.view_scale.max.final,
                warmup_ratio=self.curriculum.local.view_scale.max.warmup_ratio,
            )
            min_local_sparsity_scheduler_dict = CosineSchedulerBox(
                start_value=self.curriculum.local.sparsity.min.start,
                base_value=self.curriculum.local.sparsity.min.base,
                final_value=self.curriculum.local.sparsity.min.final,
                warmup_ratio=self.curriculum.local.sparsity.min.warmup_ratio,
            )
            max_local_sparsity_scheduler_dict = CosineSchedulerBox(
                start_value=self.curriculum.local.sparsity.max.start,
                base_value=self.curriculum.local.sparsity.max.base,
                final_value=self.curriculum.local.sparsity.max.final,
                warmup_ratio=self.curriculum.local.sparsity.max.warmup_ratio,
            )
        elif split == "val":
            min_global_view_scale_scheduler_dict = CosineSchedulerBox(
                start_value=self.curriculum["global"].view_scale.min.validation,
                base_value=self.curriculum["global"].view_scale.min.validation,
                final_value=self.curriculum["global"].view_scale.min.validation,
                warmup_ratio=0.0,
            )
            max_global_view_scale_scheduler_dict = CosineSchedulerBox(
                start_value=self.curriculum["global"].view_scale.max.validation,
                base_value=self.curriculum["global"].view_scale.max.validation,
                final_value=self.curriculum["global"].view_scale.max.validation,
                warmup_ratio=0.0,
            )
            global_mask_size_scheduler_dict = CosineSchedulerBox(
                start_value=self.curriculum["global"].mask.size.validation,
                base_value=self.curriculum["global"].mask.size.validation,
                final_value=self.curriculum["global"].mask.size.validation,
                warmup_ratio=0.0,
            )
            global_mask_ratio_scheduler_dict = CosineSchedulerBox(
                start_value=self.curriculum["global"].mask.ratio.validation,
                base_value=self.curriculum["global"].mask.ratio.validation,
                final_value=self.curriculum["global"].mask.ratio.validation,
                warmup_ratio=0.0,
            )
            global_mask_jitter_scheduler_dict = CosineSchedulerBox(
                start_value=self.curriculum["global"].mask.jitter.validation,
                base_value=self.curriculum["global"].mask.jitter.base,
                final_value=self.curriculum["global"].mask.jitter.final,
                warmup_ratio=0.0,
            )
            min_global_sparsity_scheduler_dict = CosineSchedulerBox(
                start_value=self.curriculum["global"].sparsity.min.validation,
                base_value=self.curriculum["global"].sparsity.min.validation,
                final_value=self.curriculum["global"].sparsity.min.validation,
                warmup_ratio=0.0,
            )
            max_global_sparsity_scheduler_dict = CosineSchedulerBox(
                start_value=self.curriculum["global"].sparsity.max.validation,
                base_value=self.curriculum["global"].sparsity.max.validation,
                final_value=self.curriculum["global"].sparsity.max.validation,
                warmup_ratio=0.0,
            )
            min_local_view_scale_scheduler_dict = CosineSchedulerBox(
                start_value=self.curriculum.local.view_scale.min.validation,
                base_value=self.curriculum.local.view_scale.min.validation,
                final_value=self.curriculum.local.view_scale.min.validation,
                warmup_ratio=0.0,
            )
            max_local_view_scale_scheduler_dict = CosineSchedulerBox(
                start_value=self.curriculum.local.view_scale.max.validation,
                base_value=self.curriculum.local.view_scale.max.validation,
                final_value=self.curriculum.local.view_scale.max.validation,
                warmup_ratio=0.0,
            )
            min_local_sparsity_scheduler_dict = CosineSchedulerBox(
                start_value=self.curriculum.local.sparsity.min.validation,
                base_value=self.curriculum.local.sparsity.min.validation,
                final_value=self.curriculum.local.sparsity.min.validation,
                warmup_ratio=0.0,
            )
            max_local_sparsity_scheduler_dict = CosineSchedulerBox(
                start_value=self.curriculum.local.sparsity.max.validation,
                base_value=self.curriculum.local.sparsity.max.validation,
                final_value=self.curriculum.local.sparsity.max.validation,
                warmup_ratio=0.0,
            )
        else:
            raise ValueError(f"Unknown split: {self.split}")

        self._scheduler_boxes = {
            "global": dict(
                view_scale=dict(
                    min=min_global_view_scale_scheduler_dict,
                    max=max_global_view_scale_scheduler_dict,
                ),
                mask=dict(
                    size=global_mask_size_scheduler_dict,
                    ratio=global_mask_ratio_scheduler_dict,
                    jitter=global_mask_jitter_scheduler_dict,
                ),
                sparsity=dict(
                    min=min_global_sparsity_scheduler_dict,
                    max=max_global_sparsity_scheduler_dict,
                ),
            ),
            "local": dict(
                view_scale=dict(
                    min=min_local_view_scale_scheduler_dict,
                    max=max_local_view_scale_scheduler_dict,
                ),
                sparsity=dict(
                    min=min_local_sparsity_scheduler_dict,
                    max=max_local_sparsity_scheduler_dict,
                ),
            ),
        }

        self.schedulers = None
        self.final_scheduler_values = deep_map_dict(
            d=copy.deepcopy(self._scheduler_boxes),
            func=lambda sched: sched.final_value,
        )

    def setup_schedulers(self, total_steps: int, current_step: int):
        schedulers = deep_map_dict(
            d=self._scheduler_boxes,
            func=lambda box: box.to_scheduler(
                total_steps=total_steps, current_step=current_step
            ),
        )
        self.schedulers = schedulers

    AnyScheduler = CosineScheduler

    def get_scheduler_values(self) -> dict:
        """Gets the current values of all schedulers without stepping them.
        Fallbacks to final values if schedulers are not set up.

        Returns:
            dict: The current values of all schedulers.
        """
        if self.schedulers is None:
            return self.final_scheduler_values

        value_dict = deep_map_dict(
            d=self.schedulers, func=lambda sched: sched.get(sched.iter)
        )
        return value_dict

    def get_final_scheduler_values(self) -> dict:
        return self.final_scheduler_values

    def step_schedulers(self) -> dict:
        """Steps all schedulers and returns their current values.

        Returns:
            dict: The current values of all schedulers.
        """
        value_dict = deep_map_dict(d=self.schedulers, func=lambda sched: sched.step())
        return value_dict

    def get_view(self, point, center, scale):
        coord = point["coord"]
        max_size = min(self.max_size, coord.shape[0])
        scale_val = np.random.uniform(*scale)
        size = int(scale_val * max_size)
        index = np.argsort(np.sum(np.square(coord - center), axis=-1))[:size]
        view = dict(index=index)
        for key in point.keys():
            if key in self.view_keys:
                view[key] = point[key][index]

        if "index_valid_keys" in point.keys():
            # inherit index_valid_keys from point
            view["index_valid_keys"] = point["index_valid_keys"]

        return view, scale_val

    # Hashing functions made static methods for encapsulation
    @staticmethod
    def hash(arr):
        """
        FNV64-1A
        """
        assert arr.ndim == 2
        # Floor first for negative coordinates
        arr = arr.copy()
        arr = arr.astype(np.uint64, copy=False)
        hashed_arr = np.uint64(14695981039346656037) * np.ones(
            arr.shape[0], dtype=np.uint64
        )
        for j in range(arr.shape[1]):
            hashed_arr *= np.uint64(1099511628211)
            hashed_arr = np.bitwise_xor(hashed_arr, arr[:, j])
        return hashed_arr

    def generate_sparsity_mask(
        self, coord: np.ndarray, sparsity_ratio: float, return_indices: bool = False
    ) -> np.ndarray:
        grid_size = self.grid_size
        sparsity_type = self.sparsity_cfg["type"]

        # Handle the "full" sparsity type (aka no sparsity)
        if sparsity_type == "full":
            assert sparsity_ratio == 1.0
            if return_indices:
                indices = np.arange(coord.shape[0])
                return indices
            else:
                mask = np.full(coord.shape[0], True, dtype=bool)
                return mask

        num_points = coord.shape[0]
        if sparsity_type == "uniform":
            # Uniformly randomly sample points to create a sparsity mask
            num_to_keep = int(num_points * sparsity_ratio)
            keep_indices = np.random.choice(num_points, num_to_keep, replace=False)
        elif sparsity_type == "voxel":
            # We take the sparsity ratio to mean the ratio of number of points
            # after sparsification to before sparsification (if the points were dense)
            scaling_factor = self.sparsity_cfg["scaling_factor"]
            new_grid_size = grid_size / sparsity_ratio ** (1 / scaling_factor)
            scaled_coord = coord / np.array(new_grid_size)
            grid_coord = np.floor(scaled_coord).astype(int)
            min_coord = grid_coord.min(0)
            grid_coord -= min_coord
            key = self.hash(grid_coord)
            _, keep_indices = np.unique(key, return_index=True)
        else:
            raise ValueError(f"Unknown sparsity type: {sparsity_type}")

        if return_indices:
            return keep_indices
        else:
            mask = np.zeros(num_points, dtype=bool)
            mask[keep_indices] = True
            return mask

    def __call__(self, data_dict):
        # Get the current scheduler values
        scheduler_values = self.get_scheduler_values()
        global_view_scale_range = (
            scheduler_values["global"]["view_scale"]["min"],
            scheduler_values["global"]["view_scale"]["max"],
        )
        global_sparsity_range = (
            scheduler_values["global"]["sparsity"]["min"],
            scheduler_values["global"]["sparsity"]["max"],
        )
        local_view_scale_range = (
            scheduler_values["local"]["view_scale"]["min"],
            scheduler_values["local"]["view_scale"]["max"],
        )
        local_sparsity_range = (
            scheduler_values["local"]["sparsity"]["min"],
            scheduler_values["local"]["sparsity"]["max"],
        )
        scheduler_meta_dict = {
            "split": self.split,
            "global": {
                "view_scale_range": global_view_scale_range,
                "sparsity_range": global_sparsity_range,
            },
            "local": {
                "view_scale_range": local_view_scale_range,
                "sparsity_range": local_sparsity_range,
            },
        }

        if self.keep_original_view_keys:
            full_dict = {
                k: v.copy() for k, v in data_dict.items() if k in self.view_keys
            }
            full_offset = data_dict["coord"].shape[0]
            full_dict["offset"] = np.array([full_offset], dtype=np.int32)

            full_dict = self.full_transform(full_dict)
            full_dict = {f"full_{k}": v for k, v in full_dict.items()}

        else:
            full_dict = {}

        coord = data_dict["coord"]
        point = self.global_shared_transform(copy.deepcopy(data_dict))
        z_min = coord[:, 2].min()
        z_max = coord[:, 2].max()
        z_min_ = z_min + (z_max - z_min) * self.center_height_scale[0]
        z_max_ = z_min + (z_max - z_min) * self.center_height_scale[1]
        center_mask = np.logical_and(coord[:, 2] >= z_min_, coord[:, 2] <= z_max_)
        # get major global view
        major_center = coord[np.random.choice(np.where(center_mask)[0])]
        major_view, major_scale_val = self.get_view(
            point, major_center, global_view_scale_range
        )
        scheduler_meta_dict["global"]["major_view_scale"] = major_scale_val
        major_coord = major_view["coord"]
        # get global views: restrict the center of left global view within the major global view
        if not self.shared_global_view:
            global_views = [
                self.get_view(
                    point=point,
                    center=major_coord[np.random.randint(major_coord.shape[0])],
                    scale=global_view_scale_range,
                )
                for _ in range(self.global_view_num - 1)
            ]
            # Extract and store the scales of the global views
            global_view_scales = [view[1] for view in global_views]
            scheduler_meta_dict["global"]["view_scales"] = global_view_scales
            # Restrict to only the view data, discard scales
            global_views = [view[0] for view in global_views]
        else:
            global_views = [
                {key: value.copy() for key, value in major_view.items()}
                for _ in range(self.global_view_num - 1)
            ]

        global_views = [major_view] + global_views

        # get local views: restrict the center of local view within the major global view
        cover_mask = np.zeros_like(major_view["index"], dtype=bool)
        local_views = []
        local_view_scales = []
        local_sparsity_ratios = []
        for _ in range(self.local_view_num):
            if sum(~cover_mask) == 0:
                # reset cover mask if all points are sampled
                cover_mask[:] = False
            # --- Get local view ---
            local_view, local_view_scale = self.get_view(
                point=data_dict,
                center=major_coord[np.random.choice(np.where(~cover_mask)[0])],
                scale=local_view_scale_range,
            )
            local_view_scales.append(local_view_scale)

            # --- Apply sparsity to local views ---
            sparsity_ratio = np.random.uniform(*local_sparsity_range)
            local_sparsity_ratios.append(sparsity_ratio)
            local_coord = local_view["coord"]
            subsample_indices = self.generate_sparsity_mask(
                coord=local_coord, sparsity_ratio=sparsity_ratio, return_indices=True
            )

            # Apply subsampling to all keys in the view
            for key in list(local_view.keys()):  # Iterate over a copy of keys
                if key in self.view_keys or key == "index":
                    local_view[key] = local_view[key][subsample_indices]

            # --- Organize local view ---
            local_views.append(local_view)
            cover_mask[np.isin(major_view["index"], local_view["index"])] = True

        scheduler_meta_dict["local"]["view_scales"] = local_view_scales
        scheduler_meta_dict["local"]["sparsity_ratios"] = local_sparsity_ratios

        # augmentation and concat
        view_dict = {}
        global_sparsity_ratios = []
        for global_view in global_views:
            global_view.pop("index")
            global_view = self.global_transform(global_view)

            # Generate the boolean mask for this view
            sparsity_ratio = np.random.uniform(*global_sparsity_range)
            global_sparsity_ratios.append(sparsity_ratio)
            global_coord = global_view["coord"]
            global_sparsity_mask = self.generate_sparsity_mask(
                coord=global_coord, sparsity_ratio=sparsity_ratio
            )

            # Append the mask to the view_dict
            if "global_sparsity_mask" in view_dict:
                view_dict["global_sparsity_mask"].append(global_sparsity_mask)
            else:
                view_dict["global_sparsity_mask"] = [global_sparsity_mask]

            # Append the global view data to the view_dict
            for key in self.view_keys:
                if f"global_{key}" in view_dict.keys():
                    view_dict[f"global_{key}"].append(global_view[key])
                else:
                    view_dict[f"global_{key}"] = [global_view[key]]
        scheduler_meta_dict["global"]["sparsity_ratios"] = global_sparsity_ratios

        view_dict["global_offset"] = np.cumsum(
            [data.shape[0] for data in view_dict["global_coord"]]
        )
        for local_view in local_views:
            local_view.pop("index")
            local_view = self.local_transform(local_view)
            for key in self.view_keys:
                if f"local_{key}" in view_dict.keys():
                    view_dict[f"local_{key}"].append(local_view[key])
                else:
                    view_dict[f"local_{key}"] = [local_view[key]]
        view_dict["local_offset"] = np.cumsum(
            [data.shape[0] for data in view_dict["local_coord"]]
        )
        for key in view_dict.keys():
            if "offset" not in key:
                view_dict[key] = np.concatenate(view_dict[key], axis=0)
        data_dict.update(view_dict)

        data_dict["viewgen_scheduler_meta"] = scheduler_meta_dict
        data_dict.update(full_dict)
        return data_dict


@TRANSFORMS.register_module()
class MapSegments(object):
    def __init__(
        self,
        global_to_local_class_map: dict[str, list[str]],
        global_class_id_to_name_map: dict[str, str],
        scene_specific_global_to_local_class_map: (
            dict[str, dict[str, list[str]]] | None
        ),
        skip_keys: list[str] | None = None,
        scene_separator: str | None = None,
    ):
        """Map local (per-scene) class names to global class names.

        Args:
            global_to_local_class_map (dict[str, list[str]]): A mapping from global class names to local class names.
                In the format:
                {
                    "global_class_1": ["local_class_a", "local_class_b"],
                    "global_class_2": ["local_class_c"],
                    ...
                }
                where each local class name is mapped to exactly one global class name.
            global_class_id_to_name_map (dict[str, str]): A mapping from global class ids to their standardized names.
                In the format:
                {
                    "-1": "undefined", (typically, not a must)
                    "0": "global_class_1",
                    "1": "global_class_2",
                    ...
                }
            skip_keys (list[str], optional): List of keys to skip mapping. Defaults to None.
        """
        self.global_to_local_class_map = global_to_local_class_map
        self.global_class_id_to_name_map = global_class_id_to_name_map
        self.scene_specific_global_to_local_class_map = (
            scene_specific_global_to_local_class_map or {}
        )
        self.skip_keys = skip_keys or []
        self.scene_separator = scene_separator

        # Invert the mapping to get local to global class map
        # If we have multiple local classes mapping to the same global class,
        # we raise an error. (calling out all of them at once, hence the list)
        self.local_to_global_class_map = {}
        err_multiple_mappings = []
        for global_class, local_classes in global_to_local_class_map.items():
            for local_class in local_classes:
                if local_class in self.local_to_global_class_map:
                    err_multiple_mappings.append(local_class)
                self.local_to_global_class_map[local_class] = global_class

        if err_multiple_mappings:
            raise ValueError(
                f"The following local class names are mapped to multiple global classes: {err_multiple_mappings}. "
                "Each local class name must map to exactly one global class name."
            )

        self.global_class_name_to_id_map = {
            name: int(id) for id, name in global_class_id_to_name_map.items()
        }

        self.local_id_to_global_id_cache = {}

    def _apply_scene_specific_mapping(
        self, scene: str, base_local_to_global_map: dict[str, str]
    ) -> dict[str, str]:
        """
        Applies scene-specific class mappings, overriding the base mapping.

        For a given scene, this method checks for any specified remappings.
        For example, in a 'ConstructionSite' scene, local classes like 'wire' or 'cable'
        might be moved from their general global class to a scene-specific one like
        'Obstacle_Ground_Steppable'.

        Args:
            scene (str): The name of the current scene.
            base_local_to_global_map (dict[str, str]): The default local-to-global class name mapping.

        Returns:
            dict[str, str]: A new local-to-global map with the scene-specific overrides applied.
        """
        # Return the base map if no specific overrides exist for this scene.
        if scene not in self.scene_specific_global_to_local_class_map:
            return base_local_to_global_map

        # Create a copy to avoid modifying the original base map.
        scene_specific_map = base_local_to_global_map.copy()

        # Get the override rules for the current scene.
        override_rules = self.scene_specific_global_to_local_class_map[scene]

        # Iterate through the new global classes and the local classes to be remapped.
        for new_global_class, local_classes_to_remap in override_rules.items():
            for local_class in local_classes_to_remap:
                # Update the map: this local class now points to the new global class.
                scene_specific_map[local_class] = new_global_class

        return scene_specific_map

    def get_local_to_global_id_map(
        self, scene: str, seg_label_map: dict[str, int]
    ) -> np.ndarray:
        if self.scene_separator is not None:
            scene = scene.split(self.scene_separator)[0]
        if scene in self.local_id_to_global_id_cache:
            return self.local_id_to_global_id_cache[scene]

        # Skip the skip_keys
        # These are keys that are in the mapping by mistake and move the other mappings
        for skip_key in self.skip_keys:
            if skip_key not in seg_label_map:
                continue
            keys = list(seg_label_map.keys())
            values = list(seg_label_map.values())
            keys.remove(skip_key)
            seg_label_map = {k: v for k, v in zip(keys, values[:-1])}

        # First, get the correct local-to-global name map for this specific scene.
        # This starts with the base map and applies any scene-specific overrides.
        current_local_to_global_map = self._apply_scene_specific_mapping(
            scene, self.local_to_global_class_map
        )

        # Build a fast lookup table from local label id to the global label id
        # Build a fast lookup table from local label id to the global label id
        max_local_id = max(seg_label_map.values()) if seg_label_map else -1
        local_id_to_global_id = np.full((max_local_id + 1,), -2, dtype=np.int32)

        for local_name, local_id in seg_label_map.items():
            # Find the mapping from local name to global name using the scene-specific map
            if local_name not in current_local_to_global_map:
                raise ValueError(
                    f"In scene '{scene}', local class name '{local_name}' not found in the local_to_global_class_map."
                )
            global_name = current_local_to_global_map[local_name]

            # Find the mapping from global name to global id
            if global_name not in self.global_class_name_to_id_map:
                raise ValueError(
                    f"Global class name '{global_name}' (from local '{local_name}') not found in the global_class_name_to_id_map."
                )
            global_id = self.global_class_name_to_id_map[global_name]

            # Map the local id to the global id
            # Example: If local_id is 3, and global_id is 5, then we set
            # the array at index 3 to be 5 for numpy-friendly mapping.
            local_id_to_global_id[local_id] = global_id

        # Cache the mapping for this scene before returning it.
        self.local_id_to_global_id_cache[scene] = local_id_to_global_id

        return local_id_to_global_id

    def __call__(self, data_dict):
        scene: str = data_dict["scene"]
        seg_label_map: dict[str, int] = data_dict.pop("seg_label_map")["name_map"]

        local_id_to_global_id = self.get_local_to_global_id_map(scene, seg_label_map)

        segment = data_dict.pop("segment")
        max_local_id = local_id_to_global_id.shape[0]
        outside_of_range = (segment >= max_local_id) | (segment < 0)
        # Set the segments outside of the range to 0 for now, will set to -1 later
        segment[outside_of_range] = 0
        # Map the segment labels using numpy indexing for efficiency
        mapped_segment = local_id_to_global_id[segment]
        # Set the segments that were outside of range to -1 (undefined)
        mapped_segment[outside_of_range] = -1

        if (mapped_segment < -1).any():
            raise ValueError(
                f"After mapping, some segment labels are less than -1. This indicates an error in the mapping process. "
                f"Check the local_to_global_class_map and global_class_id_to_name_map for completeness and correctness."
            )
        data_dict["segment"] = mapped_segment
        return data_dict


@TRANSFORMS.register_module()
class TestTimeAugmentation(object):
    """
    Test-Time Augmentation transform that wraps test_cfg structure.

    This transform enables TTA by generating multiple augmented versions of the input
    and encapsulating voxelization, cropping, post-transforms, and augmentation transforms
    that were previously in test_cfg.

    **IMPORTANT**: This transform returns a dict with structure like Pointcept:
    {
        'fragment_list': [list of augmented fragments],
        'segment': original ground truth labels,
        'name': sample name (if present),
        'origin_coord': original coordinates (if present)
    }

    The segment is kept at the root level and NOT included in the fragment_list,
    matching the original Pointcept behavior.

    Usage Requirements:
    - Batch size MUST be 1 during testing/inference
    - The dataloader should handle the dict output appropriately
    - Predictions from all augmented variants can be ensembled after inference

    Example:
        For 4 rotation augmentations, fragment_list contains 4 dicts (or more if voxelize
        mode="test" creates multiple parts). Each dict can be passed through the model
        independently, then results are ensembled using the indices.
    """

    def __init__(
        self,
        keep_keys: list[str] | None = None,
        voxelize: dict | None = None,
        crop: dict | None = None,
        post_transform: list | None = None,
        aug_transform: list[list] | None = None,
    ):
        """
        Initialize Test-Time Augmentation transform.

        Args:
            keep_keys: List of keys to keep from the original data_dict in each augmented fragment.
            voxelize: Voxelization configuration dict (e.g., GridSample config)
            crop: Cropping configuration dict (or None)
            post_transform: List of transforms to apply after voxelization/cropping
            aug_transform: List of augmentation variants. Each item is a list of transforms
                          that represents one augmentation variant.
        """
        self.keep_keys = keep_keys
        self.voxelize_cfg = voxelize
        self.crop_cfg = crop
        self.post_transform_cfg = post_transform or []
        self.aug_transform_cfg = aug_transform or []

        # Build the transforms
        self.voxelize = TRANSFORMS.build(voxelize) if voxelize else None
        self.crop = TRANSFORMS.build(crop) if crop else None
        self.post_transform = Compose(post_transform) if post_transform else None

        # Build augmentation variants
        self.aug_transforms = []
        for aug_variant in self.aug_transform_cfg:
            self.aug_transforms.append(Compose(aug_variant))

    def __call__(self, data_dict: dict) -> dict:
        """
        Apply TTA to the input data.

        Returns:
            Dict with 'fragment_list', 'segment', 'origin_segment', and 'inverse' keys (Pointcept-style).
        """
        # Extract segment and other metadata before augmentation
        # These come from the first voxelization done before TTA
        segment = data_dict.get("segment", None)  # Voxelized labels
        origin_segment = data_dict.get("origin_segment", None)  # Original labels
        inverse = data_dict.get("inverse", None)  # Voxelized -> original mapping
        name = data_dict.get("name", None)
        origin_coord = data_dict.get("origin_coord", None)

        fragment_list = []

        # If no augmentation transforms specified, just process once
        if not self.aug_transforms:
            processed = self._process_single(data_dict, aug_transform=None)
            if isinstance(processed, list):
                fragment_list.extend(processed)
            else:
                fragment_list.append(processed)
        else:
            # Apply each augmentation variant
            for aug_transform in self.aug_transforms:
                processed = self._process_single(data_dict, aug_transform)
                # Handle both single dict and list of dicts (from voxelize mode="test")
                if isinstance(processed, list):
                    fragment_list.extend(processed)
                else:
                    fragment_list.append(processed)

        # Add the keep_keys back to each fragment if specified
        if self.keep_keys is not None:
            for fragment in fragment_list:
                for key in self.keep_keys:
                    if key in data_dict:
                        fragment[key] = data_dict[key]

        # Return Pointcept-style structure with segment, origin_segment, and inverse at root level
        result = {
            "fragment_list": fragment_list,
        }

        # Add segment from first voxelization (voxelized labels)
        if segment is not None:
            result["segment"] = segment

        # Add origin_segment (original labels before any voxelization)
        if origin_segment is not None:
            result["origin_segment"] = origin_segment

        # Add inverse mapping (voxelized -> original space)
        if inverse is not None:
            result["inverse"] = inverse

        # Add metadata if present
        if name is not None:
            result["name"] = name
        if origin_coord is not None:
            result["origin_coord"] = origin_coord

        return result

    def _process_single(self, data_dict: dict, aug_transform=None) -> dict | list[dict]:
        """Process a single augmentation variant."""
        # Make a copy to avoid modifying original
        data = copy.deepcopy(data_dict)

        # Apply augmentation transform first (e.g., rotation)
        if aug_transform is not None:
            data = aug_transform(data)

        # Apply voxelization
        if self.voxelize is not None:
            data = self.voxelize(data)

        # Apply cropping (if specified)
        if self.crop is not None:
            data = self.crop(data)

        # Apply post-transforms
        if self.post_transform is not None:
            # Handle list of dicts from test mode voxelization
            if isinstance(data, list):
                data = [self.post_transform(d) for d in data]
            else:
                data = self.post_transform(data)

        return data


@TRANSFORMS.register_module()
class ColorPointsOnly(object):
    def __init__(
        self,
        filter_keys: list[str],
        index_keys: list[str],
        color_key: str = "color",
        enable: bool = True,
    ):
        self.filter_keys = filter_keys
        self.index_keys = index_keys
        self.color_key = color_key
        self.enable = enable

    def __call__(self, data_dict):
        if not self.enable:
            return data_dict

        color = data_dict[self.color_key]

        # Filter the color points
        has_color_index = np.any(color != 0, axis=1)
        for key in self.filter_keys:
            if key in data_dict:
                data_dict[key] = data_dict[key][has_color_index]

        # Filter the index keys
        for key in self.index_keys:
            index = data_dict[key]
            keep_index = has_color_index[index]
            new_index = index[keep_index]
            data_dict[key] = new_index

        return data_dict


@TRANSFORMS.register_module()
class NormalizeIntensity(object):
    def __init__(self, intensity_key: str = "strength", enable: bool = True):
        self.intensity_key = intensity_key
        self.enable = enable

    def __call__(self, data_dict):
        if not self.enable:
            return data_dict

        intensity = data_dict[self.intensity_key]

        raw_intensity = intensity * 255.0
        normalized_intensity = np.tanh(raw_intensity / 100.0)
        data_dict[self.intensity_key] = normalized_intensity

        return data_dict


@TRANSFORMS.register_module()
class UpdateAsTensor(object):
    def __init__(self, keys_dict: dict[str, list | int | float]):
        self.keys = keys_dict

    def __call__(self, data_dict):
        for key, value in self.keys.items():
            data_dict[key] = torch.from_numpy(np.array(value))
        return data_dict


@TRANSFORMS.register_module()
class UpdateAsNumpy(object):
    def __init__(self, keys_dict: dict[str, list | int | float]):
        self.keys = keys_dict

    def __call__(self, data_dict):
        for key, value in self.keys.items():
            data_dict[key] = np.array(value)
        return data_dict


@TRANSFORMS.register_module()
class FilterByIndex(object):
    def __init__(
        self,
        filter_keys: list[str],
        index_key: str,
        consume_index_key: bool = True,
        enable: bool = True,
    ):
        self.filter_keys = filter_keys
        self.index_key = index_key
        self.consume_index_key = consume_index_key
        self.enable = enable

    def __call__(self, data_dict):
        if self.index_key not in data_dict:
            raise ValueError(f"Index key '{self.index_key}' not found in data_dict.")

        if not self.enable:
            return data_dict

        for k, v in data_dict.items():
            if k in self.filter_keys:
                index = data_dict[self.index_key]
                data_dict[k] = v[index]

        if self.consume_index_key:
            del data_dict[self.index_key]

        return data_dict


@TRANSFORMS.register_module()
class RemoveKeys(object):
    def __init__(self, keys_to_remove: list[str]):
        self.keys_to_remove = keys_to_remove

    def __call__(self, data_dict):
        for key in self.keys_to_remove:
            if key in data_dict:
                del data_dict[key]
        return data_dict


class SkipSampleError(Exception):
    """Custom exception to signal that a sample should be skipped."""

    pass


class ComposeWithErrorSkipping(object):
    def __init__(self, cfg=None):
        self.cfg = cfg if cfg is not None else []
        self.transforms = []
        # This assumes TRANSFORMS.build is a function that creates transform objects
        # from a configuration dictionary.
        for t_cfg in self.cfg:
            self.transforms.append(TRANSFORMS.build(t_cfg))

    # For demonstration, we'll allow adding transforms directly
    def add(self, transform):
        self.transforms.append(transform)

    def __call__(self, data_dict):
        try:
            for t in self.transforms:
                data_dict = t(data_dict)
                # If a transform returns None at any point, we can also skip
                if data_dict is None:
                    return None
            return data_dict
        except Exception as e:
            print("-" * 50)
            print(f"Skipping sample due to an error: {e}")
            print(data_dict)
            for t_cfg in self.cfg:
                print(t_cfg)
            traceback.print_exc()
            print("-" * 50)
            print("Continuing to next sample...")
            return None
