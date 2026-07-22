# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
import hashlib
import random
from collections.abc import Mapping
from functools import partial
from typing import Literal

import pointcept.utils.comm as comm
import torch
from pointcept.datasets.utils import collate_fn as pointcept_default_collate_fn
from pointcept.utils.env import set_seed
from torch.utils.data import DataLoader, IterableDataset
from vernata_utils.core import get_logger

logger = get_logger(__file__)


def identity_collate_fn(batch):
    """
    Identity collate function that doesn't batch nested structures.

    For test mode with TestTimeAugmentation, we want to preserve the structure
    without batching tensors inside fragment_list. This just returns the batch
    as-is (which is a list with one item when batch_size=1).

    Args:
        batch: List containing one sample dict with fragment_list

    Returns:
        The batch list as-is
    """
    if len(batch) > 1:
        raise ValueError(
            "Identity collate function is only designed for batch_size=1. "
            f"Received batch of size {len(batch)}."
        )
    item = batch[0]
    return item


def point_collate_fn_with_inverse(batch, mix_prob=0):
    """
    Extended collate function that properly handles inverse indices for batched point clouds.
    Also accounts for mix_prob which merges pairs of samples.

    Additionally handles patch_features and point_feature_indices for 2D-3D distillation.
    """
    # 1. Store per-sample information BEFORE collation
    has_inverse = "inverse" in batch[0] if batch else False
    has_patch_features = "patch_features" in batch[0] if batch else False

    if has_inverse:
        origin_coord_lengths = [sample["origin_coord"].shape[0] for sample in batch]
        coord_lengths = [sample["coord"].shape[0] for sample in batch]

    if has_patch_features:
        patch_feature_lengths = [sample["patch_features"].shape[0] for sample in batch]
        index_keys = [k for k in batch[0].keys() if "point_feature_indices" in k]
        # Store the exact sequence lengths for every index array we need to adjust
        index_lengths_map = {
            k: [sample[k].shape[0] for sample in batch] for k in index_keys
        }

    # Validate input
    assert isinstance(batch[0], Mapping)

    # Perform initial collation
    batch = pointcept_default_collate_fn(batch)

    # 2. Mixing Logic
    will_mix = random.random() < mix_prob
    if will_mix:
        if "instance" in batch.keys():
            offset = batch["offset"]
            start = 0
            num_instance = 0
            for i in range(len(offset)):
                if i % 2 == 0:
                    num_instance = max(batch["instance"][start : offset[i]])
                if i % 2 != 0:
                    mask = batch["instance"][start : offset[i]] != -1
                    batch["instance"][start : offset[i]] += num_instance * mask
                start = offset[i]
        if "offset" in batch.keys():
            batch["offset"] = torch.cat(
                [batch["offset"][1:-1:2], batch["offset"][-1].unsqueeze(0)], dim=0
            )

    # 3. Adjust inverse indices (Simplified)
    if has_inverse and len(origin_coord_lengths) > 1:
        adjusted_inverse = batch["inverse"].clone()

        origin_coord_offset = torch.tensor([0] + origin_coord_lengths[:-1]).cumsum(0)
        coord_offset = torch.tensor([0] + coord_lengths[:-1]).cumsum(0)

        for batch_idx in range(len(origin_coord_lengths)):
            start_idx = origin_coord_offset[batch_idx].item()
            end_idx = start_idx + origin_coord_lengths[batch_idx]

            if batch_idx > 0:
                voxel_offset = coord_offset[batch_idx].item()
                adjusted_inverse[start_idx:end_idx] += voxel_offset

        batch["inverse"] = adjusted_inverse

    # 4. Adjust patch feature indices (Robust)
    if has_patch_features and len(patch_feature_lengths) > 1:
        patch_offsets = torch.tensor([0] + patch_feature_lengths[:-1]).cumsum(0)

        for index_key in index_keys:
            adjusted_indices = batch[index_key].clone()
            lengths = index_lengths_map[index_key]

            # Reconstruct the exact boundaries for this specific index array
            index_offsets = torch.tensor([0] + lengths[:-1]).cumsum(0)

            for batch_idx in range(len(lengths)):
                start = index_offsets[batch_idx].item()
                end = start + lengths[batch_idx]

                if batch_idx > 0:
                    patch_offset = patch_offsets[batch_idx].item()
                    chunk = adjusted_indices[start:end]
                    # Safer in-place adjustment, ignoring -1 padded indices
                    adjusted_indices[start:end] = torch.where(
                        chunk != -1, chunk + patch_offset, chunk
                    )

            batch[index_key] = adjusted_indices

    return batch


class IterableMetadataWrapper(IterableDataset):
    """
    A wrapper for IterableDatasets that injects metadata into each yielded item.

    This preserves the streaming nature of the underlying dataset while enriching
    each data point with context, such as the dataset's name.
    """

    def __init__(self, dataset: IterableDataset):
        super().__init__()
        if not isinstance(dataset, IterableDataset):
            raise TypeError(
                f"This wrapper only supports IterableDataset, but got {type(dataset)}"
            )
        self.dataset = dataset
        # Store a copy of the metadata to prevent modifications from affecting other instances.
        self.metadata = getattr(dataset, "metadata", {}).copy()
        if hasattr(dataset, "_registry_name"):
            self.metadata["dataset_name"] = dataset._registry_name

    def __iter__(self):
        """Yields items from the wrapped dataset and adds metadata to each one."""
        for item in self.dataset:
            if isinstance(item, dict):
                item = (
                    item.copy()
                )  # Create a shallow copy to avoid modifying the original item in place.
                item["metadata"] = self.metadata
            yield item

    def __len__(self):
        """Pass through the length from the underlying dataset."""
        return len(self.dataset)


class BaseMultiLoader:
    """
    Base class for loaders that combine multiple IterableDatasets.

    Handles common setup like wrapping datasets for metadata injection and
    configuring worker processes for reproducible randomness.
    """

    def __init__(
        self, datasets: list[IterableDataset], batch_size: int, num_workers: int
    ):
        # Wrap each dataset to inject metadata automatically.
        self.datasets = [IterableMetadataWrapper(dataset) for dataset in datasets]
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.dataloaders = []


class TrainMultiLoader(BaseMultiLoader):
    def __init__(
        self,
        datasets: list[IterableDataset],
        batch_size: int,
        num_workers: int,
        mix_prob: float = 0.0,
        seed: int = 0,
    ):
        """Multi-dataset loader for training.

        Args:
            datasets (list[IterableDataset]): List of datasets to load.
            batch_size (int): Number of samples per batch.
            num_workers (int): Number of worker processes for data loading.
            seed (int, optional): Seed for random number generation. Defaults to 0.
        """
        super().__init__(datasets, batch_size, num_workers)

        for dataset_id, dataset_wrapper in enumerate(self.datasets):
            # Create a unique seed initialization function for each worker.
            init_fn = partial(
                self._worker_init_fn,
                dataset_id=dataset_id,
                rank=comm.get_rank(),
                seed=seed,
            )

            collate_fn = partial(point_collate_fn_with_inverse, mix_prob=mix_prob)
            dataloader = DataLoader(
                dataset_wrapper,
                batch_size=batch_size,
                shuffle=False,  # Shuffling is handled by WebDataset's `.shuffle()`/`.shardshuffle()`.
                num_workers=num_workers,
                sampler=None,  # Samplers are not used with IterableDatasets.
                collate_fn=collate_fn,
                pin_memory=True,
                worker_init_fn=init_fn,
                drop_last=True,  # Recommended during training for consistent batch sizes.
            )
            self.dataloaders.append(dataloader)

    @staticmethod
    def _worker_init_fn(worker_id: int, dataset_id: int, rank: int, seed: int):
        """
        Initializes a worker process by setting a unique seed generated via hashing.

        This method creates a unique seed for every worker process across all
        distributed nodes and for each specific dataset. Using a SHA256 hash ensures
        that the generated seeds are well-distributed and avoids collisions.

        Args:
            worker_id: The ID of the worker process (from 0 to num_workers-1).
            num_workers: The total number of worker processes.
            rank: The rank of the current distributed process.
            seed: The base seed for the entire training run.
            dataset_id: The index of the dataset this worker belongs to.
        """
        # 1. Create a unique, unambiguous string from all identifiers.
        #    Using separators like '-' prevents collisions (e.g., between
        #    rank=1, worker_id=23 and rank=12, worker_id=3).
        unique_id_str = (
            f"seed:{seed}-rank:{rank}-dataset:{dataset_id}-worker:{worker_id}"
        )

        # 2. Use SHA256 to hash the unique string.
        #    hashlib is deterministic across all Python versions and processes.
        hasher = hashlib.sha256(unique_id_str.encode("utf-8"))

        # 3. Convert the raw hash digest (bytes) into an integer.
        #    We only need the first 4 bytes for a 32-bit integer seed.
        seed_bytes = hasher.digest()[:4]
        seed_int = int.from_bytes(seed_bytes, "little")

        # 4. Set the seed for all relevant libraries within this worker process.
        set_seed(seed_int)

    def __iter__(self):
        logger.info("Starting infinite training dataloader.")
        if not self.dataloaders:
            logger.warning("No dataloaders available for training.")
            return

        # WebDataset with ResampledShards is already an infinite iterator.
        # DO NOT wrap it in itertools.cycle.
        logger.info(
            f"Training with {len(self.dataloaders)} datasets, "
            f"batch size {self.batch_size}, "
            f"num_workers {self.num_workers}."
        )
        # Create an iterator for each dataloader.
        iterators = [iter(dl) for dl in self.dataloaders]

        # Infinitely cycle through the iterators
        while True:
            for it in iterators:
                yield next(it)

    def __len__(self):
        """Returns the total number of batches yielded in one epoch.

        Raises:
            TypeError: Always, since this loader is an infinite stream.
        """
        raise TypeError("This training loader is an infinite stream.")


class EvalMultiLoader(BaseMultiLoader):
    """
    A multi-dataset loader for validation or testing.

    This loader iterates through all datasets sequentially, one after the other,
    as if they were concatenated into a single large dataset.
    """

    def __init__(
        self,
        datasets: list[IterableDataset],
        batch_size: int,
        num_workers: int,
        mode: Literal["val", "test"] = "val",
    ):
        super().__init__(datasets, batch_size, num_workers)
        if mode not in ["val", "test"]:
            raise ValueError(f"Invalid mode '{mode}'. Expected 'val' or 'test'.")

        if mode == "test" and batch_size != 1:
            raise ValueError(
                "For test mode, batch_size must be 1 to handle TestTimeAugmentation outputs."
            )

        if mode == "val":
            _collate_fn = point_collate_fn_with_inverse
        else:
            # Use identity collate for test mode to preserve fragment_list structure
            _collate_fn = identity_collate_fn

        for dataset_wrapper in self.datasets:
            dataloader = DataLoader(
                dataset_wrapper,
                batch_size=batch_size,
                shuffle=False,  # Never shuffle during evaluation.
                num_workers=num_workers,
                sampler=None,
                collate_fn=_collate_fn,
                pin_memory=True,
                drop_last=False,
            )
            self.dataloaders.append(dataloader)

    def __iter__(self):
        """Chains the dataloaders together to iterate through them sequentially."""
        for loader in self.dataloaders:
            yield from loader

    def __len__(self):
        """The total length is the sum of the lengths of all dataloaders."""
        return sum(len(loader) for loader in self.dataloaders)
