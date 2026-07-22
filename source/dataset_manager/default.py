# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
import os
from abc import abstractmethod
from collections import defaultdict
from enum import Enum, auto
from functools import cached_property
from typing import Callable, Literal

import numpy as np
import webdataset as wds
from pointcept.datasets.transform import Compose
from torch.utils.data import IterableDataset
from vernata_utils.core import Config, Registry, get_logger
from vernata_utils.data.core import combine_sample_dicts, group_values_by_key
from vernata_utils.data.pipeline import (
    combine_samples,
    custom_tarfile_to_samples,
    filter_unique,
    prepare_windowed_stream,
    subsample,
)
from vernata_utils.data.transform import (
    AdjustableMultiViewGenerator,
    ComposeWithErrorSkipping,
)
from webdataset.filters import select

registry = Registry()
logger = get_logger(__file__)


class DatasetMode(Enum):
    """
    An enum representing the different modes of a dataset.
    Attributes:
        TRAIN: Training mode of the dataset. This means
            - full shuffling (urls and samples within shards)
            - splitting by node and worker
            - resampling of shards
        VAL: Validation mode of the dataset. This means
            - no shuffling of urls or samples within shards
            - splitting by node and worker
            - no resampling of shards
        LOG: Logging/evaluation mode of the dataset. This means
            - no shuffling of urls or samples within shards
            - no splitting by node and worker
            - no resampling of shards
        TEST: Test mode with TTA support. This means
            - no shuffling of urls or samples within shards
            - no splitting by node and worker
            - no resampling of shards
            - applies test_cfg transformations to generate fragment_list
    """

    TRAIN = auto()
    VAL = auto()
    LOG = auto()
    TEST = auto()

    def __repr__(self):
        match self:
            case DatasetMode.TRAIN:
                return "train"
            case DatasetMode.VAL:
                return "val"
            case DatasetMode.LOG:
                return "log"
            case DatasetMode.TEST:
                return "test"


class DefaultWebDataset(IterableDataset):
    """
    A class-based implementation for loading point cloud data using the WebDataset library,
    designed for extensibility.

    This class mimics the behavior of the original DefaultDataset but uses a more efficient
    .tar-based data streaming backend. It is implemented as a PyTorch IterableDataset.
    """

    VALID_ASSETS = [
        "coord",
        "color",
        "normal",
        "strength",
        "segment",
        "instance",
        "pose",
    ]

    def __init__(
        self,
        split: Literal["train", "val", "test"],
        data_root: str,
        pre_combine_transform: list,
        transforms: dict[str, list],
        combine: dict[str, int],
        mode: DatasetMode,
        subsample: float = 1.0,
        cache: bool = False,
        shuffle_buffer_size: int = 500,
        url_filter_hook: list[Callable[[list[str]], list[str]]] | None = None,
        tarfile_to_samples_kwargs: dict | None = None,
        post_combine_hook: list | None = None,
        seed: int | None = None,
    ):
        """Defines a default WebDataset for point cloud data.

        Args:
            split (Literal["train", "val", "test"]): The dataset split.
            data_root (str): The root of the data folder.
            transforms (dict[str, list]): A dictionary of transformations to apply per split.
            combine (dict[str, int]):
                num_samples (int): Number of samples to combine from the data generator.
                stride (int): Stride between the starting points of consecutive windows.
            mode (DatasetMode): The mode of the dataset (TRAIN, VAL, TEST).
            cache (bool, optional): Whether to cache the dataset in memory. Defaults to False.
            shuffle_buffer_size (int, optional): Size of the shuffle buffer for training. Defaults to 1000.
            url_filter_hook (list[Callable[[list[str]], list[str]]] | None, optional): Additional filters or hooks to apply to the dataset URLs. Defaults to [].
            tarfile_to_samples_kwargs (dict | None, optional): Additional keyword arguments to pass to `tarfile_to_samples`. Defaults to None.
            post_combine_hook (list | None, optional): Additional transformations or hooks to apply to the pipeline. Defaults to [].
            seed (int | None, optional): Seed.
        """
        super(DefaultWebDataset, self).__init__()
        self.data_root = data_root

        transform = transforms[split]
        split = split.split("_")[0]

        self.split = split
        self.transform_cfg = transform
        self.combine_cfg = combine
        self.mode = mode
        self.subsample = subsample
        self.cache = cache
        self.shuffle_buffer_size = shuffle_buffer_size
        if url_filter_hook is None:
            url_filter_hook = []
        if tarfile_to_samples_kwargs is None:
            tarfile_to_samples_kwargs = {}
        if post_combine_hook is None:
            post_combine_hook = []
        self.seed = seed

        # Build transformations from config
        pre_combine_transform = self.fill_split_value(
            pre_combine_transform, mode, inplace=False
        )
        self.pre_combine_transform = ComposeWithErrorSkipping(pre_combine_transform)
        transform_cfg = self.fill_split_value(self.transform_cfg, mode, inplace=False)
        self.transform = ComposeWithErrorSkipping(transform_cfg)

        # Store pipeline construction parameters instead of the pipeline itself
        self.dataset_size = None
        self._urls, split_index_entries = self._build_urls_and_set_size()
        self.length_of_scenes = self._length_of_scenes(split_index_entries)
        self.num_samples = self._num_samples(self.length_of_scenes)

        assert self.dataset_size is not None, "Please set dataset_size"

        if self.subsample < 1.0:
            if self.mode != DatasetMode.VAL:
                raise ValueError("Subsampling is only supported in VAL mode.")
            self.num_samples = int(self.num_samples * self.subsample)

        # Store pipeline build parameters for lazy initialization
        self._url_filter_hook = url_filter_hook
        self._tarfile_to_samples_kwargs = tarfile_to_samples_kwargs
        self._post_combine_hook = post_combine_hook

        # Pipeline will be created lazily in each worker
        self._pipeline = None

        # Capture the true DDP rank before we spawn background workers
        import torch.distributed as dist

        if dist.is_initialized():
            self.node_rank = dist.get_rank()
            self.world_size = dist.get_world_size()
        else:
            self.node_rank = int(os.environ.get("RANK", 0))
            self.world_size = int(os.environ.get("WORLD_SIZE", 1))

            print(
                f"Setting node_rank to {self.node_rank} and world_size to {self.world_size} based on environment variables."
            )

    @property
    @abstractmethod
    def _split_name(self):
        raise NotImplementedError()

    @staticmethod
    def fill_split_value(
        transform_cfg: list[dict], mode: DatasetMode, inplace: bool = True
    ) -> list[dict]:
        if not inplace:
            transform_cfg = transform_cfg.copy()

        for transform in transform_cfg:
            if "split" in transform and transform["split"] == "_fill":
                match mode:
                    case DatasetMode.TRAIN:
                        transform["split"] = "train"
                    case DatasetMode.VAL:
                        transform["split"] = "val"
                    case DatasetMode.LOG | DatasetMode.TEST:
                        transform["split"] = "val"
                    case _:
                        raise ValueError(f"Invalid mode: {mode}")

        return transform_cfg

    def _build_urls_and_set_size(self) -> tuple[list[str], list[str]]:
        """
        Constructs the list of SORTED URLs for the .tar files.
        Set the dataset size.
        Can be overridden by a child class for custom URL schemes.
        """
        raise NotImplementedError()

    @staticmethod
    @abstractmethod
    def _scene_name_from_sample(sample: dict) -> str:
        """Provides the scene name for a sample.
        Each dataset is comprised of a set of scenes, each of which is in turn
        comprised of a set of samples. The scene name is used to group samples
        together.

        Args:
            sample (dict): The sample dictionary.

        Returns:
            str: The scene name.
        """
        raise NotImplementedError()

    @staticmethod
    @abstractmethod
    def _scene_name_from_uid(uid: str) -> str:
        """Provides the scene name from a uid.

        Args:
            uid (str): The unique identifier of the sample.

        Returns:
            str: The scene name.
        """
        raise NotImplementedError()

    @staticmethod
    @abstractmethod
    def _scene_name_from_index_entry(index_entry: str) -> str:
        """Provides the scene name from an index entry.

        Args:
            index_entry (str): The index entry string.

        Returns:
            str: The scene name.
        """
        raise NotImplementedError()

    @staticmethod
    @abstractmethod
    def _unique_name(sample: dict) -> str:
        """Provides a unique name for a sample.
        Typically comprised of the scene name and a timestamp.

        Args:
            sample (dict): The sample dictionary.

        Returns:
            str: The unique name for the sample.
        """
        raise NotImplementedError()

    @abstractmethod
    def _combine_points_fn(
        self, samples: list[dict], reference_index: int
    ) -> dict[str, np.ndarray]:
        """Combines point clouds from multiple samples into a single point cloud.
        The reason that this is a dataset-specific method is that the poses /
        transformations might be stored differently in each dataset.

        Args:
            samples (list[dict]): List of samples to combine.
            reference_index (int): The index of the reference sample into which's
                frame of reference the other samples are transformed.

        Returns:
            dict[str, np.ndarray]: A dictionary containing the combined point cloud
        """
        raise NotImplementedError()

    @abstractmethod
    def _combination_keys(self, reference_index: int) -> dict:
        """Provides the keys for combining samples.

        Args:
            reference_index (int): The index of the reference sample.
                Used to determine which sample's keys to use for the
                naming and indexing of the combined sample (name_keys).

        Returns:
            dict: A dictionary with the following keys:
                - concat_keys (list[str]): List of keys for which to concatenate.
                - index_keys (dict[str, str]): Dictionary of keys used to index into other values.
                    Example: {"has_color_index": "coord"} means that the has_color_index
                    key is used to index the coord key.
                - name_keys (dict[str, int]): Dictionary of keys to use for naming.
                    Example: {"scene": reference_index} means that the scene key is set to the
                    scene name of the sample at the reference_index.
        """
        raise NotImplementedError()

    def _combine_fn(
        self,
        samples: list[dict],
        reference_index_strategy: Literal["first", "middle", "last"] = "middle",
    ) -> dict:
        if len(samples) == 0:
            return {}
        elif len(samples) == 1:
            return samples[0]

        # Use one sample (see reference_index_strategy) as the reference
        # and transform the rest to its frame of reference.

        if reference_index_strategy == "first":
            # Use the first sample as the reference
            reference_index = 0
        elif reference_index_strategy == "middle":
            # Use the middle sample as the reference
            # The -1 accounts for zero-based indexing
            # aka 2 -> 0, 3 -> 1, 4 -> 1, 5 -> 2, etc.
            reference_index = (len(samples) - 1) // 2
        elif reference_index_strategy == "last":
            # Use the last sample as the reference
            reference_index = len(samples) - 1
        else:
            raise ValueError(f"Invalid reference_index: {reference_index_strategy}")

        # ----- Point Transformation and Merging -----

        # Points need to be combined with transformations applied
        combined_samples = self._combine_points_fn(
            samples=samples, reference_index=reference_index
        )

        # ----- Merging Other Attributes -----

        keys = list(samples[0].keys())
        overwrite_kv_pairs = combined_samples

        # Combine the other attributes
        grouped_samples = group_values_by_key(samples, keys)

        # Get the class-specific combination keys
        combination_keys = self._combination_keys(reference_index)

        # Combine the samples into a single sample
        combined_sample = combine_sample_dicts(
            grouped_samples=grouped_samples,
            overwrite_kv_pairs=overwrite_kv_pairs,
            **combination_keys,
        )

        return combined_sample

    def _filter_unwanted_assets(self, sample: dict):
        """
        Filters the sample dictionary to keep only keys whose basenames
        are in self.VALID_ASSETS, plus special webdataset keys like '__key__'.
        This should be run before the decode step to prevent memory allocation.
        """
        filtered_sample = {}
        for key, value in sample.items():
            # Preserve special webdataset keys (e.g., __key__, __url__)
            if key.startswith("__"):
                filtered_sample[key] = value
                continue

            # Extract the basename (e.g., 'coord' from 'coord.pth')
            basename = key.split(".")[0]

            # Keep the asset only if its basename is in the valid list
            if basename in self.VALID_ASSETS:
                filtered_sample[key] = value

        return filtered_sample

    def _merge_assets(self, sample):
        """
        Merges separate asset files from a sample into a single data dictionary.
        This is a static method as it doesn't depend on class state.
        """
        data_dict = {
            "uid": self._unique_name(sample),
            "scene": self._scene_name_from_sample(sample),
        }

        for key, value in sample.items():
            if key == "__key__":
                data_dict["name"] = os.path.splitext(os.path.basename(value))[0]
            elif key == "__url__":
                data_dict["split"] = os.path.basename(os.path.dirname(value))

            basename = key.split(".")[0]
            if basename in self.VALID_ASSETS:
                data_dict[basename] = value

        # Replicate type casting and reshaping from original DefaultDataset
        float_keys = ["coord", "color", "normal"]
        for float_key in float_keys:
            if float_key in data_dict:
                data_dict[float_key] = data_dict[float_key].astype(np.float32)

        segmentation_keys = ["segment"]
        for seg_key in segmentation_keys:
            if seg_key not in data_dict:
                continue
            data_dict[seg_key] = data_dict[seg_key].reshape([-1]).astype(np.int32)

        return data_dict

    def _final_output(self, sample):
        uid = sample.get("uid", "unknown")
        return sample

    def _length_of_scenes(self, urls: list[str]) -> dict[str, int]:
        scene_lengths = defaultdict(int)
        for url in urls:
            scene_name = self._scene_name_from_index_entry(url)
            scene_lengths[scene_name] += 1
        return scene_lengths

    @staticmethod
    def _effective_window_size(combine_cfg: dict) -> int:
        # Add length
        window_size = combine_cfg.get("num_samples", 1)
        dilation = combine_cfg.get("dilation", 1)
        effective_window_size = (window_size - 1) * dilation + 1
        return effective_window_size

    def _num_samples(self, length_of_scenes: dict[str, int]) -> int:
        stride = self.combine_cfg.get("stride", 1)
        effective_window_size = self._effective_window_size(self.combine_cfg)

        # Since we cannot overlap between different scenes, we have to do the
        # window-based length calculation for each scene separately.
        total_size = 0
        for length in length_of_scenes.values():
            effective_size = ((length - effective_window_size) // stride) + 1
            total_size += effective_size if effective_size > 0 else 0
        return total_size

    def _custom_split_by_node(self, src):
        """Safely splits shards across GPUs, even inside child worker processes."""
        for i, item in enumerate(src):
            if i % self.world_size == self.node_rank:
                yield item

    def _build_pipeline(
        self,
        urls: list[str],
        url_filter_hook: list[Callable[[list[str]], list[str]]],
        tarfile_to_samples_kwargs: dict,
        post_combine_hook: list,
    ):
        """
        Builds the core WebDataset pipeline.
        This method orchestrates the construction and can be extended.
        """
        filtered_urls = urls.copy()
        for callable in url_filter_hook:
            filtered_urls = callable(filtered_urls)

        # Read in the .tar shards
        match self.mode:
            case DatasetMode.TRAIN:
                shard_part = [wds.ResampledShards(filtered_urls)]
            case DatasetMode.VAL | DatasetMode.LOG | DatasetMode.TEST:
                shard_part = [wds.SimpleShardList(filtered_urls)]

        # Split by worker if not reproducible
        match self.mode:
            case DatasetMode.TRAIN:
                # ResampledShards automatically provides diversity via random seeds per worker
                split_by_worker_part = []
            case DatasetMode.VAL:
                # Use our custom DDP-safe splitter, then split by the local workers
                split_by_worker_part = [self._custom_split_by_node, wds.split_by_worker]
            case DatasetMode.LOG | DatasetMode.TEST:
                split_by_worker_part = []

        # Transform from tars to tiles and prprocess
        to_samples_part = [
            custom_tarfile_to_samples(**tarfile_to_samples_kwargs),
        ]
        # stride should be 1 for TEST in order not to mess with the evaluation
        # and the filtering that for example n_unique_scenes does
        stride = self.combine_cfg["stride"]
        num_samples = self.combine_cfg["num_samples"]
        assert num_samples == stride, "Only support non-overlapping windows for now."
        windowed_stream_part = [
            prepare_windowed_stream(
                num_samples=num_samples,
                stride=stride,
                dilation=self.combine_cfg["dilation"],
            )
        ]
        decode_part = [
            wds.map(self._filter_unwanted_assets),
            wds.decode(),
            wds.map(self._merge_assets),
        ]
        pre_combine_transform_part = [wds.map(self.pre_combine_transform)]
        combine_part = [
            combine_samples(
                combine_fn=self._combine_fn,
                num_samples=self.combine_cfg["num_samples"],
            )
        ]
        # Subsample
        if self.mode == DatasetMode.VAL and self.subsample < 1.0:
            subsample_part = [subsample(self.subsample)]
        else:
            subsample_part = []
        # Cache if set
        cache_part = []
        # Shuffle if training non-reproducibly
        match self.mode:
            case DatasetMode.TRAIN:
                shuffle_part = [
                    wds.shuffle(
                        bufsize=self.shuffle_buffer_size,
                        initial=min(self.shuffle_buffer_size, 25),
                        seed=(
                            self.seed + self.node_rank
                            if self.seed is not None
                            else self.node_rank
                        ),
                    )
                ]
            case DatasetMode.VAL | DatasetMode.LOG | DatasetMode.TEST:
                shuffle_part = []
        # Final transform
        transform_part = [wds.map(self.transform)]
        debug = [wds.map(self._final_output)]

        # Build the pipeline
        pipeline_cfg = (
            shard_part
            + split_by_worker_part
            + to_samples_part
            + windowed_stream_part
            + decode_part
            + pre_combine_transform_part
            + combine_part
            + subsample_part
            + cache_part
            + shuffle_part
            + post_combine_hook
            + transform_part
            + debug
        )
        pipeline = wds.DataPipeline(*pipeline_cfg)

        dataset_desc = f"{os.path.basename(self.data_root)}/{self._split_name}"
        logger.info(
            f"In total, dataset {dataset_desc} "
            f"has {self.dataset_size or 'unknown'} raw samples in "
            f"{len(self.length_of_scenes)} scenes, and {self.num_samples} combined samples. "
            f"We use a shuffle buffer size of {self.shuffle_buffer_size}."
        )
        # Set the length of the pipeline
        match self.mode:
            case DatasetMode.TRAIN:
                logger.info(
                    f"Setting pipeline length of {dataset_desc} (in mode {self.mode}) to 1,000,000."
                )
                pipeline.with_length(1_000_000, silent=True)
            case DatasetMode.VAL | DatasetMode.LOG | DatasetMode.TEST:
                logger.info(
                    f"Setting pipeline length of {dataset_desc} (in mode {self.mode}) to {self.num_samples}."
                )
                pipeline.with_length(self.num_samples, silent=True)

        return pipeline

    @property
    def pipeline(self):
        """Lazy pipeline creation - creates pipeline in each worker process."""
        if self._pipeline is None:
            self._pipeline = self._build_pipeline(
                urls=self._urls,
                url_filter_hook=self._url_filter_hook,
                tarfile_to_samples_kwargs=self._tarfile_to_samples_kwargs,
                post_combine_hook=self._post_combine_hook,
            )
        return self._pipeline

    @staticmethod
    def _recursively_find_transform(transforms: list, transform_class: type):
        if isinstance(transforms, (Compose, ComposeWithErrorSkipping)):
            transforms = transforms.transforms

        for transform in transforms:
            if isinstance(transform, transform_class):
                yield transform
            elif isinstance(transform, (Compose, ComposeWithErrorSkipping)):
                yield from DefaultWebDataset._recursively_find_transform(
                    transforms=transform,
                    transform_class=transform_class,
                )

    @cached_property
    def _multi_view_transform(self) -> AdjustableMultiViewGenerator:
        """Finds all multi-view transforms in the training pipeline.
        There should only be one, but this is a safeguard.

        Returns:
            list[AdjustableMultiViewGenerator]: A list of all multi-view transforms.
        """
        multi_view_transform = list(
            self._recursively_find_transform(
                self.transform, AdjustableMultiViewGenerator
            )
        )
        assert len(multi_view_transform) == 1
        multi_view_transform = multi_view_transform[0]
        return multi_view_transform

    def setup_schedulers(self, total_steps: int, current_step: int):
        """Initializes the parameter schedulers for the multi-view transform.

        Args:
            total_steps (int): The total number of steps in the training process.
            current_step (int): The current step in the training process.
        """
        # Initialize multi-view transform schedulers
        mvt = self._multi_view_transform
        mvt.setup_schedulers(total_steps, current_step)

    def get_scheduler_values(self) -> dict:
        """Returns the current values of the multi-view transform.

        Returns:
            dict: A dictionary containing the current values of the multi-view transform.
        """
        mvt = self._multi_view_transform
        scheduler_values = mvt.get_scheduler_values()
        return scheduler_values

    def get_final_scheduler_values(self) -> dict:
        mvt = self._multi_view_transform
        final_scheduler_values = mvt.get_final_scheduler_values()
        return final_scheduler_values

    def step_schedulers(self) -> dict:
        """Steps the curriculums in the the multi-view transform.

        Returns:
            dict: A dictionary containing the values returned by each transform's step_schedulers method.
        """
        mvt = self._multi_view_transform
        value_dict = mvt.step_schedulers()
        return value_dict

    @classmethod
    def max_key_selector(cls, max_scenes: int, max_samples: int):
        """
        Returns a selector function that can be passed to `tar_file_expander`.
        This selector will approve files until `max_keys` unique keys are seen.
        The "key" is the part of the filename before the first dot.
        """
        seen_scene_samples: dict[str, set[str]] = dict()

        def selector(url: str, filename: str) -> bool:
            # Extract the scene name from the URL
            scene = cls._scene_name_from_sample({"__url__": url})
            # Extract the key (e.g., "1552440197861510" from "1552440197861510.FRONT.png")
            sample = filename.split(".")[0]

            if scene not in seen_scene_samples:
                if len(seen_scene_samples) >= max_scenes:
                    # If we've already seen enough scenes, reject the file.
                    return False
                else:
                    # If we haven't seen this scene before, add it.
                    seen_scene_samples[scene] = set()

            # seen_scene_samples now contains the set of samples we've seen for this scene
            seen_samples = seen_scene_samples[scene]
            # If we've already seen this sample, it's part of a group we're already processing.
            # Always approve it.
            if sample in seen_samples:
                return True

            # If this is a new sample and we still have room, add it and approve the file.
            if len(seen_samples) < max_samples:
                seen_samples.add(sample)
                seen_scene_samples[scene] = seen_samples
                return True

            # Otherwise, we've hit our limit of unique samples. Reject this file and all subsequent new ones.
            return False

        return selector

    @classmethod
    def _n_unique_scenes(
        cls,
        url_filter_function: Callable[[list[str]], list[str]],
        scene_name_from_sample_function: Callable[[dict], str],
        num_scenes: int,
        combine: dict,
        *args,
        **kwargs,
    ) -> "DefaultWebDataset":
        """Creates a dataset with a fixed number of unique samples.

        Args:
            url_filter_function (Callable[[list[str]], list[str]]): A function that filters the URLs based on the unique scene names.
            scene_name_from_sample_function (Callable[[dict], str]): A function that extracts a unique identifier from a data dictionary.
            num_scenes (int): The number of unique scenes to return.
            combine (dict): Configuration for combining samples.

        Returns:
            DefaultWebDataset: A dataset with a fixed number of unique scenes.
        """
        # Why do we need both filter functions here?
        # Essentially, the dataset is iterative, and therefore has to read in the
        # entire dataset until it is told to stop.
        #
        # Depending on the dataset, one scene might be split across multiple tar files.
        # The url_filter_function filters the URLs to only include the first tar from
        # each scene. If that function was not provided, we would end up iteratiing
        # over the remaining tar files, for this scene, which would be wasteful.
        #
        # The scene_name_from_sample_function is used to actually determine
        # which scene we have already seen. We still iterate over the rest of that tar.
        # But it's not wasteful enough to warrant more effort to avoid it.
        #
        # It would be even better if we could filter the samples before they are
        # decoded, but that is not possible, as samples may be combined after decoding,
        # in which case the pre-filtering would change the samples to be combined.

        url_filter_hook = [url_filter_function]

        # We want to select only the minimum required number of samples
        # that means: only the first num_scenes scenes and only the first
        # window from each scene
        effective_window_size = cls._effective_window_size(combine)
        tarfile_to_samples_kwargs = {
            "select_files": cls.max_key_selector(
                max_scenes=num_scenes, max_samples=effective_window_size
            )
        }

        filter_unique_part = [
            filter_unique(scene_name_from_sample_function, num_samples=num_scenes)
        ]
        post_combine_hook = [filter_unique_part]

        dataset = cls(
            mode=DatasetMode.LOG,
            combine=combine,
            url_filter_hook=url_filter_hook,
            tarfile_to_samples_kwargs=tarfile_to_samples_kwargs,
            post_combine_hook=post_combine_hook,
            *args,
            **kwargs,
        )
        # Just update the integer.
        # _build_pipeline will automatically use this when it eventually runs!
        dataset.num_samples = num_scenes
        return dataset

    @classmethod
    @abstractmethod
    def n_unique_scenes(cls, num_scenes: int, *args, **kwargs) -> "DefaultWebDataset":
        raise NotImplementedError()

    @classmethod
    def _select_samples(
        cls,
        url_filter_function: Callable[[list[str]], list[str]],
        get_id_function: Callable,
        select_ids: set[str],
        *args,
        **kwargs,
    ) -> "DefaultWebDataset":
        """Only return scenes with select ids.

        Args:
            url_filter_function (Callable[[list[str]], list[str]]): A function that filters the URLs based on the select ids.
            get_id_function (Callable): A function that extracts the id from a data dictionary.
            select_ids (set[int]): A set of select ids to filter the aforementioned id against.

        Returns:
            DefaultWebDataset: The dataset with only the select scenes.
        """
        # Why do we need both filter functions here?
        # Essentially, the dataset is iterative, and therefore has to read in the
        # entire dataset until it is told to stop.
        #
        # Without the url_filter_function, we would end up iterating over the entire
        # dataset, which would be wasteful. This function ensure that we only read
        # tar files, which contain the select ids.
        #
        # The get_id_function is used to actually filter for the selected sample.
        #
        # It would be even better if we could filter the samples before they are
        # decoded, but that is not possible, as samples may be combined after decoding,
        # in which case the pre-filtering would change the samples to be combined.

        url_filter_hook = [url_filter_function]

        def pre_data_transform_predicate(data_dict: dict):
            data_id = get_id_function(data_dict)
            data_id_in_select_ids = data_id in select_ids
            return data_id_in_select_ids

        select_part = select(pre_data_transform_predicate)
        post_combine_hook = [select_part]

        dataset = cls(
            mode=DatasetMode.LOG,
            url_filter_hook=url_filter_hook,
            post_combine_hook=post_combine_hook,
            *args,
            **kwargs,
        )
        # Update the integer instead of touching the pipeline
        dataset.num_samples = len(select_ids)
        return dataset

    @classmethod
    @abstractmethod
    def select_samples(
        cls, specific_ids: set[int], *args, **kwargs
    ) -> "DefaultWebDataset":
        raise NotImplementedError()

    def __iter__(self):
        """Returns an iterator over the WebDataset pipeline."""
        iter_ = iter(self.pipeline)
        return iter_

    def __len__(self):
        """Returns the total number of samples in the dataset for one epoch.

        Raises:
            TypeError: If the dataset is in training mode.

        Returns:
            int: The total number of samples in the dataset.
        """
        if self.mode == DatasetMode.TRAIN:
            # This is the standard way to indicate an IterableDataset has no length.
            raise TypeError("This training dataset is an infinite stream.")

        # Tell PyTorch Lightning the exact number of batches THIS gpu will process
        return self.num_samples
