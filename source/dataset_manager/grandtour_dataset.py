# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
import os
import pathlib
import re
from sre_constants import CATEGORY

import numpy as np
from dataset_manager.default import DefaultWebDataset
from overrides import EnforceOverrides, override
from vernata_utils.core import Config, Registry, get_logger
from vernata_utils.data.core import group_values_by_key
from vernata_utils.data.rigid_body_transforms import transform_points

registry = Registry()
logger = get_logger(__file__)

CATEGORY_NAME = "dataset"


@registry.register(category=CATEGORY_NAME, name="grandtour")
class GrandtourWebDataset(DefaultWebDataset, EnforceOverrides):
    VALID_ASSETS = [
        "coord",
        "color",
        "has_color_index",
        "normal",
        "strength",
        "instance",
        "pose",
    ]
    _index_name = "grandtour_processed_index"

    @property
    @override
    def _split_name(self):
        if self.split == "test":
            return "val"
        elif self.split in ["train", "val"]:
            return self.split
        else:
            raise ValueError(f"Unknown split {self.split}.")

    @override
    def _build_urls_and_set_size(self) -> tuple[list[str], list[str]]:
        split_name = self._split_name
        index_name = f"{self._index_name}.txt"
        index_path = os.path.join(self.data_root, index_name)

        # read the index entries
        with open(index_path, "r") as index_file:
            index_entries = [l.strip() for l in index_file.readlines()]
        # take only the ones from the current split and set the dataset size
        if split_name == "train":
            split_index_entries = [
                entry for entry in index_entries if entry.startswith("train")
            ]
        else:
            split_index_entries = [
                entry
                for entry in index_entries
                if entry.startswith("val") or entry.startswith("test")
            ]
        self.dataset_size = len(split_index_entries)
        # get the unique tar files
        unique_tar_files = {
            f"{pathlib.Path(entry).parent}" for entry in split_index_entries
        }
        tar_paths = [
            os.path.join(self.data_root, tar_file)
            for tar_file in sorted(unique_tar_files)
        ]
        return tar_paths, split_index_entries

    # 1. Regex for Tar files: Capture everything before the last "_<digits>.tar"
    # Matches: "2024-11-11-12-42-47_1731325435024184832.tar" -> group("scene") = "2024-11-11-12-42-47"
    SCENE_FROM_TAR_PATTERN = re.compile(r"^(?P<scene>.*?)_\d+\.tar$")

    # 2. Regex for UIDs: Capture everything before the "_<digits>-<digits>" suffix
    # Matches: "2024-11-18-13-48-19_173...-173..." -> group("scene") = "2024-11-18-13-48-19"
    SCENE_FROM_UID_PATTERN = re.compile(r"^(?P<scene>.*?)_\d+-\d+$")

    @staticmethod
    @override
    def _scene_name_from_sample(sample: dict) -> str:
        tar_name = os.path.basename(sample["__url__"])

        match = GrandtourWebDataset.SCENE_FROM_TAR_PATTERN.match(tar_name)
        if match:
            return match.group("scene")
        raise ValueError(f"Filename {tar_name} does not match Grandtour format")

    @staticmethod
    @override
    def _scene_name_from_uid(uid: str) -> str:
        # Robust extraction regardless of how many hyphens are in the date string
        match = GrandtourWebDataset.SCENE_FROM_UID_PATTERN.match(uid)
        if match:
            return match.group("scene")
        raise ValueError(f"UID {uid} does not match Grandtour format")

    @staticmethod
    @override
    def _scene_name_from_index_entry(index_entry: str) -> str:
        # Robustly find the tar file component in the path
        parts = index_entry.split("/")
        tar_part = next((p for p in reversed(parts) if p.endswith(".tar")), None)

        if not tar_part:
            raise ValueError(f"Could not find .tar file in index entry: {index_entry}")

        match = GrandtourWebDataset.SCENE_FROM_TAR_PATTERN.match(tar_part)
        if match:
            return match.group("scene")
        raise ValueError(f"Tar entry {tar_part} does not match Grandtour format")

    @staticmethod
    def _tar_name_from_sample(sample: dict) -> str:
        # Standard os.path is safer than [:-4]
        filename = os.path.basename(sample["__url__"])
        return os.path.splitext(filename)[0]

    @staticmethod
    def _tar_name_from_uid(uid: str) -> str:
        # The UID is "TarName-Timestamp".
        # Since TarName (which includes the scene date) contains hyphens,
        # we must split from the right side, strictly once.
        # "2024-11-11..._12345-67890" -> "2024-11-11..._12345"
        return uid.rsplit("-", 1)[0]

    @staticmethod
    @override
    def _unique_name(sample: dict) -> str:
        tar_name = GrandtourWebDataset._tar_name_from_sample(sample)
        timestamp = sample["__key__"]

        uid = f"{tar_name}-{timestamp}"
        return uid

    @override
    def _combination_keys(self, reference_index: int) -> dict:
        concat_keys = [
            "coord",
            "color",
            "normal",
            "strength",
            "pose",
            "segment",
            "instance",
        ]
        index_keys = {"has_color_index": "coord"}
        name_keys = ["scene", "uid", "name", "split", "__key__", "index_valid_keys"]
        name_keys = {key: reference_index for key in name_keys}

        return dict(
            concat_keys=concat_keys,
            index_keys=index_keys,
            name_keys=name_keys,
        )

    @override
    def _combine_points_fn(
        self, samples: list[dict], reference_index: int
    ) -> dict[str, np.ndarray]:
        reference_sample = samples[reference_index]
        world_tform_reference_base = reference_sample["pose"]

        keys = list(reference_sample.keys())
        samples_grouped = group_values_by_key(samples, keys)

        world_tform_bases = samples_grouped["pose"]
        pointss = samples_grouped["coord"]

        reference_base_tform_world = np.linalg.inv(world_tform_reference_base)
        reference_base_tform_bases = [
            reference_base_tform_world @ world_tform_base
            for world_tform_base in world_tform_bases
        ]
        transformed_points = [
            transform_points(reference_base_tform_base, points)
            for reference_base_tform_base, points in zip(
                reference_base_tform_bases, pointss
            )
        ]
        combined_points = np.vstack(transformed_points)

        # If normals are present, transform them as well
        # Create a new dictionary to hold the combined samples
        if "normal" in samples_grouped:
            normals = samples_grouped["normal"]
            transformed_normals = [
                (reference_base_tform_base[:3, :3] @ normal.T).T
                for reference_base_tform_base, normal in zip(
                    reference_base_tform_bases, normals
                )
            ]
            combined_normals = np.vstack(transformed_normals)

            combined_samples = {
                "coord": combined_points,
                "normal": combined_normals,
            }
        else:
            combined_samples = {
                "coord": combined_points,
            }
        return combined_samples

    @classmethod
    @override(check_signature=False)
    def n_unique_scenes(cls, num_scenes: int, *args, **kwargs) -> "GrandtourWebDataset":
        def url_filter_function(urls: list[str]) -> list[str]:
            """Filter URLs based on the number of unique scenes."""
            filtered_urls = []
            seen_scene_names = set()
            for url in urls:
                scene_name = cls._scene_name_from_sample({"__url__": url})
                if scene_name not in seen_scene_names:
                    seen_scene_names.add(scene_name)
                    filtered_urls.append(url)
                if len(seen_scene_names) >= num_scenes:
                    break
            return filtered_urls

        def scene_name_from_sample_function(sample: dict) -> str:
            # Extract the unique ID from the sample
            scene_name = cls._scene_name_from_uid(sample["uid"])
            return scene_name

        return super()._n_unique_scenes(
            url_filter_function=url_filter_function,
            scene_name_from_sample_function=scene_name_from_sample_function,
            num_scenes=num_scenes,
            *args,
            **kwargs,
        )

    @classmethod
    @override(check_signature=False)
    def select_samples(
        cls, select_ids: set[int], *args, **kwargs
    ) -> "GrandtourWebDataset":
        def url_filter_function(urls: list[str]) -> list[str]:
            """Filter URLs based on the select ids."""
            select_tar_names = {cls._tar_name_from_uid(uid) for uid in select_ids}
            filtered_urls = []
            for url in urls:
                url_tar_name = cls._tar_name_from_sample({"__url__": url})
                if url_tar_name in select_tar_names:
                    filtered_urls.append(url)
            return filtered_urls

        def get_id_function(data_dict: dict) -> str:
            """Extract the unique ID from the data dictionary."""
            return data_dict["uid"]

        return super()._select_samples(
            get_id_function=get_id_function,
            url_filter_function=url_filter_function,
            select_ids=select_ids,
            *args,
            **kwargs,
        )


@registry.register(category=CATEGORY_NAME, name="grandtour_loftup")
class GrandtourLoftupWebDataset(GrandtourWebDataset, EnforceOverrides):
    VALID_ASSETS = [
        "coord",
        "color",
        "normal",
        "normals",
        "point_features",
        "has_color_index",
        "strength",
        "instance",
        "pose",
    ]

    @override
    def _combination_keys(self, reference_index: int) -> dict:
        concat_keys = [
            "coord",
            "color",
            "normal",
            "strength",
            "point_features",
            "pose",
            "segment",
            "instance",
        ]
        index_keys = {"has_color_index": "coord"}
        name_keys = ["scene", "uid", "name", "split", "__key__", "index_valid_keys"]
        name_keys = {key: reference_index for key in name_keys}

        return dict(
            concat_keys=concat_keys,
            index_keys=index_keys,
            name_keys=name_keys,
        )


@registry.register(category=CATEGORY_NAME, name="grandtour_jafar")
class GrandtourJafarWebDataset(GrandtourLoftupWebDataset, EnforceOverrides):
    pass
