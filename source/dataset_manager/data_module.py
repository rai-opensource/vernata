# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
from collections import defaultdict
from typing import Literal

import pytorch_lightning as pl
import torch
from dataset_manager.default import DatasetMode, DefaultWebDataset
from omegaconf import DictConfig
from vernata_utils.core import (
    auto_get_class,
    auto_instantiate_classes_from_list,
    get_logger,
    log_table,
)
from vernata_utils.training.dataloaders import EvalMultiLoader, TrainMultiLoader

logger = get_logger(__file__)


class DataModule(pl.LightningDataModule):
    def __init__(
        self, dataset_node: DictConfig, inference_mode: bool = False, **kwargs
    ):
        super().__init__()
        # Use save_hyperparameters to automatically save all kwargs
        self.save_hyperparameters()
        self.dataset_node = dataset_node
        self.inference_mode = inference_mode
        self.default_batch_size = self.hparams.batch_size
        self.dataset_names = []

        self.val_datasets_setup = False
        self.val_datasets = {}
        self.test_datasets_setup = False
        self.test_datasets = {}

    def prepare_data(self):
        """
        This method can be used to download and prepare datasets if required.
        """
        pass

    def _setup_val_datasets(self):
        # Instantiate val datasets
        val_datasets_list = auto_instantiate_classes_from_list(
            self.dataset_node,
            split="val_log" if self.inference_mode else "val",
            mode=DatasetMode.VAL,
            subsample=self.hparams.validation_subsample,
            seed=self.hparams.seed,
        )
        self.val_datasets = {ds._registry_name: ds for ds in val_datasets_list}
        dataset_names = list(self.val_datasets.keys())
        # Log lengths
        val_dataset_lengths = [len(ds) for ds in self.val_datasets.values()]
        val_dataset_lengths = {
            "Name": dataset_names,
            "Length": val_dataset_lengths,
        }
        log_table(
            logger,
            val_dataset_lengths,
            title="Validation Dataset Lengths",
            only_rank_zero=True,
        )

        # Instantiate full datasets
        self.full_scene_datasets = {
            dataset_name: defaultdict(dict) for dataset_name in self.dataset_names
        }

        # Instantiate partial datasets
        # holds all partial datasets
        self.unique_scenes_datasets = {
            dataset_name: defaultdict(dict) for dataset_name in self.dataset_names
        }
        # hold datasets with specific samples only
        self.select_samples_datasets = {
            dataset_name: defaultdict(dict) for dataset_name in self.dataset_names
        }
        self.val_datasets_setup = True

    def _setup_test_datasets(self):
        # Instantiate test datasets
        test_datasets_list = auto_instantiate_classes_from_list(
            self.dataset_node,
            split="test",
            mode=DatasetMode.TEST,
            subsample=1.0,
        )
        self.test_datasets = {ds._registry_name: ds for ds in test_datasets_list}
        dataset_names = list(self.test_datasets.keys())
        # Log lengths
        test_dataset_lengths = [len(ds) for ds in self.test_datasets.values()]
        test_dataset_lengths = {
            "Name": dataset_names,
            "Length": test_dataset_lengths,
        }
        log_table(
            logger,
            test_dataset_lengths,
            title="Test Dataset Lengths",
            only_rank_zero=True,
        )
        self.test_datasets_setup = True

    def setup(self, stage=None):
        """
        Set up datasets for train, validation, and test phases.
        """
        if stage == "fit" or stage is None:
            # Instantiate train datasets
            train_datasets_list = auto_instantiate_classes_from_list(
                self.dataset_node,
                split="train_log" if self.inference_mode else "train",
                mode=DatasetMode.TRAIN,
                seed=self.hparams.seed,
            )
            self.train_datasets = {ds._registry_name: ds for ds in train_datasets_list}
            self.dataset_names = list(self.train_datasets.keys())

            # Log lengths
            train_dataset_lengths = [
                ds.num_samples for ds in self.train_datasets.values()
            ]
            train_dataset_lengths = {
                "Name": self.dataset_names,
                "Length": train_dataset_lengths,
            }
            log_table(
                logger,
                train_dataset_lengths,
                title="Training Dataset Lengths",
                only_rank_zero=True,
            )
            self._setup_val_datasets()

        if stage == "validate" or stage is None:
            if not self.val_datasets_setup:
                self._setup_val_datasets()

        if stage == "test" or stage is None:
            if not self.test_datasets_setup:
                self._setup_test_datasets()

    def train_dataloader(self):
        """
        Returns the DataLoader for training using the new TrainMultiLoader.
        """
        logger.debug(f"Creating training dataloader for datasets {self.dataset_names}.")
        datasets = list(self.train_datasets.values())
        if not datasets:
            return None

        mix_prob = self.hparams.mix_prob if "mix_prob" in self.hparams else 0.0

        dataloader = TrainMultiLoader(
            datasets=datasets,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            mix_prob=mix_prob,
            seed=self.hparams.seed,
        )
        return dataloader

    def _eval_dataloader(self, split: Literal["val", "test"]):
        """
        Creates a standard DataLoader for evaluation using the new EvalMultiLoader.
        """
        datasets_dict = getattr(self, f"{split}_datasets")
        logger.debug(
            f"Creating {split} dataloader for datasets {list(datasets_dict.keys())}."
        )

        datasets = list(datasets_dict.values())
        if not datasets:
            return None

        if split == "test":
            batch_size = 1
        else:
            batch_size = self.hparams.batch_size

        # EvalMultiLoader handles deterministic iteration while injecting metadata
        dataloader = EvalMultiLoader(
            datasets=datasets,
            batch_size=batch_size,
            num_workers=self.hparams.num_workers,
            mode=split,
        )
        logger.debug(
            f"Created {split} dataloader for datasets {list(datasets_dict.keys())}."
        )
        return dataloader

    def val_dataloader(self):
        """
        Returns the DataLoader for validation.
        """
        return self._eval_dataloader(split="val")

    def test_dataloader(self):
        """
        Returns the DataLoader for testing.
        """
        return self._eval_dataloader(split="test")

    def setup_schedulers(self, total_steps: int, current_step: int):
        for _, dataset in self.train_datasets.items():
            dataset.setup_schedulers(total_steps=total_steps, current_step=current_step)

    def get_scheduler_values(self) -> dict:
        """Returns the current values of the multi-view transforms for all datasets.

        Returns:
            dict: A dictionary containing the current values of the multi-view transforms.
        """
        full_value_dict = {}
        for dataset_name, dataset in self.train_datasets.items():
            dataset_value_dict = dataset.get_scheduler_values()
            full_value_dict[dataset_name] = dataset_value_dict
        return full_value_dict

    def get_final_scheduler_values(self) -> dict:
        """Returns the final values of the multi-view transforms for all datasets.

        Returns:
            dict: A dictionary containing the final values of the multi-view transforms.
        """
        full_value_dict = {}
        for dataset_name, dataset in self.train_datasets.items():
            dataset_value_dict = dataset.get_final_scheduler_values()
            full_value_dict[dataset_name] = dataset_value_dict
        return full_value_dict

    def step_schedulers(self) -> dict:
        """Steps the curriculums in the the multi-view transforms of all datasets.

        Returns:
            dict: A dictionary containing the values returned by each dataset's step method.
        """
        full_value_dict = {}
        for dataset_name, dataset in self.train_datasets.items():
            dataset_value_dict = dataset.step_schedulers()
            full_value_dict[dataset_name] = dataset_value_dict
        return full_value_dict

    def full_scene_dataloader(
        self,
        dataset_name: str,
        split: str,
        batch_size: int = None,
    ) -> torch.utils.data.DataLoader:
        """
        Returns a DataLoader for a subset of a specified dataset.
        This method dispatches to the correct implementation based on dataset type.
        """
        # First check if it was already instantiated, if yes, return
        if (
            dataset_name in self.full_scene_datasets
            and split in self.full_scene_datasets[dataset_name]
        ):
            full_scene_dataset = self.full_scene_datasets[dataset_name][split]
        else:
            Dataset, kwargs = auto_get_class(
                self.dataset_node,
                name_of_class=dataset_name,
                split=split,
                mode=DatasetMode.LOG,
                seed=self.hparams.seed,
            )
            Dataset: DefaultWebDataset = Dataset
            full_scene_dataset = Dataset(**kwargs)
            self.full_scene_datasets[dataset_name][split] = full_scene_dataset

        # EvalMultiLoader handles deterministic iteration while injecting metadata
        if batch_size is None:
            batch_size = self.hparams.batch_size

        full_scene_dataloader = EvalMultiLoader(
            datasets=[full_scene_dataset],
            batch_size=batch_size,
            num_workers=0,
            mode="val",
        )
        return full_scene_dataloader

    def unique_scenes_dataloader(
        self,
        num_scenes: int,
        dataset_name: str,
        split: str,
        batch_size: int = None,
        **kwargs,
    ) -> torch.utils.data.DataLoader:
        """
        Returns a DataLoader for a subset of a specified dataset.
        This method dispatches to the correct implementation based on dataset type.
        """
        # First check if it was already instantiated, if yes, return
        if num_scenes in self.unique_scenes_datasets[dataset_name][split]:
            unique_scenes_dataset = self.unique_scenes_datasets[dataset_name][split][
                num_scenes
            ]
        else:
            # mode is set in Dataset.n_unique_scenes
            Dataset, kwargs = auto_get_class(
                self.dataset_node,
                name_of_class=dataset_name,
                split=split,
                seed=self.hparams.seed,
                **kwargs,
            )
            Dataset: DefaultWebDataset = Dataset
            unique_scenes_dataset = Dataset.n_unique_scenes(
                num_scenes=num_scenes, **kwargs
            )
            self.unique_scenes_datasets[dataset_name][split][
                num_scenes
            ] = unique_scenes_dataset

        # EvalMultiLoader handles deterministic iteration while injecting metadata
        if batch_size is None:
            batch_size = self.hparams.batch_size
        partial_dataloader = EvalMultiLoader(
            datasets=[unique_scenes_dataset],
            batch_size=batch_size,
            num_workers=0,
            mode="val",
        )
        return partial_dataloader

    def select_samples_dataloader(
        self,
        uids: list[str],
        dataset_name: str,
        split: str,
        batch_size: int = None,
        **kwargs,
    ) -> torch.utils.data.DataLoader:
        """
        Returns a DataLoader for a subset of a specified dataset.
        This method dispatches to the correct implementation based on dataset type.
        """
        # First check if it was already instantiated, if yes, return
        uid_hash = hash(tuple(uids))
        if uid_hash in self.select_samples_datasets[dataset_name][split]:
            select_samples_dataset = self.select_samples_datasets[dataset_name][split][
                uid_hash
            ]
        else:
            # mode is set in Dataset.select_samples
            Dataset, kwargs = auto_get_class(
                self.dataset_node,
                name_of_class=dataset_name,
                split=split,
                seed=self.hparams.seed,
                **kwargs,
            )
            Dataset: DefaultWebDataset = Dataset
            select_samples_dataset = Dataset.select_samples(
                select_ids=set(uids), **kwargs
            )
            self.select_samples_datasets[dataset_name][split][
                uid_hash
            ] = select_samples_dataset

        # EvalMultiLoader handles deterministic iteration while injecting metadata
        if batch_size is None:
            batch_size = self.hparams.batch_size
        partial_dataloader = EvalMultiLoader(
            datasets=[select_samples_dataset],
            batch_size=batch_size,
            num_workers=0,
            mode="val",
        )
        return partial_dataloader

    # state_dict and load_state_dict methods remain the same
    def _get_dataset_indices(self, split: str):
        datasets = getattr(self, f"{split}_datasets", None)
        if datasets is not None:
            return {name: getattr(ds, "indices", None) for name, ds in datasets.items()}
        return None

    def state_dict(self):
        return {
            "train_indices": self._get_dataset_indices("train"),
            "val_indices": self._get_dataset_indices("val"),
            "test_indices": self._get_dataset_indices("test"),
        }

    def load_state_dict(self, state_dict):
        if state_dict.get("train_indices") is not None:
            for name, indices in state_dict["train_indices"].items():
                if name in self.train_datasets:
                    setattr(self.train_datasets[name], "indices", indices)
        if state_dict.get("val_indices") is not None:
            for name, indices in state_dict["val_indices"].items():
                if name in self.val_datasets:
                    setattr(self.val_datasets[name], "indices", indices)
        if state_dict.get("test_indices") is not None:
            for name, indices in state_dict["test_indices"].items():
                if name in self.test_datasets:
                    setattr(self.test_datasets[name], "indices", indices)
