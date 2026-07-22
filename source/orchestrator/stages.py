# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
import copy
import os
import tempfile
import time
from abc import ABC, abstractmethod
from datetime import timedelta
from typing import Any

import pytorch_lightning as pl
import torch
import wandb
import yaml
from dataset_manager import DataModule
from models.model.vernata_inference import VernataInference
from omegaconf import DictConfig, ListConfig, OmegaConf
from orchestrator import StageConfig, StageInput, StageOutput
from overrides import EnforceOverrides, override
from peft import PeftModel
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.utilities.rank_zero import rank_zero_only
from vernata_utils.core import (
    Config,
    Registry,
    auto_get_class,
    auto_instantiate_class,
    auto_instantiate_classes_from_list,
    get_logger,
    to_dict,
)
from vernata_utils.inference.inference_utils import (
    download_artifact_config,
    download_model,
)

CATEGORY_NAME = "strategy"

registry = Registry()
logger = get_logger(__file__)


# ============================================================================
# Component Classes - Separation of Concerns
# ============================================================================


class StageConfigManager:
    """Handles all config loading and management operations."""

    def __init__(self, unresolved_config: dict):
        self.unresolved_config = copy.deepcopy(unresolved_config)

    def apply_stage_overrides(self, stage_overrides: dict | None) -> dict:
        """Apply stage-specific config overrides to unresolved config."""
        if isinstance(stage_overrides, (DictConfig, ListConfig)):
            stage_overrides = OmegaConf.to_container(stage_overrides)

        unresolved = copy.deepcopy(self.unresolved_config)
        if stage_overrides is not None:
            logger.info("Applying stage-specific config overrides.")
            unresolved = Config(unresolved).update(stage_overrides).get_config()
        self.unresolved_config = unresolved
        return unresolved

    @staticmethod
    def resolve_config(unresolved_config: dict, inplace: bool = False) -> Config:
        """Resolve config from unresolved dict."""
        if not inplace:
            unresolved_config = copy.deepcopy(unresolved_config)
        config = Config(unresolved_config)
        config.resolve()
        config.set_read_only(True)
        return config

    def save_unresolved_config_artifact(
        self, unresolved_config: dict, wandb_logger: WandbLogger, stage_name: str
    ):
        """Save the current unresolved config as a wandb artifact."""
        if rank_zero_only.rank == 0:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".yaml", delete=True
            ) as f:
                yaml.dump(OmegaConf.to_container(unresolved_config, resolve=False), f)
                config_file_path = f.name

                artifact = wandb.Artifact(
                    name=f"unresolved-config",
                    type="config",
                    description=f"Unresolved configuration for {stage_name}",
                )
                artifact.add_file(config_file_path)
                wandb_logger.experiment.log_artifact(artifact)
            logger.info(f"✅ Saved unresolved config artifact for {stage_name}.")

    def remove_keys(self, config: dict, keys: list[str]):
        """Remove keys from config dict for backwards compatibility.

        Supports dot-notation for nested keys (e.g. 'model.old_param').
        """
        for key in keys:
            parts = key.split(".")
            target = config
            for part in parts[:-1]:
                if not isinstance(target, dict) or part not in target:
                    break
                target = target[part]
            else:
                leaf = parts[-1]
                if isinstance(target, dict) and leaf in target:
                    del target[leaf]
                    logger.info(
                        f"Removed key '{key}' from checkpoint unresolved config."
                    )

    def load_unresolved_config_from_yaml(self, yaml_path: str) -> dict:
        def pathlib_constructor(loader, node):
            # "construct_sequence" loads the list of arguments (e.g., ['path', 'to', 'file'])
            args = loader.construct_sequence(node)
            # Join them back into a single path string
            return os.path.join(*args)

        # Register the constructor for the specific tag found in your error
        yaml.SafeLoader.add_constructor(
            "tag:yaml.org,2002:python/object/apply:pathlib.PosixPath",
            pathlib_constructor,
        )

        # Optional: Register for WindowsPath just in case
        yaml.SafeLoader.add_constructor(
            "tag:yaml.org,2002:python/object/apply:pathlib.WindowsPath",
            pathlib_constructor,
        )

        """Load unresolved config from yaml file."""
        with open(yaml_path, "r") as f:
            unresolved_config = yaml.safe_load(f)
        logger.info("✅ Successfully loaded unresolved config from yaml.")

        return unresolved_config

    def download_unresolved_config(
        self, inference_cfg: dict, model_save_dir: str
    ) -> str:
        """
        Downloads the unresolved config from wandb.
        Priority:
        1. Check for an Artifact named 'unresolved-config'
        2. Check for a Run File named 'unresolved-config.yaml'
        """
        run_id = inference_cfg.wandb.run_id

        api = wandb.Api()
        if inference_cfg.load_from in {"wandb"}:
            artifact_path = inference_cfg.wandb.artifact_path
            entity, project = artifact_path.split("/")[:2]
        else:
            raise ValueError(f"Unknown load_from value: {inference_cfg.load_from}")

        artifact_save_dir = os.path.join(model_save_dir, entity, project, run_id)
        unresolved_config_path = os.path.join(
            artifact_save_dir, "unresolved-config.yaml"
        )

        # 0. Early exit if file already exists locally
        if os.path.exists(unresolved_config_path):
            logger.info(
                f"Unresolved config already exists at: {unresolved_config_path}"
            )
            return unresolved_config_path

        run_path = f"{entity}/{project}/{run_id}"
        run = api.run(run_path)
        os.makedirs(artifact_save_dir, exist_ok=True)

        # ---------------------------------------------------------
        # 1. Try to find it in Output Artifacts (The new preferred way)
        # ---------------------------------------------------------
        try:
            logged_artifacts = run.logged_artifacts()
            for artifact in logged_artifacts:
                # Clean the name to ignore version (e.g., 'unresolved-config:v0' -> 'unresolved-config')
                artifact_base_name = artifact.name.split(":")[0]

                if artifact_base_name == "unresolved-config":
                    logger.info(f"Found artifact '{artifact.name}'. Downloading...")
                    artifact.download(root=artifact_save_dir)
                    config_name = list(artifact.manifest.entries.keys())[0]
                    unresolved_config_path = os.path.join(
                        artifact_save_dir, config_name
                    )

                    # Verify the specific file exists inside the downloaded artifact folder
                    if os.path.exists(unresolved_config_path):
                        return unresolved_config_path
        except Exception as e:
            logger.warning(f"Error checking artifacts, falling back to files: {e}")

        # ---------------------------------------------------------
        # 2. Fallback: Try to find it in Run Files (Old way)
        # ---------------------------------------------------------
        logger.info("Artifact not found (or empty). Checking Run Files...")

        target_file = None
        for file in run.files():
            if file.name == "unresolved-config.yaml":
                target_file = file
                break

        if target_file is None:
            raise ValueError(
                f"No 'unresolved-config' artifact AND no 'unresolved-config.yaml' file found in run {run_id}"
            )

        # Download the file
        target_file.download(root=artifact_save_dir, replace=True)

        if not os.path.exists(unresolved_config_path):
            raise FileNotFoundError(
                f"Download reported success, but file is missing at {unresolved_config_path}"
            )

        logger.info(
            f"Unresolved config downloaded via Run Files to: {unresolved_config_path}"
        )

        return unresolved_config_path


class StageModelLoader:
    """Handles all model loading strategies."""

    def __init__(self, model_save_dir: str):
        self.model_save_dir = model_save_dir

    def get_model_paths(self, inference_cfg: dict) -> tuple[str, str]:
        """Get model and config paths from wandb or local."""
        load_from = inference_cfg.load_from

        if load_from in {"wandb"}:
            run_id = inference_cfg.wandb.run_id
            artifact_path = inference_cfg.wandb.artifact_path
            logger.info(
                f"Downloading model artifact {artifact_path} from run ID {run_id}."
            )
            model_path, config_path = download_model(
                artifact_path, run_id, self.model_save_dir
            )
        elif load_from == "local":
            model_path = inference_cfg.local.model_path
            logger.info(f"Loading model checkpoint from local path: {model_path}.")
            config_path = None  # config is handled separately in _load_from_vernata
        else:
            raise ValueError(f"Unknown load_from value: {load_from}")

        return model_path, config_path

    def load_vernata_model(
        self,
        config: DictConfig,
        stage_config: StageConfig,
        full_stage_name: str,
    ) -> Any:
        """Load Vernata model using config (for training stages)."""
        logger.info(f"Instantiating Vernata model for {full_stage_name}.")
        Model, model_config = auto_get_class(config.model, return_omegaconf=True)
        sonata_config = model_config.pop("load_sonata")
        model = Model.build_stage(
            model_config=model_config,
            sonata_config=sonata_config,
            stage_config=stage_config,
        )
        return model

    def load_model(
        self,
        config: DictConfig,
        stage_config: StageConfig,
        full_stage_name: str,
        model_type: str,
    ) -> Any:
        """Load model based on model_type.

        Args:
            stage_config: Stage configuration
            full_stage_name: Name of the stage for logging
            model_type: Type of model to load ('vernata')

        Returns:
            Loaded model instance

        Raises:
            ValueError: If model_type is not supported
        """
        if model_type == "vernata":
            return self.load_vernata_model(
                config=config,
                stage_config=stage_config,
                full_stage_name=full_stage_name,
            )
        else:
            raise ValueError(
                f"Unsupported model_type: {model_type}. "
                f"Supported types are: 'vernata'"
            )

    def load_checkpoint_state_dict(self, model_path: str) -> dict:
        """Load state dict from checkpoint file."""
        checkpoint = torch.load(model_path, weights_only=False, map_location="cpu")
        return checkpoint["state_dict"]

    def load_vernata_inference_model(
        self,
        state_dict: dict,
        load_config: Config,
        inference_cfg: dict,
    ) -> VernataInference:
        """Load VernataInference model from state dict."""
        inference_config = {}
        inference_config["model"] = load_config.model.vernata
        inference_config = OmegaConf.create(inference_config)

        state_dict_names = list(state_dict.keys())
        if any(name.startswith("teacher.") for name in state_dict_names):
            model = VernataInference.from_vernata_checkpoint(
                state_dict=state_dict,
                config=inference_config,
                load_pretrained_head=inference_cfg.load_pretrained_head,
                inference=load_config.model.inference.inference,
            )
        elif any(name.startswith("backbone.") for name in state_dict_names):
            model = VernataInference.from_vernata_inference_checkpoint(
                state_dict=state_dict,
                config=inference_config,
                load_pretrained_head=inference_cfg.load_pretrained_head,
                inference=load_config.model.inference.inference,
            )
        else:
            raise ValueError("Unknown state_dict format for loading Vernata model.")

        return model

    def load_sonata_inference_model(self, config: Config) -> VernataInference:
        """Load VernataInference model from sonata checkpoint."""
        model = VernataInference.from_sonata_checkpoint(config)
        return model

    def load_inference_model(self, config: Config) -> VernataInference:
        model = VernataInference.from_config(config)
        return model


class StageResourceManager:
    """Handles trainer, datamodule, callbacks, and cleanup."""

    def __init__(self, group_name: str, stage_name: str):
        self.group_name = group_name
        self.stage_name = stage_name

    def setup_wandb_logger(self, config: Config) -> WandbLogger:
        """Setup wandb logger with appropriate config."""
        pl.seed_everything(config.seed, workers=True)

        wandb_kwargs_dict = to_dict(config.logging.wandb)
        wandb_kwargs_dict["group"] = self.group_name
        wandb_kwargs_dict["name"] = self.stage_name
        if rank_zero_only.rank != 0:
            wandb_kwargs_dict["mode"] = "disabled"

        wandb_logger = WandbLogger(
            settings=wandb.Settings(start_method="thread"),
            **wandb_kwargs_dict,
        )

        if rank_zero_only.rank == 0:
            wandb_safe_config = config.get_wandb_safe_dict()
            wandb_logger.experiment.config.update(wandb_safe_config)

        return wandb_logger

    def setup_datamodule(
        self, config: Config, inference_mode: bool, full_stage_name: str
    ) -> DataModule:
        """Setup datamodule with appropriate config."""
        logger.info(f"Instantiating data module for {full_stage_name}.")
        dataloader_kwargs_dict = to_dict(config.dataloader)

        logger.debug("DataModule kwargs:")
        for k, v in dataloader_kwargs_dict.items():
            logger.debug(f"  {k}: {v}")

        persistent_workers = dataloader_kwargs_dict.get("persistent_workers", True)
        dataloader_kwargs_dict["persistent_workers"] = persistent_workers

        data_module = DataModule(
            dataset_node=config.dataset,
            inference_mode=inference_mode,
            **dataloader_kwargs_dict,
        )
        return data_module

    def setup_trainer(self, config: Config, wandb_logger: WandbLogger) -> pl.Trainer:
        """Setup PyTorch Lightning trainer."""
        profiler = auto_instantiate_class(config.profiler)
        callbacks = auto_instantiate_classes_from_list(config.callbacks)

        trainer_kwargs_dict = to_dict(config.trainer)
        strategy = trainer_kwargs_dict.pop("strategy", None)

        if strategy is not None and "ddp" in strategy.lower():
            if strategy.lower() == "ddp":
                find_unused_parameters = False
            elif strategy.lower() == "ddp_find_unused_parameters_true":
                find_unused_parameters = True
            else:
                raise ValueError(f"Unknown DDP strategy: {strategy}")

            ddp_strategy = DDPStrategy(
                timeout=timedelta(minutes=180),
                find_unused_parameters=find_unused_parameters,
            )
            trainer_kwargs_dict["strategy"] = ddp_strategy

        trainer = pl.Trainer(
            logger=wandb_logger,
            profiler=profiler,
            callbacks=callbacks,
            **trainer_kwargs_dict,
        )
        return trainer

    def cleanup_training_stage(self, model: Any) -> StageOutput:
        """Clean up after training stage and prepare output."""
        if rank_zero_only.rank == 0:
            run_id = wandb.run.id
            wandb.finish()

        # We'll handle these in the stage itself
        # Just return the structure
        if isinstance(model.student, PeftModel):
            model.student = model.student.merge_and_unload()
        if isinstance(model.teacher, PeftModel):
            model.teacher = model.teacher.merge_and_unload()

        output_dict = StageOutput(
            model_state_dict=model.state_dict(),
            wandb_run_id=run_id,
        )
        return output_dict

    def cleanup_inference_stage(self, model: Any) -> StageOutput:
        """Clean up after inference stage and prepare output."""
        if rank_zero_only.rank == 0:
            run_id = wandb.run.id
            wandb.finish()

        if isinstance(model, PeftModel):
            model = model.merge_and_unload()

        output_dict = StageOutput(
            model_state_dict=model.state_dict(),
            wandb_run_id=run_id,
        )
        return output_dict


# ============================================================================
# Base Stage Class
# ============================================================================


class Stage(ABC, EnforceOverrides):
    """Base class for all stages with template method pattern."""

    def __init__(
        self,
        unresolved_config: dict,
        group_name: str,
        stage_number: int,
        stage_name: str | None,
    ):
        self.unresolved_config = unresolved_config
        self.group_name = group_name
        self.stage_number = stage_number
        self.stage_name = stage_name
        self.full_stage_name = f"stage {stage_number}: {stage_name}"

        # Initialize component managers
        self.config_manager = StageConfigManager(unresolved_config)
        self.resource_manager = StageResourceManager(self.group_name, self.stage_name)

        # These will be set during setup
        self.config = None
        self.model_loader = None
        self.trainer = None
        self.model = None
        self.data_module = None

    @abstractmethod
    def setup(self, stage_input: StageInput):
        """Setup the stage. Must be implemented by subclasses."""
        raise NotImplementedError()

    @abstractmethod
    def _execute(self):
        """Execute the stage's main operation. Must be implemented by subclasses."""
        raise NotImplementedError()

    def _teardown(self) -> StageOutput:
        """Clean up and return stage output. Can be overridden by subclasses."""
        output = self.resource_manager.cleanup_training_stage(self.model)

        # Clean up memory
        del self.trainer
        del self.data_module
        torch.cuda.empty_cache()

        return output

    def run(self, stage_input: StageInput) -> StageOutput:
        """Template method that defines the stage execution flow."""
        logger.info(f"Starting setup for {self.full_stage_name}.")
        self.setup(stage_input=stage_input)

        logger.info(f"Starting execution for {self.full_stage_name}.")
        self._execute()
        logger.info(f"Finished execution for {self.full_stage_name}.")

        output = self._teardown()
        logger.info(f"Finished teardown for {self.full_stage_name}.")

        return output


# ============================================================================
# Training Stage Base - Common setup for training stages
# ============================================================================


class TrainingStage(Stage):
    """Base class for stages that perform model training."""

    def _setup_standard(
        self,
        stage_input: StageInput,
        stage_config: StageConfig,
        model_type: str,
    ):
        """Common setup logic for training stages.

        Args:
            stage_input: Input from previous stage
            stage_config: Configuration for this stage
            model_type: Type of model to load ('vernata')
        """
        # Apply stage overrides to unresolved config
        unresolved_config = self.config_manager.apply_stage_overrides(
            stage_input.stage_config
        )

        # Setup wandb logger (needs resolved config)
        temp_config = self.config_manager.resolve_config(unresolved_config)
        wandb_logger = self.resource_manager.setup_wandb_logger(temp_config)

        # Save unresolved config BEFORE resolving
        self.config_manager.save_unresolved_config_artifact(
            unresolved_config, wandb_logger, self.full_stage_name
        )

        # Now resolve config for actual use
        self.config = self.config_manager.resolve_config(unresolved_config)
        self.model_loader = StageModelLoader(self.config.paths.wandb_save_dir)

        # Load model
        self.model = self.model_loader.load_model(
            self.config, stage_config, self.full_stage_name, model_type
        )

        if model_type == "vernata":
            inference_mode = False
        else:
            raise ValueError(
                f"Unsupported model_type: {model_type}. "
                f"Supported types are: 'vernata'"
            )

        # Setup datamodule
        self.data_module = self.resource_manager.setup_datamodule(
            config=self.config,
            inference_mode=inference_mode,
            full_stage_name=self.full_stage_name,
        )

        # Setup trainer
        self.trainer = self.resource_manager.setup_trainer(self.config, wandb_logger)

    @override
    def _execute(self):
        """Default execution is fitting."""
        self.trainer.fit(
            model=self.model,
            datamodule=self.data_module,
            ckpt_path=None,
        )


# ============================================================================
# Concrete Stage Implementations
# ============================================================================


@registry.register(category=CATEGORY_NAME, name="finetuning")
class FinetuningStage(TrainingStage):
    """Stage for finetuning models."""

    @override
    def __init__(
        self,
        unresolved_config: dict,
        group_name: str,
        stage_number: int,
        stage_name: str | None = None,
    ):
        if stage_name is None:
            stage_name = "Finetuning"

        super().__init__(
            unresolved_config=unresolved_config,
            group_name=group_name,
            stage_number=stage_number,
            stage_name=stage_name,
        )

    @override
    def setup(self, stage_input: StageInput):
        """Setup finetuning stage."""
        # Prepare state dicts
        if stage_input.has_model_state_dict:
            teacher_state_dict = stage_input.teacher_state_dict
            student_state_dict = copy.deepcopy(teacher_state_dict)
            other_state_dict = stage_input.other_state_dict
        else:
            student_state_dict = None
            teacher_state_dict = None
            other_state_dict = {}

        stage_config = StageConfig(
            enable_ema_update=True,
            student=student_state_dict,
            teacher=teacher_state_dict,
            other_state_dict=other_state_dict,
        )

        model_type = stage_input.stage_config.model._registry_name_
        self._setup_standard(stage_input, stage_config, model_type=model_type)


@registry.register(category=CATEGORY_NAME, name="downstream_segmentation")
class DownstreamSegmentationStage(Stage):
    """Stage for downstream segmentation tasks."""

    @override
    def __init__(
        self,
        unresolved_config: dict,
        group_name: str,
        stage_number: int,
        stage_name: str | None = None,
    ):
        if stage_name is None:
            stage_name = "Downstream Segmentation"

        super().__init__(
            unresolved_config=unresolved_config,
            group_name=group_name,
            stage_number=stage_number,
            stage_name=stage_name,
        )

    def _load_from_vernata(
        self, stage_input: StageInput, inference_cfg: dict, temp_config: Config
    ) -> tuple[dict, dict, dict]:
        """Load model and config from a vernata checkpoint (wandb or fully local)."""
        load_from = inference_cfg.load_from

        # ── 1. Load state dict ────────────────────────────────────────────────
        if stage_input.has_model_state_dict:
            logger.info("Loading model from previous stage.")
            state_dict = stage_input.model_state_dict
        else:
            logger.info("Loading model checkpoint.")
            temp_model_loader = StageModelLoader(temp_config.paths.wandb_save_dir)
            model_path, _ = temp_model_loader.get_model_paths(inference_cfg)
            state_dict = temp_model_loader.load_checkpoint_state_dict(model_path)

        # ── 2. Load unresolved config ─────────────────────────────────────────
        if load_from == "local":
            # Fully local: read config YAML from disk, no wandb
            config_path = getattr(inference_cfg.local, "config_path", None)
            if config_path is not None:
                logger.info(f"Loading unresolved config from local path: {config_path}")
                ckpt_unresolved_config = (
                    self.config_manager.load_unresolved_config_from_yaml(config_path)
                )
            else:
                logger.info(
                    "No config_path provided for local load – using base config with stage overrides only."
                )
                ckpt_unresolved_config = copy.deepcopy(
                    self.config_manager.unresolved_config
                )
        else:
            # wandb path: download unresolved config from the run
            logger.info("Downloading unresolved config from wandb.")
            ckpt_unresolved_config_path = (
                self.config_manager.download_unresolved_config(
                    inference_cfg, temp_config.paths.wandb_save_dir
                )
            )
            ckpt_unresolved_config = (
                self.config_manager.load_unresolved_config_from_yaml(
                    ckpt_unresolved_config_path
                )
            )

        # ── 3. Apply stage overrides ──────────────────────────────────────────
        # Keys to remove from checkpoint config for backwards compatibility
        keys_to_remove = self.config_manager.unresolved_config.get(
            "remove_checkpoint_config_keys", []
        )
        self.config_manager.remove_keys(ckpt_unresolved_config, list(keys_to_remove))

        # Remove stale stage_configs from the checkpoint config to avoid
        # interpolation bugs when merging with the current stage overrides.
        if "stage_configs" in ckpt_unresolved_config:
            self.config_manager.remove_keys(
                ckpt_unresolved_config, ["stage_configs", "_stage_overrides"]
            )
            logger.info("Removed 'stage_configs' from checkpoint unresolved config.")

        unresolved_config = self.config_manager.apply_stage_overrides(
            ckpt_unresolved_config
        )
        unresolved_config = self.config_manager.apply_stage_overrides(
            stage_input.stage_config
        )
        unresolved_config = self.config_manager.apply_stage_overrides(
            {"_stage_overrides": stage_input.stage_config}
        )

        return state_dict, unresolved_config, inference_cfg

    def _load_from_sonata(self, stage_input: StageInput) -> tuple[None, dict]:
        """Prepare for loading model from sonata checkpoint."""
        # Apply stage overrides to base config
        unresolved_config = self.config_manager.apply_stage_overrides(
            stage_input.stage_config
        )
        unresolved_config = self.config_manager.apply_stage_overrides(
            {"_stage_overrides": stage_input.stage_config}
        )
        return None, unresolved_config

    def _load_default_config(self, stage_input: StageInput) -> tuple[None, dict]:
        """Prepare the default config."""
        # Apply stage overrides to base config
        unresolved_config = self.config_manager.apply_stage_overrides(
            stage_input.stage_config
        )
        return None, unresolved_config

    @override
    def setup(self, stage_input: StageInput):
        """Setup downstream segmentation stage."""
        # First resolve config to get inference settings
        temp_config = self.unresolved_config
        inference_cfg = stage_input.stage_config.model.inference
        has_model_state_dict = stage_input.has_model_state_dict
        load_from = inference_cfg.load_from

        # Determine model type to load
        if has_model_state_dict or load_from in {"wandb", "local"}:
            model_type_loaded = "vernata"
        elif load_from == "sonata":
            model_type_loaded = "sonata"
        elif load_from is None:
            model_type_loaded = None
        else:
            raise ValueError(
                f"Cannot load model: has_model_state_dict={has_model_state_dict}, "
                f"load_from={load_from}"
            )

        # Load model and prepare unresolved config
        if model_type_loaded == "vernata":
            state_dict, unresolved_config, inference_cfg = self._load_from_vernata(
                stage_input=stage_input,
                inference_cfg=inference_cfg,
                temp_config=temp_config,
            )
        elif model_type_loaded == "sonata":
            state_dict, unresolved_config = self._load_from_sonata(stage_input)
        elif model_type_loaded is None:
            logger.info("No model loading specified. Proceeding without loading.")
            state_dict, unresolved_config = self._load_default_config(stage_input)
        else:
            raise ValueError(f"Unknown model type to load: {model_type_loaded}")

        # Setup wandb logger
        temp_config = self.config_manager.resolve_config(unresolved_config)
        wandb_logger = self.resource_manager.setup_wandb_logger(temp_config)

        # Save unresolved config BEFORE resolving
        self.config_manager.save_unresolved_config_artifact(
            unresolved_config, wandb_logger, self.full_stage_name
        )

        # Now resolve config for actual use
        self.config = self.config_manager.resolve_config(unresolved_config)
        self.model_loader = StageModelLoader(self.config.paths.wandb_save_dir)

        # Load model
        if model_type_loaded == "vernata":
            model = self.model_loader.load_vernata_inference_model(
                state_dict=state_dict,
                load_config=self.config,
                inference_cfg=inference_cfg,
            )
        elif model_type_loaded == "sonata":
            model = self.model_loader.load_sonata_inference_model(self.config)
        elif model_type_loaded is None:
            model = self.model_loader.load_inference_model(self.config)

        self.model = model

        # Setup datamodule
        self.data_module = self.resource_manager.setup_datamodule(
            self.config, inference_mode=True, full_stage_name=self.full_stage_name
        )

        # Setup trainer
        self.trainer = self.resource_manager.setup_trainer(self.config, wandb_logger)

    @override
    def _execute(self):
        """Execute downstream segmentation (fitting)."""
        self.trainer.fit(
            model=self.model,
            datamodule=self.data_module,
            ckpt_path=None,
        )

    @override
    def _teardown(self) -> StageOutput:
        """Clean up inference stage."""
        output = self.resource_manager.cleanup_inference_stage(self.model)

        del self.trainer
        del self.data_module
        torch.cuda.empty_cache()

        return output


@registry.register(category=CATEGORY_NAME, name="validation")
class ValidationStage(DownstreamSegmentationStage):
    """Stage for validation only (no training)."""

    @override
    def __init__(
        self,
        unresolved_config: dict,
        group_name: str,
        stage_number: int,
        stage_name: str | None = None,
    ):
        if stage_name is None:
            stage_name = "Validation"

        super().__init__(
            unresolved_config=unresolved_config,
            group_name=group_name,
            stage_number=stage_number,
            stage_name=stage_name,
        )

    @override
    def _execute(self):
        """Execute validation."""
        self.trainer.validate(
            model=self.model,
            datamodule=self.data_module,
            ckpt_path=None,
        )

    @override
    def run(self, stage_input: StageInput) -> StageOutput:
        """Custom run method with validation-specific logging."""
        logger.info(f"Starting setup for {self.full_stage_name}.")
        self.setup(stage_input=stage_input)

        logger.info(f"Starting validation for {self.full_stage_name}.")
        self._execute()
        logger.info(f"Finished validation for {self.full_stage_name}.")

        output = self._teardown()
        logger.info(f"Finished teardown for {self.full_stage_name}.")

        return output
