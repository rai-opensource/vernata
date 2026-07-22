# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
import copy

from omegaconf import DictConfig, ListConfig
from orchestrator.stages import CATEGORY_NAME as STAGE_CATEGORY_NAME
from orchestrator.stages import Stage, StageInput
from vernata_utils.core import Config, Registry, registry

registry = Registry()


class Orchestrator:
    def __init__(self, config: Config):
        unresolved_config = copy.deepcopy(config.get_config())
        self.config = unresolved_config

        self.stages_configs: ListConfig = self.config.orchestrate.stages
        self.group_name = self.config.name

    def run(self):
        """
        Execute the actual training plan, stage by stage.
        """
        wandb_run_ids = []
        last_model_state_dict = None
        for idx, stage_config in enumerate(self.stages_configs, start=1):
            stage_config: DictConfig = stage_config
            stage_type = stage_config.type
            stage_name = stage_config.name
            stage_kwargs = stage_config.kwargs

            stage_name = f"[{self.config.name}][{idx}]{stage_name}"
            StageClass = registry.get(category=STAGE_CATEGORY_NAME, name=stage_type)
            stage: Stage = StageClass(
                unresolved_config=self.config,
                group_name=self.group_name,
                stage_number=idx,
                stage_name=stage_name,
            )
            stage_input = StageInput(
                model_state_dict=last_model_state_dict, stage_config=stage_kwargs
            )
            stage_output = stage.run(stage_input=stage_input)

            wandb_run_ids.append(stage_output.wandb_run_id)
            last_model_state_dict = stage_output.model_state_dict
