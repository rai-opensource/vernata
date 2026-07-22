# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
from dataclasses import dataclass

from torch import nn


@dataclass
class StageInput:
    model_state_dict: dict | None
    stage_config: dict | None = None

    @property
    def has_model_state_dict(self):
        return self.model_state_dict is not None

    def _get_state_dict_from_prefix(self, prefix: str) -> dict:
        if not self.has_model_state_dict:
            raise AttributeError("model_state_dict is None, cannot return value.")

        state_dict = {
            k.removeprefix(prefix): v
            for k, v in self.model_state_dict.items()
            if k.startswith(prefix)
        }
        return state_dict

    @property
    def teacher_state_dict(self) -> dict:
        teacher_state_dict = self._get_state_dict_from_prefix("teacher.")
        return teacher_state_dict

    @property
    def student_state_dict(self) -> dict:
        student_state_dict = self._get_state_dict_from_prefix("student.")
        return student_state_dict

    @property
    def other_state_dict(self) -> dict:
        """
        Returns the state dict without the teacher and student prefixes.
        This is useful for any other states that might be saved in the model_state_dict.
        """
        other_states = {
            k: v
            for k, v in self.model_state_dict.items()
            if not (k.startswith("teacher.") or k.startswith("student."))
        }
        return other_states


@dataclass
class StageOutput:
    model_state_dict: dict
    wandb_run_id: str


@dataclass
class StageConfig:
    """Configuration for setting up a stage.

    enable_ema_update (bool): Whether to enable EMA updates for the teacher model.
    student (dict | None): State dict for student (takes precendence over sonata config).
    teacher (dict | None): State dict for teacher (takes precendence over sonata config).
    other_state_dict (dict | None): Additional state_dict to load into the model

    """

    enable_ema_update: bool
    student: dict | None = None
    teacher: dict | None = None
    other_state_dict: dict | None = None
