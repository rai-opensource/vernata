# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
import torch
from omegaconf import DictConfig
from pointcept.models.losses.lovasz import LovaszLoss as PointceptLovaszLoss
from pointcept.models.losses.misc import CrossEntropyLoss as PointceptCrossEntropyLoss
from torch import nn
from torchmetrics import MeanMetric
from vernata_utils.core import Registry, auto_instantiate_classes_from_list

registry = Registry()

CATEGORY_NAME = "loss"


@registry.register(category=CATEGORY_NAME, name="lovasz")
class LovaszLoss(PointceptLovaszLoss):
    pass


@registry.register(category=CATEGORY_NAME, name="cross_entropy")
class CrossEntropyLoss(PointceptCrossEntropyLoss):
    pass


class MultiLoss(nn.Module):
    def __init__(self, loss_config: DictConfig):
        super().__init__()
        Losses = auto_instantiate_classes_from_list(loss_config)
        self.Losses = {Loss._registry_name: Loss for Loss in Losses}
        pass

    def forward(
        self,
        *,
        pred,
        target,
        dict_prefix: str | None = None,
    ) -> tuple[torch.Tensor, dict]:
        total_loss = torch.tensor(0.0, device=pred.device)

        if dict_prefix is not None:
            dict_prefix = f"{dict_prefix}/"

        detailed_dict = {}
        for loss_name, loss in self.Losses.items():
            this_loss = loss(pred, target)
            total_loss += this_loss
            detailed_dict[f"{dict_prefix}{loss_name}_loss"] = this_loss.detach()
        detailed_dict["loss"] = total_loss.detach()

        return total_loss, detailed_dict

    def loss_log_init_dict(self) -> nn.ModuleDict:
        log_dict = {}
        for loss_name in self.Losses.keys():
            log_dict[f"{loss_name}_loss"] = MeanMetric()
        log_dict["loss"] = MeanMetric()
        log_dict = nn.ModuleDict(log_dict)
        return log_dict
