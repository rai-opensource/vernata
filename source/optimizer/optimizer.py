# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
from torch.optim import AdamW
from vernata_utils.core import Registry

registry = Registry()

CATEGORY_NAME = "optimizer"


@registry.register(category=CATEGORY_NAME, name="adamw")
class AdamWOptimizer(AdamW):
    pass
