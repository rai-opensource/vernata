# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
import torch
from pointcept.utils.scheduler import OneCycleLR
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR, LinearLR
from torchtune.training import get_cosine_schedule_with_warmup
from vernata_utils.core import Registry, get_logger, log_unused_args

registry = Registry()
logger = get_logger(__file__)

CATEGORY_NAME = "scheduler"


@registry.register(category=CATEGORY_NAME, name="constant")
class ConstantLrScheduler(ConstantLR):
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        factor: float = 1 / 3,
        total_iters: int = 5,
        last_epoch: int = -1,
        verbose: str = "deprecated",
        *args,
        **kwargs,
    ):
        super().__init__(optimizer, factor, total_iters, last_epoch, verbose)
        log_unused_args(logger=logger, origin=self, *args, **kwargs)


@registry.register(category=CATEGORY_NAME, name="linear")
class LinearLrScheduler(LinearLR):
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        start_factor: float = 1 / 3,
        end_factor: float = 1,
        total_iters: int = 5,
        last_epoch: int = -1,
        verbose: str = "deprecated",
        *args,
        **kwargs,
    ):
        super().__init__(
            optimizer, start_factor, end_factor, total_iters, last_epoch, verbose
        )
        log_unused_args(logger=logger, origin=self, *args, **kwargs)


@registry.register(category=CATEGORY_NAME, name="cosine_with_warmup")
class CosineAnnealingWithWarmupLrScheduler:
    def __new__(
        cls,
        optimizer: torch.optim.Optimizer,
        num_warmup_steps: int,
        num_training_steps: int,
        num_cycles: float = 0.5,
        last_epoch: int = -1,
        *args,
        **kwargs,
    ):
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
            num_cycles=num_cycles,
            last_epoch=last_epoch,
        )
        log_unused_args(logger=logger, origin=scheduler, *args, **kwargs)
        return scheduler


@registry.register(category=CATEGORY_NAME, name="one_cycle_lr")
class OneCycleLrScheduler(OneCycleLR):
    pass


def test_cosine_annealing_with_warmup_scheduler():
    # Create a simple model and optimizer.
    model = torch.nn.Linear(10, 1)
    base_lr = 0.1
    optimizer = torch.optim.SGD(model.parameters(), lr=base_lr)

    # Scheduler parameters.
    num_warmup_steps = 5
    num_training_steps = 20
    num_cycles = 0.5

    # Instantiate our scheduler wrapper.
    scheduler = CosineAnnealingWithWarmupLrScheduler(
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
        num_cycles=num_cycles,
        last_epoch=-1,
    )
    print(scheduler)


if __name__ == "__main__":
    test_cosine_annealing_with_warmup_scheduler()
