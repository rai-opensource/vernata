# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
    OnExceptionCheckpoint,
    RichModelSummary,
    RichProgressBar,
    ThroughputMonitor,
)
from pytorch_lightning.callbacks.progress.rich_progress import RichProgressBarTheme
from vernata_utils.core import Registry

from . import CATEGORY_NAME

registry = Registry()


@registry.register(category=CATEGORY_NAME, name="checkpoint")
class CheckpointCallback(ModelCheckpoint):
    pass


@registry.register(category=CATEGORY_NAME, name="early_stopping")
class EarlyStoppingCallback(EarlyStopping):
    pass


@registry.register(category=CATEGORY_NAME, name="lr_monitor")
class LearningRateMonitorCallback(LearningRateMonitor):
    pass


@registry.register(category=CATEGORY_NAME, name="model_summary")
class ModelSummaryCallback(RichModelSummary):
    pass


@registry.register(category=CATEGORY_NAME, name="on_exception")
class OnExceptionCheckpointCallback(OnExceptionCheckpoint):
    pass


@registry.register(category=CATEGORY_NAME, name="rich_progress")
class RichProgressBarCallback(RichProgressBar):
    def __init__(self, refresh_rate=1, leave=False, console_kwargs=None):
        theme = RichProgressBarTheme(
            description="green_yellow",
            progress_bar="green1",
            progress_bar_finished="green1",
            progress_bar_pulse="#6206E0",
            batch_progress="green_yellow",
            time="grey82",
            processing_speed="grey82",
            metrics="grey82",
            metrics_text_delimiter="\n",
            metrics_format=".3e",
        )
        super().__init__(refresh_rate, leave, theme, console_kwargs)


def _batch_size_fn(batch) -> int:
    return batch.features_3d.shape[0]


def _length_fn(batch) -> int:
    return batch.features_3d.shape[1]


@registry.register(category=CATEGORY_NAME, name="throughput_monitor", usable=False)
class ThroughputMonitorCallback(ThroughputMonitor):
    def __init__(self, **kwargs):
        super().__init__(_batch_size_fn, _length_fn, **kwargs)
