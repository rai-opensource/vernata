# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
from pytorch_lightning.profilers import AdvancedProfiler as AdvancedProfilerPTL
from pytorch_lightning.profilers import PassThroughProfiler as PassThroughProfilerPTL
from pytorch_lightning.profilers import SimpleProfiler as SimpleProfilerPTL
from lightning.pytorch.profilers import PyTorchProfiler as PyTorchProfilerTORCH
from vernata_utils.core import Config, Registry

registry = Registry()

CATEGORY_NAME = "profiler"


@registry.register(category=CATEGORY_NAME, name="passthrough")
class PassThroughProfiler(PassThroughProfilerPTL):
    pass


@registry.register(category=CATEGORY_NAME, name="pytorch")
class PyTorchProfiler(PyTorchProfilerTORCH):
    pass


@registry.register(category=CATEGORY_NAME, name="simple")
class SimpleProfiler(SimpleProfilerPTL):
    pass


@registry.register(category=CATEGORY_NAME, name="advanced")
class AdvancedProfiler(AdvancedProfilerPTL):
    pass
