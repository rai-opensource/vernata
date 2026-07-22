# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
import os
import sys

import hydra

from .singletons import Singleton  # isort:skip
from .config_manager import Config, to_dict  # isort:skip


# Filter for pytest and jupyter
def _should_exclude(arg_: str) -> bool:
    if arg_.startswith("--f="):
        return True
    elif arg_.endswith(".py"):
        return True
    elif arg_.startswith("--"):
        return True
    elif arg_ == "-v":
        return True
    return False


def initialize_hydra_config() -> Config:
    # Instantiate hydra
    if os.getenv("DISABLE_HYDRA_PARSING", "0") == "1":
        argv = []
    else:
        argv = [arg for arg in sys.argv[1:] if not _should_exclude(arg_=arg)]
    hydra.initialize(version_base=None, config_path="../../../resources/configs/")
    cfg = hydra.compose(config_name="config", overrides=argv)
    config = Config(cfg)
    return config


from .registry import Registry, instantiate_registry  # isort:skip
from .auto_instantiate import (
    auto_get_class,
    auto_get_dict,
    auto_instantiate_class,
    auto_instantiate_classes_from_dict_of_lists,
    auto_instantiate_classes_from_list,
)
from .logging_manager import (
    deep_apply_dict,
    deep_map_dict,
    flatten_dict,
    get_logger,
    log_model_gradient_status,
    log_table,
    log_unused_args,
)

__all__ = [
    "Config",
    "instantiate_registry",
    "to_dict",
    "get_logger",
    "Registry",
    "log_unused_args",
    "auto_get_class",
    "auto_instantiate_class",
    "auto_instantiate_classes_from_list",
    "log_table",
]
