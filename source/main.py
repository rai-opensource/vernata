# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch

torch.set_num_threads(1)
torch.set_float32_matmul_precision("high")

import multiprocessing as mp

import third_party  # noqa: F401 — register vendored packages
from orchestrator.orchestrator import Orchestrator
from vernata_utils.core import (
    Registry,
    get_logger,
    initialize_hydra_config,
    instantiate_registry,
)

config = initialize_hydra_config()

registry = Registry()
instantiate_registry()
logger = get_logger(__file__)


def main():
    mp.set_start_method("spawn", force=True)

    orchestrator = Orchestrator(config=config)
    orchestrator.run()


if __name__ == "__main__":
    main()
