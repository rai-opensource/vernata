# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
import datetime
import os
from functools import wraps
from typing import Callable, Optional, TypeVar

import torch.distributed as dist
from pytorch_lightning.utilities.rank_zero import rank_zero_only
from typing_extensions import ParamSpec
from vernata_utils.core import get_logger

logger = get_logger(__file__)

# For precise type hinting
P = ParamSpec("P")
T = TypeVar("T")


def rank_zero_only_with_barrier(fn: Callable[P, T]) -> Callable[P, Optional[T]]:
    """
    A decorator that ensures a function runs only on rank 0 and that all other
    processes wait for it to complete before proceeding.
    """

    @wraps(fn)
    def wrapped_fn(*args: P.args, **kwargs: P.kwargs) -> Optional[T]:
        rank = rank_zero_only.rank
        now = datetime.datetime.now()
        timestamp = f"{now:%Y-%m-%d %H:%M:%S},{now.microsecond//1000:03d}"
        pid = os.getpid()

        func_name = fn.__name__
        # Check if this is a method call (if so, 'self' will be the first argument)
        if args:
            # Get the class name from the instance (args[0])
            class_name = args[0].__class__.__name__
            func_name = f"{class_name}.{func_name}"

        print(
            f"{timestamp} DEBUG "
            f"[{pid}] Rank {rank} entering rank_zero_only_with_barrier for function {func_name}",
            flush=True,
        )

        # ... (rest of the function is the same)
        # ...

        result = None
        if rank == 0:
            print(
                f"{timestamp} DEBUG "
                f"[{pid}] Rank {rank} calling rank_zero_only_with_barrier function {func_name}",
                flush=True,
            )
            result = fn(*args, **kwargs)
            print(
                f"{timestamp} DEBUG "
                f"[{pid}] Rank {rank} got rank_zero_only_with_barrier result for function {func_name}",
                flush=True,
            )

        if dist.is_initialized():
            dist.barrier()

        print(
            f"{timestamp} DEBUG "
            f"[{pid}] Rank {rank} exiting rank_zero_only_with_barrier for function {func_name}",
            flush=True,
        )
        return result

    return wrapped_fn
