# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
"""
This module provides utility functions for logging and debugging in machine learning
projects, with integration for PyTorch, PyTorch Lightning, and Weights & Biases (W&B).
These utilities simplify the process of managing logs, identifying unused arguments,
and checking the gradient status of neural network models.

Functions:
    - get_logger: Configures a logger for a specific module, with optional integration
                  for Weights & Biases (W&B) if W&B has been initialized.
    - log_unused_args: Logs any unused positional or keyword arguments for debugging
                       purposes.
    - log_model_gradient_status: Logs the gradient status of a model's parameters,
                                  helping to identify trainable parameters that are not
                                  receiving gradients.
"""

import logging
import re
import typing
from collections.abc import MutableMapping
from typing import Any, Callable

import pandas as pd
import pytorch_lightning as pl
from pytorch_lightning.utilities.rank_zero import rank_zero_only
from rich import get_console
from rich.console import Console
from rich.table import Table
from torch import nn

import wandb

console = Console()


def get_logger(name: str, level: int = logging.DEBUG) -> logging.Logger:
    """
    Create and configure a logger that integrates with Weights & Biases (W&B) if W&B has been initialized.

    Args:
        name (str): The name of the logger, typically the module's __name__.
        level (int): The level of the logger. Defaults to logging.DEBUG.

    Returns:
        logging.Logger: A configured logger instance that sends logs to W&B if W&B is initialized.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Crucial: Prevent propagation to root logger or other ancestors
    logger.propagate = False

    # Remove any existing handlers to prevent duplicates on successive calls
    # This is a more robust way to ensure no old handlers persist
    if logger.hasHandlers():
        logger.handlers.clear()

    if rank_zero_only.rank != 0:
        logger.addHandler(logging.NullHandler())
        return logger

    # Check if W&B has been initialized.
    # If so, let WandbHandler manage the console output as well.
    if wandb.run is not None:
        # Create a W&B handler to send logs to W&B dashboard and console
        wandb_handler = wandb.util.WandbHandler()
        wandb_handler.setLevel(level)  # Ensure W&B handler logs at the desired level
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        wandb_handler.setFormatter(formatter)  # Apply your desired formatter
        logger.addHandler(wandb_handler)
    else:
        # If W&B is not initialized, add a standard StreamHandler for console output
        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(level)
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    return logger


def log_unused_args(
    logger: logging.Logger, origin: typing.Any | None, *args, **kwargs
) -> None:
    origin_str = ""
    if origin is not None:
        origin_str = f"({type(origin).__name__}) "

    if len(args) > 0:
        logger.debug(f"{origin_str}Unused {args=}")
    if len(kwargs) > 0:
        logger.debug(f"{origin_str}Unused {kwargs=}")


def log_model_gradient_status(
    logger: logging.Logger,
    model: pl.LightningModule | nn.Module,
    print_to_console: bool = True,
    title_suffix: str = "",
):
    """
    Logs the gradient status of model parameters using the `log_table` utility.

    This function provides a summary of trainable vs. non-trainable parameters
    and identifies trainable parameters that are not receiving gradients. It can
    print to the console and log to Weights & Biases if available.

    Call this function after `loss.backward()` to check the gradient flow.

    Args:
        logger (logging.Logger): The logger for debug messages.
        model (pl.LightningModule | nn.Module): The model to inspect.
        print_to_console (bool): If True, prints the tables to the console.
    """
    model_name = type(model).__name__
    logger.debug(f"Inspecting {model_name} gradient status...")

    # --- 1. Data Collection ---
    param_names = []
    is_trainable_list = []
    grad_status_list = []
    shapes_list = []

    total_params = 0
    trainable_params = 0
    no_grad_params = 0

    for name, p in model.named_parameters():
        num_params = p.numel()
        total_params += num_params

        param_names.append(name)
        shapes_list.append(str(list(p.shape)))

        is_trainable = p.requires_grad
        is_trainable_list.append("Yes" if is_trainable else "No")

        if is_trainable:
            trainable_params += num_params
            if p.grad is not None:
                grad_status_list.append("✅ Has Grad")
            else:
                grad_status_list.append("❌ No Grad")
                no_grad_params += num_params
        else:
            grad_status_list.append("🧊 Frozen")

    # --- 2. Prepare Data Dictionaries for log_table ---
    gradient_table_data = {
        "Name": param_names,
        "Trainable": is_trainable_list,
        "Gradient Status": grad_status_list,
        "Shape": shapes_list,
    }

    non_trainable_params = total_params - trainable_params
    stats_table_data = {
        "Category": [
            "Trainable Parameters",
            "Non-Trainable Parameters",
            "Trainable without Grad",
            "Total Parameters",
        ],
        "Number of Parameters": [
            trainable_params,
            non_trainable_params,
            no_grad_params,
            total_params,
        ],
        "Percentage": [
            (
                f"{(trainable_params / total_params) * 100:.2f}%"
                if total_params > 0
                else "N/A"
            ),
            (
                f"{(non_trainable_params / total_params) * 100:.2f}%"
                if total_params > 0
                else "N/A"
            ),
            (
                f"{(no_grad_params / total_params) * 100:.2f}%"
                if total_params > 0
                else "N/A"
            ),
            "100.00%" if total_params > 0 else "N/A",
        ],
    }

    # Define number formatting for the statistics table for better readability
    stats_formats = {"Number of Parameters": ","}

    # --- 3. Log Tables using the generalized utility function ---
    log_table(
        logger=logger,
        data=gradient_table_data,
        title=f"{model_name} Gradient Status{title_suffix}",
        print_to_console=print_to_console,
    )

    log_table(
        logger=logger,
        data=stats_table_data,
        title=f"Parameter Statistics{title_suffix}",
        formats=stats_formats,
        print_to_console=print_to_console,
    )


def _format(val: typing.Any, format_: str | None) -> str:
    if format_ is None:
        return str(val)
    else:
        return format(val, format_)


def log_table(
    logger: logging.Logger,
    data: dict[str, list],
    title: str,
    formats: dict[str, str] | None = None,
    header_style: str = "bold cyan",
    wandb_key: str | None = None,
    print_to_console: bool = True,
    only_rank_zero: bool = False,
):
    """Logs a rich table to the console and optionally to Weights & Biases.

    Args:
        logger (logging.Logger): The logger instance.
        data (dict[str, list]): Table data in a columnar format.
        title (str): The title of the table.
        formats (dict[str, str] | None, optional): Formatting for specific columns.
        header_style (str, optional): Rich style for the table header.
        wandb_key (str | None, optional): The key to use for logging the table to
            wandb. If None, it's derived from the title (e.g., "My Table" -> "my_table").
        print_to_console (bool, optional): Whether to print the table to the console.
        only_rank_zero (bool, optional): If True, only the rank zero process logs the table.
    """
    if only_rank_zero and rank_zero_only.rank != 0:
        return

    if formats is None:
        formats = {}

    # --- 1. Log rich table to console (existing functionality) ---
    console = get_console()
    table = Table(title=title, header_style=header_style)
    for key in data:
        table.add_column(key, justify="left")

    df = pd.DataFrame(data=data)
    for _, row in df.iterrows():
        value_strings = []
        for name, val in row.items():
            format_ = formats.get(name, None)
            value_string = _format(val, format_)
            value_strings.append(value_string)
        table.add_row(*value_strings)

    if print_to_console:
        console.print(table)

    # --- 2. Log table to wandb (new functionality) ---
    if wandb.run is not None:
        # If no key is provided, create one from the title
        if wandb_key is None:
            # Converts "My Awesome Table ✨" to "my_awesome_table"
            s = re.sub(r"[^a-zA-Z0-9\s]", "", title).lower()
            wandb_key = re.sub(r"\s+", "_", s).strip("_")

        try:
            # Create a wandb.Table directly from the pandas DataFrame
            wandb_table = wandb.Table(dataframe=df)
            wandb.log({wandb_key: wandb_table})
            logger.info(f"Table '{title}' logged to wandb with key '{wandb_key}'.")
        except Exception as e:
            logger.warning(f"Failed to log table to wandb: {e}")


def flatten_dict(d: MutableMapping, parent_key: str = "", sep: str = "/") -> dict:
    """
    Flattens a nested dictionary by concatenating keys.

    Args:
        d (MutableMapping): The dictionary to flatten.
        parent_key (str): The base key for the current recursion level.
        sep (str): The separator to use between hierarchical keys.

    Returns:
        dict: A new dictionary with flattened keys.
    """
    items = {}
    for k, v in d.items():
        new_key = parent_key + sep + k if parent_key else k
        if isinstance(v, MutableMapping):
            # If the value is a dictionary, recurse deeper
            items.update(flatten_dict(v, new_key, sep=sep))
        else:
            # If the value is not a dictionary, it's a leaf node
            items[new_key] = v
    return items


def deep_map_dict(
    d: dict,
    func: Callable[[Any], Any],
    forward_keys: bool = False,
    keys: list[str] | None = None,
) -> dict:
    """
    Recursively applies a function to each key-value pair in a nested dictionary.

    Args:
        d (dict): The dictionary to process.
        func (Callable[[Any], Any]): A function that takes a value, and returns a new value.

    Returns:
        dict: A new dictionary with the function applied to each value.
    """
    if not isinstance(d, dict):
        raise TypeError("Input must be a dictionary-like object.")

    mapped_dict = {}
    if keys is None:
        keys = []
    for k, v in d.items():
        if isinstance(v, dict):
            keys = keys + [k] if forward_keys else None
            mapped_dict[k] = deep_map_dict(
                v, func, forward_keys=forward_keys, keys=keys
            )
        elif forward_keys:
            mapped_dict[k] = func(v, keys)
        else:
            mapped_dict[k] = func(v)
    return mapped_dict


def deep_apply_dict(
    d: MutableMapping,
    func: Callable[[Any], None],
) -> None:
    """
    Recursively applies a function to each key-value pair in a nested dictionary.

    Args:
        d (MutableMapping): The dictionary to process.
        func (Callable[[Any], None]): A function that takes a mutable value, and
            modifies it in place.

    Returns:
        None: The function modifies the dictionary in place.
    """
    if not isinstance(d, MutableMapping):
        raise TypeError("Input must be a dictionary-like object.")

    for _, v in d.items():
        if isinstance(v, MutableMapping):
            deep_apply_dict(v, func)
        else:
            func(v)


def test_function():
    data = {
        "lr": [
            1e-08,
            3.9810717055349735e-07,
            2.5118864315095797e-06,
            1.584893192461114e-05,
            0.0001,
            0.000630957344480193,
            0.003981071705534969,
            0.025118864315095822,
            0.15848931924611143,
            1.0,
        ],
        "loss": [
            0.7333475531953746,
            0.9276921765980399,
            1.0678539481172284,
            1.1297775541048507,
            1.1676478849593233,
            1.0996801204417923,
            1.0344244779222653,
            0.9920256214074789,
            0.9619359600147228,
            3.2601370344349028,
        ],
    }
    formats = {"lr": ".1e", "loss": ".3f"}

    logger = get_logger(__file__)
    log_table(logger, data, title="LR Finder", formats=formats)


if __name__ == "__main__":
    test_function()
