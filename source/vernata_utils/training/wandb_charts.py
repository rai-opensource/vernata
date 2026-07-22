# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
from typing import Union

import numpy as np

import wandb


def FormattedConfusionMatrix(
    matrix: Union[np.ndarray, list[list[int]]], class_names: list[str]
) -> wandb.Table:
    """
    Creates a wandb.Table formatted to visually represent a confusion matrix.

    The first column will contain the actual class names (row headers), and the
    subsequent columns will represent the predicted class names.

    Args:
        matrix (Union[np.ndarray, list[list[int]]]): An n x n confusion matrix.
        class_names (list[str]): A list of n class names.

    Returns:
        wandb.Table: A table formatted as a confusion matrix, ready for logging.
    """
    # Validate that the matrix is square and its dimensions match the class names length
    n = len(class_names)
    if not all(len(row) == n for row in matrix) or len(matrix) != n:
        raise ValueError(
            "The confusion matrix must be a square matrix with dimensions "
            "matching the length of class_names."
        )

    # Set the column headers. The first is for the row labels.
    columns = ["Actual \\ Predicted"] + class_names

    # Build the data for each row
    data = []
    for i, actual_class in enumerate(class_names):
        # Prepend the actual class name to the corresponding row of counts
        row = [actual_class] + list(matrix[i])
        data.append(row)

    # Create and return the wandb.Table
    return wandb.Table(columns=columns, data=data)
