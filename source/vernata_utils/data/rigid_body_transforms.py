# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
import numpy as np


def transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    """
    Apply a rigid body transformation to a set of 3D points.

    Args:
        transform (np.ndarray): A 4x4 rigid body transformation matrix.
        points (np.ndarray): An Nx3 array of 3D points.

    Returns:
        np.ndarray: The transformed Nx3 array of 3D points.
    """
    assert transform.shape == (4, 4), "Transform must be a 4x4 matrix."
    assert points.shape[1] == 3, "Points must be an Nx3 array."

    # Convert points to homogeneous coordinates
    num_points = points.shape[0]
    homogeneous_points = np.hstack((points, np.ones((num_points, 1))))

    # Apply the transformation
    transformed_homogeneous_points = (transform @ homogeneous_points.T).T

    # Convert back to Cartesian coordinates
    transformed_points = (
        transformed_homogeneous_points[:, :3] / transformed_homogeneous_points[:, 3:]
    )

    return transformed_points
