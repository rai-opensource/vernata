# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
import io
from typing import Literal, Optional, Sequence, Tuple, TypedDict, Union

import matplotlib.pyplot as plt
import numpy as np
import PIL
import torch

import wandb

numeric = Union[int, float, np.integer, np.float64]
FileFormat3D = Literal[
    "obj",
    "gltf",
    "glb",
    "babylon",
    "stl",
    "pts.json",
]
Point3D = Tuple[numeric, numeric, numeric]
Point3DWithCategory = Tuple[numeric, numeric, numeric, numeric]
Point3DWithColors = Tuple[numeric, numeric, numeric, numeric, numeric, numeric]
Point = Union[Point3D, Point3DWithCategory, Point3DWithColors]
PointCloudType = Literal["lidar/beta"]
RGBColor = Tuple[numeric, numeric, numeric]

Quaternion = Tuple[numeric, numeric, numeric, numeric]


class Box3D(TypedDict):
    corners: Tuple[
        Point3D,
        Point3D,
        Point3D,
        Point3D,
        Point3D,
        Point3D,
        Point3D,
        Point3D,
    ]
    label: Optional[str]
    color: RGBColor
    score: Optional[numeric]


class Vector3D(TypedDict):
    start: Sequence[Point3D]
    end: Sequence[Point3D]


class Camera(TypedDict):
    viewpoint: Sequence[Point3D]
    target: Sequence[Point3D]


Vectors = np.ndarray | torch.Tensor


def create_wandb_point_cloud(
    points: Vectors, colors: Vectors, color_max: float = 1.0, add_axis: bool = True
) -> wandb.Object3D:
    if isinstance(points, torch.Tensor):
        points = points.cpu().detach().numpy()
    if isinstance(colors, torch.Tensor):
        colors = colors.cpu().detach().numpy()

    multiplier = 255.0 / color_max
    colors = colors.astype(float) * multiplier
    colors = colors.astype(int)

    colored_pcd_np = np.hstack(
        (
            points,
            colors,
        )
    )

    scene = wandb.Object3D.from_point_cloud(points=colored_pcd_np, boxes=[], vectors=[])
    return scene


def create_legend_image(
    name_to_color_map: dict[str, tuple[int, int, int]],
    title: str = "Segmentation Legend",
) -> wandb.Image:
    """
    Generates a legend image from a map of class names to RGB colors.

    Args:
        name_to_color_map: A dictionary mapping class names to their
                           (R, G, B) color tuples (0-255).
        title: The title for the legend plot.

    Returns:
        A wandb.Image object containing the legend.
    """
    fig, ax = plt.subplots(figsize=(4, len(name_to_color_map) * 0.4 + 1))
    ax.set_title(title, fontweight="bold")

    for i, (name, color) in enumerate(name_to_color_map.items()):
        # Normalize color from 0-255 to 0-1 for matplotlib
        rgb_normalized = [c / 255.0 for c in color]

        # Create a color swatch
        ax.add_patch(plt.Rectangle((0, i), 1, 0.9, color=rgb_normalized))

        # Add the class name text
        ax.text(1.2, i + 0.45, name, va="center", fontsize=12)

    ax.set_ylim(-0.5, len(name_to_color_map))
    ax.set_xlim(0, 5)
    ax.axis("off")
    plt.tight_layout()

    # Save the plot to a buffer
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)

    pil_image = PIL.Image.open(buf)
    pil_image = pil_image.convert("RGB")  # Ensure image is in RGB mode

    # CORRECTED LINE: Explicitly specify the file type
    return wandb.Image(pil_image, file_type="png")
