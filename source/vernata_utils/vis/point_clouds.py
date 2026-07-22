# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
import colorsys
import random
from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, fields

import matplotlib.cm as cm
import numpy as np
import pyviz3d as viz3d
import torch
from matplotlib import pyplot as plt
from models.point_transformer.structure import Point
from open3d.geometry import PointCloud  # type: ignore
from open3d.utility import Vector3dVector  # type: ignore
from torch.nn import functional as F
from vernata_utils.data.point import split_point


def generate_harmonious_colors(
    n: int, multiplier: float = 1.0, seed=None, base_hue=None
):
    """
    Generates a list of n harmonious colors in RGB format using the golden ratio.

    Args:
        n: The number of colors to generate.
        multiplier: Top range of color.
        seed: Optional seed for reproducibility.
        base_hue: Optional starting hue (0-1). If None, a random hue is chosen.

    Returns:
        A numpy array (N, 3) of RGB tuples representing the colors.
    """
    if seed is not None:
        random.seed(seed)

    # Define base hue if not provided
    if base_hue is None:
        base_hue = random.random()

    colors = []
    golden_ratio_conjugate = 0.618033988749895

    for i in range(n):
        # Use golden ratio to space colors evenly around the color wheel
        h = (base_hue + i * golden_ratio_conjugate) % 1.0

        # Use slightly randomized but controlled saturation and value
        # for visual appeal
        s = random.uniform(0.7, 0.9)
        v = random.uniform(0.7, 0.9)

        # Convert HSV to RGB and add to colors list
        colors.append(colorsys.hsv_to_rgb(h, s, v))

    colors = np.array(colors) * multiplier
    return colors


def generate_pca_colors(
    feat: torch.Tensor,
    brightness: float = 1.0,
    use_second_three_dimensions: bool = False,
    center: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generates colors from features using PCA.
    """
    # Ensure there are enough features for PCA, especially for blending
    if feat.shape[1] < 3:
        raise ValueError("Input feature tensor must have at least 3 dimensions.")

    # By default, pca_lowrank calculates q=6 components, which is usually enough
    u, s, v = torch.pca_lowrank(feat, center=center, niter=5)
    projection = feat @ v

    if use_second_three_dimensions:
        if projection.shape[1] < 6:
            # If fewer than 6 components exist, just use the first 3
            print(
                "Warning: Fewer than 6 principal components found. Falling back to using the first 3."
            )
            projection = projection[:, :3]
        else:
            # Blend the first two sets of components
            projection = projection[:, :3] * 0.6 + projection[:, 3:6] * 0.4
    else:
        projection = projection[:, :3]

    # Normalize the projection to the [0, 1] range for colors
    min_val = projection.min(dim=-2, keepdim=True)[0]
    max_val = projection.max(dim=-2, keepdim=True)[0]
    div = torch.clamp(max_val - min_val, min=1e-6)

    # Scale to brightness and clamp to valid color range
    color = (projection - min_val) / div * brightness
    color = color.clamp(0.0, 1.0)

    return projection, color


def _generate_sim_colors_from_index(
    coord: torch.Tensor,
    feat: torch.Tensor,
    sim_point_index: int,
    absolute_similarity: bool = False,
    oral: float = 0.02,
    highlight: float = 0.1,
    reject: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    num_points = coord.shape[0]
    selected_sim_point_coord = coord[sim_point_index]
    select_index = [[sim_point_index]]
    features = F.normalize(feat, p=2, dim=-1)
    self_sim = features[select_index] @ features.t()

    sorted_inner = torch.sort(self_sim, descending=True)[0]
    oral = sorted_inner[0, int(num_points * oral)]
    highlight = sorted_inner[0, int(num_points * highlight)]
    reject = sorted_inner[0, -int(num_points * reject)]

    if absolute_similarity:
        color_map = self_sim
        cmap = plt.get_cmap("coolwarm")
    else:
        color_map = self_sim - highlight
        color_map[color_map > 0] = F.sigmoid(
            color_map[color_map > 0] / (oral - highlight)
        )
        color_map[color_map < 0] = (
            F.sigmoid(color_map[color_map < 0] / (highlight - reject)) * 0.9
        )
        cmap = plt.get_cmap("Spectral_r")

    heat_color = cmap(color_map.squeeze(0).cpu().numpy())[:, :3]
    selected_sim_point_coord = selected_sim_point_coord.cpu().detach().numpy()
    return color_map, heat_color, selected_sim_point_coord


def generate_sim_colors(
    coord: torch.Tensor,
    feat: torch.Tensor,
    sim_point_coord: np.ndarray,
    absolute_similarity: bool = False,
    oral: float = 0.02,
    highlight: float = 0.1,
    reject: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pcd_points = coord.cpu().detach().numpy()
    sim_point_index = np.argmin(
        np.linalg.norm(pcd_points - sim_point_coord, ord=2, axis=1)
    )
    sim_point_index = int(sim_point_index)
    color_map, heat_color, selected_sim_point_coord = _generate_sim_colors_from_index(
        coord=coord,
        feat=feat,
        sim_point_index=sim_point_index,
        absolute_similarity=absolute_similarity,
        oral=oral,
        highlight=highlight,
        reject=reject,
    )
    return color_map, heat_color, selected_sim_point_coord


def add_target(
    coord: np.ndarray,
    color: np.ndarray,
    target: np.ndarray,
    target_color: tuple[float, float, float] = None,
    size: float = 1.0,
    resolution: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Adds a 3D cross at a target coordinate in a vectorized way.

    :param coord: (N, 3) coordinates of the point cloud.
    :param color: (N, 3) colors of the point cloud (int or float).
    :param target: (3,) XYZ coordinate of the target sight.
    :param size: The total size (length) of the cross arms.
    :return: Coordinates and colors with the target cross added.
    """
    # Determine color type and set cross color (red)
    is_int_color = np.issubdtype(color.dtype, np.integer)
    if target_color is None:
        target_color = np.array([0, 255, 0]) if is_int_color else np.array([0, 1.0, 0])

    # --- Generate the 3D Cross (Vectorized) ---
    half_size = size / 2.0
    num_points_per_arm = int(size / resolution)

    # Create the offsets for a single line
    line = np.linspace(-half_size, half_size, num=num_points_per_arm)

    # Use einsum to create the three arms of the cross at once.
    # This is equivalent to taking the outer product of the line with
    # each axis vector [1,0,0], [0,1,0], and [0,0,1].
    # 'i' corresponds to a point on the line, 'jk' to an identity matrix.
    # 'jik' creates the 3 arms, each with 'i' points in 'k' dimensions.
    offsets = np.einsum("i,jk->jik", line, np.identity(3)).reshape(-1, 3)

    # Add the offsets to the target coordinate
    cross_coords = target + offsets
    cross_colors = np.tile(target_color, (cross_coords.shape[0], 1))

    # --- Combine with original point cloud ---
    final_coords = np.concat((coord, cross_coords), axis=0)
    final_colors = np.concat((color, cross_colors), axis=0).astype(color.dtype)

    return final_coords, final_colors


def create_color_array_from_semantics(
    semantic_labels: np.ndarray,
    default_color: tuple[float, float, float] = (0.5, 0.5, 0.5),
    multiplier: float = 1.0,
    seed=None,
    base_hue=None,
) -> np.ndarray:
    """
    Creates a color array for a point cloud based on semantic labels.

    Args:
        semantic_labels: A NumPy array of shape (n, 1) or (n,) containing
                         the semantic label for each point.
        default_color: A tuple representing the RGB color to use for labels
                       that might not get a color from the generator (e.g. if a label
                       appears that wasn't in the initial unique set, though this
                       is less likely with the current mapping approach).
        multiplier: Top range of color.
        seed: Optional seed for reproducibility.
        base_hue: Optional starting hue (0-1). If None, a random hue is chosen.

    Returns:
        A NumPy array of shape (n, 3) representing the RGB color for each point.
    """
    if semantic_labels.ndim > 1:
        # If shape is (n, 1), flatten to (n,)
        semantic_labels_flat = semantic_labels.flatten()
    else:
        semantic_labels_flat = semantic_labels

    num_points = len(semantic_labels_flat)

    # Find unique semantic labels to determine the number of colors needed
    unique_labels = np.unique(semantic_labels_flat)
    num_unique_labels = len(unique_labels)

    # Generate a color for each unique semantic label
    # Using a multiplier of 255 to get colors in the 0-255 range for RGB
    # Using a fixed seed for reproducibility of the color palette for the same set of labels
    label_colors_generated = generate_harmonious_colors(
        num_unique_labels, multiplier=multiplier, seed=seed, base_hue=base_hue
    )

    # Create a mapping from semantic label to its color
    # It's crucial to sort unique_labels if you want consistent color mapping across runs
    # for the same set of labels, assuming generate_harmonious_colors is deterministic with a seed.
    # If unique_labels can appear in different orders and you need label X to always be color Y,
    # you might need a predefined color map or sort unique_labels before creating the map.
    # For this example, we'll map based on the order np.unique returns.
    color_map = {
        label: color for label, color in zip(unique_labels, label_colors_generated)
    }

    # Create the output color array, initialized to a default color
    # This ensures all points get a color, even if a label somehow isn't in the map
    # (though this shouldn't happen with the current logic).
    default_color = np.array(default_color) * multiplier
    point_colors = np.full((num_points, 3), default_color, dtype=np.uint8)

    # Assign colors to points based on their semantic labels
    for i in range(num_points):
        label = semantic_labels_flat[i]
        if label in color_map:
            point_colors[i] = color_map[label]
        # else: it will keep the default_color, good for debugging missing labels

    return point_colors


def create_color_array_from_float(
    data: np.ndarray,
    colormap_string: str = "Spectral_r",
    multiplier: float = 1.0,
) -> np.ndarray:
    """
    Maps a 1D NumPy array with values in (0, 1) to RGB colors using
    Matplotlib's 'spectral_r' colormap.

    Args:
        data (np.ndarray): A NumPy array of shape (N,) with float values in the range [0, 1].
        colormap_string (str): Color map for matplotlib coloring.

    Returns:
        A NumPy array of shape (N, 3) where each row is an RGB color (floats in [0, 1]).
    """
    if data.ndim != 1:
        if data.ndim == 2 and data.shape[1] == 1:
            data = data.squeeze(1)
        else:
            raise ValueError("Input data must be a 1D NumPy array.")
    if not np.all((data >= 0) & (data <= 1)):
        # Optional: Normalize data to [0, 1] if it's not already,
        # or raise an error for out-of-range values.
        # For simplicity, we'll just check and raise for this example.
        raise ValueError("Input data values must be in the range [0, 1].")

    # 1. Get the 'spectral_r' colormap
    colormap = cm.get_cmap(colormap_string)

    # 2. Apply the colormap to the data
    # The colormap directly maps values in [0, 1] to RGBA colors.
    # We only need the RGB channels, so we slice off the alpha channel.
    colors_rgba = colormap(data)  # This will be shape (N, 4)
    colors_rgb = colors_rgba[:, :3]  # Slice to get (N, 3)

    colors_rgb = colors_rgb * multiplier

    return colors_rgb


def _rotate_coordinates(
    transformation_matrix: np.ndarray, *coordinatess: tuple[np.ndarray, ...]
) -> tuple[np.ndarray]:
    lengths = [coords.shape[0] for coords in coordinatess]
    points = np.concatenate(coordinatess)
    points_hom = np.concatenate([points, np.ones((points.shape[0], 1))], axis=1)
    transformed_points_hom = (transformation_matrix @ points_hom.T).T
    transformed_points = (
        transformed_points_hom[:, :3] / transformed_points_hom[:, 3, np.newaxis]
    )
    transformed_coordinatess = np.split(transformed_points, np.cumsum(lengths)[:-1])

    if len(transformed_coordinatess) == 1:
        return transformed_coordinatess[0]
    else:
        return tuple(transformed_coordinatess)


def _generate_polyline(
    points: np.ndarray,
    pose_matrix: np.ndarray,
    name: str,
    color: np.ndarray,
    edge_width: float,
) -> dict[str, str | np.ndarray]:
    # transform start and end_points
    points = _rotate_coordinates(pose_matrix, points)

    return_dict = {
        "name": name,
        "positions": points,
        "color": color,
        "edge_width": edge_width,
    }
    return return_dict


class ObjectPyViz3D:
    def __init__(
        self,
        pose_matrix: np.ndarray,
        name: str = "",
        color: np.ndarray = np.array([255, 0, 0]),
        size: float = 1.0,
        edge_width: float = 0.01,
    ):
        self.pose_matrix = pose_matrix
        self.name = name
        self.color = color
        self.size = size
        self.edge_width = edge_width

    @abstractmethod
    def generate_polylines(self) -> dict[str, str | np.ndarray]:
        raise NotImplementedError()


class CameraPyViz3D(ObjectPyViz3D):
    def __init__(
        self,
        pose_matrix: np.ndarray,
        name: str = "Camera",
        color: np.ndarray = np.array([255, 0, 0]),
        size: float = 1.0,
        edge_width: float = 0.03,
    ):
        super().__init__(
            pose_matrix=pose_matrix,
            name=name,
            color=color,
            size=size,
            edge_width=edge_width,
        )

    def generate_polylines(self) -> dict[str, str | np.ndarray]:
        """
        Generate line segments for camera.
        """
        lines = np.array(
            [
                [0, 0, 0],  # Base
                [-0.5, -0.5, 1],  # Bottom-left
                [0.5, -0.5, 1],  # Bottom-right
                [0, 0, 0],  # Base
                [0.5, -0.5, 1],  # Bottom-right
                [0.5, 0.5, 1],  # Top-right
                [0, 0, 0],  # Base
                [0.5, 0.5, 1],  # Top-right
                [-0.5, 0.5, 1],  # Top-left
                [0, 0, 0],  # Base
                [-0.5, 0.5, 1],  # Top-left
                [-0.5, -0.5, 1],  # Bottom-left
            ]
        )
        lines = lines * 0.5 * self.size

        return_dict = _generate_polyline(
            points=lines,
            pose_matrix=self.pose_matrix,
            name=self.name,
            color=self.color,
            edge_width=self.edge_width,
        )
        return return_dict


class CoordinateSystemPyViz3D(ObjectPyViz3D):
    def __init__(
        self,
        pose_matrix: np.ndarray,
        name: str = "Coordinate System",
        color: np.ndarray = np.array([255, 0, 0]),
        size: float = 1.0,
        edge_width: float = 0.03,
    ):
        super().__init__(
            pose_matrix=pose_matrix,
            name=name,
            color=color,
            size=size,
            edge_width=edge_width,
        )

    def generate_polylines(self) -> dict[str, str | np.ndarray]:
        """
        Generate line segments for a coordinate system.
        """
        lines = np.array(
            [
                [0, 0, 0],  # Origin
                [1, 0, 0],  # X
                [1, 0.1, 0.1],
                [1, -0.1, -0.1],
                [1, 0, 0],
                [1, 0.1, -0.1],
                [1, -0.1, 0.1],
                [1, 0, 0],
                [0, 0, 0],  # Origin
                [0, 1, 0],  # Y
                [0.1, 1, 0.1],
                [0, 1, 0],
                [-0.1, 1, 0.1],
                [0, 1, 0],
                [0, 1, -0.1],
                [0, 1, 0],
                [0, 0, 0],  # Origin
                [0, 0, 1],  # Z
                [0.1, -0.1, 1],
                [0.1, 0.1, 1],
                [0.1, -0.1, 1],
                [-0.1, 0.1, 1],
                [-0.1, -0.1, 1],
                [-0.1, 0.1, 1],
                [0, 0, 1],
                [0, 0, 0],  # Origin
            ]
        )
        lines = lines * self.size * 0.5

        return_dict = _generate_polyline(
            points=lines,
            pose_matrix=self.pose_matrix,
            name=self.name,
            color=self.color,
            edge_width=self.edge_width,
        )
        return return_dict


class BoundingBoxPyViz3D(ObjectPyViz3D):
    def __init__(
        self,
        centroid: np.ndarray,
        extents: np.ndarray,
        name: str = "Bounding Box",
        color: np.ndarray = np.array([255, 0, 0]),
        edge_width: float = 0.03,
    ):
        pose_matrix = np.eye(4)
        pose_matrix[:3, 3] = centroid
        super().__init__(
            pose_matrix=pose_matrix,
            name=name,
            color=color,
            size=1.0,
            edge_width=edge_width,
        )
        self.centroid = centroid
        self.extents = extents

    def generate_polylines(self) -> dict[str, str | np.ndarray]:
        """
        Generate line segments for a coordinate system.
        """
        lines = np.array(
            [
                [1, 1, 1],  # 0
                [-1, 1, 1],  # 1
                [-1, -1, 1],  # 2
                [1, -1, 1],  # 3
                [1, 1, 1],  # 0 (back to start for continuity)
                [1, 1, -1],  # 4
                [-1, 1, -1],  # 5
                [-1, -1, -1],  # 6
                [1, -1, -1],  # 7
                [1, 1, -1],  # 4 (closing top loop)
                [1, 1, 1],  # 0 (top-front to top-back)
                [1, -1, 1],  # 3
                [1, -1, -1],  # 7
                [-1, -1, -1],  # 6
                [-1, -1, 1],  # 2
                [-1, 1, 1],  # 1 (closing bottom loop)
            ]
        )
        lines = lines * self.extents

        return_dict = _generate_polyline(
            points=lines,
            pose_matrix=self.pose_matrix,
            name=self.name,
            color=self.color,
            edge_width=self.edge_width,
        )
        return return_dict


class TrajectoryPyViz3D(ObjectPyViz3D):
    """
    A PyViz3D object for rendering a trajectory from a sequence of points.
    """

    def __init__(
        self,
        points: np.ndarray,
        pose_matrix: np.ndarray = np.eye(4),
        name: str = "Trajectory",
        color: np.ndarray = np.array([255, 0, 0]),
        edge_width: float = 0.05,
    ):
        """
        Initializes the TrajectoryPyViz3D object.

        Args:
            points (np.ndarray): An array of shape (N, 3) representing the points in the trajectory.
            pose_matrix (np.ndarray): A 4x4 transformation matrix to apply to the entire trajectory.
            name (str): The name of the trajectory in the visualizer.
            color (np.ndarray): The RGB color of the trajectory line (0-255).
            edge_width (float): The thickness of the trajectory line.
        """
        super().__init__(
            pose_matrix=pose_matrix,
            name=name,
            color=color,
            edge_width=edge_width,
        )
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Points must be a NumPy array of shape (N, 3).")
        self.points = points

    def generate_polylines(self) -> dict[str, str | np.ndarray]:
        """
        Generates the polyline dictionary required by pyviz3d.
        It uses the helper function to transform the points and format the output.
        """
        return_dict = _generate_polyline(
            points=self.points,
            pose_matrix=self.pose_matrix,
            name=self.name,
            color=self.color,
            edge_width=self.edge_width,
        )
        return return_dict


@dataclass
class Position:
    x: float
    y: float
    z: float

    def to_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z])


@dataclass
class CameraPosition(Mapping):
    position: Position
    look_at: Position
    up: Position

    def __getitem__(self, key: str) -> np.ndarray:
        value = getattr(self, key)
        if isinstance(value, Position):
            return value.to_array()
        return value

    def __iter__(self):
        return (f.name for f in fields(self))

    def __len__(self) -> int:
        return len(fields(self))


def _add_pcd_to_viz(
    viz: viz3d.Visualizer,
    pcd: PointCloud,
    name: str,
    point_size: float,
    visible: bool = True,
) -> viz3d.Visualizer:
    points = np.asarray(pcd.points)
    colors = (np.asarray(pcd.colors) * 255).astype(np.uint8)

    if colors.size == 0:
        num_points = points.shape[0]
        colors = np.full((num_points, 3), fill_value=128, dtype=np.uint8)
    if colors.ndim == 2 and points.shape[0] != colors.shape[0]:
        colors = np.repeat(colors, repeats=points.shape[0], axis=0)

    # Add point cloud to the visualization
    viz.add_points(name, points, colors, visible=visible, point_size=point_size)
    return viz


def render_pcd_pyviz(
    pcd_s: PointCloud | dict[PointCloud],
    pyviz3d_objects: list[ObjectPyViz3D] | None = None,
    additional_points: list[dict[str, np.ndarray | str | float]] | None = None,
    start_pose: CameraPosition = None,
    default_point_size: float = 75.0,
    default_visible: bool = True,
    port: int = 8081,
    save_dir_path: str = None,
):
    """Renders an open3d point cloud using PyViz3D.

    Args:
        pcd_s (PointCloud | dict[PointCloud]): the point cloud to be rendered.
        pyviz3d_objects (list[ObjectPyViz3D], optional): Extra PyViz3D objects to visualise.
        additional_points (list[dict[str, np.ndarray | str | float]]): Additional points to render,
            fields include "name" (str), "label" (str), "points" (shape (N, 3)),
            "colors" (shape (N, 3) or (3,), 0-255), "point_size" (float). Defaults to None
            Template: {"name": "", "points": points, "colors": colors}
        start_pose (CameraPosition, optional): Initial camera position and orientation.
        default_point_size (float): Point size. Defaults to 75.0.
        default_visible (bool): Whether the point cloud is visible by default. Defaults to True.
        port (int, optional): Port to display the visualization at. Defaults to 8081.
    """
    # Initialize PyViz3D visualizer
    if start_pose is not None:
        viz = viz3d.Visualizer(**start_pose)
    else:
        viz = viz3d.Visualizer()

    # Convert to NumPy arrays
    if isinstance(pcd_s, dict):
        for name, pcd in pcd_s.items():
            viz = _add_pcd_to_viz(
                viz=viz,
                pcd=pcd,
                name=name,
                point_size=default_point_size,
                visible=default_visible,
            )
    else:
        viz = _add_pcd_to_viz(
            viz=viz,
            pcd=pcd_s,
            name="Scene",
            point_size=default_point_size,
            visible=default_visible,
        )

    if pyviz3d_objects:
        for pyviz3d_object in pyviz3d_objects:
            add_polyline_dict = pyviz3d_object.generate_polylines()
            viz.add_polyline(**add_polyline_dict)

    if additional_points is not None:
        for add_points in additional_points:
            name = add_points.get("name", "Points")
            point_size = add_points.get("point_size", default_point_size)
            points = add_points["points"]
            colors = add_points["colors"]
            visible = add_points.get("visible", True)
            if colors.ndim == 1:
                colors = colors[np.newaxis].repeat(points.shape[0], axis=0)
            viz.add_points(
                name=name,
                positions=points,
                colors=colors,
                point_size=point_size,
                visible=visible,
            )
            if "label" in add_points:
                label = add_points["label"]
                label_position = np.mean(points, axis=0)
                label_color = np.array((0.0, 0.0, 0.0))
                viz.add_labels(
                    f"Label {name}",
                    [label],
                    [label_position],
                    [label_color],
                    visible=visible,
                )

    # Generate the visualization (creates an HTML file in "output/")
    if save_dir_path is None:
        save_dir_path = "/path/code/vernata/resources/tmp/vis"
    viz.save(
        save_dir_path,
        port=port,
    )

    print("Visualization saved in the 'output' directory. Open index.html to view it.")


def render_point(point: Point, **kwargs):
    points = split_point(point)
    pcds = {}
    for idx, point in enumerate(points, start=1):
        pcd = PointCloud()
        pcd.points = Vector3dVector(point.coord.cpu().detach().numpy())
        pcd.colors = Vector3dVector(point.color.cpu().detach().numpy())
        pcds[f"Scene {idx}"] = pcd
    render_pcd_pyviz(pcd_s=pcds, **kwargs)
