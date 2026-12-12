"""Camera-aware, visibility-aware joint angle calculations."""

from __future__ import annotations

from dataclasses import dataclass
from math import acos, degrees, isfinite

import numpy as np

from .contracts import POSE_LANDMARK_NAMES, PoseFrame


ANGLE_TRIPLES: dict[str, tuple[str, str, str]] = {
    "left_knee": ("left_hip", "left_knee", "left_ankle"),
    "right_knee": ("right_hip", "right_knee", "right_ankle"),
    "left_hip": ("left_shoulder", "left_hip", "left_knee"),
    "right_hip": ("right_shoulder", "right_hip", "right_knee"),
    "left_elbow": ("left_shoulder", "left_elbow", "left_wrist"),
    "right_elbow": ("right_shoulder", "right_elbow", "right_wrist"),
    "left_shoulder": ("left_elbow", "left_shoulder", "left_hip"),
    "right_shoulder": ("right_elbow", "right_shoulder", "right_hip"),
    "left_body_line": ("left_shoulder", "left_hip", "left_ankle"),
    "right_body_line": ("right_shoulder", "right_hip", "right_ankle"),
}
_INDEX = {name: index for index, name in enumerate(POSE_LANDMARK_NAMES)}


@dataclass(frozen=True)
class AngleMeasurement:
    name: str
    degrees: float | None
    source: str | None
    visibility: float


def angle_at(a: np.ndarray, vertex: np.ndarray, c: np.ndarray) -> float | None:
    """Return the unsigned angle at `vertex`; degenerate vectors return None."""
    a = np.asarray(a, dtype=np.float64)
    vertex = np.asarray(vertex, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    if a.shape != vertex.shape or c.shape != vertex.shape or a.ndim != 1:
        raise ValueError("angle points must be one-dimensional vectors with equal shape")
    if not (np.isfinite(a).all() and np.isfinite(vertex).all() and np.isfinite(c).all()):
        return None
    first = a - vertex
    second = c - vertex
    norm_product = float(np.linalg.norm(first) * np.linalg.norm(second))
    if norm_product < 1e-9 or not isfinite(norm_product):
        return None
    cosine = float(np.clip(np.dot(first, second) / norm_product, -1.0, 1.0))
    return degrees(acos(cosine))


def compute_joint_angles(
    frame: PoseFrame,
    minimum_visibility: float = 0.5,
) -> dict[str, AngleMeasurement]:
    """Compute named angles in world space when possible, else aspect-corrected image space.

    Image-space x is scaled by image height, so its units match normalized y
    despite non-square camera frames. World landmarks are preferred because
    their three coordinates are in a common metric space.
    """
    if not 0.0 <= minimum_visibility <= 1.0:
        raise ValueError("minimum_visibility must be between 0 and 1")

    result: dict[str, AngleMeasurement] = {}
    for angle_name, joint_names in ANGLE_TRIPLES.items():
        indices = [_INDEX[name] for name in joint_names]
        image_points = [frame.landmarks[index] for index in indices]
        image_visibility = min((point.visibility if point is not None else 0.0) for point in image_points)
        visibility = image_visibility
        angle: float | None = None
        source: str | None = None
        if frame.world_landmarks is not None:
            world_points = [frame.world_landmarks[index] for index in indices]
            world_visibility = min((point.visibility if point is not None else 0.0) for point in world_points)
            if world_visibility >= minimum_visibility and all(point is not None for point in world_points):
                assert all(point is not None for point in world_points)
                points = [np.array([p.x, p.y, p.z], dtype=float) for p in world_points]
                angle = angle_at(points[0], points[1], points[2])
                source = "world_3d" if angle is not None else None
                visibility = world_visibility

        if angle is None and image_visibility >= minimum_visibility and all(point is not None for point in image_points):
            assert all(point is not None for point in image_points)
            points_2d = [
                np.array([p.x * frame.image.width / frame.image.height, p.y], dtype=float)
                for p in image_points
            ]
            angle = angle_at(points_2d[0], points_2d[1], points_2d[2])
            source = "image_2d" if angle is not None else None
            visibility = image_visibility

        if angle is None:
            visibility = max(image_visibility, visibility)

        result[angle_name] = AngleMeasurement(angle_name, angle, source, visibility)
    return result


def extract_joint_positions(
    frame: PoseFrame,
    names: tuple[str, ...],
    minimum_visibility: float = 0.6,
) -> dict[str, tuple[float, ...] | None]:
    """Return observed 2D aspect-corrected or 3D world positions for trajectory analysis.

    A frame uses one coordinate space throughout: MediaPipe world coordinates when
    every requested world joint is visible, otherwise image coordinates scaled to
    remove the image aspect ratio. Missing image joints stay missing; no values are
    interpolated.
    """
    index_by_name = {name: index for index, name in enumerate(POSE_LANDMARK_NAMES)}
    positions: dict[str, tuple[float, ...] | None] = {}
    indices = {name: index_by_name[name] for name in names}
    use_world = frame.world_landmarks is not None and all(
        (point := frame.world_landmarks[index]) is not None
        and point.visibility >= minimum_visibility
        for index in indices.values()
    )
    for name, index in indices.items():
        if use_world:
            point = frame.world_landmarks[index]  # type: ignore[index]
            assert point is not None
            positions[name] = (point.x, point.y, point.z)
        else:
            point = frame.landmarks[index]
            positions[name] = (
                (point.x * frame.image.width / frame.image.height, point.y)
                if point is not None and point.visibility >= minimum_visibility
                else None
            )
    return positions

