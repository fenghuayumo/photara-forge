"""Pinhole camera model with one explicit convention.

Convention used throughout the project (OpenCV style):

* world -> camera: ``X_cam = R @ X_world + t``
* camera axes: +X right, +Y down, +Z forward
* pixel projection: ``u = fx * x / z + cx``, ``v = fy * y / z + cy``
* depth is the camera-space Z coordinate (not Euclidean ray distance)
* pixel centres are at integer coordinates; principal point defaults to
  ``((width - 1) / 2, (height - 1) / 2)``
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np


def _as_vector(value: Iterable[float], length: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.shape != (length,):
        raise ValueError(f"{name} must have {length} components, got {array.shape}")
    return array


def _as_matrix(value: Iterable[Iterable[float]], shape: tuple[int, int], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    return array


@dataclass(frozen=True)
class Camera:
    """A calibrated pinhole camera.

    ``rotation`` maps world vectors into camera coordinates and ``translation``
    is the world-space vector added after rotation.
    """

    name: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    rotation: np.ndarray
    translation: np.ndarray
    near: float = 1e-4
    far: float = 100.0
    convention: str = "opencv"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("camera width and height must be positive")
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("camera focal lengths must be positive")
        if self.near <= 0 or self.far <= self.near:
            raise ValueError("camera near/far planes are invalid")
        if self.convention != "opencv":
            raise ValueError("only the 'opencv' camera convention is supported")

        rotation = _as_matrix(self.rotation, (3, 3), "rotation")
        translation = _as_vector(self.translation, 3, "translation")
        if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-7):
            raise ValueError("rotation must be orthonormal")
        if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-7):
            raise ValueError("rotation must have determinant +1")
        rotation.setflags(write=False)
        translation.setflags(write=False)
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "translation", translation)

    @property
    def intrinsics(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @property
    def projection_matrix(self) -> np.ndarray:
        extrinsics = np.eye(4, dtype=np.float64)
        extrinsics[:3, :3] = self.rotation
        extrinsics[:3, 3] = self.translation
        return self.intrinsics @ extrinsics[:3, :4]

    @property
    def position(self) -> np.ndarray:
        return -(self.rotation.T @ self.translation)

    @classmethod
    def from_look_at(
        cls,
        name: str,
        position: Iterable[float],
        target: Iterable[float],
        *, 
        width: int,
        height: int,
        up: Iterable[float] = (0.0, 0.0, 1.0),
        fov_y_degrees: float = 40.0,
        near: float = 1e-4,
        far: float = 100.0,
        metadata: dict[str, Any] | None = None,
    ) -> "Camera":
        position = _as_vector(position, 3, "position")
        target = _as_vector(target, 3, "target")
        up = _as_vector(up, 3, "up")
        forward = target - position
        norm = np.linalg.norm(forward)
        if norm < 1e-12:
            raise ValueError("camera position and target must differ")
        z_axis = forward / norm
        if abs(float(np.dot(z_axis, up))) > 1.0 - 1e-8:
            raise ValueError("camera up vector is parallel to the view direction")
        x_axis = np.cross(z_axis, up)
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        rotation = np.vstack([x_axis, y_axis, z_axis])
        translation = -rotation @ position
        fy = 0.5 * height / np.tan(np.deg2rad(fov_y_degrees) / 2.0)
        fx = fy
        return cls(
            name=name,
            width=width,
            height=height,
            fx=float(fx),
            fy=float(fy),
            cx=(width - 1) / 2.0,
            cy=(height - 1) / 2.0,
            rotation=rotation,
            translation=translation,
            near=near,
            far=far,
            metadata=metadata or {},
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Camera):
            return NotImplemented
        return (
            self.name == other.name
            and self.width == other.width
            and self.height == other.height
            and np.isclose(self.fx, other.fx)
            and np.isclose(self.fy, other.fy)
            and np.isclose(self.cx, other.cx)
            and np.isclose(self.cy, other.cy)
            and np.allclose(self.rotation, other.rotation)
            and np.allclose(self.translation, other.translation)
            and self.near == other.near
            and self.far == other.far
            and self.convention == other.convention
            and self.metadata == other.metadata
        )

    def __hash__(self) -> int:
        return hash((self.name, self.width, self.height, self.fx, self.fy))

    def camera_from_world(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        return points @ self.rotation.T + self.translation

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project world points into pixels.

        Returns ``(uv, depth, valid)`` where ``uv`` is ``(N, 2)`` and ``depth``
        is camera-space Z. Points behind the near plane are flagged invalid.
        """

        camera_points = self.camera_from_world(points)
        depth = camera_points[:, 2]
        valid = depth > self.near
        safe_depth = np.where(valid, depth, 1.0)
        uv = np.empty((len(camera_points), 2), dtype=np.float64)
        uv[:, 0] = self.fx * camera_points[:, 0] / safe_depth + self.cx
        uv[:, 1] = self.fy * camera_points[:, 1] / safe_depth + self.cy
        return uv, depth, valid

    def project_point(self, point: Iterable[float]) -> tuple[np.ndarray, float, bool]:
        uv, depth, valid = self.project(np.asarray(point, dtype=np.float64).reshape(1, 3))
        return uv[0], float(depth[0]), bool(valid[0])

    def unproject(self, uv: np.ndarray, depth: np.ndarray) -> np.ndarray:
        uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
        depth = np.asarray(depth, dtype=np.float64).reshape(-1)
        if len(uv) != len(depth):
            raise ValueError("uv and depth sizes differ")
        x = (uv[:, 0] - self.cx) * depth / self.fx
        y = (uv[:, 1] - self.cy) * depth / self.fy
        camera_points = np.stack([x, y, depth], axis=1)
        return (camera_points - self.translation) @ self.rotation

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "rotation": self.rotation.tolist(),
            "translation": self.translation.tolist(),
            "near": self.near,
            "far": self.far,
            "convention": self.convention,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Camera":
        return cls(
            name=str(data["name"]),
            width=int(data["width"]),
            height=int(data["height"]),
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
            rotation=np.asarray(data["rotation"], dtype=np.float64),
            translation=np.asarray(data["translation"], dtype=np.float64),
            near=float(data.get("near", 1e-4)),
            far=float(data.get("far", 100.0)),
            convention=str(data.get("convention", "opencv")),
            metadata=dict(data.get("metadata", {})),
        )
