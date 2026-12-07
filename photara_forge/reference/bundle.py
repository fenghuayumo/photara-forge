"""Reference Bundle schema and IO.

All asset paths in a bundle are relative to the bundle JSON file.  This keeps
runs portable and makes it possible to copy a reference set as a directory.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from photara_forge.reference.camera import Camera


@dataclass
class ReferenceView:
    camera: Camera
    rgb_path: str | None = None
    mask_path: str | None = None
    depth_path: str | None = None
    normal_path: str | None = None
    confidence_path: str | None = None
    part_mask_paths: dict[str, str] = field(default_factory=dict)
    source: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)
    occluder_depth_path: str | None = None
    points_camera_path: str | None = None
    geometry_valid_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera": self.camera.to_dict(),
            "rgb_path": self.rgb_path,
            "mask_path": self.mask_path,
            "depth_path": self.depth_path,
            "normal_path": self.normal_path,
            "confidence_path": self.confidence_path,
            "part_mask_paths": dict(self.part_mask_paths),
            "source": self.source,
            "metadata": dict(self.metadata),
            "occluder_depth_path": self.occluder_depth_path,
            "points_camera_path": self.points_camera_path,
            "geometry_valid_path": self.geometry_valid_path,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReferenceView":
        return cls(
            camera=Camera.from_dict(data["camera"]),
            rgb_path=data.get("rgb_path"),
            mask_path=data.get("mask_path"),
            depth_path=data.get("depth_path"),
            normal_path=data.get("normal_path"),
            confidence_path=data.get("confidence_path"),
            part_mask_paths=dict(data.get("part_mask_paths", {})),
            source=str(data.get("source", "unknown")),
            metadata=dict(data.get("metadata", {})),
            occluder_depth_path=data.get("occluder_depth_path"),
            points_camera_path=data.get("points_camera_path"),
            geometry_valid_path=data.get("geometry_valid_path"),
        )


@dataclass
class ReferenceBundle:
    """Unified reference input for single- and multi-view tasks."""

    views: list[ReferenceView]
    bundle_version: str = "0.1"
    text_spec: dict[str, Any] = field(default_factory=dict)
    units: str = "m"
    world_up: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0])
    pointcloud_path: str | None = None
    surface_mesh_path: str | None = None
    part_meshes: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.views:
            raise ValueError("a reference bundle must contain at least one view")
        names = [view.camera.name for view in self.views]
        if len(names) != len(set(names)):
            raise ValueError("reference view camera names must be unique")

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_version": self.bundle_version,
            "text_spec": dict(self.text_spec),
            "units": self.units,
            "world_up": list(self.world_up),
            "pointcloud_path": self.pointcloud_path,
            "surface_mesh_path": self.surface_mesh_path,
            "part_meshes": dict(self.part_meshes),
            "metadata": dict(self.metadata),
            "views": [view.to_dict() for view in self.views],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReferenceBundle":
        return cls(
            bundle_version=str(data.get("bundle_version", "0.1")),
            text_spec=dict(data.get("text_spec", {})),
            units=str(data.get("units", "m")),
            world_up=list(data.get("world_up", [0.0, 0.0, 1.0])),
            pointcloud_path=data.get("pointcloud_path"),
            surface_mesh_path=data.get("surface_mesh_path"),
            part_meshes=dict(data.get("part_meshes", {})),
            metadata=dict(data.get("metadata", {})),
            views=[ReferenceView.from_dict(item) for item in data.get("views", [])],
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "ReferenceBundle":
        path = Path(path)
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def resolve(self, root: str | Path, relative: str | None) -> Path | None:
        if relative is None:
            return None
        return Path(root) / relative

    def load_data(self, root: str | Path) -> dict[str, "LoadedViewData"]:
        root = Path(root)
        loaded: dict[str, LoadedViewData] = {}
        for view in self.views:
            loaded[view.camera.name] = LoadedViewData.from_view(root, view)
        return loaded


@dataclass
class LoadedViewData:
    camera: Camera
    mask: np.ndarray
    depth: np.ndarray | None = None
    normal: np.ndarray | None = None
    confidence: np.ndarray | None = None
    part_masks: dict[str, np.ndarray] = field(default_factory=dict)
    rgb: np.ndarray | None = None
    source: str = "unknown"
    occluder_depth: np.ndarray | None = None
    points_camera: np.ndarray | None = None
    geometry_valid: np.ndarray | None = None

    @classmethod
    def from_view(cls, root: Path, view: ReferenceView) -> "LoadedViewData":
        def path_of(relative: str | None) -> Path | None:
            return None if relative is None else root / relative

        mask = _load_mask(path_of(view.mask_path))
        if mask.shape != (view.camera.height, view.camera.width):
            raise ValueError(
                f"mask for {view.camera.name} has shape {mask.shape}, "
                f"expected {(view.camera.height, view.camera.width)}"
            )
        occluder = _load_float_map(path_of(view.occluder_depth_path))
        if occluder is not None and (occluder.shape != mask.shape or np.isnan(occluder).any() or (occluder <= 0).any()):
            raise ValueError("occluder depth must be positive camera-Z or infinity, at image resolution")
        depth = _load_float_map(path_of(view.depth_path))
        normal = _load_float_map(path_of(view.normal_path))
        confidence = _load_float_map(path_of(view.confidence_path))
        points = _load_float_map(path_of(view.points_camera_path))
        geometry_valid = _load_float_map(path_of(view.geometry_valid_path))
        if depth is not None and depth.shape != mask.shape:
            raise ValueError(f"depth for {view.camera.name} has shape {depth.shape}")
        if normal is not None and normal.shape[:2] != mask.shape:
            raise ValueError(f"normal for {view.camera.name} has shape {normal.shape}")
        if confidence is not None and confidence.shape != mask.shape:
            raise ValueError(f"confidence for {view.camera.name} has shape {confidence.shape}")
        if points is not None and points.shape != (*mask.shape, 3):
            raise ValueError("point map must have shape H,W,3")
        if geometry_valid is not None:
            if geometry_valid.shape != mask.shape:
                raise ValueError("geometry valid mask must have shape H,W")
            geometry_valid = geometry_valid.astype(bool)
            if depth is not None:
                depth = np.where(geometry_valid, depth, np.inf)
            if normal is not None:
                normal = np.where(geometry_valid[..., None], normal, 0)
            if points is not None:
                points = np.where(geometry_valid[..., None], points, np.inf)

        part_masks: dict[str, np.ndarray] = {}
        for part_id, relative in view.part_mask_paths.items():
            part_mask = _load_mask(root / relative)
            if part_mask.shape != mask.shape:
                raise ValueError(f"part mask {part_id} for {view.camera.name} has wrong shape")
            part_masks[part_id] = part_mask

        rgb_path = path_of(view.rgb_path)
        rgb = None
        if rgb_path is not None and rgb_path.exists():
            rgb = cv2.cvtColor(cv2.imread(str(rgb_path)), cv2.COLOR_BGR2RGB)
        return cls(
            camera=view.camera,
            mask=mask,
            depth=depth,
            normal=normal,
            confidence=confidence,
            part_masks=part_masks,
            rgb=rgb,
            source=view.source,
            occluder_depth=occluder,
            points_camera=points,
            geometry_valid=geometry_valid,
        )


def _load_mask(path: Path | None) -> np.ndarray:
    if path is None:
        raise ValueError("reference view is missing a target mask")
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"could not read mask: {path}")
    return image > 127


def _load_float_map(path: Path | None) -> np.ndarray | None:
    if path is None:
        return None
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    raise ValueError(f"unsupported float map format (use .npy): {path}")
