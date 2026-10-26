"""Versionable Scene Graph, independent of Blender's object hierarchy."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_TRANSFORM_GROUPS = {
    "transform.position": ("position", 3),
    "transform.rotation_euler_deg": ("rotation_euler_deg", 3),
    "transform.scale": ("scale", 3),
}


@dataclass
class PartNode:
    id: str
    semantic_type: str
    parameters: dict[str, Any] = field(default_factory=dict)
    transform: dict[str, list[float]] = field(
        default_factory=lambda: {
            "position": [0.0, 0.0, 0.0],
            "rotation_euler_deg": [0.0, 0.0, 0.0],
            "scale": [1.0, 1.0, 1.0],
        }
    )
    constraints: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    modifiable_parameters: list[str] = field(default_factory=list)
    protected_parameters: list[str] = field(default_factory=list)
    parameter_bounds: dict[str, list[float]] = field(default_factory=dict)
    metric_snapshot: dict[str, Any] = field(default_factory=dict)
    description: str = ""

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("part id must not be empty")
        defaults = {
            "position": [0.0, 0.0, 0.0],
            "rotation_euler_deg": [0.0, 0.0, 0.0],
            "scale": [1.0, 1.0, 1.0],
        }
        for group, axis_count in _TRANSFORM_GROUPS.values():
            values = self.transform.setdefault(group, defaults[group])
            if len(values) != axis_count:
                raise ValueError(f"{group} must have {axis_count} components")
        unknown = set(self.modifiable_parameters) & set(self.protected_parameters)
        if unknown:
            raise ValueError(f"parameters cannot be both modifiable and protected: {sorted(unknown)}")
        for key, bounds in self.parameter_bounds.items():
            if len(bounds) != 2 or bounds[0] > bounds[1]:
                raise ValueError(f"invalid bounds for {self.id}.{key}: {bounds}")
            self.get_value(key)  # validates the key exists

    def clone(self) -> "PartNode":
        return copy.deepcopy(self)

    @staticmethod
    def _split_key(key: str) -> tuple[str, str | int | None]:
        for prefix, (group, _) in _TRANSFORM_GROUPS.items():
            if key == prefix:
                raise ValueError(f"axis is required for {key}")
            if key.startswith(prefix + "."):
                axis = key[len(prefix) + 1 :]
                if axis not in {"x", "y", "z"}:
                    raise ValueError(f"unknown transform axis: {axis}")
                return group, {"x": 0, "y": 1, "z": 2}[axis]
        if key.startswith("parameters."):
            return "parameters", key[len("parameters.") :]
        return "parameters", key

    def get_value(self, key: str) -> float:
        group, selector = self._split_key(key)
        if group == "parameters":
            if selector not in self.parameters:
                raise KeyError(f"{self.id} has no parameter {selector!r}")
            value = self.parameters[selector]
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
            raise TypeError(f"{self.id}.{selector} is not a scalar parameter")
        index = int(selector)
        return float(self.transform[group][index])

    def set_value(self, key: str, value: float, *, check_bounds: bool = True) -> None:
        group, selector = self._split_key(key)
        value = float(value)
        if check_bounds and key in self.parameter_bounds:
            low, high = self.parameter_bounds[key]
            if not (low <= value <= high):
                raise ValueError(
                    f"{self.id}.{key}={value} violates bounds [{low}, {high}]"
                )
        if group == "parameters":
            if selector not in self.parameters:
                raise KeyError(f"{self.id} has no parameter {selector!r}")
            self.parameters[selector] = value
        else:
            self.transform[group][int(selector)] = value  # type: ignore[index]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "semantic_type": self.semantic_type,
            "parameters": copy.deepcopy(self.parameters),
            "transform": copy.deepcopy(self.transform),
            "constraints": list(self.constraints),
            "evidence": list(self.evidence),
            "modifiable_parameters": list(self.modifiable_parameters),
            "protected_parameters": list(self.protected_parameters),
            "parameter_bounds": copy.deepcopy(self.parameter_bounds),
            "metric_snapshot": copy.deepcopy(self.metric_snapshot),
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PartNode":
        return cls(
            id=str(data["id"]),
            semantic_type=str(data["semantic_type"]),
            parameters=copy.deepcopy(data.get("parameters", {})),
            transform=copy.deepcopy(data.get("transform", {})),
            constraints=list(data.get("constraints", [])),
            evidence=list(data.get("evidence", [])),
            modifiable_parameters=list(data.get("modifiable_parameters", [])),
            protected_parameters=list(data.get("protected_parameters", [])),
            parameter_bounds=copy.deepcopy(data.get("parameter_bounds", {})),
            metric_snapshot=copy.deepcopy(data.get("metric_snapshot", {})),
            description=str(data.get("description", "")),
        )


@dataclass
class SceneGraph:
    scene_id: str
    parts: dict[str, PartNode]
    version: int = 0
    parent_version: int | None = None
    units: str = "m"
    up_axis: str = "Z"
    metadata: dict[str, Any] = field(default_factory=dict)
    spatial_constraints: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        for part_id, part in self.parts.items():
            if part.id != part_id:
                raise ValueError(f"part map key {part_id!r} does not match part id {part.id!r}")

    @property
    def version_label(self) -> str:
        return f"v{self.version:04d}"

    def clone(self) -> "SceneGraph":
        return copy.deepcopy(self)

    def add_part(self, part: PartNode) -> None:
        if part.id in self.parts:
            raise ValueError(f"duplicate part id: {part.id}")
        self.parts[part.id] = part

    def part(self, part_id: str) -> PartNode:
        try:
            return self.parts[part_id]
        except KeyError as exc:
            raise KeyError(f"unknown part {part_id!r}") from exc

    def set_parameter(
        self, part_id: str, key: str, value: float, *, check_bounds: bool = True
    ) -> None:
        self.part(part_id).set_value(key, value, check_bounds=check_bounds)

    def validate(self) -> list[str]:
        errors: list[str] = []
        for part in self.parts.values():
            for key in part.modifiable_parameters:
                try:
                    part.get_value(key)
                except (KeyError, TypeError, ValueError) as exc:
                    errors.append(f"{part.id}: {exc}")
            for key in part.protected_parameters:
                try:
                    part.get_value(key)
                except (KeyError, TypeError, ValueError) as exc:
                    errors.append(f"{part.id}: {exc}")
        return errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "version": self.version,
            "parent_version": self.parent_version,
            "units": self.units,
            "up_axis": self.up_axis,
            "metadata": copy.deepcopy(self.metadata),
            "spatial_constraints": copy.deepcopy(self.spatial_constraints),
            "parts": {key: part.to_dict() for key, part in self.parts.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SceneGraph":
        return cls(
            scene_id=str(data["scene_id"]),
            version=int(data.get("version", 0)),
            parent_version=data.get("parent_version"),
            units=str(data.get("units", "m")),
            up_axis=str(data.get("up_axis", "Z")),
            metadata=copy.deepcopy(data.get("metadata", {})),
            spatial_constraints=copy.deepcopy(data.get("spatial_constraints", [])),
            parts={
                key: PartNode.from_dict(value)
                for key, value in data.get("parts", {}).items()
            },
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "SceneGraph":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
