"""Structured, serializable geometry operations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from photara_forge.scene.graph import SceneGraph


@dataclass(frozen=True)
class GeometryOperation:
    operation: str
    part_id: str
    parameters_before: dict[str, float] = field(default_factory=dict)
    parameters_after: dict[str, float] = field(default_factory=dict)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "part_id": self.part_id,
            "parameters_before": dict(self.parameters_before),
            "parameters_after": dict(self.parameters_after),
            "reason": self.reason,
        }


def set_parameter_operation(
    scene: SceneGraph,
    part_id: str,
    key: str,
    value: float,
    reason: str = "",
) -> tuple[SceneGraph, GeometryOperation]:
    before = scene.part(part_id).get_value(key)
    candidate = scene.clone()
    candidate.set_parameter(part_id, key, value)
    operation = GeometryOperation(
        operation="set_parameter",
        part_id=part_id,
        parameters_before={key: before},
        parameters_after={key: float(value)},
        reason=reason,
    )
    return candidate, operation


def apply_operation(scene: SceneGraph, operation: GeometryOperation) -> SceneGraph:
    if operation.operation != "set_parameter":
        raise ValueError(f"unsupported operation: {operation.operation}")
    candidate = scene.clone()
    for key, value in operation.parameters_after.items():
        candidate.set_parameter(operation.part_id, key, value)
    return candidate
