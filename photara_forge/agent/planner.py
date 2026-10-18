"""High-level modeling plans.

The MVP planner is intentionally heuristic and inspectable.  An LLM planner
can be plugged in later as long as it emits the same PartPlan structure; the
geometry executor and evaluator do not depend on natural-language reasoning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class PartPlan:
    id: str
    semantic_type: str
    parameters: dict[str, Any]
    transform: dict[str, list[float]] = field(default_factory=dict)
    constraints: list[str] = field(default_factory=list)
    rationale: str = ""


@dataclass
class GeometryPlan:
    object_family: str
    parts: list[PartPlan]
    assumptions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_family": self.object_family,
            "assumptions": list(self.assumptions),
            "parts": [
                {
                    "id": part.id,
                    "semantic_type": part.semantic_type,
                    "parameters": dict(part.parameters),
                    "transform": dict(part.transform),
                    "constraints": list(part.constraints),
                    "rationale": part.rationale,
                }
                for part in self.parts
            ],
        }


class HeuristicPlanner:
    """Small MVP planner for the supported object family."""

    def plan(self, text_spec: dict[str, Any], mask_hints: dict | None = None) -> GeometryPlan:
        category = str(text_spec.get("category", "")).lower()
        if category != "mug":
            raise NotImplementedError(
                f"no MVP recipe for category {category!r}; supported: 'mug'"
            )
        return GeometryPlan(
            object_family="mug",
            parts=[
                PartPlan(
                    id="body",
                    semantic_type="lathe",
                    parameters={
                        "outer_radius": 0.045,
                        "height": 0.10,
                        "wall_thickness": 0.004,
                        "bottom_thickness": 0.006,
                    },
                    constraints=["upright"],
                    rationale="Hollow rotational body matches the dominant silhouette.",
                ),
                PartPlan(
                    id="handle",
                    semantic_type="torus_arc",
                    parameters={
                        "major_radius": 0.035,
                        "minor_radius": 0.0065,
                        "arc_degrees": 160.0,
                    },
                    transform={"position": [0.030, 0.0, 0.055]},
                    constraints=["attached_to_body"],
                    rationale="Side loop is represented by a swept circular arc.",
                ),
            ],
            assumptions=[
                "World up is +Z and units are metres.",
                "Hidden back-side topology is unknown from a single view.",
                "Handle attachment depth requires a multi-view or prior check.",
            ],
        )
