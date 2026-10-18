"""Map part-level errors to bounded, structured parameter repairs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from photara_forge.evaluator.report import EvaluationReport
from photara_forge.scene.graph import PartNode, SceneGraph


@dataclass
class RepairProposal:
    candidate_id: str
    part_id: str
    key: str
    current_value: float
    proposed_value: float
    reason: str
    width_ratio: float | None = None
    height_ratio: float | None = None
    centroid_offset_v: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "part_id": self.part_id,
            "key": self.key,
            "current_value": self.current_value,
            "proposed_value": self.proposed_value,
            "reason": self.reason,
            "width_ratio": self.width_ratio,
            "height_ratio": self.height_ratio,
            "centroid_offset_v": self.centroid_offset_v,
        }


@dataclass
class _CandidateValue:
    value: float
    reason: str
    measured: bool


@dataclass
class _CandidateGroup:
    part_id: str
    key: str
    part_index: int
    key_index: int
    values: list[_CandidateValue]

    @property
    def priority(self) -> tuple[int, int, int]:
        measured = 0 if self.values and self.values[0].measured else 1
        return (measured, self.part_index, self.key_index)


def propose_geometry_repairs(
    scene: SceneGraph,
    report: EvaluationReport,
    *,
    max_candidates: int = 8,
    step_fraction: float = 0.15,
    pixel_to_world: float = 0.0025,
) -> list[RepairProposal]:
    """Propose bounded repairs from measured mask ratios and residuals.

    The policy decides *which parameter* to move and uses measured width/height
    ratios or image centroid offsets to estimate a target value.  A small local
    search around that target is then evaluated by the deterministic controller.
    """

    parts = sorted(
        report.parts,
        key=lambda item: (
            item.get("silhouette_iou_mean")
            if item.get("silhouette_iou_mean") is not None
            else 2.0
        ),
    )
    if parts:
        worst_iou = parts[0].get("silhouette_iou_mean")
        active_ids = set()
        for part in parts:
            iou = part.get("silhouette_iou_mean")
            if (
                iou is None
                or iou < 0.90
                or (worst_iou is not None and iou < worst_iou + 0.03)
                or part.get("error_type") != "none"
            ):
                active_ids.add(part["id"])
        parts = [part for part in parts if part["id"] in active_ids]
    centroid_offsets = _mean_centroid_offsets(report)
    groups: list[_CandidateGroup] = []
    for part_index, part_record in enumerate(parts):
        part_id = part_record["id"]
        part = scene.parts.get(part_id)
        if part is None or not part.modifiable_parameters:
            continue
        width_ratio = part_record.get("width_ratio_mean")
        height_ratio = part_record.get("height_ratio_mean")
        offset_v = centroid_offsets.get(part_id)
        for key_index, key in enumerate(part.modifiable_parameters):
            if key not in part.parameter_bounds:
                continue
            values = _candidate_values_for_key(
                part,
                key,
                width_ratio,
                height_ratio,
                offset_v,
                step_fraction=step_fraction,
                pixel_to_world=pixel_to_world,
            )
            if values:
                groups.append(
                    _CandidateGroup(
                        part_id=part_id,
                        key=key,
                        part_index=part_index,
                        key_index=key_index,
                        values=values,
                    )
                )
    groups.sort(key=lambda group: group.priority)

    proposals: list[RepairProposal] = []
    max_rounds = max((len(group.values) for group in groups), default=0)
    for round_index in range(max_rounds):
        for group in groups:
            if round_index >= len(group.values):
                continue
            if len(proposals) >= max_candidates:
                return proposals
            value = group.values[round_index]
            proposals.append(
                RepairProposal(
                    candidate_id=f"cand_{len(proposals) + 1:04d}",
                    part_id=group.part_id,
                    key=group.key,
                    current_value=scene.part(group.part_id).get_value(group.key),
                    proposed_value=value.value,
                    reason=value.reason,
                    width_ratio=next(
                        item.get("width_ratio_mean")
                        for item in parts
                        if item["id"] == group.part_id
                    ),
                    height_ratio=next(
                        item.get("height_ratio_mean")
                        for item in parts
                        if item["id"] == group.part_id
                    ),
                    centroid_offset_v=centroid_offsets.get(group.part_id),
                )
            )
    return proposals


def _candidate_values_for_key(
    part: PartNode,
    key: str,
    width_ratio: float | None,
    height_ratio: float | None,
    offset_v: float | None,
    *,
    step_fraction: float,
    pixel_to_world: float,
) -> list[_CandidateValue]:
    low, high = (float(value) for value in part.parameter_bounds[key])
    current = part.get_value(key)
    span = high - low
    if span <= 0:
        return []
    lowered = key.lower()
    values: list[_CandidateValue] = []
    measured_target: float | None = None
    measured_reason = ""

    if _is_width_driven(lowered) and width_ratio is not None:
        if 0.4 <= width_ratio <= 2.5 and abs(width_ratio - 1.0) >= 0.01:
            measured_target = current / width_ratio
            measured_reason = (
                f"measured width_ratio={width_ratio:.3f}; "
                f"estimated target {key}={measured_target:.6f}"
            )
    elif "height" in lowered and height_ratio is not None:
        if 0.4 <= height_ratio <= 2.5 and abs(height_ratio - 1.0) >= 0.01:
            measured_target = current / height_ratio
            measured_reason = (
                f"measured height_ratio={height_ratio:.3f}; "
                f"estimated target {key}={measured_target:.6f}"
            )
    elif "position.z" in lowered and offset_v is not None and abs(offset_v) >= 0.5:
        measured_target = current + offset_v * pixel_to_world
        measured_reason = (
            f"measured centroid_dv={offset_v:.2f}px; "
            f"estimated target {key}={measured_target:.6f}"
        )

    preferred = _preferred_direction(key, width_ratio, height_ratio, offset_v)
    directions = [preferred, -preferred] if preferred != 0 else [-1, 1]
    if measured_target is not None:
        target = _clip(measured_target, low, high)
        if abs(target - current) > max(1e-12, span * 1e-4):
            values.append(_CandidateValue(target, measured_reason, measured=True))
            # Refine around the measured target because mask ratios are noisy
            # at low resolution.
            refine_step = abs(step_fraction) * 0.5 * span
            toward = 1 if target >= current else -1
            for direction in (toward, -toward):
                proposed = _clip(target + direction * refine_step, low, high)
                _append_unique(
                    values,
                    proposed,
                    f"refine {part.id}.{key} around measured target",
                    span,
                )
                if len(values) >= 4:
                    return values
    # Test both directions at coarse and half steps.  A single noisy ratio must
    # not lock the search into one direction.
    for factor in (1.0, 0.5):
        for direction in directions:
            proposed = _clip(
                current + direction * abs(step_fraction) * factor * span, low, high
            )
            movement = "increase" if proposed > current else "decrease"
            _append_unique(
                values,
                proposed,
                f"{movement} {part.id}.{key} by local search (step={factor:.2f})",
                span,
            )
            if len(values) >= 4:
                return values
    return values


def _append_unique(
    values: list[_CandidateValue],
    proposed: float,
    reason: str,
    span: float,
) -> None:
    tolerance = max(1e-12, span * 1e-6)
    if any(abs(proposed - existing.value) < tolerance for existing in values):
        return
    values.append(_CandidateValue(proposed, reason, measured=False))


def _is_width_driven(key: str) -> bool:
    if "minor" in key or "wall" in key or "thickness" in key:
        return False
    return any(
        token in key for token in ("outer_radius", "major_radius", "width", "scale")
    )


def _preferred_direction(
    key: str,
    width_ratio: float | None,
    height_ratio: float | None,
    offset_v: float | None,
) -> int:
    lowered = key.lower()
    if "position." in lowered or "rotation." in lowered:
        if offset_v is None or abs(offset_v) < 0.5:
            return 0
        # Image v grows downward.  If the prediction sits too low, move it up.
        return 1 if offset_v > 0 else -1
    if "height" in lowered:
        if height_ratio is None or abs(height_ratio - 1.0) < 0.02:
            return 0
        return -1 if height_ratio > 1.0 else 1
    if _is_width_driven(lowered) or "thickness" in lowered or "minor" in lowered:
        if width_ratio is None or abs(width_ratio - 1.0) < 0.02:
            return 0
        return -1 if width_ratio > 1.0 else 1
    return 0


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _mean_centroid_offsets(report: EvaluationReport) -> dict[str, float]:
    values: dict[str, list[float]] = {}
    for view in report.per_view:
        for part_id, details in view.get("parts", {}).items():
            offset = details.get("centroid_offset")
            if offset:
                values.setdefault(part_id, []).append(float(offset[1]))
    return {part_id: float(sum(items) / len(items)) for part_id, items in values.items()}
