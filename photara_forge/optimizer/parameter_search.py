"""Deterministic coordinate search over bounded scene parameters."""

from __future__ import annotations

from dataclasses import dataclass

from photara_forge.scene.graph import SceneGraph


@dataclass(frozen=True)
class ParameterCandidate:
    part_id: str
    key: str
    current_value: float
    proposed_value: float
    direction: int
    step_fraction: float
    bounds: tuple[float, float]

    @property
    def delta(self) -> float:
        return self.proposed_value - self.current_value


def coordinate_candidates(
    scene: SceneGraph,
    part_id: str,
    key: str,
    *,
    preferred_direction: int = 0,
    max_candidates: int = 4,
    step_fraction: float = 0.15,
    shrink_factors: tuple[float, ...] = (1.0, 0.5),
) -> list[ParameterCandidate]:
    """Propose bounded line-search steps for one scalar parameter.

    This is deliberately a small, deterministic optimizer.  It is appropriate
    for a handful of continuous parameters (radius, height, offsets), not for
    high-dimensional freeform geometry.
    """

    part = scene.part(part_id)
    if key not in part.parameter_bounds:
        return []
    low, high = (float(value) for value in part.parameter_bounds[key])
    if high <= low:
        return []
    current = part.get_value(key)
    span = high - low
    directions = []
    if preferred_direction != 0:
        directions.append(1 if preferred_direction > 0 else -1)
        directions.append(-directions[0])
    else:
        directions.extend([-1, 1])

    candidates: list[ParameterCandidate] = []
    seen: set[float] = {current}
    for factor in shrink_factors:
        for direction in directions:
            proposed = current + direction * abs(step_fraction) * factor * span
            proposed = min(high, max(low, proposed))
            if abs(proposed - current) < max(1e-12, span * 1e-6):
                continue
            rounded = round(proposed, 12)
            if rounded in seen:
                continue
            seen.add(rounded)
            candidates.append(
                ParameterCandidate(
                    part_id=part_id,
                    key=key,
                    current_value=current,
                    proposed_value=float(proposed),
                    direction=direction,
                    step_fraction=factor,
                    bounds=(low, high),
                )
            )
            if len(candidates) >= max_candidates:
                return candidates
    return candidates
