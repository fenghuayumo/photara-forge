"""Pluggable monocular geometry backend interface.

The MVP does not bundle a learned model.  A MoGe-like backend can implement
``MonocularGeometryBackend`` and return depth/points/confidence in the camera
convention documented in ``camera.py``.  Its outputs must be treated as visible
surface priors, never as complete 3D ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class MonocularGeometry:
    depth: np.ndarray
    points_camera: np.ndarray | None = None
    confidence: np.ndarray | None = None
    valid_mask: np.ndarray | None = None
    model_name: str = "unknown"
    model_version: str = "unknown"
    scale_is_metric: bool = False
    metadata: dict | None = None
    normal: np.ndarray | None = None
    intrinsics: np.ndarray | None = None


class MonocularGeometryBackend(Protocol):
    def estimate(self, rgb: np.ndarray) -> MonocularGeometry:
        ...


class UnavailableBackend:
    """Explicit placeholder that fails loudly instead of fabricating geometry."""

    def estimate(self, rgb: np.ndarray) -> MonocularGeometry:
        raise RuntimeError(
            "No monocular geometry backend is configured. Install/configure a "
            "backend (for example MoGe) and convert its outputs to our camera "
            "convention before enabling this stage."
        )
