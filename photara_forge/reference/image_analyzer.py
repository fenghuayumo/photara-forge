"""Deterministic image statistics used by the reference analyzer.

This module deliberately does not pretend to solve monocular 3D perception.
It normalizes masks and computes structural hints; heavier backends live in
``monocular_geometry.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class MaskStats:
    area_pixels: int
    area_fraction: float
    bbox_xywh: tuple[int, int, int, int]
    centroid_xy: tuple[float, float]
    aspect_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "area_pixels": self.area_pixels,
            "area_fraction": self.area_fraction,
            "bbox_xywh": list(self.bbox_xywh),
            "centroid_xy": list(self.centroid_xy),
            "aspect_ratio": self.aspect_ratio,
        }


def normalize_mask(mask: np.ndarray, threshold: int = 127) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    if mask.dtype == np.bool_:
        return mask.copy()
    return mask > threshold


def mask_stats(mask: np.ndarray) -> MaskStats:
    mask = normalize_mask(mask)
    height, width = mask.shape
    area = int(mask.sum())
    ys, xs = np.nonzero(mask)
    if area == 0:
        return MaskStats(0, 0.0, (0, 0, 0, 0), (0.0, 0.0), 0.0)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bbox_w, bbox_h = x1 - x0 + 1, y1 - y0 + 1
    return MaskStats(
        area_pixels=area,
        area_fraction=area / float(width * height),
        bbox_xywh=(x0, y0, bbox_w, bbox_h),
        centroid_xy=(float(xs.mean()), float(ys.mean())),
        aspect_ratio=bbox_w / float(bbox_h),
    )


def analysis_hints(mask: np.ndarray) -> dict[str, Any]:
    """Structural hints usable by the planner, not 3D ground truth."""

    stats = mask_stats(mask)
    height, width = normalize_mask(mask).shape
    return {
        "mask": stats.to_dict(),
        "normalized_bbox": {
            "x": stats.bbox_xywh[0] / width,
            "y": stats.bbox_xywh[1] / height,
            "w": stats.bbox_xywh[2] / width,
            "h": stats.bbox_xywh[3] / height,
        },
        "confidence": "observed_silhouette_only",
    }
