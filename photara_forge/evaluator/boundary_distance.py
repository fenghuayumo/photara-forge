"""Bidirectional silhouette boundary distances and signed distance fields."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class BoundaryMetrics:
    chamfer_mean: float
    median: float
    p95: float
    max: float
    ref_to_pred_mean: float
    pred_to_ref_mean: float
    normalized_chamfer: float
    normalized_p95: float

    def to_dict(self) -> dict[str, float]:
        return {
            "chamfer_mean": self.chamfer_mean,
            "median": self.median,
            "p95": self.p95,
            "max": self.max,
            "ref_to_pred_mean": self.ref_to_pred_mean,
            "pred_to_ref_mean": self.pred_to_ref_mean,
            "normalized_chamfer": self.normalized_chamfer,
            "normalized_p95": self.normalized_p95,
        }


def mask_boundary(mask: np.ndarray) -> np.ndarray:
    mask_u8 = np.asarray(mask, dtype=np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    eroded = cv2.erode(mask_u8, kernel, iterations=1)
    return (mask_u8 > 0) & (eroded == 0)


def signed_distance_field(mask: np.ndarray) -> np.ndarray:
    """Negative inside the mask, positive outside, in pixels."""

    mask_u8 = np.asarray(mask, dtype=np.uint8)
    distance_outside = cv2.distanceTransform(1 - mask_u8, cv2.DIST_L2, 5)
    distance_inside = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    return distance_outside - distance_inside


def boundary_metrics(reference: np.ndarray, prediction: np.ndarray) -> BoundaryMetrics | None:
    reference = np.asarray(reference, dtype=bool)
    prediction = np.asarray(prediction, dtype=bool)
    ref_boundary = mask_boundary(reference)
    pred_boundary = mask_boundary(prediction)
    if not ref_boundary.any() or not pred_boundary.any():
        return None

    distance_to_pred = cv2.distanceTransform(
        (~pred_boundary).astype(np.uint8), cv2.DIST_L2, 5
    )
    distance_to_ref = cv2.distanceTransform(
        (~ref_boundary).astype(np.uint8), cv2.DIST_L2, 5
    )
    ref_to_pred = distance_to_pred[ref_boundary]
    pred_to_ref = distance_to_ref[pred_boundary]
    both = np.concatenate([ref_to_pred, pred_to_ref])
    diagonal = float(np.hypot(*reference.shape))
    return BoundaryMetrics(
        chamfer_mean=float(both.mean()),
        median=float(np.median(both)),
        p95=float(np.percentile(both, 95)),
        max=float(both.max()),
        ref_to_pred_mean=float(ref_to_pred.mean()),
        pred_to_ref_mean=float(pred_to_ref.mean()),
        normalized_chamfer=float(both.mean() / diagonal),
        normalized_p95=float(np.percentile(both, 95) / diagonal),
    )


def boundary_distance_map(reference: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Non-negative distance from reference boundary to prediction boundary."""

    ref_boundary = mask_boundary(reference)
    pred_boundary = mask_boundary(prediction)
    if not ref_boundary.any() or not pred_boundary.any():
        return np.full(reference.shape, np.nan, dtype=np.float32)
    distance = cv2.distanceTransform(
        (~pred_boundary).astype(np.uint8), cv2.DIST_L2, 5
    )
    output = np.full(reference.shape, np.nan, dtype=np.float32)
    output[ref_boundary] = distance[ref_boundary]
    return output
