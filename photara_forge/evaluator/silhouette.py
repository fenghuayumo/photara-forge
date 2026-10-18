"""Silhouette metrics."""

from __future__ import annotations

from typing import Any

import numpy as np


def silhouette_iou(reference: np.ndarray, prediction: np.ndarray) -> float | None:
    reference = np.asarray(reference, dtype=bool)
    prediction = np.asarray(prediction, dtype=bool)
    if reference.shape != prediction.shape:
        raise ValueError("masks must have the same shape")
    union = int(np.logical_or(reference, prediction).sum())
    if union == 0:
        return None
    intersection = int(np.logical_and(reference, prediction).sum())
    return intersection / float(union)


def mask_metrics(reference: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    reference = np.asarray(reference, dtype=bool)
    prediction = np.asarray(prediction, dtype=bool)
    intersection = int(np.logical_and(reference, prediction).sum())
    union = int(np.logical_or(reference, prediction).sum())
    ref_area = int(reference.sum())
    pred_area = int(prediction.sum())
    return {
        "iou": silhouette_iou(reference, prediction),
        "intersection_pixels": intersection,
        "union_pixels": union,
        "reference_area": ref_area,
        "prediction_area": pred_area,
        "false_negative_pixels": int(np.logical_and(reference, ~prediction).sum()),
        "false_positive_pixels": int(np.logical_and(~reference, prediction).sum()),
    }
