"""Depth and normal comparison on mutually valid pixels."""

from __future__ import annotations

from typing import Any

import numpy as np


def depth_metrics(
    reference_depth: np.ndarray,
    prediction_depth: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    confidence: np.ndarray | None = None,
) -> dict[str, Any] | None:
    reference = np.asarray(reference_depth, dtype=np.float64)
    prediction = np.asarray(prediction_depth, dtype=np.float64)
    if reference.shape != prediction.shape:
        raise ValueError("depth maps must have the same shape")
    valid = np.isfinite(reference) & np.isfinite(prediction)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    if confidence is not None:
        valid &= np.isfinite(confidence) & (confidence > 0)
        weights = np.asarray(confidence, dtype=np.float64)[valid]
    else:
        weights = np.ones(int(valid.sum()), dtype=np.float64)
    if valid.sum() < 4:
        return None
    residual = reference[valid] - prediction[valid]
    absolute = np.abs(residual)
    weight_sum = float(weights.sum())
    ref_scale = float(np.percentile(np.abs(reference[valid]), 95))
    if ref_scale < 1e-9:
        ref_scale = 1.0
    return {
        "valid_pixels": int(valid.sum()),
        "mae": float(np.sum(weights * absolute) / weight_sum),
        "rmse": float(np.sqrt(np.sum(weights * residual**2) / weight_sum)),
        "median_abs": float(np.median(absolute)),
        "p95_abs": float(np.percentile(absolute, 95)),
        "signed_mean": float(np.sum(weights * residual) / weight_sum),
        "mae_normalized": float(np.sum(weights * absolute) / weight_sum / ref_scale),
        "reference_scale": ref_scale,
    }


def normal_metrics(
    reference_normal: np.ndarray,
    prediction_normal: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, Any] | None:
    reference = np.asarray(reference_normal, dtype=np.float64)
    prediction = np.asarray(prediction_normal, dtype=np.float64)
    if reference.shape != prediction.shape:
        raise ValueError("normal maps must have the same shape")
    if reference.ndim != 3 or reference.shape[2] != 3:
        raise ValueError("normal maps must be HxWx3")
    ref_length = np.linalg.norm(reference, axis=2)
    pred_length = np.linalg.norm(prediction, axis=2)
    valid = (ref_length > 1e-9) & (pred_length > 1e-9)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    if valid.sum() < 4:
        return None
    ref_unit = reference[valid] / ref_length[valid, None]
    pred_unit = prediction[valid] / pred_length[valid, None]
    dot = np.clip(np.sum(ref_unit * pred_unit, axis=1), -1.0, 1.0)
    angle = np.degrees(np.arccos(dot))
    return {
        "valid_pixels": int(valid.sum()),
        "mean_degrees": float(angle.mean()),
        "median_degrees": float(np.median(angle)),
        "p95_degrees": float(np.percentile(angle, 95)),
        "valid_fraction": float(valid.sum() / np.asarray(mask).sum())
        if mask is not None and np.asarray(mask).sum() > 0
        else float(valid.mean()),
    }
