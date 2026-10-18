"""Reproducible diagnostic visualizations."""

from __future__ import annotations

import cv2
import numpy as np

from photara_forge.evaluator.boundary_distance import (
    boundary_distance_map,
    mask_boundary,
)


def mask_overlay(reference: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    reference = np.asarray(reference, dtype=bool)
    prediction = np.asarray(prediction, dtype=bool)
    image = np.zeros((*reference.shape, 3), dtype=np.uint8)
    image[np.logical_and(reference, prediction)] = (255, 255, 255)
    image[np.logical_and(reference, ~prediction)] = (230, 60, 60)
    image[np.logical_and(~reference, prediction)] = (50, 140, 255)
    return image


def boundary_heatmap(reference: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    distance = boundary_distance_map(reference, prediction)
    finite = np.isfinite(distance)
    image = np.zeros((*reference.shape, 3), dtype=np.uint8)
    if finite.any():
        scale = max(float(np.percentile(distance[finite], 95)), 1e-6)
        normalized = np.zeros_like(distance)
        normalized[finite] = np.clip(distance[finite] / scale, 0.0, 1.0)
        colored = cv2.applyColorMap(
            (normalized * 255).astype(np.uint8), cv2.COLORMAP_TURBO
        )
        image[finite] = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)[finite]
    _draw_contours(image, reference, (80, 255, 120), prediction, (80, 180, 255))
    return image


def depth_residual_heatmap(
    reference_depth: np.ndarray,
    prediction_depth: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    reference = np.asarray(reference_depth, dtype=np.float64)
    prediction = np.asarray(prediction_depth, dtype=np.float64)
    valid = np.isfinite(reference) & np.isfinite(prediction)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    image = np.zeros((*reference.shape, 3), dtype=np.uint8)
    if not valid.any():
        return image
    residual = np.zeros_like(reference)
    residual[valid] = reference[valid] - prediction[valid]
    scale = max(float(np.percentile(np.abs(residual[valid]), 95)), 1e-9)
    normalized = np.zeros_like(reference)
    normalized[valid] = np.clip(residual[valid] / scale, -1.0, 1.0)
    positive = np.clip(normalized, 0.0, 1.0)
    negative = np.clip(-normalized, 0.0, 1.0)
    image[..., 0] = np.where(valid, positive * 255.0, 0.0).astype(np.uint8)
    image[..., 2] = np.where(valid, negative * 255.0, 0.0).astype(np.uint8)
    image[..., 1] = np.where(valid, (1.0 - np.abs(normalized)) * 70.0, 0.0).astype(
        np.uint8
    )
    return image


def normal_error_heatmap(
    reference_normal: np.ndarray,
    prediction_normal: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    reference = np.asarray(reference_normal, dtype=np.float64)
    prediction = np.asarray(prediction_normal, dtype=np.float64)
    ref_length = np.linalg.norm(reference, axis=2)
    pred_length = np.linalg.norm(prediction, axis=2)
    valid = (ref_length > 1e-9) & (pred_length > 1e-9)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    image = np.zeros((*ref_length.shape, 3), dtype=np.uint8)
    if not valid.any():
        return image
    ref_unit = reference[valid] / ref_length[valid, None]
    pred_unit = prediction[valid] / pred_length[valid, None]
    dot = np.clip(np.sum(ref_unit * pred_unit, axis=1), -1.0, 1.0)
    angle = np.degrees(np.arccos(dot))
    values = np.zeros(ref_length.shape, dtype=np.uint8)
    values[valid] = np.clip(angle / 90.0 * 255.0, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(values, cv2.COLORMAP_TURBO)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    image[valid] = colored[valid]
    return image


def _draw_contours(
    image: np.ndarray,
    reference: np.ndarray,
    reference_color: tuple[int, int, int],
    prediction: np.ndarray,
    prediction_color: tuple[int, int, int],
) -> None:
    ref_contours, _ = cv2.findContours(
        mask_boundary(reference).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    pred_contours, _ = cv2.findContours(
        mask_boundary(prediction).astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    # OpenCV draws BGR tuples; image is RGB, so reverse the colour.
    cv2.drawContours(image, ref_contours, -1, tuple(reversed(reference_color)), 1)
    cv2.drawContours(image, pred_contours, -1, tuple(reversed(prediction_color)), 1)


def write_rgb(path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
