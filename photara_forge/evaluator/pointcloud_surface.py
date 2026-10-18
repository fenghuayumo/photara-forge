"""3D surface distances between reference and predicted meshes."""

from __future__ import annotations

from typing import Any

import numpy as np
import trimesh


def surface_distance_metrics(
    reference_mesh: trimesh.Trimesh,
    prediction_mesh: trimesh.Trimesh,
    *,
    sample_count: int = 4000,
    seed: int = 0,
    coverage_threshold_fraction: float = 0.01,
) -> dict[str, Any] | None:
    if len(reference_mesh.faces) == 0 or len(prediction_mesh.faces) == 0:
        return None
    sample_count = max(64, int(sample_count))
    ref_points, _ = trimesh.sample.sample_surface(reference_mesh, sample_count, seed=seed)
    pred_points, _ = trimesh.sample.sample_surface(
        prediction_mesh, sample_count, seed=seed + 1
    )
    pred_to_ref = trimesh.proximity.closest_point(reference_mesh, pred_points)[1]
    ref_to_pred = trimesh.proximity.closest_point(prediction_mesh, ref_points)[1]
    both = np.concatenate([ref_to_pred, pred_to_ref])
    diagonal = float(np.linalg.norm(reference_mesh.extents))
    threshold = max(diagonal * coverage_threshold_fraction, 1e-9)
    return {
        "chamfer_distance": float(both.mean()),
        "chamfer_squared": float(
            0.5 * (np.mean(ref_to_pred**2) + np.mean(pred_to_ref**2))
        ),
        "median_distance": float(np.median(both)),
        "p95_distance": float(np.percentile(both, 95)),
        "max_distance": float(both.max()),
        "coverage": float((both <= threshold).mean()),
        "coverage_threshold": threshold,
        "reference_sample_count": int(sample_count),
        "prediction_sample_count": int(sample_count),
        "sample_seed": seed,
    }


def voxel_iou(
    reference_mesh: trimesh.Trimesh,
    prediction_mesh: trimesh.Trimesh,
    *,
    pitch: float | None = None,
    pitch_fraction: float = 0.02,
) -> dict[str, Any] | None:
    """Optional voxel IoU for closed, reasonably clean meshes."""

    if not reference_mesh.is_watertight or not prediction_mesh.is_watertight:
        return None
    diagonal = float(np.linalg.norm(reference_mesh.extents))
    if pitch is None:
        pitch = diagonal * pitch_fraction
    if pitch <= 0:
        raise ValueError("pitch must be positive")
    ref_voxels = reference_mesh.voxelized(pitch).fill()
    pred_voxels = prediction_mesh.voxelized(pitch).fill()
    origin = np.minimum(ref_voxels.bounds[0], pred_voxels.bounds[0])
    shape = np.maximum(ref_voxels.shape, pred_voxels.shape) + 4
    ref_grid = np.zeros(shape, dtype=bool)
    pred_grid = np.zeros(shape, dtype=bool)
    ref_index = np.round((ref_voxels.points - origin) / pitch).astype(int) + 2
    pred_index = np.round((pred_voxels.points - origin) / pitch).astype(int) + 2
    ref_grid[ref_index[:, 0], ref_index[:, 1], ref_index[:, 2]] = True
    pred_grid[pred_index[:, 0], pred_index[:, 1], pred_index[:, 2]] = True
    union = int(np.logical_or(ref_grid, pred_grid).sum())
    if union == 0:
        return None
    return {
        "voxel_iou": float(np.logical_and(ref_grid, pred_grid).sum() / union),
        "pitch": float(pitch),
        "reference_voxel_count": int(ref_grid.sum()),
        "prediction_voxel_count": int(pred_grid.sum()),
    }
