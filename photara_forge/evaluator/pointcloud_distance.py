"""Surface-to-point-cloud distance metrics for sparse or dense references."""

from __future__ import annotations

from typing import Any

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def pointcloud_distance_metrics(
    reference_points: np.ndarray,
    prediction_mesh: trimesh.Trimesh,
    *,
    sample_count: int = 50000,
    reference_sample_count: int = 20000,
    seed: int = 0,
    coverage_threshold_fraction: float = 0.02,
) -> dict[str, Any] | None:
    points = np.asarray(reference_points, dtype=np.float64)
    points = points[np.all(np.isfinite(points), axis=1)]
    if len(points) < 16 or len(prediction_mesh.faces) == 0:
        return None
    rng = np.random.default_rng(seed)
    sample_count = max(256, int(sample_count))
    predicted, _ = trimesh.sample.sample_surface(
        prediction_mesh, sample_count, seed=seed
    )
    reference_tree = cKDTree(points)
    pred_to_ref, _ = reference_tree.query(predicted, k=1)

    if len(points) > reference_sample_count:
        indices = rng.choice(len(points), size=reference_sample_count, replace=False)
        reference_subset = points[indices]
    else:
        reference_subset = points
    ref_to_pred = np.asarray(
        trimesh.proximity.closest_point(prediction_mesh, reference_subset)[1],
        dtype=np.float64,
    )
    both = np.concatenate([pred_to_ref, ref_to_pred])
    diagonal = float(np.linalg.norm(prediction_mesh.extents))
    threshold = max(diagonal * coverage_threshold_fraction, 1e-9)
    return {
        "chamfer_distance": float(both.mean()),
        "median_distance": float(np.median(both)),
        "p95_distance": float(np.percentile(both, 95)),
        "max_distance": float(both.max()),
        "coverage": float((both <= threshold).mean()),
        "coverage_threshold": threshold,
        "reference_point_count": int(len(points)),
        "reference_sample_count": int(len(reference_subset)),
        "prediction_sample_count": int(sample_count),
        "sample_seed": seed,
        "metric_note": "reference-to-mesh distances are exact; mesh-to-reference uses nearest reference point",
    }
