"""Pixel-corresponded visible geometry priors, never whole-object truth."""
from __future__ import annotations

import numpy as np


def visible_geometry_metrics(view, render):
    points = view.points_camera
    if points is None:
        return None
    reference_valid = view.mask & np.isfinite(points).all(axis=-1) & (points[..., 2] > 0)
    if view.geometry_valid is not None:
        reference_valid &= view.geometry_valid
    if reference_valid.sum() < 4:
        return None
    overlap = reference_valid & render.mask & np.isfinite(render.depth) & (render.depth > 0)
    result = {"reference_pixels": int(reference_valid.sum()), "valid_pixels": int(overlap.sum()),
              "overlap_fraction": float(overlap.sum()/reference_valid.sum()),
              "distance_mean": None, "distance_p95": None, "distance_normalized": None}
    if overlap.sum() < 4:
        return result
    yy, xx = np.nonzero(overlap)
    z = render.depth[overlap]
    camera = view.camera
    prediction = np.stack([(xx-camera.cx)*z/camera.fx, (yy-camera.cy)*z/camera.fy, z], axis=-1)
    distances = np.linalg.norm(prediction-points[overlap], axis=-1)
    # Object size, not camera distance, is the normalization scale. Exclude
    # hidden surfaces: no bidirectional full-mesh Chamfer against this cloud.
    scale = max(float(np.linalg.norm(np.ptp(points[reference_valid], axis=0))), 1e-9)
    result.update(distance_mean=float(distances.mean()), distance_p95=float(np.percentile(distances, 95)),
                  distance_normalized=float(distances.mean()/scale))
    return result
