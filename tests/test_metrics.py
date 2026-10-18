import numpy as np
import pytest
import trimesh

from photara_forge.evaluator.boundary_distance import (
    boundary_metrics,
    signed_distance_field,
)
from photara_forge.evaluator.depth_normal import depth_metrics, normal_metrics
from photara_forge.evaluator.mesh_quality import mesh_quality
from photara_forge.evaluator.pointcloud_surface import surface_distance_metrics
from photara_forge.evaluator.silhouette import silhouette_iou
from photara_forge.reference.image_analyzer import mask_stats


def _square() -> np.ndarray:
    mask = np.zeros((32, 32), dtype=bool)
    mask[8:24, 8:24] = True
    return mask


def test_silhouette_iou_limits() -> None:
    mask = _square()
    assert silhouette_iou(mask, mask) == pytest.approx(1.0)
    assert silhouette_iou(mask, ~mask) == pytest.approx(0.0)
    assert silhouette_iou(np.zeros_like(mask), np.zeros_like(mask)) is None


def test_boundary_distance_tracks_known_shift() -> None:
    reference = _square()
    prediction = np.roll(reference, 3, axis=1)
    metrics = boundary_metrics(reference, prediction)
    assert metrics is not None
    assert 2.5 <= metrics.p95 <= 3.5
    assert metrics.normalized_p95 == pytest.approx(
        metrics.p95 / np.hypot(32, 32), rel=1e-9
    )


def test_signed_distance_field_sign() -> None:
    sdf = signed_distance_field(_square())
    assert sdf[16, 16] < 0
    assert sdf[0, 0] > 0


def test_depth_metrics_ignore_invalid_pixels() -> None:
    reference = np.full((8, 8), 1.0)
    prediction = np.full((8, 8), 1.1)
    prediction[0, 0] = np.inf
    mask = np.ones((8, 8), dtype=bool)
    metrics = depth_metrics(reference, prediction, mask)
    assert metrics is not None
    assert metrics["mae"] == pytest.approx(0.1)
    assert metrics["signed_mean"] == pytest.approx(-0.1)
    assert metrics["valid_pixels"] == 63


def test_normal_angular_error() -> None:
    reference = np.zeros((4, 4, 3))
    reference[..., 2] = -1.0
    angle = np.deg2rad(30.0)
    prediction = np.zeros_like(reference)
    prediction[..., 0] = np.sin(angle)
    prediction[..., 2] = -np.cos(angle)
    metrics = normal_metrics(reference, prediction)
    assert metrics is not None
    assert metrics["mean_degrees"] == pytest.approx(30.0)


def test_mesh_quality_detects_hole() -> None:
    box = trimesh.creation.box(extents=(1, 1, 1))
    good = mesh_quality(box)
    assert good["is_watertight"]
    assert good["non_manifold_edges"] == 0
    assert good["boundary_edges"] == 0
    broken = trimesh.Trimesh(vertices=box.vertices, faces=box.faces[:-1], process=False)
    bad = mesh_quality(broken)
    assert not bad["is_watertight"]
    assert bad["boundary_edges"] > 0


def test_surface_distance_identical_mesh() -> None:
    box = trimesh.creation.box(extents=(0.1, 0.2, 0.3))
    metrics = surface_distance_metrics(box, box, sample_count=500)
    assert metrics is not None
    assert metrics["chamfer_distance"] < 1e-9
    assert metrics["coverage"] == pytest.approx(1.0)


def test_mask_stats() -> None:
    stats = mask_stats(_square())
    assert stats.bbox_xywh == (8, 8, 16, 16)
    assert stats.area_pixels == 256
    assert stats.centroid_xy == pytest.approx((15.5, 15.5))
    assert stats.aspect_ratio == pytest.approx(1.0)
