from pathlib import Path

import numpy as np

from photara_forge.datasets.fixtures import (
    create_reference_bundle,
    load_reference_bundle,
    make_mug_scene,
    make_reference_cameras,
)
from photara_forge.evaluator.report import evaluate_scene, score_report
from photara_forge.renderer.software import render_scene


def test_render_and_report_are_reproducible(tmp_path: Path) -> None:
    scene = make_mug_scene()
    cameras = make_reference_cameras(64, 64)
    create_reference_bundle(scene, cameras, tmp_path / "reference")
    _, data, surface, part_meshes = load_reference_bundle(
        tmp_path / "reference" / "bundle.json"
    )
    camera = cameras["front"]
    first = render_scene(scene, camera)
    second = render_scene(scene, camera)
    assert np.array_equal(first.mask, second.mask)
    assert np.array_equal(first.depth, second.depth, equal_nan=True)
    assert np.array_equal(first.normal, second.normal)

    report_a = evaluate_scene(
        scene,
        data,
        reference_surface_mesh=surface,
        reference_part_meshes=part_meshes,
        capture=False,
        surface_sample_count=512,
    ).report
    report_b = evaluate_scene(
        scene,
        data,
        reference_surface_mesh=surface,
        reference_part_meshes=part_meshes,
        capture=False,
        surface_sample_count=512,
    ).report
    assert report_a.to_dict() == report_b.to_dict()
    assert score_report(report_a) == score_report(report_b)
    assert report_a.metrics["silhouette_iou_mean"] == 1.0
    assert report_a.metrics["depth_mae"] == 0.0
