from pathlib import Path

from photara_forge.datasets.fixtures import (
    create_reference_bundle,
    load_reference_bundle,
    make_initial_mug_scene,
    make_mug_scene,
    make_reference_cameras,
)
from photara_forge.evaluator.diagnostics import localize_geometry_errors
from photara_forge.evaluator.report import evaluate_scene, score_report


def test_metrics_detect_controlled_geometry_errors(tmp_path: Path) -> None:
    ground_truth = make_mug_scene()
    cameras = make_reference_cameras(64, 64)
    create_reference_bundle(ground_truth, cameras, tmp_path / "reference")
    _, data, surface, part_meshes = load_reference_bundle(
        tmp_path / "reference" / "bundle.json"
    )
    perfect = evaluate_scene(
        ground_truth,
        data,
        reference_surface_mesh=surface,
        reference_part_meshes=part_meshes,
        capture=False,
        surface_sample_count=400,
    ).report
    perturbed = evaluate_scene(
        make_initial_mug_scene(),
        data,
        reference_surface_mesh=surface,
        reference_part_meshes=part_meshes,
        capture=False,
        surface_sample_count=400,
    ).report

    assert perfect.metrics["silhouette_iou_mean"] == 1.0
    assert perfect.metrics["chamfer_distance"] < 1e-7
    assert perturbed.metrics["silhouette_iou_mean"] < 0.9
    assert perturbed.metrics["chamfer_distance"] > perfect.metrics["chamfer_distance"]
    assert score_report(perturbed) < score_report(perfect)

    parts = {part["id"]: part for part in perturbed.parts}
    assert parts["body"]["width_ratio_mean"] > 1.08
    assert parts["handle"]["width_ratio_mean"] < 0.85
    assert perturbed.error_regions
    diagnostics = localize_geometry_errors(perturbed)
    assert "silhouette_mismatch" in diagnostics["primary_error_types"]
    assert diagnostics["primary_part"] == "handle"
