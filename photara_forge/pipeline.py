"""End-to-end MVP pipeline and artifact export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from photara_forge.agent.controller import ControllerConfig, GeometryAgentController
from photara_forge.datasets.fixtures import (
    create_reference_bundle,
    load_reference_bundle,
    make_initial_mug_scene,
    make_mug_scene,
    make_reference_cameras,
)
from photara_forge.evaluator.diagnostics import localize_geometry_errors
from photara_forge.evaluator.report import EvaluationReport
from photara_forge.evaluator.visualize import write_rgb
from photara_forge.scene.geometry import build_scene_meshes, compose_scene_mesh
from photara_forge.scene.graph import SceneGraph


def run_mug_demo(
    out_dir: str | Path,
    *,
    iterations: int = 12,
    resolution: int = 128,
    max_candidates: int = 8,
    target_score: float = 0.95,
    patience: int = 2,
    surface_sample_count: int = 2000,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reference_dir = out_dir / "reference"
    reference_path = reference_dir / "bundle.json"
    cameras = make_reference_cameras(resolution, resolution)
    ground_truth = make_mug_scene()
    if not reference_path.exists():
        create_reference_bundle(ground_truth, cameras, reference_dir)
    bundle, data, surface_mesh, part_meshes = load_reference_bundle(reference_path)
    initial = make_initial_mug_scene()
    initial.version = 0
    controller = GeometryAgentController(
        initial,
        data,
        run_dir=out_dir,
        reference_surface_mesh=surface_mesh,
        reference_part_meshes=part_meshes,
        config=ControllerConfig(
            max_iterations=iterations,
            max_candidates_per_iteration=max_candidates,
            target_score=target_score,
            patience=patience,
            surface_sample_count=surface_sample_count,
        ),
        reference_source="synthetic",
    )
    result = controller.run()
    paths = _export_final(out_dir, result.best_scene, result.best_report, result.to_dict())
    return {
        "run_dir": str(out_dir),
        "best_version": result.best_version,
        "best_score": result.best_score,
        "stop_reason": result.stop_reason,
        "accepted_count": result.accepted_count,
        "iterations_run": result.iterations_run,
        "initial_score": _initial_score(result),
        "metrics": result.best_report.metrics,
        "diagnostics": localize_geometry_errors(result.best_report),
        "artifacts": paths,
    }


def evaluate_with_reference(
    scene_path: str | Path,
    reference_path: str | Path,
    out_dir: str | Path,
    *,
    include_voxel_iou: bool = False,
    surface_sample_count: int = 4000,
) -> dict[str, Any]:
    scene = SceneGraph.load(scene_path)
    reference_path = Path(reference_path)
    bundle, data, surface_mesh, part_meshes = load_reference_bundle(reference_path)
    from photara_forge.evaluator.report import evaluate_scene, score_report

    outcome = evaluate_scene(
        scene,
        data,
        camera_set_id=str(bundle.metadata.get("camera_set_id", "eval_cameras")),
        reference_surface_mesh=surface_mesh,
        reference_part_meshes=part_meshes,
        include_voxel_iou=include_voxel_iou,
        surface_sample_count=surface_sample_count,
        capture=True,
        reference_source=bundle.metadata.get("fixture", "unknown"),
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = outcome.report.save(out_dir / "report.json")
    import cv2
    import numpy as np

    for view_name, render in outcome.renders.items():
        render_dir = out_dir / "renders" / view_name
        render_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(render_dir / "mask.png"), render.mask.astype(np.uint8) * 255)
        np.save(render_dir / "depth.npy", render.depth.astype(np.float32))
        np.save(render_dir / "normal.npy", render.normal.astype(np.float32))
    for view_name, images in outcome.overlays.items():
        for kind, image in images.items():
            write_rgb(out_dir / "diagnostics" / view_name / f"{kind}.png", image)
    return {
        "report_path": str(report_path),
        "score": score_report(outcome.report),
        "metrics": outcome.report.metrics,
        "diagnostics": localize_geometry_errors(outcome.report),
    }


def export_scene_artifacts(scene: SceneGraph, out_dir: str | Path) -> dict[str, str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene_path = scene.save(out_dir / "scene.json")
    meshes = build_scene_meshes(scene)
    for part_id, mesh in meshes.items():
        mesh.export(out_dir / f"{part_id}.obj")
        mesh.export(out_dir / f"{part_id}.ply")
    if len(meshes) > 1:
        compose_scene_mesh(scene).export(out_dir / "scene.obj")
    return {
        "scene": str(scene_path),
        "mesh_dir": str(out_dir),
    }


def _export_final(
    out_dir: Path,
    scene: SceneGraph,
    report: EvaluationReport,
    result: dict[str, Any],
) -> dict[str, str]:
    final_dir = out_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    scene_path = scene.save(final_dir / "final_scene.json")
    report_path = report.save(final_dir / "final_report.json")
    meshes = export_scene_artifacts(scene, final_dir / "geometry")
    result_path = out_dir / "result.json"
    result_path.write_text(
        _json_dumps(result), encoding="utf-8"
    )
    summary_path = out_dir / "summary.md"
    summary_path.write_text(_summary_markdown(result, report), encoding="utf-8")
    return {
        "final_scene": str(scene_path),
        "final_report": str(report_path),
        "geometry": meshes["mesh_dir"],
        "result": str(result_path),
        "summary": str(summary_path),
    }


def _summary_markdown(result: dict[str, Any], report: EvaluationReport) -> str:
    diagnostics = localize_geometry_errors(report)
    metrics = report.metrics
    lines = [
        "# Photara Forge MVP Run",
        "",
        f"- Best version: `{result['best_version']}`",
        f"- Best score: **{result['best_score']:.4f}**",
        f"- Stop reason: `{result['stop_reason']}`",
        f"- Iterations: {result['iterations_run']}",
        f"- Accepted updates: {result['accepted_count']}",
        "",
        "## Metrics",
        "",
        "| metric | value |",
        "| --- | --- |",
    ]
    for key in (
        "silhouette_iou_mean",
        "part_iou_mean",
        "boundary_distance_p95_norm",
        "depth_mae_normalized",
        "normal_angular_error",
        "chamfer_distance",
        "surface_coverage",
        "mesh_non_manifold_edges",
        "mesh_degenerate_faces",
        "mesh_all_watertight",
    ):
        value = metrics.get(key)
        formatted = "n/a" if value is None else f"{value:.5g}" if isinstance(value, float) else str(value)
        lines.append(f"| {key} | {formatted} |")
    lines.extend(
        [
            "",
            "## Diagnosis",
            "",
            f"- Primary view: `{diagnostics['primary_view']}`",
            f"- Primary part: `{diagnostics['primary_part']}`",
            f"- Error types: {', '.join(diagnostics['primary_error_types'])}",
            "",
            "## Parts",
            "",
            "| part | IoU mean | width ratio | error type |",
            "| --- | --- | --- | --- |",
        ]
    )
    for part in report.parts:
        iou = part.get("silhouette_iou_mean")
        width = part.get("width_ratio_mean")
        lines.append(
            f"| {part['id']} | {iou:.4f} | {width:.4f} | {part.get('error_type')} |"
            if iou is not None and width is not None
            else f"| {part['id']} | {iou} | {width} | {part.get('error_type')} |"
        )
    if report.warnings:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {warning}" for warning in report.warnings)
    return "\n".join(lines) + "\n"


def _initial_score(result) -> float:
    history = result.history
    if history:
        first = history[0]
        if first.get("score_before") is not None:
            return float(first["score_before"])
    return float(result.best_score)


def _json_dumps(value: Any) -> str:
    import json

    import numpy as np

    def convert(item):
        if isinstance(item, dict):
            return {str(key): convert(value) for key, value in item.items()}
        if isinstance(item, (list, tuple)):
            return [convert(value) for value in item]
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, (np.floating, np.integer)):
            return item.item()
        if isinstance(item, np.bool_):
            return bool(item)
        return item

    return json.dumps(convert(value), indent=2)

def align_reference(scene_path, reference_path, out_dir, *, iterations=12):
    """Single-view or multi-view alignment in the bundle's explicit world frame."""
    from photara_forge.reference.bundle import ReferenceBundle
    from photara_forge.experiments import _validate_parameterized_scene, _validate_scene_reference_frame
    out = Path(out_dir).resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('output must be a new or empty directory')
    if type(iterations) is not int or iterations < 0:
        raise ValueError('iterations must be a nonnegative integer')
    scene = SceneGraph.load(scene_path)
    bundle = ReferenceBundle.load(reference_path)
    _validate_parameterized_scene(scene)
    _validate_scene_reference_frame(scene, bundle)
    data = bundle.load_data(Path(reference_path).parent)
    result = GeometryAgentController(scene, data, run_dir=out,
        config=ControllerConfig(max_iterations=iterations),
        reference_source=str(bundle.metadata.get('source', 'unknown'))).run()
    artifacts = _export_final(out, result.best_scene, result.best_report, result.to_dict())
    return {**result.to_dict(), 'artifacts': artifacts,
            'limitation': 'Single-view priors do not certify hidden geometry; initial scene must use the reference world frame.'}


def align_reference_alternating(scene_path, reference_path, out_dir, *, config=None):
    """Alternate shape and layout optimization in the reference world frame."""
    from photara_forge.agent.alternating import align_alternating
    from photara_forge.experiments import _validate_scene_reference_frame
    from photara_forge.reference.bundle import ReferenceBundle
    scene = SceneGraph.load(scene_path)
    bundle = ReferenceBundle.load(reference_path)
    _validate_scene_reference_frame(scene, bundle)
    data = bundle.load_data(Path(reference_path).parent)
    return align_alternating(scene, data, out_dir=out_dir, config=config)
