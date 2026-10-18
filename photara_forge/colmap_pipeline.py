"""Run a real multi-view COLMAP reconstruction through render validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from photara_forge.blender_backend.exporter import export_for_blender
from photara_forge.blender_backend.validation import validate_blender_renders
from photara_forge.evaluator.pointcloud_distance import pointcloud_distance_metrics
from photara_forge.reference.bundle import ReferenceBundle
from photara_forge.reference.colmap import (
    build_colmap_reference_bundle,
    read_cameras_text,
    read_images_text,
    reprojection_error_report,
    select_evenly,
)
from photara_forge.scene.graph import PartNode, SceneGraph


def run_colmap_statue_test(
    *,
    colmap_dir: str | Path,
    images_dir: str | Path,
    masks_dir: str | Path,
    mesh_path: str | Path,
    out_dir: str | Path,
    max_views: int = 12,
    resolution: int = 500,
    decimate_faces: int | None = 120000,
    blender_bin: str | None = None,
    run_blender: bool = True,
) -> dict[str, Any]:
    colmap_dir = Path(colmap_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reference_dir = out_dir / "reference"
    reference_path = reference_dir / "bundle.json"
    if not reference_path.exists():
        reference_meta = build_colmap_reference_bundle(
            colmap_dir,
            images_dir,
            masks_dir,
            reference_dir,
            mesh_path=mesh_path,
            max_views=max_views,
            resolution=resolution,
        )
    else:
        reference_meta = {"bundle_path": str(reference_path)}

    bundle = ReferenceBundle.load(reference_path)
    data = bundle.load_data(reference_dir)
    selected_names = list(data.keys())
    images = read_images_text(colmap_dir / "images.txt")
    cameras = read_cameras_text(colmap_dir / "cameras.txt")
    selected_images = [
        image for image in select_evenly(images, max_views)
        if Path(image.name).stem in data
    ]
    reprojection = reprojection_error_report(
        colmap_dir, selected_images, cameras, max_points_per_view=2000
    )

    source_mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
    if decimate_faces and len(source_mesh.faces) > decimate_faces:
        evaluation_mesh = source_mesh.simplify_quadric_decimation(
            face_count=int(decimate_faces)
        )
    else:
        evaluation_mesh = source_mesh.copy()
    mesh_out = out_dir / "evaluation_mesh.ply"
    evaluation_mesh.export(mesh_out)

    scene = SceneGraph(
        scene_id="colmap_statue",
        parts={
            "statue": PartNode(
                id="statue",
                semantic_type="mesh",
                parameters={
                    "mesh_path": str(mesh_out),
                    "source_mesh": str(mesh_path),
                    "evaluation_face_count": int(len(evaluation_mesh.faces)),
                    "source_face_count": int(len(source_mesh.faces)),
                },
                constraints=["preserve_colmap_coordinate_frame"],
                evidence=["colmap_pose", "colmap_masks", "colmap_sparse_points"],
                description="Decimated COLMAP reconstruction used for render verification.",
            )
        },
        metadata={"source": "colmap", "coordinate_frame": "colmap_world"},
    )
    scene.save(out_dir / "scene.json")

    reference_points = None
    if bundle.pointcloud_path:
        pointcloud = trimesh.load(
            reference_dir / bundle.pointcloud_path, process=False
        )
        reference_points = np.asarray(pointcloud.vertices)
    pointcloud_metrics = (
        pointcloud_distance_metrics(reference_points, evaluation_mesh)
        if reference_points is not None
        else None
    )

    export_result = export_for_blender(
        scene,
        {name: view.camera for name, view in data.items()},
        out_dir / "blender",
        blender_bin=blender_bin,
        run_blender=run_blender,
    )
    validation = None
    if run_blender and export_result.get("status") == "completed":
        validation = validate_blender_renders(
            out_dir / "blender" / "blender_out", data, out_dir / "validation"
        )

    result = {
        "status": "passed"
        if validation is not None and validation["status"] == "passed"
        else "partial",
        "colmap": {
            "dir": str(colmap_dir),
            "selected_images": selected_names,
            "reprojection": reprojection,
        },
        "reference": reference_meta,
        "mesh": {
            "source": str(mesh_path),
            "source_face_count": int(len(source_mesh.faces)),
            "evaluation_face_count": int(len(evaluation_mesh.faces)),
            "evaluation_mesh": str(mesh_out),
        },
        "pointcloud": pointcloud_metrics,
        "blender": export_result,
        "validation": validation,
    }
    summary_path = out_dir / "summary.md"
    summary_path.write_text(_summary_markdown(result), encoding="utf-8")
    result["summary"] = str(summary_path)
    (out_dir / "colmap_test_result.json").write_text(
        json.dumps(_json_safe(result), indent=2), encoding="utf-8"
    )
    return result


def _summary_markdown(result: dict[str, Any]) -> str:
    reprojection = result["colmap"]["reprojection"]
    pointcloud = result.get("pointcloud")
    validation = result.get("validation")
    lines = [
        "# COLMAP Multi-view Validation",
        "",
        f"- Views: {len(result['colmap']['selected_images'])}",
        f"- Mesh faces: {result['mesh']['source_face_count']} -> "
        f"{result['mesh']['evaluation_face_count']}",
        f"- Overall status: **{result['status']}**",
        "",
        "## Camera poses",
        "",
        f"- Reprojection median: **{reprojection.get('median_px', float('nan')):.4f} px**",
        f"- Reprojection p95: **{reprojection.get('p95_px', float('nan')):.4f} px**",
        f"- Observations: {reprojection.get('observations', 0)}",
        "",
    ]
    if validation:
        metrics = validation["metrics"]
        lines.extend(
            [
                "## Blender silhouette validation",
                "",
                f"- IoU mean: **{metrics['silhouette_iou_mean']:.4f}**",
                f"- IoU min: **{metrics['silhouette_iou_min']:.4f}**",
                "",
                "| worst views | IoU | boundary p95 (px) |",
                "| --- | ---: | ---: |",
            ]
        )
        worst = sorted(
            validation["per_view"],
            key=lambda item: item["silhouette_iou"],
        )[:5]
        for item in worst:
            boundary = item.get("boundary") or {}
            lines.append(
                f"| {item['view']} | {item['silhouette_iou']:.4f} | "
                f"{boundary.get('p95', float('nan')):.2f} |"
            )
        lines.append("")
    if pointcloud:
        lines.extend(
            [
                "## Sparse point cloud",
                "",
                f"- Points used: {pointcloud['reference_point_count']}",
                f"- Chamfer: **{pointcloud['chamfer_distance']:.6f}**",
                f"- Median distance: **{pointcloud['median_distance']:.6f}**",
                f"- p95 distance: **{pointcloud['p95_distance']:.6f}**",
                f"- Coverage: **{pointcloud['coverage']:.4%}**",
                "",
            ]
        )
    return "\n".join(lines)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    return value
