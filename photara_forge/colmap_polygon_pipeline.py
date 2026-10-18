"""Blender polygon-blockout modeling and post-hoc dense-mesh comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from photara_forge.blender_backend.exporter import export_for_blender
from photara_forge.blender_backend.validation import validate_blender_renders
from photara_forge.evaluator.pointcloud_distance import pointcloud_distance_metrics
from photara_forge.modeling.polygon_blockout import (
    build_blockout_with_blender,
    derive_blockout_parameters,
)
from photara_forge.reference.bundle import ReferenceBundle
from photara_forge.reference.colmap import (
    build_colmap_reference_bundle,
    filter_points_by_masks,
    read_cameras_text,
    read_images_text,
    reprojection_error_report,
    select_evenly,
)
from photara_forge.scene.graph import PartNode, SceneGraph


def run_colmap_polygon_model_test(
    *,
    colmap_dir: str | Path,
    images_dir: str | Path,
    masks_dir: str | Path,
    out_dir: str | Path,
    max_views: int = 76,
    resolution: int = 400,
    min_mask_views: int = 5,
    dense_mesh_path: str | Path | None = None,
    blender_bin: str | None = None,
    run_blender: bool = True,
) -> dict[str, Any]:
    """Build a hand-authored polygon blockout in Blender from reference data.

    The blockout is generated with Blender primitives and skin-modifier chains.
    Cameras, masks and sparse points determine its world frame and dimensions.
    The optional dense mesh is read only after modeling for comparison.
    """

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
            mesh_path=None,
            max_views=max_views,
            resolution=resolution,
        )
    else:
        reference_meta = {"bundle_path": str(reference_path)}

    bundle = ReferenceBundle.load(reference_path)
    data = bundle.load_data(reference_dir)
    views = list(data.values())
    if not bundle.pointcloud_path:
        raise RuntimeError("COLMAP sparse point cloud is required")
    sparse = trimesh.load(reference_dir / bundle.pointcloud_path, process=False)
    sparse, sparse_stats = filter_points_by_masks(
        sparse, list(bundle.views), [view.mask for view in views], min_views=min_mask_views
    )
    sparse_points = np.asarray(sparse.vertices)
    if len(sparse_points) < 100:
        raise RuntimeError("not enough sparse points survive mask filtering")

    parameters = derive_blockout_parameters(data, sparse_points)
    model_dir = out_dir / "model"
    blockout = build_blockout_with_blender(
        parameters,
        model_dir,
        blender_bin=blender_bin,
        timeout=300.0,
    )
    model_mesh = trimesh.load(blockout["obj"], force="mesh", process=False)
    model_stats = {
        "method": "blender_polygon_blockout",
        "parameters": parameters,
        "sparse_points": sparse_stats,
        "vertex_count": int(len(model_mesh.vertices)),
        "face_count": int(len(model_mesh.faces)),
        "bounds": np.asarray(model_mesh.bounds).tolist(),
        "dense_mesh_used_for_modeling": False,
    }
    (model_dir / "model_stats.json").write_text(
        json.dumps(_json_safe(model_stats), indent=2), encoding="utf-8"
    )

    scene = SceneGraph(
        scene_id="colmap_polygon_statue",
        parts={
            "statue": PartNode(
                id="statue",
                semantic_type="mesh",
                parameters={
                    "mesh_path": blockout["obj"],
                    "method": "blender_polygon_blockout",
                },
                constraints=["generated_without_dense_mesh"],
                evidence=["colmap_poses", "masks", "sparse_points"],
                description="Blender polygon blockout of the scanned statue.",
            )
        },
        metadata={"source": "colmap", "model_method": "blender_polygon_blockout"},
    )
    scene.save(out_dir / "scene.json")

    images = read_images_text(colmap_dir / "images.txt")
    colmap_cameras = read_cameras_text(colmap_dir / "cameras.txt")
    selected_images = [
        image for image in select_evenly(images, max_views)
        if Path(image.name).stem in data
    ]
    reprojection = reprojection_error_report(
        colmap_dir, selected_images, colmap_cameras, max_points_per_view=2000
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

    sparse_metrics = pointcloud_distance_metrics(sparse_points, model_mesh)
    dense_comparison = None
    if dense_mesh_path is not None:
        dense = trimesh.load(str(dense_mesh_path), force="mesh", process=False)
        dense_samples, _ = trimesh.sample.sample_surface(dense, 100000, seed=0)
        dense_comparison = pointcloud_distance_metrics(
            dense_samples,
            model_mesh,
            sample_count=50000,
            reference_sample_count=50000,
            coverage_threshold_fraction=0.02,
        )
        dense_comparison["reference"] = "dense_mesh_surface_samples"
        dense_comparison["dense_mesh"] = str(dense_mesh_path)
        dense_comparison["dense_face_count"] = int(len(dense.faces))

    result = {
        "status": "passed"
        if validation is not None and validation["status"] == "passed"
        else "partial",
        "model": model_stats,
        "blockout_build": blockout,
        "colmap": {
            "dir": str(colmap_dir),
            "selected_images": list(data.keys()),
            "reprojection": reprojection,
        },
        "reference": reference_meta,
        "sparse_pointcloud": sparse_metrics,
        "dense_mesh_comparison": dense_comparison,
        "blender": export_result,
        "validation": validation,
    }
    summary_path = out_dir / "summary.md"
    summary_path.write_text(_summary_markdown(result), encoding="utf-8")
    result["summary"] = str(summary_path)
    (out_dir / "colmap_polygon_model_result.json").write_text(
        json.dumps(_json_safe(result), indent=2), encoding="utf-8"
    )
    return result


def _summary_markdown(result: dict[str, Any]) -> str:
    model = result["model"]
    reprojection = result["colmap"]["reprojection"]
    sparse = result.get("sparse_pointcloud")
    dense = result.get("dense_mesh_comparison")
    validation = result.get("validation")
    lines = [
        "# Blender Polygon Blockout Test",
        "",
        "- Modeling method: **Blender primitives + skin modifier chains**",
        "- Dense mesh used for modeling: **No**",
        f"- Source dimensions: H={model['parameters']['height']:.4f}, "
        f"W={model['parameters']['width']:.4f}, D={model['parameters']['depth']:.4f}",
        f"- Faces: {model['face_count']}",
        f"- Status: **{result['status']}**",
        "",
        "## Camera poses",
        "",
        f"- Reprojection median: **{reprojection.get('median_px', float('nan')):.4f} px**",
        f"- Reprojection p95: **{reprojection.get('p95_px', float('nan')):.4f} px**",
        "",
    ]
    if validation:
        metrics = validation["metrics"]
        lines.extend(
            [
                "## Silhouette validation",
                "",
                f"- IoU mean: **{metrics['silhouette_iou_mean']:.4f}**",
                f"- IoU min: **{metrics['silhouette_iou_min']:.4f}**",
                "",
            ]
        )
    if sparse:
        lines.extend(
            [
                "## Sparse point cloud",
                "",
                f"- Points: {sparse['reference_point_count']}",
                f"- Chamfer: **{sparse['chamfer_distance']:.6f}**",
                f"- Median: **{sparse['median_distance']:.6f}**",
                f"- p95: **{sparse['p95_distance']:.6f}**",
                f"- Coverage: **{sparse['coverage']:.4%}**",
                "",
            ]
        )
    if dense:
        lines.extend(
            [
                "## Comparison with provided dense mesh (evaluation only)",
                "",
                f"- Dense faces: {dense['dense_face_count']}",
                f"- Chamfer: **{dense['chamfer_distance']:.6f}**",
                f"- Median: **{dense['median_distance']:.6f}**",
                f"- p95: **{dense['p95_distance']:.6f}**",
                f"- Coverage: **{dense['coverage']:.4%}**",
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
