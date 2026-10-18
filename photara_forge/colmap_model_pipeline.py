"""Model a COLMAP scene without the dense mesh, then compare to optional truth."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from photara_forge.blender_backend.exporter import export_for_blender
from photara_forge.blender_backend.validation import validate_blender_renders
from photara_forge.evaluator.pointcloud_distance import pointcloud_distance_metrics
from photara_forge.modeling.visual_hull import carve_visual_hull, robust_bounds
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


def run_colmap_visual_hull_test(
    *,
    colmap_dir: str | Path,
    images_dir: str | Path,
    masks_dir: str | Path,
    out_dir: str | Path,
    max_views: int = 76,
    resolution: int = 400,
    voxel_resolution: int = 128,
    min_mask_views: int = 5,
    smoothing_iterations: int = 2,
    max_faces: int | None = 150000,
    dense_mesh_path: str | Path | None = None,
    blender_bin: str | None = None,
    run_blender: bool = True,
) -> dict[str, Any]:
    """Generate a visual-hull model from poses/masks only.

    The optional dense mesh is used strictly for post-hoc comparison and is
    never read while constructing the model.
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
    cameras = [view.camera for view in views]
    masks = [view.mask for view in views]

    sparse = None
    if bundle.pointcloud_path:
        sparse = trimesh.load(
            reference_dir / bundle.pointcloud_path, process=False
        )
    if sparse is None:
        raise RuntimeError("COLMAP sparse point cloud is required for modeling bounds")
    sparse, sparse_stats = filter_points_by_masks(
        sparse, list(bundle.views), masks, min_views=min_mask_views
    )
    sparse_points = np.asarray(sparse.vertices)
    if len(sparse_points) < 100:
        raise RuntimeError("not enough sparse points survive mask filtering")
    bounds = robust_bounds(
        sparse_points,
        lower_percentile=5.0,
        upper_percentile=95.0,
        padding_fraction=0.25,
    )
    inside_bounds = np.all(sparse_points >= bounds[0], axis=1) & np.all(
        sparse_points <= bounds[1], axis=1
    )
    sparse_points = sparse_points[inside_bounds]
    sparse_stats["bounds_filter"] = {
        "kept_count": int(len(sparse_points)),
        "bounds": bounds.tolist(),
        "percentiles": [5, 95],
        "padding_fraction": 0.25,
    }

    model, model_stats = carve_visual_hull(
        cameras,
        masks,
        bounds=bounds,
        voxel_resolution=voxel_resolution,
        smoothing_iterations=smoothing_iterations,
        max_faces=max_faces,
    )
    model_dir = out_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_ply = model_dir / "visual_hull.ply"
    model.export(model_ply)
    model_stats["sparse_points"] = sparse_stats
    model_stats["bounds_source"] = "sparse_points_5_95_percentile_plus_25pct"
    model_stats["dense_mesh_used_for_modeling"] = False
    model_stats["ply"] = str(model_ply)
    (model_dir / "model_stats.json").write_text(
        json.dumps(_json_safe(model_stats), indent=2), encoding="utf-8"
    )

    scene = SceneGraph(
        scene_id="colmap_visual_hull",
        parts={
            "statue": PartNode(
                id="statue",
                semantic_type="mesh",
                parameters={
                    "mesh_path": str(model_ply),
                    "method": "multi_view_visual_hull",
                    "voxel_resolution": int(voxel_resolution),
                },
                constraints=["generated_without_dense_mesh"],
                evidence=["colmap_poses", "masks", "sparse_points"],
                description="Silhouette-carved model generated from COLMAP reference data.",
            )
        },
        metadata={"source": "colmap", "model_method": "visual_hull"},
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

    sparse_metrics = pointcloud_distance_metrics(sparse_points, model)
    dense_comparison = None
    if dense_mesh_path is not None:
        dense = trimesh.load(str(dense_mesh_path), force="mesh", process=False)
        dense_samples, _ = trimesh.sample.sample_surface(dense, 100000, seed=0)
        dense_comparison = pointcloud_distance_metrics(
            dense_samples,
            model,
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
    (out_dir / "colmap_model_result.json").write_text(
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
        "# COLMAP Visual-Hull Modeling Test",
        "",
        "- Method: **multi-view silhouette carving**",
        "- Dense mesh used for modeling: **No**",
        f"- Views: {model['views']}",
        f"- Voxel grid: {model['voxel_dims']} @ {model['voxel_spacing']:.5f} units",
        f"- Faces: {model['face_count']}",
        f"- Watertight: {model['watertight']}",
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
