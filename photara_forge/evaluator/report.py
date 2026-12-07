"""Geometry evaluation orchestration and structured reports."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import trimesh

from photara_forge.evaluator.boundary_distance import boundary_metrics
from photara_forge.evaluator.depth_normal import depth_metrics, normal_metrics
from photara_forge.evaluator.mesh_quality import aggregate_mesh_quality
from photara_forge.evaluator.pointcloud_surface import (
    surface_distance_metrics,
    voxel_iou,
)
from photara_forge.evaluator.silhouette import mask_metrics, silhouette_iou
from photara_forge.evaluator.visualize import (
    boundary_heatmap,
    depth_residual_heatmap,
    mask_overlay,
    normal_error_heatmap,
)
from photara_forge.evaluator.visible_geometry import visible_geometry_metrics
from photara_forge.reference.bundle import LoadedViewData
from photara_forge.reference.image_analyzer import mask_stats
from photara_forge.renderer.software import RenderResult, render_meshes, composite_observed_occluder
from photara_forge.scene.geometry import build_scene_meshes, compose_scene_mesh
from photara_forge.scene.graph import SceneGraph
from photara_forge.scene.spatial import audit_scene_spatial

METRIC_VERSION = "mvp-0.1"


@dataclass
class EvaluationReport:
    scene_version: str
    camera_set_id: str
    metrics: dict[str, Any]
    per_view: list[dict[str, Any]] = field(default_factory=list)
    mesh_checks: dict[str, Any] = field(default_factory=dict)
    parts: list[dict[str, Any]] = field(default_factory=list)
    error_regions: list[dict[str, Any]] = field(default_factory=list)
    candidate_repairs: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    spatial: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_version": self.scene_version,
            "camera_set_id": self.camera_set_id,
            "metrics": _json_safe(copy.deepcopy(self.metrics)),
            "per_view": _json_safe(copy.deepcopy(self.per_view)),
            "mesh_checks": _json_safe(copy.deepcopy(self.mesh_checks)),
            "parts": _json_safe(copy.deepcopy(self.parts)),
            "error_regions": _json_safe(copy.deepcopy(self.error_regions)),
            "candidate_repairs": _json_safe(copy.deepcopy(self.candidate_repairs)),
            "warnings": list(self.warnings),
            "metadata": _json_safe(copy.deepcopy(self.metadata)),
            "spatial": _json_safe(copy.deepcopy(self.spatial)),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvaluationReport":
        return cls(
            scene_version=str(data["scene_version"]),
            camera_set_id=str(data["camera_set_id"]),
            metrics=dict(data.get("metrics", {})),
            per_view=list(data.get("per_view", [])),
            mesh_checks=dict(data.get("mesh_checks", {})),
            parts=list(data.get("parts", [])),
            error_regions=list(data.get("error_regions", [])),
            candidate_repairs=list(data.get("candidate_repairs", [])),
            warnings=list(data.get("warnings", [])),
            metadata=dict(data.get("metadata", {})),
            spatial=dict(data.get("spatial", {})),
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "EvaluationReport":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class EvaluationOutcome:
    report: EvaluationReport
    renders: dict[str, RenderResult] = field(default_factory=dict)
    overlays: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)


def evaluate_scene(
    scene: SceneGraph,
    reference: Mapping[str, LoadedViewData],
    *,
    camera_set_id: str = "eval_cameras",
    reference_surface_mesh: trimesh.Trimesh | None = None,
    reference_part_meshes: Mapping[str, trimesh.Trimesh] | None = None,
    include_voxel_iou: bool = False,
    surface_sample_count: int = 3000,
    surface_seed: int = 0,
    capture: bool = True,
    reference_source: str = "unknown",
) -> EvaluationOutcome:
    if not reference:
        raise ValueError("at least one reference view is required")
    meshes = build_scene_meshes(scene)
    mesh_quality = aggregate_mesh_quality(meshes)
    part_ious: dict[str, list[float]] = {part_id: [] for part_id in scene.parts}
    part_width_ratios: dict[str, list[float]] = {part_id: [] for part_id in scene.parts}
    part_height_ratios: dict[str, list[float]] = {part_id: [] for part_id in scene.parts}
    per_view: list[dict[str, Any]] = []
    error_regions: list[dict[str, Any]] = []
    renders: dict[str, RenderResult] = {}
    overlays: dict[str, dict[str, np.ndarray]] = {}
    warnings: set[str] = set()

    for view_name, view in reference.items():
        render = render_meshes(meshes, view.camera)
        raw_mask_metrics = mask_metrics(view.mask, render.mask)
        if view.occluder_depth is not None:
            render = composite_observed_occluder(render, view.occluder_depth)
        renders[view_name] = render
        mask_metrics_value = mask_metrics(view.mask, render.mask)
        boundary = boundary_metrics(view.mask, render.mask)
        depth = (
            depth_metrics(
                view.depth, render.depth, view.mask, confidence=view.confidence
            )
            if view.depth is not None
            else None
        )
        normal = (
            normal_metrics(view.normal, render.normal, view.mask)
            if view.normal is not None
            else None
        )

        part_details: dict[str, Any] = {}
        visible_geometry = visible_geometry_metrics(view, render)
        for part_id in scene.parts:
            reference_part_mask = view.part_masks.get(part_id)
            if reference_part_mask is None:
                continue
            prediction_part_mask = render.part_mask(part_id)
            iou = silhouette_iou(reference_part_mask, prediction_part_mask)
            if iou is not None:
                part_ious[part_id].append(iou)
            ref_stats = mask_stats(reference_part_mask)
            pred_stats = mask_stats(prediction_part_mask)
            width_ratio = _safe_ratio(pred_stats.bbox_xywh[2], ref_stats.bbox_xywh[2])
            height_ratio = _safe_ratio(pred_stats.bbox_xywh[3], ref_stats.bbox_xywh[3])
            if width_ratio is not None:
                part_width_ratios[part_id].append(width_ratio)
            if height_ratio is not None:
                part_height_ratios[part_id].append(height_ratio)
            part_details[part_id] = {
                "iou": iou,
                "reference_bbox": list(ref_stats.bbox_xywh),
                "prediction_bbox": list(pred_stats.bbox_xywh),
                "width_ratio": width_ratio,
                "height_ratio": height_ratio,
                "centroid_offset": [
                    pred_stats.centroid_xy[0] - ref_stats.centroid_xy[0],
                    pred_stats.centroid_xy[1] - ref_stats.centroid_xy[1],
                ],
            }

        view_record = {
            "view": view_name,
            "silhouette_iou": mask_metrics_value["iou"],
            "unoccluded_mask": raw_mask_metrics,
            "observed_occluder_used": view.occluder_depth is not None,
            "mask": mask_metrics_value,
            "boundary": boundary.to_dict() if boundary else None,
            "depth": depth,
            "normal": normal,
            "parts": part_details,
            "visible_geometry": visible_geometry,
        }
        per_view.append(view_record)
        if view.depth is None:
            warnings.add(f"view {view_name} has no reference depth")
        if view.normal is None:
            warnings.add(f"view {view_name} has no reference normal")
        if view.source == "monocular":
            warnings.add(
                "monocular depth is a visible-surface prior, not complete 3D ground truth"
            )

        xor = np.logical_xor(view.mask, render.mask)
        if xor.any():
            stats = mask_stats(xor)
            error_regions.append(
                {
                    "view": view_name,
                    "kind": "silhouette_disagreement",
                    "bbox_xywh": list(stats.bbox_xywh),
                    "area_pixels": stats.area_pixels,
                    "area_fraction": float(stats.area_pixels / xor.size),
                    "centroid_xy": list(stats.centroid_xy),
                    "iou": mask_metrics_value["iou"],
                }
            )

        if capture:
            overlays[view_name] = {
                "mask_overlay": mask_overlay(view.mask, render.mask),
                "boundary": boundary_heatmap(view.mask, render.mask),
                "depth_residual": depth_residual_heatmap(
                    view.depth, render.depth, view.mask
                )
                if view.depth is not None
                else np.zeros((*view.mask.shape, 3), dtype=np.uint8),
                "normal_error": normal_error_heatmap(view.normal, render.normal, view.mask)
                if view.normal is not None
                else np.zeros((*view.mask.shape, 3), dtype=np.uint8),
            }

    metrics: dict[str, Any] = {}
    silhouette_values = [
        item["silhouette_iou"]
        for item in per_view
        if item["silhouette_iou"] is not None
    ]
    metrics["silhouette_iou_mean"] = _mean(silhouette_values)
    metrics["silhouette_iou_min"] = min(silhouette_values) if silhouette_values else None
    boundary_p95 = [
        item["boundary"]["p95"]
        for item in per_view
        if item["boundary"] is not None
    ]
    boundary_p95_norm = [
        item["boundary"]["normalized_p95"]
        for item in per_view
        if item["boundary"] is not None
    ]
    metrics["boundary_distance_p95"] = _mean(boundary_p95)
    metrics["boundary_distance_p95_norm"] = _mean(boundary_p95_norm)
    metrics["boundary_distance_mean_norm"] = _mean(
        [
            item["boundary"]["normalized_chamfer"]
            for item in per_view
            if item["boundary"] is not None
        ]
    )
    depth_values = [item["depth"] for item in per_view if item["depth"] is not None]
    normal_values = [item["normal"] for item in per_view if item["normal"] is not None]
    metrics["depth_mae"] = _mean([item["mae"] for item in depth_values])
    metrics["depth_rmse"] = _mean([item["rmse"] for item in depth_values])
    metrics["depth_p95"] = _mean([item["p95_abs"] for item in depth_values])
    metrics["depth_mae_normalized"] = _mean(
        [item["mae_normalized"] for item in depth_values]
    )
    metrics["normal_angular_error"] = _mean(
        [item["mean_degrees"] for item in normal_values]
    )
    metrics["normal_angular_error_p95"] = _mean(
        [item["p95_degrees"] for item in normal_values]
    )
    visible_values = [item["visible_geometry"] for item in per_view if item["visible_geometry"] is not None]
    metrics["visible_point_distance"] = _mean([item["distance_mean"] for item in visible_values if item["distance_mean"] is not None])
    metrics["visible_point_distance_normalized"] = _mean([item["distance_normalized"] for item in visible_values if item["distance_normalized"] is not None])
    metrics["geometry_overlap_fraction"] = _mean([item["overlap_fraction"] for item in visible_values])
    part_means = {
        part_id: _mean(values)
        for part_id, values in part_ious.items()
        if values
    }
    metrics["part_iou_mean"] = _mean(list(part_means.values()))
    metrics["part_iou_min"] = min(part_means.values()) if part_means else None
    metrics["mesh_non_manifold_edges"] = mesh_quality["non_manifold_edges"]
    metrics["mesh_degenerate_faces"] = mesh_quality["degenerate_faces"]
    metrics["mesh_zero_volume_shells"] = mesh_quality["zero_volume_shells"]
    metrics["mesh_all_watertight"] = mesh_quality["all_parts_watertight"]
    metrics["mesh_connected_components"] = mesh_quality["connected_components"]

    surface_metrics: dict[str, Any] | None = None
    if reference_surface_mesh is not None:
        try:
            prediction_surface = compose_scene_mesh(scene)
            surface_metrics = surface_distance_metrics(
                reference_surface_mesh,
                prediction_surface,
                sample_count=surface_sample_count,
                seed=surface_seed,
            )
            if include_voxel_iou:
                voxel = voxel_iou(reference_surface_mesh, prediction_surface)
                if voxel is None:
                    warnings.add("voxel IoU unavailable for open or empty meshes")
                else:
                    metrics.update(voxel)
                metrics["voxel_iou"] = None if voxel is None else voxel["voxel_iou"]
            else:
                metrics["voxel_iou"] = None
        except Exception as exc:  # pragma: no cover - defensive report path
            warnings.add(f"surface metrics failed: {exc}")
    else:
        metrics["voxel_iou"] = None
        warnings.add(
            "no 3D reference surface; Chamfer and voxel IoU are unavailable"
        )
    if surface_metrics is not None:
        metrics["chamfer_distance"] = surface_metrics["chamfer_distance"]
        metrics["chamfer_squared"] = surface_metrics["chamfer_squared"]
        metrics["surface_distance_p95"] = surface_metrics["p95_distance"]
        metrics["surface_coverage"] = surface_metrics["coverage"]
    else:
        metrics["chamfer_distance"] = None
        metrics["chamfer_squared"] = None
        metrics["surface_distance_p95"] = None
        metrics["surface_coverage"] = None

    part_records = _build_part_records(
        scene,
        mesh_quality["per_part"],
        part_ious,
        part_width_ratios,
        part_height_ratios,
        reference_part_meshes,
        surface_sample_count,
        surface_seed,
    )
    if len(reference) == 1:
        warnings.add(
            "single-view evaluation cannot reveal hidden-side errors; keep held-out views"
        )
    report = EvaluationReport(
        spatial=audit_scene_spatial(scene, meshes),
        scene_version=scene.version_label,
        camera_set_id=camera_set_id,
        metrics=metrics,
        per_view=per_view,
        mesh_checks=mesh_quality,
        parts=part_records,
        error_regions=sorted(
            error_regions, key=lambda item: item["area_fraction"], reverse=True
        ),
        warnings=sorted(warnings),
        metadata={
            "metric_version": METRIC_VERSION,
            "renderer": "software-zbuffer",
            "coordinate_convention": "opencv-x-right-y-down-z-forward",
            "depth_definition": "camera_z",
            "normal_space": "camera",
            "units": scene.units,
            "reference_source": reference_source,
            "views": list(reference.keys()),
            "surface_sample_count": surface_sample_count,
            "surface_seed": surface_seed,
            "voxel_iou_requested": include_voxel_iou,
            "geometry_prior_objective": any(view.source == "monocular" for view in reference.values()),
            "geometry_prior_expected": {
                "depth": any(view.depth is not None for view in reference.values()),
                "normal": any(view.normal is not None for view in reference.values()),
                "points": any(view.points_camera is not None for view in reference.values()),
            },
        },
    )
    return EvaluationOutcome(report=report, renders=renders, overlays=overlays)


def evaluate_report(*args, **kwargs) -> EvaluationReport:
    kwargs.setdefault("capture", False)
    return evaluate_scene(*args, **kwargs).report


def score_report(report: EvaluationReport) -> float:
    """Internal ranking score; never a substitute for the raw scorecard."""

    metrics = report.metrics
    silhouette = metrics.get("silhouette_iou_mean")
    part = metrics.get("part_iou_mean")
    boundary = metrics.get("boundary_distance_p95_norm")
    if silhouette is None:
        silhouette = 0.0
    if part is None:
        part = silhouette
    boundary_term = 1.0 if boundary is None else max(0.0, 1.0 - min(boundary / 0.05, 1.0))
    mesh_penalty = 0.0 if metrics.get("mesh_all_watertight") else 0.25
    shape_score = 0.5 * silhouette + 0.25 * part + 0.25 * boundary_term
    if not report.metadata.get("geometry_prior_objective"):
        return float(shape_score - mesh_penalty)
    # Keep legacy synthetic benchmarks unchanged. Learned references use soft
    # geometry terms with fixed weights: disappearing overlap never earns a
    # perfect score by turning an unavailable metric into a reward.
    total, weight = 0.6 * shape_score, 0.6
    expected = report.metadata.get("geometry_prior_expected", {})
    for key, metric, limit, term_weight in (
        ("depth", "depth_mae_normalized", 0.1, 0.1),
        ("normal", "normal_angular_error", 60., 0.1),
        ("points", "visible_point_distance_normalized", 0.25, 0.2),
    ):
        if expected.get(key):
            value = metrics.get(metric)
            term = max(0., 1.-float(value)/limit) if value is not None and np.isfinite(value) else 0.
            if key == "points":
                term *= metrics.get("geometry_overlap_fraction") or 0.
            total += term_weight * term
            weight += term_weight
    return float(total / weight - mesh_penalty)


def _build_part_records(
    scene: SceneGraph,
    per_part_quality: Mapping[str, Mapping[str, Any]],
    part_ious: Mapping[str, list[float]],
    width_ratios: Mapping[str, list[float]],
    height_ratios: Mapping[str, list[float]],
    reference_part_meshes: Mapping[str, trimesh.Trimesh] | None,
    sample_count: int,
    seed: int,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    prediction_meshes = build_scene_meshes(scene)
    for part_id, part in sorted(scene.parts.items()):
        ious = part_ious.get(part_id, [])
        record: dict[str, Any] = {
            "id": part_id,
            "semantic_type": part.semantic_type,
            "silhouette_iou_mean": _mean(ious),
            "silhouette_iou_min": min(ious) if ious else None,
            "width_ratio_mean": _mean(width_ratios.get(part_id, [])),
            "height_ratio_mean": _mean(height_ratios.get(part_id, [])),
            "mesh": dict(per_part_quality.get(part_id, {})),
            "chamfer_distance": None,
            "surface_coverage": None,
            "modifiable_parameters": list(part.modifiable_parameters),
        }
        if reference_part_meshes and part_id in reference_part_meshes:
            surface = surface_distance_metrics(
                reference_part_meshes[part_id],
                prediction_meshes[part_id],
                sample_count=max(512, sample_count // 2),
                seed=seed + 11,
            )
            if surface is not None:
                record["chamfer_distance"] = surface["chamfer_distance"]
                record["surface_distance_p95"] = surface["p95_distance"]
                record["surface_coverage"] = surface["coverage"]
        if (not record["mesh"].get("is_watertight", False)
                or record["mesh"].get("zero_volume_shells", 0) > 0):
            record["error_type"] = "mesh_quality"
        elif record["silhouette_iou_mean"] is not None and record["silhouette_iou_mean"] < 0.85:
            record["error_type"] = "silhouette_mismatch"
        elif (
            record["chamfer_distance"] is not None
            and record["width_ratio_mean"] is not None
            and abs(record["width_ratio_mean"] - 1.0) > 0.04
        ):
            record["error_type"] = "scale_mismatch"
        else:
            record["error_type"] = "none"
        records.append(record)
    records.sort(
        key=lambda item: (
            item["silhouette_iou_mean"]
            if item["silhouette_iou_mean"] is not None
            else 2.0
        )
    )
    for rank, record in enumerate(records, start=1):
        record["rank"] = rank
    return records


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.mean(values))


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    if denominator <= 1e-12:
        return None
    return float(numerator / denominator)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value
