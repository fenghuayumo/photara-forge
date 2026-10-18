"""Turn metric tables into component/view-level diagnoses."""

from __future__ import annotations

from typing import Any

from photara_forge.evaluator.report import EvaluationReport


def localize_geometry_errors(report: EvaluationReport) -> dict[str, Any]:
    worst_view = None
    if report.per_view:
        worst_view = min(
            report.per_view,
            key=lambda view: (
                view.get("silhouette_iou")
                if view.get("silhouette_iou") is not None
                else -1.0
            ),
        )

    ranked_parts = [
        part for part in report.parts if part.get("silhouette_iou_mean") is not None
    ]
    worst_part = (
        min(ranked_parts, key=lambda part: part["silhouette_iou_mean"])
        if ranked_parts
        else None
    )

    error_types: list[str] = []
    metrics = report.metrics
    if metrics.get("silhouette_iou_mean") is not None and metrics["silhouette_iou_mean"] < 0.9:
        error_types.append("silhouette_mismatch")
    if metrics.get("depth_mae_normalized") is not None and metrics["depth_mae_normalized"] > 0.02:
        error_types.append("depth_mismatch")
    if (
        metrics.get("normal_angular_error") is not None
        and metrics["normal_angular_error"] > 15.0
    ):
        error_types.append("normal_mismatch")
    if metrics.get("chamfer_distance") is not None and metrics.get("surface_coverage") is not None:
        if metrics["surface_coverage"] < 0.9:
            error_types.append("surface_mismatch")
    if not metrics.get("mesh_all_watertight", False):
        error_types.append("mesh_quality")
    for part in report.parts:
        part_error = part.get("error_type")
        if part_error and part_error != "none" and part_error not in error_types:
            error_types.append(part_error)
    if not error_types:
        error_types.append("no_major_error")

    top_regions = sorted(
        report.error_regions,
        key=lambda region: region.get("area_fraction", 0.0),
        reverse=True,
    )[:5]
    return {
        "primary_view": worst_view.get("view") if worst_view else None,
        "primary_part": worst_part.get("id") if worst_part else None,
        "primary_error_types": error_types,
        "top_error_regions": top_regions,
        "summary": _summary(report, worst_view, worst_part, error_types),
    }


def _summary(
    report: EvaluationReport,
    worst_view: dict | None,
    worst_part: dict | None,
    error_types: list[str],
) -> str:
    pieces = []
    if report.metrics.get("silhouette_iou_mean") is not None:
        pieces.append(f"silhouette IoU={report.metrics['silhouette_iou_mean']:.3f}")
    if worst_view:
        pieces.append(f"worst view={worst_view['view']}")
    if worst_part:
        pieces.append(
            f"worst part={worst_part['id']} "
            f"(IoU={worst_part['silhouette_iou_mean']:.3f})"
        )
    pieces.append("errors=" + ",".join(error_types))
    return "; ".join(pieces)
