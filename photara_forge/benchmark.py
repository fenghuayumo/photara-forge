"""Metric-sensitivity benchmark over controlled geometry perturbations."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from photara_forge.datasets.fixtures import (
    create_reference_bundle,
    load_reference_bundle,
    make_mug_scene,
    make_reference_cameras,
)
from photara_forge.evaluator.report import evaluate_scene, score_report
from photara_forge.scene.graph import SceneGraph


def run_sensitivity_benchmark(
    out_dir: str | Path,
    *,
    resolution: int = 96,
    surface_sample_count: int = 1200,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ground_truth = make_mug_scene(scene_id="benchmark_mug")
    cameras = make_reference_cameras(resolution, resolution)
    reference_dir = out_dir / "reference"
    if not (reference_dir / "bundle.json").exists():
        create_reference_bundle(ground_truth, cameras, reference_dir)
    bundle, data, surface, part_meshes = load_reference_bundle(
        reference_dir / "bundle.json"
    )

    def evaluate(scene: SceneGraph):
        return evaluate_scene(
            scene,
            data,
            camera_set_id=str(bundle.metadata.get("camera_set_id", "benchmark")),
            reference_surface_mesh=surface,
            reference_part_meshes=part_meshes,
            surface_sample_count=surface_sample_count,
            capture=False,
            reference_source="synthetic",
        ).report

    baseline = evaluate(ground_truth)
    cases = [
        ("body_radius_plus_8pct", "body", "outer_radius", 0.045 * 1.08),
        ("body_radius_minus_8pct", "body", "outer_radius", 0.045 * 0.92),
        ("body_height_plus_8pct", "body", "height", 0.10 * 1.08),
        ("body_height_minus_8pct", "body", "height", 0.10 * 0.92),
        ("handle_major_plus_20pct", "handle", "major_radius", 0.035 * 1.20),
        ("handle_major_minus_20pct", "handle", "major_radius", 0.035 * 0.80),
        ("handle_z_plus_10mm", "handle", "transform.position.z", 0.065),
        ("handle_z_minus_10mm", "handle", "transform.position.z", 0.045),
        ("handle_minor_plus_30pct", "handle", "minor_radius", 0.0065 * 1.30),
    ]
    rows = []
    for name, part_id, key, value in cases:
        scene = ground_truth.clone()
        scene.set_parameter(part_id, key, value)
        report = evaluate(scene)
        iou_drop = baseline.metrics["silhouette_iou_mean"] - report.metrics[
            "silhouette_iou_mean"
        ]
        chamfer_increase = report.metrics["chamfer_distance"] - baseline.metrics[
            "chamfer_distance"
        ]
        detected = iou_drop > 0.002 or chamfer_increase > 1e-5
        rows.append(
            {
                "case": name,
                "part": part_id,
                "parameter": key,
                "value": float(value),
                "silhouette_iou": report.metrics["silhouette_iou_mean"],
                "iou_drop": float(iou_drop),
                "chamfer_distance": report.metrics["chamfer_distance"],
                "chamfer_increase": float(chamfer_increase),
                "score": score_report(report),
                "detected": bool(detected),
            }
        )
    result = {
        "baseline": {
            "score": score_report(baseline),
            "silhouette_iou": baseline.metrics["silhouette_iou_mean"],
            "chamfer_distance": baseline.metrics["chamfer_distance"],
        },
        "detected_cases": sum(1 for row in rows if row["detected"]),
        "total_cases": len(rows),
        "cases": rows,
        "settings": {
            "resolution": resolution,
            "surface_sample_count": surface_sample_count,
            "metric_version": baseline.metadata.get("metric_version"),
        },
    }
    (out_dir / "benchmark.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    with (out_dir / "benchmark.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return result
