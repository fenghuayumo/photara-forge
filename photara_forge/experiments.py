"""Held-out-view validation and camera-perturbation experiments.

Both experiments are deliberately view-only.  The held-out optimize command
does not pass 3D reference meshes to the controller or to any report
evaluation: held-out geometry must not leak into candidate selection, scoring,
or stopping.  The camera benchmark renders one fixed synthetic mug reference
and re-evaluates the same ground-truth mesh through deliberately wrong copies
of the calibrated cameras.
"""

from __future__ import annotations

import copy
import csv
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np

from photara_forge.agent.controller import ControllerConfig, GeometryAgentController
from photara_forge.datasets.fixtures import make_mug_scene, make_reference_cameras
from photara_forge.evaluator.report import METRIC_VERSION, evaluate_scene
from photara_forge.evaluator.visualize import write_rgb
from photara_forge.reference.bundle import LoadedViewData, ReferenceBundle
from photara_forge.reference.camera import Camera
from photara_forge.reference.view_split import ViewSplit, split_reference_views
from photara_forge.renderer.software import render_meshes
from photara_forge.scene.geometry import build_scene_meshes, compose_scene_mesh
from photara_forge.scene.graph import SceneGraph

# The optimize command is restricted to scenes whose parts can be rebuilt from
# scalar parameters.  Imported-mesh parts are evaluable but not parameterically
# repairable by the current controller and are therefore rejected.
SUPPORTED_PARAMETERIZED_SEMANTIC_TYPES = frozenset(
    {"radial_field_solid", "profile_sweep", "lathe", "torus_arc", "tube", "curve_sweep", "box", "cylinder", "sphere", "rounded_panel", "tapered_leg", "fluted_bottle", "lobed_solid"}
)

_METRIC_DIRECTIONS: dict[str, str] = {
    "silhouette_iou_mean": "higher_is_better",
    "silhouette_iou_min": "higher_is_better",
    "part_iou_mean": "higher_is_better",
    "part_iou_min": "higher_is_better",
    "surface_coverage": "higher_is_better",
    "voxel_iou": "higher_is_better",
    "mesh_all_watertight": "higher_is_better",
    "boundary_distance_p95": "lower_is_better",
    "boundary_distance_p95_norm": "lower_is_better",
    "boundary_distance_mean_norm": "lower_is_better",
    "depth_mae": "lower_is_better",
    "depth_rmse": "lower_is_better",
    "depth_p95": "lower_is_better",
    "depth_mae_normalized": "lower_is_better",
    "normal_angular_error": "lower_is_better",
    "normal_angular_error_p95": "lower_is_better",
    "chamfer_distance": "lower_is_better",
    "chamfer_squared": "lower_is_better",
    "surface_distance_p95": "lower_is_better",
    "mesh_non_manifold_edges": "lower_is_better",
    "mesh_degenerate_faces": "lower_is_better",
    # mesh_connected_components has no intrinsic direction: a scene with
    # multiple semantic parts may legitimately have multiple components, so no
    # expected component count exists to score against.
}

_KNOWN_RAW_METRICS: tuple[str, ...] = (
    "silhouette_iou_mean",
    "silhouette_iou_min",
    "part_iou_mean",
    "part_iou_min",
    "boundary_distance_p95",
    "boundary_distance_p95_norm",
    "boundary_distance_mean_norm",
    "depth_mae",
    "depth_rmse",
    "depth_p95",
    "depth_mae_normalized",
    "normal_angular_error",
    "normal_angular_error_p95",
    "chamfer_distance",
    "chamfer_squared",
    "surface_distance_p95",
    "surface_coverage",
    "voxel_iou",
    "mesh_non_manifold_edges",
    "mesh_degenerate_faces",
    "mesh_all_watertight",
    "mesh_connected_components",
)

CAMERA_IOU_DROP_THRESHOLD = 0.005
CAMERA_BOUNDARY_P95_NORM_INCREASE_THRESHOLD = 0.002

_METRIC_CONVENTIONS = {
    "improvement": (
        "positive means better; higher_is_better uses after-before, "
        "lower_is_better uses before-after"
    ),
    "missing_metrics": "null (never 0)",
    "generalization_gap": (
        "optimization silhouette_iou_mean minus held-out silhouette_iou_mean"
    ),
    "mesh_connected_components": (
        "raw delta only; no direction or improvement because multiple semantic "
        "parts may legitimately require multiple components"
    ),
}


# ---------------------------------------------------------------------------
# Shared validation and artifact helpers
# ---------------------------------------------------------------------------


def _require_int(name: str, value: Any, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _require_finite(name: str, value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def _validate_output_directory(out_dir: str | Path) -> Path:
    """Validate the output path without creating it."""

    path = Path(out_dir)
    if path.exists():
        if not path.is_dir():
            raise ValueError(f"output path exists and is not a directory: {path}")
        if any(path.iterdir()):
            raise ValueError(
                f"output directory must be empty to avoid stale history: {path}"
            )
    return path


def _prepare_output_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError(
            f"output directory must be empty to avoid stale history: {path}"
        )
    return path


def _assert_output_isolated(
    out_dir: Path, inputs: Iterable[tuple[str, str | Path]]
) -> None:
    """Refuse an output directory that is or contains an input file."""

    out_resolved = out_dir.resolve()
    for label, raw_path in inputs:
        input_resolved = Path(raw_path).resolve()
        if input_resolved == out_resolved or out_resolved in input_resolved.parents:
            raise ValueError(
                f"output directory {out_dir} would contain or replace input {label}: "
                f"{raw_path}"
            )


def _validate_initial_parameter_bounds(scene: SceneGraph) -> None:
    """Check current values of bounded modifiable parameters.

    ``SceneGraph.validate`` only checks that parameter keys are readable.  The
    optimizer assumes the initial scene already respects its declared bounds,
    so reject out-of-range scalars here before any output directory is created.
    """

    errors: list[str] = []
    for part in scene.parts.values():
        for key in part.modifiable_parameters:
            if key not in part.parameter_bounds:
                continue
            try:
                value = part.get_value(key)
            except (KeyError, TypeError, ValueError) as exc:
                errors.append(f"{part.id}.{key}: {exc}")
                continue
            if not math.isfinite(value):
                errors.append(f"{part.id}.{key}={value!r} must be finite")
                continue
            raw_bounds = part.parameter_bounds[key]
            try:
                low, high = (float(bound) for bound in raw_bounds)
            except (TypeError, ValueError):
                errors.append(
                    f"{part.id}.{key}: bounds {raw_bounds!r} are not numeric"
                )
                continue
            if not (math.isfinite(low) and math.isfinite(high)):
                errors.append(
                    f"{part.id}.{key}: bounds {raw_bounds!r} must be finite"
                )
                continue
            if not (low <= value <= high):
                errors.append(
                    f"{part.id}.{key}={value!r} is outside declared bounds "
                    f"[{low!r}, {high!r}]"
                )
    if errors:
        raise ValueError(
            "initial scene parameter bounds validation failed: "
            + "; ".join(errors)
        )


def _validate_parameterized_scene(scene: SceneGraph) -> None:
    if not scene.parts:
        raise ValueError("scene contains no parts")
    unsupported = sorted(
        {
            part.semantic_type
            for part in scene.parts.values()
            if part.semantic_type not in SUPPORTED_PARAMETERIZED_SEMANTIC_TYPES
        }
    )
    if unsupported:
        raise ValueError(
            "optimize supports parameterized scenes only; unsupported "
            f"semantic_type(s): {', '.join(unsupported)}"
        )
    errors = scene.validate()
    if errors:
        raise ValueError("scene validation failed: " + "; ".join(errors))
    _validate_initial_parameter_bounds(scene)
    try:
        build_scene_meshes(scene)
    except Exception as exc:
        raise ValueError(f"scene geometry could not be built: {exc}") from exc


def _validate_scene_reference_frame(
    scene: SceneGraph, bundle: ReferenceBundle
) -> None:
    """Require one shared Z-up frame; never rescale or reorient silently."""

    scene_units = str(scene.units).strip().casefold()
    reference_units = str(bundle.units).strip().casefold()
    if not scene_units or not reference_units:
        raise ValueError("scene and reference units must be non-empty")
    if scene_units != reference_units:
        raise ValueError(
            f"scene units {scene.units!r} do not match reference units "
            f"{bundle.units!r}; optimize does not rescale geometry"
        )

    scene_up = str(scene.up_axis).strip().lstrip("+").upper()
    if scene_up != "Z":
        raise ValueError(
            f"scene up_axis {scene.up_axis!r} does not match the required "
            "Z-up convention; optimize does not reorient geometry"
        )

    try:
        world_up = np.asarray(bundle.world_up, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "reference world_up must contain three finite numbers"
        ) from exc
    if world_up.shape != (3,) or not np.isfinite(world_up).all():
        raise ValueError("reference world_up must contain three finite numbers")
    norm = float(np.linalg.norm(world_up))
    if norm <= 0.0:
        raise ValueError("reference world_up must be non-zero")
    if not np.allclose(world_up / norm, (0.0, 0.0, 1.0), atol=1e-6):
        raise ValueError(
            f"reference world_up {world_up.tolist()} does not match the "
            "required Z-up convention [0, 0, 1]; optimize does not reorient "
            "geometry or cameras"
        )


def _view_only_evaluate(
    scene: SceneGraph,
    views: Mapping[str, LoadedViewData],
    *,
    camera_set_id: str,
    reference_source: str,
    surface_sample_count: int,
    capture: bool,
):
    """One evaluator configuration shared by all split reports.

    No 3D reference surface or part meshes are passed.  ``surface_sample_count``
    is carried for configuration parity even though view-only metrics do not
    use 3D surface sampling.
    """

    if not views:
        raise ValueError("cannot evaluate an empty view split")
    return evaluate_scene(
        scene,
        views,
        camera_set_id=camera_set_id,
        reference_surface_mesh=None,
        reference_part_meshes=None,
        include_voxel_iou=False,
        surface_sample_count=surface_sample_count,
        surface_seed=0,
        capture=capture,
        reference_source=reference_source,
    )


def _save_outcome(outcome, directory: Path, out_root: Path) -> dict[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    report_path = outcome.report.save(directory / "report.json")

    for view_name, render in outcome.renders.items():
        render_dir = directory / "renders" / view_name
        render_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(
            str(render_dir / "mask.png"), render.mask.astype(np.uint8) * 255
        )
        np.save(render_dir / "depth.npy", render.depth.astype(np.float32))
        np.save(render_dir / "normal.npy", render.normal.astype(np.float32))
        np.save(render_dir / "part_ids.npy", render.part_ids)

    for view_name, images in outcome.overlays.items():
        for kind, image in images.items():
            write_rgb(directory / "diagnostics" / view_name / f"{kind}.png", image)

    return {
        "report": _relative_path(report_path, out_root),
        "renders": _relative_path(directory / "renders", out_root),
        "diagnostics": _relative_path(directory / "diagnostics", out_root),
    }


def _save_scene_bundle(scene: SceneGraph, directory: Path, out_root: Path) -> dict[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    scene_path = scene.save(directory / "scene.json")
    meshes = build_scene_meshes(scene)
    for part_id, mesh in meshes.items():
        mesh.export(directory / f"{part_id}.obj")
        mesh.export(directory / f"{part_id}.ply")
    if len(meshes) > 1:
        compose_scene_mesh(scene).export(directory / "scene.obj")
    return {
        "scene": _relative_path(scene_path, out_root),
        "meshes": _relative_path(directory, out_root),
    }


def _relative_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _write_json(path: Path, value: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(value), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return path


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, str):
        return None
    if isinstance(value, (bool, int, float, np.bool_, np.integer, np.floating)):
        return float(value)
    return None


def _direction_aware_improvements(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    names = list(_KNOWN_RAW_METRICS)
    for source in (before, after):
        for name in source:
            if name not in names:
                names.append(name)

    improvements: dict[str, dict[str, Any]] = {}
    for name in names:
        raw_before = before.get(name)
        raw_after = after.get(name)
        direction = _METRIC_DIRECTIONS.get(name)
        entry: dict[str, Any] = {
            "direction": direction,
            "before": raw_before,
            "after": raw_after,
            "delta": None,
            "improvement": None,
            "relative_improvement": None,
        }
        before_value = _as_float(raw_before)
        after_value = _as_float(raw_after)
        if before_value is not None and after_value is not None:
            entry["delta"] = after_value - before_value
            if direction == "higher_is_better":
                entry["improvement"] = after_value - before_value
            elif direction == "lower_is_better":
                entry["improvement"] = before_value - after_value
            if (
                entry["improvement"] is not None
                and abs(before_value) > 1e-12
            ):
                entry["relative_improvement"] = (
                    entry["improvement"] / abs(before_value)
                )
        improvements[name] = entry
    return improvements


def _generalization_gap(experiment: Mapping[str, Any]) -> dict[str, Any]:
    optimization = experiment["results"]["optimization"]
    held_out = experiment["results"]["held_out"]
    before_opt = _as_float(optimization["metrics_before"].get("silhouette_iou_mean"))
    before_held = _as_float(held_out["metrics_before"].get("silhouette_iou_mean"))
    after_opt = _as_float(optimization["metrics_after"].get("silhouette_iou_mean"))
    after_held = _as_float(held_out["metrics_after"].get("silhouette_iou_mean"))

    def difference(left: float | None, right: float | None) -> float | None:
        if left is None or right is None:
            return None
        return left - right

    initial_gap = difference(before_opt, before_held)
    final_gap = difference(after_opt, after_held)
    gap_change = difference(final_gap, initial_gap)
    return {
        "metric": "silhouette_iou_mean",
        "formula": "optimization - held_out",
        "initial": initial_gap,
        "final": final_gap,
        "change": gap_change,
        "initial_optimization_iou": before_opt,
        "initial_held_out_iou": before_held,
        "final_optimization_iou": after_opt,
        "final_held_out_iou": after_held,
    }


# ---------------------------------------------------------------------------
# Held-out optimization experiment
# ---------------------------------------------------------------------------


def run_heldout_optimization(
    scene_path: str | Path,
    reference_path: str | Path,
    out_dir: str | Path,
    *,
    held_out_views: Sequence[str],
    iterations: int = 8,
    max_candidates: int = 6,
    target_score: float = 0.95,
    patience: int = 2,
    surface_samples: int = 2000,
) -> dict[str, Any]:
    """Optimize from optimization views only and report held-out generalization.

    The controller never receives held-out views, 3D reference meshes, or
    held-out diagnostics.  Held-out metrics are computed after the run and are
    reported for comparison only.
    """

    if isinstance(held_out_views, str):
        raise ValueError("held_out_views must be a sequence of view names")
    held_out_names = list(held_out_views)
    if not held_out_names:
        raise ValueError("at least one held-out view name is required")
    iterations = _require_int("iterations", iterations, minimum=0)
    max_candidates = _require_int("max_candidates", max_candidates, minimum=1)
    patience = _require_int("patience", patience, minimum=0)
    surface_samples = _require_int(
        "surface_samples", surface_samples, minimum=1
    )
    target_score = _require_finite("target_score", target_score)

    scene_path = Path(scene_path)
    reference_path = Path(reference_path)
    out_path = Path(out_dir)
    if not scene_path.is_file():
        raise FileNotFoundError(f"scene file not found: {scene_path}")
    if not reference_path.is_file():
        raise FileNotFoundError(f"reference bundle not found: {reference_path}")

    _validate_output_directory(out_path)
    _assert_output_isolated(
        out_path,
        [
            ("scene", scene_path),
            ("reference bundle", reference_path),
            ("reference root", reference_path.parent),
        ],
    )

    scene = SceneGraph.load(scene_path)
    _validate_parameterized_scene(scene)
    bundle = ReferenceBundle.load(reference_path)
    _validate_scene_reference_frame(scene, bundle)
    data = bundle.load_data(reference_path.parent)
    split: ViewSplit = split_reference_views(data, held_out_names)
    reference_source = str(
        bundle.metadata.get("fixture", bundle.metadata.get("source", "unknown"))
    )
    camera_set_id = str(bundle.metadata.get("camera_set_id", "eval_cameras"))

    config = ControllerConfig(
        max_iterations=iterations,
        max_candidates_per_iteration=max_candidates,
        target_score=target_score,
        patience=patience,
        surface_sample_count=surface_samples,
        capture=True,
    )

    _prepare_output_directory(out_path)

    # Only the optimization split and view-only metrics reach the controller.
    controller = GeometryAgentController(
        scene,
        split.optimization,
        run_dir=out_path,
        config=config,
        reference_source=reference_source,
    )
    controller_result = controller.run()

    # All four reports share exactly the same view-only evaluator settings.
    initial_optimization = _view_only_evaluate(
        scene,
        split.optimization,
        camera_set_id=camera_set_id,
        reference_source=reference_source,
        surface_sample_count=surface_samples,
        capture=True,
    )
    initial_held_out = _view_only_evaluate(
        scene,
        split.held_out,
        camera_set_id=camera_set_id,
        reference_source=reference_source,
        surface_sample_count=surface_samples,
        capture=True,
    )
    final_optimization = _view_only_evaluate(
        controller_result.best_scene,
        split.optimization,
        camera_set_id=camera_set_id,
        reference_source=reference_source,
        surface_sample_count=surface_samples,
        capture=True,
    )
    final_held_out = _view_only_evaluate(
        controller_result.best_scene,
        split.held_out,
        camera_set_id=camera_set_id,
        reference_source=reference_source,
        surface_sample_count=surface_samples,
        capture=True,
    )

    initial_scene_path = scene.save(out_path / "initial" / "scene.json")
    initial_artifacts = {
        "scene": _relative_path(initial_scene_path, out_path),
        "optimization": _save_outcome(
            initial_optimization, out_path / "initial" / "optimization", out_path
        ),
        "held_out": _save_outcome(
            initial_held_out, out_path / "initial" / "held_out", out_path
        ),
    }
    final_artifacts = {
        "scene": _save_scene_bundle(
            controller_result.best_scene, out_path / "final" / "scene", out_path
        ),
        "optimization": _save_outcome(
            final_optimization, out_path / "final" / "optimization", out_path
        ),
        "held_out": _save_outcome(
            final_held_out, out_path / "final" / "held_out", out_path
        ),
    }

    optimization_results = {
        "metrics_before": copy.deepcopy(initial_optimization.report.metrics),
        "metrics_after": copy.deepcopy(final_optimization.report.metrics),
        "improvements": _direction_aware_improvements(
            initial_optimization.report.metrics, final_optimization.report.metrics
        ),
        "initial_scene_version": initial_optimization.report.scene_version,
        "final_scene_version": final_optimization.report.scene_version,
        "initial_report": initial_artifacts["optimization"]["report"],
        "final_report": final_artifacts["optimization"]["report"],
    }
    held_out_results = {
        "metrics_before": copy.deepcopy(initial_held_out.report.metrics),
        "metrics_after": copy.deepcopy(final_held_out.report.metrics),
        "improvements": _direction_aware_improvements(
            initial_held_out.report.metrics, final_held_out.report.metrics
        ),
        "initial_scene_version": initial_held_out.report.scene_version,
        "final_scene_version": final_held_out.report.scene_version,
        "initial_report": initial_artifacts["held_out"]["report"],
        "final_report": final_artifacts["held_out"]["report"],
    }

    experiment: dict[str, Any] = {
        "experiment": "held_out_optimization",
        "out_dir": str(out_path),
        "scene": {
            "path": str(scene_path),
            "scene_id": scene.scene_id,
            "initial_version": scene.version_label,
            "supported_semantic_types": sorted(SUPPORTED_PARAMETERIZED_SEMANTIC_TYPES),
            "units": scene.units,
            "up_axis": scene.up_axis,
        },
        "reference": {
            "path": str(reference_path),
            "camera_set_id": camera_set_id,
            "reference_source": reference_source,
            "units": bundle.units,
            "world_up": list(bundle.world_up),
            # Fixed cameras captured per split so the report stays auditable
            # even if the source bundle is later changed.  These snapshots are
            # report metadata only and are never passed to the controller.
            "cameras": _split_camera_records(split),
        },
        "view_split": {
            "held_out_view_ids": split.held_out_names,
            "optimization_view_ids": split.optimization_names,
            "held_out_count": len(split.held_out),
            "optimization_count": len(split.optimization),
        },
        "configuration": {
            "iterations": iterations,
            "max_candidates": max_candidates,
            "target_score": target_score,
            "patience": patience,
            "surface_samples": surface_samples,
            "controller_config": asdict(config),
            "evaluator": {
                "mode": "view_only",
                "reference_surface_mesh": False,
                "reference_part_meshes": False,
                "include_voxel_iou": False,
                "capture": True,
                "surface_sample_count": surface_samples,
                "surface_seed": 0,
            },
        },
        "metric_version": str(
            initial_optimization.report.metadata.get("metric_version", METRIC_VERSION)
        ),
        "metric_conventions": dict(_METRIC_CONVENTIONS),
        "guards": {
            "held_out_used_for_selection": False,
            "held_out_used_for_scoring": False,
            "held_out_used_for_stopping": False,
            "reference_surface_mesh_used": False,
            "reference_part_meshes_used": False,
            "cameras_fixed": True,
        },
        "controller": {
            "input_view_ids": split.optimization_names,
            "score_scope": "optimization_only",
            "best_version": controller_result.best_version,
            "best_score": controller_result.best_score,
            "stop_reason": controller_result.stop_reason,
            "iterations_run": controller_result.iterations_run,
            "accepted_count": controller_result.accepted_count,
            "history": "history.json",
            "result": "controller_result.json",
        },
        "results": {
            "optimization": optimization_results,
            "held_out": held_out_results,
        },
        "artifacts": {
            "experiment": "experiment.json",
            "summary": "summary.md",
            "controller_history": "history.json",
            "controller_result": "controller_result.json",
            "initial": initial_artifacts,
            "final": final_artifacts,
        },
    }
    experiment["generalization_gap"] = _generalization_gap(experiment)
    experiment = _json_safe(experiment)

    _write_json(out_path / "experiment.json", experiment)
    (out_path / "summary.md").write_text(
        _heldout_summary_markdown(experiment), encoding="utf-8"
    )
    return experiment


def _heldout_summary_markdown(experiment: Mapping[str, Any]) -> str:
    optimization = experiment["results"]["optimization"]
    held_out = experiment["results"]["held_out"]
    before_opt = optimization["metrics_before"]
    after_opt = optimization["metrics_after"]
    before_held = held_out["metrics_before"]
    after_held = held_out["metrics_after"]
    gap = experiment["generalization_gap"]
    controller = experiment["controller"]

    lines = [
        "# Held-out View Validation",
        "",
        f"- Scene: `{experiment['scene']['scene_id']}` "
        f"(`{experiment['scene']['path']}`)",
        f"- Reference: `{experiment['reference']['path']}`",
        f"- Optimization views: {_format_names(experiment['view_split']['optimization_view_ids'])}",
        f"- Held-out views: {_format_names(experiment['view_split']['held_out_view_ids'])}",
        f"- Metric version: `{experiment['metric_version']}`",
        f"- Controller: stop=`{controller['stop_reason']}`, "
        f"accepted={controller['accepted_count']}, "
        f"iterations={controller['iterations_run']}, "
        f"best version=`{controller['best_version']}`",
        "",
        "Held-out views were not used for candidate selection, scoring, or "
        "stopping. No 3D reference surface or part meshes were passed to the "
        "controller or any report evaluator; all four reports are view-only.",
        "",
        "## View-only metrics",
        "",
        "| metric | opt initial | opt final | opt improvement | "
        "held-out initial | held-out final | held-out improvement |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    summary_metrics = (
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
    )
    for metric in summary_metrics:
        opt_improvement = optimization["improvements"].get(metric, {})
        held_improvement = held_out["improvements"].get(metric, {})
        lines.append(
            "| {metric} | {b_opt} | {a_opt} | {i_opt} | {b_held} | {a_held} | {i_held} |".format(
                metric=metric,
                b_opt=_format_value(before_opt.get(metric)),
                a_opt=_format_value(after_opt.get(metric)),
                i_opt=_format_improvement(opt_improvement.get("improvement")),
                b_held=_format_value(before_held.get(metric)),
                a_held=_format_value(after_held.get(metric)),
                i_held=_format_improvement(held_improvement.get("improvement")),
            )
        )

    lines.extend(
        [
            "",
            "## Generalization gap",
            "",
            f"- Definition: `{gap['formula']}` on `{gap['metric']}` "
            "(positive means the optimization split scores higher)",
            f"- Initial gap: {_format_signed(gap['initial'])}",
            f"- Final gap: {_format_signed(gap['final'])}",
            f"- Gap change: {_format_signed(gap['change'])}",
            "",
            "A larger final gap indicates improved optimization-view fit without "
            "a matching held-out improvement. This is a diagnostic, not proof of "
            "generalization or a claim about LLM baselines.",
            "",
            "## Configuration",
            "",
            f"- iterations: {experiment['configuration']['iterations']}",
            f"- max candidates: {experiment['configuration']['max_candidates']}",
            f"- target score: {experiment['configuration']['target_score']}",
            f"- patience: {experiment['configuration']['patience']}",
            f"- surface samples (recorded, unused by view-only metrics): "
            f"{experiment['configuration']['surface_samples']}",
            "- cameras: fixed reference cameras; never optimized",
            "",
            "## Reports",
            "",
            f"- Initial optimization: `{optimization['initial_report']}`",
            f"- Initial held-out: `{held_out['initial_report']}`",
            f"- Final optimization: `{optimization['final_report']}`",
            f"- Final held-out: `{held_out['final_report']}`",
            f"- Final scene: `{experiment['artifacts']['final']['scene']['scene']}`",
            f"- Controller history: `{experiment['artifacts']['controller_history']}`",
            "",
        ]
    )
    return "\n".join(lines)


def _format_names(names: Sequence[str]) -> str:
    return ", ".join(f"`{name}`" for name in names) if names else "(none)"


def _format_value(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _format_improvement(value: Any) -> str:
    numeric = _as_float(value)
    if numeric is None:
        return "null"
    return f"{numeric:+.6g}"


def _format_signed(value: Any) -> str:
    numeric = _as_float(value)
    if numeric is None:
        return "null"
    return f"{numeric:+.6g}"


# ---------------------------------------------------------------------------
# Camera perturbation benchmark
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CameraPerturbation:
    case_id: str
    kind: str
    description: str
    focal_scale: float = 1.0
    translation_world: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_degrees: float = 0.0
    rotation_axis: str = "y"

    def to_dict(self) -> dict[str, Any]:
        return {
            "case": self.case_id,
            "kind": self.kind,
            "description": self.description,
            "focal_scale": self.focal_scale,
            "translation_world_m": list(self.translation_world),
            "rotation_degrees": self.rotation_degrees,
            "rotation_axis": self.rotation_axis,
        }


def camera_perturbation_cases() -> list[CameraPerturbation]:
    """Fixed, deterministic perturbation set applied to every camera."""

    return [
        CameraPerturbation(
            case_id="calibrated_baseline",
            kind="baseline",
            description="Calibrated reference cameras; no perturbation.",
        ),
        CameraPerturbation(
            case_id="focal_scale_plus_10pct",
            kind="intrinsics",
            description="fx and fy scaled by +10%; principal point unchanged.",
            focal_scale=1.10,
        ),
        CameraPerturbation(
            case_id="focal_scale_minus_10pct",
            kind="intrinsics",
            description="fx and fy scaled by -10%; principal point unchanged.",
            focal_scale=0.90,
        ),
        CameraPerturbation(
            case_id="translation_x_plus_15mm",
            kind="translation",
            description="Camera centre moved +15 mm along world X.",
            translation_world=(0.015, 0.0, 0.0),
        ),
        CameraPerturbation(
            case_id="translation_x_minus_15mm",
            kind="translation",
            description="Camera centre moved -15 mm along world X.",
            translation_world=(-0.015, 0.0, 0.0),
        ),
        CameraPerturbation(
            case_id="rotation_y_plus_4deg",
            kind="rotation",
            description="Camera rotated +4 degrees about its local Y axis in place.",
            rotation_degrees=4.0,
            rotation_axis="y",
        ),
        CameraPerturbation(
            case_id="rotation_y_minus_4deg",
            kind="rotation",
            description="Camera rotated -4 degrees about its local Y axis in place.",
            rotation_degrees=-4.0,
            rotation_axis="y",
        ),
    ]


def perturb_camera(
    camera: Camera,
    *,
    focal_scale: float = 1.0,
    translation_world: Sequence[float] = (0.0, 0.0, 0.0),
    rotation_degrees: float = 0.0,
    rotation_axis: str = "y",
) -> Camera:
    """Return a perturbed deep copy of ``camera``; never mutates the input."""

    focal_scale = _require_finite("focal_scale", focal_scale)
    if focal_scale <= 0:
        raise ValueError("focal_scale must be positive")
    rotation_degrees = _require_finite("rotation_degrees", rotation_degrees)
    if rotation_axis not in {"x", "y", "z"}:
        raise ValueError("rotation_axis must be 'x', 'y', or 'z'")
    offset = np.asarray(translation_world, dtype=np.float64).reshape(-1)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("translation_world must contain three finite numbers")

    rotation = np.array(camera.rotation, dtype=np.float64, copy=True)
    translation = np.array(camera.translation, dtype=np.float64, copy=True)
    if abs(rotation_degrees) > 1e-15:
        delta = _axis_rotation_matrix(rotation_axis, rotation_degrees)
        # Rotate about the camera centre: camera-space rotation left-multiplies
        # both R and t and leaves the world-space position unchanged.
        rotation = delta @ rotation
        translation = delta @ translation
    if np.any(np.abs(offset) > 0.0):
        translation = translation - rotation @ offset

    metadata = dict(camera.metadata)
    metadata["benchmark_perturbation"] = {
        "focal_scale": focal_scale,
        "translation_world_m": offset.tolist(),
        "rotation_degrees": rotation_degrees,
        "rotation_axis": rotation_axis,
    }
    return replace(
        camera,
        fx=float(camera.fx * focal_scale),
        fy=float(camera.fy * focal_scale),
        rotation=rotation,
        translation=translation,
        metadata=metadata,
    )


def _axis_rotation_matrix(axis: str, degrees: float) -> np.ndarray:
    angle = math.radians(degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    if axis == "x":
        return np.array(
            [[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]]
        )
    if axis == "y":
        return np.array(
            [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]]
        )
    return np.array(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]]
    )


def _build_camera_benchmark_reference(
    resolution: int,
) -> tuple[SceneGraph, dict[str, Camera], dict[str, LoadedViewData]]:
    scene = make_mug_scene(scene_id="camera_benchmark_mug")
    cameras = make_reference_cameras(resolution, resolution)
    meshes = build_scene_meshes(scene)
    views: dict[str, LoadedViewData] = {}
    for name, camera in cameras.items():
        render = render_meshes(meshes, camera)
        views[name] = LoadedViewData(
            camera=camera,
            mask=render.mask.copy(),
            depth=render.depth.copy(),
            normal=render.normal.copy(),
            part_masks={
                part_id: mask.copy() for part_id, mask in render.part_masks.items()
            },
            source="synthetic",
        )
    return scene, cameras, views


def _camera_matrix_record(camera: Camera) -> dict[str, Any]:
    """Serialize a camera plus explicit K and world-to-camera matrices."""

    record = camera.to_dict()
    extrinsics = np.eye(4, dtype=np.float64)
    extrinsics[:3, :3] = camera.rotation
    extrinsics[:3, 3] = camera.translation
    intrinsics = camera.intrinsics.tolist()
    record["K"] = intrinsics
    record["intrinsics"] = copy.deepcopy(intrinsics)  # backwards-compatible alias
    record["world_to_camera"] = extrinsics.tolist()
    return record


def _split_camera_records(split: ViewSplit) -> dict[str, list[dict[str, Any]]]:
    """Self-contained, per-split camera snapshots for audit metadata."""

    return {
        "optimization": [
            _camera_matrix_record(copy.deepcopy(view.camera))
            for view in split.optimization.values()
        ],
        "held_out": [
            _camera_matrix_record(copy.deepcopy(view.camera))
            for view in split.held_out.values()
        ],
    }


def _apply_case_to_views(
    reference_views: Mapping[str, LoadedViewData],
    perturbation: CameraPerturbation,
) -> dict[str, LoadedViewData]:
    """Deep-copy each view and install a perturbed copy of its camera."""

    perturbed: dict[str, LoadedViewData] = {}
    for name, view in reference_views.items():
        camera = perturb_camera(
            view.camera,
            focal_scale=perturbation.focal_scale,
            translation_world=perturbation.translation_world,
            rotation_degrees=perturbation.rotation_degrees,
            rotation_axis=perturbation.rotation_axis,
        )
        copied = copy.deepcopy(view)
        copied.camera = camera
        perturbed[name] = copied
    return perturbed


def _benchmark_comparison(
    baseline_metrics: Mapping[str, Any], metrics: Mapping[str, Any]
) -> dict[str, float | None]:
    baseline_iou = _as_float(baseline_metrics.get("silhouette_iou_mean"))
    case_iou = _as_float(metrics.get("silhouette_iou_mean"))

    def increase(metric: str) -> float | None:
        before = _as_float(baseline_metrics.get(metric))
        after = _as_float(metrics.get(metric))
        if before is None or after is None:
            return None
        return after - before

    return {
        "silhouette_iou_drop": (
            None
            if baseline_iou is None or case_iou is None
            else baseline_iou - case_iou
        ),
        "boundary_distance_p95_norm_increase": increase(
            "boundary_distance_p95_norm"
        ),
        "boundary_distance_mean_norm_increase": increase(
            "boundary_distance_mean_norm"
        ),
        "depth_mae_normalized_increase": increase("depth_mae_normalized"),
        "normal_angular_error_increase": increase("normal_angular_error"),
    }


def run_camera_benchmark(
    out_dir: str | Path,
    *,
    resolution: int,
    surface_sample_count: int = 1200,
) -> dict[str, Any]:
    """Run a deterministic camera-perturbation sensitivity benchmark.

    The reference is a rendered synthetic mug.  Predictions use the exact same
    ground-truth mesh, but each case evaluates deep copies of the views with
    wrong focal lengths or wrong extrinsics.  No Blender process is used.
    """

    resolution = _require_int("resolution", resolution, minimum=1)
    surface_sample_count = _require_int(
        "surface_sample_count", surface_sample_count, minimum=1
    )
    out_path = Path(out_dir)
    _validate_output_directory(out_path)

    scene, _cameras, reference_views = _build_camera_benchmark_reference(resolution)
    cases = camera_perturbation_cases()
    if not cases or cases[0].kind != "baseline":
        raise AssertionError("camera benchmark must start with a calibrated baseline")

    records: list[dict[str, Any]] = []
    for case in cases:
        case_views = _apply_case_to_views(reference_views, case)
        outcome = _view_only_evaluate(
            scene,
            case_views,
            camera_set_id=f"camera_benchmark_{case.case_id}",
            reference_source="synthetic",
            surface_sample_count=surface_sample_count,
            capture=False,
        )
        cameras = [
            _camera_matrix_record(copy.deepcopy(view.camera))
            for view in case_views.values()
        ]
        records.append(
            {
                "case": case.case_id,
                "kind": case.kind,
                "description": case.description,
                "is_baseline": case.kind == "baseline",
                "perturbation": case.to_dict(),
                "metrics": copy.deepcopy(outcome.report.metrics),
                "per_view": copy.deepcopy(outcome.report.per_view),
                "cameras": cameras,
                "scene_version": outcome.report.scene_version,
                "metric_version": str(
                    outcome.report.metadata.get("metric_version", METRIC_VERSION)
                ),
            }
        )

    baseline_record = records[0]
    baseline_metrics = baseline_record["metrics"]
    for index, record in enumerate(records):
        comparison = _benchmark_comparison(baseline_metrics, record["metrics"])
        iou_drop = comparison["silhouette_iou_drop"]
        boundary_increase = comparison["boundary_distance_p95_norm_increase"]
        iou_met = (
            iou_drop is not None and iou_drop >= CAMERA_IOU_DROP_THRESHOLD
        )
        boundary_met = (
            boundary_increase is not None
            and boundary_increase >= CAMERA_BOUNDARY_P95_NORM_INCREASE_THRESHOLD
        )
        is_baseline = index == 0
        record["baseline_comparison"] = comparison
        record["detection"] = {
            "silhouette_iou_drop_threshold": CAMERA_IOU_DROP_THRESHOLD,
            "boundary_distance_p95_norm_increase_threshold": (
                CAMERA_BOUNDARY_P95_NORM_INCREASE_THRESHOLD
            ),
            "silhouette_iou_threshold_met": bool(iou_met),
            "boundary_threshold_met": bool(boundary_met),
            "rule": (
                "detected if silhouette_iou_drop >= "
                f"{CAMERA_IOU_DROP_THRESHOLD} OR "
                "boundary_distance_p95_norm_increase >= "
                f"{CAMERA_BOUNDARY_P95_NORM_INCREASE_THRESHOLD}"
            ),
        }
        record["detected"] = bool((iou_met or boundary_met) and not is_baseline)

    perturbation_records = [record for record in records if not record["is_baseline"]]
    detected_count = sum(1 for record in perturbation_records if record["detected"])
    metric_version = baseline_record["metric_version"]

    result: dict[str, Any] = {
        "benchmark": "camera_perturbation",
        "metric_version": metric_version,
        "settings": {
            "resolution": resolution,
            "view_ids": list(reference_views),
            "camera_set_id": "synthetic_mug_cameras_v1",
            "reference_scene_id": scene.scene_id,
            "reference_source": "synthetic",
            "renderer": "software-zbuffer",
            "coordinate_convention": "opencv-x-right-y-down-z-forward",
            "depth_definition": "camera_z",
            "blender_required": False,
            "ground_truth_mesh_shared": True,
            "surface_sample_count": surface_sample_count,
            "surface_metrics_used": False,
            "baseline_cameras": [
                _camera_matrix_record(copy.deepcopy(view.camera))
                for view in reference_views.values()
            ],
        },
        "detection_threshold": {
            "silhouette_iou_drop": CAMERA_IOU_DROP_THRESHOLD,
            "boundary_distance_p95_norm_increase": (
                CAMERA_BOUNDARY_P95_NORM_INCREASE_THRESHOLD
            ),
            "rule": (
                "detected if silhouette IoU drops by at least "
                f"{CAMERA_IOU_DROP_THRESHOLD} OR normalized boundary p95 "
                "increases by at least "
                f"{CAMERA_BOUNDARY_P95_NORM_INCREASE_THRESHOLD} of the image diagonal"
            ),
            "rationale": (
                "Thresholds are above the deterministic renderer's numerical "
                "noise floor (a calibrated baseline is exact) and small enough "
                "to flag sub-pixel boundary drift."
            ),
        },
        "baseline": {
            "case": baseline_record["case"],
            "metrics": copy.deepcopy(baseline_metrics),
            "per_view": copy.deepcopy(baseline_record["per_view"]),
            "cameras": copy.deepcopy(baseline_record["cameras"]),
            "silhouette_iou_mean": baseline_metrics.get("silhouette_iou_mean"),
        },
        "detected_perturbation_cases": detected_count,
        "total_perturbation_cases": len(perturbation_records),
        "all_perturbations_detected": (
            detected_count == len(perturbation_records)
            and bool(perturbation_records)
        ),
        "cases": records,
        "limitations": [
            "Synthetic mug fixture with deliberately wrong camera intrinsics/"
            "extrinsics; not a real-image or real-sensor calibration study.",
            "Metrics are view-only 2D/2.5D metrics on the same ground-truth "
            "mesh; no 3D reference meshes are used.",
            "This is a camera-perturbation sensitivity benchmark, not an LLM "
            "Baseline A/B/C experiment; no LLM-baseline claims are made.",
            "Blender is not used; rendering uses the deterministic software "
            "z-buffer renderer.",
        ],
    }

    _prepare_output_directory(out_path)
    _write_json(out_path / "camera_benchmark.json", result)
    _write_camera_benchmark_csv(out_path / "camera_benchmark.csv", result)
    (out_path / "summary.md").write_text(
        _camera_benchmark_summary_markdown(result), encoding="utf-8"
    )
    return _json_safe(result)


def _write_camera_benchmark_csv(path: Path, result: Mapping[str, Any]) -> None:
    fieldnames = [
        "case",
        "kind",
        "is_baseline",
        "detected",
        "resolution",
        "metric_version",
        "iou_drop_threshold",
        "boundary_p95_norm_increase_threshold",
        "silhouette_iou_threshold_met",
        "boundary_threshold_met",
        "silhouette_iou_mean",
        "silhouette_iou_drop",
        "silhouette_iou_min",
        "boundary_distance_p95_norm",
        "boundary_distance_p95_norm_increase",
        "boundary_distance_mean_norm",
        "boundary_distance_mean_norm_increase",
        "depth_mae_normalized",
        "depth_mae_normalized_increase",
        "normal_angular_error",
        "normal_angular_error_increase",
        "focal_scale",
        "translation_x_m",
        "translation_y_m",
        "translation_z_m",
        "rotation_degrees",
        "rotation_axis",
        "cameras_json",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fieldnames, lineterminator="\n"
        )
        writer.writeheader()
        for record in result["cases"]:
            metrics = record["metrics"]
            comparison = record["baseline_comparison"]
            perturbation = record["perturbation"]
            detection = record["detection"]
            translation = perturbation["translation_world_m"]
            writer.writerow(
                {
                    "case": record["case"],
                    "kind": record["kind"],
                    "is_baseline": record["is_baseline"],
                    "detected": record["detected"],
                    "resolution": result["settings"]["resolution"],
                    "metric_version": result["metric_version"],
                    "iou_drop_threshold": detection[
                        "silhouette_iou_drop_threshold"
                    ],
                    "boundary_p95_norm_increase_threshold": detection[
                        "boundary_distance_p95_norm_increase_threshold"
                    ],
                    "silhouette_iou_threshold_met": detection[
                        "silhouette_iou_threshold_met"
                    ],
                    "boundary_threshold_met": detection[
                        "boundary_threshold_met"
                    ],
                    "silhouette_iou_mean": metrics.get("silhouette_iou_mean"),
                    "silhouette_iou_drop": comparison["silhouette_iou_drop"],
                    "silhouette_iou_min": metrics.get("silhouette_iou_min"),
                    "boundary_distance_p95_norm": metrics.get(
                        "boundary_distance_p95_norm"
                    ),
                    "boundary_distance_p95_norm_increase": comparison[
                        "boundary_distance_p95_norm_increase"
                    ],
                    "boundary_distance_mean_norm": metrics.get(
                        "boundary_distance_mean_norm"
                    ),
                    "boundary_distance_mean_norm_increase": comparison[
                        "boundary_distance_mean_norm_increase"
                    ],
                    "depth_mae_normalized": metrics.get("depth_mae_normalized"),
                    "depth_mae_normalized_increase": comparison[
                        "depth_mae_normalized_increase"
                    ],
                    "normal_angular_error": metrics.get("normal_angular_error"),
                    "normal_angular_error_increase": comparison[
                        "normal_angular_error_increase"
                    ],
                    "focal_scale": perturbation["focal_scale"],
                    "translation_x_m": translation[0],
                    "translation_y_m": translation[1],
                    "translation_z_m": translation[2],
                    "rotation_degrees": perturbation["rotation_degrees"],
                    "rotation_axis": perturbation["rotation_axis"],
                    "cameras_json": json.dumps(
                        record["cameras"], separators=(",", ":"), sort_keys=True
                    ),
                }
            )


def _camera_benchmark_summary_markdown(result: Mapping[str, Any]) -> str:
    settings = result["settings"]
    threshold = result["detection_threshold"]
    baseline = result["baseline"]
    lines = [
        "# Camera Perturbation Benchmark",
        "",
        "A fixed synthetic mug reference is rendered with calibrated cameras. "
        "Each case then re-evaluates the **same ground-truth mesh** through deep "
        "copies of the views with wrong intrinsics or extrinsics. Blender is not "
        "used.",
        "",
        f"- Resolution: {settings['resolution']} x {settings['resolution']}",
        f"- Views: {_format_names(settings['view_ids'])}",
        f"- Renderer: `{settings['renderer']}`",
        f"- Metric version: `{result['metric_version']}`",
        f"- Baselines IoU mean: {_format_value(baseline['silhouette_iou_mean'])}",
        "",
        "## Detection threshold",
        "",
        f"- Silhouette IoU drop >= {threshold['silhouette_iou_drop']}",
        "- OR normalized boundary p95 increase >= "
        f"{threshold['boundary_distance_p95_norm_increase']} of the image diagonal",
        "",
        f"Detected perturbation cases: "
        f"**{result['detected_perturbation_cases']} / "
        f"{result['total_perturbation_cases']}**",
        "",
        "## Cases",
        "",
        "| case | kind | IoU | IoU drop | boundary p95 norm | boundary increase | detected |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for record in result["cases"]:
        metrics = record["metrics"]
        comparison = record["baseline_comparison"]
        lines.append(
            "| {case} | {kind} | {iou} | {drop} | {boundary} | {increase} | {detected} |".format(
                case=record["case"],
                kind=record["kind"],
                iou=_format_value(metrics.get("silhouette_iou_mean")),
                drop=_format_improvement(comparison["silhouette_iou_drop"]),
                boundary=_format_value(metrics.get("boundary_distance_p95_norm")),
                increase=_format_improvement(
                    comparison["boundary_distance_p95_norm_increase"]
                ),
                detected="yes" if record["detected"] else "no",
            )
        )
    lines.extend(
        [
            "",
            "Raw 2D/2.5D metrics, baseline deltas, per-view statistics, actual "
            "camera intrinsics/extrinsics, and perturbation settings are stored "
            "in `camera_benchmark.json`; `camera_benchmark.csv` contains one row "
            "per case.",
            "",
            "## Scope",
            "",
            "- This is a camera-perturbation sensitivity benchmark, **not** an LLM "
            "Baseline A/B/C experiment. No LLM-baseline claims are made.",
            "- The reference and prediction share one synthetic ground-truth mesh; "
            "no 3D reference mesh is used for evaluation.",
            "- Original reference cameras and views are deep-copied for every "
            "case and remain unchanged.",
            "",
        ]
    )
    return "\n".join(lines)
