"""Validate Blender render passes against a reference bundle."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np

from photara_forge.evaluator.boundary_distance import boundary_metrics
from photara_forge.evaluator.depth_normal import depth_metrics, normal_metrics
from photara_forge.evaluator.silhouette import mask_metrics
from photara_forge.evaluator.visualize import (
    boundary_heatmap,
    depth_residual_heatmap,
    mask_overlay,
    normal_error_heatmap,
    write_rgb,
)
from photara_forge.reference.bundle import LoadedViewData


def validate_blender_renders(
    blender_out: str | Path,
    reference: Mapping[str, LoadedViewData],
    out_dir: str | Path,
) -> dict[str, Any]:
    """Compare Blender silhouette/depth/normal passes with reference views."""

    blender_out = Path(blender_out)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_view: list[dict[str, Any]] = []
    sil_iou = []
    depth_mae = []
    normal_mean = []
    normal_p95 = []

    for view_name, view in reference.items():
        silhouette_path = blender_out / "silhouette" / f"{view_name}.png"
        depth_path = blender_out / "passes" / view_name / "depth.exr"
        normal_path = blender_out / "passes" / view_name / "normal.exr"
        for required in (silhouette_path, depth_path, normal_path):
            if not required.exists():
                raise FileNotFoundError(f"missing Blender output: {required}")

        mask = _load_silhouette(silhouette_path)
        depth = _load_exr_channel(depth_path, "R")
        depth = np.where(depth < 1.0e6, depth, np.inf).astype(np.float32)
        world_normal = np.stack(
            [_load_exr_channel(normal_path, channel) for channel in ("R", "G", "B")],
            axis=2,
        ).astype(np.float32)
        normal, convention = _select_normal_convention(
            world_normal, view.camera.rotation, view.normal, view.mask
        )

        mask_record = mask_metrics(view.mask, mask)
        boundary = boundary_metrics(view.mask, mask)
        depth_record = (
            depth_metrics(view.depth, depth, view.mask) if view.depth is not None else None
        )
        normal_record = (
            normal_metrics(view.normal, normal, view.mask)
            if view.normal is not None
            else None
        )
        if mask_record["iou"] is not None:
            sil_iou.append(mask_record["iou"])
        if depth_record is not None:
            depth_mae.append(depth_record["mae"])
        if normal_record is not None:
            normal_mean.append(normal_record["mean_degrees"])
            normal_p95.append(normal_record["p95_degrees"])

        view_record = {
            "view": view_name,
            "silhouette_iou": mask_record["iou"],
            "mask": mask_record,
            "boundary": boundary.to_dict() if boundary else None,
            "depth": depth_record,
            "normal": normal_record,
            "normal_convention": convention,
            "artifacts": _save_view_diagnostics(
                out_dir, view_name, view, mask, depth, normal
            ),
        }
        per_view.append(view_record)

    metrics = {
        "silhouette_iou_mean": _mean(sil_iou),
        "silhouette_iou_min": min(sil_iou) if sil_iou else None,
        "depth_mae_mean": _mean(depth_mae),
        "normal_angular_error_mean": _mean(normal_mean),
        "normal_angular_error_p95_mean": _mean(normal_p95),
    }
    passed = (
        metrics["silhouette_iou_mean"] is not None
        and metrics["silhouette_iou_mean"] >= 0.90
        and (metrics["depth_mae_mean"] is None or metrics["depth_mae_mean"] <= 0.01)
        and (
            metrics["normal_angular_error_mean"] is None
            or metrics["normal_angular_error_mean"] <= 15.0
        )
    )
    result = {
        "status": "passed" if passed else "failed",
        "blender_output": str(blender_out),
        "metrics": metrics,
        "per_view": per_view,
        "thresholds": {
            "silhouette_iou_mean": 0.90,
            "depth_mae_mean": 0.01,
            "normal_angular_error_mean_degrees": 15.0,
        },
    }
    (out_dir / "blender_validation.json").write_text(
        json.dumps(_json_safe(result), indent=2), encoding="utf-8"
    )
    return result


def _load_silhouette(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    if image.ndim == 3 and image.shape[2] == 4:
        return image[..., 3] > 127
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) > 127
    return image > 127


def _load_exr_channel(path: Path, channel: str) -> np.ndarray:
    try:
        import OpenEXR
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "OpenEXR is required to validate Blender depth/normal passes. "
            "Install it with: python -m pip install OpenEXR"
        ) from exc
    file = OpenEXR.InputFile(str(path))
    header = file.header()
    window = header["dataWindow"]
    width = window.max.x - window.min.x + 1
    height = window.max.y - window.min.y + 1
    channels = header["channels"].keys()
    matches = [name for name in channels if name.endswith("." + channel)]
    if not matches:
        raise KeyError(f"{path} has no channel ending in .{channel}: {list(channels)}")
    values = np.frombuffer(file.channel(matches[0]), dtype=np.float32)
    return values.reshape(height, width)


def _select_normal_convention(
    normal: np.ndarray,
    rotation: np.ndarray,
    reference_normal: np.ndarray | None,
    mask: np.ndarray,
) -> tuple[np.ndarray, str]:
    variants = {
        "world_to_camera": normal.reshape(-1, 3) @ rotation.T,
        "camera_as_is": normal.reshape(-1, 3),
        "camera_negated": -normal.reshape(-1, 3),
    }
    if reference_normal is None:
        return variants["world_to_camera"].reshape(normal.shape), "world_to_camera"
    best_name = "world_to_camera"
    best_normal = variants[best_name]
    best_error = float("inf")
    for name, values in variants.items():
        candidate = values.reshape(normal.shape)
        record = normal_metrics(reference_normal, candidate, mask)
        if record is not None and record["mean_degrees"] < best_error:
            best_error = record["mean_degrees"]
            best_name = name
            best_normal = values
    return best_normal.reshape(normal.shape), best_name


def _save_view_diagnostics(
    out_dir: Path,
    view_name: str,
    view: LoadedViewData,
    mask: np.ndarray,
    depth: np.ndarray,
    normal: np.ndarray,
) -> dict[str, str]:
    artifacts: dict[str, str] = {}
    images = {
        "mask_overlay": mask_overlay(view.mask, mask),
        "boundary": boundary_heatmap(view.mask, mask),
    }
    if view.depth is not None:
        images["depth_residual"] = depth_residual_heatmap(view.depth, depth, view.mask)
    if view.normal is not None:
        images["normal_error"] = normal_error_heatmap(view.normal, normal, view.mask)
    for kind, image in images.items():
        path = out_dir / view_name / f"{kind}.png"
        write_rgb(path, image)
        artifacts[kind] = str(path)
    return artifacts


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.mean(values))


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    return value
