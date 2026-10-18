"""COLMAP text-model ingestion.

COLMAP stores world-to-camera extrinsics (``X_cam = R @ X_world + t``), which
matches this project's camera convention directly.  Quaternions are stored as
``(qw, qx, qy, qz)``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh

from photara_forge.reference.bundle import ReferenceBundle, ReferenceView
from photara_forge.reference.camera import Camera


@dataclass
class ColmapCamera:
    camera_id: int
    model: str
    width: int
    height: int
    params: list[float]


@dataclass
class ColmapImage:
    image_id: int
    qvec: np.ndarray
    tvec: np.ndarray
    camera_id: int
    name: str
    observations: list[tuple[float, float, int]] = field(default_factory=list)


def read_cameras_text(path: str | Path) -> dict[int, ColmapCamera]:
    cameras: dict[int, ColmapCamera] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            camera_id = int(parts[0])
            cameras[camera_id] = ColmapCamera(
                camera_id=camera_id,
                model=parts[1],
                width=int(parts[2]),
                height=int(parts[3]),
                params=[float(value) for value in parts[4:]],
            )
    if not cameras:
        raise ValueError(f"no cameras found in {path}")
    return cameras


def read_images_text(path: str | Path) -> list[ColmapImage]:
    images: list[ColmapImage] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split(maxsplit=9)
            if len(parts) != 10:
                raise ValueError(f"malformed COLMAP image line: {stripped[:120]}")
            image = ColmapImage(
                image_id=int(parts[0]),
                qvec=np.asarray([float(value) for value in parts[1:5]], dtype=np.float64),
                tvec=np.asarray([float(value) for value in parts[5:8]], dtype=np.float64),
                camera_id=int(parts[8]),
                name=parts[9],
            )
            observation_line = next_observation_line(handle)
            if observation_line:
                values = observation_line.split()
                if len(values) % 3 != 0:
                    raise ValueError(
                        f"malformed COLMAP observations for image {image.name}"
                    )
                image.observations = [
                    (float(values[i]), float(values[i + 1]), int(values[i + 2]))
                    for i in range(0, len(values), 3)
                ]
            images.append(image)
    if not images:
        raise ValueError(f"no images found in {path}")
    return images


def next_observation_line(handle) -> str:
    for line in handle:
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if stripped:
            return stripped
        return ""
    return ""


def read_points3d_text(path: str | Path) -> dict[int, np.ndarray]:
    points: dict[int, np.ndarray] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split(maxsplit=4)
            if len(parts) < 4:
                continue
            points[int(parts[0])] = np.asarray(
                [float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64
            )
    return points


def qvec_to_rotation(qvec: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(qvec, dtype=np.float64).reshape(4)
    norm = np.sqrt(w * w + x * x + y * y + z * z)
    if norm < 1e-12:
        raise ValueError("zero quaternion")
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def colmap_camera(
    camera: ColmapCamera,
    image: ColmapImage,
    *,
    scale: float = 1.0,
    name: str | None = None,
) -> Camera:
    fx, fy, cx, cy = _intrinsics(camera)
    width = max(1, int(round(camera.width * scale)))
    height = max(1, int(round(camera.height * scale)))
    return Camera(
        name=name or Path(image.name).stem,
        width=width,
        height=height,
        fx=fx * scale,
        fy=fy * scale,
        cx=(cx + 0.5) * scale - 0.5,
        cy=(cy + 0.5) * scale - 0.5,
        rotation=qvec_to_rotation(image.qvec),
        translation=image.tvec,
        metadata={
            "source": "colmap",
            "camera_id": camera.camera_id,
            "image_id": image.image_id,
            "model": camera.model,
            "distortion_ignored": camera.model not in {"PINHOLE", "SIMPLE_PINHOLE"},
        },
    )


def _intrinsics(camera: ColmapCamera) -> tuple[float, float, float, float]:
    if camera.model == "PINHOLE":
        if len(camera.params) < 4:
            raise ValueError("PINHOLE camera needs fx, fy, cx, cy")
        return tuple(float(value) for value in camera.params[:4])  # type: ignore[return-value]
    if camera.model == "SIMPLE_PINHOLE":
        if len(camera.params) < 3:
            raise ValueError("SIMPLE_PINHOLE camera needs f, cx, cy")
        f, cx, cy = camera.params[:3]
        return float(f), float(f), float(cx), float(cy)
    if camera.model == "OPENCV":
        if len(camera.params) < 4:
            raise ValueError("OPENCV camera needs fx, fy, cx, cy")
        return tuple(float(value) for value in camera.params[:4])  # type: ignore[return-value]
    raise NotImplementedError(f"unsupported COLMAP camera model: {camera.model}")


def select_evenly(
    images: list[ColmapImage], max_views: int | None
) -> list[ColmapImage]:
    ordered = sorted(images, key=lambda image: image.name)
    if max_views is None or max_views >= len(ordered):
        return ordered
    if max_views <= 0:
        raise ValueError("max_views must be positive")
    indices = np.linspace(0, len(ordered) - 1, max_views).round().astype(int)
    return [ordered[int(index)] for index in dict.fromkeys(indices)]


def build_colmap_reference_bundle(
    colmap_dir: str | Path,
    images_dir: str | Path,
    masks_dir: str | Path,
    out_dir: str | Path,
    *,
    mesh_path: str | Path | None = None,
    max_views: int | None = 16,
    resolution: int | None = 500,
) -> dict[str, Any]:
    colmap_dir = Path(colmap_dir)
    images_dir = Path(images_dir)
    masks_dir = Path(masks_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cameras = read_cameras_text(colmap_dir / "cameras.txt")
    images = read_images_text(colmap_dir / "images.txt")
    selected = select_evenly(images, max_views)
    selected_names = {image.name for image in selected}

    reference_views: list[ReferenceView] = []
    selected_masks: list[np.ndarray] = []
    skipped: list[str] = []
    for image in selected:
        camera = cameras[image.camera_id]
        if not (images_dir / image.name).exists():
            skipped.append(f"missing image: {image.name}")
            continue
        mask_path = masks_dir / image.name
        if not mask_path.exists():
            skipped.append(f"missing mask: {image.name}")
            continue
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            skipped.append(f"unreadable mask: {image.name}")
            continue
        scale = (resolution / camera.width) if resolution else 1.0
        target_width = max(1, int(round(camera.width * scale)))
        target_height = max(1, int(round(camera.height * scale)))
        if mask.shape != (target_height, target_width):
            mask = cv2.resize(
                mask, (target_width, target_height), interpolation=cv2.INTER_NEAREST
            )
        view_name = Path(image.name).stem
        view_dir = out_dir / "views" / view_name
        view_dir.mkdir(parents=True, exist_ok=True)
        relative_mask = f"views/{view_name}/mask.png"
        cv2.imwrite(str(out_dir / relative_mask), (mask > 127).astype(np.uint8) * 255)
        selected_masks.append(mask > 127)
        rgb_rel = _relative_to(images_dir / image.name, out_dir)
        reference_views.append(
            ReferenceView(
                camera=colmap_camera(camera, image, scale=scale, name=view_name),
                rgb_path=rgb_rel,
                mask_path=relative_mask,
                source="colmap",
                metadata={
                    "image_id": image.image_id,
                    "camera_id": image.camera_id,
                    "camera_model": camera.model,
                    "mask_source": str(mask_path),
                    "scale_from_original": scale,
                },
            )
        )

    if not reference_views:
        raise RuntimeError("no usable COLMAP views (image + mask) were found")

    pointcloud_path: str | None = None
    pointcloud_stats: dict[str, Any] | None = None
    raw_points_path = colmap_dir / "points3D.ply"
    if raw_points_path.exists():
        pointcloud, pointcloud_stats = filter_pointcloud(
            raw_points_path, mesh_path=mesh_path
        )
        if mesh_path is not None:
            pointcloud, surface_stats = filter_points_by_mesh_surface(
                pointcloud, mesh_path
            )
            pointcloud_stats["surface_filter"] = surface_stats
        pointcloud, mask_filter_stats = filter_points_by_masks(
            pointcloud, reference_views, selected_masks
        )
        pointcloud_stats["mask_filter"] = mask_filter_stats
        pointcloud_path = "points3D_filtered.ply"
        pointcloud.export(out_dir / pointcloud_path)

    mesh_rel: str | None = None
    if mesh_path is not None:
        mesh_rel = _relative_to(Path(mesh_path), out_dir)

    bundle = ReferenceBundle(
        views=reference_views,
        text_spec={
            "category": "scanned_statue",
            "parts": ["unknown scanned surface"],
            "source": "colmap_multiview",
        },
        units="colmap_units",
        surface_mesh_path=mesh_rel,
        pointcloud_path=pointcloud_path,
        metadata={
            "source": "colmap",
            "colmap_dir": str(colmap_dir),
            "images_dir": str(images_dir),
            "masks_dir": str(masks_dir),
            "selected_images": sorted(selected_names),
            "view_count": len(reference_views),
            "requested_max_views": max_views,
            "resolution": resolution,
            "camera_convention": "opencv_world_to_camera",
            "colmap_quaternion_order": "qw,qx,qy,qz",
            "pointcloud_stats": pointcloud_stats,
            "skipped": skipped,
        },
    )
    bundle.save(out_dir / "bundle.json")
    return {
        "bundle_path": str(out_dir / "bundle.json"),
        "view_count": len(reference_views),
        "selected_images": sorted(selected_names),
        "pointcloud_path": str(out_dir / pointcloud_path) if pointcloud_path else None,
        "pointcloud_stats": pointcloud_stats,
        "skipped": skipped,
    }


def filter_pointcloud(
    path: str | Path,
    *,
    mesh_path: str | Path | None = None,
) -> tuple[trimesh.points.PointCloud, dict[str, Any]]:
    pointcloud = trimesh.load(str(path), process=False)
    if isinstance(pointcloud, trimesh.Scene):
        pointcloud = pointcloud.dump(concatenate=True)
    points = np.asarray(pointcloud.vertices, dtype=np.float64)
    keep = np.ones(len(points), dtype=bool)
    bounds = None
    if mesh_path is not None:
        mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
        bounds = np.asarray(mesh.bounds)
        pad = 0.05 * (bounds[1] - bounds[0])
        keep = np.all(points >= bounds[0] - pad, axis=1) & np.all(
            points <= bounds[1] + pad, axis=1
        )
    colors = getattr(pointcloud, "colors", None)
    filtered = points[keep]
    filtered_colors = None
    if colors is not None and len(colors) == len(points):
        filtered_colors = np.asarray(colors)[keep]
    return (
        trimesh.PointCloud(vertices=filtered, colors=filtered_colors),
        {
            "source": str(path),
            "original_count": int(len(points)),
            "kept_count": int(len(filtered)),
            "filter": "mesh_bounds_plus_5pct" if bounds is not None else "none",
            "bounds": bounds.tolist() if bounds is not None else None,
        },
    )


def filter_points_by_masks(
    pointcloud: trimesh.points.PointCloud,
    views: list[ReferenceView],
    masks: list[np.ndarray],
    *,
    min_views: int = 2,
) -> tuple[trimesh.points.PointCloud, dict[str, Any]]:
    """Keep points whose projection falls inside object masks in multiple views."""

    points = np.asarray(pointcloud.vertices, dtype=np.float64)
    colors = getattr(pointcloud, "colors", None)
    if not len(points) or not views:
        return pointcloud, {
            "filter": "projection_in_multiple_masks",
            "input_count": int(len(points)),
            "kept_count": int(len(points)),
            "skipped": "empty point cloud or no views",
        }
    min_views = min(max(1, int(min_views)), len(views))
    counts = np.zeros(len(points), dtype=np.int32)
    for view, mask in zip(views, masks):
        uv, _, valid = view.camera.project(points)
        u = np.round(uv[:, 0]).astype(np.int64)
        v = np.round(uv[:, 1]).astype(np.int64)
        inside = (
            valid
            & (u >= 0)
            & (u < view.camera.width)
            & (v >= 0)
            & (v < view.camera.height)
        )
        hit = np.zeros(len(points), dtype=bool)
        hit[inside] = mask[v[inside], u[inside]]
        counts += hit
    keep = counts >= max(1, min_views)
    filtered_colors = None
    if colors is not None and len(colors) == len(points):
        filtered_colors = np.asarray(colors)[keep]
    return (
        trimesh.PointCloud(vertices=points[keep], colors=filtered_colors),
        {
            "filter": "projection_in_multiple_masks",
            "min_views": int(min_views),
            "input_count": int(len(points)),
            "kept_count": int(keep.sum()),
            "visibility_histogram": {
                str(int(value)): int((counts == value).sum())
                for value in range(len(views) + 1)
            },
        },
    )


def filter_points_by_mesh_surface(
    pointcloud: trimesh.points.PointCloud,
    mesh_path: str | Path,
    *,
    sample_count: int = 200000,
    threshold_fraction: float = 0.01,
) -> tuple[trimesh.points.PointCloud, dict[str, Any]]:
    """Remove background/outlier sparse points using dense-mesh surface samples."""

    from scipy.spatial import cKDTree

    points = np.asarray(pointcloud.vertices, dtype=np.float64)
    colors = getattr(pointcloud, "colors", None)
    mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
    samples, _ = trimesh.sample.sample_surface(
        mesh, min(int(sample_count), max(10000, len(mesh.faces))), seed=0
    )
    distances, _ = cKDTree(samples).query(points, k=1)
    threshold = float(np.linalg.norm(mesh.extents) * threshold_fraction)
    keep = distances <= threshold
    filtered_colors = None
    if colors is not None and len(colors) == len(points):
        filtered_colors = np.asarray(colors)[keep]
    return (
        trimesh.PointCloud(vertices=points[keep], colors=filtered_colors),
        {
            "filter": "dense_mesh_surface_proximity",
            "input_count": int(len(points)),
            "kept_count": int(keep.sum()),
            "threshold": threshold,
            "threshold_fraction_of_diagonal": threshold_fraction,
            "surface_sample_count": int(len(samples)),
        },
    )


def reprojection_error_report(
    colmap_dir: str | Path,
    images: list[ColmapImage],
    cameras: dict[int, ColmapCamera],
    *,
    max_points_per_view: int = 2000,
) -> dict[str, Any]:
    points = read_points3d_text(Path(colmap_dir) / "points3D.txt")
    per_view = []
    all_errors = []
    for image in images:
        camera = colmap_camera(cameras[image.camera_id], image)
        errors = []
        observations = [
            item for item in image.observations if item[2] in points
        ][:max_points_per_view]
        if not observations:
            continue
        world = np.asarray([points[item[2]] for item in observations])
        observed = np.asarray([[item[0], item[1]] for item in observations])
        projected, _, valid = camera.project(world)
        errors = np.linalg.norm(projected[valid] - observed[valid], axis=1)
        if len(errors) == 0:
            continue
        all_errors.extend(errors.tolist())
        per_view.append(
            {
                "image": image.name,
                "camera_id": image.camera_id,
                "observations": int(len(errors)),
                "median_px": float(np.median(errors)),
                "p95_px": float(np.percentile(errors, 95)),
                "mean_px": float(errors.mean()),
            }
        )
    if not all_errors:
        return {"status": "no_observations", "per_view": []}
    errors = np.asarray(all_errors)
    return {
        "status": "ok",
        "views": len(per_view),
        "observations": int(len(errors)),
        "median_px": float(np.median(errors)),
        "p95_px": float(np.percentile(errors, 95)),
        "mean_px": float(errors.mean()),
        "per_view": per_view,
    }


def _relative_to(path: Path, root: Path) -> str:
    try:
        return Path(os.path.relpath(path, root)).as_posix()
    except ValueError:
        return str(path)
