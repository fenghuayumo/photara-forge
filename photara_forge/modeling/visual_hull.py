"""Multi-view silhouette carving used as a no-dense-mesh modeling baseline."""

from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np
import trimesh
from scipy import ndimage
from skimage import measure

from photara_forge.reference.camera import Camera


def robust_bounds(
    points: np.ndarray,
    *,
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
    padding_fraction: float = 0.04,
) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    points = points[np.all(np.isfinite(points), axis=1)]
    if len(points) < 8:
        raise ValueError("not enough valid points to estimate bounds")
    low = np.percentile(points, lower_percentile, axis=0)
    high = np.percentile(points, upper_percentile, axis=0)
    padding = padding_fraction * (high - low)
    return np.stack([low - padding, high + padding])


def carve_visual_hull(
    cameras: Iterable[Camera],
    masks: Iterable[np.ndarray],
    *,
    bounds: np.ndarray,
    voxel_resolution: int = 128,
    mask_dilation: int = 1,
    min_component_voxels: int = 100,
    smoothing_iterations: int = 2,
    max_faces: int | None = None,
    chunk_size: int = 300000,
) -> tuple[trimesh.Trimesh, dict]:
    cameras = list(cameras)
    masks = [np.asarray(mask, dtype=bool) for mask in masks]
    if len(cameras) != len(masks):
        raise ValueError("cameras and masks must have the same length")
    if not cameras:
        raise ValueError("at least one camera is required")
    bounds = np.asarray(bounds, dtype=np.float64)
    if bounds.shape != (2, 3) or np.any(bounds[1] <= bounds[0]):
        raise ValueError("bounds must be a 2x3 array with high > low")

    extent = bounds[1] - bounds[0]
    voxel_resolution = max(16, int(voxel_resolution))
    spacing = float(np.max(extent) / voxel_resolution)
    dims = np.maximum(1, np.ceil(extent / spacing).astype(int))
    centers_x = bounds[0, 0] + (np.arange(dims[0]) + 0.5) * spacing
    centers_y = bounds[0, 1] + (np.arange(dims[1]) + 0.5) * spacing
    centers_z = bounds[0, 2] + (np.arange(dims[2]) + 0.5) * spacing
    grid_x, grid_y, grid_z = np.meshgrid(
        centers_x, centers_y, centers_z, indexing="ij"
    )
    centers = np.stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()], axis=1)
    occupancy = np.ones(len(centers), dtype=bool)

    for camera, mask in zip(cameras, masks):
        if mask_dilation > 0:
            kernel = np.ones((2 * mask_dilation + 1, 2 * mask_dilation + 1), np.uint8)
            mask_u8 = cv2.dilate(mask.astype(np.uint8), kernel) > 0
        else:
            mask_u8 = mask
        for start in range(0, len(centers), chunk_size):
            end = min(start + chunk_size, len(centers))
            uv, _, valid = camera.project(centers[start:end])
            u = np.round(uv[:, 0]).astype(np.int64)
            v = np.round(uv[:, 1]).astype(np.int64)
            inside = (
                valid
                & (u >= 0)
                & (u < camera.width)
                & (v >= 0)
                & (v < camera.height)
            )
            carve = np.zeros(end - start, dtype=bool)
            carve[inside] = ~mask_u8[v[inside], u[inside]]
            occupancy[start:end] &= ~carve

    volume = occupancy.reshape(tuple(dims)).astype(np.float32)
    labels, component_count = ndimage.label(volume > 0.5, structure=np.ones((3, 3, 3)))
    if component_count > 0:
        sizes = np.bincount(labels.ravel())
        keep = sizes >= max(1, int(min_component_voxels))
        keep[0] = False
        volume = np.isin(labels, np.where(keep)[0]).astype(np.float32)
    if volume.sum() == 0:
        raise RuntimeError("visual hull carving removed all voxels")

    # A zero border lets marching cubes close surfaces that reach the grid edge.
    padded = np.pad(volume, 1, mode="constant", constant_values=0.0)
    vertices, faces, _, _ = measure.marching_cubes(
        padded, level=0.5, spacing=(spacing, spacing, spacing)
    )
    vertices = vertices + bounds[0] - 0.5 * spacing
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    components = mesh.split(only_watertight=False)
    if components:
        mesh = max(components, key=lambda item: item.area)
    mesh.fix_normals()
    try:
        mesh.fill_holes()
    except Exception:
        pass
    if smoothing_iterations > 0:
        try:
            trimesh.smoothing.filter_laplacian(
                mesh, lamb=0.5, iterations=int(smoothing_iterations)
            )
        except Exception:
            pass
    if max_faces and len(mesh.faces) > max_faces:
        mesh = mesh.simplify_quadric_decimation(face_count=int(max_faces))
    stats = {
        "method": "multi_view_visual_hull",
        "views": len(cameras),
        "bounds": bounds.tolist(),
        "voxel_resolution": voxel_resolution,
        "voxel_spacing": spacing,
        "voxel_dims": [int(value) for value in dims],
        "occupied_voxels": int(volume.sum()),
        "components": int(component_count),
        "min_component_voxels": int(min_component_voxels),
        "mask_dilation_px": int(mask_dilation),
        "smoothing_iterations": int(smoothing_iterations),
        "face_count": int(len(mesh.faces)),
        "vertex_count": int(len(mesh.vertices)),
        "watertight": bool(mesh.is_watertight),
    }
    return mesh, stats
