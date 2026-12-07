"""NumPy z-buffer rasterizer for deterministic geometric evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
import trimesh

from photara_forge.reference.camera import Camera
from photara_forge.scene.geometry import build_part_mesh
from photara_forge.scene.graph import SceneGraph


@dataclass
class RenderResult:
    camera_name: str
    width: int
    height: int
    mask: np.ndarray
    depth: np.ndarray
    normal: np.ndarray
    part_ids: np.ndarray
    part_names: list[str] = field(default_factory=list)

    @property
    def part_masks(self) -> dict[str, np.ndarray]:
        return {
            name: self.part_ids == index + 1
            for index, name in enumerate(self.part_names)
        }

    def part_mask(self, part_id: str) -> np.ndarray:
        try:
            index = self.part_names.index(part_id) + 1
        except ValueError as exc:
            raise KeyError(f"unknown rendered part {part_id!r}") from exc
        return self.part_ids == index


def render_scene(
    scene: SceneGraph,
    camera: Camera,
    *,
    meshes: Mapping[str, trimesh.Trimesh] | None = None,
) -> RenderResult:
    if meshes is None:
        meshes = {part_id: build_part_mesh(part) for part_id, part in scene.parts.items()}
    return render_meshes(meshes, camera)


def render_scene_multi(
    scene: SceneGraph,
    cameras: Mapping[str, Camera],
    *,
    meshes: Mapping[str, trimesh.Trimesh] | None = None,
) -> dict[str, RenderResult]:
    if meshes is None:
        meshes = {part_id: build_part_mesh(part) for part_id, part in scene.parts.items()}
    return {name: render_meshes(meshes, camera) for name, camera in cameras.items()}


def render_meshes(
    meshes: Mapping[str, trimesh.Trimesh], camera: Camera
) -> RenderResult:
    """Render meshes with a shared z-buffer.

    Normals are reported in camera space and oriented toward the camera.  The
    depth map stores camera-space Z and is ``inf`` outside the silhouette.
    """

    height, width = camera.height, camera.width
    depth_buffer = np.full((height, width), np.inf, dtype=np.float32)
    normal_buffer = np.zeros((height, width, 3), dtype=np.float32)
    part_buffer = np.zeros((height, width), dtype=np.uint16)
    names = sorted(meshes)
    if len(names) > 65534:
        raise ValueError("too many parts for the part-id buffer")

    for index, name in enumerate(names, start=1):
        mesh = meshes[name]
        if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            continue
        _rasterize_mesh(
            mesh,
            camera,
            index,
            depth_buffer,
            normal_buffer,
            part_buffer,
        )

    mask = np.isfinite(depth_buffer)
    return RenderResult(
        camera_name=camera.name,
        width=width,
        height=height,
        mask=mask,
        depth=depth_buffer,
        normal=normal_buffer,
        part_ids=part_buffer,
        part_names=names,
    )


def _rasterize_mesh(
    mesh: trimesh.Trimesh,
    camera: Camera,
    part_index: int,
    depth_buffer: np.ndarray,
    normal_buffer: np.ndarray,
    part_buffer: np.ndarray,
) -> None:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    camera_points = camera.camera_from_world(vertices)
    depth = camera_points[:, 2]
    valid_vertices = depth > camera.near
    safe_depth = np.where(valid_vertices, depth, 1.0)
    uv = np.empty((len(vertices), 2), dtype=np.float64)
    uv[:, 0] = camera.fx * camera_points[:, 0] / safe_depth + camera.cx
    uv[:, 1] = camera.fy * camera_points[:, 1] / safe_depth + camera.cy

    height, width = depth_buffer.shape
    pixel_x = np.arange(width, dtype=np.float64)
    pixel_y = np.arange(height, dtype=np.float64)

    for face in faces:
        if not valid_vertices[face].all():
            continue
        tri_uv = uv[face]
        tri_z = depth[face]
        min_x = max(0, int(np.floor(tri_uv[:, 0].min())))
        max_x = min(width - 1, int(np.ceil(tri_uv[:, 0].max())))
        min_y = max(0, int(np.floor(tri_uv[:, 1].min())))
        max_y = min(height - 1, int(np.ceil(tri_uv[:, 1].max())))
        if min_x > max_x or min_y > max_y:
            continue
        xs = pixel_x[min_x : max_x + 1]
        ys = pixel_y[min_y : max_y + 1]
        grid_x, grid_y = np.meshgrid(xs, ys)

        x0, y0 = tri_uv[0]
        x1, y1 = tri_uv[1]
        x2, y2 = tri_uv[2]
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(float(denom)) < 1e-14:
            continue
        b0 = ((y1 - y2) * (grid_x - x2) + (x2 - x1) * (grid_y - y2)) / denom
        b1 = ((y2 - y0) * (grid_x - x2) + (x0 - x2) * (grid_y - y2)) / denom
        b2 = 1.0 - b0 - b1
        inside = (b0 >= -1e-9) & (b1 >= -1e-9) & (b2 >= -1e-9)
        if not inside.any():
            continue

        inv_z = b0 / tri_z[0] + b1 / tri_z[1] + b2 / tri_z[2]
        with np.errstate(divide="ignore", invalid="ignore"):
            pixel_depth = 1.0 / inv_z
        update = inside & np.isfinite(pixel_depth)
        if not update.any():
            continue

        v0, v1, v2 = camera_points[face]
        normal = np.cross(v1 - v0, v2 - v0)
        length = float(np.linalg.norm(normal))
        if length < 1e-14:
            continue
        normal = normal / length
        if normal[2] > 0:
            normal = -normal

        region_depth = depth_buffer[min_y : max_y + 1, min_x : max_x + 1]
        closer = update & (pixel_depth < region_depth)
        if not closer.any():
            continue
        region_depth[closer] = pixel_depth[closer].astype(np.float32)
        normal_region = normal_buffer[min_y : max_y + 1, min_x : max_x + 1]
        normal_region[closer] = normal.astype(np.float32)
        part_region = part_buffer[min_y : max_y + 1, min_x : max_x + 1]
        part_region[closer] = part_index


def composite_observed_occluder(render: RenderResult, occluder_depth: np.ndarray) -> RenderResult:
    """Composite measured context depth into prediction, never the target mask.

    Both depth maps use the same calibrated camera-Z and units. An occluder
    behind the modeled object cannot erase its pixels. The original unoccluded
    prediction remains available to callers for separate reporting.
    """
    import copy
    occ=np.asarray(occluder_depth)
    if occ.shape!=render.depth.shape or np.isnan(occ).any() or (occ<=0).any():
        raise ValueError('occluder must be positive camera-Z or infinity and match camera size')
    result=copy.deepcopy(render)
    hidden=np.isfinite(occ)&(occ<result.depth)&result.mask
    result.mask[hidden]=False;result.depth[hidden]=np.inf
    result.normal[hidden]=0;result.part_ids[hidden]=0
    return result
