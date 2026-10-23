"""Mesh usability checks using Trimesh."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import trimesh


def mesh_quality(mesh: trimesh.Trimesh) -> dict[str, Any]:
    faces = np.asarray(mesh.faces, dtype=np.int64)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if len(faces) == 0:
        return {
            "vertex_count": int(len(vertices)),
            "face_count": 0,
            "shells": [],
            "loose_vertices": int(len(vertices)),
            "non_manifold_edges": 0,
            "boundary_edges": 0,
            "degenerate_faces": 0,
            "connected_components": 0,
            "is_watertight": False,
            "is_winding_consistent": False,
            "volume": 0.0,
            "surface_area": 0.0,
            "extents": [0.0, 0.0, 0.0],
        }

    edge_counts = np.unique(mesh.edges_sorted, axis=0, return_counts=True)[1]
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    shells = list(mesh.split(only_watertight=False))
    components = len(shells)
    shell_records = [dict(is_watertight=bool(shell.is_watertight),
                          is_winding_consistent=bool(shell.is_winding_consistent),
                          signed_volume=float(shell.volume) if shell.is_watertight else None)
                     for shell in shells]
    loose_vertices = len(vertices) - len(np.unique(faces))
    return {
        "vertex_count": int(len(vertices)),
        "shells": shell_records,
        "loose_vertices": int(loose_vertices),
        "face_count": int(len(faces)),
        "non_manifold_edges": int((edge_counts > 2).sum()),
        "boundary_edges": int((edge_counts == 1).sum()),
        "degenerate_faces": int((areas < 1e-12).sum()),
        "connected_components": int(components),
        "is_watertight": bool(mesh.is_watertight),
        "is_winding_consistent": bool(mesh.is_winding_consistent),
        "volume": float(abs(mesh.volume)) if mesh.is_watertight else None,
        "surface_area": float(mesh.area),
        "extents": [float(value) for value in mesh.extents],
    }


def aggregate_mesh_quality(parts: Mapping[str, trimesh.Trimesh]) -> dict[str, Any]:
    per_part = {part_id: mesh_quality(mesh) for part_id, mesh in parts.items()}
    return {
        "non_manifold_edges": sum(item["non_manifold_edges"] for item in per_part.values()),
        "boundary_edges": sum(item["boundary_edges"] for item in per_part.values()),
        "degenerate_faces": sum(item["degenerate_faces"] for item in per_part.values()),
        "connected_components": sum(
            item["connected_components"] for item in per_part.values()
        ),
        "part_count": len(per_part),
        "empty_parts": sum(item["face_count"] == 0 for item in per_part.values()),
        "loose_vertices": sum(item["loose_vertices"] for item in per_part.values()),
        "all_parts_watertight": all(
            item["is_watertight"] for item in per_part.values()
        ),
        "all_parts_winding_consistent": all(
            item["is_winding_consistent"] for item in per_part.values()
        ),
        "total_faces": sum(item["face_count"] for item in per_part.values()),
        "per_part": per_part,
    }


def hard_constraint_violations(
    quality: Mapping[str, Any], *, require_watertight: bool = True
) -> list[str]:
    violations: list[str] = []
    if quality.get("empty_parts", 0) > 0 or quality.get("part_count") == 0:
        violations.append("empty_geometry")
    if quality.get("loose_vertices", 0) > 0:
        violations.append("loose_vertices")
    if quality.get("all_parts_winding_consistent") is False:
        violations.append("inconsistent_winding")
    if quality.get("non_manifold_edges", 0) > 0:
        violations.append("non_manifold_edges")
    if quality.get("degenerate_faces", 0) > 0:
        violations.append("degenerate_faces")
    if quality.get("boundary_edges", 0) > 0:
        violations.append("open_boundary")
    if require_watertight and not quality.get("all_parts_watertight", False):
        violations.append("not_watertight")
    return violations
