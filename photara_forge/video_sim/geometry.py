"""Prepare collision proxies while preserving original rendering geometry."""
import itertools
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from .io import read_json, write_json


def outward_hull(vertices):
    hull = ConvexHull(vertices)
    faces = hull.simplices.copy()
    for i, face in enumerate(faces):
        a, b, c = vertices[face]
        if np.dot(np.cross(b-a, c-a), hull.equations[i, :3]) < 0:
            faces[i] = face[[0, 2, 1]]
    keep = np.unique(faces)
    lookup = np.full(len(vertices), -1, dtype=int)
    lookup[keep] = np.arange(len(keep))
    return vertices[keep], lookup[faces].astype(np.int32)


def create_collision(c, directory):
    directory = Path(directory)
    geometry = read_json(directory / "geometry.json")
    if c.get("spawn_offsets"):
        from .randomize import apply_spawn_offsets
        apply_spawn_offsets(c, geometry)
        write_json(directory / "geometry.json", geometry)
    arrays, report = {}, {}
    for k, body in enumerate(c["bodies"]):
        evidence = geometry["bodies"][body["id"]]
        vertices, faces = np.array(evidence["vertices"]), np.array(evidence["faces"], dtype=np.int32)
        spec = body.get("collision", {"type": "mesh"})
        kind = spec.get("type", "mesh")
        if kind == "mesh" and spec.get("mesh_path"):
            import trimesh
            loaded = trimesh.load(spec["mesh_path"], force="mesh")
            components = loaded.split(only_watertight=False)
            if not components or any(not part.is_watertight for part in components):
                raise ValueError(f"External collision mesh for {body['id']} contains open components")
            # Preserve all supplied closed components; shared seam coordinates
            # need distinct indices rather than a nonmanifold vertex weld.
            loaded = trimesh.util.concatenate(components)
            vertices, faces = np.asarray(loaded.vertices), np.asarray(loaded.faces, dtype=np.int32)
        if kind == "box":
            vertices = np.array(list(itertools.product(*zip(spec["min"], spec["max"]))))
            vertices, faces = outward_hull(vertices)
        elif kind == "convex_hull":
            count = spec.get("support_samples")
            if count:
                count = int(count)
                if count < 16:
                    raise ValueError("convex_hull.support_samples must be >= 16")
                j = np.arange(count); z = 1-2*(j+.5)/count; theta = j*2.399963229728653
                d = np.column_stack([np.sqrt(1-z*z)*np.cos(theta), np.sqrt(1-z*z)*np.sin(theta), z])
                vertices = vertices[np.unique(np.argmax(vertices @ d.T, axis=0))]
            vertices, faces = outward_hull(vertices)
        elif kind == "mesh" and spec.get("target_triangles"):
            # Explicitly requested concave collision reduction. Keep the visual
            # mesh immutable and run the same closed-manifold/volume gate below.
            import fast_simplification
            target = int(spec["target_triangles"])
            if target < 16:
                raise ValueError("mesh.target_triangles must be >= 16")
            if len(faces) > target:
                before_volume = abs(np.einsum("ij,ij->i", vertices[faces[:, 0]], np.cross(vertices[faces[:, 1]], vertices[faces[:, 2]])).sum()/6)
                vertices, faces = fast_simplification.simplify(
                    vertices, faces, target_count=target)
                faces = np.asarray(faces, dtype=np.int32)
                after_volume = abs(np.einsum("ij,ij->i", vertices[faces[:, 0]], np.cross(vertices[faces[:, 1]], vertices[faces[:, 2]])).sum()/6)
                if abs(after_volume/before_volume-1) > spec.get("max_volume_error_ratio", .1):
                    raise ValueError(f"Mesh reduction changes {body['id']} volume; use a faithful parameterized proxy or original mesh")
        elif kind == "lathe":
            from photara_forge.scene.geometry import build_lathe_mesh
            before_volume = abs(np.einsum("ij,ij->i", vertices[faces[:, 0]], np.cross(vertices[faces[:, 1]], vertices[faces[:, 2]])).sum()/6)
            proxy = build_lathe_mesh({"profile": spec["profile"], "sections": spec.get("sections", 64)})
            if abs(abs(proxy.volume)/before_volume-1) > spec.get("max_volume_error_ratio", .05):
                raise ValueError(f"Parameterized collision proxy volume disagrees with {body['id']} visual mesh")
            vertices, faces = np.asarray(proxy.vertices), np.asarray(proxy.faces, dtype=np.int32)
        # Mesh proxies are accepted only if their signed volume is nonzero and
        # every edge is used twice. Concave geometry is not silently convexified.
        edge = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
        _, counts = np.unique(edge, axis=0, return_counts=True)
        volume = np.einsum("ij,ij->i", vertices[faces[:, 0]], np.cross(vertices[faces[:, 1]], vertices[faces[:, 2]])).sum()/6
        if not np.isfinite(volume) or abs(volume) < 1e-12 or np.any(counts != 2):
            raise ValueError(f"Collision proxy {body['id']} must be a closed nonzero-volume manifold")
        if volume < 0:
            faces = faces[:, [0, 2, 1]]
        arrays[f"v{k}"], arrays[f"f{k}"], arrays[f"T{k}"] = vertices, faces, np.array(evidence["matrix"])
        report[body["id"]] = {"type": kind, "vertices": len(vertices), "triangles": len(faces),
                               "volume_local": float(abs(volume)), "morphology_reviewed": False}
    np.savez_compressed(directory / "collision.npz", **arrays)
    write_json(directory / "collision.json", report)
    return report
