"""Blender polygon-blockout modeling driven by masks, poses and sparse points."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from photara_forge.blender_backend.executor import (
    BlenderNotFoundError,
    find_blender_executable,
)
from photara_forge.reference.bundle import LoadedViewData
from photara_forge.reference.image_analyzer import mask_stats


def derive_blockout_parameters(
    reference: Mapping[str, LoadedViewData],
    sparse_points: np.ndarray,
) -> dict[str, Any]:
    """Estimate a world frame and overall dimensions from masks/sparse points."""

    views = list(reference.values())
    if not views:
        raise ValueError("reference views are required")
    up = np.mean(
        np.stack([-view.camera.rotation[1, :] for view in views]), axis=0
    )
    up /= np.linalg.norm(up)
    right = np.mean(
        np.stack([view.camera.rotation[0, :] for view in views]), axis=0
    )
    right -= np.dot(right, up) * up
    right /= np.linalg.norm(right)
    forward = np.cross(right, up)
    forward /= np.linalg.norm(forward)
    basis = np.stack([right, up, forward], axis=1)

    points = np.asarray(sparse_points, dtype=np.float64)
    points = points[np.all(np.isfinite(points), axis=1)]
    center_world = points.mean(axis=0)
    local = (points - center_world) @ basis
    low = np.percentile(local, 4.0, axis=0)
    high = np.percentile(local, 96.0, axis=0)
    local_center = 0.5 * (low + high)

    heights = []
    widths = []
    for view in views:
        stats = mask_stats(view.mask)
        depth = view.camera.camera_from_world(points)[:, 2]
        depth = depth[(depth > 0.1) & (depth < 20.0)]
        if len(depth) == 0:
            continue
        median_depth = float(np.median(depth))
        heights.append(stats.bbox_xywh[3] * median_depth / view.camera.fy)
        widths.append(stats.bbox_xywh[2] * median_depth / view.camera.fx)
    height = float(np.median(heights)) if heights else float(high[1] - low[1])
    width = float(np.median(widths)) if widths else float(high[0] - low[0])
    depth_size = float(high[2] - low[2])
    width = max(width, float(high[0] - low[0]) * 0.9)
    depth_size = max(depth_size, width * 0.55)

    base_y = float(low[1]) - 0.01 * height
    local_offset = np.array([local_center[0], base_y, local_center[2]])
    origin_world = center_world + basis @ local_offset
    model_to_world = np.eye(4, dtype=np.float64)
    model_to_world[:3, :3] = basis
    model_to_world[:3, 3] = origin_world
    return {
        "height": height,
        "width": width,
        "depth": depth_size,
        "up_axis": up.tolist(),
        "right_axis": right.tolist(),
        "forward_axis": forward.tolist(),
        "model_to_world": model_to_world.tolist(),
        "local_point_bounds": [low.tolist(), high.tolist()],
        "source": "masks_cameras_sparse_points",
    }


def write_blockout_script(
    parameters: dict[str, Any],
    out_dir: str | Path,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    params_json = json.dumps(parameters, indent=2)
    script = f'''"""Generated polygon blockout for a COLMAP statue."""
import bpy
import json
import math
import os
from mathutils import Matrix, Vector

CONFIG = json.loads(r"""{params_json}""")
OUT_DIR = r"{str(out_dir.resolve())}"
MODEL_MATRIX = Matrix(CONFIG["model_to_world"])
H = float(CONFIG["height"])
W = float(CONFIG["width"])
D = float(CONFIG["depth"])


def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def material(name="clay"):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.diffuse_color = (0.65, 0.62, 0.55, 1.0)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.65, 0.62, 0.55, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.8
    return mat


MAT = None


def finish(obj, smooth=True):
    if obj.type == "MESH":
        obj.data.materials.append(MAT)
        if smooth:
            for poly in obj.data.polygons:
                poly.use_smooth = True
    return obj


def place(obj, local_location=(0, 0, 0), local_rotation=(0, 0, 0), local_scale=(1, 1, 1)):
    transform = (
        MODEL_MATRIX
        @ Matrix.Translation(Vector(local_location))
        @ Matrix.Rotation(local_rotation[0], 4, "X")
        @ Matrix.Rotation(local_rotation[1], 4, "Y")
        @ Matrix.Rotation(local_rotation[2], 4, "Z")
        @ Matrix.Diagonal(Vector((*local_scale, 1.0)))
    )
    obj.matrix_world = transform


def cylinder(name, radius, depth, location, vertices=32):
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=depth)
    obj = bpy.context.active_object
    obj.name = name
    place(obj, location)
    return finish(obj)


def sphere(name, radius, location, scale=(1, 1, 1)):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=radius)
    obj = bpy.context.active_object
    obj.name = name
    place(obj, location, local_scale=scale)
    return finish(obj)


def cone(name, radius1, radius2, depth, location, rotation=(0, 0, 0)):
    bpy.ops.mesh.primitive_cone_add(
        vertices=24, radius1=radius1, radius2=radius2, depth=depth
    )
    obj = bpy.context.active_object
    obj.name = name
    place(obj, location, local_rotation=rotation)
    return finish(obj)


def skin_chain(name, points, radii, subdivision=1):
    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.from_pydata([tuple(point) for point in points], [(i, i + 1) for i in range(len(points) - 1)], [])
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    skin = obj.modifiers.new("Skin", "SKIN")
    for index, radius in enumerate(radii):
        data = obj.data.skin_vertices[0].data[index]
        data.radius = (float(radius), float(radius))
        data.use_root = index == 0
    if subdivision > 0:
        sub = obj.modifiers.new("Subdivision", "SUBSURF")
        sub.levels = subdivision
        sub.render_levels = subdivision
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    for modifier in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=modifier.name)
    obj.select_set(False)
    obj.matrix_world = MODEL_MATRIX
    return finish(obj)


def build():
    global MAT
    clear()
    MAT = material()
    # Three-tier pedestal.
    base_h = 0.05 * H
    for index, radius_scale in enumerate((0.22, 0.20, 0.18)):
        cylinder(
            "base_tier_%d" % index,
            radius=radius_scale * W,
            depth=base_h,
            location=(0, base_h * (index + 0.5), 0),
            vertices=48,
        )
    base_top = 3 * base_h
    body_bottom = base_top

    # Main standing figure.
    figure_a = [
        (-0.09 * W, body_bottom + 0.00 * H, -0.02 * D),
        (-0.10 * W, body_bottom + 0.26 * H, -0.02 * D),
        (-0.10 * W, body_bottom + 0.38 * H, -0.01 * D),
        (-0.08 * W, body_bottom + 0.45 * H, -0.02 * D),
    ]
    skin_chain("figure_a_torso", figure_a, [0.100 * W, 0.110 * W, 0.070 * W, 0.040 * W], 1)
    cone(
        "figure_a_skirt",
        0.150 * W,
        0.085 * W,
        0.20 * H,
        (-0.09 * W, body_bottom + 0.10 * H, -0.01 * D),
        rotation=(-math.pi / 2, 0, 0),
    )
    # Legs.
    skin_chain(
        "figure_a_leg_l",
        [
            (-0.14 * W, body_bottom + 0.00 * H, 0.02 * D),
            (-0.18 * W, body_bottom - 0.05 * H, -0.02 * D),
            (-0.19 * W, body_bottom - 0.08 * H, -0.04 * D),
        ],
        [0.055 * W, 0.040 * W, 0.030 * W],
        1,
    )
    skin_chain(
        "figure_a_leg_r",
        [
            (-0.04 * W, body_bottom + 0.00 * H, 0.02 * D),
            (-0.01 * W, body_bottom - 0.05 * H, 0.02 * D),
            (0.01 * W, body_bottom - 0.08 * H, 0.00 * D),
        ],
        [0.055 * W, 0.040 * W, 0.030 * W],
        1,
    )
    # Arms: one raised, one extended toward the second figure.
    skin_chain(
        "figure_a_arm_l",
        [
            (-0.15 * W, body_bottom + 0.38 * H, -0.02 * D),
            (-0.27 * W, body_bottom + 0.35 * H, -0.10 * D),
            (-0.34 * W, body_bottom + 0.48 * H, -0.12 * D),
        ],
        [0.045 * W, 0.033 * W, 0.024 * W],
        1,
    )
    skin_chain(
        "figure_a_arm_r",
        [
            (-0.05 * W, body_bottom + 0.39 * H, -0.02 * D),
            (0.07 * W, body_bottom + 0.41 * H, -0.08 * D),
            (0.10 * W, body_bottom + 0.47 * H, -0.10 * D),
        ],
        [0.045 * W, 0.033 * W, 0.024 * W],
        1,
    )
    sphere("figure_a_head", 0.072 * H, (-0.075 * W, body_bottom + 0.53 * H, -0.02 * D), (0.8, 1.05, 0.8))
    cone(
        "figure_a_headdress",
        0.060 * H,
        0.005 * H,
        0.22 * H,
        (-0.075 * W, body_bottom + 0.70 * H, -0.02 * D),
        rotation=(-math.pi / 2, 0, 0),
    )

    # Second kneeling figure.
    figure_b = [
        (0.18 * W, body_bottom + 0.02 * H, 0.05 * D),
        (0.17 * W, body_bottom + 0.24 * H, 0.04 * D),
        (0.16 * W, body_bottom + 0.36 * H, 0.03 * D),
        (0.14 * W, body_bottom + 0.42 * H, 0.02 * D),
    ]
    skin_chain("figure_b_torso", figure_b, [0.090 * W, 0.100 * W, 0.065 * W, 0.038 * W], 1)
    cone(
        "figure_b_skirt",
        0.140 * W,
        0.080 * W,
        0.18 * H,
        (0.18 * W, body_bottom + 0.10 * H, 0.04 * D),
        rotation=(-math.pi / 2, 0, 0),
    )
    skin_chain(
        "figure_b_leg",
        [
            (0.15 * W, body_bottom + 0.02 * H, 0.04 * D),
            (0.23 * W, body_bottom - 0.04 * H, 0.08 * D),
            (0.31 * W, body_bottom - 0.07 * H, 0.06 * D),
        ],
        [0.052 * W, 0.040 * W, 0.030 * W],
        1,
    )
    skin_chain(
        "figure_b_arm",
        [
            (0.11 * W, body_bottom + 0.38 * H, 0.02 * D),
            (0.17 * W, body_bottom + 0.51 * H, -0.04 * D),
            (0.19 * W, body_bottom + 0.59 * H, -0.06 * D),
        ],
        [0.040 * W, 0.030 * W, 0.022 * W],
        1,
    )
    sphere("figure_b_head", 0.067 * H, (0.155 * W, body_bottom + 0.47 * H, 0.01 * D), (0.8, 1.0, 0.85))
    cone(
        "figure_b_headdress",
        0.055 * H,
        0.005 * H,
        0.18 * H,
        (0.155 * W, body_bottom + 0.61 * H, 0.01 * D),
        rotation=(-math.pi / 2, 0, 0),
    )

    # Serpent/dragon body curling around the figures.
    serpent = [
        (-0.55 * W, body_bottom + 0.18 * H, 0.02 * D),
        (-0.66 * W, body_bottom + 0.30 * H, 0.08 * D),
        (-0.65 * W, body_bottom + 0.12 * H, 0.10 * D),
        (-0.44 * W, body_bottom - 0.02 * H, 0.05 * D),
        (-0.18 * W, body_bottom - 0.02 * H, -0.01 * D),
        (0.14 * W, body_bottom + 0.00 * H, 0.02 * D),
        (0.42 * W, body_bottom + 0.06 * H, 0.08 * D),
        (0.62 * W, body_bottom + 0.20 * H, 0.04 * D),
        (0.72 * W, body_bottom + 0.28 * H, -0.02 * D),
    ]
    skin_chain(
        "serpent_body",
        serpent,
        [0.070 * W, 0.080 * W, 0.070 * W, 0.080 * W, 0.060 * W, 0.050 * W, 0.040 * W, 0.028 * W, 0.016 * W],
        1,
    )
    # Broad cloth / dragon masses visible in the reference silhouettes.
    sphere(
        "left_dragon_mass",
        0.10 * H,
        (-0.46 * W, body_bottom + 0.24 * H, 0.02 * D),
        (1.25, 0.9, 0.9),
    )
    sphere(
        "left_wing_mass",
        0.10 * H,
        (-0.34 * W, body_bottom + 0.40 * H, 0.02 * D),
        (1.0, 1.0, 0.65),
    )
    sphere(
        "right_tail_mass",
        0.10 * H,
        (0.51 * W, body_bottom + 0.20 * H, 0.02 * D),
        (0.9, 0.65, 0.7),
    )
    sphere(
        "right_cloth_mass",
        0.10 * H,
        (0.34 * W, body_bottom + 0.35 * H, 0.04 * D),
        (0.85, 1.0, 0.7),
    )
    cone(
        "serpent_head",
        0.095 * W,
        0.022 * W,
        0.20 * W,
        (-0.70 * W, body_bottom + 0.30 * H, 0.06 * D),
        rotation=(0.5, 0.8, 0.0),
    )

    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT_DIR, "statue_blockout.blend"))
    obj_path = os.path.join(OUT_DIR, "statue_blockout.obj")
    bpy.ops.wm.obj_export(
        filepath=obj_path,
        export_selected_objects=False,
        apply_modifiers=True,
        apply_transform=True,
        export_materials=False,
        export_triangulated_mesh=True,
        forward_axis="Y",
        up_axis="Z",
    )
    with open(os.path.join(OUT_DIR, "blockout_manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {{
                "height": H,
                "width": W,
                "depth": D,
                "blend": os.path.join(OUT_DIR, "statue_blockout.blend"),
                "obj": obj_path,
                "method": "blender_skin_modifier_blockout",
            }},
            handle,
            indent=2,
        )
    print("PHOTARA_FORGE_BLOCKOUT_DONE", obj_path)


build()
'''
    path = out_dir / "build_statue_blockout.py"
    path.write_text(script, encoding="utf-8")
    return path


def build_blockout_with_blender(
    parameters: dict[str, Any],
    out_dir: str | Path,
    *,
    blender_bin: str | None = None,
    timeout: float = 300.0,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    script_path = write_blockout_script(parameters, out_dir)
    executable = find_blender_executable(blender_bin)
    if not executable:
        raise BlenderNotFoundError(
            "Blender was not found; set BLENDER_BIN or pass --blender."
        )
    completed = subprocess.run(
        [
            executable,
            "--background",
            "--factory-startup",
            "--python",
            str(script_path.resolve()),
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(script_path.parent),
    )
    log = completed.stdout + ("\n" + completed.stderr if completed.stderr else "")
    (out_dir / "blockout_build.log").write_text(log, encoding="utf-8")
    success = (
        completed.returncode == 0
        and "PHOTARA_FORGE_BLOCKOUT_DONE" in completed.stdout
        and (out_dir / "statue_blockout.obj").exists()
    )
    if not success:
        raise RuntimeError(
            "Blender polygon blockout failed; see blockout_build.log:\n" + log[-4000:]
        )
    return {
        "status": "completed",
        "script": str(script_path),
        "blend": str(out_dir / "statue_blockout.blend"),
        "obj": str(out_dir / "statue_blockout.obj"),
        "blender": executable,
        "log": str(out_dir / "blockout_build.log"),
    }
