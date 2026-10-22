"""Blender presentation/export for the final single-view dropper meshes.

This module does not rebuild a second geometric truth.  It loads
``outputs/dropper_single_view_final/scene.json``, rebuilds the same
``SceneGraph`` lathe meshes (at the already-evaluated >=96 radial sections),
imports those exact PLY meshes into Blender, and renders/export them without
modifiers.  Ticks, stage and lights are separate presentation objects and are
excluded from all object measurements and object exports.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

from photara_forge.blender_backend.executor import (
    find_blender_executable,
    run_blender_script,
)
from photara_forge.dropper_single_view import (
    DEFAULT_OUTPUT_DIR,
    DropperParameters,
    _stem_outer_radius,
)
from photara_forge.scene.geometry import build_scene_meshes
from photara_forge.scene.graph import SceneGraph

BLENDER_DEFAULT = r"D:/ProgramCode/C++/build_windows/bin/blender.exe"
EXPECTED_SECTIONS = 96
PROTECTED_OUTPUT_DIR = (
    Path(__file__).resolve().parents[2] / "outputs" / "lab_reference_models"
)


def _load_final(output_dir: Path) -> tuple[SceneGraph, dict[str, Any], DropperParameters]:
    scene_path = output_dir / "scene.json"
    summary_path = output_dir / "summary.json"
    if not scene_path.exists() or not summary_path.exists():
        raise FileNotFoundError(
            "final geometry artifacts are missing; run "
            "python -m photara_forge.dropper_single_view first"
        )
    scene = SceneGraph.from_dict(
        json.loads(scene_path.read_text(encoding="utf-8"))
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    parameter_values = summary["final_parameters"]
    allowed = {field.name for field in fields(DropperParameters)}
    parameters = DropperParameters(
        **{key: value for key, value in parameter_values.items() if key in allowed}
    )
    sections = int(scene.part("glass_tube").parameters.get("sections", 0))
    if sections < EXPECTED_SECTIONS:
        raise ValueError(
            f"final glass mesh has {sections} radial sections; need >= {EXPECTED_SECTIONS}"
        )
    bulb_sections = int(scene.part("blue_bulb").parameters.get("sections", 0))
    if bulb_sections < EXPECTED_SECTIONS:
        raise ValueError(
            f"final bulb mesh has {bulb_sections} radial sections; need >= {EXPECTED_SECTIONS}"
        )
    return scene, summary, parameters


def _tick_specs(parameters: DropperParameters) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    offset = float(parameters.stem_lateral_offset_m)
    for index, z in enumerate(np.arange(0.035, 0.176, 0.010)):
        radius = float(_stem_outer_radius(parameters, float(z)))
        major = index % 2 == 0
        specs.append(
            {
                "name": f"mark_tick_{index:02d}",
                "z_m": float(z),
                "outer_radius_m": radius,
                "axis_x_m": offset,
                "length_m": 0.0028 if major else 0.0015,
                "major": bool(major),
            }
        )
    return specs


def _write_ply(path: Path, vertices: np.ndarray, faces: list[list[int]]) -> None:
    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(vertices)}",
        "property float x",
        "property float y",
        "property float z",
        f"element face {len(faces)}",
        "property list uchar int vertex_indices",
        "end_header",
    ]
    lines.extend(
        f"{float(x):.9f} {float(y):.9f} {float(z):.9f}" for x, y, z in vertices
    )
    lines.extend(
        f"{len(face)} " + " ".join(str(int(i)) for i in face) for face in faces
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def _export_scene_assets(
    scene: SceneGraph, output_dir: Path
) -> tuple[dict[str, dict[str, Any]], dict[str, trimesh.Trimesh]]:
    assets_dir = output_dir / "blender_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    meshes = build_scene_meshes(scene)
    records: dict[str, dict[str, Any]] = {}
    for part_id, mesh in meshes.items():
        path = assets_dir / f"{part_id}.ply"
        mesh.export(str(path))
        records[part_id] = {
            "path": str(path.resolve()),
            "expected_vertices": int(len(mesh.vertices)),
            "expected_faces": int(len(mesh.faces)),
        }
    return records, meshes


def _software_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    final = summary["final_metrics"]
    combined = final["combined"]
    width = final["axial_width_profile"]
    return {
        "combined_iou": combined["iou"],
        "boundary_chamfer_mean_px": (
            None if combined["boundary"] is None else combined["boundary"]["chamfer_mean"]
        ),
        "boundary_p95_px": (
            None if combined["boundary"] is None else combined["boundary"]["p95"]
        ),
        "axial_width_mean_abs_error_px": (
            None if width is None else width["mean_abs_error_px"]
        ),
        "axial_width_mean_abs_error_mm": (
            None if width is None else width["mean_abs_error_mm"]
        ),
        "axial_width_p95_abs_error_px": (
            None if width is None else width["p95_abs_error_px"]
        ),
        "prediction_area_px": combined["silhouette"]["prediction_area"],
        "reference_area_px": combined["silhouette"]["reference_area"],
    }


def _build_config(
    output_dir: Path,
    scene: SceneGraph,
    summary: dict[str, Any],
    parameters: DropperParameters,
    assets: dict[str, dict[str, Any]],
    blender_executable: str | None,
) -> dict[str, Any]:
    us = scene.part("glass_tube")
    bs = scene.part("blue_bulb")
    glass_axis_x = float(us.transform["position"][0])
    glass_axis_y = float(us.transform["position"][1])
    tip_od = 2.0 * parameters.stem_tip_outer_radius_m
    tip_id = 2.0 * (parameters.stem_tip_outer_radius_m - parameters.glass_wall_m)
    return {
        "source_scene": str((output_dir / "scene.json").resolve()),
        "source_summary": str((output_dir / "summary.json").resolve()),
        "source_metrics": str((output_dir / "metrics.json").resolve()),
        "output_dir": str(output_dir.resolve()),
        "assets_dir": str((output_dir / "blender_assets").resolve()),
        "blender_executable": blender_executable,
        "sections": int(us.parameters["sections"]),
        "parameters": parameters.to_dict(),
        "objects": {
            "glass_tube": {
                **assets["glass_tube"],
                "axis_xy_m": [glass_axis_x, glass_axis_y],
                "role": "measured_object",
                "material": "glass",
            },
            "blue_bulb": {
                **assets["blue_bulb"],
                "axis_xy_m": [0.0, 0.0],
                "role": "measured_object",
                "material": "blue_rubber",
            },
        },
        "expected_dimensions": {
            "total_length_m": 0.25,
            "bulb_max_diameter_m": 0.035,
            "tip_outer_diameter_m": tip_od,
            "tip_bore_diameter_m": tip_id,
            "glass_wall_m": parameters.glass_wall_m,
            "bulb_bottom_z_m": float(parameters.stem_length_m),
            "glass_top_z_m": float(parameters.glass_length_m),
            "bulb_collar_height_m": float(
                parameters.bulb_neck_fraction * parameters.bulb_height_m
            ),
            "neck_outer_radius_m": float(parameters.bulb_neck_radius_m),
        },
        "marks": _tick_specs(parameters),
        "stage": {
            "backdrop_y_m": 0.45,
            "backdrop_z_m": 0.35,
            "backdrop_size_m": 3.0,
            "floor_z_m": -0.022,
            "floor_size_m": 3.0,
        },
        "render": {
            "beauty": {
                "resolution": [1200, 1600],
                "samples": 128,
                "camera_position": [0.30, -0.72, 0.32],
                "target": [0.0, 0.0, 0.125],
                "lens_mm": 68.0,
                "sensor_fit": "VERTICAL",
                "sensor_height_mm": 24.0,
                "stage_visible": True,
                "world_color": [0.006, 0.007, 0.009],
                "world_strength": 0.20,
                "exposure": -0.60,
                "tip_light": False,
            },
            "technical": {
                "resolution": [1200, 1600],
                "samples": 72,
                "camera_position": [0.0, -1.0, 0.125],
                "target": [0.0, 0.0, 0.125],
                "orthographic": True,
                "ortho_scale": 0.32,
                "stage_visible": False,
                "world_color": [0.50, 0.51, 0.53],
                "world_strength": 1.0,
                "exposure": -0.10,
                "tip_light": False,
            },
            "tip_closeup": {
                "resolution": [1000, 1000],
                "samples": 128,
                "camera_position": [0.028, -0.045, -0.035],
                "target": [0.002, 0.0, 0.0025],
                "lens_mm": 135.0,
                "sensor_fit": "HORIZONTAL",
                "sensor_width_mm": 36.0,
                "stage_visible": False,
                "world_color": [0.004, 0.005, 0.007],
                "world_strength": 0.18,
                "exposure": 0.0,
                "tip_light": True,
            },
        },
        "software_metrics": _software_metrics(summary),
        "measurement_scope": {
            "incl": ["glass_tube", "blue_bulb"],
            "excluded_name_prefixes": [
                "stage_",
                "mark_",
                "annotation_",
                "light_",
                "camera_",
            ],
            "note": "Stage, graduation ticks, lights and annotations never enter object measurements.",
        },
    }


SCRIPT_TEMPLATE = r'''"""Generated by photara_forge.blender_backend.dropper.

Imports the exact final PLY meshes, renders studio beauty/technical/tip views,
measures evaluated world vertices, and exports object OBJ/PLY.
"""
import bpy
import json
import math
import os
import sys
import traceback
import numpy as np
from mathutils import Vector

CONFIG = json.loads(r"""__CONFIG_JSON__""")
OUT = CONFIG["output_dir"]
GLASS_ID = "glass_tube"
BULB_ID = "blue_bulb"


def log(*args):
    print("PHOTARA_FORGE:", *args)


def set_input(node, names, value):
    for name in names:
        socket = node.inputs.get(name)
        if socket is not None:
            socket.default_value = value
            return socket
    log("WARN missing input", names)
    return None


def srgb_to_linear(value):
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def rgba(rgb, alpha=1.0):
    return (float(rgb[0]), float(rgb[1]), float(rgb[2]), float(alpha))


def make_material(name, base_color, roughness, *, ior=1.45,
                  transmission=0.0, metallic=0.0, coat=0.0, sheen=0.0):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    set_input(bsdf, ["Base Color"], rgba(base_color))
    set_input(bsdf, ["Roughness"], float(roughness))
    set_input(bsdf, ["IOR"], float(ior))
    set_input(bsdf, ["Metallic"], float(metallic))
    if transmission:
        set_input(bsdf, ["Transmission Weight", "Transmission"], float(transmission))
    if coat:
        set_input(bsdf, ["Coat Weight"], float(coat))
    if sheen:
        set_input(bsdf, ["Sheen Weight"], float(sheen))
    links.new(bsdf.outputs[0], output.inputs["Surface"])
    material.diffuse_color = rgba(base_color)
    return material, nodes, links, output, bsdf


def glass_material():
    material, nodes, links, output, bsdf = make_material(
        "glass_borosilicate", (0.94, 0.985, 1.0), 0.04,
        ior=1.47, transmission=1.0, coat=0.0,
    )
    set_input(bsdf, ["Specular IOR Level"], 0.5)
    # Very slight pale-cyan volume absorption.  The wall is 0.5 mm thick.
    absorption = nodes.new("ShaderNodeVolumeAbsorption")
    absorption.inputs["Color"].default_value = (0.82, 0.97, 0.96, 1.0)
    absorption.inputs["Density"].default_value = 35.0
    links.new(absorption.outputs[0], output.inputs["Volume"])
    return material


def rubber_material():
    base_srgb = (0.22, 0.47, 0.78)
    base = tuple(srgb_to_linear(c) for c in base_srgb)
    material, nodes, links, output, bsdf = make_material(
        "blue_rubber", base, 0.42, ior=1.46, coat=0.05, sheen=0.12,
    )
    set_input(bsdf, ["Specular IOR Level"], 0.38)
    set_input(bsdf, ["Sheen Roughness"], 0.55)
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 210.0
    noise.inputs["Detail"].default_value = 2.5
    noise.inputs["Roughness"].default_value = 0.62
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.12
    bump.inputs["Distance"].default_value = 0.00012
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return material


def stage_material():
    material, nodes, links, output, bsdf = make_material(
        "studio_neutral_warm_grey", (0.030, 0.031, 0.034), 0.68,
        ior=1.45, sheen=0.0,
    )
    return material


def mark_material():
    material, nodes, links, output, bsdf = make_material(
        "graduation_ink", (0.012, 0.014, 0.018), 0.48, ior=1.45,
    )
    return material


def import_ply(part_id, record):
    bpy.ops.wm.ply_import(filepath=record["path"])
    selected = [obj for obj in bpy.context.selected_objects if obj.type == "MESH"]
    if len(selected) != 1:
        raise RuntimeError("expected one imported mesh for " + part_id)
    obj = selected[0]
    obj.name = part_id
    obj.data.name = part_id + "_mesh"
    # Smooth the curved walls without changing evaluated vertices or the
    # measured silhouette; keep planar annular rims and caps flat.
    for polygon in obj.data.polygons:
        polygon.use_smooth = abs(polygon.normal.z) < 0.999
    if len(obj.data.vertices) != record["expected_vertices"]:
        raise RuntimeError("vertex count mismatch for " + part_id)
    if len(obj.data.polygons) != record["expected_faces"]:
        raise RuntimeError("face count mismatch for " + part_id)
    obj.select_set(False)
    log("imported", part_id, len(obj.data.vertices), "verts", len(obj.data.polygons), "faces")
    return obj


def evaluated_world(obj):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    mesh = eval_obj.to_mesh()
    matrix = eval_obj.matrix_world
    vertices = [matrix @ vertex.co for vertex in mesh.vertices]
    faces = [list(poly.vertices) for poly in mesh.polygons]
    eval_obj.to_mesh_clear()
    return vertices, faces


def face_edges(faces):
    edges = set()
    for face in faces:
        count = len(face)
        for index in range(count):
            a = int(face[index])
            b = int(face[(index + 1) % count])
            edges.add((min(a, b), max(a, b)))
    return edges


def write_ply(path, vertices, faces):
    with open(path, "w", encoding="ascii", newline="\n") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write("element vertex %d\n" % len(vertices))
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write("element face %d\n" % len(faces))
        handle.write("property list uchar int vertex_indices\nend_header\n")
        for v in vertices:
            handle.write("%.9f %.9f %.9f\n" % (v.x, v.y, v.z))
        for face in faces:
            handle.write("%d %s\n" % (len(face), " ".join(str(int(i)) for i in face)))


def write_obj(path, vertices, faces, title):
    with open(path, "w", encoding="ascii", newline="\n") as handle:
        handle.write("# %s\n" % title)
        handle.write("# world-space evaluated Blender vertices (metres)\n")
        for v in vertices:
            handle.write("v %.9f %.9f %.9f\n" % (v.x, v.y, v.z))
        for face in faces:
            handle.write("f %s\n" % " ".join(str(int(i) + 1) for i in face))


def point_inside_object(obj, world_point):
    inverse = obj.matrix_world.inverted()
    origin = inverse @ world_point
    direction = Vector((0.0, 0.0, 1.0))
    hits = 0
    for _ in range(32):
        hit, location, normal, index = obj.ray_cast(origin, direction, distance=1.0)
        if not hit:
            break
        hits += 1
        origin = location + direction * 1.0e-7
    return hits % 2 == 1


def make_tick(spec, material, collection):
    axis_x = float(spec["axis_x_m"])
    radius = float(spec["outer_radius_m"]) + 0.00007
    z = float(spec["z_m"])
    half_angle = float(spec["length_m"]) / (2.0 * radius)
    half_height = 0.00011
    segments = 6
    vertices = []
    for index in range(segments + 1):
        angle = -half_angle + 2.0 * half_angle * index / segments
        x = axis_x + radius * math.sin(angle)
        y = -radius * math.cos(angle)
        vertices.append((x, y, z - half_height))
        vertices.append((x, y, z + half_height))
    faces = []
    for index in range(segments):
        a = 2 * index
        faces.append((a, a + 1, a + 3, a + 2))
    mesh = bpy.data.meshes.new(spec["name"] + "_mesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(spec["name"], mesh)
    collection.objects.link(obj)
    obj.data.materials.append(material)
    obj.hide_render = False
    return obj


def make_stage(stage_cfg, material, collection):
    floor = bpy.data.meshes.new("stage_floor_mesh")
    size = float(stage_cfg["floor_size_m"])
    z = float(stage_cfg["floor_z_m"])
    floor.from_pydata(
        [(-size / 2, -size / 2, z), (size / 2, -size / 2, z),
         (size / 2, size / 2, z), (-size / 2, size / 2, z)],
        [], [(0, 1, 2, 3)],
    )
    floor.update()
    floor_obj = bpy.data.objects.new("stage_floor", floor)
    collection.objects.link(floor_obj)
    floor_obj.data.materials.append(material)

    backdrop = bpy.data.meshes.new("stage_backdrop_mesh")
    bsize = float(stage_cfg["backdrop_size_m"])
    by = float(stage_cfg["backdrop_y_m"])
    bz = float(stage_cfg["backdrop_z_m"])
    backdrop.from_pydata(
        [(-bsize / 2, by, bz - bsize / 2), (bsize / 2, by, bz - bsize / 2),
         (bsize / 2, by, bz + bsize / 2), (-bsize / 2, by, bz + bsize / 2)],
        [], [(0, 1, 2, 3)],
    )
    backdrop.update()
    backdrop_obj = bpy.data.objects.new("stage_backdrop", backdrop)
    collection.objects.link(backdrop_obj)
    backdrop_obj.data.materials.append(material)
    return [floor_obj, backdrop_obj]


def add_area_light(name, location, target, size, energy, color, collection, shape="DISK", size_y=None):
    data = bpy.data.lights.new(name, type="AREA")
    data.shape = shape
    data.size = float(size)
    if size_y is not None:
        data.size_y = float(size_y)
    data.energy = float(energy)
    data.color = tuple(float(c) for c in color)
    obj = bpy.data.objects.new(name, data)
    collection.objects.link(obj)
    obj.location = location
    obj.rotation_euler = (Vector(target) - Vector(location)).to_track_quat("-Z", "Y").to_euler()
    return obj


def add_camera(name, cfg, collection):
    data = bpy.data.cameras.new(name + "_data")
    data.clip_start = 0.0005
    data.clip_end = 20.0
    if cfg.get("orthographic"):
        data.type = "ORTHO"
        data.ortho_scale = float(cfg["ortho_scale"])
    else:
        data.type = "PERSP"
        data.lens = float(cfg["lens_mm"])
        data.sensor_fit = cfg.get("sensor_fit", "AUTO")
        if data.sensor_fit == "VERTICAL":
            data.sensor_height = float(cfg.get("sensor_height_mm", 24.0))
        elif data.sensor_fit == "HORIZONTAL":
            data.sensor_width = float(cfg.get("sensor_width_mm", 36.0))
    obj = bpy.data.objects.new(name, data)
    collection.objects.link(obj)
    obj.location = tuple(float(v) for v in cfg["camera_position"])
    target = Vector(tuple(float(v) for v in cfg["target"]))
    if cfg.get("technical_front"):
        obj.rotation_euler = (math.pi / 2.0, 0.0, 0.0)
    else:
        direction = target - Vector(obj.location)
        obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return obj


def configure_cycles():
    try:
        bpy.ops.preferences.addon_enable(module="cycles")
    except Exception as exc:
        log("cycles addon enable warning", exc)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.max_bounces = 16
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 8
    scene.cycles.transmission_bounces = 16
    scene.cycles.transparent_max_bounces = 16
    scene.cycles.volume_bounces = 4
    scene.render.use_persistent_data = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    preferences = bpy.context.preferences.addons["cycles"].preferences
    try:
        preferences.compute_device_type = "OPTIX"
        preferences.get_devices()
        for device in preferences.devices:
            device.use = device.type in {"OPTIX", "CUDA"}
        log("GPU devices", [(d.name, d.type, d.use) for d in preferences.devices])
    except Exception as exc:
        log("OPTIX setup failed, falling back to CPU", exc)
        scene.cycles.device = "CPU"


def set_world(color, strength):
    world = bpy.context.scene.world
    if world is None:
        world = bpy.data.worlds.new("World")
        bpy.context.scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    if background is None:
        nodes = world.node_tree.nodes
        nodes.clear()
        background = nodes.new("ShaderNodeBackground")
        output = nodes.new("ShaderNodeOutputWorld")
        world.node_tree.links.new(background.outputs[0], output.inputs[0])
    background.inputs["Color"].default_value = rgba(color)
    background.inputs["Strength"].default_value = float(strength)


def render_view(view_name, cfg, camera, stage_objects, tip_light, output_path):
    scene = bpy.context.scene
    scene.camera = camera
    scene.render.resolution_x = int(cfg["resolution"][0])
    scene.render.resolution_y = int(cfg["resolution"][1])
    scene.render.resolution_percentage = 100
    scene.cycles.samples = int(cfg["samples"])
    scene.render.filepath = output_path
    scene.view_settings.exposure = float(cfg.get("exposure", 0.0))
    set_world(cfg["world_color"], cfg["world_strength"])
    for obj in stage_objects:
        obj.hide_render = not bool(cfg["stage_visible"])
    tip_light.hide_render = not bool(cfg["tip_light"])
    log("rendering", view_name, cfg["resolution"], "samples", cfg["samples"])
    bpy.ops.render.render(write_still=True)
    if not os.path.exists(output_path):
        raise RuntimeError("render missing: " + output_path)
    log("rendered", output_path)


def main():
    os.makedirs(OUT, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    configure_cycles()
    collection = scene.collection

    objects = {}
    for part_id in (GLASS_ID, BULB_ID):
        objects[part_id] = import_ply(part_id, CONFIG["objects"][part_id])
    glass_obj = objects[GLASS_ID]
    bulb_obj = objects[BULB_ID]

    glass_mat = glass_material()
    rubber_mat = rubber_material()
    stage_mat = stage_material()
    ink_mat = mark_material()
    glass_obj.data.materials.append(glass_mat)
    bulb_obj.data.materials.append(rubber_mat)

    mark_objects = [make_tick(spec, ink_mat, collection) for spec in CONFIG["marks"]]
    stage_objects = make_stage(CONFIG["stage"], stage_mat, collection)

    lights = {
        "light_key": add_area_light(
            "light_key", (-0.50, -0.55, 0.46), (0.0, 0.0, 0.13),
            0.45, 42.0, (1.0, 0.95, 0.88), collection,
            shape="RECTANGLE", size_y=1.25,
        ),
        "light_fill": add_area_light(
            "light_fill", (0.50, -0.42, 0.24), (0.0, 0.0, 0.13),
            0.70, 12.0, (0.82, 0.91, 1.0), collection,
            shape="RECTANGLE", size_y=0.95,
        ),
        "light_rim": add_area_light(
            "light_rim", (0.06, 0.42, 0.58), (0.0, 0.0, 0.17),
            0.30, 55.0, (0.80, 0.90, 1.0), collection,
            shape="RECTANGLE", size_y=1.30,
        ),
        "light_tip": add_area_light(
            "light_tip", (0.075, -0.095, -0.095), (0.001, 0.0, 0.002),
            0.09, 7.0, (0.90, 0.96, 1.0), collection, shape="DISK",
        ),
    }
    tip_light = lights["light_tip"]

    cameras = {}
    for name in ("beauty", "technical", "tip_closeup"):
        cfg = dict(CONFIG["render"][name])
        if name == "technical":
            cfg["technical_front"] = True
        cameras[name] = add_camera("camera_" + name, cfg, collection)

    # Measure evaluated object geometry only (no stage/marks).
    glass_vertices, glass_faces = evaluated_world(glass_obj)
    bulb_vertices, bulb_faces = evaluated_world(bulb_obj)
    glass_xyz = np.array([[v.x, v.y, v.z] for v in glass_vertices])
    bulb_xyz = np.array([[v.x, v.y, v.z] for v in bulb_vertices])
    axis_x, axis_y = CONFIG["objects"][GLASS_ID]["axis_xy_m"]
    glass_radial = np.linalg.norm(
        glass_xyz[:, :2] - np.array([axis_x, axis_y]), axis=1
    )
    z_min = float(glass_xyz[:, 2].min())
    z_max = float(glass_xyz[:, 2].max())
    bulb_bottom = float(bulb_xyz[:, 2].min())
    bulb_top = float(bulb_xyz[:, 2].max())
    tip_mask = np.isclose(glass_xyz[:, 2], z_min, atol=1e-6)
    top_mask = np.isclose(glass_xyz[:, 2], z_max, atol=1e-6)
    tip_outer = float(glass_radial[tip_mask].max())
    tip_bore = float(glass_radial[tip_mask].min())
    top_outer = float(glass_radial[top_mask].max())
    top_bore = float(glass_radial[top_mask].min())
    glass_edges = face_edges(glass_faces)
    bulb_edges = face_edges(bulb_faces)
    glass_chi = len(glass_faces) - len(glass_edges) + len(glass_vertices)
    bulb_chi = len(bulb_faces) - len(bulb_edges) + len(bulb_vertices)
    axis_vertex_count = int(np.count_nonzero(glass_radial < 1e-7))
    total_length = float(max(z_max, bulb_top) - min(z_min, bulb_bottom))
    bulb_radius = float(np.linalg.norm(bulb_xyz[:, :2], axis=1).max())

    # Bore ray test in glass-local space: a ray on the bore axis must miss.
    inverse = glass_obj.matrix_world.inverted()
    ray_origin = inverse @ Vector((axis_x, axis_y, z_min - 0.01))
    ray_direction = inverse.to_3x3() @ Vector((0.0, 0.0, 1.0))
    ray_direction.normalize()
    bore_hit, bore_location, bore_normal, bore_face = glass_obj.ray_cast(
        ray_origin, ray_direction, distance=1.0
    )
    bore_ray_hits = 1 if bore_hit else 0

    inserted = glass_xyz[glass_xyz[:, 2] > bulb_bottom + 1e-7]
    if len(inserted):
        inserted_radial = np.linalg.norm(inserted[:, :2], axis=1)
        max_inserted_radial = float(inserted_radial.max())
        inside_count = 0
        for point in inserted:
            if point_inside_object(bulb_obj, Vector((float(point[0]), float(point[1]), float(point[2])))):
                inside_count += 1
        inside_fraction = inside_count / float(len(inserted))
    else:
        max_inserted_radial = 0.0
        inside_count = 0
        inside_fraction = 0.0
    collar_height = float(CONFIG["expected_dimensions"]["bulb_collar_height_m"])
    insertion_depth = float(z_max - bulb_bottom)
    slab = bulb_xyz[
        (bulb_xyz[:, 2] >= bulb_bottom - 1e-7)
        & (bulb_xyz[:, 2] <= bulb_bottom + max(insertion_depth, collar_height) + 1e-7)
    ]
    neck_outer = float(np.linalg.norm(slab[:, :2], axis=1).max()) if len(slab) else 0.0
    clearance = float(neck_outer - max_inserted_radial)
    insertion_within_collar = 0.0 < insertion_depth <= collar_height + 1e-6
    attachment_ok = bool(
        insertion_depth > 0.0
        and insertion_within_collar
        and clearance >= 0.0002
        and inside_fraction >= 0.999
    )
    lateral_offset = float(axis_x)
    offset_contained = bool(abs(lateral_offset) <= 1e-9 or (attachment_ok and inside_fraction >= 0.999 and clearance >= 0.0002))

    unique_z = np.unique(np.round(glass_xyz[:, 2], 9))
    outer_by_z = np.array([
        float(glass_radial[np.isclose(glass_xyz[:, 2], z, atol=1e-7)].max())
        for z in unique_z
    ])
    inner_by_z = np.array([
        float(glass_radial[np.isclose(glass_xyz[:, 2], z, atol=1e-7)].min())
        for z in unique_z
    ])
    mark_records = []
    for obj, spec in zip(mark_objects, CONFIG["marks"]):
        mark_vertices, _ = evaluated_world(obj)
        mark_xyz = np.array([[v.x, v.y, v.z] for v in mark_vertices])
        mark_radial = np.linalg.norm(
            mark_xyz[:, :2] - np.array([axis_x, axis_y]), axis=1
        )
        z_mark = float(spec["z_m"])
        outer_at = float(np.interp(z_mark, unique_z, outer_by_z))
        bore_at = float(np.interp(z_mark, unique_z, inner_by_z))
        mark_min = float(mark_radial.min())
        mark_records.append({
            "name": spec["name"],
            "z_m": z_mark,
            "mark_min_radial_m": mark_min,
            "glass_outer_radius_at_z_m": outer_at,
            "glass_bore_radius_at_z_m": bore_at,
            "clear_of_outer_wall": bool(mark_min > outer_at + 0.00002),
            "clear_of_bore": bool(mark_min > bore_at + 0.0001),
        })
    marks_clear = bool(
        len(mark_records) == 0
        or all(
            record["clear_of_outer_wall"] and record["clear_of_bore"]
            for record in mark_records
        )
    )
    mark_min_radial = min(
        (record["mark_min_radial_m"] for record in mark_records), default=0.0
    )
    mark_min_z = min((record["z_m"] for record in mark_records), default=0.0)

    # Export only measured object geometry.
    export_dir = os.path.join(OUT, "object_exports")
    os.makedirs(export_dir, exist_ok=True)
    for part_id, verts, faces in (
        (GLASS_ID, glass_vertices, glass_faces),
        (BULB_ID, bulb_vertices, bulb_faces),
    ):
        write_obj(os.path.join(export_dir, part_id + ".obj"), verts, faces, part_id)
        write_ply(os.path.join(export_dir, part_id + ".ply"), verts, faces)
    combined_vertices = glass_vertices + bulb_vertices
    offset = len(glass_vertices)
    combined_faces = glass_faces + [
        [int(i) + offset for i in face] for face in bulb_faces
    ]
    write_obj(
        os.path.join(export_dir, "dropper_object.obj"),
        combined_vertices,
        combined_faces,
        "dropper_object (glass_tube + blue_bulb)",
    )
    write_ply(
        os.path.join(export_dir, "dropper_object.ply"),
        combined_vertices,
        combined_faces,
    )

    dimension_check = {
        "status": "passed" if (
            abs(total_length - 0.25) <= 1e-5
            and abs(2.0 * bulb_radius - 0.035) <= 1e-5
            and tip_bore > 1e-6
            and top_bore > 1e-6
            and glass_chi == 0
            and axis_vertex_count == 0
            and bore_ray_hits == 0
            and attachment_ok
            and marks_clear
        ) else "failed",
        "blender_version": bpy.app.version_string,
        "measurement_scope": CONFIG["measurement_scope"],
        "sections": int(CONFIG["sections"]),
        "mesh_import": {
            "glass_tube": {
                "vertices": int(len(glass_vertices)),
                "faces": int(len(glass_faces)),
                "expected_vertices": int(CONFIG["objects"][GLASS_ID]["expected_vertices"]),
                "expected_faces": int(CONFIG["objects"][GLASS_ID]["expected_faces"]),
            },
            "blue_bulb": {
                "vertices": int(len(bulb_vertices)),
                "faces": int(len(bulb_faces)),
                "expected_vertices": int(CONFIG["objects"][BULB_ID]["expected_vertices"]),
                "expected_faces": int(CONFIG["objects"][BULB_ID]["expected_faces"]),
            },
        },
        "object_dimensions": {
            "total_length_m": total_length,
            "bulb_max_diameter_m": 2.0 * bulb_radius,
            "glass_length_m": z_max - z_min,
            "glass_min_z_m": z_min,
            "glass_max_z_m": z_max,
            "bulb_bottom_z_m": bulb_bottom,
            "bulb_top_z_m": bulb_top,
        },
        "tip_and_bore": {
            "tip_outer_diameter_m": 2.0 * tip_outer,
            "tip_bore_diameter_m": 2.0 * tip_bore,
            "tip_wall_m": tip_outer - tip_bore,
            "top_outer_diameter_m": 2.0 * top_outer,
            "top_bore_diameter_m": 2.0 * top_bore,
            "glass_euler_characteristic": int(glass_chi),
            "glass_vertex_axis_count": axis_vertex_count,
            "bore_ray_hits": int(bore_ray_hits),
            "open_bore_both_ends": bool(
                tip_bore > 1e-6 and top_bore > 1e-6
                and glass_chi == 0 and axis_vertex_count == 0 and bore_ray_hits == 0
            ),
        },
        "attachment": {
            "glass_top_z_m": z_max,
            "bulb_bottom_z_m": bulb_bottom,
            "insertion_depth_m": insertion_depth,
            "bulb_collar_height_m": collar_height,
            "bulb_neck_outer_radius_m": neck_outer,
            "max_inserted_glass_radial_m": max_inserted_radial,
            "radial_clearance_m": clearance,
            "inserted_glass_vertices": int(len(inserted)),
            "inserted_vertices_inside_bulb": int(inside_count),
            "inserted_inside_fraction": inside_fraction,
            "insertion_within_collar": bool(insertion_within_collar),
            "lateral_offset_m": lateral_offset,
            "lateral_offset_contained": offset_contained,
            "attachment_ok": attachment_ok,
        },
        "bulb": {
            "euler_characteristic": int(bulb_chi),
        },
        "marks": {
            "count": len(mark_objects),
            "min_radial_distance_m": mark_min_radial,
            "min_z_m": mark_min_z,
            "clear_of_bore_and_wall": marks_clear,
            "excluded_from_object_measurements": True,
            "per_tick": mark_records,
        },
        "software_evaluation": CONFIG["software_metrics"],
        "source_scene": CONFIG["source_scene"],
        "source_metrics": CONFIG["source_metrics"],
        "exports": {
            "object_obj": os.path.join(export_dir, "dropper_object.obj"),
            "object_ply": os.path.join(export_dir, "dropper_object.ply"),
            "glass_obj": os.path.join(export_dir, "glass_tube.obj"),
            "glass_ply": os.path.join(export_dir, "glass_tube.ply"),
            "bulb_obj": os.path.join(export_dir, "blue_bulb.obj"),
            "bulb_ply": os.path.join(export_dir, "blue_bulb.ply"),
        },
    }
    with open(os.path.join(OUT, "dimension_check.json"), "w", encoding="utf-8") as handle:
        json.dump(dimension_check, handle, indent=2)

    beauty_cfg = CONFIG["render"]["beauty"]
    technical_cfg = CONFIG["render"]["technical"]
    tip_cfg = CONFIG["render"]["tip_closeup"]
    render_view("beauty", beauty_cfg, cameras["beauty"], stage_objects, tip_light,
                os.path.join(OUT, "beauty.png"))
    render_view("technical", technical_cfg, cameras["technical"], stage_objects, tip_light,
                os.path.join(OUT, "technical.png"))
    render_view("tip_closeup", tip_cfg, cameras["tip_closeup"], stage_objects, tip_light,
                os.path.join(OUT, "tip_closeup.png"))

    # Save the blend with beauty presentation active.
    scene.camera = cameras["beauty"]
    scene.render.resolution_x = int(beauty_cfg["resolution"][0])
    scene.render.resolution_y = int(beauty_cfg["resolution"][1])
    scene.view_settings.exposure = float(beauty_cfg.get("exposure", 0.0))
    set_world(beauty_cfg["world_color"], beauty_cfg["world_strength"])
    for obj in stage_objects:
        obj.hide_render = False
    tip_light.hide_render = True
    scene.render.filepath = os.path.join(OUT, "beauty.png")
    blend_path = os.path.join(OUT, "dropper.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    log("saved blend", blend_path)
    print("PHOTARA_FORGE_BLENDER_DONE", blend_path)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
'''


def _annotate_technical(path: Path, dimension_check: dict[str, Any]) -> None:
    if not path.exists():
        return
    dims = dimension_check["object_dimensions"]
    tip = dimension_check["tip_and_bore"]
    image = Image.open(path).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    try:
        font_title = ImageFont.truetype("arial.ttf", 34)
        font_body = ImageFont.truetype("arial.ttf", 26)
        font_note = ImageFont.truetype("arial.ttf", 17)
    except OSError:
        font_title = font_body = font_note = ImageFont.load_default()
    width, height = image.size
    box = (36, 34, 488, 372)
    draw.rounded_rectangle(box, radius=16, fill=(15, 20, 26, 195))
    draw.text((58, 54), "DROPPER / TECHNICAL", font=font_title, fill=(238, 242, 245, 255))
    lines = [
        f"OAL  {dims['total_length_m'] * 1000:.2f} mm",
        f"Bulb max Ø  {dims['bulb_max_diameter_m'] * 1000:.2f} mm",
        f"Tip OD  {tip['tip_outer_diameter_m'] * 1000:.2f} mm",
        f"Bore Ø  {tip['tip_bore_diameter_m'] * 1000:.2f} mm",
        f"Wall  {tip['tip_wall_m'] * 1000:.2f} mm",
    ]
    for index, line in enumerate(lines):
        draw.text((60, 122 + index * 38), line, font=font_body, fill=(220, 229, 236, 255))
    draw.text(
        (60, 322),
        "Evaluated Blender vertices; glass + bulb only.",
        font=font_note,
        fill=(168, 181, 192, 255),
    )
    Image.alpha_composite(image, overlay).convert("RGB").save(path)


def _annotate_tip(path: Path, dimension_check: dict[str, Any]) -> None:
    if not path.exists():
        return
    tip = dimension_check["tip_and_bore"]
    image = Image.open(path).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except OSError:
        font = ImageFont.load_default()
    width, height = image.size
    text_1 = "Open annular tip"
    text_2 = (
        f"OD {tip['tip_outer_diameter_m'] * 1000:.2f} mm"
        f"  ·  bore Ø {tip['tip_bore_diameter_m'] * 1000:.2f} mm"
    )
    draw.rounded_rectangle(
        (26, height - 118, 430, height - 26),
        radius=12,
        fill=(8, 12, 16, 180),
    )
    draw.text((44, height - 104), text_1, font=font, fill=(226, 235, 242, 255))
    draw.text((44, height - 68), text_2, font=font, fill=(200, 214, 225, 255))
    Image.alpha_composite(image, overlay).convert("RGB").save(path)


def export_and_render(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    *,
    blender_bin: str | None = BLENDER_DEFAULT,
    run_blender: bool = True,
    timeout: float = 1800.0,
) -> dict[str, Any]:
    output_dir = Path(output_dir).resolve()
    protected = PROTECTED_OUTPUT_DIR.resolve()
    if output_dir == protected or protected in output_dir.parents:
        raise ValueError(f"refusing to write into protected prior outputs: {output_dir}")
    scene, summary, parameters = _load_final(output_dir)
    assets, _ = _export_scene_assets(scene, output_dir)
    executable = find_blender_executable(blender_bin)
    config = _build_config(
        output_dir, scene, summary, parameters, assets, executable
    )
    config_path = output_dir / "dropper_blender_config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    script = SCRIPT_TEMPLATE.replace(
        "__CONFIG_JSON__", json.dumps(config, indent=2)
    )
    script_path = output_dir / "build_dropper_scene.py"
    script_path.write_text(script, encoding="utf-8")
    launch_sh = output_dir / "launch_blender.sh"
    launch_sh.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        f'"{executable or blender_bin}" --background --factory-startup '
        f'--python "{script_path}" 2>&1 | tee "{output_dir / "blender.log"}"\n',
        encoding="utf-8",
    )
    launch_bat = output_dir / "launch_blender.bat"
    launch_bat.write_text(
        "@echo off\r\n"
        f'"{executable or blender_bin}" --background --factory-startup '
        f'--python "{script_path}" > "{output_dir / "blender.log"}" 2>&1\r\n',
        encoding="utf-8",
    )
    manifest: dict[str, Any] = {
        "status": "script_written",
        "scene": str(output_dir / "scene.json"),
        "sections": config["sections"],
        "blender": executable,
        "config": str(config_path),
        "script": str(script_path),
        "launch": [str(launch_sh), str(launch_bat)],
        "expected_outputs": {
            "blend": str(output_dir / "dropper.blend"),
            "beauty": str(output_dir / "beauty.png"),
            "technical": str(output_dir / "technical.png"),
            "tip_closeup": str(output_dir / "tip_closeup.png"),
            "dimension_check": str(output_dir / "dimension_check.json"),
            "object_exports": str(output_dir / "object_exports"),
        },
    }
    if run_blender:
        if executable is None:
            raise FileNotFoundError("Blender executable was not found")
        execution = run_blender_script(
            script_path,
            blender_bin=executable,
            timeout=timeout,
            log_path=output_dir / "blender.log",
        )
        manifest["status"] = execution["status"]
        manifest["execution"] = {
            key: value
            for key, value in execution.items()
            if key not in {"log", "command"}
        }
        manifest["command"] = execution["command"]
        dimension_path = output_dir / "dimension_check.json"
        if dimension_path.exists():
            dimension_check = json.loads(dimension_path.read_text(encoding="utf-8"))
            _annotate_technical(output_dir / "technical.png", dimension_check)
            _annotate_tip(output_dir / "tip_closeup.png", dimension_check)
            manifest["dimension_check"] = dimension_check
        manifest["artifacts"] = {
            name: str(output_dir / name)
            for name in (
                "dropper.blend", "beauty.png", "technical.png",
                "tip_closeup.png", "dimension_check.json",
            )
            if (output_dir / name).exists()
        }
        provenance_path = output_dir / "provenance.json"
        if provenance_path.exists():
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            provenance["blender_presentation"] = {
                "executed": True,
                "status": manifest.get("status"),
                "blender_version": (
                    dimension_check.get("blender_version")
                    if dimension_path.exists()
                    else None
                ),
                "sections": int(config["sections"]),
                "same_final_meshes": True,
                "no_modifiers_on_measured_objects": True,
                "materials": {
                    "glass": {
                        "transmission": 1.0,
                        "roughness": 0.04,
                        "ior": 1.47,
                        "absorption": "very slight pale-cyan volume absorption",
                    },
                    "blue_rubber": {
                        "roughness": 0.42,
                        "microtexture": "noise bump",
                    },
                },
                "blend": str(output_dir / "dropper.blend"),
                "beauty": str(output_dir / "beauty.png"),
                "technical": str(output_dir / "technical.png"),
                "tip_closeup": str(output_dir / "tip_closeup.png"),
                "dimension_check": str(output_dir / "dimension_check.json"),
                "object_exports": str(output_dir / "object_exports"),
                "measurement_scope": (
                    dimension_check.get("measurement_scope")
                    if dimension_path.exists()
                    else config["measurement_scope"]
                ),
                "reproducible_launch": [
                    str(output_dir / "launch_blender.sh"),
                    str(output_dir / "launch_blender.bat"),
                ],
                "config": str(config_path),
                "script": str(script_path),
            }
            provenance_path.write_text(
                json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
            )
    (output_dir / "blender_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render and measure the final dropper with Blender Cycles."
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--blender", default=BLENDER_DEFAULT)
    parser.add_argument("--no-run", action="store_true")
    parser.add_argument("--timeout", type=float, default=1800.0)
    args = parser.parse_args(argv)
    manifest = export_and_render(
        args.output_dir,
        blender_bin=args.blender,
        run_blender=not args.no_run,
        timeout=args.timeout,
    )
    print(json.dumps(manifest, indent=2)[:12000])
    return 0 if manifest.get("status") in {"script_written", "completed"} else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
