"""Versioned configuration; all physical values and scene bindings are explicit."""
from __future__ import annotations

import copy
import math
import re
from pathlib import Path

import numpy as np

from .io import matrix, read_json, resolve_path

ROLES = {"fixed", "kinematic", "slider", "free"}


def positive(value, name, *, zero=False):
    result = float(value)
    if not math.isfinite(result) or (result < 0 if zero else result <= 0):
        raise ValueError(f"{name} must be {'nonnegative' if zero else 'positive'} and finite")
    return result


def load_config(path):
    path = Path(path).resolve()
    c = copy.deepcopy(read_json(path))
    if c.get("schema_version") != 1:
        raise ValueError("video-sim schema_version must be 1")
    base = path.parent
    for key in ("scene_blend", "urdf", "calibration", "visual_review"):
        if c.get(key):
            c[key] = resolve_path(c[key], base)
    for section, keys in {"recording": ("joint_states",), "base_motion": ("path",),
                          "trajectory": ("path",), "runtime": ("source_root", "native_dir")}.items():
        for key in keys:
            if c.get(section, {}).get(key):
                c[section][key] = resolve_path(c[section][key], base)
    for key in ("blender", "physics_python", "ffmpeg", "ffprobe"):
        value = c.get("runtime", {}).get(key)
        if value and ("/" in value or "\\" in value or "$" in value or "%" in value):
            c["runtime"][key] = resolve_path(value, base)
    if "evidence" in c:
        c["evidence"] = [resolve_path(p, base) for p in c["evidence"]]
    for key in ("dll_directories", "python_paths"):
        if c.get("runtime", {}).get(key):
            c["runtime"][key] = [resolve_path(v, base) for v in c["runtime"][key]]
    for camera in c.get("cameras", []):
        for key in ("timestamps", "frames_root", "video"):
            if camera.get(key):
                camera[key] = resolve_path(camera[key], base)
    validate_config(c)
    return c


def validate_config(c):
    if not c.get("scene_blend"):
        raise ValueError("scene_blend is required; reuse a reviewed scene, do not synthesize a blockout")
    positive(c.setdefault("timeline", {}).setdefault("fps", 30), "timeline.fps")
    if not float(c["timeline"]["fps"]).is_integer():
        raise ValueError("timeline.fps currently requires integer fps")
    if c["timeline"].get("frames") is not None and (
            not isinstance(c["timeline"]["frames"], int) or c["timeline"]["frames"] < 2):
        raise ValueError("timeline.frames must be an integer >= 2")
    c.setdefault("timeline", {}).setdefault("reference_camera", None)
    bodies = c.get("bodies", [])
    ids = [b.get("id", "") for b in bodies]
    if not bodies or len(ids) != len(set(ids)) or any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", v) for v in ids):
        raise ValueError("bodies require unique ASCII IDs")
    for body in bodies:
        if body.get("role") not in ROLES or not body.get("object"):
            raise ValueError(f"Body {body['id']} needs an object and role in {sorted(ROLES)}")
        if body["role"] in {"free", "slider"}:
            positive(body.get("mass_kg", 0), f"{body['id']}.mass_kg")
        collision = body.get("collision", {"type": "mesh"})
        if collision.get("type", "mesh") not in {"mesh", "convex_hull", "box"}:
            raise ValueError("Collision proxy must be mesh, convex_hull or box")
        if collision.get("type") == "box":
            lo, hi = np.asarray(collision.get("min")), np.asarray(collision.get("max"))
            if lo.shape != (3,) or hi.shape != (3,) or not np.isfinite([lo, hi]).all() or np.any(hi <= lo):
                raise ValueError(f"{body['id']}: collision box requires finite min < max")
    driven = set()
    for drive in c.get("drives", []):
        if drive.get("body") not in ids or drive.get("parent") not in ids or drive["body"] == drive["parent"]:
            raise ValueError("Drive must bind distinct declared body/parent IDs")
        if drive["body"] in driven:
            raise ValueError("A slider can have only one drive")
        driven.add(drive["body"])
        child = bodies[ids.index(drive["body"])]
        parent = bodies[ids.index(drive["parent"])]
        if child["role"] != "slider" or parent["role"] != "kinematic":
            raise ValueError("Current adapter requires slider children and a kinematic parent")
        axis = np.asarray(drive.get("axis_parent"), dtype=float)
        if axis.shape != (3,) or not np.isfinite(axis).all() or not np.isclose(np.linalg.norm(axis), 1):
            raise ValueError("axis_parent must be a unit 3-vector")
        limits = np.asarray(drive.get("limits_m"), dtype=float)
        if limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] >= limits[1]:
            raise ValueError("limits_m must be [lower, upper] in prismatic relative coordinates")
        for name in ("closure", "force"):
            schedule = drive.get(name)
            if schedule:
                start, end = float(schedule["start_s"]), float(schedule["end_s"])
                if not np.isfinite([start, end, schedule["value"]]).all() or end <= start or start < 0:
                    raise ValueError(f"{name} requires 0 <= start_s < end_s and a finite value")
    if driven != {b["id"] for b in bodies if b["role"] == "slider"}:
        raise ValueError("Every slider requires exactly one drive")
    for pair in c.get("collision_exclusions", []):
        if len(pair) != 2 or any(v not in ids for v in pair) or pair[0] == pair[1]:
            raise ValueError("collision_exclusions must contain two distinct declared IDs")
    cameras = c.get("cameras", [])
    names = [camera["id"] for camera in cameras]
    if len(names) != len(set(names)) or any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", n) for n in names):
        raise ValueError("Camera IDs must be unique ASCII identifiers")
    if cameras and c["timeline"]["reference_camera"] not in names:
        raise ValueError("timeline.reference_camera must name a camera")
    physics = c.setdefault("physics", {})
    hz = positive(physics.setdefault("hz", 300), "physics.hz")
    ratio = hz / c["timeline"]["fps"]
    if not np.isclose(ratio, round(ratio)) or ratio < 1:
        raise ValueError("physics.hz must be an integer multiple of timeline.fps")
    if "T_scene_ground" in c.get("placement", {}):
        matrix(c["placement"]["T_scene_ground"], "placement.T_scene_ground")
    ground = physics.get("ground")
    if ground:
        normal = np.asarray(ground.get("normal"), dtype=float)
        if normal.shape != (3,) or not np.isfinite(normal).all() or not np.isclose(np.linalg.norm(normal), 1) or not np.isfinite(ground.get("offset_m", np.nan)):
            raise ValueError("physics.ground needs a unit normal and finite offset_m")
    for support in c.get("supports", []):
        if support.get("body") not in ids or support.get("support") not in ids:
            raise ValueError("supports must reference declared bodies")
    required = {b["id"] for b in bodies if b.get("requires_support", False)}
    declared = {s["body"] for s in c.get("supports", [])}
    if required - declared:
        raise ValueError(f"Missing support declarations: {sorted(required - declared)}")
    for task in c.get("planning", {}).get("tasks", []):
        if not task.get("body") in ids or not task.get("joints"):
            raise ValueError("Each IK task needs a declared body and joint names")
    subframes = c.get("acceptance", {}).get("subframes", 4)
    if not isinstance(subframes, int) or subframes < 1:
        raise ValueError("acceptance.subframes must be a positive integer")
    for pair in c.get("acceptance", {}).get("clearance_pairs", []):
        if pair.get("body") not in ids or pair.get("support") not in ids:
            raise ValueError("clearance_pairs reference unknown bodies")
    render = c.setdefault("render", {})
    if not isinstance(render.setdefault("samples", 32), int) or render["samples"] < 1:
        raise ValueError("render.samples must be a positive integer")
    return c
