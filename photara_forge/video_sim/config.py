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
                          "trajectory": ("path",), "planning": ("warm_start_path",),
                          "runtime": ("source_root", "native_dir")}.items():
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
    for body in c.get("bodies", []):
        if body.get("collision", {}).get("mesh_path"):
            body["collision"]["mesh_path"] = resolve_path(body["collision"]["mesh_path"], base)
        if body.get("visual_mesh"):
            body["visual_mesh"] = resolve_path(body["visual_mesh"], base)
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
        if body.get("friction_mu") is not None:
            positive(body["friction_mu"], "friction_mu", zero=True)
        if body.get("role") not in ROLES or not body.get("object"):
            raise ValueError(f"Body {body['id']} needs an object and role in {sorted(ROLES)}")
        if body["role"] in {"free", "slider"}:
            positive(body.get("mass_kg", 0), f"{body['id']}.mass_kg")
        collision = body.get("collision", {"type": "mesh"})
        if collision.get("type", "mesh") not in {"mesh", "convex_hull", "box", "lathe"}:
            raise ValueError("Collision proxy must be mesh, convex_hull, box or lathe")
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
        if drive.get("max_drive_force_n") is not None:
            positive(drive["max_drive_force_n"], "max_drive_force_n")
        if drive.get("max_position_speed_m_s") is not None:
            positive(drive["max_position_speed_m_s"], "max_position_speed_m_s")
        if drive.get('position_force_kp') is not None:
            positive(drive['position_force_kp'], 'position_force_kp')
            positive(drive.get('position_force_kd', 0.), 'position_force_kd', zero=True)
        if not isinstance(drive.get("lock_retain_force", False), bool):
            raise ValueError("lock_retain_force must be boolean")
        if not isinstance(drive.get("clamp_target_to_limits", False), bool):
            raise ValueError("clamp_target_to_limits must be boolean")
        if drive.get("limit_model", "barrier") not in {"barrier", "penalty"}:
            raise ValueError("limit_model must be barrier or penalty")
        for name in ("closure", "force"):
            schedule = drive.get(name)
            if schedule:
                if isinstance(schedule, list):
                    points = np.array([[p["time_s"], p["value"]] for p in schedule], dtype=float)
                    if len(points) < 2 or not np.isfinite(points).all() or points[0, 0] < 0 or np.any(np.diff(points[:, 0]) <= 0):
                        raise ValueError(f"{name} keyframes require finite values and increasing nonnegative times")
                    continue
                start, end = float(schedule["start_s"]), float(schedule["end_s"])
                if not np.isfinite([start, end, schedule["value"]]).all() or end <= start or start < 0:
                    raise ValueError(f"{name} requires 0 <= start_s < end_s and a finite value")
    if driven != {b["id"] for b in bodies if b["role"] == "slider"}:
        raise ValueError("Every slider requires exactly one drive")
    intervals = {}
    for grasp in c.get("grasp_constraints", []):
        if grasp.get("body") not in ids or grasp.get("relative_to") not in ids:
            raise ValueError("Grasp constraints must bind declared bodies")
        if bodies[ids.index(grasp["body"])]["role"] != "free" or bodies[ids.index(grasp["relative_to"])]["role"] != "kinematic":
            raise ValueError("Compliant grasp needs a free prop and kinematic effector")
        start = positive(grasp.get("capture_s", -1), "capture_s", zero=True)
        end = positive(grasp.get("release_s", -1), "release_s")
        if end <= start or any(start < b and end > a for a, b in intervals.get(grasp['body'], [])):
            raise ValueError("Grasp windows must be ordered and non-overlapping for each body")
        intervals.setdefault(grasp['body'], []).append((start, end))
        for key in ['capture_radius_m', 'max_force_n', 'max_torque_nm', 'position_stiffness_n_m', 'rotation_stiffness_nm_rad']:
            if key in grasp: positive(grasp[key], key)
        for key in ['position_damping_ns_m', 'rotation_damping_nms_rad']:
            if key in grasp: positive(grasp[key], key, zero=True)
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
    for pair in physics.get("contact_pairs", []):
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or any(name not in ids for name in pair) or pair[0] == pair[1]):
            raise ValueError("physics.contact_pairs must contain two distinct declared body IDs")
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
    roles = {b["id"]: b["role"] for b in bodies}
    spawned = set()
    for spawn in c.get("spawn_offsets", []):
        fruit, support = spawn["body"], spawn["support"]
        position_keys = {"delta_xy_m", "target_xy_m"} & spawn.keys()
        xy = np.asarray(spawn[next(iter(position_keys))], dtype=float) if len(position_keys) == 1 else np.empty(0)
        if (fruit in spawned or roles.get(fruit) != "free" or roles.get(support) != "fixed"
                or not any((s["body"], s["support"]) == (fruit, support) for s in c.get("supports", []))
                or xy.shape != (2,) or not np.isfinite(xy).all()):
            raise ValueError("Spawn needs one free body, its declared fixed support and one finite XY target or offset")
        positive(spawn["edge_margin_m"], "spawn edge_margin_m", zero=True)
        spawned.add(fruit)
    for task in c.get("planning", {}).get("tasks", []):
        if not task.get("body") in ids or not task.get("joints"):
            raise ValueError("Each IK task needs a declared body and joint names")
        tracking = task.get("spawn_tracking")
        if tracking:
            interval = np.asarray(tracking["approach_s"], dtype=float)
            if (tracking["body"] not in spawned or interval.shape != (2,) or not np.isfinite(interval).all()
                    or not 0 <= interval[0] < interval[1]):
                raise ValueError("Spawn tracking requires a spawned body and increasing approach times")
    for hold in c.get("acceptance", {}).get("holds", []):
        fingers = hold.get("contact_bodies", [])
        if fingers:
            pairs = {frozenset(p) for p in physics.get("contact_pairs", [])}
            if (len(set(fingers)) < 2 or any(roles.get(f) not in {"slider", "kinematic"}
                    or frozenset([hold["body"], f]) not in pairs for f in fingers)):
                raise ValueError("Contact hold requires at least two driven bodies with native contact pairs")
            fraction = positive(hold.get("min_contact_fraction", .8), "min_contact_fraction")
            if fraction > 1:
                raise ValueError("min_contact_fraction must be <= 1")
            minimum = positive(hold.get("min_contact_force_n", .05), "min_contact_force_n")
            if "max_contact_force_n" in hold and positive(
                    hold["max_contact_force_n"], "max_contact_force_n") < minimum:
                raise ValueError("max_contact_force_n must be >= min_contact_force_n")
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
