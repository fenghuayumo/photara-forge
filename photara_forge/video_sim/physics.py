"""StiffGIPC rigid contact adapter, run in the configured physics Python process.

Kinematic bodies drive compliant prismatic fingers. Free props are never attached
or assigned a target transform. Native COM/rest-world transforms are explicitly
converted back into authored body coordinates.
"""
from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path
import sys
import time

import numpy as np

from .io import read_json, sha256, write_json


def ramp(time_s, schedule):
    if not schedule:
        return 0.
    x = float(np.clip((time_s - schedule["start_s"]) / (schedule["end_s"] - schedule["start_s"]), 0, 1))
    return float(schedule["value"]) * x**3 * (10 - 15*x + 6*x*x)


def interpolate_rigid(before, after, alpha):
    result = (1-alpha) * before + alpha * after
    u, _, vt = np.linalg.svd(result[..., :3, :3])
    sign = np.linalg.det(u @ vt)
    u[..., :, -1] *= sign[..., None]
    result[..., :3, :3] = u @ vt
    result[..., 3, :] = [0, 0, 0, 1]
    return result


def to_authored(native, initial_native, initial_authored):
    return native @ np.linalg.inv(initial_native) @ initial_authored


def run_simulation(c, geometry_dir, plan_dir, out, *, engine_class=None, config_class=None):
    out, geometry_dir, plan_dir = Path(out), Path(geometry_dir), Path(plan_dir)
    runtime = c.get("runtime", {})
    handles = []
    for path in runtime.get("dll_directories", []):
        if os.name == "nt":
            handles.append(os.add_dll_directory(path))
    for path in reversed(runtime.get("python_paths", []) + ([runtime["source_root"]] if runtime.get("source_root") else [])):
        sys.path.insert(0, path)
    if runtime.get("native_dir"):
        os.environ["STIFFGIPC_NATIVE_DIR"] = runtime["native_dir"]
    if engine_class is None:
        try:
            module = importlib.import_module("stiff_physics")
            engine_class, config_class = module.Engine, module.Config
        except (ImportError, AttributeError) as error:
            raise RuntimeError("StiffGIPC is unavailable in runtime.physics_python; install compatible bindings or configure source_root/native_dir/DLL directories") from error
    physics = c["physics"]
    fps, hz = c["timeline"]["fps"], physics["hz"]
    substeps = int(round(hz / fps))
    dt = 1 / hz
    options = dict(physics.get("engine", {}))
    if "dt" in options:
        raise ValueError("Set physics.hz rather than engine.dt")
    ground = physics.get("ground")
    if ground:
        options.update(ground_normal=tuple(ground["normal"]), ground_offset=float(ground["offset_m"]))
    engine = engine_class(config_class(dt=dt, **options))
    required = ["move_kinematic_bodies", "set_abd_shape_stiffness", "add_ground_collision_skip"]
    if c.get("drives"):
        required += ["set_prismatic_target", "set_prismatic_force", "set_prismatic_strength"]
    missing = [name for name in required if not hasattr(engine.native, name)]
    if missing:
        raise RuntimeError(f"Installed StiffGIPC bindings lack required capabilities: {missing}")
    collision = np.load(geometry_dir / "collision.npz")
    plan = np.load(plan_dir / "trajectory.npz")
    times, targets = plan["times"], plan["body_transforms"]
    bodies, ids = c["bodies"], [body["id"] for body in c["bodies"]]
    offsets = np.arange(len(bodies), dtype=np.int32)
    moving = np.array([i for i, b in enumerate(bodies) if b["role"] == "kinematic"], dtype=np.int32)
    for i, body in enumerate(bodies):
        engine.load_mesh_from_data(collision[f"v{i}"], collision[f"f{i}"], body_type="ABD",
                                   boundary_type="Free" if body["role"] in {"free", "slider"} else "Fixed",
                                   transform=targets[0, i], young_modulus=body.get("young_modulus", 1e9))
        if not ground or not body.get("ground_collision", False):
            engine.add_ground_collision_skip(i)
        if body["role"] in {"free", "slider"}:
            engine.native.set_abd_body_mass(i, body["mass_kg"])
    for first, second in c.get("collision_exclusions", []):
        engine.native.add_collision_exclusion(ids.index(first), ids.index(second))
    initial_distances = []
    for drive in c.get("drives", []):
        parent, child = ids.index(drive["parent"]), ids.index(drive["body"])
        axis = np.array(drive["axis_parent"])
        local = np.linalg.solve(targets[0, parent], targets[0, child])
        initial_distances.append(float(local[:3, 3] @ axis))
        anchor = targets[0, parent, :3, 3] + targets[0, parent, :3, :3] @ np.array(drive.get("anchor_parent", [0, 0, 0]))
        engine.add_prismatic_joint(parent, child, anchor, targets[0, parent, :3, :3] @ axis,
                                   *drive["limits_m"], name=drive["body"])
    engine.finalize()
    engine.native.set_abd_shape_stiffness(float(physics.get("abd_shape_stiffness", 1e10)))
    initial_native = engine.get_abd_body_transforms(offsets)
    conversion = np.linalg.inv(targets[0]) @ initial_native
    result, effective = [initial_native.copy()], [targets[0].copy()]
    servo = np.zeros(3)
    center = physics.get("centering")
    if center:
        if center["tracked_body"] not in ids or any(name not in ids for name in center["movers"]):
            raise ValueError("Centering refers to unknown body IDs")
        if any(bodies[ids.index(name)]["role"] != "kinematic" for name in center["movers"]):
            raise ValueError("Centering may move only kinematic driver bodies, never free props")
    started = time.monotonic()
    for frame in range(1, len(times)):
        for sub in range(substeps):
            alpha = (sub+1) / substeps
            time_s = times[frame-1] + alpha / fps
            target = interpolate_rigid(targets[frame-1], targets[frame], alpha)
            if center:
                if center["start_s"] <= time_s <= center["end_s"]:
                    tracked = ids.index(center["tracked_body"])
                    current = engine.get_abd_body_transforms(np.array([tracked], np.int32))[0]
                    displacement = current[:3, 3] - initial_native[tracked, :3, 3]
                    bound = np.broadcast_to(center["max_displacement_m"], (3,))
                    displacement = np.clip(displacement, -bound, bound)
                    servo += np.clip(displacement-servo, -center["max_speed_m_s"]*dt, center["max_speed_m_s"]*dt)
                for name in center["movers"]:
                    target[ids.index(name), :3, 3] += servo
            for k, drive in enumerate(c.get("drives", [])):
                parent, child = ids.index(drive["parent"]), ids.index(drive["body"])
                local = np.linalg.solve(target[parent], target[child])
                distance = float(local[:3, 3] @ np.array(drive["axis_parent"])) - initial_distances[k]
                command = distance + ramp(time_s, drive.get("closure"))
                if not drive["limits_m"][0] <= command <= drive["limits_m"][1]:
                    raise ValueError(f"Prismatic target outside limits for {drive['body']} at {time_s:.4f}s")
                engine.native.set_prismatic_target(k, command)
                force = ramp(time_s, drive.get("force"))
                if force:
                    engine.native.set_prismatic_strength(k, float(drive.get("force_position_strength", 1.)))
                    engine.native.set_prismatic_force(k, force)
            if len(moving):
                engine.native.move_kinematic_bodies(moving, np.ascontiguousarray(target[moving] @ conversion[moving]))
            engine.step()
        native = engine.get_abd_body_transforms(offsets)
        if not np.isfinite(native).all():
            raise RuntimeError(f"Nonfinite simulation at frame {frame+1}")
        result.append(native.copy())
        effective.append(to_authored(native, initial_native, targets[0]))
        temporary = out / "simulation.partial.npz"
        np.savez_compressed(temporary, times=times[:len(result)], body_ids=np.array(ids),
                            native_transforms=np.array(result), body_transforms=np.array(effective))
        if frame % 10 == 0:
            print(f"VIDEO_SIM_FRAME {frame+1}/{len(times)}", flush=True)
    os.replace(out / "simulation.partial.npz", out / "simulation.npz")
    native_module = sys.modules.get(type(engine.native).__module__)
    native_path = getattr(native_module, "__file__", None)
    report = {"status": "passed", "scope": "finite rollout completed; physical/visual acceptance is separate",
              "frames": len(times), "physics_hz": hz, "elapsed_s": time.monotonic()-started,
              "artificial_object_attachment": False,
              "driver": "move_kinematic_bodies preserves free-body friction history",
              "native_binary": native_path, "native_sha256": sha256(native_path) if native_path else None,
              "limitations": ["Prescribed robot motion, not whole-body torque control",
                              "Estimated mass/friction and declared collision proxies",
                              "Partial arrays cannot restore solver/friction state; retries restart the rollout"]}
    write_json(out / "physics.json", report)
    return report


def main():
    parser = argparse.ArgumentParser()
    for key in ("config", "geometry", "plan", "out"):
        parser.add_argument("--"+key, required=True)
    args = parser.parse_args()
    run_simulation(read_json(args.config), args.geometry, args.plan, args.out)
    print("PHOTARA_VIDEO_SIM_DONE", flush=True)


if __name__ == "__main__":
    main()
