"""StiffGIPC rigid contact adapter, run in the configured physics Python process.

Kinematic bodies drive compliant prismatic fingers. Optional declared compliant
grasps apply finite body wrenches; no free-body transform is overwritten. Native
COM/rest-world transforms are converted back into authored body coordinates.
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
    if isinstance(schedule, list):
        if time_s <= schedule[0]["time_s"]:
            return float(schedule[0]["value"])
        for before, after in zip(schedule[:-1], schedule[1:]):
            if time_s <= after["time_s"]:
                x = (time_s-before["time_s"])/(after["time_s"]-before["time_s"])
                s = x**3*(10-15*x+6*x*x)
                return float(before["value"]+s*(after["value"]-before["value"]))
        return float(schedule[-1]["value"])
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
    from .alignment import check_plan
    if check_plan(c, geometry_dir, plan_dir, out)["status"] != "passed":
        raise ValueError("Grasp geometry is misaligned. Inspect grasp_alignment.json before simulation.")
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
    gravity = np.asarray(options.get("gravity", [0., 0., -9.81]), dtype=float)
    if "dt" in options:
        raise ValueError("Set physics.hz rather than engine.dt")
    ground = physics.get("ground")
    if ground:
        options.update(ground_normal=tuple(ground["normal"]), ground_offset=float(ground["offset_m"]))
    engine = engine_class(config_class(dt=dt, **options))
    required = ["move_kinematic_bodies", "set_abd_shape_stiffness", "add_ground_collision_skip"]
    if any(b.get("friction_mu") is not None for b in c["bodies"]):
        required += ["set_body_friction"]
    if c.get("grasp_constraints"):
        required += ["set_body_external_wrench"]
    if c.get("drives"):
        required += ["set_prismatic_target", "set_prismatic_force", "set_prismatic_strength"]
    if any(d.get("hard_limits") and d.get("limit_model", "barrier") == "barrier" for d in c.get("drives", [])):
        required += ["set_prismatic_limit_barrier"]
    if any(d.get("force_lock_after_s") for d in c.get("drives", [])):
        required += ["get_prismatic_current_distance"]
    if any(d.get("max_position_speed_m_s") for d in c.get("drives", [])):
        required += ["get_prismatic_current_distance"]
    if any(d.get("position_force_kp") for d in c.get("drives", [])):
        required += ["get_prismatic_current_distance"]
    if any(d.get("max_drive_force_n") for d in c.get("drives", [])):
        required += ["get_prismatic_drive_force"]
    contact_names = physics.get("contact_pairs", [])
    if contact_names:
        required += ["get_contacts"]
    coupled_effort = physics.get("coupled_drive_effort")
    if coupled_effort:
        drive_names = [d["body"] for d in c.get("drives", [])]
        coupled_indices = np.array([drive_names.index(name) for name in coupled_effort["bodies"]], dtype=int)
        coupled_ratios = np.asarray(coupled_effort["ratios"], dtype=float)
        coupled_limit = float(coupled_effort["max_force_n"])
        if (len(coupled_indices) < 2 or len(set(coupled_indices)) != len(coupled_indices)
                or coupled_ratios.shape != coupled_indices.shape or not np.isfinite(coupled_ratios).all()
                or not np.isfinite(coupled_limit) or coupled_limit <= 0):
            raise ValueError("Coupled effort needs distinct drives, finite ratios and a positive effort limit")
    audit_drive_substeps = bool((physics.get("audit_drive_substeps", False) or coupled_effort) and c.get("drives"))
    slider_travel_tolerance = physics.get("substep_slider_travel_tolerance_m")
    if slider_travel_tolerance is not None:
        slider_travel_tolerance = float(slider_travel_tolerance)
        if not np.isfinite(slider_travel_tolerance) or slider_travel_tolerance < 0:
            raise ValueError("Substep slider travel tolerance must be finite and nonnegative")
        required += ["get_prismatic_current_distance"]
    drive_force_reader = getattr(engine.native, "get_prismatic_drive_force", None)
    if audit_drive_substeps and drive_force_reader is None:
        required += ["get_prismatic_drive_force"]
    jaw_balance = physics.get("jaw_balance")
    if jaw_balance:
        balance_stiffness = float(jaw_balance["stiffness_n_m"])
        balance_damping = float(jaw_balance.get("damping_n_s_m", 0.))
        if not np.isfinite(balance_stiffness) or balance_stiffness <= 0:
            raise ValueError("Jaw balance stiffness must be finite and positive")
        if not np.isfinite(balance_damping) or balance_damping < 0:
            raise ValueError("Jaw balance damping must be finite and nonnegative")
        drive_names = [d["body"] for d in c.get("drives", [])]
        jaw_balance_indices = [drive_names.index(name) for name in jaw_balance["bodies"]]
        if len(set(jaw_balance_indices)) != 2 or len(jaw_balance_indices) != 2:
            raise ValueError("Jaw balance requires two distinct slider drives")
        first_jaw, second_jaw = (c["drives"][k] for k in jaw_balance_indices)
        if (first_jaw["parent"] != second_jaw["parent"]
                or not np.allclose(first_jaw["axis_parent"], -np.asarray(second_jaw["axis_parent"]))):
            raise ValueError("Jaw balance requires opposing axes on a common palm")
        sync_from = float(jaw_balance.get("sync_from_s", np.inf))
        sync_strength = float(jaw_balance.get("sync_strength", 0.))
        if not np.isfinite(sync_strength) or sync_strength < 0:
            raise ValueError("Jaw synchronization strength must be finite and nonnegative")
        required += ["get_prismatic_current_distance"]
    missing = [name for name in required if not hasattr(engine.native, name)]
    if missing:
        raise RuntimeError(f"Installed StiffGIPC bindings lack required capabilities: {missing}")
    collision = np.load(geometry_dir / "collision.npz")
    plan = np.load(plan_dir / "trajectory.npz")
    times, targets = plan["times"], plan["body_transforms"]
    bodies, ids = c["bodies"], [body["id"] for body in c["bodies"]]
    contact_ids = np.asarray([(ids.index(first), ids.index(second))
                              for first, second in contact_names], dtype=int).reshape(-1, 2)
    contact_forces = []
    offsets = np.arange(len(bodies), dtype=np.int32)
    moving = np.array([i for i, b in enumerate(bodies) if b["role"] == "kinematic"], dtype=np.int32)
    for i, body in enumerate(bodies):
        engine.load_mesh_from_data(collision[f"v{i}"], collision[f"f{i}"], body_type="ABD",
                                   boundary_type="Free" if body["role"] in {"free", "slider"} else "Fixed",
                                   transform=targets[0, i], young_modulus=body.get("young_modulus", 1e9))
        if not ground or not body.get("ground_collision", False):
            engine.add_ground_collision_skip(i)
        if body.get("friction_mu") is not None:
            engine.native.set_body_friction(i, float(body["friction_mu"]), float(body.get("ground_friction_mu", -1.)))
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
    for k, drive in enumerate(c.get("drives", [])):
        if drive.get("hard_limits") and drive.get("limit_model", "barrier") == "barrier":
            for slot, (limit, direction) in enumerate(zip(drive["limits_m"], [1., -1.])):
                engine.native.set_prismatic_limit_barrier(k, float(limit), direction,
                    float(drive.get("limit_band_m", .002)), float(drive.get("limit_stiffness", 1000.)), slot)
    engine.native.set_abd_shape_stiffness(float(physics.get("abd_shape_stiffness", 1e10)))
    initial_native = engine.get_abd_body_transforms(offsets)
    conversion = np.linalg.inv(targets[0]) @ initial_native
    from .grasp import CompliantGrasps
    inertias = {}
    if c.get('grasp_constraints'):
        import trimesh
        for name in {g['body'] for g in c['grasp_constraints']}:
            i = ids.index(name)
            points = collision[f'v{i}'] @ targets[0,i,:3,:3].T + targets[0,i,:3,3]
            mesh = trimesh.Trimesh(points, collision[f'f{i}'], process=False)
            if mesh.volume < 0: mesh.invert()
            inertias[name] = mesh.moment_inertia * bodies[i]['mass_kg'] / mesh.volume
    capture_geometry = read_json(geometry_dir / "geometry.json")["bodies"] if c.get("grasp_constraints") else None
    grasps = CompliantGrasps(c, conversion, inertias, capture_geometry)
    result, effective = [initial_native.copy()], [targets[0].copy()]
    drive_positions = [np.zeros(len(c.get("drives", [])))]
    saturated_targets = np.zeros(len(c.get("drives", [])), dtype=int)
    drive_forces = [np.zeros(len(c.get("drives", [])))]
    external_forces = np.zeros(len(c.get("drives", [])))
    position_commands = np.zeros(len(c.get("drives", [])))
    was_force_controlled = np.zeros(len(c.get("drives", [])), dtype=bool)
    previous_distances = np.zeros(len(c.get("drives", [])))
    servo = np.zeros(3)
    center = physics.get("centering")
    if center:
        if center["tracked_body"] not in ids or any(name not in ids for name in center["movers"]):
            raise ValueError("Centering refers to unknown body IDs")
        if any(bodies[ids.index(name)]["role"] != "kinematic" for name in center["movers"]):
            raise ValueError("Centering may move only kinematic driver bodies, never free props")
    started = time.monotonic()
    grip_locks, lock_receipts = {}, []
    substep_drive_forces = []
    substep_slider_positions = []
    previous_jaw_difference = None

    def sample_drive_forces(location):
        values = []
        for k, drive in enumerate(c.get("drives", [])):
            value = (float(drive_force_reader(k)) + external_forces[k]
                     if drive_force_reader is not None else float("nan"))
            limit = drive.get("max_drive_force_n")
            if limit is not None and not np.isfinite(value):
                raise RuntimeError(f"Nonfinite drive force at {location}: {drive['body']}")
            if limit is not None and abs(value) > limit:
                raise RuntimeError(f"Drive force exceeded limit at {location}: {drive['body']} {value:.3f}N")
            values.append(value)
        values = np.asarray(values)
        if coupled_effort:
            total = abs(float(values[coupled_indices] @ coupled_ratios))
            if not np.isfinite(total) or total > coupled_limit+1e-9:
                raise RuntimeError(f"Coupled actuator effort exceeded limit at {location}: "
                                   f"{total:.3f}N, limit {coupled_limit:g}N")
        return values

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
            closing_forces = [ramp(time_s, d.get("force")) for d in c.get("drives", [])]
            shared_opening = None
            if jaw_balance:
                left, right = jaw_balance_indices
                if closing_forces[left] < 0 and closing_forces[right] < 0:
                    displacement = [initial_distances[k] + float(engine.native.get_prismatic_current_distance(k))
                                    for k in (left, right)]
                    difference = displacement[1] - displacement[0]
                    speed = ((difference - previous_jaw_difference) / dt
                             if previous_jaw_difference is not None else 0.)
                    previous_jaw_difference = difference
                    if sync_strength and time_s >= sync_from:
                        shared_opening = sum(displacement) * .5
                    # Transfer part of the closing effort to the lagging jaw.
                    # Fade the correction as the commanded closing effort ramps out.
                    reserve = 0.85 * min(abs(closing_forces[left]), abs(closing_forces[right]))
                    correction = float(np.clip(balance_stiffness * difference + balance_damping * speed,
                                               -reserve, reserve))
                    for k, adjustment in zip((left, right), (correction, -correction)):
                        limit = float(c["drives"][k].get("max_drive_force_n", 20.))
                        closing_forces[k] = max(closing_forces[k] + adjustment, -limit)
                else:
                    previous_jaw_difference = None
            for k, drive in enumerate(c.get("drives", [])):
                parent, child = ids.index(drive["parent"]), ids.index(drive["body"])
                local = np.linalg.solve(target[parent], target[child])
                distance = float(local[:3, 3] @ np.array(drive["axis_parent"])) - initial_distances[k]
                command = distance + ramp(time_s, drive.get("closure"))
                if not drive["limits_m"][0] <= command <= drive["limits_m"][1]:
                    if not drive.get("clamp_target_to_limits", False):
                        raise ValueError(f"Prismatic target outside limits for {drive['body']} at {time_s:.4f}s")
                    command = float(np.clip(command, *drive["limits_m"]))
                    saturated_targets[k] += 1
                force = closing_forces[k]
                actual_distance = (float(engine.native.get_prismatic_current_distance(k))
                                   if drive.get('position_force_kp') else None)
                if drive.get("max_position_speed_m_s") and not force:
                    # Force closure can lag far behind the recorded open command.
                    # Begin release at the measured opening, then respect motor
                    # travel speed instead of jumping to a stale position goal.
                    if was_force_controlled[k]:
                        position_commands[k] = float(engine.native.get_prismatic_current_distance(k))
                        if drive.get("clamp_target_to_limits", False):
                            position_commands[k] = float(np.clip(position_commands[k], *drive["limits_m"]))
                    step = drive["max_position_speed_m_s"] * dt
                    command = float(np.clip(command, position_commands[k]-step, position_commands[k]+step))
                command_velocity = (command-position_commands[k])/dt
                position_commands[k] = command
                was_force_controlled[k] = bool(force)
                engine.native.set_prismatic_target(k, command)
                external_forces[k] = force
                if drive.get("force") or drive.get('position_force_kp'):
                    if not force:
                        grip_locks.pop(k, None)
                    if not force and drive.get('position_force_kp'):
                        velocity = (actual_distance-previous_distances[k])/dt
                        servo_force = drive['position_force_kp']*(command-actual_distance)
                        servo_force += drive.get('position_force_kd', 0.)*(command_velocity-velocity)
                        if drive.get("position_gravity_feedforward"):
                            world_axis = target[parent, :3, :3] @ drive["axis_parent"]
                            servo_force -= bodies[child]["mass_kg"] * float(world_axis @ gravity)
                        servo_force = float(np.clip(servo_force, -drive.get('max_drive_force_n', 20.), drive.get('max_drive_force_n', 20.)))
                        engine.native.set_prismatic_strength(k, 0.)
                        engine.native.set_prismatic_force(k, servo_force)
                        external_forces[k] = servo_force
                    elif force and drive.get("force_lock_after_s"):
                        state = grip_locks.setdefault(k, {"started": None, "distance": None})
                        if state["started"] is None and abs(force) >= drive.get("lock_min_force_n", 1.):
                            state["started"] = time_s
                        if state["distance"] is None and state["started"] is not None and time_s-state["started"] >= drive["force_lock_after_s"]:
                            state["distance"] = float(np.clip(engine.native.get_prismatic_current_distance(k), *drive["limits_m"]))
                            lock_receipts.append({"body": drive["body"], "time_s": float(time_s), "distance_m": state["distance"]})
                        if state["distance"] is not None:
                            retained = force if drive.get("lock_retain_force", False) else 0.
                            external_forces[k] = retained
                            engine.native.set_prismatic_force(k, retained)
                            engine.native.set_prismatic_strength(k, float(drive.get("lock_position_strength", 1.)))
                            engine.native.set_prismatic_target(k, state["distance"])
                        else:
                            engine.native.set_prismatic_strength(k, 0.)
                            engine.native.set_prismatic_force(k, force)
                    else:
                        engine.native.set_prismatic_strength(k, float(drive.get("force_position_strength", 1.) if force else drive.get("position_strength", 1.)))
                        engine.native.set_prismatic_force(k, force)
                if actual_distance is not None:
                    previous_distances[k] = actual_distance
            if shared_opening is not None:
                for k in jaw_balance_indices:
                    target_opening = np.clip(shared_opening - initial_distances[k],
                                             *c["drives"][k]["limits_m"])
                    engine.native.set_prismatic_target(k, float(target_opening))
                    engine.native.set_prismatic_strength(k, sync_strength)
            if coupled_effort:
                # Virtual work maps the two dependent slide forces to a single
                # actuator coordinate. Cap the commanded load before advancing.
                total = abs(float(external_forces[coupled_indices] @ coupled_ratios))
                if total > coupled_limit:
                    external_forces[coupled_indices] *= coupled_limit / total
                    for k in coupled_indices:
                        engine.native.set_prismatic_force(int(k), float(external_forces[k]))
            grasps.update(engine, target, time_s, dt)
            if len(moving):
                engine.native.move_kinematic_bodies(moving, np.ascontiguousarray(target[moving] @ conversion[moving]))
            engine.step()
            if audit_drive_substeps:
                substep_drive_forces.append(sample_drive_forces(f"frame {frame+1}, substep {sub+1}/{substeps}"))
            if slider_travel_tolerance is not None:
                positions = []
                for k, drive in enumerate(c.get("drives", [])):
                    position = float(engine.native.get_prismatic_current_distance(k))
                    low, high = drive["limits_m"]
                    if not np.isfinite(position):
                        raise RuntimeError(f"Nonfinite slider position at frame {frame+1}, substep {sub+1}: {drive['body']}")
                    if drive.get("hard_limits") and not low-slider_travel_tolerance <= position <= high+slider_travel_tolerance:
                        raise RuntimeError(f"Physical slider exceeded declared travel at frame {frame+1}, "
                                           f"substep {sub+1}/{substeps}: {drive['body']} {position:.6f}m "
                                           f"outside [{low:.6f}, {high:.6f}]m")
                    positions.append(position)
                substep_slider_positions.append(positions)
            if len(contact_ids):
                pairs, forces = engine.native.get_contacts()
                forward = (pairs[:, None, :] == contact_ids).all(axis=2)
                reverse = (pairs[:, None, ::-1] == contact_ids).all(axis=2)
                contact_forces.append(forward.T @ forces - reverse.T @ forces)
        native = engine.get_abd_body_transforms(offsets)
        if not np.isfinite(native).all():
            raise RuntimeError(f"Nonfinite simulation at frame {frame+1}")
        result.append(native.copy())
        effective.append(to_authored(native, initial_native, targets[0]))
        coordinates = []
        for k, drive in enumerate(c.get("drives", [])):
            parent, child = ids.index(drive["parent"]), ids.index(drive["body"])
            relative = np.linalg.solve(effective[-1][parent], effective[-1][child])
            coordinate = float(relative[:3, 3] @ np.asarray(drive["axis_parent"]))-initial_distances[k]
            coordinates.append(coordinate)
            if drive.get("hard_limits") and not drive["limits_m"][0]-.001 <= coordinate <= drive["limits_m"][1]+.001:
                raise RuntimeError(f"Physical slider exceeded declared travel at frame {frame+1}: {drive['body']} {coordinate:.6f}m")
        drive_positions.append(np.asarray(coordinates))
        drive_forces.append(substep_drive_forces[-1] if audit_drive_substeps
                            else sample_drive_forces(f"frame {frame+1}"))
        temporary = out / "simulation.partial.npz"
        pending = out / "simulation.partial.pending.npz"
        contact_data = {}
        if len(contact_ids):
            contact_data = {
                "contact_pairs": np.asarray(contact_names),
                "contact_forces_n": np.asarray(contact_forces).reshape(-1, substeps, len(contact_ids), 3),
            }
        if audit_drive_substeps:
            contact_data["substep_drive_forces_n"] = np.asarray(substep_drive_forces).reshape(
                -1, substeps, len(c["drives"]))
            if coupled_effort:
                contact_data["substep_coupled_actuator_force_n"] = (
                    contact_data["substep_drive_forces_n"][:,:,coupled_indices] @ coupled_ratios)
        if slider_travel_tolerance is not None and c.get("drives"):
            contact_data["substep_slider_positions_m"] = np.asarray(substep_slider_positions).reshape(
                -1, substeps, len(c["drives"]))
        np.savez_compressed(pending, times=times[:len(result)], body_ids=np.array(ids),
                            native_transforms=np.array(result), body_transforms=np.array(effective),
                            drive_ids=np.array([d["body"] for d in c.get("drives", [])]), drive_positions=np.array(drive_positions),
                            drive_forces_n=np.array(drive_forces), **contact_data)
        for attempt in range(20):
            try:
                os.replace(pending, temporary)
                break
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(.025)
        if frame % 10 == 0:
            print(f"VIDEO_SIM_FRAME {frame+1}/{len(times)}", flush=True)
    os.replace(out / "simulation.partial.npz", out / "simulation.npz")
    native_module = sys.modules.get(type(engine.native).__module__)
    native_path = getattr(native_module, "__file__", None)
    peak_force_samples = np.asarray(substep_drive_forces if audit_drive_substeps else drive_forces)
    report = {"status": "passed", "scope": "finite rollout completed; physical/visual acceptance is separate",
              "frames": len(times), "physics_hz": hz, "elapsed_s": time.monotonic()-started,
              "artificial_object_attachment": bool(c.get("grasp_constraints")),
              "kinematic_prop_attachment": False,
              "compliant_grasp_constraints": grasps.receipts,
              "adaptive_grip_locks": lock_receipts,
              "jaw_balance": jaw_balance,
              "coupled_drive_effort": coupled_effort,
              "max_sampled_drive_force_n": {d["body"]: float(np.nanmax(abs(peak_force_samples[:, k])))
                                             for k, d in enumerate(c.get("drives", []))},
              "drive_force_sampling": ("Every physics substep; native spring force plus commanded external force"
                                       if audit_drive_substeps else
                                       "Output-frame samples of native spring force plus commanded external force; not substep peak certification"),
              "substep_slider_travel_tolerance_m": slider_travel_tolerance,
              "saturated_slider_target_substeps": {d["body"]: int(saturated_targets[k])
                                                     for k, d in enumerate(c.get("drives", []))},
              "driver": "move_kinematic_bodies preserves free-body friction history",
              "contact_force_sampling": ("Native substep world force on the first named body from the second"
                                         if contact_names else None),
              "native_binary": native_path, "native_sha256": sha256(native_path) if native_path else None,
              "limitations": ["Prescribed robot motion, not whole-body torque control",
                              "Estimated mass/friction and declared collision proxies",
                              "Partial arrays cannot restore solver/friction state; retries restart the rollout"]}
    if coupled_effort:
        report["max_sampled_coupled_actuator_force_n"] = float(np.max(
            abs(peak_force_samples[:,coupled_indices] @ coupled_ratios)))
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
