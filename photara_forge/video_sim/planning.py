"""Task-space smoothing and bounded URDF IK; no direct apple/object animation."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp
from scipy.spatial import ConvexHull

from .io import matrix, read_json, write_json
from .kinematics import RobotModel
from .recording import MissingEvidence


def visual_support_gap(vertices, hull, transform, low, high, margin, footprint=None):
    """Exact vertex-based gap, with an equivalent convex-extrema fast path.

    Whole-footprint inside/outside decisions use exact extrema of the original
    vertices. Partial footprint overlaps still inspect every visual vertex.
    """
    boundary = hull @ transform[:3, :3].T + transform[:3, 3]
    lo, hi = boundary.min(0), boundary.max(0)
    if np.any(hi[:2] < low[:2]-margin) or np.any(lo[:2] > high[:2]+margin):
        return 1.
    if footprint is not None:
        distances = boundary[:,:2] @ footprint[:,:2].T + footprint[:,2]
        if np.any(np.all(distances > margin, axis=0)):
            return 1.
        wholly_inside = np.all(distances <= margin)
    else:
        wholly_inside = np.all(lo[:2] >= low[:2]-margin) and np.all(hi[:2] <= high[:2]+margin)
    if wholly_inside:
        return float(lo[2]-high[2])
    world = vertices @ transform[:3, :3].T + transform[:3, 3]
    inside = (np.all(world[:,:2] @ footprint[:,:2].T + footprint[:,2] <= margin, axis=1)
              if footprint is not None else
              np.all(world[:, :2] >= low[:2]-margin, axis=1) & np.all(world[:, :2] <= high[:2]+margin, axis=1))
    return float(world[inside, 2].min()-high[2]) if inside.any() else 1.


def smooth_transforms(transforms, sigma):
    result = np.array(transforms, dtype=float, copy=True)
    if sigma <= 0:
        return result
    result[:, :3, 3] = gaussian_filter1d(result[:, :3, 3], sigma, axis=0, mode="nearest")
    rotations = Rotation.from_matrix(result[:, :3, :3])
    relative = (rotations[0].inv() * rotations).as_rotvec()
    # Avoid smoothing a rotation-vector branch jump across pi.
    if len(relative) > 1 and np.max(np.linalg.norm(np.diff(relative, axis=0), axis=1)) > np.pi:
        raise ValueError("Rotation smoothing crosses a branch cut; split the task or provide a continuous orientation target")
    result[:, :3, :3] = (rotations[0] * Rotation.from_rotvec(
        gaussian_filter1d(relative, sigma, axis=0, mode="nearest"))).as_matrix()
    return result


def resample_transforms(source_times, transforms, target_times):
    source_times = np.asarray(source_times, dtype=float)
    transforms = np.asarray(transforms, dtype=float)
    if len(source_times) < 2 or np.any(np.diff(source_times) <= 0):
        raise ValueError("Prepared trajectory times must be strictly increasing")
    if target_times[0] < source_times[0] - 1e-8 or target_times[-1] > source_times[-1] + 1e-8:
        raise ValueError("Prepared trajectory does not cover the reference timeline")
    for transform in transforms:
        matrix(transform, "prepared body trajectory")
    result = np.broadcast_to(np.eye(4), (len(target_times), 4, 4)).copy()
    for k in range(3):
        result[:, k, 3] = np.interp(target_times, source_times, transforms[:, k, 3])
    result[:, :3, :3] = Slerp(source_times, Rotation.from_matrix(transforms[:, :3, :3]))(target_times).as_matrix()
    return result


def body_transforms(c, robot, names, q, roots, geometry):
    bodies = c["bodies"]
    result = np.broadcast_to(np.eye(4), (len(q), len(bodies), 4, 4)).copy()
    for i, (row, root) in enumerate(zip(q, roots)):
        links = robot.fk(dict(zip(names, row)), root) if robot else {}
        for k, body in enumerate(bodies):
            evidence = geometry["bodies"][body["id"]]
            if body.get("robot_link"):
                if not robot:
                    raise MissingEvidence("Robot-linked trajectories require joint states or a prepared trajectory")
                result[i, k] = links[body["robot_link"]] @ np.asarray(evidence["link_to_object"])
            else:
                result[i, k] = evidence["matrix"]
    return result


def solve_ik(c, geometry, names, q, roots, targets, tasks, *, seed_q=None, diagnostic_dir=None):
    """Keep complete URDF assemblies coherent while fitting configured effector poses."""
    if not tasks:
        return q.copy(), []
    robot = RobotModel(c["urdf"])
    index = {name: k for k, name in enumerate(names)}
    ids = [b["id"] for b in c["bodies"]]
    bodies = {b["id"]: b for b in c["bodies"]}
    solved = q.copy()
    if seed_q is not None and (np.shape(seed_q) != q.shape or not np.isfinite(seed_q).all()):
        raise ValueError("IK warm start must match finite recorded joint array")
    reports = []
    final_goals = {}
    def checkpoint():
        if diagnostic_dir is not None:
            np.savez_compressed(Path(diagnostic_dir) / "ik_candidate.npz", q=solved,
                roots=roots, joint_names=np.asarray(names), times=np.arange(len(q))/c["timeline"]["fps"])
    # JSON mesh lists are immutable during IK. Converting tens of thousands of
    # vertices on every finite-difference evaluation dominated long recordings.
    visual_vertices = {name: np.asarray(evidence.get("vertices", []), dtype=float)
                       for name, evidence in geometry["bodies"].items()}
    support_bounds = {}
    clearance_hulls = {}
    for task in tasks:
        for pair in task.get("clearance", []):
            moving_name = pair["body"]
            if moving_name not in clearance_hulls:
                vertices = visual_vertices[moving_name]
                clearance_hulls[moving_name] = vertices[ConvexHull(vertices).vertices]
            name = pair["support"]
            evidence = geometry["bodies"][name]
            M = np.asarray(evidence["matrix"])
            world = visual_vertices[name] @ M[:3, :3].T + M[:3, 3]
            support_bounds[name] = world.min(0), world.max(0), ConvexHull(world[:,:2]).equations
    for task in tasks:
        body = bodies[task["body"]]
        if not body.get("robot_link"):
            raise ValueError("IK effector must bind a URDF robot_link")
        joint_names = task["joints"]
        if set(joint_names) - index.keys():
            raise ValueError("IK joints are missing measured state columns")
        columns = np.array([index[n] for n in joint_names])
        lower, upper = robot.limits(joint_names)
        bound = np.broadcast_to(np.asarray(task.get("max_joint_delta", .75), dtype=float), (len(columns),))
        if not np.isfinite(bound).all() or np.any(bound <= 0):
            raise ValueError("max_joint_delta must be positive and finite")
        local = np.asarray(geometry["bodies"][body["id"]]["link_to_object"])
        offset = np.asarray(task.get("target_offset", [0, 0, 0]), dtype=float)
        if offset.shape != (3,) or not np.isfinite(offset).all():
            raise ValueError("target_offset must be a finite local point")
        carried = {}
        for pair in task.get("clearance", []):
            moving = bodies[pair["body"]]
            if not moving.get("robot_link"):
                if moving["role"] != "free" or pair.get("carried_by") != body["id"]:
                    raise ValueError("Free-object planning clearance requires explicit carried_by effector")
                carried[moving["id"]] = np.linalg.solve(
                    np.asarray(geometry["bodies"][body["id"]]["matrix"]),
                    np.asarray(geometry["bodies"][moving["id"]]["matrix"]))
        def moving_pose(links, moving):
            if moving.get("robot_link"):
                return links[moving["robot_link"]] @ np.asarray(geometry["bodies"][moving["id"]]["link_to_object"])
            return links[body["robot_link"]] @ local @ carried[moving["id"]]
        errors = []
        angle_errors = []
        lifted_goals = []
        clearance_lifts = []
        for frame in range(len(q)):
            active_clearance = [p for p in task.get("clearance", [])
                if p.get("start_s", 0.) <= frame/c["timeline"]["fps"] <= p.get("end_s", float("inf"))]
            prior = q[frame, columns]
            lo, hi = np.maximum(lower, prior - bound), np.minimum(upper, prior + bound)
            if np.any(hi <= lo):
                raise ValueError("Measured pose and URDF limits have no feasible IK interval")
            candidate = seed_q[frame, columns] if seed_q is not None else (solved[max(0, frame - 1), columns] if frame else prior)
            seed = np.clip(candidate, lo + 1e-9, hi - 1e-9)
            target = targets[frame, ids.index(body["id"])]
            target_point = target[:3, :3] @ offset + target[:3, 3]
            # Project an initially colliding approach above the declared support
            # before IK, instead of asking contradictory image and contact goals
            # to trade off silently. Record the projected height explicitly.
            initial_links = robot.fk(dict(zip(names, solved[frame])), roots[frame])
            initial_effector = initial_links[body["robot_link"]] @ local
            # Check the requested assembly pose, not the uncorrected recording.
            # Otherwise a downward/forward target can collide despite a clear
            # recorded pose, leaving IK with contradictory pose/contact goals.
            assembly_delta = target @ np.linalg.inv(initial_effector)
            lift = 0.
            for pair in active_clearance:
                moving = bodies[pair["body"]]
                if bodies[pair["support"]]["role"] != "fixed":
                    raise ValueError("IK clearance requires a fixed support")
                evidence = geometry["bodies"][moving["id"]]
                support = geometry["bodies"][pair["support"]]
                M = assembly_delta @ moving_pose(initial_links, moving)
                low, high, footprint = support_bounds[pair["support"]]
                margin = pair.get("footprint_margin_m", .02)
                gap = visual_support_gap(visual_vertices[moving["id"]], clearance_hulls[moving["id"]], M, low, high, margin, footprint)
                lift = max(lift, pair.get("min_gap_m", .004)-gap)
            if lift > task.get("max_clearance_lift_m", .10):
                raise ValueError("Support clearance projection exceeds max_clearance_lift_m; revisit registration/trajectory")
            target_point = target_point.copy()
            target_point[2] += lift
            lifted_goals.append(target_point)
            clearance_lifts.append(lift)

            def evaluate(values):
                row = solved[frame].copy()
                row[columns] = values
                links = robot.fk(dict(zip(names, row)), roots[frame])
                current = links[body["robot_link"]] @ local
                point = current[:3, :3] @ offset + current[:3, 3]
                dp = (point - target_point) * 1000
                dr = Rotation.from_matrix(target[:3, :3] @ current[:3, :3].T).as_rotvec() * task.get("orientation_weight", 250)
                residual = [*dp, *dr, *((values - prior) * .2), *((values - seed) * .1)]
                for pair in active_clearance:
                    moving = bodies[pair["body"]]
                    support = geometry["bodies"][pair["support"]]
                    if bodies[pair["support"]]["role"] != "fixed":
                        raise ValueError("IK clearance requires a fixed support")
                    moving_evidence = geometry["bodies"][moving["id"]]
                    M = moving_pose(links, moving)
                    low, high, footprint = support_bounds[pair["support"]]
                    margin = pair.get("footprint_margin_m", .02)
                    gap = visual_support_gap(visual_vertices[moving["id"]], clearance_hulls[moving["id"]], M, low, high, margin, footprint)
                    residual.append(min(0., gap - pair.get("min_gap_m", .004)) * 3000)
                return np.asarray(residual), current

            # A verified FK warm start can already satisfy the complete pose and
            # support constraints. Avoid refitting it merely to reduce the tiny
            # posture regularizer, especially at a tabletop footprint boundary.
            seed_residual, seed_current = evaluate(seed)
            exact_seed = (
                np.linalg.norm(seed_current[:3,:3] @ offset + seed_current[:3,3] - target_point) < 1e-8
                and Rotation.from_matrix(target[:3,:3] @ seed_current[:3,:3].T).magnitude() < 1e-7
                and (not active_clearance or np.min(seed_residual[-len(active_clearance):]) >= -3e-4))
            fit = (SimpleNamespace(x=seed) if exact_seed else
                   least_squares(lambda values: evaluate(values)[0], seed, bounds=(lo, hi), max_nfev=100,
                                 ftol=1e-8, xtol=1e-8, gtol=1e-8))
            def acceptable(values):
                residual, current = evaluate(values)
                pe = np.linalg.norm(current[:3, :3] @ offset + current[:3, 3]-target_point)
                ae = Rotation.from_matrix(target[:3, :3] @ current[:3, :3].T).magnitude()
                return pe <= task.get("max_position_error_m", .003) and ae <= task.get("max_orientation_error_rad", .05)
            if not acceptable(fit.x):
                # A temporal seed can be trapped at a joint-limit branch. Retry
                # from measured posture within the exact same physical bounds.
                retry = least_squares(lambda values: evaluate(values)[0],
                    np.clip(prior, lo+1e-9, hi-1e-9), bounds=(lo, hi), max_nfev=150,
                    ftol=1e-8, xtol=1e-8, gtol=1e-8)
                if np.linalg.norm(evaluate(retry.x)[0]) < np.linalg.norm(evaluate(fit.x)[0]):
                    fit = retry
            solved[frame, columns] = fit.x
            current = evaluate(fit.x)[1]
            errors.append(float(np.linalg.norm(current[:3, :3] @ offset + current[:3, 3] - target_point)))
            angle_errors.append(float(Rotation.from_matrix(target[:3, :3] @ current[:3, :3].T).magnitude()))
            if not acceptable(fit.x):
                checkpoint()
                raise ValueError(f"IK target is unreachable at frame {frame} within physical bounds/tolerances: position={errors[-1]:.6f}m, orientation={angle_errors[-1]:.6f}rad; inspect ik_candidate.npz")
            if frame % 60 == 0:
                checkpoint()
                print(f"VIDEO_SIM_IK {body['id']} {frame+1}/{len(q)}", flush=True)
        report = {"body": body["id"], "max_position_error_m": max(errors),
                  "max_orientation_error_rad": max(angle_errors),
                  "max_joint_change": float(np.max(abs(solved[:, columns] - q[:, columns]))),
                  "clearance_projection_z_m": clearance_lifts}
        if report["max_position_error_m"] > task.get("max_position_error_m", .003):
            raise ValueError(f"IK target is unreachable within bounds: {report}")
        if report["max_orientation_error_rad"] > task.get("max_orientation_error_rad", .05):
            raise ValueError(f"IK orientation is outside tolerance: {report}")
        reports.append(report)
        final_goals[task["body"]] = np.array(lifted_goals)
    # Tasks sharing joints must be checked together after all solves.
    actual = body_transforms(c, robot, names, solved, roots, geometry)
    for task in tasks:
        k = ids.index(task["body"])
        offset = np.asarray(task.get("target_offset", [0, 0, 0]))
        p = actual[:, k, :3, 3] + np.einsum("nij,j->ni", actual[:, k, :3, :3], offset)
        goal = final_goals[task["body"]]
        if np.max(np.linalg.norm(p - goal, axis=1)) > task.get("max_position_error_m", .003):
            raise ValueError("Overlapping IK tasks invalidate one another; use disjoint joints or a joint task solver")
    return solved, reports


def plan(c, reference_dir, geometry_dir, directory):
    reference = np.load(Path(reference_dir) / "recording.npz")
    geometry = read_json(Path(geometry_dir) / "geometry.json")
    times, names, q, roots = (reference[k] for k in ("times", "joint_names", "q", "roots"))
    robot = RobotModel(c["urdf"]) if len(names) else None
    commands = c.get("planning", {}).get("joint_offsets", {})
    if commands:
        from .physics import ramp
        for name, schedule in commands.items():
            if name not in names:
                raise ValueError(f"Joint command is not recorded: {name}")
            k = list(names).index(name)
            q[:, k] += np.array([ramp(t, schedule) for t in times])
            joint = robot.joints[name]
            if np.any(q[:, k] < joint.lower) or np.any(q[:, k] > joint.upper):
                raise ValueError(f"Explicit joint offset exceeds URDF limits: {name}")
    if c.get("trajectory", {}).get("path"):
        spec = c["trajectory"]
        with np.load(spec["path"], allow_pickle=False) as data:
            source = data[spec.get("transforms_key", "body_transforms")]
            ids = spec.get("body_ids", data["body_ids"].tolist() if "body_ids" in data else None)
            if ids is None or len(ids) != source.shape[1] or len(set(ids)) != len(ids):
                raise ValueError("Prepared trajectory needs unique body_ids matching its body dimension")
            targets = np.broadcast_to(np.array([geometry["bodies"][b["id"]]["matrix"] for b in c["bodies"]]),
                                      (len(times), len(c["bodies"]), 4, 4)).copy()
            for k, body in enumerate(c["bodies"]):
                if body["role"] in {"kinematic", "slider"} and body["id"] not in ids:
                    raise ValueError(f"Prepared trajectory is missing driven body {body['id']}")
                # Prepared commands describe actuators. A free prop's initial
                # transform belongs to the current geometry checkpoint; stale
                # prop tracks must not undo a revised plate/grasp/layout.
                if body["role"] in {"kinematic", "slider"} and body["id"] in ids:
                    targets[:, k] = resample_transforms(data[spec.get("times_key", "times")], source[:, ids.index(body["id"])], times)
    else:
        targets = body_transforms(c, robot, names, q, roots, geometry)
    original = targets.copy()
    tasks = c.get("planning", {}).get("tasks", [])
    for task in tasks:
        k = [b["id"] for b in c["bodies"]].index(task["body"])
        targets[:, k] = smooth_transforms(targets[:, k], task.get("smooth_sigma_frames", 2.5))
        if "preserve_contact_interval_s" in task:
            start, end = task["preserve_contact_interval_s"]
            blend = task.get("contact_transition_s", .35)
            if not (0 <= start < end <= times[-1] and blend > 0):
                raise ValueError("Contact interval must be inside the trajectory with a positive transition")
            distance = np.maximum(start - times, times - end)
            weight = np.clip(distance / blend, 0, 1)
            weight = weight**3 * (10 - 15 * weight + 6 * weight**2)
            source = original[:, k]
            filtered = targets[:, k]
            filtered[:, :3, 3] = source[:, :3, 3] + weight[:, None] * (filtered[:, :3, 3] - source[:, :3, 3])
            recorded = Rotation.from_matrix(source[:, :3, :3])
            delta = (recorded.inv() * Rotation.from_matrix(filtered[:, :3, :3])).as_rotvec()
            filtered[:, :3, :3] = (recorded * Rotation.from_rotvec(weight[:, None] * delta)).as_matrix()
        if task.get("pin_initial_pose", False):
            targets[0, k] = original[0, k]
        waypoints = task.get("translation_offsets", [])
        if waypoints:
            wt = np.array([w["time_s"] for w in waypoints])
            delta = np.array([w["world_delta_m"] for w in waypoints])
            if np.any(np.diff(wt) <= 0) or delta.shape != (len(wt), 3) or not np.isfinite(delta).all():
                raise ValueError("translation_offsets require ordered times and finite world_delta_m vectors")
            targets[:, k, :3, 3] += np.column_stack([np.interp(times, wt, delta[:, j]) for j in range(3)])
        tracking = task.get("spawn_tracking")
        if tracking:
            start, end = tracking["approach_s"]
            if end > times[-1]:
                raise ValueError("Spawn tracking ramp ends outside the planned timeline")
            fruit = geometry["bodies"][tracking["body"]]
            delta = fruit["spawn_support"]["delta_xy_m"]
            phase = np.clip((times - start) / (end - start), 0., 1.)
            weight = phase**3 * (10 - 15*phase + 6*phase**2)
            targets[:, k, :2, 3] += weight[:, None] * np.asarray(delta)
    if tasks and not len(names):
        raise MissingEvidence("Bounded IK requires URDF joint records, not only body transforms")
    seed_q = None
    if c.get("planning", {}).get("warm_start_path"):
        with np.load(c["planning"]["warm_start_path"], allow_pickle=False) as warm:
            if (not np.array_equal(warm["joint_names"], names) or
                    warm["times"].shape != times.shape or not np.allclose(warm["times"], times)):
                raise ValueError("IK warm start joint names/timeline mismatch")
            seed_q = warm["q"].copy()
    solved, reports = solve_ik(c, geometry, names, q, roots, targets, tasks, seed_q=seed_q, diagnostic_dir=directory)
    actual = body_transforms(c, robot, names, solved, roots, geometry) if len(names) else targets
    if len(names):
        for k, body in enumerate(c["bodies"]):
            if not body.get("robot_link"):
                actual[:, k] = targets[:, k]
    # A prepared trajectory cannot detach a robot visual from its kinematic chain.
    if len(names) and c.get("trajectory") and not tasks:
        driven = [k for k, b in enumerate(c["bodies"]) if b.get("robot_link")]
        error = max((float(np.max(np.linalg.norm(actual[:, k, :3, 3] - targets[:, k, :3, 3], axis=1))) for k in driven), default=0.)
        if error > c.get("planning", {}).get("max_prepared_fk_error_m", .003):
            raise ValueError("Prepared body poses disagree with recorded FK; declare a bounded IK task")
    np.savez_compressed(Path(directory) / "trajectory.npz", times=times, body_ids=np.array([b["id"] for b in c["bodies"]]),
                        body_transforms=actual, joint_names=names, q=solved, roots=roots, original_transforms=original)
    result = {"status": "passed", "frames": len(times), "ik": reports,
              "explicit_joint_offsets": commands,
              "method": "URDF FK plus configured task-space smoothing/offsets and bounded IK",
              "object_attachment": False}
    write_json(Path(directory) / "planning.json", result)
    return result
