"""Task-space smoothing and bounded URDF IK; no direct apple/object animation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from .io import matrix, read_json, write_json
from .kinematics import RobotModel
from .recording import MissingEvidence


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


def solve_ik(c, geometry, names, q, roots, targets, tasks):
    """Keep complete URDF assemblies coherent while fitting configured effector poses."""
    if not tasks:
        return q.copy(), []
    robot = RobotModel(c["urdf"])
    index = {name: k for k, name in enumerate(names)}
    ids = [b["id"] for b in c["bodies"]]
    bodies = {b["id"]: b for b in c["bodies"]}
    solved = q.copy()
    reports = []
    final_goals = {}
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
        errors = []
        angle_errors = []
        lifted_goals = []
        clearance_lifts = []
        for frame in range(len(q)):
            prior = q[frame, columns]
            lo, hi = np.maximum(lower, prior - bound), np.minimum(upper, prior + bound)
            if np.any(hi <= lo):
                raise ValueError("Measured pose and URDF limits have no feasible IK interval")
            seed = np.clip(solved[max(0, frame - 1), columns] if frame else prior, lo + 1e-9, hi - 1e-9)
            target = targets[frame, ids.index(body["id"])]
            target_point = target[:3, :3] @ offset + target[:3, 3]
            # Project an initially colliding approach above the declared support
            # before IK, instead of asking contradictory image and contact goals
            # to trade off silently. Record the projected height explicitly.
            initial_links = robot.fk(dict(zip(names, solved[frame])), roots[frame])
            lift = 0.
            for pair in task.get("clearance", []):
                moving = bodies[pair["body"]]
                if not moving.get("robot_link") or bodies[pair["support"]]["role"] != "fixed":
                    raise ValueError("IK clearance requires robot bodies and a fixed support")
                evidence = geometry["bodies"][moving["id"]]
                support = geometry["bodies"][pair["support"]]
                M = initial_links[moving["robot_link"]] @ np.array(evidence["link_to_object"])
                vertices = np.array(evidence["vertices"]) @ M[:3, :3].T + M[:3, 3]
                SM = np.array(support["matrix"])
                sw = np.array(support["vertices"]) @ SM[:3, :3].T + SM[:3, 3]
                low, high = sw.min(0), sw.max(0)
                margin = pair.get("footprint_margin_m", .02)
                inside = np.all(vertices[:, :2] >= low[:2]-margin, axis=1) & np.all(vertices[:, :2] <= high[:2]+margin, axis=1)
                if inside.any():
                    lift = max(lift, pair.get("min_gap_m", .004) - float(vertices[inside, 2].min()-high[2]))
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
                dr = Rotation.from_matrix(target[:3, :3] @ current[:3, :3].T).as_rotvec() * 250
                residual = [*dp, *dr, *((values - prior) * .2), *((values - seed) * .1)]
                for pair in task.get("clearance", []):
                    moving = bodies[pair["body"]]
                    support = geometry["bodies"][pair["support"]]
                    if moving.get("robot_link") is None or bodies[pair["support"]]["role"] != "fixed":
                        raise ValueError("IK clearance currently requires a robot body and fixed support")
                    moving_evidence = geometry["bodies"][moving["id"]]
                    M = links[moving["robot_link"]] @ np.array(moving_evidence["link_to_object"])
                    vertices = np.array(moving_evidence["vertices"]) @ M[:3, :3].T + M[:3, 3]
                    sv = np.array(support["vertices"]); SM = np.array(support["matrix"])
                    sw = sv @ SM[:3, :3].T + SM[:3, 3]; low, high = sw.min(0), sw.max(0)
                    margin = pair.get("footprint_margin_m", .02)
                    inside = np.all(vertices[:, :2] >= low[:2] - margin, axis=1) & np.all(vertices[:, :2] <= high[:2] + margin, axis=1)
                    gap = vertices[inside, 2].min() - high[2] if inside.any() else 1.
                    residual.append(min(0., gap - pair.get("min_gap_m", .004)) * 3000)
                return np.asarray(residual), current

            fit = least_squares(lambda values: evaluate(values)[0], seed, bounds=(lo, hi), max_nfev=100,
                                ftol=1e-8, xtol=1e-8, gtol=1e-8)
            solved[frame, columns] = fit.x
            current = evaluate(fit.x)[1]
            errors.append(float(np.linalg.norm(current[:3, :3] @ offset + current[:3, 3] - target_point)))
            angle_errors.append(float(Rotation.from_matrix(target[:3, :3] @ current[:3, :3].T).magnitude()))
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
                if body["id"] in ids:
                    targets[:, k] = resample_transforms(data[spec.get("times_key", "times")], source[:, ids.index(body["id"])], times)
    else:
        targets = body_transforms(c, robot, names, q, roots, geometry)
    original = targets.copy()
    tasks = c.get("planning", {}).get("tasks", [])
    for task in tasks:
        k = [b["id"] for b in c["bodies"]].index(task["body"])
        targets[:, k] = smooth_transforms(targets[:, k], task.get("smooth_sigma_frames", 2.5))
        waypoints = task.get("translation_offsets", [])
        if waypoints:
            wt = np.array([w["time_s"] for w in waypoints])
            delta = np.array([w["world_delta_m"] for w in waypoints])
            if np.any(np.diff(wt) <= 0) or delta.shape != (len(wt), 3) or not np.isfinite(delta).all():
                raise ValueError("translation_offsets require ordered times and finite world_delta_m vectors")
            targets[:, k, :3, 3] += np.column_stack([np.interp(times, wt, delta[:, j]) for j in range(3)])
    if tasks and not len(names):
        raise MissingEvidence("Bounded IK requires URDF joint records, not only body transforms")
    solved, reports = solve_ik(c, geometry, names, q, roots, targets, tasks)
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
              "method": "URDF FK plus configured task-space smoothing/offsets and bounded IK",
              "object_attachment": False}
    write_json(Path(directory) / "planning.json", result)
    return result
