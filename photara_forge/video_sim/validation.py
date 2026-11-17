"""Independent rollout gates. Passing contact does not imply video likeness."""
from pathlib import Path

import numpy as np

from .io import read_json, write_json


def motion_metrics(transforms, fps):
    position = np.asarray(transforms)[:, :3, 3]
    result = {}
    for order, name in [(1, "speed"), (2, "acceleration"), (3, "jerk")]:
        values = np.linalg.norm(np.diff(position, n=order, axis=0) * fps**order, axis=1)
        result[name + "_max"] = float(values.max()) if len(values) else 0.
        result[name + "_rms"] = float(np.sqrt(np.mean(values**2))) if len(values) else 0.
    return result


def validate_physics(c, geometry_dir, physics_dir, directory):
    geometry = read_json(Path(geometry_dir) / "geometry.json")
    z = np.load(Path(physics_dir) / "simulation.npz")
    times, T = z["times"], z["body_transforms"]
    ids = z["body_ids"].tolist()
    expected = c["timeline"].get("frames", len(times))
    checks = {"finite_complete": bool(len(times) == expected and np.isfinite(T).all())}
    reports = {}
    thresholds = c.get("acceptance", {})
    for body in c["bodies"]:
        k = ids.index(body["id"])
        # Authored object scale is not deformation. Compare the simulated linear
        # map to its own initial map (native ABD maps start at identity).
        deformation = T[:, k, :3, :3] @ np.linalg.inv(T[0, k, :3, :3])
        singular = np.linalg.svd(deformation, compute_uv=False)
        strain = float(np.max(abs(singular-1)))
        checks["rigidity:" + body["id"]] = strain <= thresholds.get("max_affine_strain", .03)
        reports[body["id"]] = {"max_affine_strain": strain, "motion": motion_metrics(T[:, k], c["timeline"]["fps"])}
    for hold in thresholds.get("holds", []):
        body, parent = ids.index(hold["body"]), ids.index(hold["relative_to"])
        if next(b for b in c["bodies"] if b["id"] == hold["body"])["role"] != "free":
            raise ValueError("Hold validation must target a freely simulated body")
        start = int(np.searchsorted(times, times[-1]-hold.get("last_seconds", 1.)))
        if len(times)-start < 2:
            raise ValueError("Hold window requires at least two frames")
        relative = np.linalg.solve(T[start:, parent], T[start:, body])[:, :3, 3]
        rms = float(np.sqrt(np.mean(np.sum((relative-relative.mean(0))**2, axis=1))))
        vertices = np.array(geometry["bodies"][hold["body"]]["vertices"])
        bottom = np.array([(vertices @ transform[:3, :3].T + transform[:3, 3])[:, 2].min() for transform in T[:, body]])
        minimum_lift = float(np.min(bottom[start:] - bottom[0]))
        checks["hold:" + hold["body"]] = bool(minimum_lift >= hold.get("min_lift_m", .04) and rms <= hold.get("max_relative_rms_m", .02))
        reports[hold["body"]]["hold"] = {"minimum_lift_m": minimum_lift, "relative_position_rms_m": rms,
                                                     "window_frames": len(times)-start}
    result = {"status": "passed" if all(checks.values()) else "needs_review", "checks": checks,
              "bodies": reports, "scope": "Finite rollout, affine strain and declared hold tests only; stability/support completeness require review"}
    write_json(Path(directory) / "physics_validation.json", result)
    return result


def triangle_box_intersections(triangles, low, high):
    """Triangle/AABB SAT; degenerate axes do not reject a triangle."""
    triangles = np.asarray(triangles, dtype=float)
    if not len(triangles):
        return np.zeros(0, bool)
    center, half = (np.asarray(low)+high)/2, (np.asarray(high)-low)/2
    tri = triangles-center
    edges = np.stack([tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 1], tri[:, 0]-tri[:, 2]], axis=1)
    axes = [np.broadcast_to(axis, (len(tri), 3)) for axis in np.eye(3)]
    axes.append(np.cross(edges[:, 0], edges[:, 1]))
    axes.extend(np.cross(edges[:, j], axis) for j in range(3) for axis in np.eye(3))
    hit = np.ones(len(tri), bool)
    for axis in axes:
        projection = np.einsum("nvc,nc->nv", tri, axis)
        radius = abs(axis) @ half
        valid = np.linalg.norm(axis, axis=1) > 1e-12
        hit &= ~valid | ((projection.min(1) <= radius-1e-8) & (projection.max(1) >= -radius+1e-8))
    return hit


def validate_visual_review(c, directory, *, dependencies):
    """Review is tied to immutable preceding artifacts, never an unconditional flag."""
    from .io import sha256
    request = {"task": "review_video_sim", "required_checks": ["camera_scale", "support_inventory",
               "reference_motion", "all_camera_views", "contact_morphology"],
               "dependencies": dependencies, "config": c,
               "instructions": "Inspect synchronized references, geometry/contact evidence and every camera video. Record failures and calibration/scale uncertainty. A render/physics success is not overall acceptance."}
    review_path = c.get("visual_review")
    if not review_path or not Path(review_path).is_file():
        write_json(Path(directory) / "request.json", request)
        return {"status": "awaiting_review", "request": str(Path(directory) / "request.json")}
    review = read_json(review_path)
    if review.get("dependencies") != dependencies:
        write_json(Path(directory) / "request.json", request)
        return {"status": "awaiting_review", "reason": "Review dependencies do not match this run", "request": str(Path(directory) / "request.json")}
    checks = review.get("checks", {})
    passed = all(checks.get(name, {}).get("passed") is True and checks[name].get("evidence") for name in request["required_checks"])
    result = {"status": "passed" if passed else "needs_review", "checks": checks,
              "review_sha256": sha256(review_path), "scope": review.get("scope", "User/agent visual review of declared evidence")}
    write_json(Path(directory) / "visual_review.json", result)
    return result
