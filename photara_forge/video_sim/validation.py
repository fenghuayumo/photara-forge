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


def validate_physics(c, geometry_dir, physics_dir, directory=None):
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
        start = int(np.searchsorted(times, hold.get("start_s", times[-1]-hold.get("last_seconds", 1.))))
        end = int(np.searchsorted(times, hold.get("end_s", times[-1]), side="right"))
        if end-start < 2:
            raise ValueError("Hold window requires at least two frames")
        relative = np.linalg.solve(T[start:end, parent], T[start:end, body])[:, :3, 3]
        rms = float(np.sqrt(np.mean(np.sum((relative-relative.mean(0))**2, axis=1))))
        vertices = np.array(geometry["bodies"][hold["body"]]["vertices"])
        bottom = np.array([(vertices @ transform[:3, :3].T + transform[:3, 3])[:, 2].min() for transform in T[:, body]])
        minimum_lift = float(np.min(bottom[start:end] - bottom[0]))
        checks["hold:" + hold["body"]] = bool(minimum_lift >= hold.get("min_lift_m", .04) and rms <= hold.get("max_relative_rms_m", .02))
        reports[hold["body"]]["hold"] = {"minimum_lift_m": minimum_lift, "relative_position_rms_m": rms,
                                                     "window_frames": end-start}
        if hold.get("contact_bodies"):
            body_pairs = [frozenset(pair) for pair in z["contact_pairs"].tolist()]
            indices = [body_pairs.index(frozenset([hold["body"], finger])) for finger in hold["contact_bodies"]]
            forces = z["contact_forces_n"]
            substeps = forces.shape[1]
            substep_times = times[1:, None] - np.diff(times)[:, None] * (
                1 - np.arange(1, substeps + 1) / substeps)
            mask = (substep_times >= times[start] - 1e-9) & (substep_times <= times[end-1] + 1e-9)
            magnitudes = np.linalg.norm(forces[:, :, indices], axis=-1)[mask]
            finite = bool(len(magnitudes) and np.isfinite(magnitudes).all())
            fraction = float(np.all(magnitudes >= hold.get("min_contact_force_n", .05), axis=-1).mean()) if finite else 0.
            peaks = magnitudes.max(axis=0).tolist() if finite else None
            checks["contact:" + hold["body"]] = finite and fraction >= hold.get("min_contact_fraction", .8)
            reports[hold["body"]]["hold"].update(
                bilateral_contact_fraction=fraction,
                peak_contact_force_n=dict(zip(hold["contact_bodies"], peaks)) if finite else None,
            )
            if "max_contact_force_n" in hold:
                checks["contact_force_limit:" + hold["body"]] = finite and max(peaks) <= hold["max_contact_force_n"]
    for deposit in thresholds.get("deposits", []):
        body, tray = ids.index(deposit["body"]), ids.index(deposit["container"])
        if next(b for b in c["bodies"] if b["id"] == deposit["body"])["role"] != "free":
            raise ValueError("Deposit validation requires a freely simulated body")
        start = int(np.searchsorted(times, times[-1]-deposit.get("last_seconds", .5)))
        if len(times)-start < 2:
            raise ValueError("Deposit stability window requires at least two frames")
        vertices = np.array(geometry["bodies"][deposit["body"]]["vertices"])
        center = (vertices.min(0)+vertices.max(0))/2
        world = np.einsum("nij,j->ni", T[start:, body, :3, :3], center)+T[start:, body, :3, 3]
        homogeneous = np.column_stack([world, np.ones(len(world))])
        local = np.linalg.solve(T[start:, tray], homogeneous[..., None])[:, :3, 0]
        radial = float(np.max(np.linalg.norm(local[:, :2], axis=1)))
        lo, hi = deposit.get("height_range_m", [0., .2])
        speed = float(np.max(np.linalg.norm(np.diff(local, axis=0), axis=1))*c["timeline"]["fps"])
        checks["deposit:"+deposit["body"]] = bool(radial <= deposit["radius_m"] and
            local[:, 2].min() >= lo and local[:, 2].max() <= hi and speed <= deposit.get("max_relative_speed_m_s", .1))
        reports[deposit["body"]]["deposit"] = {"max_center_radius_m": radial,
            "center_height_range_m": [float(local[:, 2].min()), float(local[:, 2].max())],
            "max_relative_speed_m_s": speed, "window_frames": len(times)-start,
            "scope": "Centroid containment and relative stability; full surface containment/contact requires geometry and visual review"}
    result = {"status": "passed" if all(checks.values()) else "needs_review", "checks": checks,
              "bodies": reports, "scope": "Finite rollout, affine strain and declared hold tests only; stability/support completeness require review"}
    if directory is not None:
        write_json(Path(directory) / "physics_validation.json", result)
    return result


def oriented_support_bounds(vertices):
    """Return a conservative box aligned to the support's local XY footprint."""
    points = sorted(set(map(tuple, vertices[:, :2])))

    def hull_chain(sequence):
        hull = []
        for point in sequence:
            while len(hull) >= 2:
                first, second = hull[-2:]
                cross = ((second[0] - first[0]) * (point[1] - first[1])
                         - (second[1] - first[1]) * (point[0] - first[0]))
                if cross > 1e-12:
                    break
                hull.pop()
            hull.append(point)
        return hull

    if len(points) < 2:
        return np.eye(4), vertices.min(axis=0), vertices.max(axis=0)
    hull = np.array(hull_chain(points)[:-1] + hull_chain(reversed(points))[:-1])
    edges = np.roll(hull, -1, axis=0) - hull
    best_area = np.inf
    for edge in edges:
        x_axis, y_axis = edge / np.linalg.norm(edge)
        transform = np.array([[x_axis, y_axis, 0, 0], [-y_axis, x_axis, 0, 0],
                              [0, 0, 1, 0], [0, 0, 0, 1]])
        rotated = vertices @ transform[:3, :3].T
        low, high = rotated.min(axis=0), rotated.max(axis=0)
        area = np.prod((high - low)[:2])
        if area < best_area:
            best_area = area
            bounds = transform, low, high
    return bounds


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
