"""Pre-solve registration of measured jaw pads against an authored grasp region."""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree, ConvexHull

from .io import read_json, write_json


def patch(vertices, indices):
    ids = np.asarray(indices)
    if ids.ndim != 1 or ids.size == 0 or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= len(vertices):
        raise ValueError("A contact patch needs valid evaluated mesh vertex indices")
    return np.asarray(vertices)[ids]


def world(vertices, transform):
    return vertices @ transform[:3, :3].T + transform[:3, 3]


def aperture_sections(vertices, edges, normal, offsets, opening_clearance):
    """Measure finger-mesh crossings of successive planes in handle-local space.

    opening_clearance takes section points and returns signed distances in
    metres, positive inside the bounded hole. A missing crossing returns -inf.
    """
    normal = np.asarray(normal, dtype=float)
    if normal.shape != (3,) or not np.isclose(np.linalg.norm(normal), 1):
        raise ValueError("Aperture planes need a unit normal")
    vertices = np.asarray(vertices)
    start, end = vertices[np.asarray(edges)].transpose(1, 0, 2)
    start_depth, end_depth = start @ normal, end @ normal
    margins = []
    for offset in offsets:
        # Coplanar edges contribute their endpoints through adjacent edges.
        crosses = ((start_depth <= offset) & (end_depth >= offset)
                   | (end_depth <= offset) & (start_depth >= offset))
        crosses &= start_depth != end_depth
        if not crosses.any():
            margins.append(-np.inf)
            continue
        alpha = (offset - start_depth[crosses]) / (end_depth[crosses] - start_depth[crosses])
        points = start[crosses] + alpha[:, None] * (end[crosses] - start[crosses])
        margins.append(float(np.max(opening_clearance(points))))
    return np.asarray(margins)


def evaluate_grasp(geometry, transforms, times, body_ids, body, capture_s, spec):
    """Metric Z-up coordinates. Only declared regions participate in the contact fit."""
    times = np.asarray(times)
    if not times[0] <= capture_s <= times[-1] or np.any(np.diff(times) <= 0):
        raise ValueError("Capture time outside ordered trajectory")
    transforms = np.asarray(transforms)
    if transforms.shape != (len(times), len(body_ids), 4, 4) or not np.isfinite(times).all() or not np.isfinite(transforms).all():
        raise ValueError("Expected finite transforms for each timestamp and body")
    frame = int(np.argmin(abs(times - capture_s)))
    pads = spec["pads"]
    if len(pads) != 2 or len({pad["body"] for pad in pads} | {body}) != 3:
        raise ValueError("Require two distinct jaw bodies and one target body")
    def points(name, indices, i):
        return world(patch(geometry[name]["vertices"], indices), transforms[i, body_ids.index(name)])
    gaps, hits, pad_centers = [], [], []
    if spec.get("target_surface_object"):
        surface = geometry[body]["contact_surfaces"][spec["target_surface_object"]]
        region = world(patch(surface, spec["target_vertices"]), transforms[frame, body_ids.index(body)])
    else:
        region = points(body, spec["target_vertices"], frame)
    tree = cKDTree(region)
    for pad in pads:
        vertices = points(pad["body"], pad["vertices"], frame)
        distances, nearest = tree.query(vertices)
        k = distances.argmin()
        gaps.append(float(distances[k]))
        hits.append(region[nearest[k]])
        pad_centers.append(vertices.mean(axis=0))
    closing = pad_centers[1] - pad_centers[0]
    span = np.linalg.norm(closing)
    projected = float(np.dot(hits[1] - hits[0], closing) / max(span, 1e-12))
    tolerance, min_span, penetration = [float(spec[k]) for k in ("max_gap_m", "min_contact_span_m", "max_table_intrusion_m")]
    if not np.isfinite([tolerance, min_span, penetration]).all() or min(tolerance, min_span) <= 0 or penetration < 0:
        raise ValueError("Invalid grasp alignment tolerances")
    start = spec["approach_start_s"]
    if not times[0] <= start <= capture_s:
        raise ValueError("Approach must start before capture on the trajectory")
    support = spec["support"]
    surf = world(np.asarray(geometry[support]["vertices"]), transforms[frame, body_ids.index(support)])
    top = float(surf[:, 2].max())
    hull = ConvexHull(surf[surf[:, 2] >= top - .001, :2]).equations
    intrusion = 0.
    for i in range(min(frame, int(np.searchsorted(times, start))), frame + 1):
        for pad in pads:
            name = pad["body"]
            vv = world(np.asarray(geometry[name]["vertices"]), transforms[i, body_ids.index(name)])
            inside = np.all(vv[:, :2] @ hull[:, :2].T + hull[:, 2] <= 1e-7, axis=1)
            if inside.any():
                intrusion = max(intrusion, top - float(vv[inside, 2].min()))
    passed = max(gaps) <= tolerance and projected >= min_span and intrusion <= penetration
    return {"body": body, "capture_s": capture_s, "sample_time_s": float(times[frame]),
            "pad_gaps_m": gaps, "projected_contact_span_m": projected, "table_intrusion_m": intrusion,
            "passed": bool(passed)}


def check_plan(config, geometry_dir, plan_dir, out):
    events = config.get("grasp_constraints", []) + config.get("contact_grasps", [])
    checks = []
    for hold in config.get("acceptance", {}).get("holds", []):
        if hold.get("contact_bodies"):
            # The rollout must show sustained native bilateral force; no
            # synthetic capture event is needed for this evidence path.
            continue
        if not any(e["body"] == hold["body"] and e.get("relative_to") == hold["relative_to"]
                   and e["capture_s"] <= hold.get("start_s", float("inf"))
                   and e.get("release_s", float("inf")) >= hold.get("end_s", 0.) for e in events):
            checks.append({"body": hold["body"], "passed": False, "reason": "Hold has no declared grasp event"})
    if events:
        geo = read_json(Path(geometry_dir) / "geometry.json")["bodies"]
        with np.load(Path(plan_dir) / "trajectory.npz") as plan:
            poses, times, ids = plan["body_transforms"], plan["times"], plan["body_ids"].tolist()
            for event in events:
                if not event.get("alignment"):
                    checks.append({"body": event["body"], "capture_s": event["capture_s"], "passed": False,
                                   "reason": "Missing pad, target region and support declarations"})
                    continue
                roles = {b["id"]: b["role"] for b in config["bodies"]}
                spec = event["alignment"]
                if (roles.get(spec["support"]) != "fixed" or roles.get(event["body"]) != "free"
                        or any(roles.get(pad["body"]) not in {"slider", "kinematic"} for pad in spec["pads"])):
                    raise ValueError("Alignment needs a fixed tabletop, a free target and driven jaw geometry")
                checks.append(evaluate_grasp(geo, poses, times, ids, event["body"], event["capture_s"], event["alignment"]))
    views = config.get("alignment_observations", [])
    if views:
        from .kinematics import RobotModel
        from .recording import calibration

        import cv2
        cameras, _ = calibration(config)
        robot = RobotModel(config["urdf"])
        geo = read_json(Path(geometry_dir) / "geometry.json")["bodies"]
        with np.load(Path(plan_dir) / "trajectory.npz") as plan:
            ids = plan["body_ids"].tolist()
            names = plan["joint_names"].tolist()
            for obs in views:
                frame = obs["frame"] - 1
                if not 0 <= frame < len(plan["times"]):
                    raise ValueError("Camera observation frame must be on the planned timeline")
                cam = cameras[obs["camera"]]
                links = robot.fk(dict(zip(names, plan["q"][frame])), plan["roots"][frame])
                optical = links[cam["parent_link"]] @ np.asarray(cam["T_link_optical"])
                body = obs["body"]
                vertex = patch(geo[body]["vertices"], [obs["vertex"]])
                point = world(vertex, plan["body_transforms"][frame, ids.index(body)])[0]
                local = np.linalg.solve(optical, np.r_[point, 1.])[:3]
                pixel = np.asarray(obs["pixel"], dtype=float)
                tolerance = float(obs["max_error_px"])
                if (pixel.shape != (2,) or not np.isfinite(pixel).all() or np.any(pixel < 0)
                        or np.any(pixel >= cam["image_size"]) or not np.isfinite(tolerance) or tolerance <= 0):
                    raise ValueError("Expected a visible reference pixel and positive pixel tolerance")
                error = None
                if local[2] > 0:
                    projected, _ = cv2.projectPoints(local, np.zeros(3), np.zeros(3), np.asarray(cam["K"], float),
                                                      np.asarray(cam["distortion_opencv"], float))
                    error = float(np.linalg.norm(projected.reshape(2) - pixel))
                checks.append({"body": body, "frame": frame + 1, "camera": obs["camera"],
                               "error_px": error, "passed": error is not None and error <= tolerance})
    result = {"observed_landmarks": len(views), "status": "passed" if all(c["passed"] for c in checks) else "needs_review",
              "declared_events": len(events), "checks": checks}
    write_json(Path(out) / "grasp_alignment.json", result)
    return result
