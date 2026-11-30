"""Reproducible tabletop XY trials for an existing free-body pick-and-hold."""
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from .config import load_config, validate_config
from .io import read_json, write_json


def apply_spawn_offsets(config, geometry):
    """Move the simulation start pose while retaining the authored bake frame."""
    for spawn in config.get("spawn_offsets", []):
        fruit = geometry["bodies"][spawn["body"]]
        table = geometry["bodies"][spawn["support"]]
        authored = np.asarray(fruit["matrix"], dtype=float)
        original_world = np.asarray(fruit["vertices"]) @ authored[:3, :3].T + authored[:3, 3]
        center = (original_world[:, :2].min(axis=0) + original_world[:, :2].max(axis=0)) / 2
        delta = (np.asarray(spawn["target_xy_m"]) - center if "target_xy_m" in spawn
                 else np.asarray(spawn["delta_xy_m"]))
        transform = authored.copy()
        transform[:2, 3] += delta
        table_pose = np.asarray(table["matrix"])
        table_world = np.asarray(table["vertices"]) @ table_pose[:3, :3].T + table_pose[:3, 3]
        top_z = table_world[:, 2].max()
        tabletop = table_world[np.abs(table_world[:, 2] - top_z) <= .001, :2]
        hull = ConvexHull(tabletop)
        edge_distance = (original_world[:, :2] + delta) @ hull.equations[:, :2].T + hull.equations[:, 2]
        margin = -float(edge_distance.max())
        gap = float(original_world[:, 2].min() - top_z)
        tolerance = next(s.get("tolerance_m", .005) for s in config["supports"]
                         if (s["body"], s["support"]) == (spawn["body"], spawn["support"]))
        if margin < spawn["edge_margin_m"] - 1e-8 or abs(gap) > tolerance:
            raise ValueError(f"Unsupported spawn for {spawn['body']}: footprint margin {margin:.4f} m, bottom gap {gap:.4f} m")
        fruit["authored_matrix"] = authored.tolist()
        fruit["matrix"] = transform.tolist()
        fruit["spawn_support"] = {**spawn, "delta_xy_m": delta.tolist(), "center_xy_m": (center + delta).tolist(),
                                   "footprint_margin_m": margin, "bottom_gap_m": gap}


def trial_config(base, fruit, palm, support, delta, approach, margin, *, absolute=False):
    config = deepcopy(base)
    holds = [h for h in config.get("acceptance", {}).get("holds", [])
             if (h["body"], h["relative_to"]) == (fruit, palm)]
    if len(holds) != 1 or len(config["acceptance"]["holds"]) != 1 or config["acceptance"].get("deposits"):
        raise ValueError("Select a single-fruit pick-and-hold baseline with one hold and no deposit")
    if config.get("grasp_constraints"):
        raise ValueError("Position trials require a contact-only baseline, without assisted grasp constraints")
    tasks = [task for task in config.get("planning", {}).get("tasks", []) if task["body"] == palm]
    if len(tasks) != 1 or not config.get("urdf") or not config.get("recording", {}).get("joint_states"):
        raise ValueError("Position trials require recorded joints and one bounded IK task for the palm")
    drives = [drive for drive in config.get("drives", []) if drive["parent"] == palm]
    if len(drives) != 2 or np.dot(drives[0]["axis_parent"], drives[1]["axis_parent"]) > -.95:
        raise ValueError("Position trials require two opposing driven fingers for the selected palm")
    fingers = [drive["body"] for drive in drives]
    excluded = {frozenset(pair) for pair in config.get("collision_exclusions", [])}
    if any(frozenset([fruit, finger]) in excluded for finger in fingers):
        raise ValueError("Fruit-to-finger contact must be enabled for every audited finger")
    hold = holds[0]
    hold["contact_bodies"] = fingers
    hold.setdefault("min_contact_fraction", .8)
    hold.setdefault("min_contact_force_n", .05)
    pairs = config["physics"].setdefault("contact_pairs", [])
    for finger in fingers:
        if not any(set(pair) == {fruit, finger} for pair in pairs):
            pairs.append([fruit, finger])
    position_key = "target_xy_m" if absolute else "delta_xy_m"
    config["spawn_offsets"] = [{"body": fruit, "support": support, position_key: list(delta),
                                "edge_margin_m": margin}]
    tasks[0]["spawn_tracking"] = {"body": fruit, "approach_s": list(approach)}
    for body in [palm, *fingers]:
        pairs = config["acceptance"].setdefault("clearance_pairs", [])
        if not any((p["body"], p["support"]) == (body, support) for p in pairs):
            pairs.append({"body": body, "support": support})
    # Reference pixels of the deliberately moved fruit no longer describe the trial.
    config["alignment_observations"] = [obs for obs in config.get("alignment_observations", []) if obs["body"] != fruit]
    config.pop("visual_review", None)
    return validate_config(config)


def run_batch(config_path, out, *, fruit, palm, support, bounds=None, xy=None, approach, seed=42, samples=4,
              margin=.01, prepare_only=False, resume=False, include_boundary=False):
    from .workflow import run_video_sim
    from .validation import validate_physics

    approach = np.asarray(approach, dtype=float)
    if (approach.shape != (2,) or not np.isfinite(approach).all()
            or not 0 <= approach[0] < approach[1] or not np.isfinite(margin) or margin < 0):
        raise ValueError("Require a nonnegative finite margin and 0 <= approach start < end")
    if (bounds is None) == (xy is None):
        raise ValueError("Choose explicit XY targets or randomized offset bounds")
    absolute = xy is not None
    boundary = []
    if absolute:
        if include_boundary:
            raise ValueError("Boundary testing requires randomized offset bounds")
        positions = np.asarray(xy, dtype=float)
        if positions.ndim != 2 or positions.shape[1] != 2 or not len(positions) or not np.isfinite(positions).all():
            raise ValueError("Each explicit target needs two finite XY coordinates")
        sampling = {"mode": "explicit"}
    else:
        bounds = np.asarray(bounds, dtype=float).reshape(2, 2)
        if (not np.isfinite(bounds).all() or np.any(bounds[:, 0] > bounds[:, 1])
                or not np.any(bounds[:, 0] < bounds[:, 1]) or samples < 1 or seed < 0):
            raise ValueError("Require ordered finite XY ranges with a nonzero span, positive samples and nonnegative seed")
        rng = np.random.default_rng(seed)
        positions = np.vstack(([0., 0.], rng.uniform(bounds[:, 0], bounds[:, 1], (samples, 2))))
        sampling = {"seed": seed, "bounds_xy_m": bounds.tolist()}
        if include_boundary:
            if np.any(bounds[:, 0] == bounds[:, 1]):
                raise ValueError("Boundary testing requires a rectangle with nonzero width and depth")
            x, y = bounds
            boundary = [*product(x, y), *product(x, [y.mean()]), *product([x.mean()], y)]
            positions = np.vstack((positions, boundary))
            sampling["include_boundary"] = True
    base = load_config(config_path)
    variants = [trial_config(base, fruit, palm, support, position, approach, margin, absolute=absolute)
                for position in positions.tolist()]
    out = Path(out).resolve()
    manifest_path = out / "batch.json"
    position_key = "target_xy_m" if absolute else "delta_xy_m"
    manifest = {**sampling, "approach_s": approach.tolist(),
                "fruit": fruit, "palm": palm, "support": support, "edge_margin_m": margin,
                "trials": [{"id": f"trial_{i:03d}", position_key: position, "baseline": not absolute and i == 0}
                           for i, position in enumerate(positions.tolist())]}
    if include_boundary:
        for trial in manifest["trials"][samples+1:]:
            trial["boundary"] = True
    if resume:
        if read_json(manifest_path) != manifest:
            raise ValueError("Batch sampling parameters changed; choose a new output directory")
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError("New batch output directory must be empty")
        write_json(manifest_path, manifest)
    for trial, variant in zip(manifest["trials"], variants):
        path = out / "configs" / (trial["id"] + ".json")
        if path.exists():
            if read_json(path) != variant:
                raise ValueError(f"Trial config changed: {path}")
        else:
            write_json(path, variant)
    if prepare_only:
        return {"status": "prepared", "manifest": str(manifest_path), "trials": len(variants)}
    results = []
    for trial in manifest["trials"]:
        run = out / trial["id"]
        print(f"Running {trial['id']} with {position_key} {trial[position_key]}", flush=True)
        result = run_video_sim(out / "configs" / (trial["id"] + ".json"), run,
                               resume=(run / "workflow.json").exists(), until="validation")
        state = read_json(run / "workflow.json") if (run / "workflow.json").exists() else {}
        stages = state.get("stages", {})
        validation = stages.get("validation", {})
        passed = validation.get("status") == "passed"
        physics_validation = validation.get("result", {}).get("physics")
        if physics_validation is None and stages.get("physics", {}).get("status") == "passed":
            physics_validation = validate_physics(state["config"], stages["geometry"]["directory"],
                                                  stages["physics"]["directory"])
        bake = stages.get("bake")
        bake_receipt = Path(bake["directory"]) / "bake.json" if bake else None
        results.append({**trial, "physical_pass": passed, "result": result,
                        "physics_validation": physics_validation,
                        "bake": read_json(bake_receipt) if bake_receipt and bake_receipt.is_file() else None})
        write_json(out / "results.json", {"status": "running", "trials": results})
    if absolute:
        valid = sum(row["physical_pass"] for row in results)
        summary = {"status": "validated" if valid == len(results) else "needs_review",
                   "requested_targets": len(results), "validated_targets": valid, "trials": results,
                   "force_limit_n": variants[0]["acceptance"]["holds"][0].get("max_contact_force_n")}
        write_json(out / "results.json", summary)
        return summary
    valid = sum(row["physical_pass"] for row in results[1:samples+1])
    summary = {"status": "validated" if all(row["physical_pass"] for row in results) else "needs_review",
               "baseline_pass": results[0]["physical_pass"], "sampled_passes": valid, "sampled_trials": samples,
               "sampled_success_rate": valid / samples, "trials": results,
               "scope": "Simulator ground-truth XY targets, audited bilateral contact and hold; sampled positions only",
               "force_limit_n": variants[0]["acceptance"]["holds"][0].get("max_contact_force_n")}
    if include_boundary:
        summary["boundary_trials"] = len(boundary)
        summary["boundary_passes"] = sum(row["physical_pass"] for row in results[samples+1:])
    write_json(out / "results.json", summary)
    return summary
