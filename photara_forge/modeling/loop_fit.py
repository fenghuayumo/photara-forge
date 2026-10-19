"""Bounded fixed-topology search with independent topology and shape gates."""
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from photara_forge.evaluator.boundary_distance import boundary_metrics
from photara_forge.evaluator.visualize import mask_overlay, write_rgb
from photara_forge.modeling.edge_loops import LoopModel
from photara_forge.reference.bundle import ReferenceBundle
from photara_forge.reference.view_split import split_reference_views
from photara_forge.renderer.software import render_meshes


@dataclass
class FitConfig:
    iterations: int = 8
    step_fraction: float = 0.15
    min_improvement: float = 1e-5
    max_view_iou_drop: float = 0.01
    min_iou: float = 0.93
    max_boundary: float = 0.03
    min_angle: float = 15.0
    max_edge_ratio: float = 8.0
    max_warp: float = 45.0
    sparse_weight: float = 0.0
    max_candidates: int = 200
    smoothness_weight: float = 0.01

    def validate(self):
        if type(self.iterations) is not int or self.iterations < 0 or type(self.max_candidates) is not int or self.max_candidates < 1:
            raise ValueError("invalid search budget")
        if not all(np.isfinite(v) and v >= 0 for v in asdict(self).values()):
            raise ValueError("configuration must be finite and nonnegative")
        if not 0 < self.step_fraction <= 1 or not 0 <= self.min_iou <= 1 or self.max_edge_ratio < 1:
            raise ValueError("invalid search step or acceptance threshold")


def topology_report(model, config):
    parts, violations = {}, []
    for name, cage in model.cages().items():
        q = cage.quality()
        parts[name] = q
        for key in ("boundary_edges", "non_manifold_edges", "degenerate_triangles"):
            if q[key]:
                violations.append(f"{name}:{key}")
        if not q["winding_consistent"]:
            violations.append(f"{name}:winding")
        if q["min_angle_degrees"] < config.min_angle:
            violations.append(f"{name}:angle")
        if q["max_edge_ratio"] > config.max_edge_ratio:
            violations.append(f"{name}:edge_ratio")
        if q["max_warp_degrees"] > config.max_warp:
            violations.append(f"{name}:warp")
    return {"parts": parts, "violations": violations, "passed": not violations,
            "limitations": ["Inter-part intersections and anatomical edge flow are not automatically certified.",
                            "Self-intersection detection is not implemented."]}


def evaluate(model, views, config, points=None, output=None):
    cages = model.cages()
    meshes = {name: cage.triangles() for name, cage in cages.items()}
    per_view = []
    per_part = {name: [] for name in cages}
    for name, view in views.items():
        render = render_meshes(meshes, view.camera)
        union = np.logical_or(view.mask, render.mask).sum()
        iou = float(np.logical_and(view.mask, render.mask).sum()/union) if union else 1.0
        b = boundary_metrics(view.mask, render.mask)
        distance = None if b is None else float(b.normalized_p95)
        per_view.append(dict(view=name, iou=iou, boundary_p95_norm=distance))
        for part_id, reference_mask in view.part_masks.items():
            if part_id not in cages:
                continue
            prediction = render.part_mask(part_id)
            part_union = np.logical_or(reference_mask, prediction).sum()
            per_part[part_id].append(float(np.logical_and(reference_mask, prediction).sum()/part_union) if part_union else 1.0)
        if output is not None:
            folder = Path(output)/name
            folder.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(folder/"mask.png"), render.mask.astype(np.uint8)*255)
            write_rgb(folder/"overlay.png", mask_overlay(view.mask, render.mask))
    distances = [r["boundary_p95_norm"] for r in per_view]
    boundary = float(np.mean(distances)) if all(d is not None for d in distances) else None
    iou = float(np.mean([r["iou"] for r in per_view]))
    sparse = None
    if points is not None:
        # Explicitly a vertex proxy, not a point-to-surface Chamfer measurement.
        vertices = np.vstack([c.vertices for c in cages.values()])
        scale = max(float(np.linalg.norm(np.ptp(points, axis=0))), 1e-9)
        sparse = float(np.mean(cKDTree(vertices).query(points)[0])/scale)
    smoothness = []
    for part in model.parts:
        centers = np.asarray([r.center for r in part.rings])
        radii = np.asarray([r.radii for r in part.rings])
        scale = max(float(np.linalg.norm(np.ptp(centers, axis=0))), 1e-9)
        if len(centers) > 2:
            smoothness.append(float(np.mean(np.diff(centers, n=2, axis=0)**2)/scale**2
                                    + np.mean(np.diff(radii, n=2, axis=0)**2)/scale**2))
    regularization = float(np.mean(smoothness)) if smoothness else 0.0
    score = (iou - (boundary if boundary is not None else 1.0)
             - config.sparse_weight*(sparse or 0.0) - config.smoothness_weight*regularization)
    quality = topology_report(model, config)
    part_metrics = {name: float(np.mean(values)) if values else None for name,values in per_part.items()}
    shape_passed = (min(r["iou"] for r in per_view) >= config.min_iou
                    and all(value is None or value >= config.min_iou for value in part_metrics.values())
                    and boundary is not None and boundary <= config.max_boundary)
    return dict(iou_mean=iou, boundary_p95_norm=boundary, per_view=per_view,
                sparse_vertex_distance_normalized=sparse, smoothness_penalty=regularization, objective=score,
                part_iou=part_metrics, topology=quality, shape_passed=shape_passed,
                passed=quality["passed"] and shape_passed)


def _json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def fit_loops(model_path, reference_path, out_dir, *, config=None, held_out=(), sparse_path=None,
              run_blender=False, blender_bin=None):
    config = config or FitConfig()
    config.validate()
    executable = None
    if run_blender:
        from photara_forge.blender_backend.executor import find_blender_executable
        executable = find_blender_executable(blender_bin)
        if not executable:
            raise ValueError("Blender executable not found")
    out = Path(out_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("output must be a new or empty directory")
    model = LoopModel.load(model_path)
    bundle = ReferenceBundle.load(reference_path)
    if model.units != bundle.units:
        raise ValueError("model and reference units must match explicitly")
    all_views = bundle.load_data(Path(reference_path).parent)
    for name in all_views:
        if Path(name).name != name or name in (".", "..") or any(c in name for c in "/\\:"):
            raise ValueError("unsafe camera name")
    if held_out:
        split = split_reference_views(all_views, held_out)
        views, reserved = split.optimization, split.held_out
    else:
        views, reserved = all_views, {}
    points = None
    if sparse_path:
        points = np.load(sparse_path, allow_pickle=False)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
            raise ValueError("sparse points must be finite nonempty Nx3 NPY")
        if reserved:
            raise ValueError("held-out mode disallows shared sparse priors to prevent geometry leakage")
    if config.sparse_weight and points is None:
        raise ValueError("sparse_weight requires explicit sparse points")
    initial = evaluate(model, views, config, points)
    if not initial["topology"]["passed"]:
        raise ValueError("initial cage fails topology gates: " + ", ".join(initial["topology"]["violations"]))
    out.mkdir(parents=True, exist_ok=True)
    best, report, history = model.clone(), initial, []
    versions = out/"versions"
    versions.mkdir()
    best.save(versions/"v0000.json")
    accepted, evaluated, stop = 0, 0, "iteration_budget"
    for iteration in range(config.iterations):
        winner = None
        for pi, part in enumerate(best.parts):
            controls = [(key, [key]) for key in part.bounds]
            controls += [(f"group:{name}", keys) for name, keys in part.parameter_groups.items()]
            for key, keys in controls:
                for sign in (-1, 1):
                    if evaluated >= config.max_candidates:
                        break
                    before = {k: part.value(k) for k in keys}
                    span = min(part.bounds[k][1]-part.bounds[k][0] for k in keys)
                    delta = sign*span*config.step_fraction/(1+iteration//2)
                    delta = float(np.clip(delta,
                                          max(part.bounds[k][0]-before[k] for k in keys),
                                          min(part.bounds[k][1]-before[k] for k in keys)))
                    if delta == 0:
                        continue
                    after = {k: v+delta for k,v in before.items()}
                    candidate = best.clone()
                    record = dict(parent=f"v{accepted:04d}", part=part.id, key=key, before=before, after=after, accepted=False)
                    evaluated += 1
                    try:
                        for k, value in after.items():
                            candidate.parts[pi].set_value(k, value)
                        result = evaluate(candidate, views, config, points)
                        eligible = (result["topology"]["passed"]
                                    and result["objective"] > report["objective"]+config.min_improvement
                                    and all(value is None or value >= report["part_iou"][name]-config.max_view_iou_drop for name,value in result["part_iou"].items())
                                    and all(c["iou"] >= b["iou"]-config.max_view_iou_drop for c,b in zip(result["per_view"], report["per_view"])))
                        record.update(metrics=result, reason="eligible" if eligible else "quality, regression or improvement gate")
                        if eligible and (winner is None or result["objective"] > winner[1]["objective"]):
                            winner = (candidate, result, record)
                    except ValueError as exc:
                        record["reason"] = str(exc)
                    history.append(record)
        if winner is None:
            stop = "candidate_budget" if evaluated >= config.max_candidates else "no_improvement"
            break
        best, report, record = winner
        record["accepted"] = True
        record["reason"] = "accepted improvement; topology and per-view regression gates passed"
        accepted += 1
        best.save(versions/f"v{accepted:04d}.json")
        _json(out/"history.json", history)
    best.save(out/"model.json")
    best.export_obj(out/"base_cage.obj")
    initial = evaluate(model, views, config, points, out/"initial")
    final = evaluate(best, views, config, points, out/"final")
    held_reports = None if not reserved else dict(initial=evaluate(model, reserved, config), final=evaluate(best, reserved, config))
    provenance = dict(dense_geometry_loaded=False, optimization_views=list(views), held_out_views=list(reserved),
                      cameras={n: v.camera.to_dict() for n,v in all_views.items()},
                      input_hashes={str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in [model_path, reference_path]+([sparse_path] if sparse_path else [])},
                      sparse_prior_source="user-declared sparse NPY; origin is not inferred" if points is not None else None)
    assets = [Path(reference_path).parent/v.mask_path for v in bundle.views if v.mask_path]
    assets += [Path(reference_path).parent/p for v in bundle.views for p in v.part_mask_paths.values()]
    provenance["mask_hashes"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in assets}
    result = dict(initial=initial, final=final, held_out=held_reports, config=asdict(config), history=history,
                  accepted=accepted, evaluated=evaluated, stop=stop, provenance=provenance,
                  status="passed" if final["passed"] else "needs_refinement")
    _json(out/"report.json", result)
    _json(out/"history.json", history)
    write_blender_delivery(best, all_views, out)
    if executable:
        process = subprocess.run([executable, "--background", "--factory-startup", "--python", str((out/"build_blend.py").resolve())],
                                 capture_output=True, text=True, timeout=180)
        (out/"blender.log").write_text(process.stdout+process.stderr, encoding="utf-8")
        if process.returncode or not (out/"editable_cage.blend").is_file():
            raise RuntimeError("Blender delivery failed; see blender.log")
        result["blend"] = str(out/"editable_cage.blend")
        _json(out/"report.json", result)
    return result


def write_blender_delivery(model, views, out):
    """Build Blender data directly from quads; do not round-trip through Trimesh."""
    data = dict(parts={n: dict(vertices=c.vertices.tolist(), quads=c.quads.tolist()) for n,c in model.cages().items()},
                cameras={n: v.camera.to_dict() for n,v in views.items()}, units=model.units)
    _json(Path(out)/"delivery.json", data)
    script = '''import bpy, json
from pathlib import Path
from mathutils import Matrix
root = Path(__file__).resolve().parent
data = json.loads((root / "delivery.json").read_text())
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.scene.unit_settings.system = "METRIC" if data["units"] == "m" else "NONE"
base_scene = bpy.context.scene
mesh_objects = []
for name, part in data["parts"].items():
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(part["vertices"], [], part["quads"])
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    mesh_objects.append(obj)
    sub = obj.modifiers.new("Optional subdivision", "SUBSURF")
    sub.levels = 1
    sub.show_viewport = sub.show_render = False
for name, c in data["cameras"].items():
    camera = bpy.data.cameras.new(name)
    obj = bpy.data.objects.new(name, camera)
    bpy.context.collection.objects.link(obj)
    R = Matrix(c["rotation"])
    t = Matrix.Translation(c["translation"]).translation
    pose = R.transposed().to_4x4()
    pose.translation = -(R.transposed() @ t)
    obj.matrix_world = pose @ Matrix.Diagonal((1,-1,-1,1))
    camera.sensor_fit = "HORIZONTAL"
    camera.sensor_width = 36
    camera.lens = c["fx"] * 36 / c["width"]
    camera.shift_x = ((c["width"]-1)/2-c["cx"])/c["width"]
    camera.shift_y = (c["cy"]-(c["height"]-1)/2)/c["width"] * c["fx"]/c["fy"]
    camera["fixed_calibration"] = json.dumps(c)
    camera.clip_start = c["near"]
    camera.clip_end = c["far"]
    scene = base_scene if base_scene.camera is None else bpy.data.scenes.new("View_" + name)
    if scene != base_scene:
        for mesh_obj in mesh_objects:
            scene.collection.objects.link(mesh_obj)
        scene.collection.objects.link(obj)
    scene.unit_settings.system = base_scene.unit_settings.system
    scene.camera = obj
    scene.render.resolution_x = c["width"]
    scene.render.resolution_y = c["height"]
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1
    scene.render.pixel_aspect_y = c["fx"]/c["fy"]
bpy.ops.wm.save_as_mainfile(filepath=str(root / "editable_cage.blend"))
'''
    (Path(out)/"build_blend.py").write_text(script, encoding="utf-8")
