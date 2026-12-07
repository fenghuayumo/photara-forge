"""Joint translation/yaw search that preserves each object's internal assembly."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from photara_forge.agent.controller import GeometryAgentController
from photara_forge.evaluator.report import evaluate_scene, score_report
from photara_forge.scene.geometry import build_scene_meshes
from photara_forge.scene.spatial import spatial_penalty, audit_scene_spatial
from photara_forge.renderer.software import render_meshes, composite_observed_occluder
from photara_forge.evaluator.silhouette import silhouette_iou


def move_assembly(scene, part_ids, translation, yaw_deg):
    """Apply one world rigid transform, around the assembly's mean part origin."""
    candidate = scene.clone()
    pivot = np.mean([scene.part(p).transform['position'] for p in part_ids], axis=0)
    rotation = Rotation.from_euler('z', yaw_deg, degrees=True)
    for name in part_ids:
        part = candidate.part(name)
        part.transform['position'] = (pivot + rotation.apply(
            np.asarray(part.transform['position'])-pivot) + translation).tolist()
        original = Rotation.from_euler('xyz', part.transform['rotation_euler_deg'], degrees=True)
        part.transform['rotation_euler_deg'] = (rotation * original).as_euler('xyz', degrees=True).tolist()
    return candidate


def optimize_assemblies(scene, reference, groups, out_dir, *, config, max_evaluations=80,
                        spatial_weight=10.):
    """Bounded local search; fixed shape, scale, camera and assembly transforms."""
    if type(max_evaluations) is not int or max_evaluations < 1:
        raise ValueError('layout max_evaluations must be positive')
    if not np.isfinite(spatial_weight) or spatial_weight <= 0:
        raise ValueError('spatial_weight must be positive')
    assigned, variables, bounds = set(), [], []
    for group in groups:
        ids = group['parts']
        if not ids or len(set(ids)) != len(ids) or assigned.intersection(ids):
            raise ValueError('assembly groups must be nonempty and disjoint')
        assigned.update(ids)
        for name in ids:
            scene.part(name)
        if set(group.get('bounds', {})) - {'x', 'y', 'z', 'yaw_deg'}:
            raise ValueError('only rigid translation and world yaw are supported')
        for axis, limits in group.get('bounds', {}).items():
            low, high = limits
            if not np.isfinite([low, high]).all() or not low <= 0 <= high:
                raise ValueError('layout delta bounds must contain zero')
            if low < high:
                variables.append((ids, axis))
                bounds.append((low, high))
    if not groups or len({g['id'] for g in groups}) != len(groups):
        raise ValueError('assembly group IDs must be nonempty and unique')
    if assigned != set(scene.parts):
        raise ValueError('every part must belong to exactly one assembly, including room surfaces')
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise ValueError('layout output must be new or empty')
    out.mkdir(parents=True, exist_ok=True)
    controller = GeometryAgentController(scene, reference, run_dir=out/'validation', config=config)
    meshes = build_scene_meshes(scene)
    scale = max(float(np.linalg.norm(np.ptp(np.concatenate([m.vertices for m in meshes.values()]), axis=0))), 1e-9)
    history, best, fallback = [], None, None

    def objective(values):
        nonlocal best, fallback
        if len(history) >= max_evaluations:
            return 1e9
        candidate = scene.clone()
        for group in groups:
            translation, yaw = np.zeros(3), 0.
            for (ids, axis), (low, high), value in zip(variables, bounds, values):
                if ids != group['parts']:
                    continue
                delta = low + float(value)*(high-low)
                if axis == 'yaw_deg':
                    yaw = delta
                else:
                    translation['xyz'.index(axis)] = delta
            candidate = move_assembly(candidate, group['parts'], translation, yaw)
        report = evaluate_scene(candidate, reference, capture=False,
                                surface_sample_count=config.surface_sample_count).report
        # The reference's semantic object IDs differ from component surface IDs.
        # Render unions in a shared z-buffer to measure actual visible groups.
        meshes = build_scene_meshes(candidate)
        grouped = {g['id']: trimesh.util.concatenate([meshes[p] for p in g['parts']]) for g in groups}
        group_ious = {}
        for name, view in reference.items():
            render = render_meshes(grouped, view.camera)
            if view.occluder_depth is not None:
                render = composite_observed_occluder(render, view.occluder_depth)
            for group in groups:
                ident = group['id']
                if ident not in view.part_masks:
                    raise ValueError('missing reference group mask: '+ident)
                group_ious[name+':'+ident] = silhouette_iou(view.part_masks[ident], render.part_mask(ident))
        if any(v is None for v in group_ious.values()):
            raise ValueError('unscorable assembly mask')
        score = .8*float(score_report(report)) + .2*float(np.mean(list(group_ious.values())))
        loss = 1-score + spatial_weight*spatial_penalty(report.spatial, distance_scale=scale)
        if not np.isfinite(loss):
            raise ValueError('nonfinite assembly layout objective')
        acceptance = controller._acceptance(candidate, report)
        for name, iou in group_ious.items():
            if iou < config.min_view_iou:
                acceptance['failures'].append('assembly_iou:'+name)
        acceptance['passed'] = not acceptance['failures']
        acceptance['assembly_iou'] = group_ious
        state = (loss, score, candidate, report, acceptance)
        if fallback is None or loss < fallback[0]:
            fallback = state
        if acceptance['passed'] and (best is None or score > best[1]):
            best = state
        history.append(dict(loss=loss, score=score, acceptance=acceptance, variables=list(map(float, values))))
        return loss

    start = np.array([-low/(high-low) for low, high in bounds])
    objective(start)
    # Seed narrow planar contact tolerances analytically, moving the complete
    # assembly. Pixel-error line searches alone often miss these small intervals.
    if variables and len(history) < max_evaluations:
        repaired = scene.clone()
        deltas = np.zeros(len(variables))
        for spec in scene.spatial_constraints:
            spatial = audit_scene_spatial(repaired, build_scene_meshes(repaired))
            record = next(r for r in spatial['constraints'] if r['name'] == spec['name'])
            correction = record.get('translation_correction_world')
            if record['status'] != 'failed' or correction is None:
                continue
            group = next((g for g in groups if spec['source'] in g['parts']), None)
            if group is None or spec['target'] in group['parts']:
                continue
            updates = []
            for axis, delta in zip('xyz', correction):
                if abs(delta) < 1e-12:
                    continue
                index = next((i for i, (ids, key) in enumerate(variables)
                              if ids == group['parts'] and key == axis), None)
                if index is None or not bounds[index][0] <= deltas[index]+delta <= bounds[index][1]:
                    updates = []
                    break
                updates.append((index, delta))
            if updates:
                repaired = move_assembly(repaired, group['parts'], np.array(correction), 0.)
                for index, delta in updates:
                    deltas[index] += delta
        seed = np.array([(value-low)/(high-low) for value, (low, high) in zip(deltas, bounds)])
        if not np.allclose(seed, start) and objective(seed) < history[0]['loss']:
            start = seed
    if variables and len(history) < max_evaluations:
        minimize(objective, start, method='Powell', bounds=[(0., 1.)]*len(start),
                 options={'maxfev': max_evaluations-len(history), 'xtol': 1e-4, 'ftol': 1e-5})
    _, score, chosen, report, acceptance = best or fallback
    chosen.save(out/'scene.json')
    report.save(out/'report.json')
    result = dict(status='passed' if acceptance['passed'] else 'needs_review',
                  scene=str((out/'scene.json').resolve()), acceptance=acceptance,
                  score=score, history=history, groups=copy.deepcopy(groups))
    (out/'result.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    return result
