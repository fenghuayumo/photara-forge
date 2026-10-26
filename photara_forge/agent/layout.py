"""Reference-conditioned, joint bounded layout search with fixed object shapes.

This is a derivative-free baseline, not an implementation of a learned layout
model. Rasterized reference agreement and declared spatial relations jointly
guide search; hard geometry and image checks decide final acceptance.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from photara_forge.agent.controller import ControllerConfig, GeometryAgentController
from photara_forge.evaluator.report import evaluate_scene, score_report
from photara_forge.scene.geometry import build_scene_meshes
from photara_forge.scene.spatial import spatial_penalty


def optimize_layout(scene, reference, *, out_dir, max_evaluations=100,
                    spatial_weight=10., config=None):
    """Optimize bounded object transforms while preserving shape parameters."""
    return optimize_parameter_block(scene, reference, out_dir=out_dir,
        max_evaluations=max_evaluations, spatial_weight=spatial_weight, config=config)


def optimize_parameter_block(scene, reference, *, out_dir, max_evaluations=100,
                             spatial_weight=10., config=None, parameter_scope='layout',
                             selection='accepted'):
    """Optimize one permitted parameter block with the other block fixed.

    Uses normalized Powell directions and a strict evaluation budget. Stores the
    best accepted candidate separately from a possibly infeasible search result.
    No relation, scale anchor or hidden geometry is inferred from image evidence.
    """
    if parameter_scope not in {'layout', 'shape'} or selection not in {'accepted', 'proposal'}:
        raise ValueError('invalid parameter scope or selection mode')
    if isinstance(max_evaluations, bool) or not isinstance(max_evaluations, int) or max_evaluations < 1:
        raise ValueError('max_evaluations must be a positive integer')
    deferred_spatial = parameter_scope == 'shape' and selection == 'proposal'
    if not np.isfinite(spatial_weight) or spatial_weight < 0 or (spatial_weight == 0 and not deferred_spatial):
        raise ValueError('spatial_weight must be positive and finite except for deferred shape proposals')
    out = Path(out_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('layout output directory must be new or empty')
    variables, bounds, initial = [], [], []
    for name, part in scene.parts.items():
        for key in part.modifiable_parameters:
            if (key.startswith('transform.') != (parameter_scope == 'layout')
                    or key in part.protected_parameters):
                continue
            if key not in part.parameter_bounds:
                raise ValueError(f'{parameter_scope} variable {name}.{key} requires bounds')
            low, high = map(float, part.parameter_bounds[key])
            value = part.get_value(key)
            if not np.isfinite([low, high, value]).all() or not low <= value <= high:
                raise ValueError(f'invalid {parameter_scope} bounds or initial value for {name}.{key}')
            if key.startswith('transform.scale.') and low <= 0:
                raise ValueError('layout scale bounds must be positive')
            if high == low:
                continue
            variables.append((name, key))
            bounds.append((low, high))
            initial.append((value-low)/(high-low))
    if not variables:
        raise ValueError(f'no bounded modifiable {parameter_scope} variables in scene')
    # Reject malformed declarations before search; missing objects remain unresolved.
    from photara_forge.scene.spatial import audit_scene_spatial
    meshes = build_scene_meshes(scene)
    audit_scene_spatial(scene, meshes)
    vertices = np.concatenate([m.vertices for m in meshes.values()])
    distance_scale = max(float(np.linalg.norm(np.ptp(vertices, axis=0))), 1e-9)
    out.mkdir(parents=True, exist_ok=True)
    controller = GeometryAgentController(scene, reference, run_dir=out,
        config=config or ControllerConfig(capture=False, surface_sample_count=200))
    history, cache = [], {}
    best_search = None
    best_accepted = None
    best_hard_valid = None

    def objective(values):
        nonlocal best_search, best_accepted, best_hard_valid
        signature = tuple(float(x) for x in values)
        if signature in cache:
            return cache[signature]
        if len(history) >= max_evaluations:
            return 1e9
        candidate = scene.clone()
        for (name, key), (low, high), fraction in zip(variables, bounds, values):
            candidate.set_parameter(name, key, low+float(fraction)*(high-low))
        try:
            report = evaluate_scene(candidate, reference, capture=False,
                surface_sample_count=controller.config.surface_sample_count).report
            score = score_report(report)
            penalty = spatial_penalty(report.spatial, distance_scale=distance_scale)
            loss = 1.-score+spatial_weight*penalty
            if not np.isfinite([score, loss]).all():
                raise ValueError('nonfinite layout objective')
            acceptance = controller._acceptance(candidate, report)
            entry = {'evaluation': len(history), 'loss': loss, 'image_score': score,
                     'spatial_penalty': penalty, 'spatial_status': report.spatial['status'],
                     'acceptance': acceptance, 'normalized_variables': list(signature)}
            state = (loss, candidate, report, acceptance, score)
            if best_search is None or loss < best_search[0]:
                best_search = state
            if not controller._hard_violations(candidate, report):
                if best_hard_valid is None or loss < best_hard_valid[0]:
                    best_hard_valid = state
            if acceptance['passed'] and (best_accepted is None or score > best_accepted[4]):
                best_accepted = state
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            loss = 1e9
            entry = {'evaluation': len(history), 'loss': loss, 'error': str(exc),
                     'normalized_variables': list(signature)}
        history.append(entry)
        cache[signature] = float(loss)
        return float(loss)

    objective(np.asarray(initial))
    start = np.asarray(initial)
    if parameter_scope == 'layout' and len(history) < max_evaluations:
        # Narrow contact tolerances are easy to miss with rasterization-driven
        # line searches. Seed exact plane-distance repairs, respecting all edit
        # permissions/bounds, and evaluate them with the ordinary objective.
        repaired = scene.clone()
        for spec in scene.spatial_constraints:
            report = audit_scene_spatial(repaired, build_scene_meshes(repaired))
            record = next(r for r in report['constraints'] if r['name'] == spec['name'])
            correction = record.get('translation_correction_world')
            if record['status'] != 'failed' or correction is None:
                continue
            updates = []
            for axis, delta in zip('xyz', correction):
                if abs(delta) <= 1e-12:
                    continue
                variable = (spec['source'], 'transform.position.'+axis)
                if variable not in variables:
                    updates = []
                    break
                index = variables.index(variable)
                value = repaired.part(variable[0]).get_value(variable[1])+delta
                low, high = bounds[index]
                if not low <= value <= high:
                    updates = []
                    break
                updates.append((variable, value))
            for (name, key), value in updates:
                repaired.set_parameter(name, key, value)
        seed = np.asarray([(repaired.part(name).get_value(key)-low)/(high-low)
            for (name, key), (low, high) in zip(variables, bounds)])
        if objective(seed) < objective(start):
            start = seed
    remaining = max_evaluations-len(history)
    if remaining > 0:
        minimize(objective, start, method='Powell', bounds=[(0., 1.)]*len(initial),
                 options={'maxfev': remaining, 'xtol': 1e-4, 'ftol': 1e-5})
    chosen = best_accepted or best_search
    if selection == 'proposal':
        # Shape changes may require a subsequent layout repair before they can
        # satisfy support/contact. Only the outer transaction may commit them.
        chosen = (best_hard_valid or best_search) if parameter_scope == 'layout' else best_search
    result = {'status': 'passed' if best_accepted else 'failed',
              'evaluations': len(history), 'variables': [list(v) for v in variables],
              'distance_scale': distance_scale, 'spatial_weight': spatial_weight,
              'optimizer': 'bounded_joint_powell', 'history': history,
              'parameter_scope': parameter_scope, 'selection': selection,
              'scope': ('Fixed shapes and camera; ' if parameter_scope == 'layout' else 'Fixed transforms and camera; ')
                       + 'declared relations and available reference views only.'}
    if chosen is not None:
        _, candidate, report, acceptance, score = chosen
        candidate.save(out/'scene.json')
        report.save(out/'report.json')
        result.update(image_score=score, spatial=report.spatial, acceptance=acceptance,
                      scene=str(out/'scene.json'), report=str(out/'report.json'))
        # A proposed scene's status always describes that scene, not a different
        # feasible candidate encountered during search.
        result['status'] = 'passed' if acceptance['passed'] else 'failed'
    (out/'layout_result.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    return result
