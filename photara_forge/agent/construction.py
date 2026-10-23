"""Atomic parameterized construction plans, with finite and complexity bounds."""
from __future__ import annotations

import json
import re
import numpy as np

from photara_forge.scene.graph import PartNode
from photara_forge.scene.geometry import build_scene_meshes

PARAMETERS = {
    'box': {'extents'}, 'cylinder': {'radius', 'height', 'sections'},
    'sphere': {'radius', 'subdivisions'},
    'lathe': {'profile', 'outer_radius', 'height', 'wall_thickness', 'bottom_thickness', 'sections'},
    'torus_arc': {'major_radius', 'minor_radius', 'arc_degrees', 'arc_segments', 'tube_sections'},
    'tube': {'path', 'radius', 'sections', 'subdivisions'},
    'curve_sweep': {'path', 'radius', 'sections', 'subdivisions'},
}


def _check_part(part):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', part.id):
        raise ValueError('part ID must use 1..64 letters, digits, underscores or hyphens')
    allowed = PARAMETERS.get(part.semantic_type)
    if allowed is None or set(part.parameters) - allowed:
        raise ValueError('unsupported family or geometry parameters')
    for key, value in part.parameters.items():
        array = np.asarray(value)
        if array.dtype.kind not in 'iuf' or not np.isfinite(array).all():
            raise ValueError('geometry requires finite numeric parameters')
        if key in {'sections', 'arc_segments', 'tube_sections', 'subdivisions'}:
            limit = 4 if key == 'subdivisions' else 128
            if array.ndim or float(value) != int(value) or not 0 <= value <= limit:
                raise ValueError('resolution exceeds construction budget')
        if key in {'profile', 'path'} and (array.ndim != 2 or len(array) > 128):
            raise ValueError('profile/path must have at most 128 points')
        if key in {'radius', 'height', 'outer_radius', 'wall_thickness', 'bottom_thickness',
                   'major_radius', 'minor_radius', 'extents'} and (array <= 0).any():
            raise ValueError('dimensions must be positive')
    transform = part.transform
    if set(transform) != {'position', 'rotation_euler_deg', 'scale'}:
        raise ValueError('unknown transform group')
    if any(not np.isfinite(np.asarray(v, dtype=float)).all() for v in transform.values()):
        raise ValueError('transform must be finite')
    if any(v <= 0 for v in transform['scale']):
        raise ValueError('scale must be positive')


def apply_modeling_operations(scene, operations):
    from photara_forge.agent.visual_loop import apply_actions
    from photara_forge.experiments import _validate_parameterized_scene

    if not isinstance(operations, list) or not 1 <= len(operations) <= 8:
        raise ValueError('provide 1..8 modeling operations')
    if len(json.dumps(operations, allow_nan=False)) > 64000:
        raise ValueError('plan exceeds construction budget')
    candidate = scene.clone()
    for op in operations:
        if not isinstance(op, dict):
            raise ValueError('operation must be an object')
        kind = op.get('operation')
        if kind == 'set_parameter':
            if set(op) != {'operation', 'part_id', 'parameter', 'value'}:
                raise ValueError('invalid set_parameter fields')
            candidate = apply_actions(candidate, [{k: v for k, v in op.items() if k != 'operation'}])
        elif kind == 'add_part':
            if set(op) != {'operation', 'part'} or not isinstance(op['part'], dict):
                raise ValueError('add_part requires a part object')
            if set(op['part']) - {'id', 'semantic_type', 'parameters', 'transform', 'description'}:
                raise ValueError('new parts cannot assign editing policies')
            part = PartNode.from_dict(op['part'])
            _check_part(part)
            candidate.add_part(part)
        elif kind == 'replace_part':
            if set(op) != {'operation', 'part_id', 'semantic_type', 'parameters'}:
                raise ValueError('invalid replace_part fields')
            part = candidate.part(op['part_id'])
            if part.protected_parameters or part.id in scene.metadata.get('protected_parts', []):
                raise ValueError('protected parts cannot be replaced')
            part.semantic_type = op['semantic_type']
            part.parameters = op['parameters']
            _check_part(part)
        else:
            raise ValueError('unsupported modeling operation')
    if len(candidate.parts) > 128:
        raise ValueError('part count exceeds construction budget')
    for part in candidate.parts.values():
        _check_part(part)
    _validate_parameterized_scene(candidate)
    meshes = build_scene_meshes(candidate)
    if sum(len(m.faces) for m in meshes.values()) > 250000:
        raise ValueError('face count exceeds construction budget')
    return candidate
