"""Atomic parameterized construction plans, with finite and complexity bounds."""
from __future__ import annotations

import json
import re
import numpy as np

from photara_forge.scene.graph import PartNode
from photara_forge.scene.geometry import build_scene_meshes

PARAMETERS = {
    "radial_field_solid": {"radius", "radii", "pole_radii", "relief_strength"},
    "profile_sweep": {"path", "profile", "sections", "rings", "ridge_depth", "ridge_count", "radius_scale", "start", "end"},
    'lobed_solid': {'radius', 'height', 'exponent', 'taper', 'lobe_depth', 'lobes', 'phase_degrees', 'top_dimple', 'bottom_dimple', 'ellipticity', 'sections', 'rings'},
    'fluted_bottle': {'profile', 'wall_thickness', 'bottom_thickness', 'flute_depth', 'flute_count', 'twist_degrees', 'phase_degrees', 'sections'},
    'rounded_panel': {'width', 'depth', 'thickness', 'corner_radius', 'bend', 'crown'},
    'tapered_leg': {'top_width', 'bottom_width', 'height', 'foot_offset'},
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
        elif kind == 'set_radial_patch':
            if set(op) != {'operation', 'part_id', 'row', 'col', 'values'}:
                raise ValueError('radial patch requires part_id, row, col and values')
            part=candidate.part(op['part_id'])
            if part.semantic_type != 'radial_field_solid' or part.id in scene.metadata.get('protected_parts', []) or any(k in part.protected_parameters for k in ('radii', 'parameters.radii')):
                raise ValueError('radial patch requires an editable radial field')
            row,col=op['row'],op['col'];values=np.asarray(op['values'],dtype=float)
            field=np.asarray(part.parameters['radii'],dtype=float).copy()
            if type(row) is not int or type(col) is not int or row<0 or col<0 or values.ndim!=2 or not all(1<=n<=32 for n in values.shape):
                raise ValueError('radial patch must be 1..32 by 1..32 at nonnegative integer coordinates')
            if row+values.shape[0]>field.shape[0] or col+values.shape[1]>field.shape[1] or not np.isfinite(values).all() or (values<.35).any() or (values>1.8).any():
                raise ValueError('radial patch exceeds field or radial bounds')
            field[row:row+values.shape[0],col:col+values.shape[1]]=values
            part.parameters['radii']=field.tolist()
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
