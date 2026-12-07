"""Agent-authored material hypotheses, PBR presets, and category-bounded refinement.

SAM supplies instance masks, not physical material labels. The agent supplies
the semantic/material assessment and its visual evidence. No model inference
is performed or claimed by this module.
"""
from __future__ import annotations

import copy
import math
import re

MATERIAL_INPUT_SIZES = {
    'Base Color': 4, 'Roughness': 1, 'Metallic': 1, 'Specular IOR Level': 1,
    'Transmission Weight': 1, 'IOR': 1, 'Coat Weight': 1, 'Coat Roughness': 1,
}
_BASE = {'Base Color': [.5, .5, .5, 1.], 'Metallic': 0., 'Roughness': .5,
         'Transmission Weight': 0., 'IOR': 1.5, 'Specular IOR Level': .5,
         'Coat Weight': 0., 'Coat Roughness': .15}
_DIELECTRIC = {'Metallic': [0., 0.], 'Transmission Weight': [0., 0.],
               'IOR': [1.3, 1.7], 'Roughness': [.05, 1.]}

def _preset(defaults, bounds, candidates):
    return {'defaults': {**copy.deepcopy(_BASE), **defaults},
            'bounds': {'Base Color': [0., 1.], 'Specular IOR Level': [0., 1.],
                       'Coat Weight': [0., 1.], 'Coat Roughness': [0., 1.], **bounds},
            'candidates': candidates}

MATERIAL_PRESETS = {
    'fabric': _preset({'Base Color': [.80, .77, .69, 1.], 'Roughness': .95,
                       'Specular IOR Level': .25},
                      {**_DIELECTRIC, 'Roughness': [.7, 1.]},
                      {'Roughness': [.8, .95, 1.]}),
    'glass': _preset({'Base Color': [.92, .96, .94, 1.], 'Transmission Weight': 1.,
                      'Roughness': .10, 'IOR': 1.45},
                     {'Metallic': [0., 0.], 'Transmission Weight': [.8, 1.],
                      'IOR': [1.4, 1.6], 'Roughness': [.015, .4]},
                     {'Roughness': [.04, .12, .25], 'IOR': [1.4, 1.45, 1.52],
                      'Transmission Weight': [.8, .95, 1.]}),
    'transparent_plastic': _preset({'Base Color': [.92, .95, .96, 1.],
                                   'Transmission Weight': .9, 'Roughness': .15},
                                  {'Metallic': [0., 0.], 'Transmission Weight': [.65, 1.],
                                   'IOR': [1.3, 1.6], 'Roughness': [.04, .5]},
                                  {'Roughness': [.08, .18, .35], 'IOR': [1.4, 1.49, 1.58]}),
    'metal': _preset({'Base Color': [.55, .58, .60, 1.], 'Metallic': 1., 'Roughness': .25},
                     {'Metallic': [.95, 1.], 'Transmission Weight': [0., 0.],
                      'IOR': [1., 3.], 'Roughness': [.03, .85]},
                     {'Roughness': [.10, .25, .45, .65]}),
    # An opaque paint layer is dielectric even when its substrate is steel.
    'painted_metal': _preset({'Base Color': [.10, .24, .43, 1.], 'Roughness': .35,
                              'Coat Weight': .25}, copy.deepcopy(_DIELECTRIC),
                             {'Roughness': [.2, .35, .5], 'Coat Weight': [.1, .25, .45]}),
    'plastic': _preset({'Base Color': [.12, .14, .13, 1.], 'Roughness': .4},
                       copy.deepcopy(_DIELECTRIC), {'Roughness': [.2, .4, .65]}),
    'laminate': _preset({'Base Color': [.025, .025, .023, 1.], 'Roughness': .4},
                        copy.deepcopy(_DIELECTRIC), {'Roughness': [.25, .4, .6]}),
    'stone': _preset({'Base Color': [.12, .12, .11, 1.], 'Roughness': .5},
                     copy.deepcopy(_DIELECTRIC), {'Roughness': [.25, .5, .75]}),
    'ceramic': _preset({'Base Color': [.8, .8, .76, 1.], 'Roughness': .2,
                        'Coat Weight': .2}, copy.deepcopy(_DIELECTRIC),
                       {'Roughness': [.12, .25, .4], 'Coat Weight': [.1, .3, .5]}),
    'wood': _preset({'Base Color': [.25, .12, .05, 1.], 'Roughness': .5},
                    copy.deepcopy(_DIELECTRIC), {'Roughness': [.3, .5, .75]}),
    'rubber': _preset({'Base Color': [.025, .03, .025, 1.], 'Roughness': .8},
                      {**_DIELECTRIC, 'Roughness': [.55, 1.]},
                      {'Roughness': [.6, .8, .95]}),
    'concrete': _preset({'Base Color': [.4, .4, .37, 1.], 'Roughness': .85},
                        {**_DIELECTRIC, 'Roughness': [.6, 1.]},
                        {'Roughness': [.65, .85, 1.]}),
    'plaster': _preset({'Base Color': [.75, .75, .68, 1.], 'Roughness': .9},
                       {**_DIELECTRIC, 'Roughness': [.7, 1.]},
                       {'Roughness': [.75, .9, 1.]}),
}

def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

def _input_value(prop, value):
    size = MATERIAL_INPUT_SIZES.get(prop)
    if size is None:
        raise ValueError('unsupported material property: ' + str(prop))
    values = value if size > 1 else [value]
    if (not isinstance(values, (list, tuple)) or len(values) != size
            or not all(_finite(v) for v in values)):
        raise ValueError('material input requires finite values: ' + prop)
    low, high = (1., 3.) if prop == 'IOR' else (0., 1.)
    if any(not low <= v <= high for v in values):
        raise ValueError('material input outside physical bounds: ' + prop)
    return list(values) if size > 1 else value

def _category_value(category, prop, value):
    value = _input_value(prop, value)
    low, high = MATERIAL_PRESETS[category]['bounds'][prop]
    if any(not low <= v <= high for v in (value if isinstance(value, list) else [value])):
        raise ValueError(f'{category} category bounds violated for {prop}')
    return value

def normalize_material_priors(priors):
    if not isinstance(priors, list) or len(priors) > 128:
        raise ValueError('material_priors must be a list of at most 128 assessments')
    result, ids, materials, assigned = [], set(), set(), set()
    for raw in priors:
        if not isinstance(raw, dict):
            raise ValueError('material assessment must be an object')
        unknown = set(raw)-{'id', 'part_id', 'object_label', 'objects', 'category',
                           'confidence', 'evidence', 'source', 'material_name',
                           'initial', 'refine', 'alternatives', 'assessment_status', 'base_color_texture', 'texture_mapping'}
        if unknown:
            raise ValueError('unknown material assessment fields: ' + str(sorted(unknown)))
        name, category = raw.get('id'), raw.get('category')
        if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', name) or name in ids:
            raise ValueError('provide unique safe material assessment IDs')
        if category not in MATERIAL_PRESETS:
            raise ValueError('unsupported material category: ' + str(category))
        part_id, label = raw.get('part_id'), raw.get('object_label')
        if not isinstance(part_id, str) or not part_id or not isinstance(label, str) or not label:
            raise ValueError('material assessment requires part_id and object_label')
        objects = raw.get('objects')
        if (not isinstance(objects, list) or not objects
                or not all(isinstance(n, str) and n for n in objects)
                or len(set(objects)) != len(objects) or assigned.intersection(objects)):
            raise ValueError('material objects must be nonempty and assigned exactly once')
        confidence, evidence = raw.get('confidence'), raw.get('evidence')
        if not _finite(confidence) or not 0 <= confidence <= 1:
            raise ValueError('material confidence must be a finite probability')
        if not isinstance(evidence, list) or not evidence or not all(isinstance(e, str) and e.strip() for e in evidence):
            raise ValueError('material assessment requires visual evidence')
        if raw.get('source', 'agent_visual_assessment') != 'agent_visual_assessment':
            raise ValueError('material labels must be identified as agent visual hypotheses, not SAM output')
        material_name = raw.get('material_name', 'PF_' + name)
        if not isinstance(material_name, str) or not material_name or material_name in materials:
            raise ValueError('material assessments require unique material names')
        preset = MATERIAL_PRESETS[category]
        initial = raw.get('initial', {})
        if not isinstance(initial, dict):
            raise ValueError('initial material inputs must be an object')
        inputs = copy.deepcopy(preset['defaults'])
        for prop, value in initial.items():
            inputs[prop] = _category_value(category, prop, value)
        refine = raw.get('refine', {})
        if not isinstance(refine, dict):
            raise ValueError('material refine must map inputs to bounded candidate sets')
        for prop, spec in refine.items():
            if prop not in preset['bounds'] or not isinstance(spec, dict) or set(spec) != {'bounds', 'values'}:
                raise ValueError('invalid category refinement declaration')
            bounds = spec['bounds']
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2 or not all(_finite(v) for v in bounds):
                raise ValueError('refinement bounds must be two finite scalars')
            low, high = preset['bounds'][prop]
            if not low <= bounds[0] <= bounds[1] <= high:
                raise ValueError('refinement cannot escape material category bounds')
            values = spec['values']
            if not isinstance(values, list) or not 1 <= len(values) <= 32:
                raise ValueError('refinement requires 1..32 candidate values')
            for value in values:
                validated = _category_value(category, prop, value)
                if any(not bounds[0] <= v <= bounds[1] for v in (validated if isinstance(validated, list) else [validated])):
                    raise ValueError('refinement candidate outside declared bounds')
        alternatives = raw.get('alternatives', [])
        if not isinstance(alternatives, list) or any(c not in MATERIAL_PRESETS or c == category for c in alternatives):
            raise ValueError('alternatives must name other supported material categories')
        texture = raw.get('base_color_texture')
        if texture is not None and (not isinstance(texture,str) or not texture.strip() or raw.get('texture_mapping','object_spherical') not in {'object_spherical','generated_xy','generated_xz'}):
            raise ValueError('base color texture requires a path and a supported mapping')
        result.append({**copy.deepcopy(raw), 'material_name': material_name,
                       'source': 'agent_visual_assessment', 'initial': inputs,
                       'refine': copy.deepcopy(refine), 'alternatives': alternatives,
                       'assessment_status': 'visual_hypothesis_not_physical_identification'})
        ids.add(name);materials.add(material_name);assigned.update(objects)
    return result

def material_refinement_parameters(priors):
    parameters = []
    for prior in priors:
        preset = MATERIAL_PRESETS[prior['category']]
        candidates = {prop: {'bounds': preset['bounds'][prop], 'values': values}
                      for prop, values in preset['candidates'].items()}
        candidates.update(prior['refine'])
        for prop, spec in candidates.items():
            parameters.append({'kind': 'material', 'name': prior['material_name'],
                               'property': prop, **copy.deepcopy(spec)})
    return parameters

def guard_material_parameter(parameter, priors):
    if parameter.get('kind') != 'material':
        return
    prior = next((p for p in priors if p['material_name'] == parameter.get('name')), None)
    if prior is None:
        return
    prop = parameter['property']
    low, high = MATERIAL_PRESETS[prior['category']]['bounds'][prop]
    bounds = parameter['bounds']
    # Existing parameter validation supports vector bounds; category checks do too.
    for bound, relation in [(bounds[0], 'low'), (bounds[1], 'high')]:
        values = bound if isinstance(bound, (list, tuple)) else [bound]
        if any((v < low if relation == 'low' else v > high) for v in values):
            raise ValueError('parameter bounds escape material category: ' + prior['id'])
    for value in parameter['values']:
        _category_value(prior['category'], prop, value)

def guard_material_action(action, priors):
    """Recheck the actual Blender request, not just the search declaration."""
    if action.get('kind') != 'material':
        return
    prior = next((p for p in priors if p['material_name'] == action.get('name')), None)
    if prior is not None:
        _category_value(prior['category'], action['property'], action['value'])
