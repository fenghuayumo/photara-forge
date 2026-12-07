"""Runtime modeling skill and structured operation contract."""
from __future__ import annotations

import hashlib
from importlib.resources import files


def modeling_context():
    text = files('photara_forge').joinpath('skills/modeling/SKILL.md').read_text(encoding='utf-8')
    return {'name': 'photara-modeling', 'sha256': hashlib.sha256(text.encode()).hexdigest(),
            'instructions': text, 'operations': {
                'set_radial_patch': {'part_id': 'editable radial_field_solid ID', 'row': 'nonnegative integer', 'col': 'nonnegative integer', 'values': '1..32 by 1..32 normalized radii in .35..1.8; within existing grid'},
                'set_parameter': {'part_id': 'existing ID', 'parameter': 'bounded editable scalar', 'value': 'number'},
                'add_part': {'part': {'id': 'new ID', 'semantic_type': 'catalog family', 'parameters': {}, 'transform': 'optional XYZ transform'}},
                'replace_part': {'part_id': 'unprotected existing ID', 'semantic_type': 'catalog family', 'parameters': {}}},
            'families': {
                'radial_field_solid': ['radius > 0', 'radii: 8..256 by 16..512 positive normalized samples in .35..1.8', 'pole_radii: two samples in .35..1.8', 'relief_strength: 0..1; geometry fitting provenance required'],
                'profile_sweep': ['path: 3..128 XYZ points', 'profile: positive [radius_normal,radius_binormal] per path point', 'sections: 12..128', 'rings: 8..128', 'ridge_depth: 0...12', 'ridge_count: 2..8', 'radius_scale: .1..4', 'start/end: 0 <= start < end <= 1'],
                'lobed_solid': ['radius', 'height', 'exponent: .5..1.5', 'taper: -.25...25', 'lobe_depth: 0...12', 'lobes: 2..8', 'phase_degrees', 'top_dimple and bottom_dimple: 0..height*.2', 'ellipticity: -.2...2', 'sections: 12..128', 'rings: 8..128'],
                'fluted_bottle': ['ascending outer profile: [[radius,z],...] (2..128 rows)', 'wall_thickness', 'bottom_thickness', 'flute_depth <= max(radius)/4', 'flute_count: 2..12', 'twist_degrees: -180..180', 'phase_degrees', 'sections: 32..128'],
                'rounded_panel': ['width', 'depth', 'thickness', 'corner_radius < min(width,depth)/2', 'bend (abs <= width/2)', 'crown (abs <= min(width,depth)/4)'],
                'tapered_leg': ['top_width', 'bottom_width', 'height', 'foot_offset: [x,y] with length <= height; horizontal end faces'],
                'box': ['extents: positive XYZ'], 'cylinder': ['radius', 'height', 'sections'],
                'sphere': ['radius', 'subdivisions (0..4)'],
                'lathe': ['profile: [[radius,z],...] OR outer_radius,height,wall_thickness,bottom_thickness', 'sections'],
                'torus_arc': ['major_radius', 'minor_radius', 'arc_degrees', 'arc_segments', 'tube_sections'],
                'tube': ['path: [[x,y,z],...]', 'radius', 'sections', 'subdivisions (0..4)'],
                'curve_sweep': ['path: [[x,y,z],...]', 'radius', 'sections', 'subdivisions (0..4)']},
            'response': 'diagnosis:string, done:bool, actions:scalar[] OR operations:operation[], plan:{stage,rationale,evidence:string[]} (required for operations)'}
