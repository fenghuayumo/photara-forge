"""Runtime modeling skill and structured operation contract."""
from __future__ import annotations

import hashlib
from importlib.resources import files


def modeling_context():
    text = files('photara_forge').joinpath('skills/modeling/SKILL.md').read_text(encoding='utf-8')
    return {'name': 'photara-modeling', 'sha256': hashlib.sha256(text.encode()).hexdigest(),
            'instructions': text, 'operations': {
                'set_parameter': {'part_id': 'existing ID', 'parameter': 'bounded editable scalar', 'value': 'number'},
                'add_part': {'part': {'id': 'new ID', 'semantic_type': 'catalog family', 'parameters': {}, 'transform': 'optional XYZ transform'}},
                'replace_part': {'part_id': 'unprotected existing ID', 'semantic_type': 'catalog family', 'parameters': {}}},
            'families': {
                'box': ['extents: positive XYZ'], 'cylinder': ['radius', 'height', 'sections'],
                'sphere': ['radius', 'subdivisions (0..4)'],
                'lathe': ['profile: [[radius,z],...] OR outer_radius,height,wall_thickness,bottom_thickness', 'sections'],
                'torus_arc': ['major_radius', 'minor_radius', 'arc_degrees', 'arc_segments', 'tube_sections'],
                'tube': ['path: [[x,y,z],...]', 'radius', 'sections', 'subdivisions (0..4)'],
                'curve_sweep': ['path: [[x,y,z],...]', 'radius', 'sections', 'subdivisions (0..4)']},
            'response': 'diagnosis:string, done:bool, actions:scalar[] OR operations:operation[], plan:{stage,rationale,evidence:string[]} (required for operations)'}
