"""Explicit world-space planar placement contracts; audit only, never mutate."""
from __future__ import annotations

import numpy as np


def _unit(value):
    v = np.asarray(value, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all() or np.linalg.norm(v) < 1e-12:
        raise ValueError('normal must be a finite nonzero XYZ vector')
    return v / np.linalg.norm(v)


def _face(vertices, normal, side):
    v = np.asarray(vertices, dtype=float)
    if v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all():
        raise ValueError('expected finite world-space vertices')
    if side not in {'min', 'max'}:
        raise ValueError('face side must be min or max')
    coordinates = v @ normal
    limit = float(coordinates.min() if side == 'min' else coordinates.max())
    points = v[np.abs(coordinates-limit) <= max(1e-7, float(np.ptp(coordinates))*1e-6)]
    if len(points) < 3:
        raise ValueError('normal does not identify a planar face with at least three vertices')
    return points, limit


def audit_spatial_constraints(objects, constraints):
    """Objects map names to evaluated world vertices in a shared unit system.

    Normals are explicit world directions, independent of image-space fitting.
    Face normals must identify planar support faces; arbitrary curved contact is
    deliberately unresolved rather than inferred from axis-aligned bounds.
    """
    if not constraints:
        return {'status': 'unverified', 'constraints': [], 'scope': 'No spatial contracts declared.'}
    if len({c['name'] for c in constraints}) != len(constraints):
        raise ValueError('spatial constraint names must be unique')
    records = []
    for spec in constraints:
        record = {'name': spec['name'], 'type': spec['type'],
                  'source': spec['source'], 'target': spec['target']}
        if spec['type'] not in {'flush_to_plane', 'parallel_to_plane'}:
            raise ValueError('unsupported spatial constraint type')
        missing = sorted({spec['source'], spec['target']}-set(objects))
        if missing:
            records.append({**record, 'status': 'unresolved', 'missing_objects': missing})
            continue
        a, b = _unit(spec['source_normal_world']), _unit(spec['target_normal_world'])
        tolerance = spec.get('distance_tolerance', .005)
        angle_tolerance = spec.get('angle_tolerance_deg', 1.)
        coverage = spec.get('min_contact_coverage', .95)
        if (not np.isfinite([tolerance, angle_tolerance, coverage]).all()
                or tolerance < 0 or not 0 <= angle_tolerance <= 90 or not 0 <= coverage <= 1):
            raise ValueError('invalid spatial constraint thresholds')
        try:
            source, _ = _face(objects[spec['source']], a, spec.get('source_side', 'max'))
            target, offset = _face(objects[spec['target']], b, spec.get('target_side', 'max'))
        except ValueError as exc:
            records.append({**record, 'status': 'unresolved', 'reason': str(exc)})
            continue
        # Check the selected faces have area, not merely three collinear points.
        if np.linalg.matrix_rank(source-source.mean(0), tol=1e-5) != 2 or np.linalg.matrix_rank(target-target.mean(0), tol=1e-5) != 2:
            records.append({**record, 'status': 'unresolved', 'reason': 'selected support face is not planar with area'})
            continue
        angle = float(np.degrees(np.arccos(np.clip(abs(a @ b), 0, 1))))
        distance = source @ b-offset
        # Restrict the target to a rectangular plane patch. Avoid inventing
        # contact on concave, perforated, or arbitrarily polygonal walls.
        seed = np.eye(3)[np.argmin(np.abs(b))]
        u = _unit(np.cross(b, seed)); v = np.cross(b, u)
        basis = np.stack([u, v], axis=1)
        s, t = source @ basis, target @ basis
        slo, shi = s.min(0), s.max(0); tlo, thi = t.min(0), t.max(0)
        target_corners = np.array([[x, y] for x in [tlo[0], thi[0]] for y in [tlo[1], thi[1]]])
        if any(np.linalg.norm(t-corner, axis=1).min() > 1e-6 for corner in target_corners):
            records.append({**record, 'status': 'unresolved', 'reason': 'target face is not a supported rectangular patch'})
            continue
        area = float(np.prod(shi-slo))
        fraction = float(np.prod(np.maximum(0, np.minimum(shi, thi)-np.maximum(slo, tlo)))/area) if area > 1e-12 else 0.
        checks = {'parallel': angle <= angle_tolerance}
        if spec['type'] == 'flush_to_plane':
            checks.update(gap=float(np.max(np.abs(distance))) <= tolerance,
                          finite_contact_coverage=fraction >= coverage)
        records.append({**record, 'status': 'passed' if all(checks.values()) else 'failed',
                        'checks': checks, 'angle_deg': angle,
                        'signed_distance_min': float(distance.min()),
                        'signed_distance_max': float(distance.max()),
                        'max_absolute_distance': float(np.max(np.abs(distance))),
                        'contact_coverage': fraction,
                        'thresholds': dict(distance_tolerance=tolerance,
                                           angle_tolerance_deg=angle_tolerance,
                                           min_contact_coverage=coverage)})
    return {'status': 'passed' if all(r['status'] == 'passed' for r in records) else 'failed',
            'constraints': records,
            'scope': 'Declared planar placement only; distances in blend world units. '
                     'No automatic transforms, strength, or arbitrary collision certification.'}
