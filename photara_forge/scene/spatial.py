"""Explicit world-space planar placement contracts; audit only, never mutate."""
from __future__ import annotations

import numpy as np


def resolve_scene_spatial_constraints(scene):
    """Resolve optional local normals for audits outside the SceneGraph runtime."""
    import copy
    import trimesh
    constraints = copy.deepcopy(scene.spatial_constraints)
    for spec in constraints:
        for role in ('source', 'target'):
            key = role + '_normal_local'
            if key not in spec or spec[role] not in scene.parts:
                continue
            transform = scene.part(spec[role]).transform
            scale = np.asarray(transform['scale'], dtype=float)
            if not np.isfinite(scale).all() or np.any(scale <= 0):
                raise ValueError('local normals require finite positive part scales')
            rotation = trimesh.transformations.euler_matrix(
                *np.deg2rad(transform['rotation_euler_deg']), axes='sxyz')[:3, :3]
            spec[role + '_normal_world'] = _unit(rotation @ (_unit(spec[key]) / scale)).tolist()
    return constraints


def audit_scene_spatial(scene, meshes):
    """Resolve optional part-local normals after candidate rotation and scale."""
    result = audit_spatial_constraints(
        {name: mesh.vertices for name, mesh in meshes.items()}, resolve_scene_spatial_constraints(scene),
        required_supports=scene.metadata.get('required_supports', []), support_exemptions=scene.metadata.get('support_exemptions'))
    result['units'] = scene.units
    return result


def _unit(value):
    v = np.asarray(value, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all() or np.linalg.norm(v) < 1e-12:
        raise ValueError('normal must be a finite nonzero XYZ vector')
    return v / np.linalg.norm(v)


def _vertices(value):
    vertices = np.asarray(value, dtype=float)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
            or not np.isfinite(vertices).all()):
        raise ValueError('expected finite world-space vertices')
    return vertices


def _face(vertices, normal, side):
    v = np.asarray(vertices, dtype=float)
    if v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all():
        raise ValueError('expected finite world-space vertices')
    if side not in {'min', 'max'}:
        raise ValueError('face side must be min or max')
    coordinates = v @ normal
    limit = float(coordinates.min() if side == 'min' else coordinates.max())
    # Evaluated Blender vertices and transforms use float32. Resolve an extreme
    # face using object-scale precision, rather than a thin panel's thickness.
    precision = max(1e-7, float(np.linalg.norm(np.ptp(v, axis=0)))*1e-6)
    points = v[np.abs(coordinates-limit) <= precision]
    if len(points) < 3:
        raise ValueError('normal does not identify a planar face with at least three vertices')
    return points, limit


def audit_spatial_constraints(objects, constraints, *, required_supports=None, support_exemptions=None):
    """Objects map names to evaluated world vertices in a shared unit system.

    Normals are explicit world directions, independent of image-space fitting.
    Face normals must identify planar support faces; arbitrary curved contact is
    deliberately unresolved rather than inferred from axis-aligned bounds.
    """
    required_supports = [] if required_supports is None else required_supports
    if (not isinstance(required_supports, list)
            or any(not isinstance(n, str) or not n for n in required_supports)
            or len(set(required_supports)) != len(required_supports)):
        raise ValueError('required_supports must contain unique object names')
    exemptions={} if support_exemptions is None else support_exemptions
    if not isinstance(exemptions,dict) or set(exemptions)-set(objects) or set(exemptions)&set(required_supports) or any(not isinstance(v,list) or not v or any(not isinstance(e,str) or not e.strip() for e in v) for v in exemptions.values()):
        raise ValueError('support exemptions require known, non-required objects and nonempty evidence')
    explicitly_isolated=bool(objects) and set(exemptions)==set(objects) and not required_supports
    if not constraints and not required_supports:
        if explicitly_isolated:
            return {'status':'passed','constraints':[], 'support_coverage':{'status':'passed','required':[], 'missing':[], 'exemptions':exemptions},'scope':'Explicit isolated-asset inventory; no environmental supports modeled or physical stability certified.'}
        return {'status': 'unverified', 'constraints': [], 'scope': 'No spatial contracts declared.'}
    if len({c['name'] for c in constraints}) != len(constraints):
        raise ValueError('spatial constraint names must be unique')
    records = []
    for spec in constraints:
        record = {'name': spec['name'], 'type': spec['type'],
                  'source': spec['source'], 'target': spec['target']}
        if spec['source'] == spec['target']:
            raise ValueError('spatial constraints require different source and target objects')
        if spec['type'] not in {'flush_to_plane', 'parallel_to_plane', 'supported_by_plane',
                                'clearance_along_axis'}:
            raise ValueError('unsupported spatial constraint type')
        missing = sorted({spec['source'], spec['target']}-set(objects))
        if missing:
            records.append({**record, 'status': 'unresolved', 'missing_objects': missing})
            continue
        if spec['type'] == 'clearance_along_axis':
            axis = _unit(spec['axis_world'])
            minimum = spec.get('min_clearance', 0.)
            if isinstance(minimum, bool) or not np.isfinite(minimum) or minimum < 0:
                raise ValueError('min_clearance must be finite and nonnegative')
            source = _vertices(objects[spec['source']]) @ axis
            target = _vertices(objects[spec['target']]) @ axis
            gap = float(source.min() - target.max())
            residual = max(0., minimum-gap)
            records.append({**record, 'status': 'passed' if residual == 0 else 'failed',
                            'checks': {'clearance': residual == 0}, 'signed_clearance': gap,
                            'min_clearance': minimum, 'distance_violation': residual,
                            'translation_correction_world': (residual*axis).tolist(),
                            'axis_world': axis.tolist()})
            continue
        support = spec['type'] == 'supported_by_plane'
        a, b = _unit(spec['source_normal_world']), _unit(spec['target_normal_world'])
        if support and (spec.get('source_side', 'max') != 'max'
                        or spec.get('target_side', 'max') != 'max'):
            raise ValueError('support requires max support faces with outward normals')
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
        # Align the footprint basis to the target rectangle itself. An
        # arbitrary world-axis basis incorrectly rejects rotated rectangles.
        seed = np.eye(3)[np.argmin(np.abs(b))]
        u = _unit(np.cross(b, seed)); v = np.cross(b, u)
        basis = np.stack([u, v], axis=1)
        from scipy.spatial import ConvexHull, QhullError
        projected = target @ basis
        try:
            hull = ConvexHull(projected)
        except QhullError:
            records.append({**record, 'status': 'unresolved', 'reason': 'degenerate target footprint'})
            continue
        corners = target[hull.vertices]
        if len(corners) != 4:
            records.append({**record, 'status': 'unresolved', 'reason': 'target face is not a supported rectangular patch'})
            continue
        # Float32 world vertices can perturb a short edge's direction enough
        # that its tiny angular error exceeds the unchanged corner tolerance
        # at the far end of a long ledge. Use the longest real hull edge to
        # condition the basis; do not loosen the rectangular-patch test.
        edges = np.roll(corners, -1, axis=0)-corners
        u = _unit(edges[np.argmax(np.linalg.norm(edges, axis=1))]); v = np.cross(b, u)
        basis = np.stack([u, v], axis=1)
        s, t = source @ basis, target @ basis
        slo, shi = s.min(0), s.max(0); tlo, thi = t.min(0), t.max(0)
        target_corners = np.array([[x, y] for x in [tlo[0], thi[0]] for y in [tlo[1], thi[1]]])
        precision = max(1e-6, float(np.linalg.norm(np.ptp(target, axis=0)))*1e-6)
        if any(np.linalg.norm(t-corner, axis=1).min() > precision for corner in target_corners):
            records.append({**record, 'status': 'unresolved', 'reason': 'target face is not a supported rectangular patch'})
            continue
        area = float(np.prod(shi-slo))
        fraction = float(np.prod(np.maximum(0, np.minimum(shi, thi)-np.maximum(slo, tlo)))/area) if area > 1e-12 else 0.
        checks = {'parallel': angle <= angle_tolerance}
        if spec['type'] in {'flush_to_plane', 'supported_by_plane'}:
            checks.update(gap=float(np.max(np.abs(distance))) <= tolerance,
                          finite_contact_coverage=fraction >= coverage)
        if support:
            # The source body must stay on the outward side of its support.
            body_min = float((_vertices(objects[spec['source']]) @ b-offset).min())
            checks['body_above_support'] = body_min >= -tolerance
            checks['opposing_normals'] = bool(a @ b < 0)
        distance_violation = max(0., float(np.max(np.abs(distance)))-tolerance) if spec['type'] != 'parallel_to_plane' else 0.
        records.append({**record, 'status': 'passed' if all(checks.values()) else 'failed',
                        'checks': checks, 'angle_deg': angle,
                        'signed_distance_min': float(distance.min()),
                        'signed_distance_max': float(distance.max()),
                        'max_absolute_distance': float(np.max(np.abs(distance))),
                        'contact_coverage': fraction,
                        'translation_correction_world': (
                            -float((distance.min()+distance.max())/2)*b
                            if spec['type'] != 'parallel_to_plane' else np.zeros(3)).tolist(),
                        'distance_violation': distance_violation,
                        'angle_violation_deg': max(0., angle-angle_tolerance),
                        'coverage_violation': max(0., coverage-fraction) if spec['type'] != 'parallel_to_plane' else 0.,
                        'thresholds': dict(distance_tolerance=tolerance,
                                           angle_tolerance_deg=angle_tolerance,
                                           min_contact_coverage=coverage)})
    declared = {c['source'] for c in constraints if c['type'] == 'supported_by_plane'}
    missing_supports = sorted(set(required_supports)-declared)
    for name in missing_supports:
        records.append({'name': 'missing_support:' + name, 'type': 'support_coverage',
                        'source': name, 'status': 'unresolved',
                        'reason': 'required object has no declared support constraint'})
    return {'status': 'passed' if all(r['status'] == 'passed' for r in records) else 'failed',
            'support_coverage': {'required': required_supports,
                                 'missing': missing_supports,
                                 'exemptions': exemptions,
                                 'status': 'passed' if (required_supports or explicitly_isolated) and not missing_supports else
                                           'failed' if missing_supports else 'unverified'},
            'constraints': records,
            'scope': 'Declared planar placement only; distances in blend world units. '
                     'No automatic transforms, strength, or arbitrary collision certification.'}


def spatial_penalty(report, *, distance_scale=1.):
    """Dimensionless search energy; final acceptance still requires every check.

    The scene-wide scale keeps metre/mm scenes comparable. Unsupported geometry
    has a finite search cost but can never pass final acceptance.
    """
    if not np.isfinite(distance_scale) or distance_scale <= 0:
        raise ValueError('distance_scale must be positive and finite')
    penalty = 0.
    for record in report.get('constraints', []):
        if record['status'] == 'unresolved':
            penalty += 100.
            continue
        penalty += (record.get('distance_violation', 0.) / distance_scale) ** 2
        penalty += (record.get('angle_violation_deg', 0.) / 90.) ** 2
        penalty += record.get('coverage_violation', 0.) ** 2
        # Includes directional body/support violations without distance residuals.
        if record.get('checks', {}).get('body_above_support') is False:
            penalty += 1.
        if record.get('checks', {}).get('opposing_normals') is False:
            penalty += 1.
    return float(penalty)
