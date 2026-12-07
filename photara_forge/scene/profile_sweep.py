"""Closed variable elliptical sweep with parallel transported sections.

Path and radii are explicit editable evidence, never inferred by this builder.
"""
import numpy as np
import trimesh
from scipy.interpolate import PchipInterpolator, CubicSpline


def sweep_rings(parameters):
    from photara_forge.scene.geometry import _parallel_transport_normals
    path = np.asarray(parameters['path'], float)
    profile = np.asarray(parameters['profile'], float)
    sections = parameters.get('sections', 64)
    rings = parameters.get('rings', 96)
    ridge = float(parameters.get('ridge_depth', 0))
    lobes = parameters.get('ridge_count', 5)
    scale = float(parameters.get('radius_scale', 1))
    start, end = float(parameters.get('start', 0)), float(parameters.get('end', 1))
    if path.ndim != 2 or path.shape[1] != 3 or not 3 <= len(path) <= 128:
        raise ValueError('path requires 3..128 XYZ points')
    if profile.shape != (len(path), 2) or not np.isfinite([*path.ravel(), *profile.ravel(), ridge, scale, start, end]).all() or np.any(profile <= 0):
        raise ValueError('profile requires positive finite paired radii per path point')
    if not (0 <= start < end <= 1 and 0 <= ridge <= .12 and .1 <= scale <= 4):
        raise ValueError('invalid sweep interval, radius scale or ridge depth')
    if any(type(v) is not int for v in (sections, rings, lobes)) or not (12 <= sections <= 128 and 8 <= rings <= 128 and 2 <= lobes <= 8):
        raise ValueError('sweep resolution or ridge count out of bounds')
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if np.any(np.diff(distance) <= 1e-9):
        raise ValueError('path points must be distinct')
    distance /= distance[-1]
    t = np.linspace(start, end, rings)
    # Establish transport on the entire path, so adjacent surface segments share
    # exactly the same section orientation at their common boundary.
    full = np.linspace(0, 1, 512)
    curve = CubicSpline(distance, path, axis=0, bc_type='natural')
    centers = curve(full)
    tangents = curve.derivative()(full)
    lengths = np.linalg.norm(tangents, axis=1)
    if np.any(lengths < 1e-9):
        raise ValueError('sweep has a stationary tangent')
    tangents /= lengths[:, None]
    normals = _parallel_transport_normals(centers, tangents)
    centers = curve(t)
    tangents = curve.derivative()(t)
    tangents /= np.linalg.norm(tangents, axis=1)[:, None]
    normals = np.column_stack([np.interp(t, full, normals[:, j]) for j in range(3)])
    normals -= (normals*tangents).sum(axis=1)[:, None]*tangents
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    binormals = np.cross(tangents, normals)
    radii = PchipInterpolator(distance, profile, axis=0)(t) * scale
    theta = np.linspace(0, 2*np.pi, sections, endpoint=False)
    # Rounded longitudinal facets, with bounded shallow irregular relief.
    radial = 1 + ridge*np.cos(lobes*theta + .22)
    result = centers[:, None] + normals[:, None]*(radii[:, 0, None]*np.cos(theta)*radial)[..., None] + binormals[:, None]*(radii[:, 1, None]*np.sin(theta)*radial)[..., None]
    return result, t


def build_profile_sweep(parameters):
    from photara_forge.scene.geometry import _rings_to_tube
    rings, _ = sweep_rings(parameters)
    return _rings_to_tube(rings, close_rings=True)
