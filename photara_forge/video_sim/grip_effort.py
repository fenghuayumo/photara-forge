"""Estimate per-jaw normal effort for a specified contact patch and hand wrench."""
import numpy as np
from scipy.optimize import linprog


def required_pinch(points, normals, wrench, friction, sides, *, jaw_axes=None, normal_limits=None):
    """Return the least peak jaw force in N, or infinity for an infeasible wrench.

    Points and the moment in wrench share an origin. The inscribed eight-ray
    Coulomb cones allow compressive forces only. Sides assigns points to jaws.
    By default the objective bounds summed contact normal force on each jaw.
    Supply the two world-space prismatic axes to minimize peak actuator effort,
    including the projections of tangential forces. Optional normal_limits
    bound the total compressive force on each pad in newtons.
    """
    points = np.asarray(points, dtype=float)
    normals = np.asarray(normals, dtype=float)
    wrench = np.asarray(wrench, dtype=float)
    sides = np.asarray(sides)
    if (points.ndim != 2 or points.shape[1] != 3 or normals.shape != points.shape
            or wrench.shape != (6,) or sides.shape != (len(points),)
            or set(sides.tolist()) != {0, 1} or not np.isfinite(friction) or friction < 0
            or not all(np.isfinite(x).all() for x in (points, normals, wrench))):
        raise ValueError("Expected finite geometry, two jaws and a six-component wrench")
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    if (lengths == 0).any():
        raise ValueError("A contact direction must have nonzero length")
    normals = normals / lengths
    first = np.cross(normals, np.eye(3)[np.argmin(abs(normals), axis=1)])
    first /= np.linalg.norm(first, axis=1, keepdims=True)
    second = np.cross(normals, first)
    angles = np.arange(8) * (np.pi / 4)
    tangent = first[:, None] * np.cos(angles)[None, :, None] + second[:, None] * np.sin(angles)[None, :, None]
    rays = normals[:, None] + friction * tangent
    moments = np.cross(points[:, None], rays)
    cols = np.concatenate([rays, moments], axis=-1).reshape(-1, 6).T
    count = cols.shape[1]
    jaw = np.repeat(np.asarray(sides), 8)
    groups = np.stack([jaw == 0, jaw == 1])
    rows = groups
    if jaw_axes is not None:
        axes = np.asarray(jaw_axes, dtype=float)
        if axes.shape != (2, 3) or not np.allclose(np.linalg.norm(axes, axis=1), 1.):
            raise ValueError("Expected one unit prismatic axis per jaw")
        projected = groups * (axes @ cols[:3])
        rows = np.vstack([projected, -projected])
    bounds = np.column_stack([rows, -np.ones(len(rows))])
    rhs = np.zeros(len(rows))
    if normal_limits is not None:
        limits = np.asarray(normal_limits, dtype=float)
        if limits.shape != (2,) or not np.isfinite(limits).all() or np.any(limits <= 0):
            raise ValueError("Expected a positive contact normal force limit per jaw")
        bounds = np.vstack([bounds, np.column_stack([groups, np.zeros(2)])])
        rhs = np.r_[rhs, limits]
    # Scale the moment equations by a characteristic contact length so narrow
    # pad separations do not give tiny pivots relative to the force equations.
    length = max(float(np.linalg.norm(points, axis=1).max()), 1e-6)
    scale = np.r_[np.ones(3), np.full(3, 1 / length)]
    equalities = np.column_stack([cols * scale[:, None], np.zeros(6)])
    problem = dict(c=np.r_[np.zeros(count), 1], A_ub=bounds, b_ub=rhs,
                   A_eq=equalities, b_eq=wrench * scale, bounds=(0, None))
    result = linprog(**problem, method="highs")
    if result.status == 4:
        result = linprog(**problem, method="highs-ipm")
    if result.status == 2:
        return float("inf")
    if not result.success:
        raise RuntimeError(result.message)
    return float(result.fun)
