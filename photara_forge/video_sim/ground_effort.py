"""Contact wrench feasibility for a prescribed whole-body trajectory."""

import numpy as np
from scipy.optimize import linprog


def ground_effort_ratio(points, foot_ids, wrench, friction, joint_axes, joint_origins,
                        joint_feet, inverse_efforts, effort_limits):
    """Minimize peak joint utilization over admissible allocations of ground force.

    The six-vector contains world force and moment about the world origin.
    Joint efforts and axes use the URDF sign convention. Each foot acts on
    its ancestor revolute leg joints. Use -1 for joints outside both legs.
    The ground is horizontal and each point has a compressive eight-ray cone.
    Return the per-joint utilization for the optimal allocation, or None
    when the ground cannot produce the wrench.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    foot_ids = np.asarray(foot_ids)
    axes = np.asarray(joint_axes, dtype=float)
    origins = np.asarray(joint_origins, dtype=float)
    joint_feet = np.asarray(joint_feet)
    inverse = np.asarray(inverse_efforts, dtype=float)
    limits = np.asarray(effort_limits, dtype=float)
    wrench = np.asarray(wrench, dtype=float)
    if (friction < 0 or not np.isfinite(friction) or wrench.shape != (6,)
            or axes.shape != (len(limits), 3) or axes.shape != origins.shape
            or inverse.shape != limits.shape or joint_feet.shape != limits.shape
            or foot_ids.shape != (len(points),) or np.any(foot_ids < 0)
            or np.any(limits <= 0)
            or not all(np.isfinite(x).all() for x in (points, axes, origins, inverse, limits, wrench))):
        raise ValueError("Invalid contact, joint, or wrench data")
    if not len(points):
        return None
    angles = np.arange(8) * (np.pi / 4)
    directions = np.column_stack((friction * np.cos(angles), friction * np.sin(angles), np.ones(8)))
    forces = np.tile(directions, (len(points), 1))
    moments = np.cross(np.repeat(points, 8, axis=0), forces)
    support = np.column_stack((np.column_stack((forces, moments)).T, np.zeros(6)))
    torque = axes @ moments.T - np.cross(axes, origins) @ forces.T
    torque *= joint_feet[:, None] == np.repeat(foot_ids, 8)
    limits_matrix = np.column_stack((np.vstack((-torque, torque)), -np.tile(limits, 2)))
    problem = dict(c=np.r_[np.zeros(len(forces)), 1.], A_ub=limits_matrix,
                   b_ub=np.r_[-inverse, inverse], A_eq=support, b_eq=wrench,
                   bounds=(0, None))
    solution = linprog(**problem, method="highs")
    if solution.status == 4:
        solution = linprog(**problem, method="highs-ipm")
    if solution.status == 2:
        return None
    if not solution.success:
        raise RuntimeError(solution.message)
    return abs(inverse - torque @ solution.x[:-1]) / limits
