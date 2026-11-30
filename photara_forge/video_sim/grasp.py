"""Finite force/torque grasp surrogate; never overwrites a free body's state."""
import numpy as np
from scipy.spatial.transform import Rotation


def rotation(matrix):
    u, _, vt = np.linalg.svd(matrix)
    u[:, -1] *= np.linalg.det(u @ vt)
    return u @ vt


def capped(vector, maximum):
    return vector * min(1., maximum / max(np.linalg.norm(vector), 1e-15))


def rigid_wrench(force, torque, affine):
    """Generalized force with exactly the requested rigid virtual work.

    Native q stores A row-major. For dA=skew(dtheta) A,
    F_A=.5 skew(tau) A^-T gives F_A:dA=tau.dtheta.
    """
    x, y, z = torque
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.r_[force, (.5 * skew @ np.linalg.inv(affine).T).ravel()]


class CompliantGrasps:
    def __init__(self, config, conversion, inertias=None, geometry=None):
        self.specs = config.get('grasp_constraints', [])
        self.ids = [b['id'] for b in config['bodies']]
        self.conversion = conversion
        self.inverse = np.linalg.inv(conversion)
        self.masses = {b['id']: b.get('mass_kg', .1) for b in config['bodies']}
        self.inertias = inertias or {}
        self.geometry = geometry
        self.active = {}
        self.receipts = []

    def update(self, engine, targets, time_s, dt):
        for number, spec in enumerate(self.specs):
            body, parent = self.ids.index(spec['body']), self.ids.index(spec['relative_to'])
            state = self.active.get(number)
            if time_s >= spec['release_s']:
                if state is not None:
                    engine.native.set_body_external_wrench(body, np.zeros(12))
                    state['receipt']['released_s'] = float(time_s)
                    del self.active[number]
                continue
            if time_s < spec['capture_s']:
                continue
            native = engine.get_abd_body_transforms(np.array([body, parent], np.int32))
            current = native[0]
            if state is None:
                authored_body, authored_parent = native[0] @ self.inverse[body], native[1] @ self.inverse[parent]
                point = authored_parent[:3,:3] @ np.array(spec.get('effector_point', [.12,0,0])) + authored_parent[:3,3]
                distance = float(np.linalg.norm(current[:3,3] - point))
                if distance > spec.get('capture_radius_m', .065):
                    raise RuntimeError(f"Grasp capture too far from effector: {spec['body']} {distance:.4f}m")
                receipt = {'body': spec['body'], 'captured_s': float(time_s),
                    'capture_distance_m': distance, 'max_force_n': 0., 'max_torque_nm': 0.,
                    'model': 'Finite compliant force/torque grasp surrogate; free body remains dynamic'}
                if "alignment" in spec:
                    from .alignment import evaluate_grasp

                    indices = np.arange(len(self.ids), dtype=np.int32)
                    actual = engine.get_abd_body_transforms(indices) @ self.inverse
                    current_spec = {**spec["alignment"], "approach_start_s": time_s}
                    check = evaluate_grasp(self.geometry, actual[None], [time_s], self.ids,
                                           spec["body"], time_s, current_spec)
                    receipt["capture_alignment"] = check
                    if not check["passed"]:
                        raise RuntimeError(f"Actual contact geometry changed before grasp capture: {check}")
                self.receipts.append(receipt)
                state = {'relative': np.linalg.solve(authored_parent, authored_body),
                         'previous': current.copy(), 'previous_goal': current.copy(), 'receipt': receipt}
                self.active[number] = state
            goal = targets[parent] @ state['relative'] @ self.conversion[body]
            velocity = (current[:3,3] - state['previous'][:3,3]) / dt
            goal_velocity = (goal[:3,3] - state['previous_goal'][:3,3]) / dt
            R, G = rotation(current[:3,:3]), rotation(goal[:3,:3])
            omega = Rotation.from_matrix(R @ rotation(state['previous'][:3,:3]).T).as_rotvec() / dt
            goal_omega = Rotation.from_matrix(G @ rotation(state['previous_goal'][:3,:3]).T).as_rotvec() / dt
            stiffness = spec.get('position_stiffness_n_m', 1000.)
            mass = self.masses[spec['body']]
            damping = spec.get('position_damping_ns_m', 2*np.sqrt(stiffness*mass))
            # Backward-Euler spring/damper: include the response to this very
            # wrench, rather than amplifying last-step contact velocities.
            force = (stiffness * (goal[:3,3] - current[:3,3] - dt*velocity)
                     + damping * (goal_velocity - velocity))
            force /= 1 + damping*dt/mass + stiffness*dt*dt/mass
            angle = Rotation.from_matrix(G @ R.T).as_rotvec()
            if spec['body'] in self.inertias:
                inertia = R @ self.inertias[spec['body']] @ R.T
                frequency = spec.get('rotation_frequency_rad_s', 25.)
                torque = inertia @ (frequency**2 * (angle-dt*omega) + 2*frequency*(goal_omega-omega))
                torque /= 1 + 2*frequency*dt + frequency**2*dt*dt
            else:
                torque = spec.get('rotation_stiffness_nm_rad', .35) * angle
                torque += spec.get('rotation_damping_nms_rad', .025) * (goal_omega - omega)
            force = capped(force, spec.get('max_force_n', 12.))
            torque = capped(torque, spec.get('max_torque_nm', .25))
            engine.native.set_body_external_wrench(body, rigid_wrench(force, torque, current[:3,:3]))
            state['receipt']['max_force_n'] = max(state['receipt']['max_force_n'], float(np.linalg.norm(force)))
            state['receipt']['max_torque_nm'] = max(state['receipt']['max_torque_nm'], float(np.linalg.norm(torque)))
            state['previous'], state['previous_goal'] = current.copy(), goal.copy()
