"""Exercise feedback at coarse time steps with a free inertial body."""
import numpy as np
from photara_forge.video_sim.grasp import CompliantGrasps


def test_light_prop_spring_converges_without_contact_or_state_assignment():
    class Engine:
        def __init__(self):
            self.native = self
            self.transforms = np.tile(np.eye(4), (2, 1, 1))
            self.force = np.zeros(3)

        def get_abd_body_transforms(self, ids):
            return self.transforms[ids].copy()

        def set_body_external_wrench(self, body, wrench):
            self.force = wrench[:3].copy()

    mass, dt = .07, 1/30
    engine = Engine()
    targets = engine.transforms.copy()
    config = {'bodies': [{'id': 'prop', 'mass_kg': mass}, {'id': 'hand'}],
              'grasp_constraints': [{'body': 'prop', 'relative_to': 'hand',
                                     'capture_s': 0, 'release_s': 10,
                                     'effector_point': [0, 0, 0],
                                     'max_force_n': 100}]}
    grasp = CompliantGrasps(config, targets)
    grasp.update(engine, targets, 0, dt)
    targets[1, 0, 3] = .01
    velocity = np.zeros(3)
    positions = []
    for step in range(1, 121):
        grasp.update(engine, targets, step*dt, dt)
        velocity += engine.force/mass*dt
        engine.transforms[0, :3, 3] += velocity*dt
        positions.append(engine.transforms[0, 0, 3])
    assert np.max(np.abs(positions)) < .025
    assert abs(positions[-1]-.01) < 1e-5
