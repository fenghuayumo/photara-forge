import numpy as np
from photara_forge.video_sim.alignment import aperture_sections
from photara_forge.video_sim.ground_effort import ground_effort_ratio
from photara_forge.video_sim.grip_effort import required_pinch


def test_pinch_friction_and_unresisted_twist():
    points = [[0, -.01, 0], [0, .01, 0]]
    normals = [[0, 1, 0], [0, -1, 0]]
    assert np.isclose(required_pinch(points, normals, [0, 0, 1, 0, 0, 0], .5, [0, 1]), 1)
    assert np.isinf(required_pinch(points, normals, [0, 0, 0, 0, 1, 0], .5, [0, 1]))


def test_handle_crossing_requires_the_far_face_and_the_bounded_opening():
    def sections(start, end):
        return aperture_sections([start, end], [[0, 1]], [0, 1, 0], [-.01, 0, .01],
                                 lambda p: .02 - np.linalg.norm(p[:, [0, 2]], axis=1))

    assert (sections([0, -.03, 0], [0, .03, 0]) > 0).all()
    assert sections([0, -.03, 0], [0, .005, 0])[-1] < 0
    assert (sections([.03, -.03, 0], [.03, .03, 0]) < 0).all()


def test_ground_pressure_lever_and_unilateral_support():
    points = [[-.1, 0, 0], [.1, 0, 0]]
    def solve(moment):
        return ground_effort_ratio(points, [0, 0], [0, 0, 100, 0, moment, 0],
                                   .5, [[0, 1, 0]], [[0, 0, 0]], [0], [0], [20])
    assert np.allclose(solve(5), [.25])
    assert solve(12) is None


def test_prismatic_effort_respects_pad_normal_limits():
    points = [[0, -.01, 0], [0, .01, 0]]
    normals = [[0, 1, 0], [0, -1, 0]]
    args = (points, normals, [0, 0, 2, 0, 0, 0], .5, [0, 1])
    axes = [[0, 0, 1], [0, 0, -1]]
    assert np.isclose(required_pinch(*args, jaw_axes=axes, normal_limits=[3, 3]), 1.)
    assert np.isinf(required_pinch(*args, jaw_axes=axes, normal_limits=[1, 1]))
