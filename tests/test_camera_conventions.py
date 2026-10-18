import numpy as np
import pytest

from photara_forge.reference.camera import Camera


def test_look_at_projection_convention() -> None:
    camera = Camera.from_look_at(
        "front",
        position=(0.0, -0.5, 0.05),
        target=(0.0, 0.0, 0.05),
        width=100,
        height=80,
        fov_y_degrees=40.0,
    )
    points = np.array(
        [
            [0.0, 0.0, 0.05],   # centre
            [0.0, 0.0, 0.15],   # above centre -> smaller v
            [0.1, 0.0, 0.05],   # to the right -> larger u
            [0.0, -0.6, 0.05],  # behind the camera
        ]
    )
    uv, depth, valid = camera.project(points)
    assert np.allclose(uv[0], (camera.cx, camera.cy), atol=1e-9)
    assert uv[1, 1] < camera.cy
    assert uv[2, 0] > camera.cx
    assert depth[0] == pytest.approx(0.5)
    assert valid[:3].all()
    assert not valid[3]
    assert np.isclose(np.linalg.det(camera.rotation), 1.0)
    assert np.allclose(camera.rotation @ camera.rotation.T, np.eye(3))


def test_unproject_round_trip() -> None:
    camera = Camera.from_look_at(
        "side",
        position=(0.4, -0.2, 0.2),
        target=(0.0, 0.0, 0.06),
        width=64,
        height=48,
        fov_y_degrees=50.0,
    )
    rng = np.random.default_rng(7)
    points = rng.uniform(-0.05, 0.05, size=(20, 3))
    points[:, 1] += 0.3
    uv, depth, valid = camera.project(points)
    assert valid.all()
    reconstructed = camera.unproject(uv, depth)
    assert np.allclose(reconstructed, points, atol=1e-9)
    assert np.allclose(camera.position, (0.4, -0.2, 0.2))


def test_rejects_invalid_rotation() -> None:
    with pytest.raises(ValueError):
        Camera(
            name="bad",
            width=32,
            height=32,
            fx=30,
            fy=30,
            cx=15.5,
            cy=15.5,
            rotation=np.ones((3, 3)),
            translation=np.zeros(3),
        )


def test_serialization_round_trip() -> None:
    camera = Camera.from_look_at(
        "view",
        position=(1, 2, 3),
        target=(0, 0, 0),
        width=32,
        height=24,
    )
    restored = Camera.from_dict(camera.to_dict())
    assert restored == camera
