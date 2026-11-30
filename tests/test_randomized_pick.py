import numpy as np
import pytest

from photara_forge.video_sim.io import read_json, write_json
from photara_forge.video_sim.randomize import apply_spawn_offsets, trial_config
from photara_forge.video_sim.validation import validate_physics


def corners(half, z):
    return [[x, y, z] for x in (-half, half) for y in (-half, half)]


def test_spawn_keeps_authored_transform_and_rejects_fruit_overhang():
    fruit_pose = np.eye(4)
    fruit_pose[2, 3] = .05
    geometry = {"bodies": {
        "fruit": {"vertices": corners(.05, -.05), "matrix": fruit_pose.tolist()},
        "table": {"vertices": corners(.3, 0.), "matrix": np.eye(4).tolist()},
    }}
    spawn = {"body": "fruit", "support": "table", "delta_xy_m": [.2, 0.], "edge_margin_m": .01}
    config = {"spawn_offsets": [spawn], "supports": [{"body": "fruit", "support": "table"}]}
    apply_spawn_offsets(config, geometry)
    fruit = geometry["bodies"]["fruit"]
    assert np.array(fruit["matrix"])[:3, 3] == pytest.approx([.2, 0., .05])
    assert np.array_equal(fruit["authored_matrix"], fruit_pose)
    fruit["matrix"] = fruit_pose.tolist()
    spawn["delta_xy_m"] = [.28, 0.]
    with pytest.raises(ValueError, match="Unsupported spawn"):
        apply_spawn_offsets(config, geometry)


def test_trial_rejects_assisted_grasp():
    base = {"acceptance": {"holds": [{"body": "fruit", "relative_to": "hand"}]},
            "grasp_constraints": [{"body": "fruit"}]}
    with pytest.raises(ValueError, match="contact-only"):
        trial_config(base, "fruit", "hand", "table", [.01, 0.], [1., 2.], .01)


def test_absolute_target_places_geometry_center_not_authored_origin():
    fruit_pose = np.eye(4)
    fruit_pose[:3, 3] = [.1, -.05, .05]
    geometry = {"bodies": {
        "fruit": {"vertices": (np.asarray(corners(.03, -.05)) + [.02, .01, 0]).tolist(),
                  "matrix": fruit_pose.tolist()},
        "table": {"vertices": corners(.3, 0.), "matrix": np.eye(4).tolist()},
    }}
    spawn = {"body": "fruit", "support": "table", "target_xy_m": [-.1, .12], "edge_margin_m": .01}
    apply_spawn_offsets({"spawn_offsets": [spawn], "supports": [{"body": "fruit", "support": "table"}]}, geometry)
    fruit = geometry["bodies"]["fruit"]
    assert np.asarray(fruit["matrix"])[:3, 3] == pytest.approx([-.12, .11, .05])
    assert fruit["spawn_support"]["delta_xy_m"] == pytest.approx([-.22, .16])
    assert fruit["spawn_support"]["center_xy_m"] == pytest.approx(spawn["target_xy_m"])
    assert np.array_equal(fruit["authored_matrix"], fruit_pose)


def test_boundary_failures_do_not_change_random_denominator(tmp_path, monkeypatch):
    from photara_forge.video_sim import randomize, workflow

    monkeypatch.setattr(randomize, "load_config", lambda _: {})
    monkeypatch.setattr(randomize, "trial_config", lambda *args, **kwargs: {"acceptance": {"holds": [{}]}})

    def simulate(config, run, **options):
        status = "failed" if run.name == "trial_010" else "passed"
        write_json(run / "workflow.json", {"stages": {"validation": {"status": status}}})
        return {"status": status}

    monkeypatch.setattr(workflow, "run_video_sim", simulate)
    result = randomize.run_batch("base.json", tmp_path / "run", fruit="apple", palm="palm", support="table",
                                 bounds=[-.01, .01, -.02, .02], approach=[3, 4.7],
                                 samples=2, include_boundary=True)
    assert result["status"] == "needs_review"
    assert result["sampled_passes"] == result["sampled_trials"] == 2
    assert result["boundary_passes"] == 7
    assert result["boundary_trials"] == 8
    manifest = read_json(tmp_path / "run" / "batch.json")
    boundary = {tuple(t["delta_xy_m"]) for t in manifest["trials"] if t.get("boundary")}
    assert boundary == {(-.01, -.02), (-.01, .02), (.01, -.02), (.01, .02),
                        (-.01, 0), (.01, 0), (0, -.02), (0, .02)}


def test_lift_with_alternating_finger_contact_fails(tmp_path):
    write_json(tmp_path / "geometry.json", {"bodies": {
        "fruit": {"vertices": corners(.05, 0.)}, "hand": {}
    }})
    config = {"bodies": [{"id": "fruit", "role": "free"}, {"id": "hand", "role": "kinematic"}],
              "timeline": {"fps": 10}, "acceptance": {"holds": [{"body": "fruit", "relative_to": "hand",
                  "start_s": .1, "contact_bodies": ["finger1", "finger2"]}]}}
    transforms = np.broadcast_to(np.eye(4), (3, 2, 4, 4)).copy()
    transforms[1:, :, 2, 3] = .1
    forces = np.zeros((2, 2, 2, 3))
    forces[:, 0, 0, 0] = forces[:, 1, 1, 0] = 1.

    def validate():
        np.savez(tmp_path / "simulation.npz", times=[0., .1, .2], body_ids=["fruit", "hand"],
                 body_transforms=transforms, contact_pairs=[["fruit", "finger1"], ["fruit", "finger2"]],
                 contact_forces_n=forces)
        return validate_physics(config, tmp_path, tmp_path, tmp_path)

    result = validate()
    assert result["checks"]["hold:fruit"]
    assert not result["checks"]["contact:fruit"]
    forces[..., 0] = 1.
    assert validate()["status"] == "passed"
    config["acceptance"]["holds"][0]["max_contact_force_n"] = .9
    assert not validate()["checks"]["contact_force_limit:fruit"]
