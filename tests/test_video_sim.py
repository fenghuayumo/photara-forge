import copy
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from photara_forge.video_sim.config import validate_config
from photara_forge.video_sim.io import matrix, write_json
from photara_forge.video_sim.kinematics import RobotModel
from photara_forge.video_sim.physics import interpolate_rigid, ramp, to_authored, run_simulation
from photara_forge.video_sim.planning import smooth_transforms, solve_ik
from photara_forge.video_sim.recording import nearest_indices, ordered_times, base_poses
from photara_forge.video_sim.validation import triangle_box_intersections, validate_physics, validate_visual_review
from photara_forge.video_sim.workflow import STAGES, VideoSimulation, run_video_sim


def basic():
    return {"schema_version": 1, "scene_blend": "scene.blend", "timeline": {"fps": 30},
            "bodies": [{"id": "prop", "object": "Prop", "role": "free", "mass_kg": .18}],
            "physics": {"hz": 300}}


def test_config_rejects_unsupported_physics_and_missing_supports():
    c = basic()
    validate_config(c)
    for update, message in [({"physics": {"hz": 301}}, "integer multiple"),
                            ({"timeline": {"fps": 29.97}}, "integer fps")]:
        with pytest.raises(ValueError, match=message):
            validate_config({**basic(), **update})
    c = basic()
    c["bodies"][0]["requires_support"] = True
    with pytest.raises(ValueError, match="Missing support"):
        validate_config(c)
    c = basic()
    c["bodies"][0]["role"] = "slider"
    with pytest.raises(ValueError, match="Every slider"):
        validate_config(c)
    with pytest.raises(ValueError, match="rigid"):
        matrix(np.diag([2, 2, 2, 1]))


def test_nanosecond_time_precision_and_nearest_tie():
    epoch = 1793004104281933024
    values = ordered_times([epoch, epoch+17, epoch+33], "exposure")
    assert (values-values[0]).tolist() == [0, 17, 33]
    assert nearest_indices(np.array([0., .04, .08]), np.array([.02, .061])).tolist() == [0, 2]
    with pytest.raises(ValueError, match="strictly increasing"):
        ordered_times([epoch, epoch], "duplicate")


def test_base_motion_slerp_and_coverage(tmp_path):
    path = tmp_path / "base.csv"
    path.write_text("timestamp_ns,x,y,z,qx,qy,qz,qw\n1000000000,0,0,1,0,0,0,1\n2000000000,1,0,1,0,0,1,0\n")
    T = base_poses({"path": str(path)}, np.array([1500000000], np.int64))
    assert np.allclose(T[0, :3, 3], [.5, 0, 1])
    assert np.allclose(T[0, :3, 0], [0, 1, 0], atol=1e-8)
    with pytest.raises(ValueError, match="does not cover"):
        base_poses({"path": str(path)}, np.array([0, 1500000000]))


def test_urdf_joint_origins_prismatic_mimic_and_missing_values(tmp_path):
    path = tmp_path / "robot.urdf"
    path.write_text('''<robot name="test"><link name="base"/><link name="arm"/><link name="finger"/><link name="other"/>
    <joint name="turn" type="revolute"><parent link="base"/><child link="arm"/><origin xyz="1 0 0"/><axis xyz="0 0 1"/><limit lower="-2" upper="2"/></joint>
    <joint name="slide" type="prismatic"><parent link="arm"/><child link="finger"/><axis xyz="1 0 0"/><limit lower="0" upper="1"/></joint>
    <joint name="mimic" type="prismatic"><parent link="arm"/><child link="other"/><axis xyz="0 1 0"/><mimic joint="slide" multiplier="-1" offset="0.1"/></joint></robot>''')
    robot = RobotModel(path)
    links = robot.fk({"turn": np.pi/2, "slide": .2})
    assert np.allclose(links["finger"][:3, 3], [1, .2, 0])
    assert np.allclose(links["other"][:3, 3], [1.1, 0, 0])
    with pytest.raises(ValueError, match="Missing measured joint"):
        robot.fk({"slide": .2})
    assert robot.serialized()[-1]["mimic"] == ("slide", -1., .1)


def test_temporal_interpolation_and_native_com_conversion():
    A, B = np.eye(4), np.eye(4)
    B[:3, :3] = Rotation.from_euler("z", 100, degrees=True).as_matrix()
    B[:3, 3] = [1, 2, 3]
    middle = interpolate_rigid(A[None], B[None], .5)[0]
    assert np.isclose(np.linalg.det(middle[:3, :3]), 1)
    assert np.allclose(middle[:3, 3], [.5, 1, 1.5])
    native0 = A.copy(); native0[:3, 3] = [2, 3, 4]
    authored0 = B.copy()
    delta = np.eye(4); delta[:3, :3] = Rotation.from_euler("x", .5).as_matrix()
    delta[:3, 3] = [-1, .2, 0]
    assert np.allclose(to_authored(delta@native0, native0, authored0), delta@authored0)
    schedule = {"start_s": 1, "end_s": 2, "value": -8}
    assert ramp(0, schedule) == 0 and ramp(3, schedule) == -8 and ramp(1.5, schedule) == -4


def test_smoothing_reduces_acceleration_without_scale():
    T = np.broadcast_to(np.eye(4), (30, 4, 4)).copy()
    T[15:, 0, 3] = .02
    smooth = smooth_transforms(T, 2)
    assert abs(np.diff(smooth[:, 0, 3], n=2)).max() < abs(np.diff(T[:, 0, 3], n=2)).max()
    assert np.allclose(np.linalg.det(smooth[:, :3, :3]), 1)


def test_triangle_box_sat_rejects_aabb_false_positive():
    tri = np.array([[[2, 0, 0], [0, 2, 0], [2, 2, 0]],
                    [[-.5, -.5, 0], [.5, -.5, 0], [0, .5, 0]]])
    hit = triangle_box_intersections(tri, np.array([-.6, -.6, -.1]), np.array([.6, .6, .1]))
    assert hit.tolist() == [False, True]


def test_physics_never_prescribes_free_body(tmp_path):
    class FakeConfig:
        def __init__(self, **options):
            self.options = options

    class FakeEngine:
        current = None

        def __init__(self, config):
            FakeEngine.current = self
            self.native = self
            self.transforms = []
            self.moved = []

        def load_mesh_from_data(self, v, f, **options):
            self.transforms.append(options["transform"].copy())

        def add_ground_collision_skip(self, i): pass
        def set_abd_body_mass(self, i, mass): pass
        def set_abd_shape_stiffness(self, value): pass
        def finalize(self): pass
        def get_abd_body_transforms(self, ids): return np.array(self.transforms)[ids]
        def move_kinematic_bodies(self, ids, transforms):
            self.moved.extend(ids.tolist())
            for i, T in zip(ids, transforms): self.transforms[i] = T.copy()
        def step(self): pass

    c = basic()
    c["bodies"].append({"id": "hand", "object": "Hand", "role": "kinematic"})
    c["timeline"]["frames"] = 3
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    np.savez(tmp_path / "collision.npz", v0=v, f0=f, v1=v, f1=f)
    T = np.broadcast_to(np.eye(4), (3, 2, 4, 4)).copy(); T[:, 1, 0, 3] = [0, .1, .2]
    np.savez(tmp_path / "trajectory.npz", times=np.arange(3)/30, body_transforms=T)
    result = run_simulation(c, tmp_path, tmp_path, tmp_path, engine_class=FakeEngine, config_class=FakeConfig)
    assert result["status"] == "passed"
    assert set(FakeEngine.current.moved) == {1}
    output = np.load(tmp_path / "simulation.npz")
    assert np.allclose(output["body_transforms"][:, 0], np.eye(4))
    assert not (tmp_path / "simulation.partial.npz").exists()


def test_stage_resume_retry_and_input_integrity(tmp_path, monkeypatch):
    scene = tmp_path / "scene.blend"; scene.write_bytes(b"immutable")
    c = basic(); c["scene_blend"] = str(scene)
    config = tmp_path / "config.json"; write_json(config, c)
    calls = []

    def execute(self, name, directory):
        calls.append(name)
        write_json(directory / "receipt.json", {"stage": name})
        return {"status": "passed", **({"reference_hashes": {}} if name == "reference" else {})}

    monkeypatch.setattr(VideoSimulation, "execute", execute)
    run = tmp_path / "run"
    assert run_video_sim(config, run, until="planning")["status"] == "checkpointed"
    assert calls == list(STAGES[:3])
    assert run_video_sim(config, run, resume=True)["status"] == "passed"
    assert calls == list(STAGES)
    state = json.loads((run / "workflow.json").read_text())
    old = Path(state["stages"]["planning"]["directory"])
    assert run_video_sim(config, run, resume=True, retry_from="planning")["status"] == "passed"
    assert old.exists()
    current = json.loads((run / "workflow.json").read_text())
    Path(current["stages"]["planning"]["directory"], "receipt.json").write_text("tampered")
    with pytest.raises(ValueError, match="checkpoint modified"):
        run_video_sim(config, run, resume=True, retry_from="planning")
    scene.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Inputs/config changed"):
        run_video_sim(config, run, resume=True)


def test_visual_review_requires_matching_evidence(tmp_path):
    c = basic()
    dependencies = {"render": {"video.mp4": "actual_hash"}}
    result = validate_visual_review(c, tmp_path, dependencies=dependencies)
    assert result["status"] == "awaiting_review"
    review = tmp_path / "review.json"
    request = json.loads((tmp_path / "request.json").read_text())
    write_json(review, {"dependencies": dependencies, "checks": {name: {"passed": True, "evidence": ["inspected"]} for name in request["required_checks"]}})
    c["visual_review"] = str(review)
    assert validate_visual_review(c, tmp_path, dependencies=dependencies)["status"] == "passed"
    assert validate_visual_review(c, tmp_path, dependencies={"render": {"video.mp4": "new_hash"}})["status"] == "awaiting_review"


def test_failed_hold_cannot_pass_from_height_alone(tmp_path):
    c = basic(); c["bodies"].append({"id": "hand", "object": "Hand", "role": "kinematic"})
    c["timeline"]["frames"] = 5
    c["acceptance"] = {"holds": [{"body": "prop", "relative_to": "hand", "min_lift_m": .01, "max_relative_rms_m": .001}]}
    write_json(tmp_path / "geometry.json", {"bodies": {"prop": {"vertices": [[0, 0, 0], [0, 0, .1]]}}})
    T = np.broadcast_to(np.eye(4), (5, 2, 4, 4)).copy(); T[:, 0, 2, 3] = np.arange(5)*.1
    np.savez(tmp_path / "simulation.npz", times=np.arange(5)/30, body_ids=np.array(["prop", "hand"]), body_transforms=T)
    result = validate_physics(c, tmp_path, tmp_path, tmp_path)
    assert result["status"] == "needs_review"
    assert not result["checks"]["hold:prop"]


def test_authored_scale_is_not_simulation_strain(tmp_path):
    c = basic(); c["timeline"]["frames"] = 4
    write_json(tmp_path / "geometry.json", {"bodies": {"prop": {}}})
    T = np.broadcast_to(np.diag([.94, .94, .94, 1.]), (4, 1, 4, 4)).copy()
    np.savez(tmp_path / "simulation.npz", times=np.arange(4)/30, body_ids=np.array(["prop"]), body_transforms=T)
    result = validate_physics(c, tmp_path, tmp_path, tmp_path)
    assert result["checks"]["rigidity:prop"]


def test_bounded_ik_rejects_unreachable_goal(tmp_path):
    path = tmp_path / "robot.urdf"
    path.write_text('''<robot name="slider"><link name="base"/><link name="tool"/>
    <joint name="slide" type="prismatic"><parent link="base"/><child link="tool"/><axis xyz="1 0 0"/>
    <limit lower="0" upper="1"/></joint></robot>''')
    c = basic()
    c["urdf"] = str(path)
    c["bodies"] = [{"id": "tool", "object": "Tool", "robot_link": "tool", "role": "kinematic"}]
    geometry = {"bodies": {"tool": {"matrix": np.eye(4).tolist(), "link_to_object": np.eye(4).tolist()}}}
    q = np.zeros((3, 1))
    roots = np.broadcast_to(np.eye(4), (3, 4, 4)).copy()
    targets = np.broadcast_to(np.eye(4), (3, 1, 4, 4)).copy()
    targets[:, 0, 0, 3] = [.05, .1, .2]
    task = {"body": "tool", "joints": ["slide"], "max_joint_delta": .4}
    solved, reports = solve_ik(c, geometry, ["slide"], q, roots, targets, [task])
    assert np.allclose(solved[:, 0], [.05, .1, .2], atol=.001)
    assert reports[0]["max_position_error_m"] < .001
    targets[:, 0, 0, 3] = 2.
    with pytest.raises(ValueError, match="unreachable"):
        solve_ik(c, geometry, ["slide"], q, roots, targets, [task])


def test_real_reference_sync_uses_per_camera_offset_and_hashes(tmp_path):
    from PIL import Image
    from photara_forge.video_sim.recording import prepare_reference
    epoch = 1793004104281933024
    for i in range(3):
        Image.new("RGB", (16, 12), (i*60, 0, 0)).save(tmp_path / f"{i}.png")
    cams = []
    for name, delay in [("head", 0), ("wrist", 10000000)]:
        csv = tmp_path / (name+".csv")
        csv.write_text("header_stamp_ns,image\n"+"".join(f"{epoch+i*100000000+delay},{i}.png\n" for i in range(3)))
        cams.append({"id": name, "timestamps": str(csv), "frames_root": str(tmp_path),
                     "K": [[10, 0, 8], [0, 10, 6], [0, 0, 1]], "image_size": [16, 12],
                     "parent_link": "camera", "T_link_optical": np.eye(4).tolist(),
                     "state_time_offset_s": -delay*1e-9})
    c = basic(); c["cameras"] = cams
    c["timeline"] = {"fps": 10, "frames": 3, "reference_camera": "head"}
    c["placement"] = {"T_scene_ground": np.eye(4).tolist()}
    c["trajectory"] = {"path": "prepared.npz"}
    result = prepare_reference(c, tmp_path)
    assert result["status"] == "passed"
    assert result["mappings"]["wrist"]["source_indices"] == [0, 1, 2]
    assert max(abs(np.array(result["mappings"]["wrist"]["time_errors_s"]))) < 1e-8
    assert len(result["reference_hashes"]) == 3


def test_optix_temporal_requires_actual_history_receipts(tmp_path):
    from photara_forge.video_sim.render import verify_temporal_log
    log = tmp_path / "process.log"
    log.write_text("VIDEO_SIM_CAMERA_BEGIN head\nOptiX temporal denoising: reset history\n"
                   "OptiX temporal denoising: reuse history\nVIDEO_SIM_CAMERA_END head\n")
    assert verify_temporal_log(log, ["head"], 2)["head"]["reuse"] == 1
    log.write_text(log.read_text().replace("reuse", "reset"))
    with pytest.raises(ValueError, match="receipt mismatch"):
        verify_temporal_log(log, ["head"], 2)
