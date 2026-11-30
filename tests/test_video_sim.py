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
from photara_forge.video_sim.planning import visual_support_gap
from photara_forge.video_sim.recording import nearest_indices, ordered_times, base_poses
from photara_forge.video_sim.validation import (oriented_support_bounds, triangle_box_intersections,
                                                  validate_physics, validate_visual_review)
from photara_forge.video_sim.workflow import STAGES, VideoSimulation, run_video_sim


def basic():
    return {"schema_version": 1, "scene_blend": "scene.blend", "timeline": {"fps": 30},
            "bodies": [{"id": "prop", "object": "Prop", "role": "free", "mass_kg": .18}],
            "physics": {"hz": 300}}


def test_piecewise_joint_offset_can_release_after_grasp():
    schedule = [{"time_s": 0., "value": -.01}, {"time_s": 1., "value": -.01},
                {"time_s": 2., "value": 0.}]
    assert ramp(.5, schedule) == -.01
    assert ramp(1.5, schedule) == pytest.approx(-.005)
    assert ramp(3., schedule) == 0.


def test_parameterized_collision_preserves_plate_well(tmp_path):
    import trimesh
    from photara_forge.scene.geometry import build_lathe_mesh
    from photara_forge.video_sim.geometry import create_collision
    profile = [[0, .002], [.03, .002], [.03, 0], [.035, 0], [.035, .003],
               [.045, .015], [.05, .018], [.048, .02], [.04, .008], [.03, .006], [0, .006]]
    visual = build_lathe_mesh({"profile": profile, "sections": 128})
    c = basic(); c["bodies"][0]["collision"] = {"type": "lathe", "profile": profile, "sections": 64}
    write_json(tmp_path / "geometry.json", {"bodies": {"prop": {"vertices": visual.vertices.tolist(),
        "faces": visual.faces.tolist(), "matrix": np.eye(4).tolist()}}})
    create_collision(c, tmp_path)
    z = np.load(tmp_path / "collision.npz"); proxy = trimesh.Trimesh(z["v0"], z["f0"], process=False)
    assert proxy.is_watertight
    assert abs(proxy.volume/visual.volume-1) < .01
    assert proxy.contains([[0, 0, .004], [0, 0, .012]]).tolist() == [True, False]


def test_clearance_fast_path_matches_complete_visual_vertices():
    from scipy.spatial import ConvexHull
    vertices = np.random.default_rng(12).uniform(-.2, .2, (500, 3))
    hull = vertices[ConvexHull(vertices).vertices]
    low, high = np.array([-.4, -.4, -.1]), np.array([.4, .4, 0.])
    for x in [0., .35, 1.]:
        M = np.eye(4); M[:3, :3] = Rotation.from_euler("xyz", [.2, .3, .5]).as_matrix(); M[0, 3] = x
        world = vertices @ M[:3, :3].T+M[:3, 3]
        inside = np.all(world[:, :2] >= low[:2]-.02, axis=1) & np.all(world[:, :2] <= high[:2]+.02, axis=1)
        expected = world[inside, 2].min()-high[2] if inside.any() else 1.
        assert visual_support_gap(vertices, hull, M, low, high, .02) == pytest.approx(expected)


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


def test_compliant_grasp_wrench_has_correct_rigid_virtual_work():
    from photara_forge.video_sim.grasp import rigid_wrench
    A = Rotation.from_euler('xyz', [.3, -.5, 1.]).as_matrix()
    torque = np.array([.1, -.2, .3]); delta = np.array([.02, .03, -.04])
    x,y,z = delta; dA = np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]]) @ A
    wrench = rigid_wrench(np.array([1.,2.,3.]), torque, A)
    assert np.allclose(wrench[:3], [1.,2.,3.])
    assert np.isclose(wrench[3:] @ dA.ravel(), torque @ delta)


def test_compliant_grasp_releases_force_without_assigning_state():
    from photara_forge.video_sim.grasp import CompliantGrasps
    class Engine:
        def __init__(self):
            self.native = self; self.wrenches = []; self.transforms = np.tile(np.eye(4), (2,1,1))
        def get_abd_body_transforms(self, ids): return self.transforms[ids].copy()
        def set_body_external_wrench(self, body, wrench): self.wrenches.append((body, wrench.copy()))
    c = {'bodies':[{'id':'prop'},{'id':'hand'}], 'grasp_constraints':[
        {'body':'prop','relative_to':'hand','capture_s':0.,'release_s':.2,
         'effector_point':[0,0,0],'max_force_n':2.,'max_torque_nm':.1}]}
    engine = Engine(); target = engine.transforms.copy(); grasps = CompliantGrasps(c, target)
    grasps.update(engine, target, 0., .01)
    target[1,0,3] = .1; grasps.update(engine, target, .1, .01)
    assert np.isclose(np.linalg.norm(engine.wrenches[-1][1][:3]), 2.)
    grasps.update(engine, target, .2, .01)
    assert np.allclose(engine.wrenches[-1][1], 0.)
    assert grasps.receipts[0]['released_s'] == .2
    assert np.allclose(engine.transforms, np.tile(np.eye(4), (2,1,1)))


def test_smoothing_reduces_acceleration_without_scale():
    T = np.broadcast_to(np.eye(4), (30, 4, 4)).copy()
    T[15:, 0, 3] = .02
    smooth = smooth_transforms(T, 2)
    assert abs(np.diff(smooth[:, 0, 3], n=2)).max() < abs(np.diff(T[:, 0, 3], n=2)).max()
    assert np.allclose(np.linalg.det(smooth[:, :3, :3]), 1)


def test_prepared_actuator_track_preserves_revised_free_prop_placement(tmp_path):
    from photara_forge.video_sim.planning import plan
    times = np.arange(3)/30
    stale = np.broadcast_to(np.eye(4), (3, 2, 4, 4)).copy()
    stale[:, 0, 0, 3] = 9.
    stale[:, 1, 1, 3] = [0., .1, .2]
    path = tmp_path / "commands.npz"
    np.savez(path, times=times, body_ids=["prop", "hand"], body_transforms=stale)
    np.savez(tmp_path / "recording.npz", times=times, joint_names=np.array([], dtype=str),
             q=np.empty((3, 0)), roots=np.broadcast_to(np.eye(4), (3, 4, 4)))
    pose = np.eye(4); pose[0, 3] = .2
    write_json(tmp_path / "geometry.json", {"bodies": {
        "prop": {"matrix": pose.tolist()}, "hand": {"matrix": np.eye(4).tolist()}}})
    c = basic(); c["trajectory"] = {"path": str(path)}
    c["bodies"].append({"id": "hand", "object": "Hand", "role": "kinematic"})
    plan(c, tmp_path, tmp_path, tmp_path)
    result = np.load(tmp_path / "trajectory.npz")["body_transforms"]
    assert np.allclose(result[:, 0], pose)
    assert np.allclose(result[:, 1], stale[:, 1])


def test_triangle_box_sat_rejects_aabb_false_positive():
    tri = np.array([[[2, 0, 0], [0, 2, 0], [2, 2, 0]],
                    [[-.5, -.5, 0], [.5, -.5, 0], [0, .5, 0]]])
    hit = triangle_box_intersections(tri, np.array([-.6, -.6, -.1]), np.array([.6, .6, .1]))
    assert hit.tolist() == [False, True]


def test_rotated_support_footprint_does_not_lift_gripper_outside_table():
    from scipy.spatial import ConvexHull
    import itertools
    vertices=np.array(list(itertools.product([-.02,.02],repeat=3)))
    T=np.eye(4);T[:3,3]=[.8,.8,.05]
    low=np.array([-1.,-1.,0.]);high=np.array([1.,1.,.1])
    footprint=ConvexHull([[0,1],[1,0],[0,-1],[-1,0]]).equations
    assert visual_support_gap(vertices,vertices,T,low,high,0.)<0
    assert visual_support_gap(vertices,vertices,T,low,high,0.,footprint)==1.
    T[:3,3]=[.1,.1,.2]
    assert np.isclose(visual_support_gap(vertices,vertices,T,low,high,0.,footprint),.08)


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
            self.frictions = {}

        def load_mesh_from_data(self, v, f, **options):
            self.transforms.append(options["transform"].copy())

        def add_ground_collision_skip(self, i): pass
        def set_abd_body_mass(self, i, mass): pass
        def set_body_friction(self, i, mu, ground_mu): self.frictions[i] = (mu, ground_mu)
        def set_abd_shape_stiffness(self, value): pass
        def finalize(self): pass
        def get_abd_body_transforms(self, ids): return np.array(self.transforms)[ids]
        def move_kinematic_bodies(self, ids, transforms):
            self.moved.extend(ids.tolist())
            for i, T in zip(ids, transforms): self.transforms[i] = T.copy()
        def step(self): pass

    c = basic()
    c["bodies"][0]["friction_mu"] = .45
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
    assert FakeEngine.current.frictions == {0: (.45, -1.)}
    output = np.load(tmp_path / "simulation.npz")
    assert np.allclose(output["body_transforms"][:, 0], np.eye(4))
    assert not (tmp_path / "simulation.partial.npz").exists()


@pytest.mark.parametrize("limit", [20., 5.])
@pytest.mark.parametrize("force_servo", [False, True])
@pytest.mark.parametrize("audit_substeps, fault", [
    (False, None), (True, None), (False, "force"), (True, "force"), (True, "travel"),
])
def test_compliant_grip_keeps_preload_releases_and_checks_force(tmp_path, limit, force_servo,
                                                              audit_substeps, fault):
    class Config:
        def __init__(self, **options): pass
    class Engine:
        current = None
        def __init__(self, config):
            Engine.current = self
            self.native = self; self.transforms = []; self.forces = []; self.strengths = []; self.targets = []
            self.steps = 0
        def load_mesh_from_data(self, v, f, **options): self.transforms.append(options["transform"].copy())
        def add_ground_collision_skip(self, i): pass
        def set_abd_body_mass(self, i, mass): pass
        def set_abd_shape_stiffness(self, value): pass
        def add_prismatic_joint(self, *args, **kwargs): pass
        def finalize(self): pass
        def set_prismatic_target(self, i, value): self.targets.append(value)
        def set_prismatic_force(self, i, value): self.forces.append(value)
        def set_prismatic_strength(self, i, value): self.strengths.append(value)
        def get_prismatic_current_distance(self, i):
            return .011 if fault == "travel" and self.steps == 1 else .004
        def get_prismatic_drive_force(self, i):
            return 35. if fault == "force" and self.steps == 1 else 2.
        def get_abd_body_transforms(self, ids): return np.array(self.transforms)[ids]
        def move_kinematic_bodies(self, ids, transforms): pass
        def step(self): self.steps += 1
    c = basic(); c["timeline"].update(frames=6, fps=10); c["physics"]["hz"] = 20
    c["physics"]["audit_drive_substeps"] = audit_substeps
    if audit_substeps:
        c["physics"]["substep_slider_travel_tolerance_m"] = .00005
    c["bodies"] = [{"id": "hand", "object": "Hand", "role": "kinematic"},
                   {"id": "jaw", "object": "Jaw", "role": "slider", "mass_kg": .1}]
    c["drives"] = [{"parent": "hand", "body": "jaw", "axis_parent": [1, 0, 0],
        "limits_m": [-.01, .01], "force": [{"time_s": 0., "value": -8.},
            {"time_s": .3, "value": -8.}, {"time_s": .4, "value": 0.}],
        "force_lock_after_s": .1, "lock_retain_force": True,
        "lock_position_strength": .00001, "max_drive_force_n": limit, "max_position_speed_m_s": .01,
        "hard_limits": True, "limit_model": "penalty"}]
    if force_servo:
        c['drives'][0].update(position_force_kp=100000., position_force_kd=0.)
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    np.savez(tmp_path / "collision.npz", v0=v, f0=f, v1=v, f1=f)
    np.savez(tmp_path / "trajectory.npz", times=np.arange(6)/10,
             body_transforms=np.broadcast_to(np.eye(4), (6, 2, 4, 4)))
    if limit == 5. or (audit_substeps and fault == "force"):
        with pytest.raises(RuntimeError, match="Drive force exceeded"):
            run_simulation(c, tmp_path, tmp_path, tmp_path, engine_class=Engine, config_class=Config)
    elif fault == "travel":
        with pytest.raises(RuntimeError, match="Physical slider exceeded declared travel.*substep 1/2"):
            run_simulation(c, tmp_path, tmp_path, tmp_path, engine_class=Engine, config_class=Config)
    else:
        report = run_simulation(c, tmp_path, tmp_path, tmp_path, engine_class=Engine, config_class=Config)
        assert report["adaptive_grip_locks"][0]["distance_m"] == .004
        engine = Engine.current
        assert .00001 in engine.strengths
        assert engine.forces[-1] == (-20. if force_servo else 0.)
        assert np.allclose(engine.targets[-3:], [.0035, .003, .0025])
        z = np.load(tmp_path / "simulation.npz")
        assert z["drive_forces_n"][2, 0] == -6.
        if audit_substeps:
            assert z["substep_drive_forces_n"].shape == (5, 2, 1)
            assert z["substep_slider_positions_m"].shape == (5, 2, 1)
            assert report["drive_force_sampling"].startswith("Every physics substep")


@pytest.mark.parametrize("native_effort", [0., -1.])
def test_coupled_dex1_effort_is_capped_and_audited(tmp_path, native_effort):
    class Engine:
        def __init__(self, config):
            self.native = self
            self.transforms = []
            self.forces = np.zeros(2)

        def load_mesh_from_data(self, vertices, faces, **options):
            self.transforms.append(options["transform"].copy())

        def add_ground_collision_skip(self, index): pass
        def set_abd_body_mass(self, index, mass): pass
        def set_abd_shape_stiffness(self, stiffness): pass
        def add_prismatic_joint(self, *args, **kwargs): pass
        def finalize(self): pass
        def set_prismatic_strength(self, index, strength): pass
        def set_prismatic_target(self, index, distance): pass
        def set_prismatic_force(self, index, force): self.forces[index] = force
        def get_prismatic_drive_force(self, index): return native_effort
        def get_abd_body_transforms(self, ids): return np.asarray(self.transforms)[ids]
        def move_kinematic_bodies(self, ids, transforms): pass

        def step(self):
            assert sum(self.forces) == pytest.approx(-20.)

    config = basic()
    config["timeline"].update(frames=2, fps=10)
    config["physics"].update(hz=20, coupled_drive_effort={
        "bodies": ["left", "right"], "ratios": [1., 1.], "max_force_n": 20.,
    })
    config["bodies"] = [{"id": "palm", "object": "Palm", "role": "kinematic"}] + [
        {"id": name, "object": name, "role": "slider", "mass_kg": .1} for name in ("left", "right")]
    config["drives"] = [
        {"parent": "palm", "body": name, "axis_parent": [direction, 0, 0],
         "limits_m": [-.01, .01], "force": [{"time_s": 0., "value": -12.}],
         "force_position_strength": 0., "max_drive_force_n": 20.}
        for name, direction in (("left", -1), ("right", 1))]
    vertices = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]])
    faces = np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
    np.savez(tmp_path / "collision.npz", **{f"v{i}": vertices for i in range(3)},
             **{f"f{i}": faces for i in range(3)})
    np.savez(tmp_path / "trajectory.npz", times=np.arange(2)/10,
             body_transforms=np.broadcast_to(np.eye(4), (2,3,4,4)))

    def run():
        return run_simulation(config, tmp_path, tmp_path, tmp_path, engine_class=Engine,
                              config_class=lambda **kwargs: kwargs)

    if native_effort:
        with pytest.raises(RuntimeError, match="Coupled actuator effort exceeded limit.*substep 1/2"):
            run()
    else:
        assert run()["max_sampled_coupled_actuator_force_n"] == pytest.approx(20.)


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


@pytest.mark.parametrize("offset,passed", [(.02, True), (.15, False)])
def test_deposit_requires_centroid_inside_container(tmp_path, offset, passed):
    c = basic(); c["timeline"]["frames"] = 5
    c["bodies"].append({"id": "tray", "object": "Tray", "role": "free", "mass_kg": .2})
    c["acceptance"] = {"deposits": [{"body": "prop", "container": "tray", "radius_m": .1}]}
    write_json(tmp_path / "geometry.json", {"bodies": {"prop": {"vertices": [[-.01, 0, 0], [.01, 0, .02]]}}})
    T = np.broadcast_to(np.eye(4), (5, 2, 4, 4)).copy(); T[:, 0, 0, 3] = offset
    # Common world motion must not invalidate stable container-relative deposits.
    T[:, :, 1, 3] = np.arange(5)[:, None]*.02
    np.savez(tmp_path / "simulation.npz", times=np.arange(5)/30, body_ids=["prop", "tray"], body_transforms=T)
    result = validate_physics(c, tmp_path, tmp_path, tmp_path)
    assert result["checks"]["deposit:prop"] is passed


def test_hold_window_allows_subsequent_intentional_release(tmp_path):
    c = basic(); c["timeline"]["frames"] = 5
    c["bodies"].append({"id": "hand", "object": "Hand", "role": "kinematic"})
    c["acceptance"] = {"holds": [{"body": "prop", "relative_to": "hand", "start_s": 1/30,
        "end_s": 3/30, "min_lift_m": .04, "max_relative_rms_m": .001}]}
    write_json(tmp_path / "geometry.json", {"bodies": {"prop": {"vertices": [[0, 0, 0], [0, 0, .1]]}}})
    T = np.broadcast_to(np.eye(4), (5, 2, 4, 4)).copy(); T[1:4, :, 2, 3] = .1
    np.savez(tmp_path / "simulation.npz", times=np.arange(5)/30, body_ids=["prop", "hand"], body_transforms=T)
    assert validate_physics(c, tmp_path, tmp_path, tmp_path)["checks"]["hold:prop"]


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
    warmed, _ = solve_ik(c, geometry, ["slide"], q, roots, targets, [task], seed_q=np.full_like(q, 10.))
    assert np.all(warmed[:, 0] <= .4)
    assert np.allclose(warmed[:, 0], [.05, .1, .2], atol=.001)
    targets[:, 0, 0, 3] = 2.
    with pytest.raises(ValueError, match="unreachable"):
        solve_ik(c, geometry, ["slide"], q, roots, targets, [task])


def test_clearance_projection_uses_requested_pose(tmp_path):
    import itertools
    path = tmp_path / "robot.urdf"
    path.write_text('''<robot name="zslider"><link name="base"/><link name="tool"/>
    <joint name="slide" type="prismatic"><parent link="base"/><child link="tool"/><axis xyz="0 0 1"/>
    <limit lower="0" upper="1"/></joint></robot>''')
    c = basic(); c["urdf"] = str(path)
    c["bodies"] = [{"id": "tool", "object": "Tool", "robot_link": "tool", "role": "kinematic"},
                   {"id": "table", "object": "Table", "role": "fixed"}]
    geometry = {"bodies": {"tool": {"matrix": np.eye(4).tolist(), "link_to_object": np.eye(4).tolist(),
        "vertices": list(itertools.product([-.1, .1], repeat=3))},
        "table": {"matrix": np.eye(4).tolist(), "vertices": list(itertools.product([-1, 1], [-1, 1], [-.1, 0.]))}}}
    roots = np.broadcast_to(np.eye(4), (2, 4, 4)).copy(); q = np.full((2, 1), .3)
    targets = np.broadcast_to(np.eye(4), (2, 2, 4, 4)).copy(); targets[:, 0, 2, 3] = .05
    task = {"body": "tool", "joints": ["slide"], "max_joint_delta": .4,
            "clearance": [{"body": "tool", "support": "table", "min_gap_m": .004}]}
    solved, report = solve_ik(c, geometry, ["slide"], q, roots, targets, [task])
    assert np.allclose(solved[:, 0], .104, atol=.001)
    assert np.allclose(report[0]["clearance_projection_z_m"], .054)
    # A carried free prop participates only in planning clearance; its role
    # remains free for the contact rollout and receives no kinematic target.
    c["bodies"].append({"id": "prop", "object": "Prop", "role": "free", "mass_kg": .2})
    geometry["bodies"]["tool"]["matrix"][2][3] = .3
    M = np.eye(4); M[2, 3] = .25
    geometry["bodies"]["prop"] = {"matrix": M.tolist(),
        "vertices": list(itertools.product([-.04, .04], repeat=3))}
    targets = np.broadcast_to(np.eye(4), (2, 3, 4, 4)).copy(); targets[:, 0, 2, 3] = .04
    task["clearance"] = [{"body": "prop", "support": "table", "carried_by": "tool", "min_gap_m": .004}]
    solved, _ = solve_ik(c, geometry, ["slide"], q, roots, targets, [task])
    assert np.allclose(solved[:, 0], .094, atol=.001)
    assert c["bodies"][-1]["role"] == "free"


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

def test_grasp_registration_distinguishes_shifted_object_and_table_intrusion():
    from photara_forge.video_sim.alignment import evaluate_grasp
    geo = {"a": {"vertices": [[-.02, 0, .04]]}, "b": {"vertices": [[.02, 0, .04]]},
           "item": {"vertices": [[-.02, 0, .04], [.02, 0, .04]]},
           "desk": {"vertices": [[-1,-1,0], [1,-1,0], [1,1,0], [-1,1,0]]}}
    transforms = np.tile(np.eye(4), (2, 4, 1, 1))
    spec = {"support": "desk", "pads": [{"body":"a","vertices":[0]}, {"body":"b","vertices":[0]}],
            "target_vertices":[0,1], "approach_start_s":0, "max_gap_m":.002,
            "min_contact_span_m":.02, "max_table_intrusion_m":.001}
    def check():
        return evaluate_grasp(geo, transforms, [0,1], list(geo), "item", 1, spec)
    assert check()["passed"]
    transforms[1,2,0,3] = .04
    assert not check()["passed"]
    transforms[1,2,0,3] = 0
    transforms[0,0,2,3] = -.05
    assert check()["table_intrusion_m"] == pytest.approx(.01)
    assert not check()["passed"]

def test_alignment_gate_stops_missing_surface_declarations_before_engine(tmp_path):
    from photara_forge.video_sim.alignment import check_plan

    config = basic()
    config["grasp_constraints"] = [{"body":"prop", "relative_to":"palm", "capture_s":0}]
    write_json(tmp_path / "geometry.json", {"bodies": {}})
    np.savez(tmp_path / "trajectory.npz", body_transforms=np.empty((1,0,4,4)),
             body_ids=np.array([], dtype=str), times=[0])
    assert check_plan(config, tmp_path, tmp_path, tmp_path)["status"] == "needs_review"
    with pytest.raises(ValueError, match="misaligned"):
        run_simulation(config, tmp_path, tmp_path, tmp_path, engine_class=object)


def test_alignment_reprojects_mesh_landmark_through_actual_camera_mount(tmp_path):
    from photara_forge.video_sim.alignment import check_plan

    urdf = tmp_path / "camera.urdf"
    urdf.write_text('<robot name="fixed"><link name="base"/></robot>')
    camera = {"id":"head", "parent_link":"base", "T_link_optical":np.eye(4).tolist(),
              "K":[[100.,0,50],[0,100.,50],[0,0,1]], "image_size":[100,100], "state_time_offset_s":0}
    config = {"urdf":str(urdf), "placement":{"T_scene_ground":np.eye(4).tolist()}, "cameras":[camera],
              "alignment_observations":[{"frame":1,"body":"prop","vertex":0,"camera":"head",
                                         "pixel":[60,50],"max_error_px":1}]}
    write_json(tmp_path / "geometry.json", {"bodies":{"prop":{"vertices":[[.1,0,1]]}}})
    np.savez(tmp_path / "trajectory.npz", body_ids=["prop"], body_transforms=np.eye(4)[None,None],
             times=[0], q=np.empty((1,0)), joint_names=np.array([],dtype=str), roots=np.eye(4)[None])
    assert check_plan(config, tmp_path, tmp_path, tmp_path)["status"] == "passed"
    config["alignment_observations"][0]["pixel"] = [65,50]
    assert check_plan(config, tmp_path, tmp_path, tmp_path)["status"] == "needs_review"

def test_displaced_prop_is_rechecked_before_a_grasp_wrench():
    from photara_forge.video_sim.grasp import CompliantGrasps

    ids = ["item","palm","left","right","table"]
    geometry = {"item":{"vertices":[[-.01,0,.03],[.01,0,.03]]},
                "left":{"vertices":[[-.01,0,.03]]}, "right":{"vertices":[[.01,0,.03]]},
                "table":{"vertices":[[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]]}}
    spec = {"support":"table","approach_start_s":0,"target_vertices":[0,1],
            "pads":[{"body":"left","vertices":[0]},{"body":"right","vertices":[0]}],
            "max_gap_m":.002,"min_contact_span_m":.01,"max_table_intrusion_m":.001}
    config = {"bodies":[{"id":n} for n in ids],"grasp_constraints":[
        {"body":"item","relative_to":"palm","capture_s":0,"release_s":1,
         "effector_point":[0,0,0],"capture_radius_m":.065,"alignment":spec}]}
    rest = np.tile(np.eye(4), (len(ids),1,1))
    displaced = rest.copy()
    displaced[0,1,3] = .025
    class Engine:
        def get_abd_body_transforms(self, indices):
            return displaced[indices]
    grasps = CompliantGrasps(config, rest, geometry=geometry)
    with pytest.raises(RuntimeError, match="Actual contact geometry changed"):
        grasps.update(Engine(), rest, 0., .01)
    assert not grasps.active


def test_rotated_table_clearance_uses_the_table_axes():
    corners = np.array([[x, y, z] for x in (-2, 2) for y in (-.5, .5) for z in (0, .1)])
    rotation = np.array([[1, -1, 0], [1, 1, 0], [0, 0, np.sqrt(2)]]) / np.sqrt(2)
    tabletop = corners @ rotation.T
    transform, low, high = oriented_support_bounds(tabletop)
    triangles = np.array([[[1, -1, .05], [1.1, -1, .05], [1, -.9, .05]],
                          [[0, 0, .05], [.1, 0, .05], [0, .1, .05]]])
    assert triangle_box_intersections(triangles, tabletop.min(0), tabletop.max(0)).tolist() == [True, True]
    aligned = triangles @ transform[:3, :3].T
    assert triangle_box_intersections(aligned, low, high).tolist() == [False, True]
