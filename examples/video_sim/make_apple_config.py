"""Build an explicit G1/apple example; generic runtime lives in video_sim.

Run with --help. No machine-specific absolute paths are embedded. The optional
trajectory reuses the original experiment's three recorded/corrected colliders;
without it the example reproduces logged FK and does not promise a grasp.
"""
import argparse
import json
from pathlib import Path
import sys


def make_config(args):
    def absolute(value):
        return str(Path(value).expanduser().resolve())

    recording = Path(absolute(args.recording))
    c = {
        "schema_version": 1,
        "scene_blend": absolute(args.scene), "urdf": absolute(args.urdf),
        "calibration": absolute(args.calibration),
        "robot": {"root_object": "G1_Robot", "link_prefix": "G1::"},
        "timeline": {"fps": 30, "reference_camera": "cam_head"},
        "recording": {"joint_states": str(recording/"transforms_and_joints.jsonl"), "format": "ros_jsonl",
                      "topic": "/joint_states", "max_extrapolation_s": .12},
        "base_motion": {"format": "npz", "path": absolute(args.base_motion),
                        "time_key": "joint_pose_grid_npz_time", "epoch_key": "joint_pose_grid_npz_epoch_ns",
                        "position_key": "joint_pose_grid_npz_base_position", "quaternion_key": "joint_pose_grid_npz_base_quaternion"},
        "placement": {"scale_provenance": "URDF metric scale; image-fit ground/camera/table calibration, no independent measured 3D truth"},
        "cameras": [{"id": name, "object": "Robot_"+name,
                     "timestamps": str(recording/(name+"_timestamps.csv")), "frames_root": str(recording),
                     "preserve_scene_mount": False}
                    for name in ("cam_head", "cam_wrist_left", "cam_wrist_right")],
        "bodies": [
            {"id": "finger1", "object": "G1_visual::right_dex1_finger_link_1", "robot_link": "right_dex1_finger_link_1",
             "role": "slider", "mass_kg": .08, "collision": {"type": "box", "min": [.08, -.035, -.015], "max": [.143, -.023, .015]}},
            {"id": "finger2", "object": "G1_visual::right_dex1_finger_link_2", "robot_link": "right_dex1_finger_link_2",
             "role": "slider", "mass_kg": .08, "collision": {"type": "box", "min": [.08, .023, -.015], "max": [.143, .035, .015]}},
            {"id": "palm", "object": "G1_visual::right_dex1_base_link", "robot_link": "right_dex1_base_link",
             "role": "kinematic", "collision": {"type": "convex_hull"}},
            {"id": "apple", "object": "apple_body", "animation_root": "Apple_On_White_Table", "role": "free",
             "mass_kg": .18, "requires_support": True, "ground_collision": True,
             "collision": {"type": "convex_hull", "support_samples": 384}},
            {"id": "table", "object": "white_table_top", "role": "fixed", "collision": {"type": "convex_hull"}},
        ],
        "supports": [{"body": "apple", "support": "table", "tolerance_m": .005}],
        "collision_exclusions": [["finger1", "finger2"], ["finger1", "palm"], ["finger2", "palm"], ["apple", "table"]],
        "drives": [{"body": name, "parent": "palm", "axis_parent": [0, sign, 0], "limits_m": [-.1, .1],
                    "closure": {"start_s": 145/30, "end_s": 175/30, "value": -.002},
                    "force": {"start_s": 165/30, "end_s": 180/30, "value": -8}, "force_position_strength": 1.}
                   for name, sign in [("finger1", -1), ("finger2", 1)]],
        "physics": {"hz": 300, "abd_shape_stiffness": 1e10,
                    "ground": {"normal": [0, 0, 1], "offset_m": args.table_height},
                    "engine": {"gravity": [0, 0, -9.8], "friction_rate": .6, "absolute_epsv": .1,
                               "newton_tol": 1e-5, "newton_velocity_tol": 1e-4, "preconditioner_type": 0,
                               "newton_iter_cap": 60, "velocity_damping": .01,
                               "prismatic_strength_ratio": 100000, "prismatic_driving_strength_ratio": 10000}},
        "planning": {"tasks": [{"body": "palm", "joints": ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
                    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
                    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"],
                    "max_joint_delta": [.12, .12, .12, .8, .8, .8, .8, .8, .8, .8], "smooth_sigma_frames": 2.5,
                    "target_offset": [.115, 0, 0], "max_position_error_m": .003,
                    "clearance": [{"body": name, "support": "table", "min_gap_m": .004} for name in ["finger1", "finger2", "palm"]]}]},
        "acceptance": {"max_affine_strain": .03, "max_bake_matrix_error": .002, "subframes": 4,
                       "clearance_pairs": [{"body": name, "support": "table"} for name in ["finger1", "finger2", "palm"]]},
        "render": {"samples": 32, "crf": 17, "dlss5": {"enabled": args.dlss5}},
        "delivery": {"pack_simulation": True},
        "runtime": {"physics_python": args.physics_python, "blender": args.blender, "threads": 8},
    }
    if args.frames:
        c["timeline"]["frames"] = args.frames
    if args.trajectory:
        c["trajectory"] = {"path": absolute(args.trajectory), "times_key": "times", "transforms_key": "collider_transforms",
                           "body_ids": ["finger1", "finger2", "palm"]}
    if not args.frames or args.frames >= 240:
        c["physics"]["contact_pairs"] = [["apple", finger] for finger in ("finger1", "finger2")]
        c["acceptance"]["holds"] = [{"body": "apple", "relative_to": "palm", "last_seconds": 1,
                                       "min_lift_m": .04, "max_relative_rms_m": .02,
                                       "contact_bodies": ["finger1", "finger2"]}]
    if args.stiff_source:
        c["runtime"]["source_root"] = absolute(args.stiff_source)
    if args.native_dir:
        c["runtime"]["native_dir"] = absolute(args.native_dir)
    if args.dll_dir:
        c["runtime"]["dll_directories"] = [absolute(value) for value in args.dll_dir]
    return c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("scene", "urdf", "recording", "calibration", "base-motion", "blender", "out"):
        parser.add_argument("--"+key, required=True)
    parser.add_argument("--trajectory", help="Optional legacy robot_trajectory.npz with corrected gripper approach")
    parser.add_argument("--table-height", type=float, default=.60403645, help="Apple-demo estimate only; verify for each recording")
    parser.add_argument("--physics-python", default=sys.executable)
    parser.add_argument("--stiff-source")
    parser.add_argument("--native-dir")
    parser.add_argument("--dll-dir", action="append", default=[])
    parser.add_argument("--frames", type=int)
    parser.add_argument("--dlss5", action="store_true")
    args = parser.parse_args()
    path = Path(args.out)
    if path.exists():
        parser.error("Output config already exists; choose a new path")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(make_config(args), indent=2, ensure_ascii=False), encoding="utf-8")
    print(path.resolve())


if __name__ == "__main__":
    main()
