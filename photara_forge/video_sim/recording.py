"""Integer-nanosecond synchronization, measured joints and explicit camera latencies."""
from __future__ import annotations

import csv
from pathlib import Path
import subprocess
import shutil

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .io import matrix, read_json, sha256, write_json
from .kinematics import RobotModel


class MissingEvidence(ValueError):
    """Inputs that require a visual/measurement handoff rather than invented data."""


def ordered_times(values, label):
    result = np.asarray(values, dtype=np.int64)
    if result.ndim != 1 or len(result) < 2 or np.any(np.diff(result) <= 0):
        raise ValueError(f"{label}: timestamps must be strictly increasing, with at least two samples")
    return result


def nearest_indices(source_times, target_times):
    """Nearest exposure; ties select the earlier exposure."""
    source_times = np.asarray(source_times)
    upper = np.clip(np.searchsorted(source_times, target_times), 0, len(source_times) - 1)
    lower = np.maximum(upper - 1, 0)
    return np.where(abs(source_times[lower] - target_times) <= abs(source_times[upper] - target_times), lower, upper)


def read_camera(camera):
    with Path(camera["timestamps"]).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    column = camera.get("timestamp_column", "header_stamp_ns")
    stamps = ordered_times([int(row[column]) for row in rows], camera["id"])
    return rows, stamps


def read_joint_states(spec, names):
    path = Path(spec["joint_states"])
    records = []
    if spec.get("format", "ros_jsonl") == "ros_jsonl":
        with path.open(encoding="utf-8-sig") as handle:
            for line in handle:
                record = __import__("json").loads(line)
                if record.get("topic") != spec.get("topic", "/joint_states"):
                    continue
                message = record["message"]
                stamp = message["header"]["stamp"]
                timestamp = int(stamp["sec"]) * 10**9 + int(stamp["nanosec"])
                values = dict(zip(message["name"], message["position"]))
                if set(names) - values.keys():
                    raise ValueError(f"Joint message is missing {sorted(set(names) - values.keys())}")
                records.append((timestamp, [values[name] for name in names]))
    elif spec["format"] == "csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                records.append((int(row[spec.get("timestamp_column", "timestamp_ns")]), [float(row[n]) for n in names]))
    else:
        raise ValueError("recording.format must be ros_jsonl or csv")
    records.sort(key=lambda pair: pair[0])
    # Duplicate joint headers are ambiguous: do not silently choose one.
    stamps = ordered_times([r[0] for r in records], "joint states")
    values = np.asarray([r[1] for r in records], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Joint records contain nonfinite values")
    return stamps, values


def base_poses(spec, times_ns):
    if "static_transform" in spec:
        return np.broadcast_to(matrix(spec["static_transform"], "base static_transform"), (len(times_ns), 4, 4)).copy()
    if not spec.get("path"):
        raise MissingEvidence("Provide base_motion.static_transform or a measured/recovered base pose file")
    if spec.get("format", "csv") == "csv":
        with Path(spec["path"]).open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        stamps = ordered_times([int(r[spec.get("timestamp_column", "timestamp_ns")]) for r in rows], "base motion")
        positions = np.array([[float(r[k]) for k in ("x", "y", "z")] for r in rows])
        quaternions = np.array([[float(r[k]) for k in ("qx", "qy", "qz", "qw")] for r in rows])
    elif spec["format"] == "npz":
        with np.load(spec["path"], allow_pickle=False) as data:
            if spec.get("timestamp_key"):
                stamps = ordered_times(data[spec["timestamp_key"]], "base motion")
            else:
                epoch = int(data[spec["epoch_key"]])
                stamps = ordered_times(epoch + np.rint(data[spec["time_key"]] * 1e9).astype(np.int64), "base motion")
            positions = data[spec["position_key"]].copy()
            quaternions = data[spec["quaternion_key"]].copy()
    else:
        raise ValueError("base_motion.format must be csv or npz")
    if positions.shape != (len(stamps), 3) or quaternions.shape != (len(stamps), 4):
        raise ValueError("Base arrays must be Nx3 positions and Nx4 xyzw quaternions")
    if not np.isfinite(positions).all() or not np.isfinite(quaternions).all():
        raise ValueError("Base poses contain nonfinite data")
    if np.any(np.linalg.norm(quaternions, axis=1) < 1e-8):
        raise ValueError("Base quaternion has zero norm")
    tolerance = float(spec.get("max_extrapolation_s", 0.02)) * 1e9
    if times_ns.min() < stamps[0] - tolerance or times_ns.max() > stamps[-1] + tolerance:
        raise ValueError("Base motion does not cover the requested timeline")
    # Subtract integer epochs before conversion to float to retain clock precision.
    source = (stamps - stamps[0]) * 1e-9
    target = np.clip((times_ns - stamps[0]) * 1e-9, source[0], source[-1])
    result = np.broadcast_to(np.eye(4), (len(times_ns), 4, 4)).copy()
    result[:, :3, 3] = np.column_stack([np.interp(target, source, positions[:, k]) for k in range(3)])
    result[:, :3, :3] = Slerp(source, Rotation.from_quat(quaternions))(target).as_matrix()
    return result


def calibration(c):
    source = read_json(c["calibration"]) if c.get("calibration") else {}
    result = {}
    for camera in c.get("cameras", []):
        spec = {**source.get("cameras", {}).get(camera["id"], {}), **camera}
        for key in ("K", "image_size", "parent_link", "T_link_optical", "state_time_offset_s"):
            if key not in spec:
                raise MissingEvidence(f"Camera {camera['id']} lacks {key}")
        K = np.asarray(spec["K"], dtype=float)
        size = spec["image_size"]
        if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0 or not np.allclose(K[2], [0, 0, 1]):
            raise ValueError(f"Invalid camera intrinsics: {camera['id']}")
        if not np.isclose(K[0, 1], 0) or not np.isclose(K[1, 0], 0):
            raise ValueError("Blender camera adapter does not support skew")
        if len(size) != 2 or any(not isinstance(v, int) or v <= 0 for v in size):
            raise ValueError("image_size must be positive integer [width, height]")
        matrix(spec["T_link_optical"], f"{camera['id']}.T_link_optical")
        if not np.isfinite(spec["state_time_offset_s"]):
            raise ValueError("Camera time offset must be finite")
        spec.setdefault("distortion_opencv", [0, 0, 0, 0, 0])
        result[camera["id"]] = spec
    ground = c.get("placement", {}).get("T_scene_ground", source.get("T_scene_ground"))
    if ground is None:
        raise MissingEvidence("placement.T_scene_ground is required, including explicit identity when appropriate")
    return result, matrix(ground, "T_scene_ground")


def prepare_reference(c, directory):
    directory = Path(directory)
    cameras, ground = calibration(c)
    timeline = c["timeline"]
    fps = timeline["fps"]
    camera_data = {name: read_camera(spec) for name, spec in cameras.items() if spec.get("timestamps")}
    if set(cameras) - camera_data.keys():
        raise MissingEvidence("Every configured reference camera requires a timestamps CSV")
    if not camera_data:
        raise MissingEvidence("Timestamped reference cameras are required; RGB alone does not define metric robot motion")
    reference = timeline["reference_camera"]
    if reference not in camera_data:
        raise MissingEvidence("The reference camera requires a timestamps CSV")
    epoch = int(camera_data[reference][1][0])
    duration = (int(camera_data[reference][1][-1]) - epoch) * 1e-9
    frames = timeline.get("frames", int(np.floor(duration * fps + 1e-5)) + 1)
    times = np.arange(frames, dtype=float) / fps
    physical_ns = epoch + np.rint((times + cameras[reference]["state_time_offset_s"]) * 1e9).astype(np.int64)
    mappings = {}
    hashes = {}
    for name, (rows, stamps) in camera_data.items():
        spec = cameras[name]
        exposed = (stamps - epoch) * 1e-9 + spec["state_time_offset_s"]
        target = (physical_ns - epoch) * 1e-9
        selected = nearest_indices(exposed, target)
        errors = exposed[selected] - target
        valid = abs(errors) <= spec.get("max_sync_error_s", 0.025)
        records = []
        root = Path(spec.get("frames_root", Path(spec["timestamps"]).parent))
        missing = False
        for i in selected:
            image = Path(rows[i].get(spec.get("image_column", "image"), f"{int(i):06d}.png"))
            image = image if image.is_absolute() else root / image
            records.append(str(image.resolve()))
            missing |= not image.is_file()
        if missing and spec.get("video"):
            executable = shutil.which(c.get("runtime", {}).get("ffmpeg", "ffmpeg"))
            if not executable:
                raise ValueError("FFmpeg is required to extract missing reference frames")
            extracted = directory / "extracted" / name
            extracted.mkdir(parents=True)
            subprocess.run([executable, "-v", "error", "-i", spec["video"], "-fps_mode", "passthrough",
                            "-start_number", "0", str(extracted / "%06d.png")], check=True)
            records = [str(extracted / f"{int(i):06d}.png") for i in selected]
        for path in set(records):
            if not Path(path).is_file():
                raise MissingEvidence(f"Missing source frame: {path}")
            hashes[path] = sha256(path)
        mappings[name] = {"source_indices": selected.tolist(), "paths": records,
                          "time_errors_s": errors.tolist(), "synchronized": valid.tolist(),
                          "coverage": float(valid.mean())}
    names, q, roots = [], np.empty((frames, 0)), None
    if c.get("recording", {}).get("joint_states"):
        if not c.get("urdf"):
            raise MissingEvidence("URDF is required to interpret measured joint states")
        robot = RobotModel(c["urdf"])
        names = robot.active_names
        stamps, values = read_joint_states(c["recording"], names)
        for k, name in enumerate(names):
            if robot.joints[name].kind == "continuous":
                values[:, k] = np.unwrap(values[:, k])
        tolerance = c["recording"].get("max_extrapolation_s", .12) * 1e9
        if physical_ns.min() < stamps[0] - tolerance or physical_ns.max() > stamps[-1] + tolerance:
            raise ValueError("Joint measurements do not cover the requested physical timeline")
        seconds = (stamps - epoch) * 1e-9
        q = np.column_stack([np.interp((physical_ns - epoch) * 1e-9, seconds, values[:, k]) for k in range(len(names))])
        roots = ground @ base_poses(c.get("base_motion", {}), physical_ns)
        unknown = {cam["parent_link"] for cam in cameras.values()} - set(robot.links)
        if unknown:
            raise ValueError(f"Unknown URDF camera parent links: {unknown}")
    elif not c.get("trajectory", {}).get("path"):
        raise MissingEvidence("Provide measured joint states or an explicitly prepared body trajectory; no zero-pose fallback")
    if roots is None:
        roots = np.broadcast_to(np.eye(4), (frames, 4, 4)).copy()
    np.savez_compressed(directory / "recording.npz", times=times, physical_ns=physical_ns,
                        joint_names=np.array(names, dtype="U"), q=q, roots=roots)
    checks = {"sync_coverage:"+name: mapping["coverage"] >= cameras[name].get("min_sync_coverage", .95)
              for name, mapping in mappings.items()}
    result = {"status": "passed" if all(checks.values()) else "needs_review", "checks": checks,
              "frames": frames, "fps": fps, "epoch_ns": epoch,
              "cameras": cameras, "T_scene_ground": ground.tolist(), "mappings": mappings,
              "reference_hashes": hashes, "clock_convention": "physical time = image timestamp + per-camera state_time_offset_s",
              "metric_accuracy": c.get("placement", {}).get("scale_provenance", "unverified")}
    write_json(directory / "reference.json", result)
    return result
